import * as path from 'path';
import * as zlib from 'zlib';
import { parseNpyLayout, parseNpyVolume } from '../nifti/npyParser';
import { fileStamp, readFileBytes, tempFilesFor, writeTempVolume } from './header';
import type { ParseOptions, ParsedVolume, VolumeFormat } from './types';

/** Minimal ZIP reader for NumPy `.npz` archives (stored + deflate). */
export const npzFormat: VolumeFormat = {
  id: 'npz',
  label: 'NumPy archive',
  extensions: ['.npz'],
  async parse(filePath: string, opts: ParseOptions): Promise<ParsedVolume> {
    const archive = await readFileBytes(filePath);
    const member = selectNpyMember(archive, filePath);
    const parsed = parseNpyVolume(member.data);
    parsed.header.descrip = `${member.name} · ${parsed.header.descrip}`.slice(0, 80);
    if (opts.memory) return parsed;

    // Remote-SSH slice mode: materialize the plain array once, then every
    // /slice request is a random read on the remote disk.
    const voxelBytes =
      parsed.header.nx * parsed.header.ny * parsed.header.nz * parsed.header.nt * parsed.header.bytesPerVoxel;
    const data = parsed.rawData!.subarray(parsed.header.voxOffset, parsed.header.voxOffset + voxelBytes);
    const stamp = await fileStamp([filePath]);
    const dataPath = await writeTempVolume(data, stamp ? `npz:v2:${stamp}:${member.name}` : undefined);
    return {
      header: { ...parsed.header, voxOffset: 0 },
      dataPath,
      tempFiles: tempFilesFor(dataPath),
    };
  },
};

interface ZipEntry {
  name: string;
  method: number;
  compressed: number;
  raw: number;
  local: number;
}

interface NpyMember {
  name: string;
  data: Uint8Array;
}

function selectNpyMember(archive: Uint8Array, filePath: string): NpyMember {
  const view = new DataView(archive.buffer, archive.byteOffset, archive.byteLength);
  const eocd = findEocd(view);
  if (eocd < 0) throw new Error('not a valid .npz archive (missing ZIP directory)');
  const entryCount = view.getUint16(eocd + 10, true);
  let offset = view.getUint32(eocd + 16, true);
  const wanted = path
    .basename(filePath)
    .replace(/\.npz$/i, '')
    .toLowerCase();
  const candidates: ZipEntry[] = [];

  for (let i = 0; i < entryCount; i++) {
    if (offset + 46 > archive.length || view.getUint32(offset, true) !== 0x02014b50) break;
    const flags = view.getUint16(offset + 8, true);
    const method = view.getUint16(offset + 10, true);
    const compressed = view.getUint32(offset + 20, true);
    const raw = view.getUint32(offset + 24, true);
    const nameLen = view.getUint16(offset + 28, true);
    const extraLen = view.getUint16(offset + 30, true);
    const commentLen = view.getUint16(offset + 32, true);
    const local = view.getUint32(offset + 42, true);
    const nameBytes = archive.subarray(offset + 46, offset + 46 + nameLen);
    const name =
      flags & 0x800
        ? new TextDecoder().decode(nameBytes)
        : Buffer.from(nameBytes.buffer, nameBytes.byteOffset, nameBytes.byteLength).toString('latin1');
    if (/\.npy$/i.test(name) && !name.startsWith('__MACOSX/')) {
      candidates.push({ name, method, compressed, raw, local });
    }
    offset += 46 + nameLen + extraLen + commentLen;
  }

  if (candidates.length === 0) throw new Error('no .npy array found inside .npz');
  const exact = candidates.find(
    (c) =>
      path.posix
        .basename(c.name)
        .replace(/\.npy$/i, '')
        .toLowerCase() === wanted,
  );
  // A training checkpoint often starts with scalar metadata (e.g. epoch).
  // Prefer the matching array, then the first supported image. Keep a 1D
  // fallback without holding on to every uncompressed archive member.
  if (exact) candidates.unshift(...candidates.splice(candidates.indexOf(exact), 1));
  let vector: NpyMember | undefined;
  let firstError: unknown;
  for (const entry of candidates) {
    try {
      const data = extractNpyMember(archive, view, entry);
      const { shape } = parseNpyLayout(data);
      if (entry === exact || shape.length >= 2) return { name: entry.name, data };
      vector ??= { name: entry.name, data };
    } catch (err) {
      firstError ??= err;
    }
  }
  if (vector) return vector;
  throw firstError;
}

function extractNpyMember(archive: Uint8Array, view: DataView, picked: ZipEntry): Uint8Array {
  if (picked.method !== 0 && picked.method !== 8)
    throw new Error(`unsupported .npz compression method ${picked.method}`);
  if (picked.compressed === 0xffffffff || picked.raw === 0xffffffff)
    throw new Error('ZIP64 .npz archives are not supported');
  const localOffset = picked.local;
  if (localOffset + 30 > archive.length || view.getUint32(localOffset, true) !== 0x04034b50) {
    throw new Error('corrupt .npz member header');
  }
  const nameLen = view.getUint16(localOffset + 26, true);
  const extraLen = view.getUint16(localOffset + 28, true);
  const dataStart = localOffset + 30 + nameLen + extraLen;
  if (!picked.raw || dataStart + picked.compressed > archive.length) throw new Error('truncated .npz member');
  const compressed = archive.subarray(dataStart, dataStart + picked.compressed);
  const data = picked.method === 0 ? compressed : zlib.inflateRawSync(compressed, { maxOutputLength: picked.raw });
  if (data.byteLength !== picked.raw) throw new Error('incorrect .npz member length');
  return data;
}

function findEocd(view: DataView): number {
  const min = Math.max(0, view.byteLength - 22 - 65535);
  for (let i = view.byteLength - 22; i >= min; i--) {
    if (view.getUint32(i, true) === 0x06054b50) return i;
  }
  return -1;
}
