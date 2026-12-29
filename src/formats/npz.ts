import * as fs from 'fs';
import * as path from 'path';
import * as zlib from 'zlib';
import { promisify } from 'util';
import { npyHeaderFromLayout, npyHeaderSize, parseNpyLayout, parseNpyVolume, type NpyLayout } from '../nifti/npyParser';
import { compressedHeader } from './compressed';
import { fileStamp, materializeVolume, readRange, tempFilesFor } from './header';
import type { ParseOptions, ParsedVolume, VolumeFormat } from './types';

interface ZipEntry {
  name: string;
  method: number;
  compressed: number;
  raw: number;
  local: number;
}

interface NpyMember extends ZipEntry {
  start: number;
  layout: NpyLayout;
}

const inflate = promisify(zlib.inflateRaw);
// Cache only offsets and shapes. Never retain archive contents or view state.
const members = new Map<string, Promise<NpyMember>>();

async function selectedMember(filePath: string, stamp: string | null): Promise<NpyMember> {
  if (!stamp) return selectNpyMember(filePath);
  const hit = members.get(stamp);
  if (hit) return hit;
  const pending = selectNpyMember(filePath);
  members.set(stamp, pending);
  if (members.size > 64) members.delete(members.keys().next().value!);
  try {
    return await pending;
  } catch (err) {
    if (members.get(stamp) === pending) members.delete(stamp);
    throw err;
  }
}

export const npzFormat: VolumeFormat = {
  id: 'npz',
  label: 'NumPy archive',
  extensions: ['.npz'],
  async parse(filePath: string, opts: ParseOptions): Promise<ParsedVolume> {
    const stamp = await fileStamp([filePath]);
    const member = await selectedMember(filePath, stamp);
    const { start, layout, method, name, compressed, raw } = member;
    const header = npyHeaderFromLayout(layout, 0);
    header.descrip = `${name} · ${header.descrip}`.slice(0, 80);
    const decode = async () => {
      const bytes = await readRange(filePath, start, start + compressed);
      if (bytes.length !== compressed) throw new Error('truncated .npz member');
      const data = method === 0 ? bytes : await inflate(bytes, { maxOutputLength: raw });
      if (data.length !== raw) throw new Error('incorrect .npz member length');
      return parseNpyVolume(data);
    };
    if (opts.memory) {
      const parsed = await decode();
      parsed.header.descrip = header.descrip;
      return parsed;
    }
    if (method === 0 && !layout.needsTransform) {
      header.voxOffset = start + layout.voxOffset;
      return { header, dataPath: filePath };
    }
    const dataPath = await materializeVolume(
      [filePath],
      `npz:v3:${start}:${name}`,
      header.volumeBytes,
      async () => {
        const parsed = await decode();
        return parsed.rawData.subarray(parsed.header.voxOffset, parsed.header.voxOffset + header.volumeBytes);
      },
      stamp,
    );
    return { header, dataPath, tempFiles: tempFilesFor(dataPath) };
  },
};

/** Read bounded windows of the ZIP directory instead of reading every volume. */
async function directory(filePath: string) {
  const { size } = await fs.promises.stat(filePath);
  let base = Math.max(0, size - 65535 - 22);
  let bytes = await readRange(filePath, base, size);
  let view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let footer = view.byteLength - 22;
  for (; footer >= 0; footer--) {
    if (
      view.getUint32(footer, true) === 0x06054b50 &&
      footer + 22 + view.getUint16(footer + 20, true) === view.byteLength
    )
      break;
  }
  if (footer < 0) throw new Error('not a valid .npz archive (missing ZIP directory)');
  const end = base + footer;
  const entryCount = view.getUint16(footer + 10, true);
  const directoryStart = view.getUint32(footer + 16, true);
  if (directoryStart === 0xffffffff) throw new Error('ZIP64 .npz archives are not supported');
  const candidates: ZipEntry[] = [];
  let offset = directoryStart;
  for (let i = 0; i < entryCount; i++) {
    if (offset < base || (offset + 46 + 65535 > base + bytes.length && base + bytes.length < end)) {
      base = offset;
      bytes = await readRange(filePath, base, Math.min(end, base + 256 * 1024));
      view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    }
    const pos = offset - base;
    if (offset + 46 > end || pos + 46 > bytes.length || view.getUint32(pos, true) !== 0x02014b50)
      throw new Error('corrupt .npz directory');
    const nameLen = view.getUint16(pos + 28, true);
    const extraLen = view.getUint16(pos + 30, true);
    const commentLen = view.getUint16(pos + 32, true);
    offset += 46 + nameLen + extraLen + commentLen;
    if (offset > end || pos + 46 + nameLen > bytes.length) throw new Error('truncated .npz directory');
    const flags = view.getUint16(pos + 8, true);
    const name = Buffer.from(bytes.buffer, bytes.byteOffset + pos + 46, nameLen).toString(
      flags & 0x800 ? 'utf8' : 'latin1',
    );
    if (/\.npy$/i.test(name) && !name.startsWith('__MACOSX/') && !(flags & 1)) {
      candidates.push({
        name,
        method: view.getUint16(pos + 10, true),
        compressed: view.getUint32(pos + 20, true),
        raw: view.getUint32(pos + 24, true),
        local: view.getUint32(pos + 42, true),
      });
    }
  }
  if (!candidates.length) throw new Error('no .npy array found inside .npz');
  return { candidates, directoryStart };
}

async function selectNpyMember(filePath: string): Promise<NpyMember> {
  const { candidates, directoryStart } = await directory(filePath);
  const wanted = path
    .basename(filePath)
    .replace(/\.npz$/i, '')
    .toLowerCase();
  const exact = candidates.find(
    (c) =>
      path.posix
        .basename(c.name)
        .replace(/\.npy$/i, '')
        .toLowerCase() === wanted,
  );
  if (exact) candidates.unshift(...candidates.splice(candidates.indexOf(exact), 1));
  let fallback: NpyMember | undefined;
  let firstError: unknown;
  for (const entry of candidates) {
    try {
      const member = await inspect(filePath, entry, directoryStart);
      const { nx, ny, nz } = npyHeaderFromLayout(member.layout, 0);
      // A 4×4 affine or a thumbnail is often stored before the actual scan.
      if (entry === exact || (nx > 1 && ny > 1 && nz > 1)) return member;
      if (!fallback || (fallback.layout.shape.length === 1 && member.layout.shape.length >= 2)) fallback = member;
    } catch (err) {
      firstError ??= err;
    }
  }
  if (fallback) return fallback;
  throw firstError;
}

async function inspect(filePath: string, picked: ZipEntry, end: number): Promise<NpyMember> {
  if (picked.method !== 0 && picked.method !== 8)
    throw new Error(`unsupported .npz compression method ${picked.method}`);
  if (picked.compressed === 0xffffffff || picked.raw === 0xffffffff || picked.local === 0xffffffff)
    throw new Error('ZIP64 .npz archives are not supported');
  const local = await readRange(filePath, picked.local, picked.local + 30);
  const view = new DataView(local.buffer, local.byteOffset, local.byteLength);
  if (local.length !== 30 || view.getUint32(0, true) !== 0x04034b50 || view.getUint16(8, true) !== picked.method)
    throw new Error('corrupt .npz member header');
  const start = picked.local + 30 + view.getUint16(26, true) + view.getUint16(28, true);
  if (
    !picked.compressed ||
    start + picked.compressed > end ||
    (picked.method === 0 && picked.compressed !== picked.raw)
  )
    throw new Error('truncated .npz member');
  const data =
    picked.method === 0
      ? await readRange(filePath, start, start + Math.min(picked.raw, 128 * 1024))
      : await compressedHeader(filePath, start, picked.compressed, 'raw', npyHeaderSize);
  const layout = parseNpyLayout(data, picked.raw);
  return { ...picked, start, layout };
}
