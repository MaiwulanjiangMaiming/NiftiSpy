import * as fs from 'fs';
import * as zlib from 'zlib';
import type { NiiHeader } from '../nifti/headerParser';
import {
  ensureLittleEndian,
  fileStamp,
  readFileBytes,
  readRange,
  tempFilesFor,
  toU8,
  typedToU8,
  writeTempVolume,
} from './header';
import type { ParsedVolume } from './types';

const asciiTypes = {
  2: Uint8Array,
  4: Int16Array,
  8: Int32Array,
  16: Float32Array,
  64: Float64Array,
  256: Int8Array,
  512: Uint16Array,
  768: Uint32Array,
};

function decodeAscii(bytes: Uint8Array, header: NiiHeader): Uint8Array {
  const count = header.volumeBytes / header.bytesPerVoxel;
  // Each value requires at least one character, separated by whitespace.
  if (bytes.length < count * 2 - 1) throw new Error('truncated ASCII voxel data');
  const Type = asciiTypes[header.datatype as keyof typeof asciiTypes];
  const out = new Type(count);
  const floating = out instanceof Float32Array || out instanceof Float64Array;
  const text = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('latin1');
  let i = 0;
  for (const [token] of text.matchAll(/\S+/g)) {
    if (i >= count) throw new Error('excess ASCII voxel data');
    let value = Number(token);
    if (floating && /^[+-]?inf(inity)?$/i.test(token)) value = token.startsWith('-') ? -Infinity : Infinity;
    else if (Number.isNaN(value) && !(floating && /^[+-]?nan$/i.test(token)))
      throw new Error('invalid ASCII voxel value');
    out[i] = value;
    if ((!floating && out[i] !== value) || (Number.isFinite(value) && !Number.isFinite(out[i]))) {
      throw new Error('ASCII voxel outside the declared datatype range');
    }
    i++;
  }
  if (i !== count) throw new Error('truncated ASCII voxel data');
  return typedToU8(out);
}

/** Skip complete lines without reading an entire remote raw volume. */
export async function afterLines(file: string, start: number, lines: number): Promise<number> {
  if (!Number.isSafeInteger(lines) || lines < 0) throw new Error('invalid line skip');
  while (lines > 0) {
    const block = await readRange(file, start, start + 65536);
    if (!block.length) throw new Error('line skip exceeds data length');
    let offset = 0;
    while (lines) {
      const end = block.indexOf(10, offset);
      if (end < 0) break;
      offset = end + 1;
      if (--lines === 0) return start + offset;
    }
    start += block.length;
  }
  return start;
}

interface ScalarSource {
  filePath: string;
  dataPath: string;
  detached: boolean;
  memory: boolean;
  header: NiiHeader;
  encoding: 'raw' | 'ascii' | 'gzip' | 'zlib';
  swap: boolean;
  /** Raw negative skips locate the payload relative to the end of the file.
   * NRRD gzip skips instead apply after decompression.
   */
  skip: number;
}

/** Shared source layout for raw, ASCII and compressed MetaImage / NRRD. */
export async function readScalarVolume(source: ScalarSource): Promise<ParsedVolume> {
  const { filePath, dataPath, detached, memory, header, encoding, swap, skip } = source;
  const { size } = await fs.promises.stat(dataPath);
  const base = header.voxOffset;
  const length = header.volumeBytes;
  if (!Number.isSafeInteger(skip) || (skip < 0 && encoding !== 'raw')) throw new Error('invalid byte skip');
  const start = skip < 0 ? size - length + skip + 1 : base + (encoding === 'gzip' ? 0 : skip);
  if (!Number.isSafeInteger(start) || start < base || start > size) throw new Error('byte skip exceeds data length');
  if (encoding === 'raw' && length > size - start) throw new Error('truncated raw voxel data');
  if (encoding === 'raw' && !swap) {
    header.voxOffset = start;
    if (!memory) return { header, dataPath, detached };
    const rawData = toU8(await readFileBytes(dataPath));
    if (length > rawData.length - start) throw new Error('truncated raw voxel data');
    return { header, rawData, detached };
  }

  const bytes = await readRange(dataPath, start, encoding === 'raw' ? start + length : size);
  let payload: Uint8Array;
  if (encoding === 'ascii') payload = decodeAscii(bytes, header);
  else if (encoding === 'gzip') {
    payload = zlib.unzipSync(bytes, { maxOutputLength: skip + length }).subarray(skip);
  } else if (encoding === 'zlib') {
    payload = zlib.inflateSync(bytes, { maxOutputLength: length });
  } else payload = bytes;
  if (payload.length !== length) throw new Error('truncated voxel data');
  if (encoding !== 'ascii' && swap) payload = ensureLittleEndian(payload, header.bytesPerVoxel);
  header.voxOffset = 0;
  if (memory) return { header, rawData: toU8(payload), detached };
  const stamp = await fileStamp(detached ? [filePath, dataPath] : [filePath]);
  const file = await writeTempVolume(payload, stamp ? `scalar-v2:${encoding}:${stamp}` : undefined);
  return { header, dataPath: file, detached, tempFiles: tempFilesFor(file) };
}
