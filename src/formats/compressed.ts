import * as fs from 'fs';
import * as zlib from 'zlib';

/** Stop as soon as the header is available, even for a highly compressible
 * multi-gigabyte member. No complete inflate is needed to select an image. */
export async function compressedHeader(
  filePath: string,
  start: number,
  size: number,
  codec: 'gzip' | 'raw',
  headerSize: number | ((preamble: Uint8Array) => number),
): Promise<Uint8Array> {
  const input = fs.createReadStream(filePath, {
    start,
    end: start + size - 1,
    highWaterMark: 4096,
  });
  const stream = codec === 'gzip' ? zlib.createGunzip() : zlib.createInflateRaw();
  input.on('error', (err) => stream.destroy(err));
  let header = Buffer.alloc(0);
  let need = typeof headerSize === 'number' ? headerSize : undefined;
  try {
    for await (const chunk of input.pipe(stream)) {
      header = header.length ? Buffer.concat([header, chunk]) : chunk;
      if (need === undefined && typeof headerSize === 'function' && header.length >= 12) need = headerSize(header);
      if (need !== undefined) {
        if (need > 128 * 1024) throw new Error('array header exceeds 128 KiB');
        if (header.length >= need) return header.subarray(0, need);
      }
    }
    throw new Error('truncated compressed header');
  } finally {
    input.destroy();
    stream.destroy();
  }
}
