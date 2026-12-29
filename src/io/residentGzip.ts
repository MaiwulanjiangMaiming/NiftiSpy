import * as fs from 'fs';
import { createGunzip } from 'zlib';
import { Writable } from 'stream';
import { pipeline } from 'stream/promises';
import { asError } from '../errors';
import { parseNiiHeaderQuick } from '../nifti/headerParser';

export interface ResidentGzip {
  data: Uint8Array;
  release(): void;
}

export type ReserveMemory = (bytes: number) => (() => void) | undefined;

/** A diskless scan can keep its already verified bytes for random reads.
 * Reserve before allocating. If there is no headroom, stop at the header
 * and let the index builder handle the file. Never use gzip ISIZE to size
 * a volume, or publish its data before checking the trailer and length. */
export async function readResidentGzip(
  path: string,
  reserve: ReserveMemory,
  consume: (bytes: Uint8Array, offset: number) => void,
  signal?: AbortSignal,
  onProgress?: (pct: number) => void,
): Promise<ResidentGzip | undefined> {
  const declined = new Error('No space for a resident gzip volume');
  let allocation: ResidentGzip | undefined;
  let offset = 0;
  let consumed = 0,
    start = 0,
    planeBytes = 0,
    firstFrameEnd = 0;
  function accept(chunk: Buffer): void {
    signal?.throwIfAborted();
    if (!allocation) {
      // A short first block (e.g. split member) is handled by the
      // existing streaming index path, which assembles split headers.
      const h = parseNiiHeaderQuick(chunk);
      if (!h) throw declined;
      start = h.voxOffset;
      planeBytes = h.nx * h.ny * h.bytesPerVoxel;
      firstFrameEnd = start + h.nz * planeBytes;
      const size = start + h.volumeBytes;
      const release = reserve(size);
      if (!release) throw declined;
      try {
        allocation = { data: new Uint8Array(size), release };
      } catch {
        release();
        throw declined;
      }
    }
    const { data } = allocation;
    if (offset < data.length) {
      const body = chunk.subarray(0, data.length - offset);
      data.set(body, offset);
      // The destination already holds a contiguous prefix. Only pass whole
      // planes to the collector, so a split plane never needs a second copy.
      // Other timepoints stay in the allocation for on-demand access.
      const end = Math.min(firstFrameEnd, offset + body.length);
      if (end >= start + planeBytes && consumed < firstFrameEnd) {
        const aligned = end - ((end - start) % planeBytes);
        if (aligned > consumed) {
          consume(data.subarray(consumed, aligned), consumed);
          consumed = aligned;
        }
      }
    }
    offset += chunk.length;
    onProgress?.(Math.min(99, Math.floor((100 * offset) / data.length)));
  }
  try {
    await pipeline(
      fs.createReadStream(path, { highWaterMark: 1024 * 1024 }),
      createGunzip({ chunkSize: 1024 * 1024 }),
      // A Writable preserves the original refusal on Node 20/22. Destroying
      // a for-await iterator there can mask it with a generic AbortError.
      new Writable({
        write(chunk: Buffer, _encoding, done) {
          try {
            accept(chunk);
          } catch (err) {
            done(asError(err));
            return;
          }
          done();
        },
      }),
      { signal },
    );
    signal?.throwIfAborted();
    if (!allocation || offset < allocation.data.length) throw new Error('Incomplete gzip voxel data');
    onProgress?.(100);
    return allocation;
  } catch (err) {
    allocation?.release();
    signal?.throwIfAborted();
    if (err === declined) return;
    throw err;
  }
}
