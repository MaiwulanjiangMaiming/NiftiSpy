import type { NiiHeader } from '../nifti/headerParser';
import { volumeLayout } from '../nifti/voxelData';

const BLOCK_SIZE = 4 * 1024 * 1024;

/** Consume an exclusively owned local read after preview extraction. Never
 * send the rest of a slab allocation or swap bytes belonging to a neighbour.
 * Timed yields keep the extension host responsive during large conversions. */
export async function normalizeLocalVolume(raw: Uint8Array, h: NiiHeader, signal: AbortSignal) {
  signal.throwIfAborted();
  const { bytes: voxelBytes } = volumeLayout(h, raw.byteLength);
  const width = h.bytesPerVoxel;
  const swap = h.littleEndian === false && width > 1;
  const compact =
    raw.byteOffset !== 0 ||
    raw.byteLength !== raw.buffer.byteLength ||
    !(raw.buffer instanceof ArrayBuffer) ||
    h.voxOffset % width !== 0;
  const start = compact ? 0 : h.voxOffset;
  const rawData = compact ? new Uint8Array(voxelBytes) : raw;
  const header = compact || h.littleEndian === false ? { ...h, littleEndian: true, voxOffset: start } : h;
  if (compact || swap) {
    const payload = Buffer.from(rawData.buffer, start, voxelBytes);
    let checkpoint = performance.now();
    for (let offset = 0; offset < voxelBytes; offset += BLOCK_SIZE) {
      const end = Math.min(offset + BLOCK_SIZE, voxelBytes);
      if (compact) payload.set(raw.subarray(h.voxOffset + offset, h.voxOffset + end), offset);
      if (swap) {
        const chunk = payload.subarray(offset, end);
        if (width === 2) chunk.swap16();
        else if (width === 4) chunk.swap32();
        else chunk.swap64();
      }
      if (end < voxelBytes && performance.now() - checkpoint >= 3) {
        await new Promise<void>((resolve) => setImmediate(resolve));
        signal.throwIfAborted();
        checkpoint = performance.now();
      }
    }
  }
  return { rawData, header, voxelBytes };
}
