import type { NiiHeader } from '../nifti/headerParser';
import { decodeVoxel } from '../nifti/sliceExtractor';
import { sampleRange, sampleValueRange, volumeLayout } from '../nifti/voxelData';

/** The source is already resident. Never reopen it to compute a histogram
 * when the viewer only needs a sampled display range. Borrowed big-endian
 * and unaligned inputs need only a DataView over the original bytes. */
export function computeVoxelStats(rawData: Uint8Array, header: NiiHeader): { min: number; max: number } {
  const { ctor, count } = volumeLayout(header, rawData.byteLength);
  const { voxOffset, bytesPerVoxel } = header;
  const start = rawData.byteOffset + voxOffset;
  if ((header.littleEndian !== false || bytesPerVoxel === 1) && start % bytesPerVoxel === 0) {
    return sampleRange(new ctor(rawData.buffer as ArrayBuffer, start, count), header);
  }
  const view = new DataView(rawData.buffer, rawData.byteOffset, rawData.byteLength);
  return sampleValueRange(count, header, (i) => decodeVoxel(rawData, voxOffset + i * bytesPerVoxel, header, view));
}
