import { getNativeBindings } from '../nativeBridge';
import type { NiiHeader } from '../nifti/headerParser';
import { sampleRange, volumeLayout, volumeView } from '../nifti/voxelData';

export function computeVoxelStats(
  rawData: Uint8Array,
  header: NiiHeader,
  fsPath?: string,
): { min: number; max: number } {
  volumeLayout(header, rawData.byteLength);
  // The native mmap sampler addresses one spatial volume and requires a raw file.
  if (
    fsPath &&
    !/\.gz$/i.test(fsPath) &&
    header.nt === 1 &&
    header.littleEndian &&
    header.voxOffset % header.bytesPerVoxel === 0 &&
    header.scl_slope === 1 &&
    header.scl_inter === 0
  ) {
    try {
      const stats = getNativeBindings()?.mmapGetVolumeStats?.(fsPath, header);
      if (stats && Number.isFinite(stats.min) && Number.isFinite(stats.max) && stats.max > stats.min)
        return { min: stats.min, max: stats.max };
    } catch {
      /* use the same reader as the webview */
    }
  }
  return sampleRange(volumeView(rawData, header), header);
}
