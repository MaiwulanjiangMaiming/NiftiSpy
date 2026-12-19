/**
 * Files at or above this size use on-demand slices on SSH remotes. Small
 * files still download once, but a 2 MiB cutoff means a slow link gets the
 * slice preview immediately instead of waiting for a several-MB transfer.
 */
export const SLICE_MODE_MIN_BYTES = 2 * 1024 * 1024;

/** Default remote limit without verified compressed volume geometry. */
export const LARGE_FILE_BYTES = 80 * 1024 * 1024;

export type LinkQuality = 'high' | 'medium' | 'low';
export type FullVolumePolicy = 'manual' | 'debounced' | 'eager' | 'adaptive';

/**
 * Whether the viewer should start a background full-volume `/file` load.
 *
 * `sliceMode` is the preview-first path (large SSH / HTTP remotes). Adaptive
 * still allows a background download for medium files on a healthy link.
 */
export function shouldAutoloadFullVolume(opts: {
  policy: FullVolumePolicy;
  fileSize: number;
  sliceMode: boolean;
  quality: LinkQuality;
  gzip?: boolean;
  expandedBytes?: number;
  deviceMemoryGiB?: number;
}): boolean {
  const { policy, fileSize, sliceMode, quality } = opts;
  if (policy === 'manual') return false;
  if (policy === 'eager') return true;
  if (policy === 'debounced') return !sliceMode;

  const small = fileSize > 0 && fileSize <= SLICE_MODE_MIN_BYTES;
  const large = fileSize <= 0 || fileSize > LARGE_FILE_BYTES;
  if (!sliceMode) return true;
  if (opts.gzip && opts.expandedBytes !== undefined) {
    // Count expanded voxels, not just compressed traffic. Leave room for
    // the worker, active render buffers and other editors.
    const maxMiB = Math.min(512, (opts.deviceMemoryGiB || 8) * 64);
    if (
      !Number.isSafeInteger(opts.expandedBytes) ||
      opts.expandedBytes <= 0 ||
      opts.expandedBytes > maxMiB * 1024 * 1024
    )
      return false;
    return fileSize > 0 && fileSize <= 192 * 1024 * 1024 && (small || quality !== 'low');
  }
  return small || (!large && quality !== 'low');
}
