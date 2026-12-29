/**
 * Compact first-image transport for Remote-SSH.
 *
 * Preview planes are Float32 (the viewer may apply any window/level), which is
 * 1 MB per 512² plane and 4 MB per 1024² plane. The extension host pays that
 * structured-clone cost and the tunnel carries every byte. Gzip level 1 keeps
 * the values lossless and typically cuts the payload to 25–50 % on medical
 * volumes, which directly shortens time-to-first-image on a slow link.
 *
 * The encoded frame is the same versioned binary format `/preview-bin` uses,
 * so the webview reuses `decodePreviewBinary`.
 */
import { promisify } from 'util';
import * as zlib from 'zlib';
import type { NiiHeader } from '../nifti/headerParser';
import { encodePreviewBinary } from '../nifti/previewEncoder';

const gzipAsync = promisify(zlib.gzip);

export interface PreviewFramePayload {
  frame: ArrayBuffer;
  gzip: boolean;
}

function standalone(buffer: Buffer): ArrayBuffer {
  if (buffer.byteOffset === 0 && buffer.byteLength === buffer.buffer.byteLength) {
    return buffer.buffer as ArrayBuffer;
  }
  return buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength) as ArrayBuffer;
}

/**
 * Encode one preview into a transferable frame.
 *
 * Frames below 32 KiB skip compression: the gzip header/trailer and the async
 * round trip would cost more than they save (tiny volumes, z=0-only previews).
 * A compressed frame is only used when it actually saves at least 8 %.
 */
export async function encodePreviewFrame(
  header: NiiHeader,
  slices: { axial: Float32Array; coronal: Float32Array; sagittal: Float32Array },
  min: number,
  max: number,
  sliceIdx?: { axial: number; coronal: number; sagittal: number },
): Promise<PreviewFramePayload> {
  const encoded = encodePreviewBinary(header, slices, min, max, sliceIdx);
  return encodePreviewBytes(standalone(encoded));
}

/** Standalone bytes only. Never transmit an adjacent view of a cache file. */
export async function encodePreviewBytes(frame: ArrayBuffer): Promise<PreviewFramePayload> {
  if (frame.byteLength < 32 * 1024) return { frame, gzip: false };
  try {
    const compressed = await gzipAsync(Buffer.from(frame), { level: 1 });
    if (compressed.byteLength < frame.byteLength * 0.92) {
      return { frame: standalone(compressed), gzip: true };
    }
  } catch {
    /* compression is best-effort; the raw frame is always valid */
  }
  return { frame, gzip: false };
}
