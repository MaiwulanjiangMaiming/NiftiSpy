import type { NiiHeader } from '../nifti/headerParser';
import { sampleRange, volumeView } from '../nifti/voxelData';

export interface PreparedPayload {
  header: NiiHeader;
  payload: Uint8Array;
  totalVoxels: number;
  voxelBytes: number;
  min?: number;
  max?: number;
}

/** Reuse the same layout, alignment and byte-order checks as NIfTI.
 * Keep the source precision for readouts, even when rendering uses Float32.
 */
export function prepareParsedPayload(header: NiiHeader, rawData: Uint8Array): PreparedPayload {
  const data = volumeView(rawData, header);
  const payload = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  header.voxOffset = 0;
  header.totalVoxels3D = header.nx * header.ny * header.nz;
  header.volumeBytes = payload.byteLength;
  header.littleEndian = true;
  return {
    header,
    payload,
    totalVoxels: data.length,
    voxelBytes: payload.byteLength,
    ...(header.datatype === 64 ? sampleRange(data, header) : {}),
  };
}
