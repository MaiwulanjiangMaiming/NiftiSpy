import * as fs from 'fs';
import { timepointByteOffset, type NiiHeader } from './headerParser';

export function decodeVoxel(bytes: Uint8Array, offset: number, header: NiiHeader, view?: DataView): number {
  const bpv = Math.max(1, header.bitpix / 8);
  if (offset < 0 || offset + bpv > bytes.length) throw new Error('Truncated NIfTI voxel data');
  const dv = view ?? new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const le = header.littleEndian;
  const scaled = Number.isFinite(header.scl_slope) && header.scl_slope !== 0;
  const slope = scaled ? header.scl_slope : 1;
  const inter = scaled ? header.scl_inter || 0 : 0;
  let val: number;
  switch (header.datatype) {
    case 2:
      val = bytes[offset];
      break;
    case 4:
      val = dv.getInt16(offset, le);
      break;
    case 8:
      val = dv.getInt32(offset, le);
      break;
    case 16:
      val = dv.getFloat32(offset, le);
      break;
    case 64:
      val = dv.getFloat64(offset, le);
      break;
    case 256:
      val = (bytes[offset] << 24) >> 24;
      break;
    case 512:
      val = dv.getUint16(offset, le);
      break;
    case 768:
      val = dv.getUint32(offset, le);
      break;
    default:
      throw new Error('Unsupported scalar datatype: ' + header.datatype);
  }
  return val * slope + inter;
}

export function extractAxialSliceFromRange(sliceBytes: Uint8Array, header: NiiHeader): Float32Array {
  const n = header.nx * header.ny;
  const bpv = header.bitpix / 8;
  if (n * bpv > sliceBytes.byteLength) throw new Error('Truncated NIfTI axial slice');
  const slice = new Float32Array(n);
  const view = new DataView(sliceBytes.buffer, sliceBytes.byteOffset, sliceBytes.byteLength);
  for (let i = 0; i < n; i++) slice[i] = decodeVoxel(sliceBytes, i * bpv, header, view);
  return slice;
}

/** Little-endian typed view over the scratch buffer, or null for DataView. */
function leTypedView(
  scratch: Buffer,
  bytes: number,
  header: NiiHeader,
): Uint8Array | Int8Array | Int16Array | Uint16Array | Int32Array | Uint32Array | Float32Array | Float64Array | null {
  if (!header.littleEndian) return null;
  const bpv = Math.max(1, header.bitpix / 8);
  if (scratch.byteOffset % bpv !== 0) return null;
  switch (header.datatype) {
    case 2:
      return scratch;
    case 256:
      return new Int8Array(scratch.buffer, scratch.byteOffset, bytes);
    case 4:
      return new Int16Array(scratch.buffer, scratch.byteOffset, bytes / 2);
    case 512:
      return new Uint16Array(scratch.buffer, scratch.byteOffset, bytes / 2);
    case 8:
      return new Int32Array(scratch.buffer, scratch.byteOffset, bytes / 4);
    case 768:
      return new Uint32Array(scratch.buffer, scratch.byteOffset, bytes / 4);
    case 16:
      return new Float32Array(scratch.buffer, scratch.byteOffset, bytes / 4);
    case 64:
      return new Float64Array(scratch.buffer, scratch.byteOffset, bytes / 8);
    default:
      return null;
  }
}

/** A single file handle and an 8 MiB scratch budget, independent of volume depth. */
export async function extractLocalSlice(
  fsPath: string,
  header: NiiHeader,
  axis: string,
  idx: number,
  timeIdx = 0,
  factor = 1,
  signal?: AbortSignal,
): Promise<Float32Array | null> {
  const { nx, ny, nz, voxOffset } = header;
  if (!['axial', 'coronal', 'sagittal'].includes(axis)) return null;
  const limit = axis === 'axial' ? nz : axis === 'coronal' ? ny : nx;
  if (!Number.isInteger(idx) || idx < 0 || idx >= limit) return null;
  const f = Math.max(1, Math.min(32, Math.floor(factor) || 1));
  const width = axis === 'sagittal' ? ny : nx;
  const height = axis === 'axial' ? ny : nz;
  const w = Math.max(1, Math.floor(width / f)),
    h = Math.max(1, Math.floor(height / f));
  const out = new Float32Array(w * h);
  const bpv = Math.max(1, header.bitpix / 8),
    rowBytes = nx * bpv;
  const scaled = Number.isFinite(header.scl_slope) && header.scl_slope !== 0;
  const slope = scaled ? header.scl_slope : 1;
  const inter = scaled ? header.scl_inter || 0 : 0;
  const base = voxOffset + timepointByteOffset(header, timeIdx);
  const fd = await fs.promises.open(fsPath, 'r');
  const scratch = Buffer.allocUnsafe(Math.min(8 * 1024 * 1024, axis === 'sagittal' ? rowBytes * ny : rowBytes));
  const read = async (position: number, bytes: number) => {
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
    let done = 0;
    while (done < bytes) {
      const r = await fd.read(scratch, done, bytes - done, position + done);
      if (!r.bytesRead) throw new Error('Truncated NIfTI voxel data');
      done += r.bytesRead;
    }
    return new DataView(scratch.buffer, scratch.byteOffset, bytes);
  };
  try {
    for (let oy = 0; oy < h; oy++) {
      if (axis !== 'sagittal') {
        const z = axis === 'axial' ? idx : oy * f;
        const y = axis === 'axial' ? oy * f : idx;
        // Rows larger than the scratch budget are read in tiles.
        for (let first = 0; first < w; ) {
          const count = Math.min(w - first, Math.max(1, Math.floor(scratch.length / (f * bpv))));
          const bytes = ((count - 1) * f + 1) * bpv;
          const view = await read(base + ((z * ny + y) * nx + first * f) * bpv, bytes);
          const typed = leTypedView(scratch, bytes, header);
          for (let x = 0; x < count; x++) {
            const i = x * f;
            out[oy * w + first + x] = typed ? typed[i] * slope + inter : decodeVoxel(scratch, i * bpv, header, view);
          }
          first += count;
        }
      } else {
        // Read bounded slabs within one axial plane, then select the column.
        const rowsPerSlab = Math.max(1, Math.floor(scratch.length / rowBytes));
        for (let firstY = 0; firstY < ny; firstY += rowsPerSlab) {
          const rows = Math.min(rowsPerSlab, ny - firstY);
          if (rowBytes > scratch.length) {
            // Extremely wide data: pread the selected voxel instead of a row.
            for (let y = firstY; y < firstY + rows; y++)
              if (y % f === 0 && y / f < w) {
                const view = await read(base + ((oy * f * ny + y) * nx + idx) * bpv, bpv);
                const typed = leTypedView(scratch, bpv, header);
                out[oy * w + y / f] = typed ? typed[0] * slope + inter : decodeVoxel(scratch, 0, header, view);
              }
          } else {
            const bytes = rows * rowBytes;
            const view = await read(base + (oy * f * ny + firstY) * rowBytes, bytes);
            const typed = leTypedView(scratch, bytes, header);
            for (let y = firstY; y < firstY + rows; y++)
              if (y % f === 0 && y / f < w) {
                const i = (y - firstY) * nx + idx;
                out[oy * w + y / f] = typed ? typed[i] * slope + inter : decodeVoxel(scratch, i * bpv, header, view);
              }
          }
        }
      }
    }
    return out;
  } finally {
    await fd.close();
  }
}

export interface RawLocalSlice {
  data: Uint8Array;
  width: number;
  height: number;
}

/**
 * Same traversal as extractLocalSlice but returns the native little-endian
 * voxel bytes (8/16-bit only). This halves the slice payload for the common
 * int16 MRI/CT case; the client applies scl_slope / scl_inter.
 */
export async function extractLocalSliceRaw(
  fsPath: string,
  header: NiiHeader,
  axis: string,
  idx: number,
  timeIdx = 0,
  factor = 1,
  signal?: AbortSignal,
): Promise<RawLocalSlice | null> {
  const { nx, ny, nz, voxOffset } = header;
  if (!['axial', 'coronal', 'sagittal'].includes(axis)) return null;
  const limit = axis === 'axial' ? nz : axis === 'coronal' ? ny : nx;
  if (!Number.isInteger(idx) || idx < 0 || idx >= limit) return null;
  const bpv = Math.max(1, header.bitpix / 8);
  if (![2, 4, 256, 512].includes(header.datatype) || bpv > 2 || !header.littleEndian) return null;

  const f = Math.max(1, Math.min(32, Math.floor(factor) || 1));
  const width = axis === 'sagittal' ? ny : nx;
  const height = axis === 'axial' ? ny : nz;
  const w = Math.max(1, Math.floor(width / f)),
    h = Math.max(1, Math.floor(height / f));
  const out = new Uint8Array(w * h * bpv);
  const rowBytes = nx * bpv;
  const base = voxOffset + timepointByteOffset(header, timeIdx);
  const fd = await fs.promises.open(fsPath, 'r');
  const scratch = Buffer.allocUnsafe(Math.min(8 * 1024 * 1024, axis === 'sagittal' ? rowBytes * ny : rowBytes));

  const read = async (position: number, bytes: number) => {
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
    let done = 0;
    while (done < bytes) {
      const r = await fd.read(scratch, done, bytes - done, position + done);
      if (!r.bytesRead) throw new Error('Truncated NIfTI voxel data');
      done += r.bytesRead;
    }
  };
  const copyVoxel = (src: number, dstIndex: number) => {
    const dst = dstIndex * bpv;
    for (let b = 0; b < bpv; b++) out[dst + b] = scratch[src + b];
  };

  try {
    for (let oy = 0; oy < h; oy++) {
      if (axis !== 'sagittal') {
        const z = axis === 'axial' ? idx : oy * f;
        const y = axis === 'axial' ? oy * f : idx;
        for (let first = 0; first < w; ) {
          const count = Math.min(w - first, Math.max(1, Math.floor(scratch.length / (f * bpv))));
          const bytes = ((count - 1) * f + 1) * bpv;
          await read(base + ((z * ny + y) * nx + first * f) * bpv, bytes);
          if (f === 1) {
            out.set(scratch.subarray(0, count * bpv), (oy * w + first) * bpv);
          } else {
            for (let x = 0; x < count; x++) copyVoxel(x * f * bpv, oy * w + first + x);
          }
          first += count;
        }
      } else {
        const rowsPerSlab = Math.max(1, Math.floor(scratch.length / rowBytes));
        for (let firstY = 0; firstY < ny; firstY += rowsPerSlab) {
          const rows = Math.min(rowsPerSlab, ny - firstY);
          if (rowBytes > scratch.length) {
            for (let y = firstY; y < firstY + rows; y++)
              if (y % f === 0 && y / f < w) {
                await read(base + ((oy * f * ny + y) * nx + idx) * bpv, bpv);
                copyVoxel(0, oy * w + y / f);
              }
          } else {
            await read(base + (oy * f * ny + firstY) * rowBytes, rows * rowBytes);
            for (let y = firstY; y < firstY + rows; y++)
              if (y % f === 0 && y / f < w) {
                copyVoxel(((y - firstY) * nx + idx) * bpv, oy * w + y / f);
              }
          }
        }
      }
    }
    return { data: out, width: w, height: h };
  } finally {
    await fd.close();
  }
}

export async function extractCoronalSliceFromRange(
  fsPath: string,
  header: NiiHeader,
  idx: number,
  timeIdx = 0,
): Promise<Float32Array | null> {
  return extractLocalSlice(fsPath, header, 'coronal', idx, timeIdx);
}

export async function extractSagittalSliceFromRange(
  fsPath: string,
  header: NiiHeader,
  idx: number,
  timeIdx = 0,
): Promise<Float32Array | null> {
  return extractLocalSlice(fsPath, header, 'sagittal', idx, timeIdx);
}

export function sampleSlice(data: Float32Array, w: number, h: number, factor: number): Float32Array {
  if (factor <= 1) return data;
  const nw = Math.max(1, Math.floor(w / factor)),
    nh = Math.max(1, Math.floor(h / factor));
  const out = new Float32Array(nw * nh);
  for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) out[y * nw + x] = data[y * factor * w + x * factor];
  return out;
}

export function extractPreviewSlices(
  rawData: Uint8Array,
  header: NiiHeader,
): { axial: Float32Array; coronal: Float32Array; sagittal: Float32Array } | null {
  const axial = extractSingleSlice(rawData, header, 'axial', Math.floor(header.nz / 2));
  const coronal = extractSingleSlice(rawData, header, 'coronal', Math.floor(header.ny / 2));
  const sagittal = extractSingleSlice(rawData, header, 'sagittal', Math.floor(header.nx / 2));
  return axial && coronal && sagittal ? { axial, coronal, sagittal } : null;
}

export function extractSingleSlice(
  rawData: Uint8Array,
  header: NiiHeader,
  axis: string,
  idx: number,
  timeIdx = 0,
): Float32Array | null {
  const { nx, ny, nz, voxOffset } = header;
  if (!['axial', 'coronal', 'sagittal'].includes(axis)) return null;
  const limit = axis === 'axial' ? nz : axis === 'coronal' ? ny : nx;
  if (!Number.isInteger(idx) || idx < 0 || idx >= limit) return null;
  const bpv = header.bitpix / 8;
  const start = voxOffset + timepointByteOffset(header, timeIdx);
  if (start < 0 || start + nx * ny * nz * bpv > rawData.length) return null;
  const view = new DataView(rawData.buffer, rawData.byteOffset, rawData.byteLength);
  const width = axis === 'sagittal' ? ny : nx;
  const height = axis === 'axial' ? ny : nz;
  const first = axis === 'axial' ? idx * nx * ny : axis === 'coronal' ? idx * nx : idx;
  const rowStep = axis === 'axial' ? nx : nx * ny;
  const colStep = axis === 'sagittal' ? nx : 1;
  const slice = new Float32Array(width * height);
  for (let row = 0; row < height; row++) {
    const base = first + row * rowStep;
    for (let col = 0; col < width; col++) {
      slice[row * width + col] = decodeVoxel(rawData, start + (base + col * colStep) * bpv, header, view);
    }
  }
  return slice;
}

export function downsampleSlice(
  data: Float32Array,
  w: number,
  h: number,
  factor: number,
): { data: Float32Array; w: number; h: number } {
  const nw = Math.max(1, Math.floor(w / factor));
  const nh = Math.max(1, Math.floor(h / factor));
  const out = new Float32Array(nw * nh);
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      let sum = 0;
      let count = 0;
      const sy0 = y * factor;
      const sx0 = x * factor;
      const sy1 = Math.min(h, (y + 1) * factor);
      const sx1 = Math.min(w, (x + 1) * factor);
      for (let sy = sy0; sy < sy1; sy++) {
        for (let sx = sx0; sx < sx1; sx++) {
          sum += data[sy * w + sx];
          count++;
        }
      }
      out[y * nw + x] = count > 0 ? sum / count : 0;
    }
  }
  return { data: out, w: nw, h: nh };
}
