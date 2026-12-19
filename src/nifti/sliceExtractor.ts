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

const littleEndianHost = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

/** Little-endian typed view over the scratch buffer, or null for DataView. */
function leTypedView(
  scratch: Buffer,
  bytes: number,
  header: NiiHeader,
): Uint8Array | Int8Array | Int16Array | Uint16Array | Int32Array | Uint32Array | Float32Array | Float64Array | null {
  if (!header.littleEndian || !littleEndianHost) return null;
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

/** A sampled preview keeps complete horizontal rows. A later fine request can
 * copy those rows into its result and read only the missing z positions. */
export interface PlaneRows {
  planes: Array<Uint8Array | Float32Array>;
  rowStep: number;
}

interface LocalPlaneOptions {
  count: number;
  rowStep: number;
  colStep: number;
  raw: boolean;
  previous?: PlaneRows;
}

export function supportsRawSlice(h: NiiHeader): boolean {
  return h.littleEndian && [2, 4, 256, 512].includes(h.datatype);
}

/**
 * Read adjacent slices using one read-only handle. A coronal tile is a run of
 * consecutive rows in one z plane. Sagittal tiles gather neighbouring columns
 * from a contiguous slab that can span multiple z planes. Tiling bounds both
 * memory and work between cancellation checks even for unusually wide files.
 */
export async function readLocalPlanes(
  fsPath: string,
  h: NiiHeader,
  axis: string,
  first: number,
  timeIdx: number,
  { count, rowStep, colStep, raw, previous }: LocalPlaneOptions,
  signal?: AbortSignal,
): Promise<PlaneRows | null> {
  const { nx, ny, nz, voxOffset } = h;
  const bpv = h.bytesPerVoxel || h.bitpix / 8;
  const axial = axis === 'axial',
    sagittal = axis === 'sagittal';
  const limit = axial ? nz : sagittal ? nx : axis === 'coronal' ? ny : 0;
  if (
    !Number.isInteger(rowStep) ||
    rowStep < 1 ||
    !Number.isInteger(colStep) ||
    colStep < 1 ||
    !Number.isInteger(first) ||
    first < 0 ||
    first + count > limit ||
    !Number.isInteger(count) ||
    count < 1 ||
    (axial && count !== 1) ||
    !Number.isInteger(timeIdx) ||
    timeIdx < 0 ||
    timeIdx >= (h.nt || 1) ||
    (raw && !supportsRawSlice(h))
  )
    return null;
  signal?.throwIfAborted();
  const width = Math.max(1, Math.floor((sagittal ? ny : nx) / colStep));
  const height = Math.max(1, Math.floor((axial ? ny : nz) / rowStep));
  // Input distances in voxels. Output coordinates always advance by one.
  const strideX = (sagittal ? nx : 1) * colStep;
  const strideY = (axial ? nx : nx * ny) * rowStep;
  const across = axial ? nx * ny : sagittal ? 1 : nx;
  const start = voxOffset + timepointByteOffset(h, timeIdx) + first * across * bpv;
  const scaled = Number.isFinite(h.scl_slope) && h.scl_slope !== 0;
  const slope = scaled ? h.scl_slope : 1;
  const inter = scaled ? h.scl_inter || 0 : 0;
  const fd = await fs.promises.open(fsPath, 'r');
  try {
    // Validate the requested frame before allocating any output planes.
    const { size } = await fd.stat();
    signal?.throwIfAborted();
    if (voxOffset + (timeIdx + 1) * nx * ny * nz * bpv > size) throw new Error('Truncated NIfTI voxel data');
    const planes = Array.from({ length: count }, () =>
      raw ? new Uint8Array(width * height * bpv) : new Float32Array(width * height),
    );
    const targets = planes.map((p) => (raw && bpv === 2 ? new Uint16Array(p.buffer) : p));
    const contiguous = strideY === width * strideX;
    // A few independent positioned reads hide per-call latency on warm files.
    // Four small coronal reads or two 1 MiB slabs never queue an entire stack.
    const lanes = axial ? 1 : sagittal ? 2 : 4;
    const cap = (1024 * 1024) / bpv;
    const perRead = Math.min(count, 1 + Math.floor((cap - 1) / across));
    const spread = (perRead - 1) * across;
    const runWidth = contiguous ? width * height : width;
    const maxSamples = Math.min(runWidth, 1 + Math.floor((cap - 1 - spread) / strideX));
    const scratchBytes = ((maxSamples - 1) * strideX + spread + 1) * bpv;
    const reusable =
      previous && previous.planes.length === count && previous.rowStep > rowStep && previous.rowStep % rowStep === 0
        ? previous
        : undefined;

    const tiles = function* () {
      const length = width * (raw ? bpv : 1);
      const reuseEvery = reusable ? reusable.rowStep / rowStep : Infinity;
      for (let y = 0; y < height; ) {
        const earlier = y / reuseEvery;
        if (reusable && Number.isInteger(earlier) && (earlier + 1) * length <= reusable.planes[0].length) {
          for (let p = 0; p < count; p++) {
            planes[p].set(reusable.planes[p].subarray(earlier * length, (earlier + 1) * length), y * length);
          }
          y++;
          continue;
        }
        // Axial rows and sagittal columns continue with the same stride on
        // the next row. Do not merge across sampled or already resident rows.
        const rows = contiguous ? Math.min(height - y, reuseEvery - (y % reuseEvery)) : 1;
        for (let p = 0; p < count; p += perRead) {
          const n = Math.min(perRead, count - p);
          for (let x = 0; x < width * rows; x += maxSamples) {
            const samples = Math.min(maxSamples, width * rows - x);
            const position = start + (y * strideY + x * strideX + p * across) * bpv;
            const bytes = ((samples - 1) * strideX + (n - 1) * across + 1) * bpv;
            yield { p, n, dest: y * width + x, samples, position, bytes };
          }
        }
        y += rows;
      }
    };

    const queue = tiles();
    let failed = false;
    const read = async () => {
      const scratch = Buffer.allocUnsafe(scratchBytes);
      const view = new DataView(scratch.buffer, scratch.byteOffset, scratch.length);
      const typed = raw
        ? bpv === 2
          ? new Uint16Array(scratch.buffer, scratch.byteOffset, scratchBytes / 2)
          : scratch
        : leTypedView(scratch, scratchBytes, h);
      try {
        while (!failed) {
          signal?.throwIfAborted();
          const next = queue.next();
          if (next.done) return;
          const { p, n, dest, samples, position, bytes } = next.value;
          let offset = 0;
          while (offset < bytes) {
            const { bytesRead } = await fd.read(scratch, offset, bytes - offset, position + offset);
            signal?.throwIfAborted();
            if (!bytesRead) throw new Error('Truncated NIfTI voxel data');
            offset += bytesRead;
          }
          for (let k = 0; k < n; k++) {
            const out = targets[p + k],
              base = k * across;
            if (!typed) {
              for (let i = 0; i < samples; i++)
                out[dest + i] = decodeVoxel(scratch, (base + i * strideX) * bpv, h, view);
            } else if (raw || (slope === 1 && inter === 0)) {
              if (strideX === 1) out.set(typed.subarray(base, base + samples), dest);
              else for (let i = 0; i < samples; i++) out[dest + i] = typed[base + i * strideX];
            } else {
              for (let i = 0; i < samples; i++) out[dest + i] = typed[base + i * strideX] * slope + inter;
            }
          }
        }
      } catch (err) {
        failed = true;
        throw err;
      }
    };
    const jobs = Array.from(
      { length: Math.min(lanes, contiguous && !reusable ? Math.ceil((width * height) / maxSamples) : height) },
      read,
    );
    // Do not close the descriptor until every concurrent read has settled.
    const results = await Promise.allSettled(jobs);
    for (const result of results) if (result.status === 'rejected') throw result.reason;
    return { planes, rowStep };
  } finally {
    await fd.close();
  }
}

export async function extractLocalSlice(
  fsPath: string,
  header: NiiHeader,
  axis: string,
  idx: number,
  timeIdx = 0,
  factor = 1,
  signal?: AbortSignal,
): Promise<Float32Array | null> {
  const step = Math.max(1, Math.min(32, Math.floor(factor) || 1));
  const result = await readLocalPlanes(
    fsPath,
    header,
    axis,
    idx,
    timeIdx,
    { count: 1, rowStep: step, colStep: step, raw: false },
    signal,
  );
  return result ? (result.planes[0] as Float32Array) : null;
}

export interface RawLocalSlice {
  data: Uint8Array;
  width: number;
  height: number;
}

/** Preserve native 8/16-bit little-endian bit patterns for the raw relay. */
export async function extractLocalSliceRaw(
  fsPath: string,
  header: NiiHeader,
  axis: string,
  idx: number,
  timeIdx = 0,
  factor = 1,
  signal?: AbortSignal,
): Promise<RawLocalSlice | null> {
  const step = Math.max(1, Math.min(32, Math.floor(factor) || 1));
  const result = await readLocalPlanes(
    fsPath,
    header,
    axis,
    idx,
    timeIdx,
    { count: 1, rowStep: step, colStep: step, raw: true },
    signal,
  );
  if (!result) return null;
  return {
    data: result.planes[0] as Uint8Array,
    width: Math.max(1, Math.floor((axis === 'sagittal' ? header.ny : header.nx) / step)),
    height: Math.max(1, Math.floor((axis === 'axial' ? header.ny : header.nz) / step)),
  };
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
