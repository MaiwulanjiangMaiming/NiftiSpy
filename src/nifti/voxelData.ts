import type { NiiHeader } from './headerParser';

const types = {
  2: Uint8Array,
  4: Int16Array,
  8: Int32Array,
  16: Float32Array,
  64: Float64Array,
  256: Int8Array,
  512: Uint16Array,
  768: Uint32Array,
};
export type VoxelArray = InstanceType<(typeof types)[keyof typeof types]>;
const littleHost = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

/** Single byte-range contract for complete scalar images, including every timepoint. */
export function volumeLayout(h: NiiHeader, available: number, offset = h.voxOffset) {
  const ctor = types[h.datatype as keyof typeof types];
  if (!ctor || ctor.BYTES_PER_ELEMENT !== h.bytesPerVoxel)
    throw new Error('Unsupported or inconsistent voxel datatype: ' + h.datatype);
  const dims = [h.nx, h.ny, h.nz, h.nt ?? 1];
  if (!dims.every((v) => Number.isSafeInteger(v) && v > 0) || (h.nu ?? 1) > 1)
    throw new Error('Expected a scalar 3D or 4D volume');
  const count = dims.reduce((a, b) => a * b, 1);
  const bytes = count * ctor.BYTES_PER_ELEMENT;
  if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(bytes) || bytes > available - offset) {
    throw new Error(
      `Truncated or invalid voxel data (expected ${bytes} bytes at offset ${offset}, received ${available})`,
    );
  }
  return { ctor, count, bytes };
}

/** Keep native precision. Only the final decoder may consume an exclusively
 * owned, voxel-only buffer. Borrowed previews and file-backed bytes stay
 * unchanged even if a byte swap or an alignment copy is necessary. */
export function volumeView(
  raw: Uint8Array,
  h: NiiHeader,
  offset = h.voxOffset,
  ownership: 'borrowed' | 'owned' = 'borrowed',
): VoxelArray {
  const { ctor, count, bytes } = volumeLayout(h, raw.byteLength, offset);
  const start = raw.byteOffset + offset;
  const width = ctor.BYTES_PER_ELEMENT;
  const swap = width > 1 && (h.littleEndian !== false) !== littleHost;
  if (!swap && start % width === 0) return new ctor(raw.buffer as ArrayBuffer, start, count);
  const copy =
    ownership === 'owned' && start === 0 && raw.buffer instanceof ArrayBuffer && raw.buffer.byteLength === bytes
      ? new Uint8Array(raw.buffer)
      : new Uint8Array(raw.subarray(offset, offset + bytes));
  if (swap) {
    for (let base = 0; base < bytes; base += width) {
      for (let i = 0; i < width / 2; i++) {
        const other = base + width - 1 - i;
        const b = copy[base + i];
        copy[base + i] = copy[other];
        copy[other] = b;
      }
    }
  }
  return new ctor(copy.buffer);
}

export function sampleRange(data: VoxelArray, h: NiiHeader): { min: number; max: number } {
  const slope = h.scl_slope || 1;
  const inter = h.scl_slope ? h.scl_inter || 0 : 0;
  return sampleValueRange(data.length, h, (i) => data[i] * slope + inter);
}

/** Keep the same set of sample locations in typed, packed and byte-swapped paths. */
export function sampleValueRange(
  length: number,
  h: NiiHeader,
  at: (index: number) => number,
): { min: number; max: number } {
  let min = Infinity,
    max = -Infinity;
  const frame = h.nx * h.ny * h.nz;
  const step = Math.max(1, Math.floor(length / 100000));
  for (let base = 0; base < length; base += frame) {
    for (let i = base; i < base + frame; i += step) {
      const v = at(i);
      if (!Number.isFinite(v)) continue;
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  if (!Number.isFinite(min)) return { min: 0, max: 1 };
  return { min, max: max === min ? min + 1 : max };
}
