import type { NiiHeader } from '../nii-parser';
import type { Axis, TypedArray } from './types';

// Identity, not byte length. Equal-sized reloads, new LOD grids and time
// points must never alias. IDs do not retain the full source allocation.
const ids = new WeakMap<object, number>();
let nextId = 0;
export function objectId(value: object): number {
  let id = ids.get(value);
  if (id === undefined) ids.set(value, (id = ++nextId));
  return id;
}

/** O(1) lookup/refresh, capped by bytes and count (including tiny planes). */
export class PlaneCache {
  private readonly entries = new Map<string, { data: Float32Array; predicted: boolean }>();
  private readonly direction = new Map<string, number>();
  private bytes = 0;
  private hits = 0;
  private misses = 0;
  private waste = 0;

  constructor(
    private readonly maxBytes: number,
    private readonly maxCount: number,
  ) {}

  getStats() {
    return { hits: this.hits, misses: this.misses, waste: this.waste, bytes: this.bytes, planes: this.entries.size };
  }

  clear(): void {
    this.entries.clear();
    this.direction.clear();
    this.bytes = 0;
  }

  get(key: string): Float32Array | undefined {
    const hit = this.entries.get(key);
    if (!hit) {
      this.misses++;
      return;
    }
    this.hits++;
    hit.predicted = false;
    this.entries.delete(key);
    this.entries.set(key, hit);
    return hit.data;
  }

  put(key: string, data: Float32Array, predicted = false): void {
    const size = data.buffer.byteLength;
    if (size > this.maxBytes || this.maxCount < 1) return;
    const prior = this.entries.get(key);
    if (prior) {
      this.entries.delete(key);
      this.bytes -= prior.data.buffer.byteLength;
    }
    while (this.entries.size && (this.bytes + size > this.maxBytes || this.entries.size >= this.maxCount)) {
      const [oldKey, old] = this.entries.entries().next().value!;
      this.entries.delete(oldKey);
      this.bytes -= old.data.buffer.byteLength;
      if (old.predicted) this.waste++;
    }
    this.entries.set(key, { data, predicted });
    this.bytes += size;
  }

  /** Returned arrays are immutable. Recoloring or panning reuses the plane.
   *  Sagittal reads stride by nx through memory. Gather adjacent columns
   *  from the same cache lines in one pass while scrolling in either direction. */
  read(src: TypedArray, h: NiiHeader, axis: Axis, idx: number, t: number, slope: number, inter: number): Float32Array {
    const { nx, ny, nz } = h;
    const frame = nx * ny * nz;
    const base = t * frame;
    const size = axis === 'axial' ? nz : axis === 'coronal' ? ny : nx;
    if (idx < 0 || idx >= size || base < 0 || src.length < base + frame) return new Float32Array(0);
    const prefix = `${objectId(src)}:${nx}:${ny}:${nz}:${slope}:${inter}:${t}:${axis}:`;
    const key = prefix + idx;
    let step = 0;
    if (axis === 'sagittal') {
      const prev = this.direction.get(prefix);
      if (prev !== undefined) step = idx - prev;
      if (this.direction.size >= 16 && prev === undefined) this.direction.clear();
      this.direction.set(prefix, idx);
    }
    const cached = this.get(key);
    if (cached) return cached;
    const length = axis === 'axial' ? nx * ny : axis === 'coronal' ? nx * nz : ny * nz;
    const out = new Float32Array(length);
    const scaled = slope !== 1 || inter !== 0;
    if (axis === 'axial') {
      const start = base + idx * nx * ny;
      if (!scaled) out.set(src.subarray(start, start + length));
      else for (let i = 0; i < length; ++i) out[i] = src[start + i] * slope + inter;
    } else if (axis === 'coronal') {
      for (let z = 0; z < nz; z++) {
        const start = base + (z * ny + idx) * nx,
          row = z * nx;
        if (!scaled) for (let i = 0; i < nx; ++i) out[row + i] = src[start + i];
        else for (let i = 0; i < nx; ++i) out[row + i] = src[start + i] * slope + inter;
      }
    } else {
      // Only speculate after a real short movement. Keep jumps, oversized
      // images and isolated requests to one plane. Store the demand read last.
      const end = idx + step;
      if (
        step !== 0 &&
        Math.abs(step) <= 2 &&
        end >= 0 &&
        end < nx &&
        length <= 512 * 1024 &&
        this.maxCount >= 2 &&
        length * 8 <= this.maxBytes &&
        !this.entries.has(prefix + end)
      ) {
        const next = new Float32Array(length);
        if (!scaled) {
          for (let i = 0, k = base + idx; i < length; i++, k += nx) {
            out[i] = src[k];
            next[i] = src[k + step];
          }
        } else {
          for (let i = 0, k = base + idx; i < length; i++, k += nx) {
            out[i] = src[k] * slope + inter;
            next[i] = src[k + step] * slope + inter;
          }
        }
        this.put(prefix + end, next, true);
      } else if (!scaled) {
        for (let i = 0, k = base + idx; i < length; i++, k += nx) out[i] = src[k];
      } else {
        for (let i = 0, k = base + idx; i < length; i++, k += nx) out[i] = src[k] * slope + inter;
      }
    }
    this.put(key, out);
    return out;
  }
}
