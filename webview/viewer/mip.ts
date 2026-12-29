import type { TypedArray } from './types';
import type { NiiHeader } from '../nii-parser';

export interface MipResult {
  data: Float32Array;
  w: number;
  h: number;
}

// ── 3x3 row-major helpers for the MIP virtual trackball ──────────────────

export function rotAxisAngle(ax: number, ay: number, az: number, angle: number): number[] {
  const n = Math.hypot(ax, ay, az) || 1;
  const x = ax / n,
    y = ay / n,
    z = az / n;
  const c = Math.cos(angle),
    s = Math.sin(angle),
    t = 1 - c;
  return [
    t * x * x + c,
    t * x * y - s * z,
    t * x * z + s * y,
    t * x * y + s * z,
    t * y * y + c,
    t * y * z - s * x,
    t * x * z - s * y,
    t * y * z + s * x,
    t * z * z + c,
  ];
}

export function mul3(a: number[], b: number[]): number[] {
  const o = new Array<number>(9).fill(0);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      o[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
    }
  }
  return o;
}

export interface MipSettings {
  header: Pick<NiiHeader, 'nx' | 'ny' | 'nz' | 'dx' | 'dy' | 'dz'>;
  dataSlope: number;
  dataInter: number;
  globalMin: number;
}
export interface MipView extends MipSettings {
  volumeData: TypedArray;
}

// Downsample by assigning every voxel centre to an output cell. Sampling
// only one ray per output pixel would lose thin structures in large images.
// For enlarged axes use the nearest source centre without mixing labels.
function projectionBins(src: number, out: number) {
  const begin = new Uint32Array(out);
  const end = new Uint32Array(out);
  for (let i = 0; i < out; i++) {
    if (src > out) {
      begin[i] = Math.ceil((i * src) / out - 0.5);
      end[i] = Math.ceil(((i + 1) * src) / out - 0.5);
    } else {
      begin[i] = Math.floor(((i + 0.5) * src) / out);
      end[i] = begin[i] + 1;
    }
  }
  return { begin, end };
}

// Cast through voxel centres in physical space. Rays run in increasing
// source-z order (reversing a ray does not change a maximum). That lets
// independent slabs be transferred without copying the entire 4D image.
export class MipProjection {
  readonly result: MipResult;
  private readonly rays: Float64Array;
  private readonly pix: number;
  private readonly stepLimit: number;
  private readonly wx: number;
  private readonly wy: number;
  private readonly wz: number;
  private readonly direct: boolean;
  private readonly columns?: Float32Array;
  private readonly bins?: { x: ReturnType<typeof projectionBins>; y: ReturnType<typeof projectionBins> };
  constructor(
    private readonly rot: number[],
    interactive: boolean,
    private readonly view: MipSettings,
  ) {
    const { nx, ny, nz, dx, dy, dz } = view.header;
    const ext = (i: number) =>
      nx * dx * Math.abs(rot[i]) + ny * dy * Math.abs(rot[i + 1]) + nz * dz * Math.abs(rot[i + 2]);
    const u = ext(0),
      v = ext(3);
    const size = interactive ? 144 : 448;
    const pix = (this.pix = Math.max(Math.min(dx, dy, dz), u / size, v / size));
    const w = Math.max(1, Math.min(size, Math.ceil(u / pix - 1e-9)));
    const h = Math.max(1, Math.min(size, Math.ceil(v / pix - 1e-9)));
    const data = new Float32Array(w * h);
    data.fill(-Infinity);
    this.result = { w, h, data };
    const dir = rot[8] < 0 ? -1 : 1;
    this.wx = (dir * rot[6]) / dx;
    this.wy = (dir * rot[7]) / dy;
    this.wz = (dir * rot[8]) / dz;
    this.stepLimit = interactive ? 56 : Infinity;
    this.direct =
      !interactive &&
      rot[0] === 1 &&
      rot[4] === 1 &&
      rot[8] === 1 &&
      rot[1] === 0 &&
      rot[2] === 0 &&
      rot[3] === 0 &&
      rot[5] === 0 &&
      rot[6] === 0 &&
      rot[7] === 0;
    if (this.direct && (w !== nx || h !== ny)) {
      this.bins = { x: projectionBins(nx, w), y: projectionBins(ny, h) };
      // Collapse z at native resolution before resampling once. For very
      // large planes avoid an unbounded extra allocation and pool each slab.
      if (nx * ny <= 1024 ** 2) this.columns = new Float32Array(nx * ny).fill(-Infinity);
    }
    this.rays = new Float64Array(this.direct ? 0 : w * h * 7);
  }

  prepare(start: number, end: number): void {
    if (this.direct) return;
    const { nx, ny, nz, dx, dy, dz } = this.view.header;
    const { w, h } = this.result;
    const { rot: r, wx, wy, wz, pix, rays } = this;
    for (let p = start; p < end; p++) {
      const u = ((p % w) - (w - 1) / 2) * pix,
        v = (Math.floor(p / w) - (h - 1) / 2) * pix;
      const x = (u * r[0] + v * r[3]) / dx + nx / 2;
      const y = (u * r[1] + v * r[4]) / dy + ny / 2;
      const z = (u * r[2] + v * r[5]) / dz + nz / 2;
      let t0 = -Infinity,
        t1 = Infinity;
      for (let axis = 0; axis < 3; axis++) {
        const origin = axis === 0 ? x : axis === 1 ? y : z,
          velocity = axis === 0 ? wx : axis === 1 ? wy : wz;
        const length = axis === 0 ? nx : axis === 1 ? ny : nz;
        if (Math.abs(r[6 + axis]) < 1e-12) {
          if (origin < 0 || origin >= length) {
            t1 = -Infinity;
            break;
          }
        } else {
          const a = -origin / velocity,
            b = (length - origin) / velocity;
          t0 = Math.max(t0, Math.min(a, b));
          t1 = Math.min(t1, Math.max(a, b));
        }
      }
      if (!(t1 > t0)) continue;
      // Sample the entire intersection, including negative t. In the
      // settled view, advance by at most one voxel along the fastest axis.
      const n = Math.max(
        1,
        Math.min(this.stepLimit, Math.ceil((t1 - t0) * Math.max(Math.abs(wx), Math.abs(wy), wz) - 1e-9)),
      );
      const step = (t1 - t0) / n,
        first = t0 + step * 0.5,
        k = p * 7;
      rays[k] = x + wx * first;
      rays[k + 1] = y + wy * first;
      rays[k + 2] = z + wz * first;
      rays[k + 3] = wx * step;
      rays[k + 4] = wy * step;
      rays[k + 5] = wz * step;
      rays[k + 6] = n;
    }
  }

  accumulate(src: TypedArray, startZ: number, start: number, end: number): void {
    const { nx, ny } = this.view.header;
    const { dataSlope: s, dataInter: b } = this.view;
    const { data } = this.result;
    const area = nx * ny;
    if (this.bins && !this.columns) {
      this.pool(src, s, b, start, end);
      return;
    }
    if (this.direct) {
      const out = this.columns ?? data;
      if (this.columns) {
        // A cooperative projection partitions work by output pixel ranges.
        // Map them to disjoint source ranges covering the whole plane.
        start = Math.floor((start * area) / data.length);
        end = Math.floor((end * area) / data.length);
      }
      for (let offset = 0; offset < src.length; offset += area) {
        for (let p = start; p < end; p++) {
          const value = src[offset + p] * s + b;
          if (value > out[p] && Number.isFinite(value)) out[p] = value;
        }
      }
      return;
    }
    const endZ = startZ + src.length / area;
    const r = this.rays;
    for (let p = start; p < end; p++) {
      const k = p * 7;
      let n = r[k + 6],
        z = r[k + 2];
      if (!n || z >= endZ) continue;
      let x = r[k],
        y = r[k + 1],
        best = data[p];
      const sx = r[k + 3],
        sy = r[k + 4],
        sz = r[k + 5];
      while (n > 0 && z < endZ) {
        const ix = Math.min(nx - 1, Math.max(0, x | 0)),
          iy = Math.min(ny - 1, Math.max(0, y | 0));
        const value = src[((z | 0) - startZ) * area + iy * nx + ix] * s + b;
        if (value > best && Number.isFinite(value)) best = value;
        x += sx;
        y += sy;
        z += sz;
        n--;
      }
      data[p] = best;
      r[k] = x;
      r[k + 1] = y;
      r[k + 2] = z;
      r[k + 6] = n;
    }
  }

  private pool(src: TypedArray, s: number, b: number, start: number, end: number) {
    const { nx, ny } = this.view.header;
    const area = nx * ny;
    const { data } = this.result;
    if (!this.bins) return;
    const { x, y } = this.bins;
    const w = this.result.w;
    for (let offset = 0; offset < src.length; offset += area) {
      for (let row = Math.floor(start / w); row * w < end; row++) {
        const base = row * w;
        const left = Math.max(0, start - base);
        const right = Math.min(w, end - base);
        for (let sy = y.begin[row]; sy < y.end[row]; sy++) {
          const off = offset + sy * nx;
          for (let col = left; col < right; col++) {
            let best = data[base + col];
            for (let sx = x.begin[col]; sx < x.end[col]; sx++) {
              const value = src[off + sx] * s + b;
              if (value > best && Number.isFinite(value)) best = value;
            }
            data[base + col] = best;
          }
        }
      }
    }
  }

  finish(): MipResult {
    const { data } = this.result;
    if (this.columns) this.pool(this.columns, 1, 0, 0, data.length);
    for (let k = 0; k < data.length; k++) if (data[k] === -Infinity) data[k] = this.view.globalMin;
    return this.result;
  }
}

export function computeMIP(rot: number[], interactive: boolean, view: MipView): MipResult {
  const projection = new MipProjection(rot, interactive, view);
  const n = projection.result.data.length;
  projection.prepare(0, n);
  projection.accumulate(view.volumeData, 0, 0, n);
  return projection.finish();
}
