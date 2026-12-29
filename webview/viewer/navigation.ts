import type { NiiHeader } from '../../src/nifti/headerParser';
import type { Axis } from './types';

type Geometry = Pick<NiiHeader, 'nx' | 'ny' | 'nz'> & { nt?: number };
export interface NavigationVolume {
  time?: number;
  /** Only a scan prefix may have fewer rows than outNz. */
  rows?: number;
  factor: number;
  outNx: number;
  outNy: number;
  outNz: number;
  data: Float32Array;
}

/** Samples (x*f,y*f,z*f) in scaled units at a single identified time point. */
export function readNavigationVolume(
  msg: Omit<NavigationVolume, 'data'> & { data: unknown },
  h: Geometry,
): NavigationVolume | undefined {
  const { factor, outNx, outNy, outNz, data, time = 0, rows = outNz } = msg;
  if (!Number.isSafeInteger(time) || time < 0 || time >= (h.nt || 1)) return;
  const size = (n: number) => Math.max(1, Math.floor(n / factor));
  if (
    ![2, 4, 8, 16, 32].includes(factor) ||
    outNx !== size(h.nx) ||
    outNy !== size(h.ny) ||
    outNz !== size(h.nz) ||
    !(data instanceof ArrayBuffer) ||
    !Number.isSafeInteger(rows) ||
    rows <= 0 ||
    rows > outNz ||
    (rows < outNz && data.byteLength > 192 * 1024) ||
    4 * outNx * outNy * outNz > 3 * 1024 * 1024 ||
    data.byteLength !== 4 * outNx * outNy * rows
  )
    return;
  return { time, factor, outNx, outNy, outNz, rows, data: new Float32Array(data) };
}

/** Interpolate along the moving axis only. Never put this frame in the exact plane cache. */
export function navigationSlice(nav: NavigationVolume, axis: Axis, index: number, time: number) {
  if (time !== (nav.time ?? 0) || !Number.isInteger(index) || index < 0) return;
  const { factor, outNx: nx, outNy: ny, outNz: nz, data: src } = nav;
  const axial = axis === 'axial',
    sagittal = axis === 'sagittal';
  const width = sagittal ? ny : nx,
    height = axial ? ny : nz;
  const stride = axial ? nx * ny : sagittal ? 1 : nx;
  const step = sagittal ? nx : 1,
    row = axial ? nx : nx * ny;
  const pos = Math.min(index / factor, (axial ? nz : sagittal ? nx : ny) - 1);
  const lo = Math.floor(pos),
    alpha = pos - lo;
  const rows = nav.rows ?? nz;
  if (axial && Math.ceil(pos) >= rows) return;
  const validHeight = axial ? height : rows;
  const data = new Float32Array(width * height);
  if (validHeight < height) data.fill(NaN, validHeight * width);
  let dst = 0;
  for (let y = 0; y < validHeight; y++) {
    let offset = lo * stride + y * row;
    for (let x = 0; x < width; x++, offset += step) {
      const v = src[offset];
      data[dst++] = alpha ? v * (1 - alpha) + src[offset + stride] * alpha : v;
    }
  }
  return {
    index,
    time,
    data,
    width,
    height,
    factor,
    scannedRows: validHeight < height ? validHeight : undefined,
    approximate: true,
  };
}

/** Recent timepoints from the active relay. Time is scoped to a single
 * route object, so reopening a modified source cannot reuse old voxels. */
export class NavigationCache {
  private route?: object;
  private readonly grids = new Map<number, NavigationVolume>();
  private bytes = 0;

  constructor(
    private readonly maxBytes = 12 * 1024 * 1024,
    private readonly maxFrames = 8,
  ) {}

  private select(route: object) {
    if (this.route === route) return;
    this.clear();
    this.route = route;
  }

  clear() {
    this.route = undefined;
    this.grids.clear();
    this.bytes = 0;
  }

  get(route: object, t: number) {
    this.select(route);
    const grid = this.grids.get(t);
    if (grid) {
      this.grids.delete(t);
      this.grids.set(t, grid);
    }
    return grid;
  }

  set(route: object, grid: NavigationVolume) {
    this.select(route);
    if (grid.rows !== grid.outNz || grid.data.byteLength > this.maxBytes) return;
    const time = grid.time ?? 0;
    this.bytes -= this.grids.get(time)?.data.byteLength ?? 0;
    this.grids.delete(time);
    this.grids.set(time, grid);
    this.bytes += grid.data.byteLength;
    while (this.bytes > this.maxBytes || this.grids.size > this.maxFrames) {
      const oldest = this.grids.keys().next().value!;
      this.bytes -= this.grids.get(oldest)!.data.byteLength;
      this.grids.delete(oldest);
    }
  }
}
