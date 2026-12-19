import type { NiiHeader } from '../../src/nifti/headerParser';
import type { Axis } from './types';

type Geometry = Pick<NiiHeader, 'nx' | 'ny' | 'nz'>;
export interface NavigationVolume {
  factor: number;
  outNx: number;
  outNy: number;
  outNz: number;
  data: Float32Array;
}

/** GzipScan samples (x*f,y*f,z*f) in scaled units, only at t=0. */
export function readNavigationVolume(
  msg: Omit<NavigationVolume, 'data'> & { data: unknown },
  h: Geometry,
): NavigationVolume | undefined {
  const { factor, outNx, outNy, outNz, data } = msg;
  const size = (n: number) => Math.max(1, Math.floor(n / factor));
  if (
    ![2, 4, 8, 16, 32].includes(factor) ||
    outNx !== size(h.nx) ||
    outNy !== size(h.ny) ||
    outNz !== size(h.nz) ||
    !(data instanceof ArrayBuffer) ||
    data.byteLength > 3 * 1024 * 1024 ||
    data.byteLength !== 4 * outNx * outNy * outNz
  )
    return;
  return { factor, outNx, outNy, outNz, data: new Float32Array(data) };
}

/** Interpolate along the moving axis only. Never put this frame in the exact plane cache. */
export function navigationSlice(nav: NavigationVolume, axis: Axis, index: number, time: number) {
  if (time !== 0 || !Number.isInteger(index) || index < 0) return;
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
  const data = new Float32Array(width * height);
  let dst = 0;
  for (let y = 0; y < height; y++) {
    let offset = lo * stride + y * row;
    for (let x = 0; x < width; x++, offset += step) {
      const v = src[offset];
      data[dst++] = alpha ? v * (1 - alpha) + src[offset + stride] * alpha : v;
    }
  }
  return { index, time, data, width, height, factor, approximate: true };
}
