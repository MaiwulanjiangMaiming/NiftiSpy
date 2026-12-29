import type { Affine } from '../../src/nifti/affine';
import type { Axis, VolumeImage } from './types';

// Parallel volumes can have different pitches, origins and reflections.
// Factor the trilinear transform by coordinate only for exactly diagonal
// matrices. Oblique registration, permutations and shear use the general path.
export function resampleParallelGrid(
  target: Float32Array,
  width: number,
  height: number,
  axis: Axis,
  index: number,
  forward: Affine,
  inverse: number[],
  du: number,
  dv: number,
  moving: VolumeImage,
  time: number,
): boolean {
  const [a, b, c] = forward,
    m = inverse;
  if (a[1] || a[2] || b[0] || b[2] || c[0] || c[1] || m[1] || m[2] || m[4] || m[6] || m[8] || m[9]) return false;
  const { nx, ny, nz, nt } = moving.header!;
  const voxels = moving.data!;
  const slope = moving.slope || 1,
    inter = moving.inter || 0;
  const frame = Math.min(time, (nt || 1) - 1) * nx * ny * nz;
  const axial = axis === 'axial',
    sagittal = axis === 'sagittal';
  // [offset0, offset1, fraction] per output coordinate, in the same
  // physical->voxel order and half-voxel boundary as the cursor sampler.
  function taps(row: number[], d: number, size: number, stride: number, count: number, step: number, fixed: boolean) {
    const out = new Float64Array(count * 3);
    for (let i = 0; i < count; i++) {
      const world = row[d] * (fixed ? index : i * step) + row[3];
      const v = m[d * 5] * world + m[4 * d + 3];
      const low = Math.floor(v);
      out[3 * i] = v < -0.5 || v > size - 0.5 ? -1 : Math.max(low, 0) * stride;
      out[3 * i + 1] = Math.min(low + 1, size - 1) * stride;
      out[3 * i + 2] = v - low;
    }
    return out;
  }
  const x = taps(a, 0, nx, 1, sagittal ? 1 : width, du, sagittal);
  const y = taps(b, 1, ny, nx, axial ? height : sagittal ? width : 1, axial ? dv : du, !axial && !sagittal);
  const z = taps(c, 2, nz, nx * ny, axial ? 1 : height, dv, axial);
  if ((sagittal && x[0] < 0) || (axial && z[0] < 0) || (!sagittal && !axial && y[0] < 0)) return true;

  // Reuse both z rows while moving down the screen. This avoids
  // gathering the previous output row’s upper neighbours a second time.
  const slabs = [new Float64Array(width), new Float64Array(width)];
  const offsets = [-1, -1];
  function line(slot: number, offset: number, j: number) {
    const row = slabs[slot];
    if (!axial && offsets[slot] === offset) return row;
    offsets[slot] = offset;
    const base = frame + offset;
    for (let i = 0; i < width; i++) {
      const ix = sagittal ? 0 : i * 3,
        iy = axial ? j * 3 : sagittal ? i * 3 : 0;
      const x0 = x[ix],
        x1 = x[ix + 1],
        fx = x[ix + 2];
      const y0 = y[iy],
        y1 = y[iy + 1],
        fy = y[iy + 2];
      if (x0 < 0 || y0 < 0) {
        row[i] = 0;
        continue;
      }
      const lo = (voxels[base + y0 + x0] * slope + inter) * (1 - fx) + (voxels[base + y0 + x1] * slope + inter) * fx;
      const hi = (voxels[base + y1 + x0] * slope + inter) * (1 - fx) + (voxels[base + y1 + x1] * slope + inter) * fx;
      row[i] = lo * (1 - fy) + hi * fy;
    }
    return row;
  }
  for (let j = 0; j < height; j++) {
    const iz = axial ? 0 : j * 3;
    const z0 = z[iz],
      z1 = z[iz + 1],
      fz = z[iz + 2];
    if (z0 < 0) continue;
    const first = offsets[1] === z0 || offsets[0] === z1 ? 1 : 0;
    const lo = line(first, z0, j),
      hi = z0 === z1 ? lo : line(1 - first, z1, j);
    for (let i = 0; i < width; i++) {
      const value = lo[i] * (1 - fz) + hi[i] * fz;
      target[j * width + i] = Number.isNaN(value) ? 0 : value;
    }
  }
  return true;
}
