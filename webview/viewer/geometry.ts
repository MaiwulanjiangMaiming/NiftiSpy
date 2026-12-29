import type { NiiHeader } from '../nii-parser';
import { determinant, voxelAffine, type Affine, type Point3 } from '../../src/nifti/affine';

export { voxelAffine, spatialUnitToMm } from '../../src/nifti/affine';

// A header describes a fixed grid. LOD grids and registration templates have
// distinct headers. Cache both directions for the inner overlay sampling loop.
const transforms = new WeakMap<NiiHeader, { forward: Affine; inverse: Affine }>();

export function geometry(h: NiiHeader) {
  const cached = transforms.get(h);
  if (cached) return cached;
  const forward = voxelAffine(h);
  const [a, b, c] = forward;
  const det = determinant(forward);
  const inverse = [
    [b, c],
    [c, a],
    [a, b],
  ].map(([u, v]) => [
    (u[1] * v[2] - u[2] * v[1]) / det,
    (u[2] * v[0] - u[0] * v[2]) / det,
    (u[0] * v[1] - u[1] * v[0]) / det,
  ]);
  const rows = [0, 1, 2].map((i) => [inverse[0][i], inverse[1][i], inverse[2][i]]) as Affine;
  for (const row of rows) row.push(-(row[0] * a[3] + row[1] * b[3] + row[2] * c[3]));
  const result = { forward, inverse: rows };
  transforms.set(h, result);
  return result;
}

function apply([a, b, c]: Affine, x: number, y: number, z: number): Point3 {
  return [
    a[0] * x + a[1] * y + a[2] * z + a[3],
    b[0] * x + b[1] * y + b[2] * z + b[3],
    c[0] * x + c[1] * y + c[2] * z + c[3],
  ];
}

/** Coordinates in millimetres when the header specifies spatial units. */
export function voxelToWorld(h: NiiHeader, vx: number, vy: number, vz: number): Point3 {
  return apply(geometry(h).forward, vx, vy, vz);
}

export function worldToVoxel(h: NiiHeader, wx: number, wy: number, wz: number): Point3 {
  return apply(geometry(h).inverse, wx, wy, wz);
}

/** Physical vector traced by one step along the selected voxel axis. */
export function voxelDirection(h: NiiHeader, axis: 0 | 1 | 2): Point3 {
  const [x, y, z] = geometry(h).forward;
  return [x[axis], y[axis], z[axis]];
}

/** Area spanned by two adjacent edges, including through-plane rotation and shear. */
export function voxelRectangleArea(h: NiiHeader, p0: Point3, p1: Point3, p2: Point3): number {
  const origin = voxelToWorld(h, ...p0);
  const a = voxelToWorld(h, ...p1).map((v, i) => v - origin[i]);
  const b = voxelToWorld(h, ...p2).map((v, i) => v - origin[i]);
  return Math.hypot(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
}

/** Matrix equality includes offsets, units, anisotropy, rotations and shear. */
export function sameVoxelGrid(a: NiiHeader, b: NiiHeader): boolean {
  if (a === b) return true;
  if (a.nx !== b.nx || a.ny !== b.ny || a.nz !== b.nz) return false;
  const x = geometry(a).forward,
    y = geometry(b).forward;
  return x.every((row, i) => row.every((v, j) => v === y[i][j]));
}
