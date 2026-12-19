import type { NiiHeader, NiiOrientation } from './headerParser';

export type Affine = [number[], number[], number[]];
export type Point3 = [number, number, number];

export function determinant([x, y, z]: Affine): number {
  return x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0]) + x[2] * (y[0] * z[1] - y[1] * z[0]);
}

export function columnLengths([x, y, z]: Affine): Point3 {
  return [Math.hypot(x[0], y[0], z[0]), Math.hypot(x[1], y[1], z[1]), Math.hypot(x[2], y[2], z[2])];
}

/** Relative test so that valid matrices expressed in metres don't fail a fixed mm tolerance. */
export function validAffine(rows: Affine): boolean {
  if (!rows.every((row) => row?.length >= 4 && row.every(Number.isFinite))) return false;
  const [a, b, c] = columnLengths(rows);
  const det = determinant(rows);
  return Number.isFinite(det) && Math.abs(det) > 1e-10 * a * b * c;
}

type Quaternion = Partial<
  Pick<
    NiiHeader,
    'quatern_b' | 'quatern_c' | 'quatern_d' | 'qoffset_x' | 'qoffset_y' | 'qoffset_z' | 'dx' | 'dy' | 'dz' | 'qfac'
  >
>;

/** NIfTI qform = R(q) × diag(dx,dy,qfac*dz) with a separate translation. */
export function quaternionAffine(h: Quaternion): Affine {
  let b = h.quatern_b ?? 0,
    c = h.quatern_c ?? 0,
    d = h.quatern_d ?? 0;
  const norm2 = b * b + c * c + d * d;
  let a = 0;
  // Near a half turn the stored components may round beyond the unit sphere.
  if (1 - norm2 < 1e-7) {
    const norm = Math.sqrt(norm2);
    b /= norm;
    c /= norm;
    d /= norm;
  } else a = Math.sqrt(1 - norm2);
  const x = h.dx || 1,
    y = h.dy || 1,
    z = (h.dz || 1) * (h.qfac === -1 ? -1 : 1);
  return [
    [(1 - 2 * (c * c + d * d)) * x, 2 * (b * c - a * d) * y, 2 * (b * d + a * c) * z, h.qoffset_x ?? 0],
    [2 * (b * c + a * d) * x, (1 - 2 * (b * b + d * d)) * y, 2 * (c * d - a * b) * z, h.qoffset_y ?? 0],
    [2 * (b * d - a * c) * x, 2 * (c * d + a * b) * y, (1 - 2 * (b * b + c * c)) * z, h.qoffset_z ?? 0],
  ];
}

/** Prefer a valid sform, then a valid qform. Missing geometry is not evidence of RAS. */
export function declaredAffine(h: NiiHeader): Affine | null {
  if (h.sform_code > 0 || h.sform_code === undefined) {
    const s: Affine = [h.srow_x, h.srow_y, h.srow_z];
    if (validAffine(s)) return s;
  }
  if (h.qform_code > 0) {
    const q = quaternionAffine(h);
    if (validAffine(q)) return q;
  }
  return null;
}

export function spatialUnitToMm(xyztUnits: number): number {
  switch (xyztUnits & 7) {
    case 1:
      return 1000;
    case 3:
      return 0.001;
    default:
      return 1;
  }
}

export function voxelAffine(h: NiiHeader): Affine {
  const rows = declaredAffine(h) ?? [
    [h.dx || 1, 0, 0, 0],
    [0, h.dy || 1, 0, 0],
    [0, 0, h.dz || 1, 0],
  ];
  const scale = spatialUnitToMm(h.xyzt_units);
  if (scale === 1) return rows;
  return rows.map((row) => row.map((v) => v * scale)) as Affine;
}

const permutations = [
  [0, 1, 2],
  [0, 2, 1],
  [1, 0, 2],
  [1, 2, 0],
  [2, 0, 1],
  [2, 1, 0],
];

/** Closest unique anatomical axes for the normalized *columns* of the voxel-to-world matrix. */
export function detectOrientation(x: number[], y: number[], z: number[]): NiiOrientation {
  const rows: Affine = [x, y, z];
  const lengths = columnLengths(rows);
  const det = determinant(rows);
  if (!Number.isFinite(det) || Math.abs(det) <= 1e-10 * lengths[0] * lengths[1] * lengths[2]) return 'unknown';
  let best = -1;
  let orientation: NiiOrientation = 'unknown';
  for (const order of permutations) {
    let score = 0;
    let label = '';
    for (let col = 0; col < 3; col++) {
      const axis = order[col];
      const component = rows[axis][col] / lengths[col];
      score += Math.abs(component);
      label += (component < 0 ? 'LPI' : 'RAS')[axis];
    }
    if (score > best) {
      best = score;
      orientation = label as NiiOrientation;
    }
  }
  return orientation;
}

/** An explicitly invalid affine must not be silently replaced when aligning images. */
export function registrationAffine(h: NiiHeader): Affine {
  if ((h.sform_code > 0 || h.qform_code > 0) && !declaredAffine(h)) {
    throw new Error('Invalid image transform: no invertible sform or qform');
  }
  const rows = voxelAffine(h);
  if (!validAffine(rows)) throw new Error('Invalid image geometry');
  return rows;
}
