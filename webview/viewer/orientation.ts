import type { NiiHeader } from '../nii-parser';
import { detectOrientation, quaternionAffine, voxelAffine } from '../../src/nifti/affine';

export function getAnatomicalAxisDir(vector: number[]): { axis: number; dir: number } {
  let axis = 0;
  for (let i = 1; i < 3; i++) {
    if (Math.abs(vector[i]) > Math.abs(vector[axis])) axis = i;
  }
  return { axis, dir: vector[axis] < 0 ? -1 : 1 };
}

function headerOrientation(h: NiiHeader) {
  return h.orientation && h.orientation !== 'unknown' ? h.orientation : detectOrientation(...voxelAffine(h));
}

/** All axes use the same assignment, including at exact 45° ties. */
export function getHeaderAxisDir(h: NiiHeader, axis: 0 | 1 | 2): { axis: number; dir: number } {
  const label = headerOrientation(h)[axis];
  const positive = 'RAS'.indexOf(label);
  return positive >= 0 ? { axis: positive, dir: 1 } : { axis: 'LPI'.indexOf(label), dir: -1 };
}

export const computeOrientationFromSform = detectOrientation;

export function computeOrientationFromQform(h: Parameters<typeof quaternionAffine>[0]): string {
  return detectOrientation(...quaternionAffine(h));
}

export function computeFlipsForHeader(h: NiiHeader) {
  const orientation = headerOrientation(h);
  const xPositive = 'RAS'.includes(orientation[0]);
  const yPositive = 'RAS'.includes(orientation[1]);
  const zPositive = 'RAS'.includes(orientation[2]);
  return {
    axial: { flipX: xPositive, flipY: !yPositive },
    coronal: { flipX: xPositive, flipY: !zPositive },
    sagittal: { flipX: yPositive, flipY: !zPositive },
  };
}
