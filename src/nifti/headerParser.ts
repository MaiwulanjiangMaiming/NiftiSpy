/**
 * Single NIfTI header parser shared by the extension host and the webview.
 *
 * The host reads leniently (`parseNiiHeaderQuick` returns null on malformed
 * input) while the webview throws (`parseNiiHeader`). Both now share the same
 * field extraction, datatype table and orientation detection.
 */

import { declaredAffine, detectOrientation } from './affine';
export { detectOrientation } from './affine';

type LR = 'L' | 'R';
type AP = 'A' | 'P';
type SI = 'S' | 'I';
export type NiiOrientation =
  | `${LR}${AP}${SI}`
  | `${LR}${SI}${AP}`
  | `${AP}${LR}${SI}`
  | `${AP}${SI}${LR}`
  | `${SI}${LR}${AP}`
  | `${SI}${AP}${LR}`
  | 'unknown';

export interface NiiHeader {
  version: 1 | 2;
  ndim: number;
  nx: number;
  ny: number;
  nz: number;
  nt: number;
  nu: number;
  dx: number;
  dy: number;
  dz: number;
  dt: number;
  datatype: number;
  bitpix: number;
  voxOffset: number;
  scl_slope: number;
  scl_inter: number;
  littleEndian: boolean;
  isGzip: boolean;
  bytesPerVoxel: number;
  totalVoxels3D: number;
  sliceSizeXY: number;
  volumeBytes: number;
  qfac?: 1 | -1;
  qform_code: number;
  sform_code: number;
  quatern_b: number;
  quatern_c: number;
  quatern_d: number;
  qoffset_x: number;
  qoffset_y: number;
  qoffset_z: number;
  srow_x: number[];
  srow_y: number[];
  srow_z: number[];
  /** Optional 3×4 voxel→world matrix attached by some format parsers. */
  sform?: number[][];
  pixDims?: number[];
  descrip: string;
  xyzt_units: number;
  orientation: NiiOrientation;
}

export type NiiDataType =
  | 'uint8'
  | 'int16'
  | 'int32'
  | 'float32'
  | 'float64'
  | 'int8'
  | 'uint16'
  | 'uint32'
  | 'int64'
  | 'uint64'
  | 'rgb24'
  | 'rgba32';

export const DATATYPE_MAP: Record<number, { type: NiiDataType; bytes: number }> = {
  1: { type: 'uint8', bytes: 1 },
  2: { type: 'uint8', bytes: 1 },
  4: { type: 'int16', bytes: 2 },
  8: { type: 'int32', bytes: 4 },
  16: { type: 'float32', bytes: 4 },
  64: { type: 'float64', bytes: 8 },
  128: { type: 'rgb24', bytes: 3 },
  256: { type: 'int8', bytes: 1 },
  512: { type: 'uint16', bytes: 2 },
  768: { type: 'uint32', bytes: 4 },
  1024: { type: 'int64', bytes: 8 },
  1280: { type: 'uint64', bytes: 8 },
  4096: { type: 'rgba32', bytes: 4 },
};

export const DATATYPE_NAMES: Record<number, string> = {
  1: 'binary',
  2: 'uint8',
  4: 'int16',
  8: 'int32',
  16: 'float32',
  64: 'float64',
  128: 'RGB24',
  256: 'int8',
  512: 'uint16',
  768: 'uint32',
  1024: 'int64',
  1280: 'uint64',
  4096: 'RGBA32',
};

export interface ParseNiiHeaderOptions {
  /** Read a companion .img, whose data offset is relative to that file. */
  separateImg?: boolean;
  isGzip?: boolean;
  /** Throw on invalid input instead of returning null (webview path). */
  strict?: boolean;
}

function invalid(opts: ParseNiiHeaderOptions, message: string): null {
  if (opts.strict) throw new Error(message);
  return null;
}

/** Bounds are checked before the first read of each header layout. */
export function parseNiiHeaderBytes(buf: Uint8Array, opts: ParseNiiHeaderOptions = {}): NiiHeader | null {
  if (buf.length < 348) return invalid(opts, 'Buffer too small for NIfTI header: ' + buf.length + ' bytes');
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const sizeLE = view.getInt32(0, true);
  const le = sizeLE === 348 || sizeLE === 540;
  const size = view.getInt32(0, le);
  if (size !== 348 && size !== 540) return invalid(opts, 'Invalid NIfTI file (sizeof_hdr = ' + sizeLE + ')');
  if (buf.length < size) return invalid(opts, 'Buffer too small for NIfTI-2 header: ' + buf.length + ' bytes');
  const v2 = size === 540;
  const magicOffset = v2 ? 4 : 344;
  const magic = String.fromCharCode(...buf.subarray(magicOffset, magicOffset + 4));
  const single = magic === (v2 ? 'n+2\0' : 'n+1\0');
  const paired = magic === (v2 ? 'ni2\0' : 'ni1\0');
  // Analyze 7.5 has no magic and unrelated fields where NIfTI stores the affine.
  const analyze = !v2 && opts.separateImg && !single && !paired;
  if (!single && !paired && !analyze) return invalid(opts, 'Invalid NIfTI file signature');
  if (paired && !opts.separateImg) return invalid(opts, 'NIfTI header requires a companion .img');
  const i16 = (offset: number) => view.getInt16(offset, le);
  const i64 = (offset: number) => Number(view.getBigInt64(offset, le));
  const real = (offset: number) => (v2 ? view.getFloat64(offset, le) : view.getFloat32(offset, le));
  const dim = (i: number) => (v2 ? i64(16 + 8 * i) : i16(40 + 2 * i));
  const pixdim = (i: number) => real(v2 ? 104 + 8 * i : 76 + 4 * i);
  const ndim = dim(0);
  if (ndim < 1 || ndim > 7) return invalid(opts, 'Invalid NIfTI dimension count: ' + ndim);
  const dims = [1, 1, 1, 1, 1, 1, 1];
  for (let i = 1; i <= ndim; i++) {
    const n = dim(i);
    if (!Number.isSafeInteger(n) || n < 1) return invalid(opts, 'Invalid NIfTI dimension ' + i + ': ' + n);
    dims[i - 1] = n;
  }
  const [nx, ny, nz, nt, nu] = dims;
  if (dims.slice(4).some((n) => n !== 1))
    return invalid(opts, 'Only scalar NIfTI volumes with up to four dimensions are supported');
  const datatype = i16(v2 ? 12 : 70);
  const bitpix = i16(v2 ? 14 : 72);
  if (![2, 4, 8, 16, 64, 256, 512, 768].includes(datatype)) {
    return invalid(opts, 'Unsupported NIfTI datatype: ' + (DATATYPE_NAMES[datatype] ?? datatype));
  }
  const bytesPerVoxel = DATATYPE_MAP[datatype].bytes;
  if (bitpix !== bytesPerVoxel * 8) return invalid(opts, 'NIfTI bitpix does not match datatype ' + datatype);

  const rawOffset = v2 ? i64(168) : real(108);
  // Legacy n+1 headers paired by file extension retain the historical offset 0.
  // A real ni1/ni2 pair can have a nonzero prefix in its .img.
  const voxOffset = opts.separateImg && single ? 0 : rawOffset;
  if (!Number.isSafeInteger(voxOffset) || voxOffset < (opts.separateImg ? 0 : size + 4)) {
    return invalid(opts, 'Invalid NIfTI voxel offset: ' + voxOffset);
  }
  const totalVoxels3D = nx * ny * nz;
  const volumeBytes = totalVoxels3D * nt * bytesPerVoxel;
  if (!Number.isSafeInteger(voxOffset + volumeBytes)) {
    return invalid(opts, 'NIfTI dimensions exceed the safe byte address range');
  }

  const step = v2 ? 8 : 4;
  const quaternion = (i: number) => (analyze ? 0 : real((v2 ? 352 : 256) + step * i));
  const row = (i: number) => [0, 1, 2, 3].map((j) => (analyze ? 0 : real((v2 ? 400 : 280) + step * (4 * i + j))));
  const slope = analyze ? 1 : real(v2 ? 176 : 112);
  const inter = analyze ? 0 : real(v2 ? 184 : 116);
  // Zero and non-finite slopes disable both fields (including any stale intercept).
  const scaled = Number.isFinite(slope) && slope !== 0;
  if (scaled && !Number.isFinite(inter)) return invalid(opts, 'Invalid NIfTI scaling intercept');
  const spacing = (i: number, fallback: number) => {
    const value = Math.abs(pixdim(i));
    return value > 0 && Number.isFinite(value) ? value : fallback;
  };
  const descStart = v2 ? 240 : 148;
  const desc = buf.subarray(descStart, descStart + 80);
  const end = desc.indexOf(0);
  const header: NiiHeader = {
    version: v2 ? 2 : 1,
    ndim,
    nx,
    ny,
    nz,
    nt,
    nu,
    dx: spacing(1, 1),
    dy: spacing(2, 1),
    dz: spacing(3, 1),
    dt: spacing(4, 0),
    datatype,
    bitpix,
    voxOffset,
    scl_slope: scaled ? slope : 1,
    scl_inter: scaled ? inter : 0,
    littleEndian: le,
    isGzip: opts.isGzip ?? false,
    bytesPerVoxel,
    totalVoxels3D,
    sliceSizeXY: nx * ny,
    volumeBytes,
    qfac: pixdim(0) < 0 ? -1 : 1,
    qform_code: analyze ? 0 : v2 ? view.getInt32(344, le) : i16(252),
    sform_code: analyze ? 0 : v2 ? view.getInt32(348, le) : i16(254),
    quatern_b: quaternion(0),
    quatern_c: quaternion(1),
    quatern_d: quaternion(2),
    qoffset_x: quaternion(3),
    qoffset_y: quaternion(4),
    qoffset_z: quaternion(5),
    srow_x: row(0),
    srow_y: row(1),
    srow_z: row(2),
    descrip: new TextDecoder().decode(desc.subarray(0, end < 0 ? 80 : end)),
    xyzt_units: analyze ? 0 : v2 ? view.getInt32(500, le) : view.getUint8(123),
    orientation: 'unknown',
  };
  const affine = declaredAffine(header);
  if (affine) header.orientation = detectOrientation(...affine);
  return header;
}

export function parseNiiHeaderQuick(buf: Uint8Array, opts?: { separateImg?: boolean }): NiiHeader | null {
  return parseNiiHeaderBytes(buf, opts);
}

export function parseNiiHeader(buffer: ArrayBuffer, isGzip: boolean): NiiHeader {
  const header = parseNiiHeaderBytes(new Uint8Array(buffer), { isGzip, strict: true });
  if (!header) throw new Error('Invalid NIfTI file');
  return header;
}

/** Byte offset of timepoint t relative to voxOffset. */
export function timepointByteOffset(header: NiiHeader, t = 0): number {
  const nt = Math.max(1, header.nt || 1);
  const tClamp = Math.max(0, Math.min(nt - 1, Math.trunc(t) || 0));
  const bpv = header.bytesPerVoxel || (header.bitpix || 8) / 8;
  return tClamp * header.nx * header.ny * header.nz * bpv;
}
