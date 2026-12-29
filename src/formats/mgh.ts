import * as fs from 'fs';
import * as zlib from 'zlib';
import { promisify } from 'util';
import { compressedHeader } from './compressed';
import {
  DATATYPE_BYTES,
  ensureLittleEndian,
  materializeVolume,
  makeNiftiHeader,
  readFileBytes,
  tempFilesFor,
  readRange,
} from './header';
import type { ParseOptions, ParsedVolume, VolumeFormat } from './types';

const MGH_HEADER_SIZE = 284;
const gunzip = promisify(zlib.gunzip);

/** FreeSurfer MGH / MGZ surfaces + volumes (all big-endian). */
export const mghFormat: VolumeFormat = {
  id: 'mgh',
  label: 'FreeSurfer MGH/MGZ',
  extensions: ['.mgh', '.mgz'],
  async parse(filePath: string, opts: ParseOptions): Promise<ParsedVolume> {
    // Probe only the fixed header before a cache lookup, including for MGZ.
    const source = await readRange(filePath, 0, MGH_HEADER_SIZE);
    const isGzip = source.length > 1 && source[0] === 0x1f && source[1] === 0x8b;
    const { size } = await fs.promises.stat(filePath);
    const raw = isGzip ? await compressedHeader(filePath, 0, size, 'gzip', MGH_HEADER_SIZE) : source;
    if (raw.length < MGH_HEADER_SIZE) throw new Error('truncated MGH header');

    const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    const width = view.getInt32(4, false);
    const height = view.getInt32(8, false);
    const depth = view.getInt32(12, false);
    const nframes = view.getInt32(16, false);
    const type = view.getInt32(20, false);
    if (!(width > 0 && height > 0 && depth > 0)) throw new Error('invalid MGH dimensions');

    const datatype = mghDatatype(type);
    const bytesPerVoxel = DATATYPE_BYTES[datatype];
    const nx = width,
      ny = height,
      nz = depth,
      nt = Math.max(1, nframes);

    // The geometry block follows the 16-bit flag without alignment padding.
    const rasGood = view.getInt16(28, false) === 1;
    const dx = rasGood ? Math.abs(view.getFloat32(30, false)) || 1 : 1;
    const dy = rasGood ? Math.abs(view.getFloat32(34, false)) || 1 : 1;
    const dz = rasGood ? Math.abs(view.getFloat32(38, false)) || 1 : 1;
    let sform: number[][] | undefined;
    if (rasGood) {
      const mdc = [
        [view.getFloat32(42, false), view.getFloat32(46, false), view.getFloat32(50, false)],
        [view.getFloat32(54, false), view.getFloat32(58, false), view.getFloat32(62, false)],
        [view.getFloat32(66, false), view.getFloat32(70, false), view.getFloat32(74, false)],
      ];
      const pxyz = [view.getFloat32(78, false), view.getFloat32(82, false), view.getFloat32(86, false)];
      const zoom = [dx, dy, dz];
      const a: number[][] = [0, 1, 2].map((r) => [0, 1, 2].map((c) => mdc[c][r] * zoom[c]));
      const origin = [0, 1, 2].map((r) => pxyz[r] - (a[r][0] * (nx / 2) + a[r][1] * (ny / 2) + a[r][2] * (nz / 2)));
      sform = [0, 1, 2].map((r) => [a[r][0], a[r][1], a[r][2], origin[r]]);
    }

    const header = makeNiftiHeader({
      nx,
      ny,
      nz,
      nt,
      dx,
      dy,
      dz,
      datatype,
      voxOffset: 0,
      sform,
      descrip: `FreeSurfer ${isGzip ? 'MGZ' : 'MGH'} type ${type}`,
      units: 2, // millimetres
    });
    const end = MGH_HEADER_SIZE + header.volumeBytes;
    if (!isGzip && end > size) throw new Error('truncated MGH voxel data');
    const decode = async () => {
      const bytes = isGzip
        ? (await gunzip(await readFileBytes(filePath))).subarray(MGH_HEADER_SIZE, end)
        : await readRange(filePath, MGH_HEADER_SIZE, end);
      if (bytes.length !== header.volumeBytes) throw new Error('truncated MGH voxel data');
      return ensureLittleEndian(bytes, bytesPerVoxel);
    };
    if (opts.memory) return { header, rawData: await decode() };
    const tempPath = await materializeVolume([filePath], 'mgh:' + type, header.volumeBytes, decode);
    return { header, dataPath: tempPath, tempFiles: tempFilesFor(tempPath) };
  },
};

function mghDatatype(type: number): number {
  switch (type) {
    case 0:
      return 2; // MRI_UCHAR
    case 1:
      return 8; // MRI_INT (4-byte signed)
    case 2:
      return 8; // MRI_LONG (4-byte on FreeSurfer platforms)
    case 3:
      return 16; // MRI_FLOAT
    case 4:
      return 4; // MRI_SHORT
    default:
      throw new Error(`unsupported MGH voxel type ${type}`);
  }
}
