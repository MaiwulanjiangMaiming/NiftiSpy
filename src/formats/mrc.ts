import { readRange, makeNiftiHeader, sformFromDirections } from './header';
import { readScalarVolume } from './scalar';
import type { ParseOptions, ParsedVolume, VolumeFormat } from './types';

/** MRC / MRC2014 cryo-EM volumes (`.mrc`, `.mrcs`). */
export const mrcFormat: VolumeFormat = {
  id: 'mrc',
  label: 'MRC',
  extensions: ['.mrc', '.mrcs'],
  async parse(filePath: string, opts: ParseOptions): Promise<ParsedVolume> {
    const head = await readRange(filePath, 0, 1024);
    if (head.length < 1024) throw new Error('truncated MRC header');
    const view = new DataView(head.buffer, head.byteOffset, head.byteLength);

    // MRC2014 machine stamp. Older writers may leave it unset (assume LE).
    const le = !(head[212] === 0x11 && head[213] === 0x11);
    const int = (offset: number) => view.getInt32(offset, le);
    const float = (offset: number) => view.getFloat32(offset, le);
    const dims = [int(0), int(4), int(8)];
    if (dims.some((n) => n <= 0)) throw new Error('invalid MRC dimensions');
    const [nx, ny, nz] = dims;
    const mode = int(12);
    const datatype = mrcDatatype(mode);
    const nsymbt = int(92);
    if (nsymbt < 0) throw new Error('invalid MRC extended header size');

    // MAPC/MAPR/MAPS refer to cell axes, not the storage order. MX/MY/MZ
    // describe the full sampled cell, which may exceed this cropped volume.
    const axes = [int(64), int(68), int(72)];
    if (!axes.some(Boolean)) axes.splice(0, 3, 1, 2, 3);
    if (!axes.every((v) => v >= 1 && v <= 3) || new Set(axes).size !== 3) throw new Error('invalid MRC axis mapping');
    const cell = [float(40), float(44), float(48)];
    const grid = [int(28), int(32), int(36)];
    const angles = [float(52), float(56), float(60)];
    if (angles.some((v) => v !== 0 && Math.abs(v - 90) > 1e-4))
      throw new Error('non-orthogonal MRC unit cells are not supported');
    const spacing = axes.map((axis, i) => {
      const count = grid[axis - 1] || dims[i];
      const length = cell[axis - 1];
      if (count < 1 || length < 0 || !Number.isFinite(length)) throw new Error('invalid MRC cell sampling');
      return length > 0 ? length / count : 1;
    }) as [number, number, number];
    const directions = axes.map((axis) => [1, 2, 3].map((i) => Number(i === axis)));
    const origin: [number, number, number] = [float(196), float(200), float(204)];
    if (!origin.every(Number.isFinite)) throw new Error('invalid MRC origin');
    if (!origin.some(Boolean)) {
      const starts = [int(16), int(20), int(24)];
      axes.forEach((axis, i) => {
        origin[axis - 1] = starts[i] * spacing[i];
      });
    }
    const header = makeNiftiHeader({
      nx,
      ny,
      nz,
      dx: spacing[0],
      dy: spacing[1],
      dz: spacing[2],
      datatype,
      voxOffset: 1024 + nsymbt,
      sform: sformFromDirections(directions, spacing, origin),
      descrip: `MRC mode ${mode} (${nx}×${ny}×${nz}), cell units Å`,
    });
    return readScalarVolume({
      filePath,
      dataPath: filePath,
      detached: false,
      memory: opts.memory,
      header,
      encoding: 'raw',
      swap: !le && header.bytesPerVoxel > 1,
      skip: 0,
    });
  },
};

function mrcDatatype(mode: number): number {
  switch (mode) {
    case 0:
      return 256; // signed int8
    case 1:
      return 4; // signed int16
    case 2:
      return 16; // float32
    case 6:
      return 512; // unsigned int16
    default:
      throw new Error(`unsupported MRC mode ${mode} (complex/float16 not supported)`);
  }
}
