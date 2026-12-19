import * as path from 'path';
import { lpsToRas, makeNiftiHeader, normalize3, readTextHeader, sformFromDirections } from './header';
import { afterLines, readScalarVolume } from './scalar';
import type { ParseOptions, ParsedVolume, VolumeFormat } from './types';

/** NRRD / detached-header NRRD (`.nrrd`, `.nhdr`). */
export const nrrdFormat: VolumeFormat = {
  id: 'nrrd',
  label: 'NRRD',
  extensions: ['.nrrd', '.nhdr'],
  async parse(filePath: string, opts: ParseOptions): Promise<ParsedVolume> {
    const { text, dataStart } = await readTextHeader(filePath, /\r?\n\r?\n/);
    if (!/^NRRD\d{4}\r?\n/.test(text)) throw new Error('invalid NRRD signature');
    const fields = parseFields(text);

    const dimension = Number(fields.get('dimension'));
    if (!(dimension >= 1 && dimension <= 4)) throw new Error('NRRD dimension must be 1–4');
    const sizes = (fields.get('sizes') || '').trim().split(/\s+/).map(Number);
    if (sizes.length !== dimension || sizes.some((v) => !Number.isSafeInteger(v) || v <= 0)) {
      throw new Error('invalid NRRD sizes');
    }

    // Keep non-spatial axes explicit. Flattening a vector/list axis into X
    // would interleave components and attach directions to the wrong voxels.
    const kinds = fields.get('kinds')?.toLowerCase().split(/\s+/);
    const directions = fields
      .get('space directions')
      ?.toLowerCase()
      .match(/none|\([^)]+\)/g);
    if (
      kinds &&
      (kinds.length !== dimension ||
        kinds.some((kind, i) => !['domain', 'space', '???'].includes(kind) && !(kind === 'time' && i === 3)))
    ) {
      throw new Error('Unsupported NRRD vector or non-spatial axes. Export a scalar volume with time last.');
    }
    if (
      directions === null ||
      (directions && (directions.length !== dimension || directions.slice(0, 3).includes('none')))
    ) {
      throw new Error('Unsupported NRRD space directions. The first axes must be spatial.');
    }

    const datatype = nrrdDatatype(fields.get('type') || '');
    const enc = (fields.get('encoding') || 'raw').toLowerCase();
    const encoding = enc === 'gz' ? 'gzip' : enc === 'txt' || enc === 'text' ? 'ascii' : enc;
    if (encoding !== 'raw' && encoding !== 'gzip' && encoding !== 'ascii') {
      throw new Error(`unsupported NRRD encoding "${encoding}"`);
    }

    const dataFile = (fields.get('data file') ?? fields.get('datafile') ?? '-').replace(/^"|"$/g, '');
    if (!dataFile || /^list(?:\s|$)/i.test(dataFile) || /%[0-9]*d\S*\s+[-\d]/.test(dataFile)) {
      throw new Error('NRRD requires a single external data file');
    }
    const detached = dataFile !== '-';
    const dataPath = detached ? path.resolve(path.dirname(filePath), dataFile) : filePath;
    const lineSkip = Number(fields.get('line skip') ?? fields.get('lineskip') ?? 0);
    const skip = Number(fields.get('byte skip') ?? fields.get('byteskip') ?? fields.get('data offset') ?? 0);
    const base = await afterLines(dataPath, detached ? 0 : dataStart, lineSkip);

    const { spacing, sform } = nrrdGeometry(fields, directions);
    const units = fields.get('space units')?.replace(/"/g, '').toLowerCase().split(/\s+/);
    const header = makeNiftiHeader({
      nx: sizes[0],
      ny: sizes[1] || 1,
      nz: sizes[2] || 1,
      nt: sizes[3],
      dx: spacing[0],
      dy: spacing[1],
      dz: spacing[2],
      dt: spacing[3],
      datatype,
      voxOffset: base,
      sform,
      units: nrrdUnits(units),
      descrip: `NRRD ${fields.get('type') || ''} (${sizes.join('×')})`,
    });
    const swap = fields.get('endian')?.toLowerCase() === 'big' && header.bytesPerVoxel > 1;
    return readScalarVolume({ filePath, dataPath, detached, memory: opts.memory, header, encoding, swap, skip });
  },
};

function parseFields(text: string): Map<string, string> {
  const fields = new Map<string, string>();
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const idx = line.indexOf(':');
    if (idx <= 0) continue;
    fields.set(line.slice(0, idx).trim().toLowerCase(), line.slice(idx + 1).trim());
  }
  return fields;
}

function nrrdDatatype(type: string): number {
  const t = type.trim().toLowerCase();
  switch (t) {
    case 'signed char':
    case 'int8':
    case 'int8_t':
      return 256;
    case 'uchar':
    case 'unsigned char':
    case 'uint8':
    case 'uint8_t':
      return 2;
    case 'short':
    case 'short int':
    case 'int16':
    case 'int16_t':
      return 4;
    case 'ushort':
    case 'unsigned short':
    case 'unsigned short int':
    case 'uint16':
    case 'uint16_t':
      return 512;
    case 'int':
    case 'int32':
    case 'int32_t':
      return 8;
    case 'uint':
    case 'unsigned int':
    case 'uint32':
    case 'uint32_t':
      return 768;
    case 'float':
    case 'float32':
    case 'single':
      return 16;
    case 'double':
    case 'float64':
      return 64;
    default:
      throw new Error(`unsupported NRRD type "${type}"`);
  }
}

function nrrdUnits(units?: string[]): number {
  if (!units) return 0;
  const spatial = units.slice(0, 3).every((u) => u === units[0]) ? units[0] : '';
  const xyz = spatial === 'm' ? 1 : spatial === 'mm' ? 2 : spatial === 'um' || spatial === 'µm' ? 3 : 0;
  const t = units[3] === 's' ? 8 : units[3] === 'ms' ? 16 : units[3] === 'us' || units[3] === 'µs' ? 24 : 0;
  return xyz | t;
}

/**
 * Axis vectors carry spacing even when the writer declares only a space
 * dimension. Only a named anatomical space supplies a patient orientation.
 */
function nrrdGeometry(fields: Map<string, string>, directions?: string[]): { spacing: number[]; sform?: number[][] } {
  const spacing = [1, 1, 1, 1];
  const spacings = fields.get('spacings')?.split(/\s+/).map(Number);
  spacings?.forEach((v, i) => {
    if (i < 4 && Number.isFinite(v) && v > 0) spacing[i] = v;
  });
  if (!directions) return { spacing };

  // SimpleITK writes 4D directions (x,y,z,t). A frame-specific spatial
  // shift or a time varying across voxels cannot fit a single 3D affine.
  const vectors = directions.map((text, i) => {
    if (text === 'none') return [];
    const v = text.slice(1, -1).split(',').map(Number);
    if (v.length > 4) throw new Error('Invalid NRRD space direction');
    const norm = Math.hypot(...v);
    if (!Number.isFinite(norm) || norm === 0) throw new Error('Invalid NRRD space direction');
    if (i === 3 ? v.slice(0, 3).some(Boolean) : v[3]) {
      throw new Error('Unsupported NRRD directions mixing space and time');
    }
    spacing[i] = norm;
    return v;
  });
  if (vectors.length < 3 || vectors.slice(0, 3).some((v) => v.length < 3)) return { spacing };

  const space = (fields.get('space') || '').toLowerCase();
  const lps = ['left-posterior-superior', 'left-posterior-superior-time', 'lps', 'lpst'].includes(space);
  const ras = ['right-anterior-superior', 'right-anterior-superior-time', 'ras', 'rast'].includes(space);
  if (!lps && !ras) return { spacing };
  const axes = vectors.slice(0, 3).map((v) => normalize3(lps ? lpsToRas(v) : v));
  let origin: [number, number, number] = [0, 0, 0];
  const originMatch = (fields.get('space origin') || '').match(/\(([^)]*)\)/);
  if (originMatch) {
    const p = originMatch[1].split(',').map(Number);
    if ((p.length === 3 || p.length === 4) && p.every(Number.isFinite)) {
      origin = lps ? [-p[0], -p[1], p[2]] : [p[0], p[1], p[2]];
    }
  }
  return { spacing, sform: sformFromDirections(axes, [spacing[0], spacing[1], spacing[2]], origin) };
}
