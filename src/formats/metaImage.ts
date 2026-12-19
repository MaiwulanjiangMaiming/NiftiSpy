import * as path from 'path';
import { makeNiftiHeader, readTextHeader } from './header';
import { readScalarVolume } from './scalar';
import type { ParseOptions, ParsedVolume, VolumeFormat } from './types';

/** ITK MetaImage (`.mha` attached, `.mhd` detached). */
export const metaImageFormat: VolumeFormat = {
  id: 'metaimage',
  label: 'MetaImage',
  extensions: ['.mha', '.mhd'],
  async parse(filePath: string, opts: ParseOptions): Promise<ParsedVolume> {
    const { text, dataStart } = await readTextHeader(filePath, /(?:^|\r?\n)ElementDataFile\s*=\s*[^\r\n]*(?:\r?\n|$)/i);
    const fields = parseFields(text);

    const dims = (fields.get('dimsize') || '').trim().split(/\s+/).map(Number);
    if (dims.length < 2 || dims.length > 4 || dims.some((v) => !Number.isSafeInteger(v) || v <= 0)) {
      throw new Error('invalid MetaImage DimSize');
    }
    if (Number(fields.get('ndims') ?? dims.length) !== dims.length) throw new Error('invalid MetaImage NDims');
    if (Number(fields.get('elementnumberofchannels') ?? 1) !== 1) {
      throw new Error('Multi-channel MetaImage is not supported. Export each component as a scalar volume.');
    }
    const [nx, ny, nz = 1, nt = 1] = dims;
    const datatype = metaDatatype(fields.get('elementtype') || '');

    const spacingText = (fields.get('elementspacing') || '').trim().split(/\s+/).map(Number);
    const dx = spacingText[0] > 0 ? spacingText[0] : 1;
    const dy = spacingText[1] > 0 ? spacingText[1] : 1;
    const dz = spacingText[2] > 0 ? spacingText[2] : 1;

    const elementFile = (fields.get('elementdatafile') || '').trim().replace(/^"|"$/g, '');
    if (!elementFile || /^list(?:\s|$)/i.test(elementFile) || /%[0-9]*d\S*\s+[-\d]/.test(elementFile)) {
      throw new Error('MetaImage requires a single data file');
    }
    const detached = elementFile.toUpperCase() !== 'LOCAL';
    const dataPath = detached ? path.resolve(path.dirname(filePath), elementFile) : filePath;
    const baseOffset = detached ? 0 : dataStart;
    const compressed = (fields.get('compresseddata') || '').toLowerCase() === 'true';
    const msb = fields.get('elementbyteordermsb') ?? fields.get('binarydatabyteordermsb');
    const ascii = fields.get('binarydata')?.toLowerCase() === 'false';
    if (ascii && compressed) throw new Error('compressed ASCII MetaImage is not supported');
    const encoding = ascii ? 'ascii' : compressed ? 'zlib' : 'raw';
    const skip = Number(fields.get('headersize') ?? 0);
    if (skip < -1) throw new Error('invalid MetaImage HeaderSize');

    // ITK serializes TransformMatrix by column (one vector per voxel axis).
    // Scale each column by its spacing and convert the LPS rows to RAS.
    const n = dims.length;
    const matrix = fields.get('transformmatrix')?.split(/\s+/).map(Number);
    const offset = (fields.get('offset') ?? fields.get('position') ?? fields.get('origin'))?.split(/\s+/).map(Number);
    if (matrix && (matrix.length !== n * n || !matrix.every(Number.isFinite)))
      throw new Error('invalid MetaImage TransformMatrix');
    if (offset && (offset.length !== n || !offset.every(Number.isFinite))) throw new Error('invalid MetaImage Offset');
    if (matrix && n === 4 && [3, 7, 11, 12, 13, 14].some((i) => matrix[i] !== 0)) {
      throw new Error('MetaImage cannot mix space and time axes');
    }
    const spacing = [dx, dy, dz];
    const sform = [-1, -1, 1].map((sign, row) => {
      const axes = spacing.map((step, col) => {
        const dir = matrix && row < n && col < n ? matrix[col * n + row] : Number(row === col);
        return sign * dir * step || 0;
      });
      return [...axes, sign * (offset?.[row] ?? 0) || 0];
    });

    const header = makeNiftiHeader({
      nx,
      ny,
      nz,
      nt,
      dx,
      dy,
      dz,
      dt: spacingText[3],
      datatype,
      voxOffset: baseOffset,
      sform,
      descrip: `MetaImage ${fields.get('elementtype') || ''} (${dims.join('×')})`,
    });
    const swap = msb?.toLowerCase() === 'true' && header.bytesPerVoxel > 1;
    return readScalarVolume({ filePath, dataPath, detached, memory: opts.memory, header, encoding, swap, skip });
  },
};

function parseFields(text: string): Map<string, string> {
  const fields = new Map<string, string>();
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const idx = line.indexOf('=');
    if (idx <= 0) continue;
    fields.set(line.slice(0, idx).trim().toLowerCase(), line.slice(idx + 1).trim());
  }
  return fields;
}

function metaDatatype(type: string): number {
  switch (type.trim().toUpperCase()) {
    case 'MET_UCHAR':
      return 2;
    case 'MET_CHAR':
      return 256;
    case 'MET_USHORT':
      return 512;
    case 'MET_SHORT':
      return 4;
    case 'MET_UINT':
      return 768;
    case 'MET_INT':
      return 8;
    case 'MET_ULONG':
    case 'MET_ULONG_LONG':
    case 'MET_LONG':
    case 'MET_LONG_LONG':
      throw new Error(
        'MetaImage long integers are not supported. Export as an explicit 32-bit or floating-point type.',
      );
    case 'MET_FLOAT':
      return 16;
    case 'MET_DOUBLE':
      return 64;
    default:
      throw new Error(`unsupported MetaImage ElementType "${type}"`);
  }
}
