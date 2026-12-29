import * as fs from 'fs';
import {
  cross3,
  ensureLittleEndian,
  materializeVolume,
  lpsToRas,
  makeNiftiHeader,
  normalize3,
  readRange,
  sformFromDirections,
  tempFilesFor,
} from './header';
import type { ParseOptions, ParsedVolume, VolumeFormat } from './types';

/** Single-file DICOM (uncompressed). Multi-frame files become 3D volumes. */

const LONG_VRS = new Set(['OB', 'OD', 'OF', 'OL', 'OV', 'OW', 'SQ', 'SV', 'UC', 'UN', 'UR', 'UT', 'UV']);

const TAG = {
  transferSyntax: 0x00020010,
  rows: 0x00280010,
  columns: 0x00280011,
  samplesPerPixel: 0x00280002,
  photometric: 0x00280004,
  numberOfFrames: 0x00280008,
  bitsAllocated: 0x00280100,
  bitsStored: 0x00280101,
  highBit: 0x00280102,
  sharedFunctionalGroups: 0x52009229,
  perFrameFunctionalGroups: 0x52009230,
  pixelRepresentation: 0x00280103,
  pixelSpacing: 0x00280030,
  rescaleIntercept: 0x00281052,
  rescaleSlope: 0x00281053,
  sliceThickness: 0x00180050,
  spacingBetweenSlices: 0x00180088,
  imagePosition: 0x00200032,
  imageOrientation: 0x00200037,
  floatPixelData: 0x7fe00008,
  doubleFloatPixelData: 0x7fe00009,
  pixelData: 0x7fe00010,
};

const NEEDED = new Set<number>([
  TAG.rows,
  TAG.columns,
  TAG.samplesPerPixel,
  TAG.photometric,
  TAG.numberOfFrames,
  TAG.bitsAllocated,
  TAG.bitsStored,
  TAG.highBit,
  TAG.pixelRepresentation,
  TAG.pixelSpacing,
  TAG.rescaleIntercept,
  TAG.rescaleSlope,
  TAG.sliceThickness,
  TAG.spacingBetweenSlices,
  TAG.imagePosition,
  TAG.imageOrientation,
]);

interface Syntax {
  explicit: boolean;
  littleEndian: boolean;
}

interface Scan {
  tags: Map<number, Uint8Array>;
  pixelOffset: number;
  pixelLength: number;
  wordPixels: boolean;
  /** NIfTI datatype when the pixel data element is float, else 0. */
  floatDatatype: number;
}

export const dicomFormat: VolumeFormat = {
  id: 'dicom',
  label: 'DICOM',
  extensions: ['.dcm', '.dicom', '.ima'],
  async parse(filePath: string, opts: ParseOptions): Promise<ParsedVolume> {
    const stat = await fs.promises.stat(filePath);
    const fileSize = stat.size;
    if (fileSize < 8) throw new Error('truncated DICOM file');

    let limit = Math.min(fileSize, 256 * 1024);
    let scan: Scan | null = null;
    let syntax: Syntax = { explicit: true, littleEndian: true };

    while (!scan) {
      const buf = await readRange(filePath, 0, limit);
      const meta = scanMeta(buf, fileSize);
      if (!meta) {
        if (limit >= fileSize) throw new Error('truncated DICOM metadata');
        limit = grow(limit, fileSize);
        continue;
      }
      syntax = meta.syntax;
      scan = scanDataset(buf, meta.datasetStart, fileSize, syntax);
      if (!scan) {
        if (limit >= fileSize) throw new Error('truncated DICOM metadata');
        limit = grow(limit, fileSize);
      }
    }

    const tags = scan.tags;
    const rows = readUS(tags.get(TAG.rows), syntax.littleEndian);
    const cols = readUS(tags.get(TAG.columns), syntax.littleEndian);
    if (!(rows > 0 && cols > 0)) throw new Error('DICOM is missing Rows/Columns');

    const samples = readUS(tags.get(TAG.samplesPerPixel), syntax.littleEndian) || 1;
    if (samples !== 1) throw new Error('color DICOM (SamplesPerPixel > 1) is not supported');

    const photometric = readString(tags.get(TAG.photometric));
    if (photometric && !photometric.startsWith('MONOCHROME')) {
      throw new Error(`DICOM photometric interpretation ${photometric} is not supported`);
    }

    let datatype = scan.floatDatatype;
    let stored = 0;
    let signed = false;
    if (!datatype) {
      const bits = readUS(tags.get(TAG.bitsAllocated), syntax.littleEndian);
      signed = readUS(tags.get(TAG.pixelRepresentation), syntax.littleEndian) === 1;
      stored = tags.has(TAG.bitsStored) ? readUS(tags.get(TAG.bitsStored), syntax.littleEndian) : bits;
      const high = tags.has(TAG.highBit) ? readUS(tags.get(TAG.highBit), syntax.littleEndian) : stored - 1;
      if (stored < 1 || stored > bits || high !== stored - 1) {
        throw new Error('invalid or unsupported DICOM BitsStored / HighBit layout');
      }
      if (bits === 8) datatype = signed ? 256 : 2;
      else if (bits === 16) datatype = signed ? 4 : 512;
      else if (bits === 32) datatype = signed ? 8 : 768;
      else throw new Error(`unsupported DICOM BitsAllocated ${bits}`);
    }
    const bpv =
      datatype === 2 || datatype === 256 ? 1 : datatype === 4 || datatype === 512 ? 2 : datatype === 64 ? 8 : 4;

    const frameBytes = rows * cols * bpv;
    const nz = Number(readString(tags.get(TAG.numberOfFrames)) || '1');
    if (!Number.isSafeInteger(nz) || nz < 1) throw new Error('invalid DICOM NumberOfFrames');
    const voxelBytes = frameBytes * nz;
    if (!Number.isSafeInteger(voxelBytes) || voxelBytes > scan.pixelLength) {
      throw new Error('truncated DICOM pixel data');
    }
    // DICOM value fields may contain one trailing byte for even alignment.
    if (scan.pixelLength > voxelBytes + (voxelBytes % 2)) {
      throw new Error('DICOM frame count does not match pixel data');
    }

    const spacing = readDS(tags.get(TAG.pixelSpacing));
    const dx = spacing[1] > 0 ? spacing[1] : 1;
    const dy = spacing[0] > 0 ? spacing[0] : 1;
    const between = readDS(tags.get(TAG.spacingBetweenSlices))[0];
    const thickness = readDS(tags.get(TAG.sliceThickness))[0];
    const dz = between > 0 ? between : thickness > 0 ? thickness : 1;

    const slope = readDS(tags.get(TAG.rescaleSlope))[0] || 1;
    const inter = readDS(tags.get(TAG.rescaleIntercept))[0] || 0;

    // ImageOrientationPatient / ImagePositionPatient are in LPS; convert the
    // row/column directions and origin to RAS for the viewer's sform.
    const iop = readDS(tags.get(TAG.imageOrientation));
    const ipp = readDS(tags.get(TAG.imagePosition));
    let sform: number[][] | undefined;
    if (iop.length >= 6) {
      const row = normalize3(lpsToRas(iop.slice(0, 3)));
      const col = normalize3(lpsToRas(iop.slice(3, 6)));
      if (row.some((v) => v !== 0) && col.some((v) => v !== 0)) {
        const normal = cross3(row, col);
        const origin: [number, number, number] = ipp.length >= 3 ? [-ipp[0], -ipp[1], ipp[2]] : [0, 0, 0];
        sform = sformFromDirections([row, col, normal], [dx, dy, dz], origin);
      }
    }

    const header = makeNiftiHeader({
      nx: cols,
      ny: rows,
      nz,
      dx,
      dy,
      dz,
      datatype,
      units: spacing.length >= 2 ? 2 : 0,
      voxOffset: scan.pixelOffset,
      slope,
      inter,
      sform,
      descrip: `DICOM ${cols}×${rows}×${nz}`,
    });

    const needsUnpack = stored > 0 && stored < bpv * 8;
    if (syntax.littleEndian && !needsUnpack) {
      if (opts.memory) {
        // Pass only pixels to the viewer, excluding patient and study tags.
        const rawData = await readRange(filePath, scan.pixelOffset, scan.pixelOffset + voxelBytes);
        if (rawData.length !== voxelBytes) throw new Error('truncated DICOM pixel data');
        header.voxOffset = 0;
        return { header, rawData };
      }
      return { header, dataPath: filePath };
    }

    // Normalize once so memory and random-access slices interpret the same bits.
    // In explicit big endian, 8-bit OW stores pairs of pixels in a 16-bit
    // word. Its padding byte precedes the final odd pixel on disk. OB is
    // already in pixel order, independent of the transfer syntax.
    const packedWords = !syntax.littleEndian && bpv === 1 && scan.wordPixels;
    const readLength = packedWords ? voxelBytes + (voxelBytes % 2) : voxelBytes;
    if (readLength > scan.pixelLength) throw new Error('truncated DICOM pixel word');
    const decode = async () => {
      const raw = await readRange(filePath, scan.pixelOffset, scan.pixelOffset + readLength);
      if (raw.length !== readLength) throw new Error('truncated DICOM pixel data');
      const little = syntax.littleEndian ? raw : ensureLittleEndian(raw, packedWords ? 2 : bpv).subarray(0, voxelBytes);
      if (needsUnpack) unpackStoredBits(little, bpv, stored, signed);
      return little;
    };
    header.voxOffset = 0;
    if (opts.memory) return { header, rawData: await decode() };
    const temp = await materializeVolume([filePath], `dcm:v3:${stored}:${datatype}`, voxelBytes, decode);
    return { header, dataPath: temp, tempFiles: tempFilesFor(temp) };
  },
};

// Unused high bits are unspecified. Shift them out and extend the stored sign
// bit (or zero-extend for unsigned pixels) into the original container width.
function unpackStoredBits(data: Uint8Array, bytes: number, stored: number, signed: boolean): void {
  const pixels = bytes === 1 ? data : bytes === 2 ? new Uint16Array(data.buffer) : new Uint32Array(data.buffer);
  const shift = 32 - stored;
  for (let i = 0; i < pixels.length; i++) {
    const left = pixels[i] << shift;
    pixels[i] = signed ? left >> shift : left >>> shift;
  }
}

function grow(limit: number, fileSize: number): number {
  return Math.min(fileSize, limit * 4);
}

/** File meta information is always explicit VR little endian. */
function scanMeta(buf: Uint8Array, fileSize: number): { datasetStart: number; syntax: Syntax } | null {
  const start =
    buf.length >= 132 && buf[128] === 0x44 && buf[129] === 0x49 && buf[130] === 0x43 && buf[131] === 0x4d ? 132 : 0;
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let pos = start;
  let uid = '';
  let sawMeta = false;

  while (pos + 8 <= fileSize) {
    if (pos + 8 > buf.length) return null;
    const group = view.getUint16(pos, true);
    if (group !== 0x0002) break;
    sawMeta = true;
    const element = view.getUint16(pos + 2, true);
    const vr = String.fromCharCode(buf[pos + 4], buf[pos + 5]);
    let hdr = 8;
    let len = view.getUint16(pos + 6, true);
    if (LONG_VRS.has(vr)) {
      if (pos + 12 > buf.length) return null;
      hdr = 12;
      len = view.getUint32(pos + 8, true);
    }
    if (len === 0xffffffff) throw new Error('unsupported DICOM meta encoding');
    if (pos + hdr + len > fileSize) throw new Error('truncated DICOM meta information');
    if (((group << 16) | element) === TAG.transferSyntax) {
      if (pos + hdr + len > buf.length) return null;
      uid = readString(buf.subarray(pos + hdr, pos + hdr + len));
    }
    pos += hdr + len;
  }

  const syntax = uid ? syntaxForUid(uid) : guessSyntax(buf, pos);
  if (!sawMeta && pos + 8 > buf.length) return null;
  return { datasetStart: pos, syntax };
}

function guessSyntax(buf: Uint8Array, pos: number): Syntax {
  if (pos + 8 > buf.length) return { explicit: true, littleEndian: true };
  const vr = [buf[pos + 4], buf[pos + 5]];
  const explicit = vr.every((b) => b >= 0x41 && b <= 0x5a);
  return { explicit, littleEndian: true };
}

function syntaxForUid(uid: string): Syntax {
  switch (uid) {
    case '1.2.840.10008.1.2':
      return { explicit: false, littleEndian: true };
    case '1.2.840.10008.1.2.1':
      return { explicit: true, littleEndian: true };
    case '1.2.840.10008.1.2.2':
      return { explicit: true, littleEndian: false };
    case '1.2.840.10008.1.2.1.99':
      throw new Error('deflated DICOM is not supported');
    default:
      if (uid.startsWith('1.2.840.10008.1.2.4') || uid === '1.2.840.10008.1.2.5') {
        throw new Error('compressed DICOM is not supported; export an uncompressed copy or NIfTI');
      }
      throw new Error('unsupported DICOM transfer syntax');
  }
}

/** Walk elements until PixelData. Returns null when a re-read with more bytes is needed. */
function scanDataset(buf: Uint8Array, start: number, fileSize: number, syntax: Syntax): Scan | null {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const le = syntax.littleEndian;
  const tags = new Map<number, Uint8Array>();
  let pos = start;

  while (pos + 8 <= fileSize) {
    if (pos + 8 > buf.length) return null;
    const group = view.getUint16(pos, le);
    const element = view.getUint16(pos + 2, le);
    const header = elementHeader(buf, pos, syntax);
    if (!header) return null;
    const { hdr, len } = header;
    const key = (group << 16) | element;

    // Enhanced objects can vary both geometry and scaling per frame. A
    // single sform and slope cannot safely represent them in this viewer.
    if (key === TAG.sharedFunctionalGroups || key === TAG.perFrameFunctionalGroups) {
      throw new Error(
        'Enhanced DICOM functional groups are not supported. Convert to NIfTI to preserve per-frame geometry and scaling.',
      );
    }
    if (len === 0xffffffff) {
      if (group === 0x7fe0) throw new Error('compressed DICOM is not supported');
      const next = skipUndefinedSequence(buf, pos + hdr, fileSize, syntax);
      if (next === null) return null;
      pos = next;
      continue;
    }
    if (pos + hdr + len > fileSize) throw new Error('truncated DICOM element');

    if (key === TAG.pixelData || key === TAG.floatPixelData || key === TAG.doubleFloatPixelData) {
      return {
        tags,
        pixelOffset: pos + hdr,
        pixelLength: len,
        wordPixels: syntax.explicit && String.fromCharCode(buf[pos + 4], buf[pos + 5]) === 'OW',
        floatDatatype: key === TAG.floatPixelData ? 16 : key === TAG.doubleFloatPixelData ? 64 : 0,
      };
    }
    if (NEEDED.has(key)) {
      if (pos + hdr + len > buf.length) return null;
      tags.set(key, buf.slice(pos + hdr, pos + hdr + len));
    }
    pos += hdr + len;
  }
  if (pos < fileSize) return null;
  throw new Error('DICOM has no pixel data');
}

function elementHeader(buf: Uint8Array, pos: number, syntax: Syntax): { hdr: number; len: number } | null {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  if (!syntax.explicit) {
    if (pos + 8 > buf.length) return null;
    return { hdr: 8, len: view.getUint32(pos + 4, syntax.littleEndian) };
  }
  if (pos + 8 > buf.length) return null;
  const vr = String.fromCharCode(buf[pos + 4], buf[pos + 5]);
  if (!LONG_VRS.has(vr)) {
    return { hdr: 8, len: view.getUint16(pos + 6, syntax.littleEndian) };
  }
  if (pos + 12 > buf.length) return null;
  return { hdr: 12, len: view.getUint32(pos + 8, syntax.littleEndian) };
}

/** Skip an undefined-length sequence (items + delimiters). */
function skipUndefinedSequence(buf: Uint8Array, pos: number, fileSize: number, syntax: Syntax): number | null {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const le = syntax.littleEndian;
  while (pos + 8 <= fileSize) {
    if (pos + 8 > buf.length) return null;
    const group = view.getUint16(pos, le);
    const element = view.getUint16(pos + 2, le);
    if (group === 0xfffe) {
      const len = view.getUint32(pos + 4, le);
      if (element === 0xe0dd) return pos + 8;
      if (element === 0xe000) {
        if (len === 0xffffffff) {
          const next = skipUndefinedItem(buf, pos + 8, fileSize, syntax);
          if (next === null) return null;
          pos = next;
        } else {
          pos += 8 + len;
        }
        continue;
      }
      pos += 8 + (len === 0xffffffff ? 0 : len);
      continue;
    }
    const next = skipElement(buf, pos, fileSize, syntax);
    if (next === null) return null;
    pos = next;
  }
  return null;
}

/** Skip an undefined-length item until its item delimiter. */
function skipUndefinedItem(buf: Uint8Array, pos: number, fileSize: number, syntax: Syntax): number | null {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const le = syntax.littleEndian;
  while (pos + 8 <= fileSize) {
    if (pos + 8 > buf.length) return null;
    const group = view.getUint16(pos, le);
    const element = view.getUint16(pos + 2, le);
    if (group === 0xfffe) {
      const len = view.getUint32(pos + 4, le);
      if (element === 0xe00d || element === 0xe0dd) return pos + 8;
      if (element === 0xe000) {
        if (len === 0xffffffff) {
          const next = skipUndefinedItem(buf, pos + 8, fileSize, syntax);
          if (next === null) return null;
          pos = next;
        } else {
          pos += 8 + len;
        }
        continue;
      }
      pos += 8 + (len === 0xffffffff ? 0 : len);
      continue;
    }
    const next = skipElement(buf, pos, fileSize, syntax);
    if (next === null) return null;
    pos = next;
  }
  return null;
}

function skipElement(buf: Uint8Array, pos: number, fileSize: number, syntax: Syntax): number | null {
  const header = elementHeader(buf, pos, syntax);
  if (!header) return null;
  if (header.len === 0xffffffff) {
    return skipUndefinedSequence(buf, pos + header.hdr, fileSize, syntax);
  }
  const next = pos + header.hdr + header.len;
  return next <= fileSize ? next : null;
}

function readUS(value: Uint8Array | undefined, le: boolean): number {
  if (!value || value.length < 2) return 0;
  const view = new DataView(value.buffer, value.byteOffset, value.byteLength);
  return view.getUint16(0, le);
}

function readString(value: Uint8Array | undefined): string {
  if (!value) return '';
  return String.fromCharCode(...value)
    .replace(/[\0 ]+$/, '')
    .trim();
}

function readDS(value: Uint8Array | undefined): number[] {
  const text = readString(value);
  if (!text) return [];
  return text
    .split('\\')
    .map((part) => parseFloat(part))
    .filter((v) => !Number.isNaN(v));
}
