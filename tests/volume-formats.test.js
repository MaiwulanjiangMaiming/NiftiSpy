const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const zlib = require('node:zlib');
const { npyFile, zipFile } = require('./helpers/numpy-fixtures');
const esbuild = require('esbuild');
const scratch = require('./helpers/test-scratch')();

let registry;
let ready;

async function load() {
  if (ready) return ready;
  ready = (async () => {
    const outfile = path.join(scratch.dir, 'volumeFormats.node.cjs');
    await esbuild.build({
      entryPoints: [path.join(__dirname, '..', 'src/formats/registry.ts')],
      bundle: true,
      platform: 'node',
      format: 'cjs',
      outfile,
      plugins: [scratch.isolatedCache],
    });
    registry = require(outfile);
  })();
  return ready;
}

const dir = scratch.dir;
function tmp(name) {
  return path.join(dir, name);
}

// ── voxel helpers ───────────────────────────────────────────────────
/** 3×2×2 float32 values in x-fastest order. */
const VALUES = Array.from({ length: 12 }, (_, i) => i + 0.5);

function floatsLE(values) {
  const b = Buffer.alloc(values.length * 4);
  values.forEach((v, i) => b.writeFloatLE(v, i * 4));
  return b;
}

function floatsBE(values) {
  const b = Buffer.alloc(values.length * 4);
  values.forEach((v, i) => b.writeFloatBE(v, i * 4));
  return b;
}

function readVoxels(parsed, Type, count) {
  const raw = parsed.rawData
    ? parsed.rawData
    : fs.readFileSync(parsed.dataPath);
  const off = raw.byteOffset + parsed.header.voxOffset;
  if (off % Type.BYTES_PER_ELEMENT !== 0) {
    const copy = Buffer.from(raw.subarray(parsed.header.voxOffset, parsed.header.voxOffset + count * Type.BYTES_PER_ELEMENT));
    return new Type(copy.buffer, copy.byteOffset, count);
  }
  return new Type(raw.buffer, off, count);
}

function assertVolume(parsed, { datatype = 16, offset } = {}) {
  const h = parsed.header;
  assert.equal(h.nx, 3);
  assert.equal(h.ny, 2);
  assert.equal(h.nz, 2);
  assert.equal(h.datatype, datatype);
  if (offset !== undefined) assert.equal(h.voxOffset, offset);
  const values = readVoxels(parsed, Float32Array, 12);
  assert.deepEqual(Array.from(values), VALUES);
}

test('npy: memory parse maps C-order axes and keeps an absolute offset', async () => {
  await load();
  const file = tmp('vol.npy');
  fs.writeFileSync(file, npyFile({ shape: [2, 2, 3], values: floatsLE(VALUES) }));

  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  assertVolume(parsed);
  assert.ok(!parsed.dataPath);
});

test('payload: 4D int16 keeps every frame and compacts unaligned data', async () => {
  await load();
  const header = {
    nx: 2, ny: 2, nz: 2, nt: 2,
    datatype: 4, bytesPerVoxel: 2, voxOffset: 3, volumeBytes: 0,
  };
  const raw = new Uint8Array(3 + 16 * 2);
  const source = new DataView(raw.buffer);
  for (let i = 0; i < 16; i++) source.setInt16(3 + i * 2, i + 1, true);

  const prepared = registry.prepareParsedPayload(header, raw);
  assert.equal(prepared.totalVoxels, 16);
  assert.equal(prepared.voxelBytes, 32);
  assert.equal(header.voxOffset, 0);
  assert.equal(header.volumeBytes, 32);

  const view = new DataView(prepared.payload.buffer, prepared.payload.byteOffset, prepared.payload.byteLength);
  assert.equal(view.getInt16(0, true), 1);
  assert.equal(view.getInt16(15 * 2, true), 16);
});

test('payload: Float64 4D keeps exact source precision across timepoints', async () => {
  await load();
  const raw = new Float64Array([1.5, 9.5]);
  const header = {
    nx: 1, ny: 1, nz: 1, nt: 2,
    datatype: 64, bytesPerVoxel: 8, voxOffset: 0, volumeBytes: 0,
  };
  const prepared = registry.prepareParsedPayload(header, new Uint8Array(raw.buffer));
  assert.equal(prepared.totalVoxels, 2);
  assert.equal(prepared.voxelBytes, 16);
  assert.equal(header.datatype, 64);
  assert.equal(header.volumeBytes, 16);
  assert.equal(prepared.min, 1.5);
  assert.equal(prepared.max, 9.5);
  assert.deepEqual(
    Array.from(new Float64Array(prepared.payload.buffer, prepared.payload.byteOffset, 2)),
    [1.5, 9.5],
  );
});

test('materialized cache reuses npz output and invalidates on source change', async () => {
  await load();
  const file = tmp('cached.npz');
  fs.writeFileSync(file, zipFile('vol.npy', npyFile({ shape: [2, 2, 3], values: floatsLE(VALUES) })));

  const first = (await registry.parseVolumeFile(file, { memory: false })).parsed;
  const second = (await registry.parseVolumeFile(file, { memory: false })).parsed;
  assert.equal(first.dataPath, second.dataPath);
  assert.deepEqual(first.tempFiles, []);
  assert.deepEqual(second.tempFiles, []);
  assert.match(first.dataPath, /niftispy-materialized-cache/);

  const updated = VALUES.map(v => v + 100);
  fs.writeFileSync(file, zipFile('vol.npy', npyFile({ shape: [2, 2, 3], values: floatsLE(updated) })));
  const future = new Date(Date.now() + 5000);
  fs.utimesSync(file, future, future);
  const third = (await registry.parseVolumeFile(file, { memory: false })).parsed;
  assert.notEqual(third.dataPath, first.dataPath);
  assert.deepEqual(Array.from(readVoxels(third, Float32Array, 12)), updated);

  fs.rmSync(first.dataPath, { force: true });
  fs.rmSync(third.dataPath, { force: true });
});

test('npy: 4D array keeps nt and all timepoints', async () => {
  await load();
  const file = tmp('vol4d.npy');
  const values = Array.from({ length: 16 }, (_, i) => i + 0.5);
  fs.writeFileSync(file, npyFile({ shape: [2, 2, 2, 2], values: floatsLE(values) }));

  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  assert.equal(parsed.header.nt, 2);
  const prepared = registry.prepareParsedPayload(parsed.header, parsed.rawData);
  assert.equal(prepared.totalVoxels, 16);
  assert.equal(prepared.voxelBytes, 64);
  assert.equal(parsed.header.volumeBytes, 64);
  assert.deepEqual(
    Array.from(new Float32Array(
      prepared.payload.buffer,
      prepared.payload.byteOffset + parsed.header.voxOffset,
      16,
    )),
    values,
  );
});

test('npy: stream parse keeps the file as the data source', async () => {
  await load();
  const file = tmp('stream.npy');
  fs.writeFileSync(file, npyFile({ shape: [2, 2, 3], values: floatsLE(VALUES) }));

  const { parsed } = await registry.parseVolumeFile(file, { memory: false });
  assert.equal(parsed.dataPath, file);
  assert.equal(parsed.header.voxOffset > 0, true);
  assertVolume(parsed, { offset: parsed.header.voxOffset });
});

test('npz: reads a deflated member and supports slice materialization', async () => {
  await load();
  const file = tmp('vol.npz');
  const member = npyFile({ shape: [2, 2, 3], values: floatsLE(VALUES) });
  fs.writeFileSync(file, zipFile('vol.npy', member));

  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  assertVolume(parsed);

  const streamed = await registry.parseVolumeFile(file, { memory: false });
  assert.equal(streamed.parsed.header.voxOffset, 0);
  assertVolume(streamed.parsed, { offset: 0 });
  // Materialized containers live in the reusable cache, not per-editor temps.
  assert.deepEqual(streamed.parsed.tempFiles, []);
  fs.rmSync(streamed.parsed.dataPath, { force: true });
});

test('nrrd: raw attached header', async () => {
  await load();
  const file = tmp('vol.nrrd');
  const header = [
    'NRRD0004',
    'type: float',
    'dimension: 3',
    'sizes: 3 2 2',
    'encoding: raw',
    'endian: little',
    'spacings: 1 1 1',
    '',
    '',
  ].join('\n');
  fs.writeFileSync(file, Buffer.concat([Buffer.from(header, 'latin1'), floatsLE(VALUES)]));

  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  assertVolume(parsed);
  assert.equal(parsed.header.voxOffset, header.length);

  const streamed = await registry.parseVolumeFile(file, { memory: false });
  assert.equal(streamed.parsed.dataPath, file);
  assertVolume(streamed.parsed, { offset: header.length });
});

test('nrrd: space directions and origin produce an sform', async () => {
  await load();
  const file = tmp('oriented.nrrd');
  const header = [
    'NRRD0004',
    'type: float',
    'dimension: 3',
    'sizes: 3 2 2',
    'encoding: raw',
    'endian: little',
    'space: right-anterior-superior',
    'space directions: (0.7,0,0) (0,0.7,0) (0,0,0.7)',
    'space origin: (1,2,3)',
    '',
    '',
  ].join('\n');
  fs.writeFileSync(file, Buffer.concat([Buffer.from(header, 'latin1'), floatsLE(VALUES)]));

  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  assert.equal(parsed.header.sform_code, 1);
  assert.deepEqual(parsed.header.srow_x, [0.7, 0, 0, 1]);
  assert.deepEqual(parsed.header.srow_y, [0, 0.7, 0, 2]);
  assert.deepEqual(parsed.header.srow_z, [0, 0, 0.7, 3]);
  assert.equal(parsed.header.dx, 0.7);
});

test('nrrd: gzip encoding and detached .nhdr data', async () => {
  await load();
  const data = floatsLE(VALUES);

  const gz = tmp('gzip.nrrd');
  const gzHeader = 'NRRD0004\ntype: float\ndimension: 3\nsizes: 3 2 2\nencoding: gzip\nendian: little\n\n';
  fs.writeFileSync(gz, Buffer.concat([Buffer.from(gzHeader, 'latin1'), zlib.gzipSync(data)]));
  const gzParsed = (await registry.parseVolumeFile(gz, { memory: true })).parsed;
  assertVolume(gzParsed, { offset: 0 });

  const raw = tmp('det.raw');
  fs.writeFileSync(raw, data);
  const nhdr = tmp('det.nhdr');
  fs.writeFileSync(nhdr, 'NRRD0004\ntype: float\ndimension: 3\nsizes: 3 2 2\nencoding: raw\nendian: little\ndata file: det.raw\n\n');
  const det = (await registry.parseVolumeFile(nhdr, { memory: false })).parsed;
  assert.equal(det.dataPath, raw);
  assertVolume(det, { offset: 0 });
});

test('nrrd: attached ascii data skips the text header', async () => {
  await load();
  const file = tmp('ascii.nrrd');
  const header = 'NRRD0004\ntype: float\ndimension: 3\nsizes: 3 2 2\nencoding: ascii\nendian: little\n\n';
  fs.writeFileSync(file, Buffer.from(header + VALUES.join(' ') + '\n', 'latin1'));

  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  assertVolume(parsed);
});

test('mha / mhd: MetaImage attached and detached layouts', async () => {
  await load();
  const data = floatsLE(VALUES);
  const text = [
    'ObjectType = Image',
    'NDims = 3',
    'DimSize = 3 2 2',
    'ElementType = MET_FLOAT',
    'ElementSpacing = 1 1 1',
    'ElementDataFile = LOCAL',
    '',
  ].join('\n');

  const mha = tmp('vol.mha');
  fs.writeFileSync(mha, Buffer.concat([Buffer.from(text, 'latin1'), data]));
  assertVolume((await registry.parseVolumeFile(mha, { memory: true })).parsed);

  const mhd = tmp('vol.mhd');
  const mhdData = tmp('vol.raw');
  fs.writeFileSync(mhdData, data);
  fs.writeFileSync(mhd, text.replace('ElementDataFile = LOCAL', 'ElementDataFile = vol.raw'));
  const detached = (await registry.parseVolumeFile(mhd, { memory: false })).parsed;
  assert.equal(detached.dataPath, mhdData);
  assertVolume(detached, { offset: 0 });
});

test('mha: TransformMatrix and Offset produce an RAS sform', async () => {
  await load();
  const file = tmp('oriented.mha');
  const text = [
    'ObjectType = Image',
    'NDims = 3',
    'DimSize = 3 2 2',
    'ElementType = MET_FLOAT',
    'ElementSpacing = 1 1 1',
    'TransformMatrix = 1 0 0 0 1 0 0 0 1',
    'Offset = 1 2 3',
    'ElementDataFile = LOCAL',
  ].join('\n') + '\n';
  fs.writeFileSync(file, Buffer.concat([Buffer.from(text, 'latin1'), floatsLE(VALUES)]));

  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  assert.equal(parsed.header.sform_code, 1);
  assert.deepEqual(parsed.header.srow_x, [-1, 0, 0, -1]);
  assert.deepEqual(parsed.header.srow_y, [0, -1, 0, -2]);
  assert.deepEqual(parsed.header.srow_z, [0, 0, 1, 3]);
});

test('mha: SimpleITK stores each voxel axis consecutively in TransformMatrix', async () => {
  await load();
  const file = tmp('rotated.mha');
  const text = [
    'ObjectType = Image',
    'NDims = 3',
    'TransformMatrix = 0 1 0 -1 0 0 0 0 1',
    'Offset = 1 2 3',
    'ElementSpacing = 1.5 2 3',
    'DimSize = 3 2 2',
    'ElementType = MET_FLOAT',
    'ElementDataFile = LOCAL',
    '',
  ].join('\n');
  fs.writeFileSync(file, Buffer.concat([Buffer.from(text), floatsLE(VALUES)]));

  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  assert.deepEqual(parsed.header.srow_x, [0, 2, 0, -1]);
  assert.deepEqual(parsed.header.srow_y, [-1.5, 0, 0, -2]);
  assert.deepEqual(parsed.header.srow_z, [0, 0, 3, 3]);
});

test('mha: both byte-order field names decode big-endian pixels', async () => {
  await load();
  for (const field of ['BinaryDataByteOrderMSB', 'ElementByteOrderMSB']) {
    const file = tmp(field + '.mha');
    const text = [
      'ObjectType = Image',
      'NDims = 3',
      'BinaryData = True',
      field + ' = True',
      'DimSize = 3 1 1',
      'ElementType = MET_USHORT',
      'ElementDataFile = LOCAL',
      '',
    ].join('\n');
    fs.writeFileSync(file, Buffer.concat([Buffer.from(text), Buffer.from([0, 1, 0, 2, 0, 3])]));
    for (const memory of [true, false]) {
      const { parsed } = await registry.parseVolumeFile(file, { memory });
      assert.deepEqual(Array.from(readVoxels(parsed, Uint16Array, 3)), [1, 2, 3]);
    }
  }
});

test('mrc: int16 cryo-EM volume', async () => {
  await load();
  const file = tmp('vol.mrc');
  const head = Buffer.alloc(1024);
  head.writeInt32LE(3, 0);
  head.writeInt32LE(2, 4);
  head.writeInt32LE(2, 8);
  head.writeInt32LE(1, 12); // mode 1 → int16
  head.writeFloatLE(3, 40);
  head.writeFloatLE(2, 44);
  head.writeFloatLE(2, 48);
  const voxels = Buffer.alloc(VALUES.length * 2);
  VALUES.forEach((v, i) => voxels.writeInt16LE(Math.round(v), i * 2));
  fs.writeFileSync(file, Buffer.concat([head, voxels]));

  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  assert.equal(parsed.header.datatype, 4);
  assert.equal(parsed.header.voxOffset, 1024);
  assert.deepEqual(
    Array.from(readVoxels(parsed, Int16Array, 12)),
    VALUES.map(v => Math.round(v)),
  );
});

// ── synthetic DICOM ────────────────────────────────────────────────
function dicomElement(group, elem, vr, value, { explicit = true, le = true } = {}) {
  const long = ['OB', 'OW', 'OF', 'SQ', 'UT', 'UN'].includes(vr);
  const hdr = Buffer.alloc(explicit ? (long ? 12 : 8) : 8);
  if (le) hdr.writeUInt16LE(group, 0); else hdr.writeUInt16BE(group, 0);
  if (le) hdr.writeUInt16LE(elem, 2); else hdr.writeUInt16BE(elem, 2);
  if (explicit) {
    hdr.write(vr, 4, 'ascii');
    if (long) {
      if (le) hdr.writeUInt32LE(value.length, 8); else hdr.writeUInt32BE(value.length, 8);
    } else if (le) hdr.writeUInt16LE(value.length, 6);
    else hdr.writeUInt16BE(value.length, 6);
  } else if (le) hdr.writeUInt32LE(value.length, 4);
  else hdr.writeUInt32BE(value.length, 4);
  return Buffer.concat([hdr, value]);
}

function dicomUS(v, le = true) {
  const b = Buffer.alloc(2);
  if (le) b.writeUInt16LE(v); else b.writeUInt16BE(v);
  return b;
}

function dicomText(s) {
  const b = Buffer.from(s, 'ascii');
  return b.length % 2 ? Buffer.concat([b, Buffer.from(' ')]) : b;
}

function dicomFile({
  rows = 2, cols = 3, frames = 2, bits = 16, signed = true, ts = '1.2.840.10008.1.2.1',
  explicit = true, le = true, values = VALUES.map(v => Math.round(v)),
  iop = [1, 0, 0, 0, 1, 0], ipp = [10, 20, 30],
  rescale, bitsStored, highBit = bitsStored - 1, functionalGroup, pixelVR = bits === 8 ? 'OB' : 'OW',
} = {}) {
  const preamble = Buffer.alloc(132);
  Buffer.from('DICM').copy(preamble, 128);
  const groupLength = Buffer.alloc(4);
  const tsElem = dicomElement(0x0002, 0x0010, 'UI', dicomText(ts + '\0'));
  groupLength.writeUInt32LE(tsElem.length);
  const meta = Buffer.concat([dicomElement(0x0002, 0x0000, 'UL', groupLength), tsElem]);

  const o = { explicit, le };
  const item = (elem, len) => {
    const b = Buffer.alloc(8);
    if (le) b.writeUInt16LE(0xfffe, 0); else b.writeUInt16BE(0xfffe, 0);
    if (le) b.writeUInt16LE(elem, 2); else b.writeUInt16BE(elem, 2);
    if (le) b.writeUInt32LE(len, 4); else b.writeUInt32BE(len, 4);
    return b;
  };
  const parts = [
    dicomElement(0x0028, 0x0010, 'US', dicomUS(rows, le), o),
    dicomElement(0x0028, 0x0011, 'US', dicomUS(cols, le), o),
    dicomElement(0x0028, 0x0002, 'US', dicomUS(1, le), o),
    dicomElement(0x0028, 0x0004, 'CS', dicomText('MONOCHROME2'), o),
    dicomElement(0x0028, 0x0100, 'US', dicomUS(bits, le), o),
    dicomElement(0x0028, 0x0103, 'US', dicomUS(signed ? 1 : 0, le), o),
    dicomElement(0x0028, 0x0008, 'IS', dicomText(String(frames)), o),
    dicomElement(0x0028, 0x0030, 'DS', dicomText('1\\2'), o),
    dicomElement(0x0020, 0x0032, 'DS', dicomText(ipp.join('\\')), o),
    dicomElement(0x0020, 0x0037, 'DS', dicomText(iop.join('\\')), o),
  ];
  if (explicit) {
    // Defined-length sequence, then an undefined-length sequence with an item.
    parts.push(dicomElement(0x0008, 0x1140, 'SQ', item(0xe000, 0), o));
    const sq = dicomElement(0x0008, 0x1111, 'SQ', Buffer.alloc(0), o);
    sq.writeUInt32LE(0xffffffff, 8);
    parts.push(
      sq,
      item(0xe000, 0xffffffff),
      dicomElement(0x0008, 0x1150, 'UI', dicomText('1.2.3\0'), o),
      item(0xe00d, 0),
      item(0xe0dd, 0),
    );
  }
  if (bitsStored !== undefined) {
    parts.push(
      dicomElement(0x0028, 0x0101, 'US', dicomUS(bitsStored, le), o),
      dicomElement(0x0028, 0x0102, 'US', dicomUS(highBit, le), o),
    );
  }
  if (functionalGroup) parts.push(dicomElement(0x5200, functionalGroup, 'SQ', item(0xe000, 0), o));
  if (rescale) {
    parts.push(
      dicomElement(0x0028, 0x1052, 'DS', dicomText(String(rescale.intercept)), o),
      dicomElement(0x0028, 0x1053, 'DS', dicomText(String(rescale.slope)), o),
    );
  }
  const pixel = Buffer.alloc(values.length * (bits / 8));
  values.forEach((v, i) => {
    if (bits === 8) pixel.writeInt8(v, i);
    else if (le) pixel.writeInt16LE(v, i * 2); else pixel.writeInt16BE(v, i * 2);
  });
  parts.push(dicomElement(0x7fe0, 0x0010, pixelVR, pixel, o));
  return Buffer.concat([preamble, meta, ...parts]);
}

function assertDicom(parsed) {
  const h = parsed.header;
  assert.equal(h.nx, 3);
  assert.equal(h.ny, 2);
  assert.equal(h.nz, 2);
  assert.equal(h.datatype, 4);
  assert.equal(h.dx, 2);
  assert.equal(h.dy, 1);
  assert.deepEqual(
    Array.from(readVoxels(parsed, Int16Array, 12)),
    VALUES.map(v => Math.round(v)),
  );
}

test('dicom: explicit LE parses in memory and streams from the original file', async () => {
  await load();
  const file = tmp('explicit.dcm');
  fs.writeFileSync(file, dicomFile());

  const mem = (await registry.parseVolumeFile(file, { memory: true })).parsed;
  assertDicom(mem);
  assert.equal(mem.header.voxOffset, 0);
  assert.equal(mem.rawData.byteLength, mem.header.volumeBytes);

  const streamed = (await registry.parseVolumeFile(file, { memory: false })).parsed;
  assert.equal(streamed.dataPath, file);
  assert.ok(streamed.header.voxOffset > 132);
  assertDicom(streamed);
});

test('dicom: rescale uses slope (0028,1053) and intercept (0028,1052)', async () => {
  await load();
  const file = tmp('rescale.dcm');
  const values = [0, 512, 1024];
  fs.writeFileSync(file, dicomFile({ rows: 1, frames: 1, values, rescale: { slope: 2, intercept: -1024 } }));
  for (const memory of [true, false]) {
    const { parsed } = await registry.parseVolumeFile(file, { memory });
    const { scl_slope, scl_inter } = parsed.header;
    const scaled = Array.from(readVoxels(parsed, Int16Array, 3), (v) => v * scl_slope + scl_inter);
    assert.deepEqual(scaled, [-1024, 0, 1024]);
  }
});

test('dicom: implicit VR dataset', async () => {
  await load();
  const file = tmp('implicit.dcm');
  fs.writeFileSync(file, dicomFile({
    ts: '1.2.840.10008.1.2',
    explicit: false,
  }));
  assertDicom((await registry.parseVolumeFile(file, { memory: true })).parsed);
});

test('dicom: IOP/IPP produce an RAS sform', async () => {
  await load();
  const file = tmp('oriented.dcm');
  fs.writeFileSync(file, dicomFile());

  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  assert.equal(parsed.header.sform_code, 1);
  assert.equal(parsed.header.orientation, 'LPS');
  assert.equal(parsed.header.xyzt_units, 2);
  assert.deepEqual(parsed.header.srow_x, [-2, 0, 0, -10]);
  assert.deepEqual(parsed.header.srow_y, [0, -1, 0, -20]);
  assert.deepEqual(parsed.header.srow_z, [0, 0, 1, 30]);
});

test('dicom: big-endian transfer syntax is swapped once', async () => {
  await load();
  const file = tmp('bigendian.dcm');
  fs.writeFileSync(file, dicomFile({
    ts: '1.2.840.10008.1.2.2',
    le: false,
  }));

  const mem = (await registry.parseVolumeFile(file, { memory: true })).parsed;
  assertDicom(mem);
  assert.equal(mem.header.voxOffset, 0);

  const streamed = (await registry.parseVolumeFile(file, { memory: false })).parsed;
  assert.equal(streamed.header.voxOffset, 0);
  assertDicom(streamed);
  assert.deepEqual(streamed.tempFiles, []);
  fs.rmSync(streamed.dataPath, { force: true });
});

test('dicom: 8-bit big-endian OW swaps whole words including padding while OB stays in order', async () => {
  await load();
  const base = { ts: '1.2.840.10008.1.2.2', le: false, rows: 1, cols: 3, frames: 1, bits: 8, signed: false };
  for (const [pixelVR, values] of [['OW', [8, 7, 0, 9]], ['OB', [7, 8, 9, 0]]]) {
    const file = tmp(pixelVR + '.dcm');
    fs.writeFileSync(file, dicomFile({ ...base, pixelVR, values }));
    for (const memory of [true, false]) {
      const { parsed } = await registry.parseVolumeFile(file, { memory });
      assert.deepEqual(Array.from(readVoxels(parsed, Uint8Array, 3)), [7, 8, 9]);
    }
  }
  const file = tmp('short-word.dcm');
  fs.writeFileSync(file, dicomFile({ ...base, pixelVR: 'OW', values: [8, 7, 9] }));
  await assert.rejects(registry.parseVolumeFile(file, { memory: true }), /truncated DICOM pixel word/);
});

test('dicom: compressed transfer syntaxes are rejected with a clear message', async () => {
  await load();
  const file = tmp('compressed.dcm');
  fs.writeFileSync(file, dicomFile({ ts: '1.2.3.4.5' }));
  await assert.rejects(registry.parseVolumeFile(file, { memory: true }), /unsupported DICOM transfer syntax/);
  fs.writeFileSync(file, dicomFile({ ts: '1.2.840.10008.1.2.5' }));
  await assert.rejects(
    registry.parseVolumeFile(file, { memory: true }),
    /compressed DICOM/,
  );
});

test('mrc: mapc/mapr/maps produce an axis-mapping sform', async () => {
  await load();
  const file = tmp('mapped.mrc');
  const head = Buffer.alloc(1024);
  head.writeInt32LE(3, 0);
  head.writeInt32LE(2, 4);
  head.writeInt32LE(2, 8);
  head.writeInt32LE(1, 12);
  head.writeFloatLE(3, 40);
  head.writeFloatLE(2, 44);
  head.writeFloatLE(2, 48);
  head.writeInt32LE(3, 28); // MX
  head.writeInt32LE(2, 32); // MY
  head.writeInt32LE(2, 36); // MZ
  head.writeInt32LE(2, 64); // columns → physical y
  head.writeInt32LE(1, 68); // rows → physical x
  head.writeInt32LE(3, 72);
  const voxels = Buffer.alloc(VALUES.length * 2);
  VALUES.forEach((v, i) => voxels.writeInt16LE(Math.round(v), i * 2));
  fs.writeFileSync(file, Buffer.concat([head, voxels]));

  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  assert.equal(parsed.header.sform_code, 1);
  assert.deepEqual(parsed.header.srow_x, [0, 1, 0, 0]);
  assert.deepEqual(parsed.header.srow_y, [1, 0, 0, 0]);
  assert.deepEqual(parsed.header.srow_z, [0, 0, 1, 0]);
});

test('mgh: ras_good_flag Mdc/Pxyz produce an sform', async () => {
  await load();
  const file = tmp('oriented.mgh');
  const head = Buffer.alloc(284);
  head.writeInt32BE(1, 0);
  head.writeInt32BE(3, 4);
  head.writeInt32BE(2, 8);
  head.writeInt32BE(2, 12);
  head.writeInt32BE(1, 16);
  head.writeInt32BE(3, 20);
  head.writeInt16BE(1, 28); // ras_good_flag, immediately followed by delta
  head.writeFloatBE(1.5, 30);
  head.writeFloatBE(2, 34);
  head.writeFloatBE(3, 38);
  [1, 0, 0, 0, 1, 0, 0, 0, 1].forEach((v, i) => head.writeFloatBE(v, 42 + i * 4));
  head.writeFloatBE(12.25, 78); // Pxyz_c = origin + Mdc * diag(delta) * dims / 2
  head.writeFloatBE(-13, 82);
  head.writeFloatBE(8, 86);
  fs.writeFileSync(file, Buffer.concat([head, floatsBE(VALUES)]));

  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  assert.equal(parsed.header.sform_code, 1);
  assert.deepEqual(parsed.header.pixDims, [1.5, 2, 3]);
  assert.deepEqual(parsed.header.srow_x, [1.5, 0, 0, 10]);
  assert.deepEqual(parsed.header.srow_y, [0, 2, 0, -15]);
  assert.deepEqual(parsed.header.srow_z, [0, 0, 3, 5]);
});

test('mgh: ignore geometry padding when ras_good_flag is unset', async () => {
  await load();
  const file = tmp('no-ras.mgh');
  const head = Buffer.alloc(284);
  [1, 3, 2, 2, 1, 3].forEach((v, i) => head.writeInt32BE(v, i * 4));
  head.fill(0x42, 30);
  fs.writeFileSync(file, Buffer.concat([head, floatsBE(VALUES)]));

  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  assert.equal(parsed.header.sform_code, 0);
  assert.deepEqual(parsed.header.pixDims, [1, 1, 1]);
});

test('mgh / mgz: big-endian FreeSurfer volume is swapped to little-endian', async () => {
  await load();
  const head = Buffer.alloc(284);
  head.writeInt32BE(1, 0);          // version
  head.writeInt32BE(3, 4);          // width
  head.writeInt32BE(2, 8);          // height
  head.writeInt32BE(2, 12);         // depth
  head.writeInt32BE(1, 16);         // nframes
  head.writeInt32BE(3, 20);         // MRI_FLOAT
  const body = floatsBE(VALUES);

  const mgh = tmp('vol.mgh');
  fs.writeFileSync(mgh, Buffer.concat([head, body]));
  const parsed = (await registry.parseVolumeFile(mgh, { memory: true })).parsed;
  assertVolume(parsed, { offset: 0 });

  const mgz = tmp('vol.mgz');
  fs.writeFileSync(mgz, zlib.gzipSync(Buffer.concat([head, body])));
  const gzParsed = (await registry.parseVolumeFile(mgz, { memory: true })).parsed;
  assertVolume(gzParsed, { offset: 0 });
});

test('dicom: mask unused bits and sign-extend 12-bit pixels before slicing', async () => {
  await load();
  for (const le of [true, false]) {
    for (const signed of [true, false]) {
      const file = tmp(`stored-${le}-${signed}.dcm`);
      const ts = le ? '1.2.840.10008.1.2.1' : '1.2.840.10008.1.2.2';
      fs.writeFileSync(file, dicomFile({
        rows: 1, frames: 1, bitsStored: 12, values: [0x800, 0xfff, 0x77ff], signed, le, ts,
      }));
      for (const memory of [true, false]) {
        const { parsed } = await registry.parseVolumeFile(file, { memory });
        const actual = Array.from(readVoxels(parsed, signed ? Int16Array : Uint16Array, 3));
        assert.deepEqual(actual, signed ? [-2048, -1, 2047] : [2048, 4095, 2047]);
        assert.equal(parsed.header.voxOffset, 0);
      }
    }
  }
});

test('dicom: invalid layout, short frame count and functional groups fail explicitly', async () => {
  await load();
  const file = tmp('invalid-layout.dcm');
  for (const [options, error] of [
    [{ bitsStored: 12, highBit: 15 }, /HighBit/],
    [{ frames: 3 }, /truncated DICOM pixel data/],
    [{ functionalGroup: 0x9229 }, /Enhanced DICOM/],
    [{ functionalGroup: 0x9230, explicit: false, ts: '1.2.840.10008.1.2' }, /Enhanced DICOM/],
  ]) {
    fs.writeFileSync(file, dicomFile(options));
    await assert.rejects(registry.parseVolumeFile(file, { memory: false }), error);
  }
});

test('nrrd: EOF-terminated detached header, line then byte skips, end-relative skips and gzip', async () => {
  await load();
  const hdr = 'NRRD0005\ntype: uchar\ndimension: 3\nsizes: 3 1 1\n';
  const prefixed = Buffer.from([250, 251, 1, 2, 3]);
  const nhdr = tmp('skipped.nhdr');
  fs.writeFileSync(nhdr, hdr + 'encoding: raw\nline skip: 1\nbyte skip: 2\ndata file: skipped.raw\n');
  fs.writeFileSync(tmp('skipped.raw'), Buffer.concat([Buffer.from('ignored\r\n'), prefixed]));
  const attached = tmp('end.nrrd');
  fs.writeFileSync(attached, Buffer.concat([Buffer.from(hdr + 'encoding: raw\nbyte skip: -1\n\n'), prefixed]));
  const gz = tmp('skipped.nrrd');
  fs.writeFileSync(gz, Buffer.concat([Buffer.from(hdr + 'encoding: gz\nbyteskip: 2\n\n'), zlib.gzipSync(prefixed)]));
  for (const file of [nhdr, attached, gz]) {
    for (const memory of [true, false]) {
      const { parsed } = await registry.parseVolumeFile(file, { memory });
      assert.equal(parsed.detached, file === nhdr);
      assert.deepEqual(Array.from(readVoxels(parsed, Uint8Array, 3)), [1, 2, 3]);
    }
  }
  fs.writeFileSync(nhdr, hdr + 'encoding: raw\ndata file: skipped.raw\nbyte skip: 13\n');
  await assert.rejects(registry.parseVolumeFile(nhdr, { memory: false }), /truncated/);
  fs.writeFileSync(attached, hdr + 'encoding: raw\n');
  await assert.rejects(registry.parseVolumeFile(attached, { memory: true }), /unterminated/);
});

test('nrrd: separate a trailing time dimension from vector and non-spatial axes', async () => {
  await load();
  const file = tmp('kinds.nrrd');
  const header = 'NRRD0005\ntype: uchar\ndimension: 4\nsizes: 2 1 1 2\nencoding: raw\nspace: LPS\n';
  const axes = '(1,0,0) (0,2,0) (0,0,3)';
  const write = fields => fs.writeFileSync(file, Buffer.concat([Buffer.from(header + fields + '\n\n'), Buffer.from([1, 2, 3, 4])]));
  write('kinds: vector domain domain domain');
  await assert.rejects(registry.parseVolumeFile(file, { memory: true }), /vector/);
  write('space directions: none ' + axes);
  await assert.rejects(registry.parseVolumeFile(file, { memory: false }), /spatial/);
  write('kinds: domain domain domain time\nspace directions: ' + axes + ' none');
  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  assert.equal(parsed.header.nt, 2);
  assert.equal(parsed.header.orientation, 'LPS');
  assert.deepEqual(parsed.header.pixDims, [1, 2, 3]);
  assert.deepEqual(Array.from(readVoxels(parsed, Uint8Array, 4)), [1, 2, 3, 4]);
});

test('nrrd: 4D directions preserve spatial and time steps without guessing anatomical axes', async () => {
  await load();
  const file = tmp('series.nrrd');
  const data = zlib.gzipSync(Buffer.from([1, 2, 3, 4]));
  function write(space, time = '(0,0,0,4)') {
    const text = [
      'NRRD0004', 'type: uchar', 'dimension: 4', space, 'sizes: 2 1 1 2',
      'space directions: (0,1.5,0,0) (-2,0,0,0) (0,0,3,0) ' + time,
      'space origin: (1,2,3,4)', 'encoding: gzip', 'kinds: domain domain domain domain',
      'space units: "mm" "mm" "mm" "s"', '', '',
    ].join('\n');
    fs.writeFileSync(file, Buffer.concat([Buffer.from(text), data]));
  }
  write('space dimension: 4');
  for (const memory of [true, false]) {
    const { parsed } = await registry.parseVolumeFile(file, { memory });
    assert.deepEqual(parsed.header.pixDims, [1.5, 2, 3]);
    assert.equal(parsed.header.dt, 4);
    assert.equal(parsed.header.xyzt_units, 10);
    assert.equal(parsed.header.orientation, 'unknown');
    assert.deepEqual(Array.from(readVoxels(parsed, Uint8Array, 4)), [1, 2, 3, 4]);
  }
  write('space: left-posterior-superior-time');
  const { parsed: { header } } = await registry.parseVolumeFile(file, { memory: true });
  assert.deepEqual(header.srow_x, [0, 2, 0, -1]);
  assert.deepEqual(header.srow_y, [-1.5, 0, 0, -2]);
  assert.deepEqual(header.srow_z, [0, 0, 3, 3]);
  write('space dimension: 4', '(1,0,0,4)');
  await assert.rejects(registry.parseVolumeFile(file, { memory: true }), /mixing space and time/);
});

test('metaimage: ASCII honors the declared datatype and rejects channel interleaving', async () => {
  await load();
  const file = tmp('ascii.mha');
  const header = 'ObjectType = Image\nNDims = 3\nDimSize = 3 1 1\nBinaryData = False\nElementType = MET_USHORT\n';
  const local = 'ElementDataFile = LOCAL\n';
  fs.writeFileSync(file, header + local + '10 20 30\n');
  for (const memory of [true, false]) {
    const { parsed } = await registry.parseVolumeFile(file, { memory });
    assert.equal(parsed.header.datatype, 512);
    assert.deepEqual(Array.from(readVoxels(parsed, Uint16Array, 3)), [10, 20, 30]);
  }
  fs.writeFileSync(file, header + local + '10 -1 30\n');
  await assert.rejects(registry.parseVolumeFile(file, { memory: true }), /datatype range/);
  fs.writeFileSync(file, header + 'ElementNumberOfChannels = 2\n' + local + '1 11 2 12 3 13\n');
  await assert.rejects(registry.parseVolumeFile(file, { memory: false }), /Multi-channel/);
});

test('mrc: cropped cell sampling follows the axis map and preserves the physical origin', async () => {
  await load();
  const file = tmp('subvolume.mrc');
  const header = Buffer.alloc(1024);
  [3, 2, 2, 1, 0, 0, 0, 6, 4, 4].forEach((v, i) => header.writeInt32BE(v, i * 4));
  [4.5, 4, 6].forEach((v, i) => header.writeFloatBE(v, 40 + i * 4));
  [2, 1, 3].forEach((v, i) => header.writeInt32BE(v, 64 + i * 4));
  [12, 8, 3].forEach((v, i) => header.writeFloatBE(v, 196 + i * 4));
  header.writeUInt16BE(0x1111, 212);
  const pixels = Buffer.alloc(24);
  pixels.writeInt16BE(-123, 0);
  fs.writeFileSync(file, Buffer.concat([header, pixels]));
  for (const memory of [true, false]) {
    const { parsed } = await registry.parseVolumeFile(file, { memory });
    assert.deepEqual(parsed.header.pixDims, [1, 0.75, 1.5]);
    assert.deepEqual(parsed.header.srow_x, [0, 0.75, 0, 12]);
    assert.deepEqual(parsed.header.srow_y, [1, 0, 0, 8]);
    assert.deepEqual(parsed.header.srow_z, [0, 0, 1.5, 3]);
    assert.equal(readVoxels(parsed, Int16Array, 12)[0], -123);
  }
});

test('numpy: large integer labels survive publication, unsafe integers report an error', async () => {
  await load();
  const file = tmp('large-label.npy');
  const values = Buffer.alloc(16);
  values.writeBigInt64LE(16777217n);
  values.writeBigInt64LE(-16777219n, 8);
  fs.writeFileSync(file, npyFile({ descr: '<i8', shape: [2], values }));
  const { parsed } = await registry.parseVolumeFile(file, { memory: true });
  const { payload } = registry.prepareParsedPayload(parsed.header, parsed.rawData);
  assert.equal(parsed.header.datatype, 64);
  assert.deepEqual(Array.from(new Float64Array(payload.buffer, payload.byteOffset, 2)), [16777217, -16777219]);
  values.writeBigUInt64BE(9007199254740993n);
  fs.writeFileSync(file, npyFile({ descr: '>u8', shape: [2], values }));
  await assert.rejects(registry.parseVolumeFile(file, { memory: false }), /exact display range/);
});

test('npz: skip scalar metadata and select an image ahead of a 1D array', async () => {
  await load();
  const { zipSync } = require('fflate');
  const file = tmp('checkpoint.npz');
  fs.writeFileSync(file, zipSync({
    'epoch.npy': npyFile({ shape: [], values: floatsLE([5]) }),
    'weights.npy': npyFile({ shape: [12], values: floatsLE(VALUES) }),
    'vol.npy': npyFile({ shape: [2, 2, 3], values: floatsLE(VALUES) }),
  }));
  for (const memory of [true, false]) {
    const { parsed } = await registry.parseVolumeFile(file, { memory });
    assertVolume(parsed);
    assert.match(parsed.header.descrip, /^vol\.npy/);
  }
});

test('npz: prefer a true 3D volume over affine metadata and thumbnails, including 4D Fortran input', async () => {
  await load();
  const { zipSync } = require('fflate');
  const file = tmp('study.npz');
  const data = floatsBE([...VALUES, ...VALUES.map((n) => n + 50)]);
  const archive = zipSync({
    'affine.npy': npyFile({ shape: [4, 4], values: Buffer.alloc(64) }),
    'thumbnail.npy': npyFile({ shape: [8, 8], values: Buffer.alloc(256) }),
    'anatomy.npy': npyFile({ descr: '>f4', fortran: true, shape: [3, 2, 2, 2], values: data }),
  });
  fs.writeFileSync(file, archive);
  for (const memory of [false, true]) {
    const { parsed } = await registry.parseVolumeFile(file, { memory });
    assertVolume(parsed);
    assert.equal(parsed.header.nt, 2);
    assert.match(parsed.header.descrip, /^anatomy\.npy/);
    assert.deepEqual(
      [...readVoxels(parsed, Float32Array, 24)].slice(12),
      VALUES.map((n) => n + 50),
    );
  }
  // The documented filename override still allows explicitly opening a 2D member.
  const named = tmp('thumbnail.npz');
  fs.writeFileSync(named, archive);
  const { parsed } = await registry.parseVolumeFile(named, { memory: true });
  assert.match(parsed.header.descrip, /^thumbnail\.npy/);
  assert.equal(parsed.header.nx, 8);
});

test('npz: stored arrays support direct random access at a non-aligned member offset', async () => {
  await load();
  const file = tmp('stored-direct.npz');
  const member = npyFile({ shape: [2, 2, 3], values: floatsLE(VALUES) });
  fs.writeFileSync(file, zipFile('vol.npy', member, { deflate: false }));
  const { parsed } = await registry.parseVolumeFile(file, { memory: false });
  assert.equal(parsed.dataPath, file);
  assert.equal(parsed.header.voxOffset, 30 + 'vol.npy'.length + 128);
  assertVolume(parsed);
});

test('npz: reopening a compressed member skips all source reads and a missing cache is rebuilt', async (t) => {
  await load();
  const file = tmp('reopen.npz');
  fs.writeFileSync(file, zipFile('scan.npy', npyFile({ shape: [2, 2, 3], values: floatsLE(VALUES) })));
  const parse = async () => (await registry.parseVolumeFile(file, { memory: false })).parsed;
  const first = await parse();
  const open = fs.promises.open;
  const readFile = fs.promises.readFile;
  let sourceReads = 0;
  t.mock.method(fs.promises, 'open', function (name, ...args) {
    if (name === file) sourceReads++;
    return open.call(this, name, ...args);
  });
  t.mock.method(fs.promises, 'readFile', function (name, ...args) {
    if (name === file) sourceReads++;
    return readFile.call(this, name, ...args);
  });
  const hit = await parse();
  assert.equal(hit.dataPath, first.dataPath);
  assert.equal(sourceReads, 0);
  fs.rmSync(hit.dataPath);
  const opened = await Promise.all([parse(), parse(), parse()]);
  assert.equal(sourceReads, 1);
  for (const image of opened) assertVolume(image);
});

test('npz: the central directory can exceed the ZIP footer search window', async () => {
  await load();
  const { zipSync } = require('fflate');
  const entries = {};
  for (let n = 0; n < 4700; n++) entries['notes/' + n + '.txt'] = new Uint8Array();
  entries['vol.npy'] = npyFile({ shape: [2, 2, 3], values: floatsLE(VALUES) });
  const file = tmp('long-directory.npz');
  fs.writeFileSync(file, zipSync(entries, { level: 0 }));
  const { parsed } = await registry.parseVolumeFile(file, { memory: false });
  assertVolume(parsed);
});
