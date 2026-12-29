#!/usr/bin/env node
// Run after building the optional N-API module. Only synthetic files are used.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const zlib = require('node:zlib');
const root = path.resolve(__dirname, '../..');
const native = require(path.resolve(process.argv[2] || path.join(root, 'native/index.node')));
const script = require('esbuild').buildSync({
  stdin: {
    contents: "export * from './src/nifti/headerParser'; export * from './src/nifti/sliceExtractor';",
    resolveDir: root,
    loader: 'ts',
  },
  bundle: true,
  platform: 'node',
  write: false,
  format: 'cjs',
}).outputFiles[0].text;
const { parseNiiHeaderQuick, extractSingleSlice } = new Function(
  'module',
  'require',
  script + ';return module.exports',
)({}, require);

function fixture(v2, le, code, width, kind) {
  const start = v2 ? 544 : 352;
  const bytes = Buffer.alloc(start + 5 * 4 * 3 * 2 * width);
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const real = (i, n) => v[v2 ? 'setFloat64' : 'setFloat32'](i, n, le);
  const step = v2 ? 8 : 4;
  v.setInt32(0, v2 ? 540 : 348, le);
  bytes.write(v2 ? 'n+2\0' : 'n+1\0', v2 ? 4 : 344);
  [4, 5, 4, 3, 2].forEach((n, i) => (v2 ? v.setBigInt64(16 + i * 8, BigInt(n), le) : v.setInt16(40 + 2 * i, n, le)));
  v.setInt16(v2 ? 12 : 70, code, le);
  v.setInt16(v2 ? 14 : 72, 8 * width, le);
  [-1, 0.75, 1.25, 2, 0.5].forEach((n, i) => real((v2 ? 104 : 76) + step * i, n));
  if (v2) v.setBigInt64(168, 544n, le);
  else real(108, 352);
  real(v2 ? 176 : 112, code === 2 ? 0 : -0.25);
  real(v2 ? 184 : 116, 15);
  v[v2 ? 'setInt32' : 'setInt16'](v2 ? 344 : 252, 1, le);
  v[v2 ? 'setInt32' : 'setInt16'](v2 ? 348 : 254, le ? 2 : 0, le);
  [0, 0, 1, 100, -14, 8].forEach((n, i) => real((v2 ? 352 : 256) + step * i, n));
  [0, 1, 0, 10, -2, 0, 0, 3, 0, 0, 3, -5].forEach((n, i) => real((v2 ? 400 : 280) + step * i, n));
  if (v2) v.setInt32(500, 10, le);
  else v.setUint8(123, 10);
  bytes.write('synthetic', v2 ? 240 : 148);
  for (let i = 0; i < 120; i++)
    v['set' + kind](start + i * width, code === 512 ? 65535 - i : code === 64 ? i + 0.125 : i, le);
  return bytes;
}

async function test(directory) {
  let checked = 0,
    files = 0;
  const f = path.join(directory, 'test.nii');
  for (const v2 of [false, true])
    for (const le of [true, false])
      for (const type of [
        [2, 1, 'Uint8'],
        [256, 1, 'Int8'],
        [4, 2, 'Int16'],
        [512, 2, 'Uint16'],
        [8, 4, 'Int32'],
        [768, 4, 'Uint32'],
        [16, 4, 'Float32'],
        [64, 8, 'Float64'],
      ]) {
        const raw = fixture(v2, le, ...type);
        const parsed = parseNiiHeaderQuick(raw);
        const json = native.parseHeader(raw);
        assert.ok(json && parsed);
        const h = JSON.parse(json);
        for (const key of Object.keys(parsed)) assert.deepEqual(h[key], parsed[key], key);
        fs.writeFileSync(f, raw);
        assert.deepEqual(JSON.parse(native.mmapParseHeader(f).header), h);
        const preview = native.extractPreview(raw);
        const mapped = native.mmapExtractPreview(f);
        for (const axis of ['axial', 'coronal', 'sagittal']) {
          const size = axis === 'axial' ? 3 : axis === 'coronal' ? 4 : 5;
          const indices = Array.from({ length: size }, (_, i) => i);
          const batch = native.mmapExtractSliceBatch(f, json, axis, indices);
          for (const i of indices) {
            const expected = Buffer.from(extractSingleSlice(raw, parsed, axis, i, 0).buffer);
            assert.deepEqual(native.extractSlice(raw, json, axis, i, 1), expected);
            assert.deepEqual(native.mmapExtractSlice(f, json, axis, i, 1), expected);
            assert.deepEqual(batch[i], expected);
            if (i === Math.floor(size / 2)) {
              assert.deepEqual(preview[axis], expected);
              assert.deepEqual(mapped[axis], expected);
            }
            checked++;
          }
        }
        assert.equal(native.extractSlice(raw.subarray(0, -1), json, 'axial', 0, 1), null);
        assert.equal(native.extractSlice(raw, JSON.stringify({ ...h, bytesPerVoxel: 0 }), 'axial', 0, 1), null);
        assert.equal(native.parseHeader(raw.subarray(0, v2 ? 539 : 347)), null);
        assert.ok(native.mmapGetVolumeStats(f, json));
        files++;
      }
  const raw = fixture(true, false, 512, 2, 'Uint16');
  // Include a last 16-bit voxel at the very end of the file, with no padding.
  raw.writeBigInt64BE(1n, 48);
  const one = raw.subarray(0, 544 + 60 * 2);
  assert.deepEqual(
    native.extractSlice(one, native.parseHeader(one), 'axial', 2, 1),
    Buffer.from(extractSingleSlice(one, parseNiiHeaderQuick(one), 'axial', 2).buffer),
  );
  const compressed = zlib.gzipSync(one);
  fs.writeFileSync(f + '.gz', compressed);
  assert.deepEqual(await native.fastDecompressGzipFileAsync(f + '.gz'), one);
  assert.deepEqual(await native.fastDecompressGzipParallelAsync(f + '.gz'), one);
  console.log(process.arch, process.version, files, 'headers,', checked, 'planes, edge voxel and gzip passed');
}
const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'niftispy-native-'));
test(folder)
  .catch((e) => {
    console.error(e);
    process.exitCode = 1;
  })
  .finally(() => fs.rmSync(folder, { recursive: true, force: true }));
