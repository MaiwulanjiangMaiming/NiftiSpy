const test = require('node:test');
const assert = require('node:assert/strict');
const { buildSync } = require('esbuild');
const source = buildSync({
  stdin: {
    contents: `
  export * from './src/editor/stats';
  export * from './src/editor/voxelBuffer';
  export * from './src/nifti/voxelData';
 `,
    resolveDir: process.cwd(),
    loader: 'ts',
  },
  platform: 'node',
  format: 'cjs',
  bundle: true,
  write: false,
}).outputFiles[0].text;
const create = new Function('module', 'require', 'performance', 'setImmediate', source + ';return module.exports');
const { normalizeLocalVolume, computeVoxelStats, volumeView, sampleRange } = create(
  {},
  require,
  performance,
  setImmediate,
);
const cases = [
  [2, 'Uint8', 1],
  [256, 'Int8', 1],
  [4, 'Int16', 2],
  [512, 'Uint16', 2],
  [8, 'Int32', 4],
  [768, 'Uint32', 4],
  [16, 'Float32', 4],
  [64, 'Float64', 8],
];

for (const [datatype, kind, width] of cases) {
  test('local ' + kind + ' sampling and normalization use all frames and preserve adjacent bytes', async () => {
    for (const littleEndian of [true, false])
      for (const pooled of [false, true]) {
        const offset = pooled ? 3 : 16;
        const h = {
          nx: 3,
          ny: 2,
          nz: 2,
          nt: 3,
          datatype,
          bytesPerVoxel: width,
          bitpix: width * 8,
          littleEndian,
          scl_slope: -0.125,
          scl_inter: 77,
          voxOffset: offset,
        };
        const size = offset + 36 * width;
        const backing = new Uint8Array(size + (pooled ? 18 : 0)).fill(205);
        const raw = pooled ? backing.subarray(9, -9) : backing;
        const v = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
        for (let i = 0; i < 36; i++) {
          const x =
            datatype === 512 ? 65535 - i : datatype === 64 ? 1 + i + 1e-10 : datatype === 16 && i === 7 ? NaN : i;
          v['set' + kind](offset + width * i, x, littleEndian);
        }
        const original = backing.slice();
        const golden = volumeView(raw, h);
        const expected = sampleRange(golden, h);
        assert.deepEqual(computeVoxelStats(raw, h), expected);
        assert.deepEqual(backing, original, 'sampling is read-only');
        const norm = await normalizeLocalVolume(raw, h, new AbortController().signal);
        assert.equal(norm.voxelBytes, 36 * width);
        assert.equal(norm.header.littleEndian, true);
        assert.deepEqual(volumeView(norm.rawData, norm.header), golden);
        assert.deepEqual(computeVoxelStats(norm.rawData, norm.header), expected);
        if (pooled) {
          assert.equal(norm.header.voxOffset, 0);
          assert.equal(norm.rawData.buffer.byteLength, 36 * width);
          assert.deepEqual(backing, original);
        } else {
          assert.equal(norm.rawData.buffer, backing.buffer);
          assert.deepEqual(backing.subarray(0, offset), original.subarray(0, offset));
        }
      }
  });
}

test('large local byte swaps yield to cancellation, validate lengths and keep shared data intact', async () => {
  let t = 0,
    yields = 0;
  const ac = new AbortController();
  const api = create({}, require, { now: () => (t += 5) }, (fn) => {
    yields++;
    ac.abort();
    setImmediate(fn);
  });
  const h = {
    nx: 1024,
    ny: 1024,
    nz: 3,
    nt: 1,
    datatype: 4,
    bitpix: 16,
    bytesPerVoxel: 2,
    littleEndian: false,
    voxOffset: 0,
  };
  const raw = new Uint8Array(new SharedArrayBuffer(6 * 1024 * 1024));
  raw[0] = 71;
  await assert.rejects(api.normalizeLocalVolume(raw, h, ac.signal), { name: 'AbortError' });
  assert.equal(yields, 1);
  assert.equal(raw[0], 71);
  assert.equal(raw[1], 0);
  await assert.rejects(api.normalizeLocalVolume(raw, h, ac.signal), { name: 'AbortError' });
  const truncated = raw.subarray(0, -2);
  await assert.rejects(normalizeLocalVolume(truncated, h, new AbortController().signal), /Truncated/);
  assert.throws(() => computeVoxelStats(truncated, h), /Truncated/);
});
