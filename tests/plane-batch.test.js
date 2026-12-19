const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const zlib = require('node:zlib');
const esbuild = require('esbuild');
const { productionRuntime } = require('./helpers/production-runtime');

const code = esbuild.buildSync({
  stdin: {
    contents: "export * from './src/proxy/planeBatch'; export * from './src/nifti/sliceExtractor';",
    resolveDir: path.join(__dirname, '..'),
    loader: 'ts',
  },
  bundle: true,
  platform: 'node',
  format: 'cjs',
  write: false,
});
const mod = { exports: {} };
new Function('module', 'exports', 'require', code.outputFiles[0].text)(mod, mod.exports, require);
const { readCachedPlane, extractLocalSliceRaw, extractSingleSlice, sampleSlice } = mod.exports;

function fixture(t, { nx = 19, ny = 17, nz = 13, datatype = 4, big = false } = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'niftispy-planes-'));
  const file = path.join(dir, 'sample.nii');
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const [bpv, write] = {
    2: [1, 'setUint8'],
    4: [2, 'setInt16'],
    8: [4, 'setInt32'],
    16: [4, 'setFloat32'],
    64: [8, 'setFloat64'],
    256: [1, 'setInt8'],
    512: [2, 'setUint16'],
    768: [4, 'setUint32'],
  }[datatype];
  const header = {
    nx,
    ny,
    nz,
    nt: 2,
    datatype,
    bytesPerVoxel: bpv,
    bitpix: bpv * 8,
    littleEndian: !big,
    voxOffset: 352,
    scl_slope: -2,
    scl_inter: 15,
  };
  const data = Buffer.alloc(352 + nx * ny * nz * 2 * bpv);
  const dv = new DataView(data.buffer, data.byteOffset, data.length);
  dv.setInt32(0, 348, !big);
  [4, nx, ny, nz, 2].forEach((n, i) => dv.setInt16(40 + i * 2, n, !big));
  dv.setInt16(70, datatype, !big);
  dv.setInt16(72, bpv * 8, !big);
  dv.setFloat32(108, 352, !big);
  dv.setFloat32(112, -2, !big);
  dv.setFloat32(116, 15, !big);
  data.write('n+1\0', 344);
  for (let i = 0; i < 2 * nx * ny * nz; i++) dv[write](352 + i * bpv, (((i * 17) % 2003) - 1050) / 4, !big);
  fs.writeFileSync(file, data, { mode: 0o444 });
  const entry = { id: '1', sourceStamp: 'v1', headerCache: header, sliceCache: new Map(), unpackPath: file };
  const get = (axis, index, step = 1, raw = true, time = 1, signal = new AbortController().signal, inflate) =>
    readCachedPlane(entry, file, header, axis, index, time, step, raw, signal, inflate);
  const expected = (axis, index, step = 1, time = 1) =>
    sampleSlice(
      extractSingleSlice(data, header, axis, index, time),
      axis === 'sagittal' ? ny : nx,
      axis === 'axial' ? ny : nz,
      step,
    );
  return { data, header, file, entry, get, expected };
}

// Count positioned reads, including their intervals, without timing assertions.
function watchReads(t, file, shortRead = Infinity) {
  const open = fs.promises.open,
    reads = [];
  const activity = { reads, opens: 0, closes: 0 };
  fs.promises.open = async (...args) => {
    const fd = await open(...args);
    if (args[0] !== file) return fd;
    assert.equal(args[1], 'r');
    activity.opens++;
    const read = fd.read.bind(fd),
      close = fd.close.bind(fd);
    fd.read = async (buf, offset, length, position) => {
      const n = Math.min(length, shortRead);
      reads.push([position, position + n]);
      return read(buf, offset, n, position);
    };
    fd.close = () => {
      activity.closes++;
      return close();
    };
    return fd;
  };
  t.after(() => {
    fs.promises.open = open;
  });
  return activity;
}

test('native, legacy and sampled planes share an exact 4D source across scalar types and endian orders', async (t) => {
  for (const datatype of [2, 4, 8, 16, 64, 256, 512, 768])
    for (const big of [false, true]) {
      const { get, expected, file, header } = fixture(t, { datatype, big });
      const raw = !big && [2, 4, 256, 512].includes(datatype);
      for (const axis of ['axial', 'coronal', 'sagittal']) {
        // Last group is short. Request a coarse plane, upgrade, reuse and change timepoint.
        const idx = (axis === 'axial' ? header.nz : axis === 'coronal' ? header.ny : header.nx) - 1;
        for (const [step, time] of [
          [4, 1],
          [2, 1],
          [1, 1],
          [3, 1],
          [32, 1],
          [1, 0],
        ]) {
          const actual = await get(axis, idx, step, true, time);
          assert.equal(!!actual.raw, raw);
          if (raw) {
            const native = await extractLocalSliceRaw(file, header, axis, idx, time, step);
            assert.deepEqual(actual.data, Buffer.from(native.data));
            assert.deepEqual(actual.raw, { dtype: datatype, slope: -2, inter: 15 });
          }
          const scaled = await get(axis, idx, step, false, time);
          assert.equal(scaled.raw, undefined);
          assert.deepEqual(
            new Float32Array(scaled.data.buffer, scaled.data.byteOffset, scaled.data.length / 4),
            expected(axis, idx, step, time),
            axis + ' dtype ' + datatype + ' big ' + big,
          );
        }
      }
    }
});

for (const axis of ['coronal', 'sagittal'])
  test(axis + ' preview promotion only reads the missing rows, including on short reads', async (t) => {
    const { file, get, expected, header } = fixture(t);
    const io = watchReads(t, file, 71);
    const preview = await get(axis, 8, 4);
    assert.equal(preview.source, 'disk');
    assert.ok(io.reads.length);
    const bytes = io.reads.reduce((sum, [start, end]) => sum + end - start, 0);
    assert.ok(bytes <= (header.nx * header.ny * header.nz * 2) / 4);
    const full = await get(axis, 9, 1, false);
    assert.deepEqual(new Float32Array(full.data.buffer), expected(axis, 9));
    const prior = io.reads.length;
    for (let idx = 8; idx < 16; idx++) {
      const adjacent = await get(axis, idx, 1, false);
      assert.equal(adjacent.source, 'memory');
      assert.deepEqual(new Float32Array(adjacent.data.buffer), expected(axis, idx));
    }
    assert.equal(io.reads.length, prior);
    io.reads.sort((a, b) => a[0] - b[0]);
    for (let i = 1; i < io.reads.length; i++)
      assert.ok(io.reads[i][0] >= io.reads[i - 1][1], 'preview source rows cannot be reread');
    assert.equal(io.opens, 2);
    assert.equal(io.closes, 2);
  });

test('one descriptor per batch serves concurrent readers and honours independent cancellation', async (t) => {
  const { file, get, entry, expected } = fixture(t, { nx: 257, ny: 129, nz: 18 });
  const io = watchReads(t, file);
  const first = new AbortController();
  const aborted = get('sagittal', 8, 1, true, 1, first.signal);
  const neighbour = get('sagittal', 9, 1, false);
  const sampled = get('sagittal', 10, 4, false);
  first.abort();
  await assert.rejects(aborted, { name: 'AbortError' });
  const [a, b] = await Promise.all([neighbour, sampled]);
  assert.equal(io.opens, 1);
  assert.equal(io.closes, 1);
  assert.equal(entry.sliceBatches.size, 0);
  assert.ok(io.reads.length < 18, 'contiguous z planes should be tiled together');
  assert.ok(io.reads.every(([from, to]) => to - from <= 1024 * 1024));
  assert.deepEqual(new Float32Array(a.data.buffer), expected('sagittal', 9));
  assert.deepEqual(new Float32Array(b.data.buffer), expected('sagittal', 10, 4));
});

test('the last cancelled reader stops the job and a stale source can never populate the cache', async (t) => {
  const { entry, get } = fixture(t);
  let stopped = false;
  const held = (_i, _n, signal) =>
    new Promise((_, reject) =>
      signal.addEventListener('abort', () => {
        stopped = true;
        reject(signal.reason);
      }),
    );
  const a = new AbortController();
  const job = get('coronal', 1, 1, false, 0, a.signal, held);
  a.abort();
  await assert.rejects(job, { name: 'AbortError' });
  assert.ok(stopped);
  assert.equal(entry.sliceBatches.size, 0);
  assert.equal(entry.sliceCache.size, 0);
  const pending = get('coronal', 2);
  entry.sourceStamp = 'v2';
  await assert.rejects(pending, /Source changed/);
  assert.equal(entry.sliceCache.size, 0);
});

test('zero disk budget uses one gzip pass for neighbours and both resolutions', async (t) => {
  const { data, file, expected } = fixture(t);
  const gz = file + '.gz';
  fs.writeFileSync(gz, zlib.gzipSync(data));
  const p = await productionRuntime();
  const old = p.testConfig.remoteCacheBudgetMB;
  p.testConfig.remoteCacheBudgetMB = 0;
  t.after(() => {
    p.testConfig.remoteCacheBudgetMB = old;
  });
  const proxy = new p.LocalFileProxy();
  t.after(() => proxy.stop());
  await proxy.start();
  const url = proxy.registerFile({ scheme: 'file', fsPath: gz, toString: () => 'file://' + gz });
  const base = url.replace('/file/', '/slice/');
  for (const axis of ['coronal', 'sagittal']) {
    const one = await p.fetchHostSlice(base + '/' + axis + '/8?t=1&factor=4');
    const two = await p.fetchHostSlice(base + '/' + axis + '/9?t=1&factor=1');
    assert.match(one.serverTiming, /desc="gzip"/);
    assert.match(two.serverTiming, /desc="memory"/);
    assert.deepEqual(new Float32Array(one.data.buffer, one.data.byteOffset, one.data.length / 4), expected(axis, 8, 4));
    assert.deepEqual(new Float32Array(two.data.buffer, two.data.byteOffset, two.data.length / 4), expected(axis, 9));
  }
  const entry = proxy.getEntry(url.split('/').at(-1));
  assert.equal(entry.dataCache, undefined);
  assert.ok(!entry.unpackPath);
  assert.ok(entry.sliceCache.size <= 64);
});

test('bounded jobs and plane cache stay within the entry budget during random access', async (t) => {
  const { entry, get } = fixture(t, { nx: 132, ny: 4, nz: 8 });
  let active = 0,
    peak = 0;
  const inflate = async (_i, n) => {
    peak = Math.max(++active, peak);
    await new Promise((resolve) => setImmediate(resolve));
    active--;
    return Array.from({ length: n }, () => new Float32Array(4 * 8));
  };
  await Promise.all(Array.from({ length: 16 }, (_, i) => get('sagittal', i * 8, 1, false, 1, undefined, inflate)));
  assert.ok(peak <= 3);
  assert.equal(entry.sliceBatches.size, 0);
  assert.ok(entry.sliceCache.size <= 64);
});

test('wide rows are split into bounded tiles without losing their last column', async (t) => {
  const { file, get, expected } = fixture(t, { nx: 140001, ny: 3, nz: 2, datatype: 64 });
  const io = watchReads(t, file);
  const result = await get('coronal', 2, 1, false);
  assert.deepEqual(new Float32Array(result.data.buffer), expected('coronal', 2));
  const last = await get('sagittal', 140000, 1, false);
  assert.deepEqual(new Float32Array(last.data.buffer), expected('sagittal', 140000));
  assert.ok(io.reads.every(([from, to]) => to - from <= 1024 * 1024));
  assert.equal(io.opens, io.closes);
});

test('the byte budget evicts oldest planes even below the entry limit', () => {
  const entry = { sliceCache: new Map() };
  for (let i = 0; i < 9; i++) entry.sliceCache.set(i, { data: { length: 8 * 1024 * 1024 }, timestamp: i });
  mod.exports.trimSliceCache(entry);
  assert.equal(entry.sliceCache.size, 8);
  assert.equal(entry.sliceCache.has(0), false);
});
