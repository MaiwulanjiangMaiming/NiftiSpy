const test = require('node:test');
const assert = require('node:assert/strict');
const { gzipSync } = require('node:zlib');
const { buildSync } = require('esbuild');
const { sourceRuntime } = require('./helpers/source-runtime');

const runtime = { exports: {} };
const code = buildSync({
  stdin: {
    contents: `
    export * from './src/nifti/voxelData';
    export * from './webview/viewer/spatialUnits';
    export * from './webview/viewer/relayTransfer';
    export * from './webview/viewer/compareRenderer';
  `,
    loader: 'ts',
    resolveDir: process.cwd(),
  },
  bundle: true,
  write: false,
  platform: 'node',
  format: 'cjs',
}).outputFiles[0].text;
new Function('module', 'exports', code)(runtime, runtime.exports);
const { volumeLayout, volumeView, sampleRange, RelayTransfer, CompareRenderer } = runtime.exports;
const h = { nx: 2, ny: 1, nz: 1, nt: 2, datatype: 4, bytesPerVoxel: 2, voxOffset: 0, littleEndian: false };

test('unaligned BE data with two frames is decoded without mutating a shared source', () => {
  const raw = Uint8Array.of(55, 0, 1, 255, 255, 0, 253, 0, 10, 55);
  const previous = raw.slice();
  const data = volumeView(raw.subarray(1, -1), h);
  assert.deepEqual([...data], [1, -1, 253, 10]);
  assert.deepEqual(sampleRange(data, { ...h, scl_slope: -2, scl_inter: 1 }), { min: -505, max: 3 });
  assert.deepEqual(sampleRange(data, { ...h, scl_slope: 0, scl_inter: 1 }), { min: -1, max: 253 });
  assert.deepEqual(raw, previous);
});

test('aligned LE Float64 keeps precision, respects offset and skips non-finite values in range', () => {
  const a = new Float64Array([999, 1 + 2 ** -40, Infinity, NaN, 2]);
  const f = { ...h, datatype: 64, bytesPerVoxel: 8, voxOffset: 8, littleEndian: true };
  const data = volumeView(new Uint8Array(a.buffer), f);
  assert.ok(data instanceof Float64Array);
  assert.equal(data[0], 1 + 2 ** -40);
  assert.deepEqual(sampleRange(data, f), { min: data[0], max: 2 });
});

test('truncated last frame, inconsistent strides and unsafe dimensions fail before allocation', () => {
  for (const [override, length] of [
    [{}, 7],
    [{ bytesPerVoxel: 1 }, 8],
    [{ voxOffset: -1 }, 9],
    [{ nt: 1.5 }, 9],
    [{ nu: 3 }, 64],
    [{ nz: 2 ** 52 }, Number.MAX_SAFE_INTEGER],
  ]) {
    assert.throws(() => volumeLayout({ ...h, ...override }, length));
  }
});

function makeChunks(input, loadId = 'a', isGzip = false) {
  const data = isGzip ? gzipSync(input) : Buffer.from(input);
  return [0, 1, 2].map((index) => ({
    loadId,
    index,
    total: 3,
    fileSize: data.length,
    validationToken: 'version',
    isGzip,
    chunk: Uint8Array.from(
      data.subarray(Math.floor((index * data.length) / 3), Math.floor(((index + 1) * data.length) / 3)),
    ).buffer,
  }));
}
test('interleaved raw and gzip transfers accept reordering and ignore duplicate chunks', async () => {
  const a = makeChunks('abcdef'),
    b = makeChunks('second file', 'b', true);
  const A = new RelayTransfer(a[0]),
    B = new RelayTransfer(b[0]);
  const outputs = [A, B].map((t) => new Response(t.body).text());
  A.push(a[2]);
  B.push(b[0]);
  A.push(a[2]);
  B.push(b[2]);
  A.push(a[0]);
  A.push(a[0]);
  assert.equal(B.push(b[1]), 1);
  assert.equal(A.push(a[1]), 1);
  assert.deepEqual(await Promise.all(outputs), ['abcdef', 'second file']);
});
test('changing identity, source, byte counts or compression aborts a transfer', async () => {
  const pieces = makeChunks('abcdef');
  for (const change of [
    { validationToken: 'new' },
    { loadId: 'b' },
    { fileSize: 10 },
    { total: 4 },
    { index: 3 },
    { isGzip: true },
    { chunk: new ArrayBuffer(9) },
    { chunk: new ArrayBuffer(1) },
  ]) {
    const t = new RelayTransfer(pieces[0]);
    const read = new Response(t.body).text();
    t.push(pieces[0]);
    t.push(pieces[1]);
    assert.throws(() => t.push({ ...pieces[2], ...change }));
    t.abort(new Error('retry'));
    await assert.rejects(read, /retry/);
  }
});
test('missing transfer sequence times out and rejects the reader', async () => {
  const pieces = makeChunks('abcdef');
  const t = new RelayTransfer(pieces[1], 10);
  t.push(pieces[1]);
  await assert.rejects(new Response(t.body).text(), /Missing volume chunks/);
});

test('overlay samples registered coordinates at the displayed time with the image scale', () => {
  const img = {
    header: h,
    data: new Float32Array([1, 2, 10, 20]),
    slope: 2,
    inter: -1,
    align: { m: [1, 0, 0, 0.5, 0, 1, 0, 0, 0, 0, 1, 0] },
  };
  let frame = 1;
  const r = new CompareRenderer({ getTimeIdx: () => frame });
  assert.equal(r.sampleImageAtWorld(img, 0, 0, 0), 29);
  assert.equal(r.sampleImageAtWorld(img, 1.5, 0, 0), null);
  frame = 0;
  assert.equal(r.sampleImageAtWorld(img, 0, 0, 0), 2);
  frame = 5;
  assert.equal(r.sampleImageAtWorld(img, 0, 0, 0), 29);
});

test('a background volume fills only its own image and closed images stay closed', () => {
  const images = [{ loadId: 'background' }, { loadId: 'active' }],
    done = [];
  const rt = sourceRuntime('webview/viewer.ts', ['handleCachedVolume'], {
    currentLoadId: 'active',
    images,
    volumeLayout,
    volumeView,
    finishHostLoad: (id) => done.push(id),
    updateImagePicker() {},
  });
  const msg = {
    loadId: 'background',
    voxelData: Uint8Array.of(0, 1, 0, 2, 0, 3, 0, 4),
    header: h,
    globalMin: 1,
    globalMax: 4,
  };
  rt.handleCachedVolume(msg);
  assert.deepEqual([...images[0].data], [1, 2, 3, 4]);
  assert.equal(images[1].data, undefined);
  rt.handleCachedVolume({ ...msg, loadId: 'closed' });
  assert.deepEqual(done, ['background']);
  assert.equal(images.length, 2);
});

test('a stale wheel response cannot repaint or schedule a second full-quality fetch', async () => {
  const pending = [],
    drawn = [],
    timers = new Set();
  const rt = sourceRuntime('webview/viewer.ts', ['refreshSlices', 'requestSliceFrame', 'setCurrentSlice'], {
    header: h,
    currentLoadId: 'A',
    timeIdx: 0,
    volumeData: null,
    volumeHasTimepoint: () => false,
    getActiveDownsample: () => 2,
    sliceIdx: { axial: 0 },
    interactiveAxes: new Set(),
    sliceQualityTimers: {},
    sliceAbortControllers: new Map(),
    window: {
      clearTimeout: (f) => timers.delete(f),
      setTimeout: (f) => {
        timers.add(f);
        return f;
      },
    },
    updateSliceInfo() {},
    crosshairVisible: false,
    getAxisGeometry: () => ({ maxIndex: 5 }),
    hostSliceMode: true,
    isGzip: false,
    hostSliceSlow: {},
    scheduleHostSlicePrefetch() {},
    currentSlices: {},
    requestSliceFromHost: (axis, factor, index, signal) =>
      new Promise((resolve) =>
        pending.push({
          index,
          signal,
          factor,
          done: () => resolve({ index, factor, width: 1, height: 1, data: Float32Array.of(index), fromCache: true }),
        }),
      ),
    sliceDiag() {},
    sliceFailureCounts: {},
    isAbortError: () => false,
    reportSliceFailure: (_, e) => {
      throw e;
    },
    updateSingleView: () => drawn.push(rt.currentSlices.axial.data[0]),
    perfMonitor: { renderTimes: [] },
    publishPerfMonitor() {},
  });
  const first = rt.refreshSlices(['axial'], true);
  rt.sliceIdx.axial = 2;
  const latest = rt.refreshSlices(['axial'], true);
  assert.ok(pending[0].signal.aborted);
  pending[1].done();
  await latest;
  pending[0].done();
  await first;
  assert.deepEqual(drawn, [2]);
  assert.equal(timers.size, 1);
  [...timers][0]();
  assert.deepEqual(
    pending.map((p) => [p.index, p.factor]),
    [
      [0, 2],
      [2, 2],
      [2, 1],
    ],
  );
  rt.timeIdx = 1;
  pending[2].done();
  await new Promise((r) => setImmediate(r));
  assert.deepEqual(drawn, [2]);
});

test('measurement labels distinguish physical units and unknown or voxel-only grids', () => {
  const { spatialLabel } = runtime.exports;
  assert.equal(spatialLabel({ xyzt_units: 0 }, 'unscaled.nii'), 'unit');
  assert.equal(spatialLabel({ xyzt_units: 2 }, 'array.npy'), 'vox');
  assert.equal(spatialLabel({ xyzt_units: 0 }, 'map.MRCS'), 'Å');
  for (const code of [1, 2, 3, 10, 11]) assert.equal(spatialLabel({ xyzt_units: code }, 'scan.nii'), 'mm');
});
