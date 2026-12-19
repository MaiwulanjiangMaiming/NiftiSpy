const test = require('node:test');
const assert = require('node:assert/strict');
const { sourceRuntime } = require('./helpers/source-runtime');
const { readNavigationVolume, navigationSlice } = sourceRuntime('webview/viewer/navigation.ts', [
  'readNavigationVolume',
  'navigationSlice',
]);
const h = { nx: 9, ny: 7, nz: 5 };
const data = Float32Array.from(
  { length: 24 },
  (_, i) => 100 * Math.floor(i / 12) + 10 * (Math.floor(i / 4) % 3) + (i % 4),
);
const msg = { factor: 2, outNx: 4, outNy: 3, outNz: 2, data: data.buffer };
const nav = readNavigationVolume(msg, h);

test('moving previews preserve xyz order, interpolation, negative values and singleton edges', () => {
  for (const [axis, w, height, expected] of [
    ['axial', 4, 3, [50, 51, 52, 53, 60, 61, 62, 63, 70, 71, 72, 73]],
    ['coronal', 4, 2, [5, 6, 7, 8, 105, 106, 107, 108]],
    ['sagittal', 3, 2, [0.5, 10.5, 20.5, 100.5, 110.5, 120.5]],
  ]) {
    const plane = navigationSlice(nav, axis, 1, 0);
    assert.equal(plane.approximate, true);
    assert.deepEqual([plane.width, plane.height, plane.index, plane.time, plane.factor], [w, height, 1, 0, 2]);
    assert.deepEqual([...plane.data], expected);
    assert.equal(navigationSlice(nav, axis, 1, 1), undefined);
  }
  assert.deepEqual([...navigationSlice(nav, 'sagittal', 8, 0).data], [3, 13, 23, 103, 113, 123]);
  const tiny = readNavigationVolume(
    { factor: 4, outNx: 1, outNy: 1, outNz: 1, data: Float32Array.of(-3).buffer },
    { nx: 1, ny: 3, nz: 2 },
  );
  assert.deepEqual([...navigationSlice(tiny, 'coronal', 2, 0).data], [-3]);
});

test('ignore malformed, over-budget and mismatched grids', () => {
  for (const bad of [
    { factor: 1 },
    { factor: 3 },
    { outNy: 2 },
    { data: new ArrayBuffer(4) },
    { data: [1] },
    { data: null },
  ])
    assert.equal(readNavigationVolume({ ...msg, ...bad }, h), undefined);
  assert.equal(
    readNavigationVolume(
      { factor: 2, outNx: 128, outNy: 128, outNz: 64, data: new ArrayBuffer(4 * 1024 * 1024) },
      { nx: 256, ny: 256, nz: 128 },
    ),
    undefined,
  );
});

function setup(grid, t = 0) {
  const timers = new Set(),
    raf = [],
    sent = [],
    paints = [];
  let clock = 0;
  const rt = sourceRuntime('webview/viewer.ts', ['refreshSlices', 'setCurrentSlice', 'scheduleExactSlice'], {
    performance: { now: () => clock },
    hostSliceMode: true,
    isGzip: true,
    header: h,
    volumeData: null,
    volumeHasTimepoint: () => false,
    images: [{ navigation: grid }],
    activeImageIdx: 0,
    timeIdx: t,
    currentLoadId: 'image-1',
    getActiveDownsample: () => 4,
    hostSliceCache: new Map(),
    hostSliceCacheKey: (a, i, f, t) => [a, i, f, t].join('/'),
    navigationSlice,
    sliceIdx: { axial: 0, coronal: 0, sagittal: 0 },
    interactiveAxes: new Set(),
    currentSlices: {},
    sliceAbortControllers: new Map(),
    sliceQualityTimers: {},
    sliceFailureCounts: {},
    crosshairVisible: false,
    window: {
      setTimeout(fn) {
        timers.add(fn);
        return fn;
      },
      clearTimeout(fn) {
        timers.delete(fn);
      },
    },
    requestAnimationFrame: (fn) => raf.push(fn),
    requestSliceFrame: async (axis, factor) => {
      sent.push([axis, rt.sliceIdx[axis], factor, rt.timeIdx]);
      return true;
    },
    updateSliceInfo() {},
    scheduleSingleViewRender: (axis) => paints.push(rt.currentSlices[axis]),
    updateSingleView: (axis) => paints.push(axis),
    perfMonitor: { renderTimes: [] },
    publishPerfMonitor() {},
    isAbortError: () => false,
    reportSliceFailure(_, e) {
      throw e;
    },
  });
  return {
    rt,
    timers,
    sent,
    paints,
    tick(ms) {
      clock += ms;
      for (const cb of raf.splice(0)) cb();
    },
  };
}

for (const axis of ['coronal', 'sagittal']) {
  test(
    axis + ' gives immediate local feedback and requests one exact frame after reversal even with clamped timers',
    async () => {
      const { rt, timers, sent, paints, tick } = setup(nav);
      for (const idx of [1, 2, 3, 4, 3, 2]) {
        rt.sliceIdx[axis] = idx;
        await rt.refreshSlices([axis], true);
        tick(16);
      }
      assert.equal(timers.size, 1);
      assert.deepEqual(sent, []);
      assert.deepEqual(
        paints.map((p) => p.index),
        [1, 2, 3, 4, 3, 2],
      );
      assert.ok(paints.every((p) => p.approximate));
      const oldTimer = [...timers][0];
      tick(80);
      oldTimer();
      assert.equal(timers.size, 0);
      assert.deepEqual(sent, [[axis, 2, 1, 0]]);
    },
  );
  test(axis + ' never waits for wheel idle without a grid or at time > 0', async () => {
    for (const [grid, time] of [
      [undefined, 0],
      [nav, 1],
    ]) {
      const { rt, timers, sent, paints } = setup(grid, time);
      for (let i = 0; i < 50; i++) {
        rt.sliceIdx[axis] = i % 6;
        await rt.refreshSlices([axis], true);
      }
      assert.equal(sent.length, 50);
      assert.ok(sent.every((e) => e[2] === 1 && e[3] === time));
      assert.equal(paints.length, 50);
      assert.equal(timers.size, 0);
    }
  });
}
test('cached exact revisits supersede pending upgrades and source switches cannot revive them', async () => {
  const { rt, sent, timers, tick } = setup(nav);
  await rt.refreshSlices(['sagittal', 'coronal'], true);
  rt.hostSliceCache.set('sagittal/1/1/0', { data: Float32Array.of(42), width: 1, height: 1 });
  rt.sliceIdx.sagittal = 1;
  await rt.refreshSlices(['sagittal'], true);
  assert.equal(rt.currentSlices.sagittal.factor, 1);
  assert.equal(rt.currentSlices.sagittal.data[0], 42);
  assert.equal(timers.size, 1);
  rt.currentLoadId = 'image-2';
  tick(100);
  assert.deepEqual(sent, []);
});
