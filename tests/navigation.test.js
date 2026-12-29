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
    missStartedAt: {}, hostSliceSlowKnown: {}, hostSliceSlow: {},
    getAxisGeometry: () => ({width:9, height:7}),
    scheduleHostSlicePrefetch() {},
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
    hostPrefetchInflight: new Map(),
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

test('a partial scan renders only completed rows and refuses axial requests beyond them', async () => {
  const grid = readNavigationVolume({ ...msg, rows: 1, data: data.slice(0, 12).buffer }, h);
  assert.deepEqual([...navigationSlice(grid, 'axial', 0, 0).data], [...data.slice(0, 12)]);
  assert.equal(navigationSlice(grid, 'axial', 1, 0), undefined);
  const frame = navigationSlice(grid, 'sagittal', 1, 0);
  assert.equal(frame.scannedRows, 1);
  assert.equal(frame.approximate, true);
  assert.deepEqual([...frame.data], [0.5, 10.5, 20.5, NaN, NaN, NaN]);
  for (const rows of [0, -1, 1.5, 3]) assert.equal(readNavigationVolume({ ...msg, rows }, h), undefined);
  const { rt, paints, tick, sent } = setup();
  rt.images[0].scanningGrid = grid;
  await rt.refreshSlices(['coronal', 'sagittal'], true);
  assert.deepEqual(
    paints.map((p) => p.scannedRows),
    [1, 1],
  );
  assert.deepEqual(sent, []);
  tick(100);
  assert.equal(sent.length, 2);
  assert.ok(sent.every((args) => args[2] === 1));
});

test('an early grid fills unscanned views, grows as rows arrive and never replaces exact data', () => {
  const hdr = { ...h, nz: 12 };
  const image = {};
  const initial = { data: new Float32Array(63), factor: 1, index: 1, time: 0 };
  const rt = sourceRuntime('webview/viewer.ts', ['applyRemoteOrthoPreview', 'rememberExactPreview'], {
    header: hdr,
    volumeData: null,
    fullVolumeLoaded: false,
    timeIdx: 0,
    images: [image],
    activeImageIdx: 0,
    enableLOD: true,
    currentSlices: { axial: initial },
    sliceIdx: { axial: 1, coronal: 2, sagittal: 3 },
    globalMin: 0,
    globalMax: 1,
    interactiveAxes: new Set(),
    readNavigationVolume,
    navigationSlice,
    toFloat32Array: (v) => v ?? new Float32Array(0),
    updateSliderValues() {},
    renderAllViews() {},
  });
  const send = (rows, scannedRows = 2 * rows) =>
    rt.applyRemoteOrthoPreview({
      scannedRows,
      progressGrid: { ...msg, outNz: 6, rows, data: Float32Array.from({ length: 12 * rows }, (_, i) => i).buffer },
    });
  send(2);
  assert.equal(rt.currentSlices.axial, initial);
  assert.equal(rt.currentSlices.coronal.scannedRows, 2);
  assert.equal(rt.currentSlices.sagittal.scannedRows, 2);
  assert.equal(image.preview, undefined);
  const exact = { index: 3, time: 0, factor: 1, data: new Float32Array(7 * 12) };
  rt.currentSlices.sagittal = exact;
  rt.interactiveAxes.add('coronal');
  send(4, 3);
  assert.equal(rt.currentSlices.coronal.scannedRows, 2, 'unread rows must stay masked');
  send(4);
  assert.equal(rt.currentSlices.coronal.scannedRows, 4);
  assert.equal(rt.currentSlices.sagittal, exact);
  assert.equal(image.preview, undefined);
  rt.timeIdx = 1;
  send(5);
  assert.equal(rt.currentSlices.coronal.scannedRows, 4);
});

test('the webview remembers recent complete navigation grids only within the same route and byte budget',()=>{
  const {NavigationCache}=sourceRuntime('webview/viewer/navigation.ts',['NavigationCache']);
  const lru=new NavigationCache(data.byteLength*2,3);
  const route={entryId:'1',token:'a'};
  for(const time of [0,1]) lru.set(route,{...nav,time});
  assert.equal(lru.get(route,0).time,0);
  lru.set(route,{...nav,time:2});
  assert.equal(lru.get(route,1),undefined);
  lru.set(route,{...nav,time:3,rows:1});
  assert.equal(lru.get(route,3),undefined);
  assert.equal(lru.get(route,2).time,2);
  assert.equal(lru.get({...route,token:'b'},0),undefined);
});

test('a raw NPZ relay asks for full resolution immediately, without an intermediate blurry repaint',async()=>{
 const {rt,sent,paints,timers,tick}=setup(nav);
 rt.isGzip=false;
 rt.images[0].name='image.npz';
 await rt.refreshSlices(['axial'],true);
 assert.deepEqual(sent,[['axial',0,1,0]]);
 assert.deepEqual(paints,['axial']);
 tick(120);
 assert.equal(timers.size,0);
 assert.deepEqual(paints,['axial']);
});

test('a late exact request allows a marked preview, then replaces it without another transfer',async()=>{
 const {rt,paints,tick}=setup(nav);
 rt.isGzip=false;
 let resolve, count=0;
 rt.requestSliceFrame=()=>{count++;return new Promise(r=>{resolve=r;});};
 const result=rt.refreshSlices(['axial'],true);
 tick(30);assert.equal(paints.length,0);
 tick(20);assert.equal(paints[0].approximate,true);
 resolve(true);await result;
 assert.equal(count,1);
 assert.equal(paints[1],'axial');
});

test('switching back to a cached timepoint never requests the grid twice',()=>{
 const {NavigationCache}=sourceRuntime('webview/viewer/navigation.ts',['NavigationCache']);
 const route={entryId:'f'},img={route,loadId:'id',name:'image.npz',preParsedHeader:h,header:{...h,nt:3},navigation:nav};
 const navigationCache=new NavigationCache();
 const sent=[];
 const rt=sourceRuntime('webview/viewer.ts',['requestNavigationGrid'],{
   gridRequest:undefined, timeIdx:1, images:[img],activeImageIdx:0,enableLOD:true,hostSliceMode:true,
   navigationCache,window:{clearTimeout(){},setTimeout(fn){return fn;}},requestAnimationFrame(){},
   scheduleMIPRender(){},vscode:{postMessage:m=>sent.push(m)}
 });
 rt.requestNavigationGrid();
 assert.equal(img.navigation,undefined);
 const timer=rt.gridRequest;timer();
 assert.equal(sent[0].time,1);
 img.navigation={...nav,time:1};
 rt.timeIdx=0;
 rt.requestNavigationGrid();
 assert.equal(img.navigation,nav);
 assert.equal(rt.gridRequest,undefined);
 assert.equal(sent.length,1);
});
