const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const Module = require('node:module');
const esbuild = require('esbuild');
const zlib = require('node:zlib');
const { sourceRuntime } = require('./helpers/source-runtime');

let hostSlices;
async function loadHostSlices() {
  return (hostSlices ||= (async () => {
    const root = path.join(__dirname, '..');
    const built = await esbuild.build({
      stdin: { contents: `export * from './webview/viewer/hostSlices';`, resolveDir: root, loader: 'ts' },
      bundle: true,
      platform: 'node',
      format: 'cjs',
      write: false,
    });
    const filename = path.join(root, 'dist/viewer-host-slices.node.cjs');
    const mod = new Module(filename, module);
    mod.filename = filename;
    mod.paths = Module._nodeModulePaths(path.dirname(filename));
    mod._compile(built.outputFiles[0].text, filename);
    return mod.exports;
  })());
}

async function viewerHarness() {
  const slices = await loadHostSlices();
  const sent = [];
  const cache = new slices.HostSliceCache(1024 * 1024, 16);
  const pending = new Map();
  const inflight = new Map();
  const ctx = sourceRuntime(
    'webview/viewer.ts',
    [
      'hostSliceCacheKey',
      'cancelHostSliceRequest',
      'requestSliceFromHost',
      'sendHostSlicePrefetch',
      'trackHostPrefetch',
      'scheduleHostSlicePrefetch',
      'primeHostNeighbours',
      'handleSliceResponse',
      'resetHostSlicePending',
      'resetHostSliceState',
    ],
    {
      HOST_SLICE_TIMEOUT_MS: 12_000,
      HOST_SLICE_TRANSPORT: 2,
      hostSliceGzipSupported: slices.hostSliceGzipSupported,
      hostSliceKey: slices.hostSliceKey,
      planHostPrefetch: slices.planHostPrefetch,
      decodeHostSliceMessage: slices.decodeHostSliceMessage,
      hostSliceCache: cache,
      hostSlicePending: pending,
      hostSliceSeq: 0,
      hostSliceMode: true,
      hostSliceEntryId: 'e1',
      currentWebviewId: 'wv',
      timeIdx: 0, sliceAbortControllers:new Map(), interactiveAxes:new Set(),sliceQualityTimers:{},
      isGzip: false,
      hostPrefetchInflight: inflight,
      navigationCache: new Map(),
      header: {nt:12},
      sliceIdx: {axial:4,coronal:5,sagittal:6},
      shouldAutoloadFullVolume:()=>false, isVerySlowLink:()=>false,
      getAxisGeometry: () => ({width:128, height:128, maxIndex:64}),
      bandwidthEstimator: {qualityLevel:'high'},
      lastPlaneTime: {}, missStartedAt: {},
      hostPrefetchLastIndex: {},
      hostPrefetchDirection: {},
      hostSliceSlow: {},
      hostSliceSlowKnown: {},
      window: { setTimeout, clearTimeout },
      vscode: { postMessage: (message) => sent.push(message) },
      makeAbortError: () => Object.assign(new Error('Aborted'), { name: 'AbortError' }),
    },
  );
  return { ctx, sent, cache, pending, inflight };
}

test('a host slice request resolves through the transport-v2 envelope', async () => {
  const { ctx, sent, cache } = await viewerHarness();
  const controller = new AbortController();
  const request = ctx.requestSliceFromHost('axial', 1, 5, controller.signal);
  assert.equal(sent.length, 1);
  assert.equal(sent[0].type, 'sliceRequest');
  assert.equal(sent[0].transport, 2);
  assert.equal(sent[0].managedPrefetch, true);
  assert.equal(sent[0].prefetch, false);
  assert.equal(sent[0].index, 5);

  const native = new Int16Array([1, 2, 3, 4]);
  const gz = zlib.gzipSync(Buffer.from(native.buffer));
  await ctx.handleSliceResponse({
    requestId: sent[0].requestId,
    entryId: 'e1',
    axis: 'axial',
    index: 5,
    factor: 1,
    timeIdx: 0,
    width: 2,
    height: 2,
    data: new Uint8Array(gz).buffer,
    gzip: true,
    sliceFormat: 'raw',
    dtype: 4,
    slope: 2,
    inter: 1,
  });
  const frame = await request;
  assert.deepEqual(Array.from(frame.data), [3, 5, 7, 9]);
  assert.equal(frame.width, 2);
  assert.equal(frame.height, 2);
  assert.equal(cache.size, 1);

  // The second request for the same plane is answered from the client cache
  // and never reaches the host.
  const requestIdBefore = sent.length;
  const again = await ctx.requestSliceFromHost('axial', 1, 5, controller.signal);
  assert.equal(again.fromCache, true);
  assert.deepEqual(Array.from(again.data), [3, 5, 7, 9]);
  assert.equal(sent.length, requestIdBefore);
});

test('aborting a host request rejects the caller and tells the host to cancel', async () => {
  const { ctx, sent, pending } = await viewerHarness();
  const controller = new AbortController();
  const request = ctx.requestSliceFromHost('axial', 1, 6, controller.signal);
  const requestId = sent[0].requestId;
  controller.abort();
  await assert.rejects(request, (error) => error.name === 'AbortError');
  const cancel = sent.find((message) => message.type === 'sliceCancel');
  assert.ok(cancel, 'a sliceCancel message must be posted');
  assert.equal(cancel.requestId, requestId);
  assert.equal(pending.size, 0);
});

test('prefetch replies populate the cache without a pending caller', async () => {
  const { ctx, sent, cache, inflight } = await viewerHarness();
  ctx.sendHostSlicePrefetch('coronal', 3, 1);
  assert.equal(sent.length, 1);
  assert.equal(sent[0].prefetch, true);
  assert.equal(sent[0].transport, 2);
  assert.equal(inflight.size, 1);

  const plane = new Float32Array([4, 5, 6, 7]);
  await ctx.handleSliceResponse({
    requestId: sent[0].requestId,
    entryId: 'e1',
    axis: 'coronal',
    index: 3,
    factor: 1,
    timeIdx: 0,
    width: 2,
    height: 2,
    data: plane.buffer,
    sliceFormat: 'f32',
  });
  assert.equal(inflight.size, 0);
  const cached = cache.get('e1|coronal|3|f1|t0');
  assert.ok(cached);
  assert.deepEqual(Array.from(cached.data), [4, 5, 6, 7]);
});

test('a late plane from a superseded image never enters the new cache', async () => {
  const { ctx, sent, cache } = await viewerHarness();
  const request = ctx.requestSliceFromHost('axial', 1, 7, new AbortController().signal);
  const requestId = sent[0].requestId;
  ctx.hostSliceEntryId = 'e2';
  await ctx.handleSliceResponse({
    requestId,
    entryId: 'e1',
    axis: 'axial',
    index: 7,
    factor: 1,
    timeIdx: 0,
    width: 1,
    height: 1,
    data: new Float32Array([9]).buffer,
    sliceFormat: 'f32',
  });
  // The old request still resolves; it just must not seed e2's cache.
  assert.deepEqual(Array.from((await request).data), [9]);
  assert.equal(cache.size, 0);
});

test('reset clears the cache, rejects pending work and cancels prefetches', async () => {
  const { ctx, sent, cache, pending, inflight } = await viewerHarness();
  const request = ctx.requestSliceFromHost('axial', 1, 8, new AbortController().signal);
  ctx.sendHostSlicePrefetch('axial', 9, 1);
  assert.equal(pending.size, 1);
  assert.equal(inflight.size, 1);
  ctx.resetHostSliceState();
  await assert.rejects(request, (error) => error.name === 'AbortError');
  assert.equal(pending.size, 0);
  assert.equal(inflight.size, 0);
  assert.equal(cache.size, 0);
  const cancels = sent.filter((message) => message.type === 'sliceCancel');
  assert.ok(cancels.length >= 2, 'both the foreground and prefetch requests are cancelled');
});


test('a resident full-resolution plane satisfies a downsampled request', async () => {
  const { ctx, sent, cache } = await viewerHarness();
  cache.set('e1|axial|5|f1|t0', { data: new Float32Array([8, 9]), width: 2, height: 1, factor: 1 });
  const frame = await ctx.requestSliceFromHost('axial', 2, 5, new AbortController().signal);
  assert.equal(sent.length, 0, 'the cache must avoid the host round trip');
  assert.equal(frame.fromCache, true);
  assert.equal(frame.factor, 1);
  assert.deepEqual(Array.from(frame.data), [8, 9]);
});


test('a slow host plane is flagged and its cache hit keeps the flag', async () => {
  const { ctx, sent, cache } = await viewerHarness();
  const request = ctx.requestSliceFromHost('coronal', 1, 3, new AbortController().signal);
  await ctx.handleSliceResponse({
    requestId: sent[0].requestId,
    entryId: 'e1',
    axis: 'coronal',
    index: 3,
    factor: 1,
    timeIdx: 0,
    width: 1,
    height: 1,
    data: new Float32Array([2]).buffer,
    sliceFormat: 'f32',
    slow: true,
  });
  const frame = await request;
  assert.equal(frame.slow, true);
  assert.equal(cache.get('e1|coronal|3|f1|t0').slow, true);
  const again = await ctx.requestSliceFromHost('coronal', 1, 3, new AbortController().signal);
  assert.equal(again.fromCache, true);
  assert.equal(again.slow, true);
  assert.equal(sent.length, 1, 'the cache hit must not contact the host');
});


test('a resolved request no longer emits a cancel when its axis controller is aborted', async () => {
  const { ctx, sent } = await viewerHarness();
  const controller = new AbortController();
  const request = ctx.requestSliceFromHost('axial', 1, 4, controller.signal);
  await ctx.handleSliceResponse({
    requestId: sent[0].requestId,
    entryId: 'e1',
    axis: 'axial',
    index: 4,
    factor: 1,
    timeIdx: 0,
    width: 1,
    height: 1,
    data: new Float32Array([1]).buffer,
    sliceFormat: 'f32',
  });
  await request;
  const before = sent.length;
  controller.abort();
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(sent.length, before, 'the settled request must not post sliceCancel');
});

test('scrolling into a predicted timepoint reuses its request even during asynchronous decoding', async () => {
  const {ctx, sent, inflight, pending, cache} = await viewerHarness();
  ctx.timeIdx = 3;
  ctx.scheduleHostSlicePrefetch('sagittal', 7, true);
  assert.deepEqual(sent.map(m=>[m.index,m.timeIdx,m.factor]), [[7,4,1],[7,5,1],[7,6,1]]);
  const response = ctx.handleSliceResponse({
    ...sent[0], width: 2, height: 2, data: Float32Array.of(3,4,5,6).buffer,
  });
  ctx.timeIdx = 4;
  const joined = ctx.requestSliceFromHost('sagittal',1,7,new AbortController().signal);
  assert.equal(sent.length,3);
  assert.equal(pending.size,1);
  assert.equal(inflight.size,2);
  await response;
  assert.equal((await joined).data[2],5);
  assert.equal(pending.size,0);
  assert.ok(cache.has('e1|sagittal|7|f1|t4'));
  assert.ok(!cache.has('e1|sagittal|7|f1|t3'));
  ctx.resetHostSliceState();
});

test('fast reversal can reclaim an exact plane that left the viewport without duplicating it', async () => {
  const {ctx,sent,pending,inflight} = await viewerHarness();
  const ctl = new AbortController();
  const old = ctx.requestSliceFromHost('axial',1,7,ctl.signal,0,true);
  ctl.abort();
  await assert.rejects(old, {name:'AbortError'});
  assert.equal(inflight.size,1);
  const again = ctx.requestSliceFromHost('axial',1,7,new AbortController().signal);
  assert.equal(sent.length,1);
  await ctx.handleSliceResponse({...sent[0],width:1,height:1,data: Float32Array.of(21).buffer});
  assert.equal((await again).data[0],21);
  assert.equal(pending.size + inflight.size,0);
});

test('a cached scroll advances a bounded spatial window and never triggers whole-stream speculative reads',async()=>{
  const {ctx,sent,cache,inflight}=await viewerHarness();
  ctx.isGzip=true;
  ctx.scheduleHostSlicePrefetch('coronal', 4, false);
  assert.equal(sent.length,0);
  ctx.hostSliceSlowKnown.coronal=true;
  cache.set('e1|coronal|5|f1|t0',{data:Float32Array.of(7),width:1,height:1,factor:1});
  ctx.scheduleHostSlicePrefetch('coronal', 4, false);
  ctx.scheduleHostSlicePrefetch('coronal', 5, false);
  assert.deepEqual(sent.map(m=>m.index), [6,7,8,9,10,11]);
  ctx.scheduleHostSlicePrefetch('coronal', 4, false);
  assert.equal(sent.filter(m=>m.type==='sliceCancel').length,6);
  assert.equal(inflight.size,4);
  ctx.resetHostSliceState();
});

test('only prime a bounded set of neighbours while staying in slice mode',async()=>{
 const {ctx,sent} = await viewerHarness();
 ctx.shouldAutoloadFullVolume=()=>true;
 ctx.primeHostNeighbours();
 assert.equal(sent.length,0);
 ctx.shouldAutoloadFullVolume=()=>false;
 ctx.primeHostNeighbours();
 ctx.primeHostNeighbours();
 assert.equal(sent.length,9);
 assert.equal(sent.filter(m=>m.timeIdx===1).length,3);
 assert.ok(sent.every(m=>m.factor===1 && m.prefetch));
 ctx.resetHostSliceState();
 ctx.getAxisGeometry=()=>({width:512,height:512,maxIndex:64});
 sent.length=0;
 ctx.primeHostNeighbours();
 assert.equal(sent.length,2);
 ctx.resetHostSliceState();
});
