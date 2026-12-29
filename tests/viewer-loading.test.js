const test = require('node:test');
const assert = require('node:assert/strict');
const { sourceRuntime } = require('./helpers/source-runtime');

const noop = () => {};
const hdr = { nx: 8, ny: 6, nz: 4, datatype: 16 };
function image(overrides = {}) {
  return {
    header: null, data: null, min: 0, max: 1, slope: 1, inter: 0,
    name: 'remote.nii.gz', url: 'http://localhost/file/1', directUrl: '',
    state: 'loading', lastAccess: 0, colormap: 'gray', ...overrides,
  };
}

const codec = sourceRuntime('webview/viewer/previewCodec.ts', ['toFloat32Array', 'sliceHasSignal']);

function viewer(overrides = {}) {
  return sourceRuntime('webview/viewer.ts', [
    'ensureImageData', 'applyImageState', 'showPartialPreviewFromMessage',
    'setPrimaryImageFromDirectPreview', 'rememberExactPreview',
    'setCurrentSlice', 'updateProgress', 'displayLoadedImage', 'withTimeout',
  ], {
    toFloat32Array: codec.toFloat32Array, sliceHasSignal: codec.sliceHasSignal,
    timeIdx:0,measureClickPending:null,measureDragStart:null,isAbortError:e=>e.name==='AbortError',
    images: [image()], activeImageIdx: 0, header: null, volumeData: null,
    resetHostSliceState: noop, interactiveAxes: new Set(),
    fullVolumeLoaded: false, fileName: 'remote.nii.gz', fileUrl: 'http://localhost/file/1',
    directUrl: '', dataSlope: 1, dataInter: 0, globalMin: 0, globalMax: 1,
    colormap: 'gray', sliceIdx: { axial: 0, coronal: 0, sagittal: 0 },
    currentSlices: { axial: null, coronal: null, sagittal: null },
    loading: { style: { display: 'flex' } }, progress: { style: {} },
    loadingText: { textContent: 'Streaming volume (fast path)...' },
    loadingDetail: { textContent: 'Stream' },
    isLowResPreview: false, lowResFactor: 1, deferFullVolume: false,
    headerPanelVisible: false, sliceRenderCache: new Map(),
    sliceGL: undefined, webgpuRenderers: {},
    perfMonitor: { fullLoads: [], failures: 0 },
    window: { setTimeout, clearTimeout },
    reprioritizeVolumeLoad: async () => {}, queueVolumeLoad: (_key, task) => task(),
    getVolumeCacheDB: () => ({ get: async () => null, put: async () => {} }),
    clearFastPathWatchdog: noop, noteFastPathSignal: noop,
    makeTypedArrayFromBuffer: buffer => new Float32Array(buffer),
    hideLowResBadge: noop, updateFileInfo: noop, updateSliderValues: noop,
    renderAllViews: noop, updateImagePicker: noop, setupInteraction: noop,
    evictInactiveImageData: noop, scheduleNextImagePreload: noop,
    publishPerfMonitor: noop, computeViewFlips: noop, tryUploadVolume3D: noop,
    showSliceModeBadge: noop, refreshSlices: async () => {},
    ...overrides,
  });
}

function result(header = hdr) {
  return {
    header, voxelData: new Float32Array(header.nx * header.ny * header.nz).fill(7),
    globalMin: 0, globalMax: 7, slope: 1, inter: 0,
  };
}

test('remote fast path completes the UI after worker done + volume', async () => {
  let renders = 0;
  const ctx = viewer({
    renderAllViews: () => { renders++; },
    loadVolumeViaWorker: async (_key, _url, _gz, progress) => {
      progress({ type: 'progress', value: 1, stage: 'done' });
      return result();
    },
  });
  await ctx.ensureImageData(0, 'active');
  assert.ok(renders > 0);
  assert.equal(ctx.images[0].state, 'ready');
  assert.equal(ctx.fullVolumeLoaded, true);
  assert.equal(ctx.loading.style.display, 'none');
  assert.equal(ctx.loadingText.textContent, '');
  assert.equal(ctx.loadingDetail.textContent, '');
  assert.equal(ctx.progress.style.width, '100%');
  assert.deepEqual(ctx.sliceIdx, { axial: 2, coronal: 3, sagittal: 4 });
});

test('IndexedDB restore completes the UI without a worker or preview', async () => {
  const data = result();
  const ctx = viewer({ getVolumeCacheDB: () => ({ get: async () => ({
    ...data, voxelData: data.voxelData.buffer, datatype: 16, min: 0, max: 7,
  }) }) });
  await ctx.ensureImageData(0, 'active');
  assert.equal(ctx.loading.style.display, 'none');
  assert.equal(ctx.fullVolumeLoaded, true);
  assert.deepEqual(ctx.sliceIdx, { axial: 2, coronal: 3, sagittal: 4 });
});

test('early partial preview preserves the pending image and its loadPromise', async () => {
  let finish;
  const ctx = viewer({
    loadVolumeViaWorker: async (_key, _url, _gz, progress) => {
      await new Promise(resolve => { finish = () => {
        progress({ type: 'preview', partialPreview: true, header: hdr,
          slices: { axial: new Float32Array(48).fill(1) },
          sliceIdx: { axial: 0, coronal: 3, sagittal: 4 }, globalMin: 0, globalMax: 7 });
        resolve();
      }; });
      return result();
    },
  });
  const original = ctx.images[0];
  const pending = ctx.ensureImageData(0, 'active');
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(original.loadPromise);
  finish();
  assert.equal(ctx.images[0], original, 'preview must update the existing image in place');
  assert.ok(ctx.images[0].loadPromise, 'pending load remains deduplicated');
  await pending;
  assert.equal(ctx.images[0].data, ctx.volumeData);
  assert.equal(ctx.images[0].state, 'ready');
  assert.equal(ctx.images[0].loadPromise, undefined);
});

test('partial preview of an added image preserves the image list and active index', () => {
  const first = image({ header: hdr, data: result().voxelData });
  const second = image({ name: 'second.nii.gz', url: '/file/2' });
  const ctx = viewer({ images: [first, second], activeImageIdx: 1, fileUrl: '/file/2' });
  ctx.showPartialPreviewFromMessage({ header: hdr, slices: { axial: new Float32Array(48) } });
  assert.equal(ctx.images.length, 2);
  assert.equal(ctx.activeImageIdx, 1);
  assert.equal(ctx.images[1], second);
});

test('a fully loaded image rejects late previews, and switching to preview resets readiness', () => {
  const ctx = viewer();
  const loaded = image({ header: hdr, data: result().voxelData, state: 'ready' });
  ctx.applyImageState(loaded);
  ctx.showPartialPreviewFromMessage({ header: { ...hdr, nx: 1 } });
  assert.equal(ctx.header, hdr);
  assert.equal(ctx.fullVolumeLoaded, true);
  ctx.applyImageState(image({ header: hdr, state: 'preview' }));
  assert.equal(ctx.fullVolumeLoaded, false);
});

test('background completion cannot hide the active image loading overlay', async () => {
  const ctx = viewer({ images: [image(), image({ url: '/file/background' })],
    loadVolumeViaWorker: async () => result() });
  await ctx.ensureImageData(1, 'background');
  assert.equal(ctx.loading.style.display, 'flex');
  assert.equal(ctx.volumeData, null);
});

test('a complete worker preview becomes visible before the full volume arrives', async () => {
  const ctx = viewer({ loadVolumeViaWorker: async (_key, _url, _gz, progress) => {
    progress({ type: 'preview', header: hdr, slices: { axial: new Float32Array(48).fill(7) },
      sliceIdx: { axial: 2, coronal: 3, sagittal: 4 }, globalMin: 0, globalMax: 7 });
    assert.equal(ctx.loading.style.display, 'none');
    assert.equal(ctx.images[0].header, hdr);
    return result();
  } });
  await ctx.ensureImageData(0, 'active');
  assert.equal(ctx.fullVolumeLoaded, true);
});

test('restoring a volume after low-res preview scales the current slice positions', async () => {
  const ctx = viewer({ header: { nx: 2, ny: 2, nz: 1 },
    isLowResPreview: true, lowResFactor: 4, sliceIdx: { axial: 0, coronal: 1, sagittal: 1 },
    loadVolumeViaWorker: async () => result() });
  await ctx.ensureImageData(0, 'active');
  assert.deepEqual(ctx.sliceIdx, { axial: 0, coronal: 4, sagittal: 4 });
  assert.equal(ctx.fullVolumeLoaded, true);
});

test('terminating a volume worker settles the pending promise as AbortError', async () => {
  let worker;
  const ctx = sourceRuntime('webview/viewer.ts', [
    'loadVolumeViaWorker', 'cancelVolumeLoadByKey',
  ], {
    Worker: class { constructor() { worker = this; } postMessage() {} terminate() { this.terminated = true; } },
    ensureWorkerBlobUrl: async () => 'blob:worker',
    nextStreamRequestId: 2000, volumeWorkers: new Map(), volumeWorkerCancels: new Map(),
    volumeLoadReasons: new Map(), activeVolumeLoadKey: 'remote',
    publishPerfMonitor: noop, bandwidthEstimator: {},
    noteFastPathSignal: noop, vscode: { postMessage: noop },
    makeAbortError: () => Object.assign(new Error('Cancelled'), { name: 'AbortError' }),
  });
  const pending = ctx.loadVolumeViaWorker('remote', '/file/1', true);
  await new Promise(resolve => setImmediate(resolve));
  ctx.cancelVolumeLoadByKey('remote');
  const outcome = await Promise.race([
    pending.then(() => 'resolved', err => err.name),
    new Promise(resolve => setTimeout(() => resolve('still pending'), 50)),
  ]);
  assert.equal(outcome, 'AbortError');
  assert.equal(worker.terminated, true);
  assert.equal(ctx.volumeWorkers.size, 0);
});

test('cancelling a full-volume download frees a queue slot for the next image', async () => {
  const workers = [];
  const ctx = sourceRuntime('webview/viewer.ts', [
    'queueVolumeLoad', 'loadVolumeViaWorker', 'cancelVolumeLoadByKey',
  ], {
    Worker: class {
      constructor() { workers.push(this); }
      postMessage(message) { this.requestId = message.id; }
      terminate() {}
    },
    ensureWorkerBlobUrl: async () => 'blob:worker', nextStreamRequestId: 2000,
    volumeWorkers: new Map(), volumeWorkerCancels: new Map(), volumeLoadReasons: new Map(),
    activeVolumeLoadKey: null, activeVolumeLoads: 0, MAX_PARALLEL_VOLUME_LOADS: 1,
    volumeLoadQueue: [], publishPerfMonitor: noop, bandwidthEstimator: {},
    noteFastPathSignal: noop, vscode: { postMessage: noop },
    makeAbortError: () => Object.assign(new Error('Cancelled'), { name: 'AbortError' }),
  });
  const first = ctx.queueVolumeLoad('one', () => ctx.loadVolumeViaWorker('one', '/one', true));
  const rejected = assert.rejects(first, { name: 'AbortError' });
  const second = ctx.queueVolumeLoad('two', () => ctx.loadVolumeViaWorker('two', '/two', true));
  await new Promise(resolve => setImmediate(resolve));
  ctx.cancelVolumeLoadByKey('one');
  await rejected;
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(workers.length, 2);
  workers[1].onmessage({ data: { id: workers[1].requestId, type: 'volume' } });
  await second;
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(ctx.activeVolumeLoads, 0);
  assert.equal(ctx.volumeLoadQueue.length, 0);
});

test('background gzip download keeps the visible host preview instead of resetting to an empty z=0 slice', async () => {
  const plane = new Float32Array(hdr.nx * hdr.ny).fill(7);
  let duringDownload;
  const ctx = viewer({
    images: [image({ header: hdr, state: 'preview', preview: { axial: plane, coronal: new Float32Array(hdr.nx * hdr.nz), sagittal: new Float32Array(hdr.ny * hdr.nz) } })],
    header: hdr, sliceIdx: { axial: 2, coronal: 3, sagittal: 4 },
    currentSlices: { axial: { data: plane, width: hdr.nx, height: hdr.ny, factor: 1 }, coronal: null, sagittal: null },
    loadVolumeViaWorker: async (_key, _url, _gz, progress) => {
      progress({ type: 'preview', partialPreview: true, header: hdr, slices: { axial: new Float32Array(hdr.nx * hdr.ny), coronal: new Float32Array(), sagittal: new Float32Array() }, sliceIdx: { axial: 0, coronal: 3, sagittal: 4 }, globalMin: 0, globalMax: 1 });
      duringDownload = { axial: ctx.sliceIdx.axial, value: ctx.currentSlices.axial.data[0] };
      return result();
    },
  });
  await ctx.ensureImageData(0, 'active', 'auto');
  assert.deepEqual(duringDownload, { axial: 2, value: 7 });
});

test('single-file SSH NIfTI uses a bounded host stream for eligible active loads only',async()=>{
  for (const gzip of [true,false]) {
    const img=image({name:gzip?'large.nii.gz':'raw.nii',header:hdr,route:{hostOnly:true,gzip}});
    let requests=0;
    const ctx=viewer({images:[img],shouldAutoloadFullVolume:()=>true,requestHostVolume:async()=>requests++});
    await ctx.ensureImageData(0,'background');
    assert.equal(requests,0);
    await ctx.ensureImageData(0,'active');
    assert.equal(requests,1);
    ctx.shouldAutoloadFullVolume=()=>false;
    await ctx.ensureImageData(0,'active');
    assert.equal(requests,1);
    await ctx.ensureImageData(0,'active','user');
    assert.equal(requests,2);
  }
});

test('inactive image eviction counts retained allocations, protects pending and visible pairs and never drops unrepeatable input', () => {
  const images = Array.from({ length: 7 }, (_, i) =>
    image({ data: new Uint8Array(512).subarray(0, 2), state: 'ready', lastAccess: 7 - i }),
  );
  images[3].url = '';
  images[2].loadPromise = Promise.resolve();
  const rt = sourceRuntime('webview/viewer.ts', ['evictInactiveImageData'], {
    images,
    activeImageIdx: 5,
    compareMode: true,
    compareIdxA: 0,
    compareIdxB: 4,
    MAX_RESIDENT_IMAGE_DATA: 6,
    residentBudgetBytes: 5 * 512,
    perfMonitor: { evictions: 0 },
    publishPerfMonitor: noop,
  });
  rt.evictInactiveImageData();
  assert.deepEqual(
    images.map((i) => !!i.data),
    [true, false, true, true, true, true, false],
  );
  assert.equal(rt.perfMonitor.evictions, 2);
  assert.equal(images[1].state, 'preview');
  rt.compareMode = false;
  rt.residentBudgetBytes = 512;
  images[0].selected = images[4].selected = true;
  rt.evictInactiveImageData([4, 5]);
  assert.ok(images[0].data && images[4].data);
  images[0].selected = images[4].selected = false;
  rt.evictInactiveImageData();
  assert.equal(images[0].data, null);
  assert.equal(images[4].data, null);
  assert.ok(images[5].data);
});

test('auto contrast fits only the displayed timepoint, ignores nonfinite data and preserves a valid constant window', () => {
  const frame = Float32Array.from([NaN, 2, 8, Infinity]);
  const ctx = sourceRuntime('webview/viewer.ts', ['autoContrast', 'volumeHasTimepoint'], {
    header: { nx: 2, ny: 2, nz: 1, nt: 2 },
    volumeData: Float32Array.from([0, 0, 10, 10, ...frame]),
    timeIdx: 1,
    dataSlope: 1,
    dataInter: 0,
    globalMin: 0,
    globalMax: 10,
    windowWidth: 1,
    windowLevel: 0.5,
    compareMode: false,
    document: { getElementById: () => null },
    renderAllViews: noop,
  });
  ctx.autoContrast();
  assert.equal(ctx.windowLevel, 0.5);
  assert.ok(Math.abs(ctx.windowWidth - 0.6) < 1e-12);
  ctx.volumeData.fill(7);
  ctx.autoContrast();
  assert.ok(Math.abs(ctx.windowWidth - 0.6) < 1e-12);
  ctx.volumeData = null;
  ctx.currentSlices = {
    axial: { time: 0, data: Float32Array.of(0, 10) },
    coronal: { time: 1, data: Float32Array.of(3, 9) },
  };
  ctx.autoContrast();
  assert.ok(Math.abs(ctx.windowLevel - 0.6) < 1e-12);
});

test('switching cancels only automatic transfers and preserves an explicit tool request joining one', async () => {
  const sent = [];
  const images = ['old', 'kept', 'tool'].map((loadId) => image({ loadId, header: hdr }));
  const rt = sourceRuntime(
    'webview/viewer.ts',
    ['requestHostVolume', 'finishHostLoad', 'cancelInactiveHostTransfers'],
    {
      images,
      currentLoadId: 'kept',
      currentWebviewId: 'panel',
      activeImageIdx: 1,
      lowResBadge: null,
      hostSliceMode: true,
      window: { setTimeout, clearTimeout },
      waitingForVolume: new Map(),
      transfers: new Map(),
      nextHostTransfer: 0,
      vscode: { postMessage: (m) => sent.push(m) },
      isAbortError: (e) => e.name === 'AbortError',
      makeAbortError: () => Object.assign(new Error('obsolete'), { name: 'AbortError' }),
    },
  );
  const old = rt.requestHostVolume(images[0], 'auto');
  const kept = rt.requestHostVolume(images[1], 'auto');
  const tool = rt.requestHostVolume(images[2], 'auto');
  const joined = rt.requestHostVolume(images[2], 'user');
  assert.equal(sent.length, 3);
  rt.cancelInactiveHostTransfers('kept');
  await assert.rejects(old, { name: 'AbortError' });
  assert.equal(images[0].state, 'preview');
  assert.equal(images[0].loadPromise, undefined);
  assert.equal(sent.at(-1).type, 'cancelHostTransfer');
  assert.equal(sent.at(-1).transferId, sent[0].transferId);
  assert.deepEqual([...rt.waitingForVolume.keys()], ['kept', 'tool']);
  rt.finishHostLoad('kept');
  rt.finishHostLoad('tool');
  await Promise.all([kept, tool, joined]);
  const retry = rt.requestHostVolume(images[0], 'user');
  assert.notEqual(sent.at(-1).transferId, sent[0].transferId);
  rt.finishHostLoad('old');
  await retry;
});

test('one offscreen GL context and one native texture serve all three axes, including recovery', async () => {
  let created = 0,
    uploads = 0;
  class Renderer {
    constructor() {
      created++;
      this.ok = true;
    }
    isReady() {
      return this.ok;
    }
    init() {
      return true;
    }
    isVolume3DReady() {
      return !!this.ready;
    }
    uploadVolume3D(data) {
      uploads++;
      assert.equal(data.length, 24);
      this.ready = true;
    }
  }
  const ctx = sourceRuntime('webview/viewer.ts', ['getOrCreateRenderer', 'tryUploadVolume3D'], {
    queueMicrotask,
    Float64Array,
    Int16Array,
    WebGLRenderer: Renderer,
    canvases: {},
    sliceGL: undefined,
    COLORMAPS: {},
    viewerConfig: { renderBackend: 'webgl' },
    perfProfile: { gpuAvailable: true },
    renderMode: 'slice',
    volumeData: new Int16Array(48),
    header: { nx: 3, ny: 4, nz: 2 },
    renderBackend: 'webgl3d',
    toGpuTypedArray: (d) => d,
  });
  ctx.tryUploadVolume3D();
  for (const axis of ['axial', 'sagittal', 'coronal']) assert.equal(ctx.getOrCreateRenderer(axis), ctx.sliceGL);
  await Promise.resolve();
  assert.equal(created, 1);
  assert.equal(uploads, 1);
  ctx.sliceGL.ok = false;
  ctx.getOrCreateRenderer('sagittal');
  ctx.getOrCreateRenderer('axial');
  await Promise.resolve();
  assert.equal(created, 2);
  assert.equal(uploads, 2);
  ctx.volumeData = new Float64Array(48);
  ctx.sliceGL.ready = false;
  ctx.tryUploadVolume3D();
  assert.equal(uploads, 2);
});

test('finishing an axial-first preview updates the range only for the original untouched view', async () => {
  for (const mode of ['untouched', 'scroll', 'switch', 'window', 'full']) {
    let release;
    const ctx = viewer({
      hostSliceMode: true,
      isGzip: false,
      currentLoadId: 'load-a',
      refreshSlices: (axes) => {
        assert.deepEqual([...axes], ['coronal', 'sagittal']);
        return new Promise((r) => {
          release = r;
        });
      },
    });
    const sliceIdx = { axial: 2, coronal: 3, sagittal: 4 };
    ctx.showPartialPreviewFromMessage(
      {
        header: hdr,
        sliceIdx,
        axialFirst: true,
        globalMin: 0,
        globalMax: 9,
        axialSlice: new Float32Array(48).fill(3),
        deferFullVolume: true,
      },
      { fetchMissingSlices: true },
    );
    if (mode === 'scroll') ctx.sliceIdx.coronal++;
    if (mode === 'switch') ctx.currentLoadId = 'load-b';
    if (mode === 'window') ctx.windowWidth = 0.7;
    if (mode === 'full') ctx.volumeData = new Float32Array(192);
    ctx.setCurrentSlice('coronal', new Float32Array(32).fill(-8), 8, 4);
    ctx.setCurrentSlice('sagittal', new Float32Array(24).fill(75), 6, 4);
    release();
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual([ctx.globalMin, ctx.globalMax], mode === 'untouched' ? [-8, 75] : [0, 9], mode);
    assert.equal(ctx.images[0].preview.sagittal.length, mode === 'untouched' || mode === 'window' ? 24 : 0);
  }
});

test('parsed NPZ and NPY can automatically load the selected volume while respecting manual mode', async()=>{
 for(const name of ['multi.npz','scan.npy','scan.nrrd']){
   const img=image({name,header:hdr,preParsedHeader:hdr,route:{entryId:'42',hostOnly:true,gzip:false}});
   let requests=0;
   const ctx=viewer({images:[img],shouldAutoloadFullVolume:()=>true,requestHostVolume:async()=>requests++});
   await ctx.ensureImageData(0,'active');
   assert.equal(requests,1);
   ctx.shouldAutoloadFullVolume=()=>false;
   await ctx.ensureImageData(0,'active');
   assert.equal(requests,1);
 }
});
