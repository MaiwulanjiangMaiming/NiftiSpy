const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const esbuild = require('esbuild');
const scratch = require('./helpers/test-scratch')();

let RegistrationController, matchesAlignmentReference;
let ready;

async function load() {
  if (ready) return ready;
  ready = (async () => {
    const outfile = path.join(scratch.dir, 'registrationController.node.cjs');
    await esbuild.build({
      entryPoints: [path.join(__dirname, '..', 'webview/viewer/registration.ts')],
      bundle: true,
      platform: 'node',
      format: 'cjs',
      outfile,
    });
    ({ RegistrationController, matchesAlignmentReference } = require(outfile));
  })();
  return ready;
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

function makeElement() {
  const classes = new Set();
  return {
    textContent: '',
    disabled: false,
    style: {},
    display: '',
    classList: {
      add: (...names) => names.forEach((n) => classes.add(n)),
      remove: (...names) => names.forEach((n) => classes.delete(n)),
      contains: (n) => classes.has(n),
    },
  };
}

function makeHeader() {
  return {
    nx: 4,
    ny: 5,
    nz: 6,
    dx: 1,
    dy: 1,
    dz: 1,
    nt: 1,
    nu: 1,
    ndim: 3,
    datatype: 16,
    bitpix: 32,
    bytesPerVoxel: 4,
    scl_slope: 1,
    scl_inter: 0,
    srow_x: [1, 0, 0, -2],
    srow_y: [0, 1, 0, -3],
    srow_z: [0, 0, 1, -4],
    voxOffset: 352,
    isGzip: false,
    totalVoxels3D: 120,
    sliceSizeXY: 20,
    volumeBytes: 480,
    littleEndian: true,
  };
}

function makeImage(name, offset) {
  return {
    header: makeHeader(),
    data: new Float32Array(120).map((_v, i) => i + offset),
    min: 0,
    max: 1,
    slope: 1,
    inter: 0,
    name,
    url: '',
    directUrl: '',
    colormap: 'gray',
    state: 'ready',
    lastAccess: 0,
    selected: false,
  };
}

class FakeWorker {
  static instances = [];

  constructor(url) {
    this.url = url;
    this.messages = [];
    this.terminated = false;
    this.onmessage = null;
    this.onerror = null;
    FakeWorker.instances.push(this);
  }

  postMessage(message) {
    this.messages.push(message);
  }

  terminate() {
    this.terminated = true;
  }
}

function setup(t) {
  FakeWorker.instances = [];

  const ids = [
    'reg-status',
    'reg-status-text',
    'reg-fill',
    'btn-reg-mni',
    'btn-reg-custom',
    'btn-align',
    'btn-reg-cancel',
  ];
  const els = new Map(ids.map((id) => [id, makeElement()]));
  const originalDocument = globalThis.document;
  globalThis.document = { getElementById: (id) => els.get(id) ?? null };

  const originalWorker = globalThis.Worker;
  globalThis.Worker = FakeWorker;

  let fetchCount = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    fetchCount++;
    return { ok: true, text: async () => '// worker' };
  };

  const originalCreateObjectURL = URL.createObjectURL;
  URL.createObjectURL = () => 'blob:reg';

  t.after(() => {
    globalThis.Worker = originalWorker;
    globalThis.fetch = originalFetch;
    URL.createObjectURL = originalCreateObjectURL;
    if (originalDocument === undefined) delete globalThis.document;
    else globalThis.document = originalDocument;
  });

  const images = [makeImage('src.nii', 0), makeImage('ref.nii', 1000)];
  const calls = {
    clearCompareCaches: 0,
    enterCompareOverlayUI: 0,
    setCompareIndices: [],
    ensureImage: [],
  };
  const host = {
    images,
    posts: [],
    toasts: [],
    cached: undefined,
    ensureFull: true,
    compare: { a: 0, b: 1 },
    calls,
    getImages: () => images,
    getActiveIndex: () => 0,
    getHeader: () => images[0].header,
    getVolumeData: () => images[0].data,
    isFullVolumeLoaded: () => true,
    ensureFullVolume: async () => host.ensureFull,
    ensureImage: async (index, priority, reason) => calls.ensureImage.push([index, priority, reason]),
    getComparedImage: (which) => images[which === 0 ? host.compare.a : host.compare.b] ?? null,
    getCompareIndices: () => ({ ...host.compare }),
    setCompareIndices: (a, b) => {
      host.compare = { a, b };
      calls.setCompareIndices.push([a, b]);
    },
    enterCompareOverlayUI: () => {
      calls.enterCompareOverlayUI++;
    },
    clearCompareCaches: () => {
      calls.clearCompareCaches++;
    },
    showToast: (text) => host.toasts.push(text),
    postMessage: (message) => host.posts.push(message),
    getRegWorkerUrl: () => 'vscode-resource://regWorker.js',
    getCachedRegWorkerUrl: () => host.cached,
    setCachedRegWorkerUrl: (url) => {
      host.cached = url;
    },
  };
  const controller = new RegistrationController(host);
  return { els, host, controller, workers: FakeWorker.instances, fetchCount: () => fetchCount };
}

function regResult(overrides = {}) {
  return {
    type: 'regResult',
    alignM: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    tplName: 'MNI.nii.gz',
    nx: 4,
    ny: 5,
    nz: 6,
    dx: 1,
    dy: 1,
    dz: 1,
    srow_x: [1, 0, 0, -2],
    srow_y: [0, 1, 0, -3],
    srow_z: [0, 0, 1, -4],
    tplData: new Float32Array(120).fill(2).buffer,
    tplMin: 0,
    tplMax: 2,
    durationMs: 1200,
    ...overrides,
  };
}

test('startRegistration fails cleanly when the full volume is unavailable', async (t) => {
  await load();
  const { els, host, controller } = setup(t);
  host.ensureFull = false;

  controller.startRegistration('mni');
  await tick();

  assert.equal(controller.isBusy(), false);
  assert.equal(host.posts.length, 0);
  assert.equal(
    els.get('reg-status-text').textContent,
    'Could not load the full volume — registration needs all voxels.',
  );
  assert.equal(els.get('reg-status').classList.contains('fail'), true);
});

test('startRegistration requests the template and disables the action buttons', async (t) => {
  await load();
  const { els, host, controller } = setup(t);

  controller.startRegistration('mni');
  await tick();

  assert.deepEqual(host.posts, [{ type: 'getTemplate', mode: 'mni', requestId: 1 }]);
  assert.equal(controller.isBusy(), true);
  assert.equal(els.get('reg-status').classList.contains('busy'), true);
  assert.equal(els.get('btn-reg-cancel').style.display, 'inline-block');
  for (const id of ['btn-reg-mni', 'btn-reg-custom', 'btn-align']) {
    assert.equal(els.get(id).disabled, true, `${id} should be disabled while busy`);
  }
});

test('handleTemplateData launches the worker with the moving volume and caches its URL', async (t) => {
  await load();
  const { host, controller, workers, fetchCount } = setup(t);

  controller.startRegistration('mni');
  await tick();
  controller.handleTemplateData({ mode: 'mni', name: 'MNI', bytes: 8 });
  await tick();

  assert.equal(workers.length, 1);
  assert.equal(workers[0].url, 'blob:reg');
  assert.equal(fetchCount(), 1);

  const msg = workers[0].messages[0];
  assert.equal(msg.type, 'initReg');
  assert.equal(msg.mode, 'mni');
  const moving = new Float32Array(msg.moving.data);
  assert.equal(moving.length, 120);
  assert.equal(moving[5], 5);
  assert.equal(msg.moving.datatype, 16);
  assert.deepEqual(msg.moving.dims, [4, 5, 6]);
  assert.deepEqual(msg.moving.srow_x, host.images[0].header.srow_x);
  assert.deepEqual(msg.moving.srow_y, host.images[0].header.srow_y);
  assert.deepEqual(msg.moving.srow_z, host.images[0].header.srow_z);
  assert.equal(msg.template.length, 8);

  // Second launch reuses the object URL instead of fetching the worker again.
  await controller.cancel();
  controller.startRegistration('custom');
  await tick();
  controller.handleTemplateData({ mode: 'custom', name: 'X' });
  await tick();

  assert.equal(workers.length, 2);
  assert.equal(workers[1].url, 'blob:reg');
  assert.equal(fetchCount(), 1);
});

test('template registration result attaches the transform and opens the overlay', async (t) => {
  await load();
  const { els, host, controller, workers } = setup(t);

  controller.startRegistration('mni');
  await tick();
  controller.handleTemplateData({ mode: 'mni', name: 'MNI', bytes: 8 });
  await tick();

  const worker = workers[0];
  worker.onmessage({ data: regResult() });

  const expectedM = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  assert.deepEqual(host.images[0].align, { m: expectedM, ref: 'MNI.nii.gz' });
  assert.equal(host.calls.clearCompareCaches, 1);
  assert.equal(host.images.length, 3);
  assert.equal(host.images[2].name, 'MNI');
  assert.equal(host.images[2].data.length, 120);
  assert.deepEqual(host.calls.setCompareIndices, [[2, 0]]);
  assert.equal(host.calls.enterCompareOverlayUI, 1);
  assert.equal(worker.terminated, true);
  assert.equal(controller.isBusy(), false);
  assert.match(els.get('reg-status-text').textContent, /^Aligned to MNI in 1\.2s/);
  assert.equal(els.get('reg-status').classList.contains('ok'), true);
});

test('align flow ships the reference volume and stores the transform on the moving image', async (t) => {
  await load();
  const { host, controller, workers } = setup(t);

  await controller.startAlign(1);
  await tick();

  assert.deepEqual(host.calls.ensureImage, [
    [0, 'active', 'user'],
    [1, 'active', 'user'],
  ]);
  assert.equal(workers.length, 1);

  const msg = workers[0].messages[0];
  assert.equal(msg.type, 'initReg');
  assert.equal(msg.mode, 'custom');
  assert.equal(msg.tplName, 'ref.nii');
  assert.ok(msg.templateVolume);
  const refFloats = new Float32Array(msg.templateVolume.data);
  assert.equal(refFloats.length, 120);
  assert.equal(refFloats[0], 1000);
  assert.deepEqual(msg.templateVolume.dims, [4, 5, 6]);
  assert.equal(host.images[0].align, undefined);

  workers[0].onmessage({ data: regResult({ tplName: 'ref.nii' }) });

  assert.ok(host.images[0].align, 'moving image receives the transform');
  assert.equal(host.images[0].align.ref, 'ref.nii');
  assert.deepEqual(host.calls.setCompareIndices, [[1, 0]]);
  assert.equal(host.calls.enterCompareOverlayUI, 1);
  assert.equal(host.images.length, 2);
  assert.equal(controller.isBusy(), false);
});

test('cancel terminates the worker and reports cancellation', async (t) => {
  await load();
  const { els, controller, workers } = setup(t);

  controller.startRegistration('mni');
  await tick();
  controller.handleTemplateData({ mode: 'mni', name: 'MNI', bytes: 8 });
  await tick();
  assert.equal(workers.length, 1);

  await controller.cancel();

  assert.equal(workers[0].terminated, true);
  assert.equal(controller.isBusy(), false);
  assert.match(els.get('reg-status-text').textContent, /cancelled/i);
});

test('startAlign without two compared images only shows a toast', async (t) => {
  await load();
  const { host, controller, workers } = setup(t);
  host.getComparedImage = () => null;

  await controller.startAlign(0);

  assert.equal(workers.length, 0);
  assert.equal(host.posts.length, 0);
  assert.equal(controller.isBusy(), false);
  assert.equal(host.toasts.length, 1);
  assert.match(host.toasts[0], /compare mode/);
});

test('align uses the selected timepoint, qform, spatial units, and both intensity scales', async (t) => {
  await load();
  const { host, controller, workers } = setup(t);
  host.getTimeIndex = () => 1;
  for (const img of host.images) {
    img.header.nt = 2;
    img.header.sform_code = 0;
    img.header.qform_code = 1;
    img.header.qfac = -1;
    img.header.xyzt_units = 3;
    img.header.dx = 1000;
    img.header.dy = 2000;
    img.header.dz = 3000;
    img.data = Float32Array.from({ length: 240 }, (_, i) => i);
    img.slope = 2;
    img.inter = 5;
  }
  await controller.startAlign(1);
  await tick();
  const msg = workers[0].messages[0];
  for (const frame of [msg.moving, msg.templateVolume]) {
    assert.equal(new Float32Array(frame.data)[0], 245);
    assert.equal(frame.srow_x[0], 1);
    assert.equal(frame.srow_y[1], 2);
    assert.equal(frame.srow_z[2], -3);
  }
});

test('a failed or cancelled alignment does not overwrite an existing transform', async (t) => {
  await load();
  const { host, controller, workers, els } = setup(t);
  const previous = { m: regResult().alignM, ref: 'old' };
  host.images[0].align = previous;
  await controller.startAlign(1);
  await tick();
  workers[0].onmessage({ data: regResult({ alignM: new Array(16).fill(0) }) });
  assert.equal(host.images[0].align, previous);
  assert.equal(els.get('reg-status').classList.contains('fail'), true);
  await controller.startAlign(1);
  await tick();
  await controller.cancel();
  workers[1].onmessage({ data: regResult() });
  assert.equal(host.images[0].align, previous);
  assert.equal(host.calls.enterCompareOverlayUI, 0);
});

test('registration worker preserves an identical phantom, rejects flat or degenerate images', (t) => {
  const prior = globalThis.self;
  t.after(() => {
    if (prior === undefined) delete globalThis.self;
    else globalThis.self = prior;
  });
  const replies = [];
  globalThis.self = {
    postMessage: (m) => {
      if (m.type !== 'regProgress') replies.push(m);
    },
  };
  const code = esbuild.buildSync({
    entryPoints: [path.resolve(__dirname, '../webview/regWorker.ts')],
    bundle: true,
    write: false,
    platform: 'browser',
    format: 'iife',
  });
  new Function(code.outputFiles[0].text)();
  const n = 32;
  const phantom = (dx, dy, dz) =>
    Float32Array.from({ length: n ** 3 }, (_, i) => {
      const x = (i % n) - dx,
        y = (Math.floor(i / n) % n) - dy,
        z = Math.floor(i / (n * n)) - dz;
      return (
        100 * Math.exp(-((x - 17) ** 2 + (y - 13) ** 2 + (z - 16) ** 2) / 80) +
        300 * Math.exp(-((x - 22) ** 2 + (y - 19) ** 2 + (z - 12) ** 2) / 40)
      );
    });
  const templateVolume = {
    dims: [n, n, n],
    data: phantom(0, 0, 0).buffer,
    srow_x: [1, 0, 0, 0],
    srow_y: [0, 1, 0, 0],
    srow_z: [0, 0, 1, 0],
  };
  const moving = { ...templateVolume, datatype: 16, slope: 1, inter: 0, littleEndian: true };
  function run(changes) {
    self.onmessage({
      data: { type: 'initReg', mode: 'custom', tplName: 'ref', templateVolume, moving: { ...moving, ...changes } },
    });
    return replies.pop();
  }
  const good = run({});
  assert.equal(good.type, 'regResult');
  assert.deepEqual(good.alignM, regResult().alignM);
  // Equal voxel data with a different moving-world origin should map the
  // template world directly to the same moving voxel coordinates.
  const shifted = run({ srow_x: [1, 0, 0, 200], srow_y: [0, 1, 0, -130], srow_z: [0, 0, 1, 45] });
  assert.equal(shifted.type, 'regResult');
  shifted.alignM.forEach((value, i) => assert.ok(Math.abs(value - good.alignM[i]) < 1e-6));
  // Shift the signal itself and check the mapped landmarks, independent
  // of the optimizer's reported cost.
  const delta = [3, -2, 1];
  const m = run({ data: phantom(...delta).buffer }).alignM;
  for (const p of [
    [17, 13, 16],
    [22, 19, 12],
  ]) {
    const error = p.map(
      (v, i) => m[4 * i] * p[0] + m[4 * i + 1] * p[1] + m[4 * i + 2] * p[2] + m[4 * i + 3] - v - delta[i],
    );
    assert.ok(Math.hypot(...error) < 1, 'landmark error must be below one voxel');
  }
  assert.match(run({ data: new Float32Array(n ** 3).buffer }).message, /contrast/);
  assert.match(run({ srow_z: [0, 0, 0, 0] }).message, /transform/);
});

test('cancelling during full-volume load or a template request prevents stale launches', async (t) => {
  await load();
  const { host, controller, workers } = setup(t);
  const pending = controller.startRegistration('mni');
  await controller.cancel();
  await pending;
  assert.equal(host.posts.length, 0);
  const loading = controller.startAlign(1);
  await controller.cancel();
  await loading;
  assert.equal(workers.length, 0);
  await controller.startRegistration('mni');
  const first = host.posts[0].requestId;
  await controller.cancel();
  await controller.startRegistration('mni');
  const second = host.posts[1].requestId;
  assert.notEqual(first, second);
  controller.handleTemplateData({ mode: 'mni', name: 'old', requestId: first, bytes: 8 });
  controller.handleHostFailure('stale load', false, first);
  assert.equal(controller.isBusy(), true);
  controller.handleTemplateData({ mode: 'mni', name: 'new', requestId: second, bytes: new Uint8Array([1, 2]) });
  await tick();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].messages[0].tplName, 'new');
  assert.deepEqual([...workers[0].messages[0].template], [1, 2]);
});

test('registration applies only to the original reference, even with duplicate names', async (t) => {
  await load();
  const { host, controller, workers } = setup(t);
  const src = host.images[0];
  src.name = 'MNI';
  await controller.startRegistration('custom');
  controller.handleTemplateData({ mode: 'custom', name: 'MNI.nii.gz', bytes: 8 });
  await tick();
  workers[0].onmessage({ data: regResult() });
  assert.equal(host.images.length, 3);
  assert.equal(matchesAlignmentReference(src, host.images[2]), true);
  assert.equal(matchesAlignmentReference(src, src), false);
  assert.equal(matchesAlignmentReference(src, makeImage('MNI', 1)), false);

  await controller.startRegistration('custom');
  controller.handleTemplateData({ mode: 'custom', name: 'MNI.nii.gz', bytes: 8 });
  await tick();
  workers[1].onmessage({ data: regResult() });
  assert.equal(host.images.length, 3, 'same template grid and data can be reused');
  await controller.startRegistration('custom');
  controller.handleTemplateData({ mode: 'custom', name: 'MNI.nii.gz', bytes: 8 });
  await tick();
  workers[2].onmessage({ data: regResult({ tplData: new Float32Array(120).fill(4).buffer }) });
  assert.equal(host.images.length, 4);
  assert.equal(matchesAlignmentReference(src, host.images[2]), false);
  assert.equal(matchesAlignmentReference(src, host.images[3]), true);
});
