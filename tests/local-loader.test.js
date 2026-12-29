const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const esbuild = require('esbuild');
const scratch = require('./helpers/test-scratch')();

const VSCODE_STUB = `
export const env = { remoteName: undefined };
export const workspace = {
  getConfiguration: () => ({ get: (_k, d) => d }),
  fs: {
    stat: async () => { throw new Error('stub fs'); },
    readFile: async () => { throw new Error('stub fs'); },
  },
};
export const Uri = {
  file: (p) => ({ scheme: 'file', fsPath: p, path: p, toString: () => 'file://' + p }),
  parse: (s) => ({ scheme: s.split(':')[0], fsPath: '', path: '', toString: () => s }),
};
export const window = { createStatusBarItem: () => ({ show(){}, hide(){}, dispose(){}, text: '' }) };
export const StatusBarAlignment = { Left: 1, Right: 2 };
`;

let LocalVolumeLoader;
let ready;

async function load() {
  if (ready) return ready;
  ready = (async () => {
    const outfile = path.join(scratch.dir, 'localLoader.node.cjs');
    await esbuild.build({
      entryPoints: [path.join(__dirname, '..', 'src/editor/localLoader.ts')],
      bundle: true,
      platform: 'node',
      format: 'cjs',
      outfile,
      plugins: [
        {
          name: 'vscode-stub',
          setup(build) {
            build.onResolve({ filter: /^vscode$/ }, () => ({ path: 'vscode', namespace: 'vscode-stub' }));
            build.onLoad({ filter: /.*/, namespace: 'vscode-stub' }, () => ({
              contents: VSCODE_STUB,
              loader: 'js',
            }));
          },
        },
      ],
    });
    LocalVolumeLoader = require(outfile).LocalVolumeLoader;
  })();
  return ready;
}

function makeUri() {
  return {
    toString: () => 'file:///tmp/a.nii',
    fsPath: '/tmp/a.nii',
    scheme: 'file',
    path: '/tmp/a.nii',
  };
}

function makeCachedVolume() {
  return {
    header: { nx: 4, ny: 5, nz: 6, voxOffset: 352, datatype: 4 },
    voxelData: new Uint8Array(new ArrayBuffer(352 + 4 * 5 * 6 * 2), 352),
    min: 0,
    max: 1,
    slope: 1,
    inter: 0,
  };
}

function makeLoader({ cached = null, isActive = true } = {}) {
  const messages = [];
  const cacheCalls = { setActive: [], set: [] };
  const enqueued = [];
  const host = {
    context: {},
    volumeCache: {
      get: () => cached,
      setActive: (key, webviewId) => cacheCalls.setActive.push([key, webviewId]),
      set: (key, value) => cacheCalls.set.push([key, value]),
    },
    loadQueue: {
      enqueue: (job) => enqueued.push(job),
    },
    remoteHttpFallbacks: new Map(),
    gzipIndexStatusItems: new Map(),
    isWebviewActive: () => isActive,
    logPerf: () => {},
    updateCacheStatusBar: () => {},
    getProxy: () => null,
    setProxy: () => {},
  };
  const webview = {
    postMessage: async (message) => {
      messages.push(message);
      return true;
    },
  };
  return { loader: new LocalVolumeLoader(host), webview, messages, cacheCalls, enqueued };
}

test('cache hit posts cachedVolume with offsets and slice centers', async () => {
  await load();
  const ctx = makeLoader({ cached: makeCachedVolume() });

  await ctx.loader.startLocalLoad(ctx.webview, 'wv1', 'load1', makeUri(), new AbortController().signal, 1024, 'v1');

  assert.equal(ctx.enqueued.length, 0, 'cache hit must not enqueue a load');
  assert.equal(ctx.messages.length, 1);

  const msg = ctx.messages[0];
  assert.equal(msg.type, 'cachedVolume');
  assert.equal(msg.voxOffset, 352);
  assert.equal(msg.voxelLength, 4 * 5 * 6 * 2);
  assert.equal(msg.voxelData.byteLength, 352 + 4 * 5 * 6 * 2);
  assert.equal(msg.datatype, 4);
  assert.equal(msg.globalMin, 0);
  assert.equal(msg.globalMax, 1);
  assert.deepEqual(msg.sliceIdx, { axial: 3, coronal: 2, sagittal: 2 });
  assert.deepEqual(ctx.cacheCalls.setActive, [['file:///tmp/a.nii', 'wv1']]);
});

test('queue path enqueues once and an aborted task posts nothing', async () => {
  await load();
  const ctx = makeLoader({ cached: null });
  const controller = new AbortController();

  await ctx.loader.startLocalLoad(ctx.webview, 'wv1', 'load1', makeUri(), controller.signal, 1024);

  assert.equal(ctx.enqueued.length, 1);
  const job = ctx.enqueued[0];
  assert.equal(job.webviewId, 'wv1');
  assert.equal(job.isRemote, false);

  controller.abort();
  await job.execute();

  assert.equal(ctx.messages.length, 0, 'aborted load must not post a volume');
});

test('enqueue priority follows webview activity', async () => {
  await load();

  const active = makeLoader({ cached: null, isActive: true });
  await active.loader.startLocalLoad(active.webview, 'wv-active', 'l1', makeUri(), new AbortController().signal, 1024);
  assert.equal(active.enqueued.length, 1);
  assert.equal(active.enqueued[0].priority, 100);
  assert.equal(active.enqueued[0].isRemote, false);

  const inactive = makeLoader({ cached: null, isActive: false });
  await inactive.loader.startLocalLoad(
    inactive.webview,
    'wv-inactive',
    'l2',
    makeUri(),
    new AbortController().signal,
    1024,
  );
  assert.equal(inactive.enqueued.length, 1);
  assert.equal(inactive.enqueued[0].priority, 1);
  assert.equal(inactive.enqueued[0].isRemote, false);
});

test('local reopen uses the current source version and respects the byte range of a pooled gzip result', async (t) => {
  await load();
  const fs = require('node:fs');
  const dir = fs.mkdtempSync(path.join(require('node:os').tmpdir(), 'nspy-reopen-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));

  const file = path.join(dir, 'volume.nii.gz');
  const uri = { scheme: 'file', fsPath: file, path: file, toString: () => 'file://' + file };
  // Bundle the real cache; a stub cannot exercise version changes on replacement.
  const built = esbuild.buildSync({
    entryPoints: [path.resolve(__dirname, '../src/VolumeCache.ts')],
    platform: 'node', format: 'cjs', bundle: true, write: false,
  });
  const mod = { exports: {} };
  new Function('module', 'exports', built.outputFiles[0].text)(mod, mod.exports);
  const cache = new mod.exports.VolumeCache();
  const ctx = makeLoader();
  ctx.loader.host.volumeCache = cache;
  let loads = 0;
  const decode = async () => {
    loads++;
    const rawData = new Uint8Array(new ArrayBuffer(1024), 64, 368);
    const header = { nx: 2, ny: 2, nz: 2, nt: 1, datatype: 4, bytesPerVoxel: 2, voxOffset: 352 };
    new Int16Array(rawData.buffer, rawData.byteOffset + 352, 8).fill(10 * loads);
    return { rawData, header, stats: { min: 0, max: 100 }, timing: {} };
  };
  ctx.loader.gzipLoader.jsOneshotLocalGzLoad = decode;
  ctx.loader.gzipLoader.oneshotLocalGzLoad = decode;

  const open = async (token, expected) => {
    await ctx.loader.startLocalLoad(ctx.webview, 'wv', 'id', uri, new AbortController().signal, 128, token);
    const job = ctx.enqueued.shift();
    if (job) await job.execute();
    const msg = ctx.messages.pop();
    assert.equal(msg.type, 'cachedVolume');
    assert.equal(new Int16Array(msg.voxelData, msg.voxOffset, 8)[0], expected);
    assert.ok(msg.voxelData.byteLength <= 368);
    cache.setActive(uri.toString(), null);
  };
  await open('v1', 10);
  await open('v1', 10);
  await open('v2', 20);
  await open('v2', 20);
  await open('', 30);
  await open('', 40);
  assert.equal(loads, 4);
});
