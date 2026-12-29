const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const http = require('node:http');
const Module = require('node:module');
const esbuild = require('esbuild');
const { npyFile, zipFile } = require('./helpers/numpy-fixtures');
const { gzipSync } = require('node:zlib');
const { setTimeout: delay } = require('node:timers/promises');

const root = path.join(__dirname, '..');
const build = esbuild.build({
  stdin: {
    contents: [
      "export * from './src/LocalFileProxy';",
      "export * from './src/VolumeCache';",
      "export * from './src/NiiEditorProvider';",
      "export * from './src/io/fileReader';",
      "export * from './src/io/gzipScan';",
      "export * from './src/io/compression';",
      "export * from './src/io/gzipIndex';",
      "export * from './src/proxy/remoteDispatch';",
      "export { RelayDecoder } from './webview/viewer/relayDecode';",
    ].join('\n'),
    resolveDir: root,
    loader: 'ts',
  },
  platform: 'node',
  format: 'cjs',
  bundle: true,
  write: false,
  external: ['vscode'],
});

function file(name, scheme = 'file') {
  return { scheme, fsPath: name, path: name, toString: () => scheme + '://' + name };
}

async function setup(t) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'niftispy-test-'));
  t.after(() => fs.rmSync(directory, { recursive: true, force: true }));
  const options = { fullVolumePolicy: 'manual', nativeAcceleration: 'off', remoteCacheBudgetMB: 0 };
  const vscode = {
    Uri: {
      file,
      parse: (value) => ({ toString: () => value }),
      joinPath: (uri, ...parts) => file(path.join(uri.fsPath, ...parts), uri.scheme),
    },
    env: {
      remoteName: 'ssh-remote',
      asExternalUri: async () => {
        throw new Error('No forwarding');
      },
    },
    workspace: {
      getConfiguration: () => ({ get: (name, fallback) => options[name] ?? fallback }),
      fs: { stat: (uri) => fs.promises.stat(uri.fsPath), readFile: (uri) => fs.promises.readFile(uri.fsPath) },
    },
    window: {
      createStatusBarItem: () => ({ show() {}, dispose() {} }),
      createOutputChannel: () => ({ show() {}, dispose() {}, appendLine() {} }),
      showInformationMessage() {},
      showErrorMessage() {},
    },
    ThemeColor: class {},
    StatusBarAlignment: { Left: 1 },
  };
  const filename = path.join(root, 'dist/lifecycle.cjs');
  const mod = new Module(filename, module);
  mod.filename = filename;
  mod.paths = Module._nodeModulePaths(path.dirname(filename));
  mod.require = (name) => (name === 'vscode' ? vscode : require(name));
  mod._compile((await build).outputFiles[0].text, filename);
  const api = mod.exports;
  const context = {
    extensionUri: file(root),
    globalStorageUri: file(directory),
    extension: { packageJSON: {} },
    workspaceState: { get() {} },
    subscriptions: [],
  };
  const provider = new api.NiiEditorProvider(context, new api.VolumeCache());
  t.after(() => provider.dispose());
  const save = (name, bytes) => {
    const uri = file(path.join(directory, name));
    fs.writeFileSync(uri.fsPath, bytes);
    return uri;
  };
  const open = async (uri) => {
    const messages = [];
    let send, close;
    const panel = {
      active: true,
      webview: {
        asWebviewUri: (u) => u,
        postMessage: async (m) => {
          messages.push(m);
          return true;
        },
        onDidReceiveMessage: (fn) => {
          send = fn;
        },
      },
      onDidChangeViewState() {},
      onDidDispose: (fn) => {
        close = fn;
      },
    };
    await provider.resolveCustomEditor({ uri }, panel, {});
    await send({ type: 'ready' });
    const wait = async (type, loadId) => {
      for (let i = 0; i < 300; i++) {
        const hit = messages.find((m) => m.type === type && (!loadId || m.loadId === loadId));
        if (hit) return hit;
        await delay(5);
      }
      assert.fail('Missing ' + type + ' after ' + messages.map((m) => m.type + ' ' + (m.message || '')).join(', '));
    };
    return { messages, close, send, wait };
  };
  return { vscode, options, provider, open, save, directory, ...api };
}

function volume(first, second) {
  const raw = Buffer.alloc(352 + 8 * 8 * 4 * 2 * 2);
  raw.writeInt32LE(348, 0);
  [4, 8, 8, 4, 2].forEach((v, i) => raw.writeInt16LE(v, 40 + i * 2));
  raw.writeInt16LE(4, 70);
  raw.writeInt16LE(16, 72);
  for (let i = 0; i < 5; i++) raw.writeFloatLE(1, 76 + 4 * i);
  raw.writeFloatLE(352, 108);
  raw.writeFloatLE(1, 112);
  raw.write('n+1\0', 344);
  for (let i = 0; i < 512; i++) raw.writeInt16LE(i < 256 ? first : second, 352 + i * 2);
  return raw;
}

test('manual SSH routes local and vscode-remote through a host relay, keyed per image and panel', async (t) => {
  const { save, open, provider, vscode, directory } = await setup(t);
  const raw = volume(4, 95),
    compressed = gzipSync(volume(7, 96));
  const a = save('a.nii', raw);
  const b = save('b.nii.gz', compressed);
  const view = await open(a);
  const first = await view.wait('remoteSliceMode');
  assert.equal(first.loadId, view.messages[0].loadId);
  assert.equal(first.hostOnly, true);
  assert.equal(first.header.nt, 2);
  assert.ok(!first.sourceIdentity.includes(directory));
  vscode.window.showOpenDialog = async () => [file(b.fsPath, 'vscode-remote')];
  await view.send({ type: 'selectImage', webviewId: 'forged' });
  const added = await view.wait('newImage');
  const second = await view.wait('remoteSliceMode', added.loadId);
  assert.notEqual(first.loadId, second.loadId);
  assert.notEqual(first.entryId, second.entryId);
  assert.equal(added.webviewId, first.webviewId);
  await view.wait('previewOrtho', second.loadId);
  assert.ok(
    view.messages.every(
      (m) => !['cachedVolume', 'compressedVolume', 'chunkedVolume', 'remoteSshHttp'].includes(m.type),
    ),
  );
  await view.send({
    type: 'sliceRequest',
    entryId: second.entryId,
    axis: 'coronal',
    index: 3,
    timeIdx: 1,
    requestId: 1,
  });
  const slice = await view.wait('sliceResponse');
  assert.equal(new Float32Array(slice.data)[0], 96);
  await view.send({ type: 'remoteHttpFallback', loadId: first.loadId });
  await view.send({ type: 'remoteHttpFallback', loadId: second.loadId });
  assert.deepEqual(Buffer.from((await view.wait('chunkedVolume', first.loadId)).chunk), raw);
  assert.deepEqual(Buffer.from((await view.wait('chunkedVolume', second.loadId)).chunk), compressed);
  await view.send({ type: 'remoteHttpFallback', loadId: first.loadId });
  assert.equal(view.messages.filter((m) => m.type === 'chunkedVolume' && m.loadId === first.loadId).length, 2);
  let exported;
  vscode.window.showSaveDialog = async (options) => {
    exported = options.defaultUri.fsPath;
  };
  await view.send({
    type: 'exportSlice',
    loadId: second.loadId,
    fileName: '../wrong.nii',
    axis: 'axial',
    sliceIndex: 1,
    timeIdx: 1,
  });
  assert.equal(exported, path.join(directory, 'b_axial_1_t1.png'));
  await view.send({ type: 'exportSlice', loadId: second.loadId, axis: 'mip', sliceIndex: 0, timeIdx: 1 });
  assert.equal(exported, path.join(directory, 'b_mip_t1.png'));
  const other = await open(a);
  const third = await other.wait('remoteSliceMode');
  await other.send({ type: 'sliceRequest', entryId: first.entryId, axis: 'axial', requestId: 1 });
  assert.ok((await other.wait('sliceResponse')).error);
  await other.send({ type: 'remoteHttpFallback', loadId: first.loadId });
  assert.equal(
    other.messages.some((m) => m.type === 'chunkedVolume'),
    false,
  );
  const proxy = provider.proxy;
  const entry = proxy.getEntry(second.entryId);
  assert.ok(entry.gzipScan && entry.sliceCache.size);
  const oldUrl = proxy.internalFileUrl(second.entryId);
  await view.send({ type: 'releaseImage', loadId: second.loadId });
  assert.equal(proxy.files.size, 2);
  assert.equal(provider.remoteHttpFallbacks.size, 2);
  assert.equal(proxy.getEntry(second.entryId), undefined);
  assert.ok(proxy.getEntry(first.entryId));
  assert.doesNotMatch(provider.nativeStatusBarItem.text, /WASM/);
  await view.send({ type: 'wasmReady' });
  assert.match(provider.nativeStatusBarItem.text, /WASM/);
  view.close();
  assert.equal(proxy.files.size, 1);
  assert.equal(entry.gzipScan, undefined);
  assert.equal(entry.sliceCache.size, 0);
  assert.equal(entry.dataCache, undefined);
  assert.equal((await fetch(oldUrl)).status, 404);
  assert.ok(proxy.getEntry(third.entryId));
  assert.equal(provider.remoteHttpFallbacks.size, 1);
  await other.send({ type: 'ready' });
  assert.equal(proxy.getEntry(third.entryId), undefined);
  await other.wait('remoteSliceMode', other.messages.at(-1).loadId);
  other.close();
  assert.equal(proxy.files.size, 0);
  assert.equal(provider.remoteHttpFallbacks.size, 0);
  assert.equal(provider.hostSliceCancels.size, 0);
  assert.equal(provider.gzipIndexStatusItems.size, 0);
  assert.deepEqual(fs.readdirSync(directory).sort(), ['a.nii', 'b.nii.gz']);
});

test('manual WAN parsing keeps detached Float64 payload and version per open, with no stale whole-volume hit', async (t) => {
  const { save, open, provider, vscode } = await setup(t);
  vscode.env.asExternalUri = async (uri) => uri;
  const header = save(
    'small.nhdr',
    'NRRD0005\ntype: double\ndimension: 3\nsizes: 2 2 2\nencoding: raw\nendian: little\ndata file: small.raw\n\n',
  );
  let old;
  for (const value of [Math.PI, Math.E]) {
    save('small.raw', Buffer.from(new Float64Array(8).fill(value).buffer));
    const panel = await open(header);
    const initial = await panel.wait('remoteSliceMode');
    assert.notEqual(initial.validationToken, old);
    old = initial.validationToken;
    assert.equal(initial.hostParsed, true);
    assert.equal(initial.header.datatype, 64);
    assert.equal(
      panel.messages.some((m) => m.type === 'cachedVolume'),
      false,
    );
    await panel.send({ type: 'remoteHttpFallback', loadId: initial.loadId });
    const delivered = await panel.wait('cachedVolume', initial.loadId);
    assert.equal(new Float64Array(delivered.voxelData, delivered.voxOffset, 8)[0], value);
    panel.close();
    assert.equal(provider.proxy.files.size, 0);
  }
});

test('a chunked retry rejects same-length source rewrites instead of mixing versions', async (t) => {
  const { open, save } = await setup(t);
  const source = save('changed.nii', volume(4, 95)),
    panel = await open(source);
  const preview = await panel.wait('remoteSliceMode');
  fs.writeFileSync(source.fsPath, volume(7, 22));
  fs.utimesSync(source.fsPath, new Date(), new Date(Date.now() + 10000));
  await panel.send({ type: 'remoteHttpFallback', loadId: preview.loadId });
  assert.match((await panel.wait('loadError', preview.loadId)).message, /changed/i);
  assert.equal(
    panel.messages.some((m) => m.type === 'chunkedVolume'),
    false,
  );
  panel.close();
});

test('shared full reads allow independent cancellation and abort when the registration closes', async (t) => {
  const { vscode, LocalFileProxy } = await setup(t);
  const proxy = new LocalFileProxy();
  const uri = file('/virtual.nii', 'test-provider');
  const id = proxy.registerFile(uri, undefined, undefined, 'wv').split('/').pop();
  const entry = proxy.getEntry(id);
  let release,
    reads = 0;
  vscode.workspace.fs.readFile = () =>
    new Promise((resolve) => {
      reads++;
      release = resolve;
    });
  const ac = new AbortController();
  const a = proxy.loadFileData(entry, ac.signal);
  const b = proxy.loadFileData(entry);
  ac.abort();
  await assert.rejects(a, { name: 'AbortError' });
  assert.equal(entry.pendingLoad.controller.signal.aborted, false);
  release(volume(1, 2));
  assert.equal((await b).header.nt, 2);
  assert.equal(reads, 1);
  entry.dataCache = undefined;
  const pending = proxy.loadFileData(entry);
  proxy.releaseWebview('wv');
  await assert.rejects(pending, { name: 'AbortError' });
  release(volume(1, 2));
  await delay(5);
  assert.equal(entry.dataCache, undefined);
  assert.equal(entry.pendingLoad, undefined);
  proxy.stop();
});

test('zero-budget indexed scans retain no late subscribers or derived files', async (t) => {
  const { save, directory, GzipScanSession, extractSliceFromGzipIndex } = await setup(t);
  const source = save('image.nii.gz', gzipSync(volume(17, 42)));
  const session = GzipScanSession.start(source.fsPath, undefined, undefined, { budgetBytes: 0 });
  const index = await session.done;
  assert.ok(index);
  let count = 0;
  session.subscribe(() => count++);
  assert.equal(count, 1);
  assert.equal(session.listeners.size, 0);
  for (const axis of ['coronal', 'sagittal']) {
    const values = await extractSliceFromGzipIndex(source.fsPath, index, session.header, axis, 1, 1);
    assert.ok(values.every((v) => v === 42));
  }
  assert.deepEqual(fs.readdirSync(directory), ['image.nii.gz']);
});

test('HTTP partial reads reject mismatched offsets, ignored ranges and short replies without crossing range boundaries', async (t) => {
  const { readHttpPartialInto } = await setup(t);
  const server = http.createServer((req, res) => {
    if (req.url === '/ignored') {
      res.end(Buffer.alloc(10, 99));
      return;
    }
    res.writeHead(206, { 'Content-Range': req.url === '/wrong' ? 'bytes 0-1/10' : 'bytes 2-3/10' });
    res.end(Buffer.alloc(req.url === '/long' ? 4 : 1, 99));
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  t.after(() => {
    server.closeAllConnections();
    server.close();
  });
  const base = 'http://127.0.0.1:' + server.address().port;
  for (const url of ['/ignored', '/wrong', '/short', '/long']) {
    const target = new Uint8Array(10).fill(7);
    await assert.rejects(readHttpPartialInto(base + url, 2, 3, target, 2));
    assert.deepEqual([...target.subarray(4)], Array(6).fill(7));
  }
});

test('cache accounts for shared backing allocations, including pooled subviews', async (t) => {
  const { VolumeCache } = await setup(t);
  const cache = new VolumeCache(5, 1024),
    shared = new Uint8Array(1024);
  for (const key of ['a', 'b']) cache.set(key, { voxelData: shared.subarray(4, 20) });
  assert.equal(cache.totalByteSize(), 1024);
  cache.set('b', { voxelData: new Uint8Array(32) });
  assert.equal(cache.get('a'), undefined);
  assert.equal(cache.totalByteSize(), 32);
  cache.clear();
  assert.equal(cache.totalByteSize(), 0);
  assert.equal(cache.backingRefs.size, 0);
});

test('gzip streams stop at selected planes, handle tiny headers and reject incomplete samples', async (t) => {
  const { save, streamingGunzipPreview, streamingGunzipPreviewVolume, streamingHttpGunzipPreview, GzipIndex } =
    await setup(t);
  const tiny = volume(1, 2).subarray(0, 354);
  [1, 1, 1, 1].forEach((v, i) => tiny.writeInt16LE(v, 42 + 2 * i));
  const compressed = gzipSync(tiny);
  const local = save('tiny.nii.gz', compressed);
  assert.equal((await streamingGunzipPreview(local.fsPath)).axialSlice[0], 1);
  const regular = save('sample.nii.gz', gzipSync(volume(77, 88)));
  const p = await streamingGunzipPreviewVolume({ type: 'file', path: regular.fsPath }, 2);
  assert.equal(p.volume.length, 32);
  assert.ok(p.volume.every((v) => v === 77));
  const bad = save('bad.nii.gz', gzipSync(volume(7, 8).subarray(0, 490)));
  await assert.rejects(streamingGunzipPreviewVolume({ type: 'file', path: bad.fsPath }, 2), /ended/);
  const broken = Buffer.from(compressed);
  broken[broken.length - 8] ^= 1;
  await assert.rejects(GzipIndex.buildIndex(save('broken.nii.gz', broken).fsPath), /data check|gzip/i);
  let waiting;
  const headers = new Promise((resolve) => {
    waiting = resolve;
  });
  const server = http.createServer((req, res) => {
    if (req.url === '/hang') {
      waiting();
      return;
    }
    res.end(compressed);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  t.after(() => {
    server.closeAllConnections();
    server.close();
  });
  const base = 'http://127.0.0.1:' + server.address().port;
  assert.equal((await streamingHttpGunzipPreview(base)).axialSlice[0], 1);
  const ac = new AbortController();
  const pending = streamingHttpGunzipPreview(base + '/hang', ac.signal);
  await headers;
  ac.abort();
  await assert.rejects(pending, { name: 'AbortError' });
});

test('paired images resolve in either direction and transfer only the matching voxel file', async (t) => {
  const { open, save } = await setup(t);
  const source = volume(37, 41),
    h = source.subarray(0, 348);
  h.write('ni1\0', 344);
  h.writeFloatLE(0, 108);
  const hdr = save('pair.hdr', h),
    img = save('pair.img', source.subarray(352));
  for (const uri of [hdr, img]) {
    const panel = await open(uri);
    const preview = await panel.wait('remoteSliceMode');
    assert.equal(preview.hostOnly, true);
    assert.equal(preview.header.voxOffset, 0);
    await panel.send({ type: 'remoteHttpFallback', loadId: preview.loadId });
    const result = await panel.wait('cachedVolume');
    const values = new Int16Array(result.voxelData, result.voxOffset, result.voxelLength / 2);
    assert.equal(values.length, 512);
    assert.equal(values[0], 37);
    assert.equal(values[511], 41);
    panel.close();
  }
});

test('private parser materializations are unlinked after an image is released', async (t) => {
  const { open, save, provider } = await setup(t);
  const data = gzipSync(Buffer.from(new Uint8Array(8).fill(39)));
  const source = save(
    'compressed.nrrd',
    Buffer.concat([Buffer.from('NRRD0005\ntype: uchar\ndimension: 3\nsizes: 2 2 2\nencoding: gzip\n\n'), data]),
  );
  const panel = await open(source);
  const preview = await panel.wait('remoteSliceMode');
  const files = provider.parsedTempFiles.get(preview.loadId);
  assert.ok(files.length && files.every((f) => fs.existsSync(f)));
  await panel.send({ type: 'releaseImage', loadId: preview.loadId });
  for (let i = 0; i < 100 && files.some((f) => fs.existsSync(f)); i++) await delay(5);
  assert.ok(files.every((f) => !fs.existsSync(f)));
  assert.equal(provider.parsedTempFiles.size, 0);
  panel.close();
});

test('a diskless scan reserves memory once, serves all frames and releases on last panel close', async (t) => {
  const { VolumeCache, GzipScanSession, save, directory } = await setup(t);
  const data = volume(-31, 492),
    uri = save('resident.nii.gz', gzipSync(data));
  const cache = new VolumeCache(5, 2 * data.length);
  const opts = { budgetBytes: 0, reserveMemory: cache.reserveScanMemory.bind(cache) };
  const a = new AbortController(),
    b = new AbortController();
  const left = GzipScanSession.start(uri.fsPath, a.signal, undefined, opts);
  const right = GzipScanSession.start(uri.fsPath, b.signal, undefined, opts);
  assert.equal(left, right);
  await left.done;
  assert.equal(left.failed, false);
  assert.equal(left.index, null);
  assert.equal(left.unpackPath, null);
  assert.deepEqual(Buffer.from(left.residentData), data);
  assert.equal(cache.getCacheInfo().totalBytes, data.length);
  assert.equal(cache.reserveScanMemory(1), undefined);
  a.abort();
  assert.ok(right.residentData);
  b.abort();
  assert.equal(left.residentData, undefined);
  assert.equal(cache.totalByteSize(), 0);
  assert.deepEqual(fs.readdirSync(directory), ['resident.nii.gz']);
});

test('budget refusal falls back to an index, corrupt trailers release the reservation and expose no bytes', async (t) => {
  const { VolumeCache, GzipScanSession, save } = await setup(t);
  const good = gzipSync(volume(1, 2));
  const scan = async (file, bytes, size) => {
    const cache = new VolumeCache(2, size);
    const input = save(file, bytes);
    const controller = new AbortController();
    const session = GzipScanSession.start(input.fsPath, controller.signal, undefined, {
      budgetBytes: 0,
      reserveMemory: cache.reserveScanMemory.bind(cache),
    });
    await session.done;
    assert.equal(cache.totalByteSize(), 0);
    assert.equal(session.residentData, undefined);
    controller.abort();
    return session;
  };
  const indexed = await scan('indexed.nii.gz', good, 1000);
  await indexed.ortho;
  assert.ok(indexed.index);
  assert.equal(indexed.failed, false);
  const bad = Buffer.from(good);
  bad[bad.length - 8] ^= 2;
  const corrupt = await scan('bad.nii.gz', bad, 1024 * 1024);
  assert.ok(corrupt.failed);
  const short = await scan('short.nii.gz', gzipSync(volume(1, 2).subarray(0, -2)), 1024 * 1024);
  assert.ok(short.failed);
});

for (const gzip of [false, true])
  test('manual host navigation observes time and panel ownership for ' + (gzip ? 'gzip' : 'raw'), async (t) => {
    const { save, open, options } = await setup(t);
    const input = volume(-55, 347);
    const image = save('time.nii' + (gzip ? '.gz' : ''), gzip ? gzipSync(input) : input);
    const view = await open(image);
    const other = await open(save('other.nii', volume(5, 6)));
    const { loadId, entryId } = await view.wait('remoteSliceMode');
    if (gzip) await view.wait('navigationVolume');
    const send = (panel, time) => panel.send({ type: 'navigationRequest', loadId, entryId, time });
    await send(other, 1);
    assert.equal(
      other.messages.some((m) => m.type === 'navigationVolume' && m.time === 1),
      false,
    );
    await send(view, 1);
    const match = view.messages.filter((m) => m.type === 'navigationVolume' && m.time === 1);
    assert.equal(match.length, 1);
    assert.ok(new Float32Array(match[0].data).every((v) => v === 347));
    const count = view.messages.length;
    await send(view, 2);
    await send(view, -1);
    await send(view, 0.25);
    assert.equal(view.messages.length, count);
    options.enableLOD = false;
    await send(view, 0);
    assert.equal(view.messages.length, count);
    options.enableLOD = true;
    await send(view, 0);
    assert.ok(new Float32Array(view.messages.at(-1).data).every((v) => v === -55));
    assert.ok(view.messages.every((m) => !['chunkedVolume', 'cachedVolume', 'compressedVolume'].includes(m.type)));
    view.close();
    other.close();
  });

test('early navigation copies only decimated, scanned rows and stays below its transport cap', async (t) => {
  const { scanNavigationPrefix } = await setup(t);
  const lod = { outNx: 159, outNy: 192, outNz: 141, factor: 2 };
  lod.volume = Float32Array.from({ length: 159 * 192 * 141 }, (_, i) => i);
  const early = scanNavigationPrefix(lod, 60, true);
  assert.ok(early.data.byteLength <= 96 * 1024 && (early.rows - 1) * early.factor < 60);
  const prefix = scanNavigationPrefix(lod, 141);
  const { outNx: x, outNy: y, outNz: z, rows: r, data, factor } = prefix;
  assert.ok(data.byteLength <= 192 * 1024 && r < z);
  const f = factor / lod.factor;
  assert.ok(f >= 2);
  const copy = new Float32Array(data);
  for (let k = 0; k < r; k++)
    for (let j = 0; j < y; j++)
      for (let i = 0; i < x; i++) {
        assert.equal(copy[(k * y + j) * x + i], (k * f * 192 + j * f) * 159 + i * f);
        assert.ok(k * factor < 141);
      }
  assert.equal(scanNavigationPrefix(lod, 0), undefined);
  assert.equal(scanNavigationPrefix(lod, 282), undefined);
});

test('relay cancellation belongs to one panel and attempt, stale messages cannot finish a retry', async (t) => {
  const { save, open, provider } = await setup(t);
  const file = save('isolated.nii', volume(1, 2));
  const a = await open(file),
    b = await open(file);
  const { loadId } = await a.wait('remoteSliceMode');
  const calls = [];
  provider.loader.remoteSshChunkedLoad = async (target, _file, _bytes, _token, signal) => {
    let resume;
    const hold = new Promise((done) => {
      resume = done;
    });
    calls.push({ signal, resume });
    await hold;
    await target.postMessage({ type: 'chunkedVolume', loadId });
  };
  const request = (transferId) => a.send({ type: 'remoteHttpFallback', loadId, transferId });
  const cancel = (transferId) => ({ type: 'cancelHostTransfer', loadId, transferId });
  const first = request(1);
  await delay(1);
  assert.equal(calls.length, 1);
  await b.send(cancel(1));
  await a.send(cancel(2));
  await request(1);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].signal.aborted, false);
  await a.send(cancel(1));
  assert.equal(calls[0].signal.aborted, true);
  const retry = request(2);
  await delay(1);
  assert.equal(calls.length, 2);
  calls[0].resume();
  await first;
  await a.send(cancel(1));
  assert.equal(calls[1].signal.aborted, false);
  assert.equal(provider.pendingFallbacks.get(loadId).id, 2);
  calls[1].resume();
  await retry;
  assert.deepEqual(
    a.messages.filter((m) => m.type === 'chunkedVolume').map((m) => m.transferId),
    [2],
  );
  assert.equal(provider.pendingFallbacks.size, 0);
  assert.ok(provider.proxy.getEntry((await a.wait('remoteSliceMode')).entryId));
});

test('raw navigation samples ragged frames with a single descriptor, finite scaling and bounded reads', async (t) => {
  const { save, extractStridedVolumeFromFile: read } = await setup(t);
  const h = {
    nx: 513,
    ny: 1031,
    nz: 9,
    nt: 2,
    voxOffset: 352,
    bytesPerVoxel: 2,
    bitpix: 16,
    datatype: 4,
    littleEndian: false,
    scl_slope: -0.25,
    scl_inter: 15,
    dx: 1,
    dy: 2,
    dz: 3,
    srow_x: [1, 0, 0, 0],
    srow_y: [0, 2, 0, 0],
    srow_z: [0, 0, 3, 0],
  };
  const count = h.nx * h.ny * h.nz;
  const source = Buffer.alloc(352 + count * 4);
  const expected = [];
  for (let z = 0; z < 2; z++)
    for (let y = 0; y < 257; y++)
      for (let x = 0; x < 128; x++) {
        const value = ((y * 571 + x * 57 + z * 139) % 32000) - 16000;
        source.writeInt16BE(value, 352 + 2 * (count + 4 * (x + h.nx * (y + z * h.ny))));
        expected.push(15 - value / 4);
      }
  const file = save('ragged.nii', source).fsPath;
  const real = fs.promises.open;
  let opens = 0,
    closes = 0,
    calls = 0;
  t.mock.method(fs.promises, 'open', async (...args) => {
    const fd = await real(...args);
    if (args[0] !== file) return fd;
    opens++;
    const rd = fd.read.bind(fd),
      close = fd.close.bind(fd);
    fd.read = async (buf, start, length, pos) => {
      calls++;
      assert.ok(buf.byteLength <= 1024 * 1024);
      return rd(buf, start, Math.min(length, 300000), pos);
    };
    fd.close = () => {
      closes++;
      return close();
    };
    return fd;
  });
  const result = await read(file, h, 4, undefined, 1);
  assert.deepEqual(result.volume, Float32Array.from(expected));
  assert.deepEqual([result.min, result.max], [Math.min(...expected), Math.max(...expected)]);
  assert.deepEqual([result.outNx, result.outNy, result.outNz], [128, 257, 2]);
  assert.equal(opens, 1);
  assert.equal(closes, 1);
  assert.ok(calls < 16);
  const backing = Buffer.concat([Buffer.alloc(11), source]);
  const ram = await read(backing.subarray(11), h, 4, undefined, 1);
  assert.deepEqual(ram.volume, result.volume);
  await assert.rejects(read(file, h, 4, undefined, 2), /frame/);
  await assert.rejects(read(source.subarray(0, -1), h, 4, undefined, 1), /Truncated/);
  await assert.rejects(read(file, h, 4, AbortSignal.abort()), { name: 'AbortError' });
  fs.truncateSync(file, source.length - 1);
  await assert.rejects(read(file, h, 4, undefined, 1), /Truncated/);
  assert.equal(opens, closes);
});

test('large raw SSH previews return an exact center plane first and retain the three-plane fallback for blank centers', async (t) => {
  const { save, open, provider } = await setup(t);
  const raw = volume(0, 0).subarray(0, 352);
  [3, 512, 512, 128, 1].forEach((v, i) => raw.writeInt16LE(v, 40 + 2 * i));
  const file = save('large.nii', raw);
  fs.truncateSync(file.fsPath, 352 + 512 * 512 * 128 * 2);
  const setCenter = (value) => {
    const fd = fs.openSync(file.fsPath, 'r+');
    const pixel = Buffer.alloc(2);
    pixel.writeInt16LE(value);
    try {
      fs.writeSync(fd, pixel, 0, 2, 352 + (512 * 512 * 64 + 256 * 512 + 256) * 2);
    } finally {
      fs.closeSync(fd);
    }
  };
  setCenter(97);
  const panel = await open(file);
  const msg = await panel.wait('remoteSliceMode');
  assert.equal(msg.axialFirst, true);
  assert.equal(msg.globalMax, 97);
  assert.deepEqual(msg.sliceIdx, { axial: 64, coronal: 256, sagittal: 256 });
  const buf = msg.previewFrameGzip ? require('node:zlib').gunzipSync(msg.previewFrame) : Buffer.from(msg.previewFrame);
  const offset = 4 + buf.readUInt32LE(0) + 20;
  assert.equal(buf.readUInt32LE(offset), 512 * 512 * 4);
  assert.equal(buf.readFloatLE(offset + 4 + 4 * (256 * 512 + 256)), 97);
  assert.deepEqual(buf.subarray(-8), Buffer.alloc(8));
  const full = await provider.proxy.extractPreviewForWebview(msg.entryId);
  assert.equal(full.slices.coronal[64 * 512 + 256], 97);
  assert.equal(full.slices.sagittal[64 * 512 + 256], 97);
  panel.close();
  setCenter(0);
  const blank = await open(file);
  const fallback = await blank.wait('remoteSliceMode');
  assert.ok(!fallback.axialFirst);
  assert.deepEqual([fallback.globalMin, fallback.globalMax], [0, 1]);
  blank.close();
});

test('resident gzip streams split planes directly from the owned bytes without crossing a timepoint', async (t) => {
  const { GzipScanSession, save, VolumeCache } = await setup(t);
  const nx = 769,
    ny = 751,
    nz = 3,
    nt = 2,
    bytes = nx * ny * 2;
  const sample = Buffer.alloc(352 + nt * nz * bytes);
  volume(0, 0).copy(sample, 0, 0, 352);
  [4, nx, ny, nz, nt].forEach((n, i) => sample.writeInt16LE(n, 40 + 2 * i));
  for (let i = 0; i < nz * nt; i++) sample.fill(Buffer.from([i + 6, 0]), 352 + i * bytes, 352 + (i + 1) * bytes);
  const source = save('split.nii.gz', gzipSync(sample, { level: 1 }));
  const cache = new VolumeCache(1, sample.length * 2);
  const ctl = new AbortController();
  const scan = GzipScanSession.start(source.fsPath, ctl.signal, undefined, {
    budgetBytes: 0,
    reserveMemory: cache.reserveScanMemory.bind(cache),
  });
  const first = await scan.z0,
    final = await scan.ortho;
  await scan.done;
  assert.ok(first.axial.every((v) => v === 6));
  assert.ok(final.axial.every((v) => v === 7));
  for (let z = 0; z < nz; z++) {
    assert.ok(final.sagittal.subarray(z * ny, (z + 1) * ny).every((v) => v === z + 6));
    assert.ok(final.coronal.subarray(z * nx, (z + 1) * nx).every((v) => v === z + 6));
  }
  assert.deepEqual(Buffer.from(scan.residentData), sample);
  ctl.abort();
  assert.equal(cache.totalByteSize(), 0);
});

test('a relay report logs one ordered record, including transfer instead of just the last draw', async (t) => {
  const { provider } = await setup(t);
  const logs = [];
  provider.logPerf = (text) => logs.push(text);
  provider.handlePerfReport({
    fileName: 'private.nii.gz',
    voxelBytes: 16 * 1024 ** 2,
    isGzip: true,
    ext: { isRemoteSSH: true },
    viewSetupMs: 54,
    relay: { previewMs: 61, waitMs: 140, transferDecodeMs: 2360, requestMs: 2554 },
  });
  assert.equal(logs.length, 1);
  assert.match(logs[0], /Remote-SSH/);
  assert.match(logs[0], /\.nii\.gz · 16\.0 MiB/);
  assert.match(logs[0], /Request to first chunk: 140\.0 ms/);
  assert.match(logs[0], /transfer and decode overlap\): 2360\.0 ms/);
  assert.match(logs[0], /Request to render submission: 2554\.0 ms/);
  assert.doesNotMatch(logs[0], /private|ESTIMATED TOTAL|automatic/);
});

test('local diagnostics do not invent IPC latency or sum host and webview clocks', async (t) => {
  const { provider } = await setup(t);
  const logs = [];
  provider.logPerf = (text) => logs.push(text);
  provider.handlePerfReport({
    voxelBytes: 4096,
    ext: { totalLoad: 120, cacheSet: -1, downcastOrStats: NaN },
    viewSetupMs: 31,
  });
  assert.match(logs[0], /120\.0 ms/);
  assert.match(logs[0], /excludes IPC\): 31\.0 ms/);
  assert.doesNotMatch(logs[0], /151\.0|ESTIMATED TOTAL|NaN|Cache update|serializ/);
});

test('SSH NPZ time navigation revisits exact frames without another file read or port forward', async (t) => {
  const { save, open, provider, vscode } = await setup(t);
  let forwards = 0;
  vscode.env.asExternalUri = async (url) => {
    forwards++;
    return url;
  };
  const values = Buffer.from(Array.from({ length: 10 * 64 }, (_, i) => Math.floor(i / 64) * 16 + (i % 64)));
  const input = npyFile({ descr: '|u1', shape: [10, 4, 4, 4], values });
  const panel = await open(save('movie.npz', zipFile('movie.npy', input)));
  const msg = await panel.wait('remoteSliceMode');
  assert.equal(forwards, 0);
  assert.ok(msg.hostOnly && msg.hostParsed && msg.hostSlices);
  assert.equal(msg.fileSize, values.length);
  const { entryId, loadId } = msg;
  const fdPath = provider.proxy.getEntry(entryId).dataUri.fsPath;
  let reads = 0;
  const openFile = fs.promises.open;
  t.mock.method(fs.promises, 'open', (...args) => {
    if (args[0] === fdPath) reads++;
    return openFile(...args);
  });
  const grid = async (time) => {
    await panel.send({ type: 'navigationRequest', entryId, loadId, time });
    const current = panel.messages.at(-1);
    assert.equal(current.type, 'navigationVolume');
    assert.equal(current.time, time);
    assert.equal(current.validationToken, msg.validationToken);
    assert.deepEqual(
      [...new Float32Array(current.data)],
      [0, 2, 8, 10, 32, 34, 40, 42].map((v) => time * 16 + v),
    );
  };
  await grid(1);
  await grid(0);
  await grid(1);
  assert.equal(reads, 2);
  for (let i = 2; i < 10; i++) await grid(i);
  assert.equal(provider.loader.navigationFrames.size, 8);
  await grid(0);
  assert.equal(reads, 11);
  await panel.send({ type: 'sliceRequest', entryId, axis: 'sagittal', index: 2, timeIdx: 5, requestId: 12 });
  const exact = await panel.wait('sliceResponse');
  assert.deepEqual(
    [...new Float32Array(exact.data)],
    Array.from({ length: 16 }, (_, i) => 82 + i * 4),
  );
  assert.ok(panel.messages.every((m) => !['chunkedVolume', 'cachedVolume', 'remoteSshHttp'].includes(m.type)));
  panel.close();
  assert.equal(provider.loader.navigationFrames.size, 0);
});

test('SSH reopens a small parsed volume from verified memory only after a full load is requested', async (t) => {
  const { save, open } = await setup(t);
  const encode = (value) =>
    zipFile('arr_0.npy', npyFile({ shape: [2, 3, 4], values: Buffer.from(new Float32Array(24).fill(value).buffer) }), {
      deflate: false,
    });
  const input = save('small.npz', encode(31));
  const run = async (value) => {
    const view = await open(input);
    const { loadId } = await view.wait('remoteSliceMode');
    assert.ok(!view.messages.some((m) => m.type === 'cachedVolume'));
    await view.send({ type: 'remoteHttpFallback', loadId });
    const msg = await view.wait('cachedVolume');
    assert.equal(msg.voxOffset, 0);
    assert.equal(msg.voxelData.byteLength, 24 * 4);
    assert.deepEqual(new Float32Array(msg.voxelData), new Float32Array(24).fill(value));
    view.close();
    return msg.voxelData;
  };
  const first = await run(31);
  assert.equal(await run(31), first);
  fs.writeFileSync(input.fsPath, encode(-9));
  fs.utimesSync(input.fsPath, new Date(), new Date(Date.now() + 10000));
  assert.notEqual(await run(-9), first);
});

test('the viewer decodes an NPZ voxel relay in reverse chunk order without any archive bytes', async (t) => {
  const { save, open, options, vscode, RelayDecoder } = await setup(t);
  options.fullVolumePolicy = 'adaptive';
  vscode.env.asExternalUri = async (uri) => uri;
  const values = Buffer.alloc(2 * 65 * 128 * 128);
  for (let i = 0; i < values.length; i++) values[i] = (i + (i >> 20)) & 255;
  const npy = npyFile({ shape: [2, 65, 128, 128], descr: '|u1', values });
  const sample = save('large.npz', zipFile('large.npy', npy, { deflate: false }));
  const view = await open(sample);
  const { loadId, validationToken, fileSize } = await view.wait('remoteSliceMode');
  assert.equal(fileSize, values.length);
  await view.send({ type: 'remoteHttpFallback', loadId, transferId: 72 });
  const chunks = view.messages.filter((m) => m.type === 'chunkedVolume');
  assert.equal(chunks.length, 3);
  for (const [index, m] of chunks.entries()) {
    assert.equal(m.total, 3);
    assert.equal(m.index, index);
    assert.equal(m.fileName, 'large.npz');
    assert.equal(m.transferId, 72);
    assert.equal(m.validationToken, validationToken);
    assert.equal(m.fileSize, values.length);
    assert.equal(m.isGzip, false);
    assert.equal(m.preParsedHeader.voxOffset, 0);
    assert.equal(m.preParsedHeader.nt, 2);
    assert.equal(m.preParsedHeader.volumeBytes, values.length);
  }
  const decoded = await new Promise((resolve, reject) => {
    const worker = new RelayDecoder((event) => {
      if (event.type === 'relayComplete') resolve(event.values);
      if (event.type === 'relayError') reject(new Error(event.error));
    }, false);
    for (const chunk of chunks.reverse()) worker.push(structuredClone(chunk));
  });
  assert.ok(values.equals(decoded));
  view.close();
});

test('replacing a parsed source invalidates both the frame cache and a pending transfer', async (t) => {
  const { open, save } = await setup(t);
  const values = Buffer.alloc(2 * 65 * 128 * 128, 8);
  const npy = npyFile({ shape: [2, 65, 128, 128], descr: '|u1', values });
  const uri = save('rewrite.npy', npy);
  const view = await open(uri);
  const { entryId, loadId } = await view.wait('remoteSliceMode');
  const nav = { type: 'navigationRequest', loadId, entryId, time: 1 };
  await view.send(nav);
  assert.equal(view.messages.at(-1).type, 'navigationVolume');
  const count = view.messages.length;
  npy[npy.length - 1] = 5;
  fs.writeFileSync(uri.fsPath, npy);
  fs.utimesSync(uri.fsPath, new Date(), new Date(Date.now() + 10000));
  await view.send(nav);
  assert.equal(view.messages.length, count);
  await view.send({ type: 'remoteHttpFallback', loadId, transferId: 8 });
  const error = await view.wait('loadError');
  assert.equal(error.transferId, 8);
  assert.ok(!view.messages.some((m) => m.type === 'chunkedVolume'));
  view.close();
});

test('a resident gzip scan is not a slow random-access source', async (t) => {
  const { open, save, provider } = await setup(t);
  const view = await open(save('resident.nii.gz', gzipSync(volume(23, 37))));
  const { entryId } = await view.wait('remoteSliceMode');
  await provider.proxy.whenGzipIndexReady(entryId);
  assert.ok(provider.proxy.getEntry(entryId).gzipScan.residentData);
  await view.send({
    type: 'sliceRequest',
    entryId,
    axis: 'sagittal',
    index: 4,
    timeIdx: 1,
    transport: 2,
    supportsGzip: false,
    requestId: 82,
  });
  const result = await view.wait('sliceResponse');
  assert.equal(result.slow, false);
  view.close();
});
