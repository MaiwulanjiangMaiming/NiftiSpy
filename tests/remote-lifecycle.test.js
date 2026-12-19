const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const http = require('node:http');
const Module = require('node:module');
const esbuild = require('esbuild');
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
