const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { createHash } = require('node:crypto');
const { serialize, deserialize } = require('node:v8');
const { gzipSync, createGzip } = require('node:zlib');
const { pipeline } = require('node:stream/promises');
const { productionRuntime } = require('./helpers/production-runtime');

function setup(t, p) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'niftispy-gzip-cache-'));
  const source = path.join(dir, 'images'),
    cache = path.join(dir, 'private');
  fs.mkdirSync(source, { mode: 0o700 });
  const proxy = new p.LocalFileProxy();
  p.testConfig.remoteCacheDirectory = cache;
  p.testConfig.remoteCacheBudgetMB = 32;
  t.after(() => {
    proxy.stop();
    delete p.testConfig.remoteCacheDirectory;
    delete p.testConfig.remoteCacheBudgetMB;
    fs.rmSync(dir, { recursive: true, force: true });
  });
  function register(file) {
    const uri = { scheme: 'vscode-remote', fsPath: file, toString: () => 'vscode-remote://ssh-remote+test' + file };
    return proxy.registerFile(uri).split('/').pop();
  }
  return { source, cache, proxy, register };
}

// An odd offset forces split Float64 voxels and a long extension area spans
// several inflate chunks. The second frame is observably different.
function fixture(dir, name = 'volume', bias = 0) {
  const file = path.join(dir, name + '.nii.gz');
  const nx = 103,
    ny = 121,
    nz = 53,
    nt = 2,
    offset = 131075;
  const raw = Buffer.alloc(offset + nx * ny * nz * nt * 8);
  raw.writeInt32BE(540, 0);
  raw.write('n+2\0', 4);
  raw.writeInt16BE(64, 12);
  raw.writeInt16BE(64, 14);
  [4, nx, ny, nz, nt].forEach((n, i) => raw.writeBigInt64BE(BigInt(n), 16 + i * 8));
  raw.writeBigInt64BE(BigInt(offset), 168);
  raw.writeDoubleBE(-0.75, 176);
  raw.writeDoubleBE(3.125, 184);
  for (let i = nx * ny; i < nx * ny * nz * nt; i++)
    raw.writeDoubleBE(bias + (i % 811) / 4 + Math.floor(i / (nx * ny * nz)) * 5000, offset + i * 8);
  fs.writeFileSync(file, gzipSync(raw, { level: 1 }));
  return { file, raw };
}

test('concurrent registrations share the first visible plane and scan, and pin the unpack only while active', async (t) => {
  const p = await productionRuntime();
  const { source, cache, proxy, register } = setup(t, p);
  const { file, raw } = fixture(source);
  const first = register(file),
    second = register(file),
    progress = [],
    released = [];
  proxy.startGzipIndex(first, (pct) => released.push(pct));
  proxy.startGzipIndex(second, (pct) => progress.push(pct));
  const scan = proxy.getEntry(first).gzipScan;
  assert.equal(scan, proxy.getEntry(second).gzipScan);
  let stale = 0;
  proxy.subscribeGzipPreview(first, () => stale++);
  const preview = await proxy.extractPreviewForWebview(second);
  assert.equal(preview.sliceIdx.axial, 1);
  assert.equal(preview.slices.coronal.length, 0);
  assert.equal(scan.isComplete, false);
  proxy.unregisterFile(first);
  const releasedAt = released.length;
  await proxy.whenGzipIndexReady(second);
  assert.equal(proxy.getEntry(second).unpackPath, scan.unpackPath);
  assert.equal(stale, 0);
  assert.equal(released.length, releasedAt);
  assert.equal(progress.at(-1), 100);
  assert.equal(progress.length, new Set(progress).size);
  assert.ok(scan.lod);
  assert.equal(scan.lod.factor, 2);
  assert.equal(scan.lod.header.scl_slope, 1);
  assert.equal(scan.lod.header.nt, 1);
  assert.deepEqual((await scan.ortho).axial, p.extractSingleSlice(raw, scan.header, 'axial', 26));
  const other = path.join(source, 'other.nii.gz');
  fs.copyFileSync(file, other);
  const options = { directory: cache, budgetBytes: raw.length + 1024 };
  assert.equal(await p.unpackGzipToCache(other, options), null, 'LRU must not remove a displayed file');
  assert.ok(fs.existsSync(scan.unpackPath));
  proxy.unregisterFile(second);
  assert.ok(await p.unpackGzipToCache(other, options));
  assert.equal(fs.existsSync(scan.unpackPath), false);
  assert.deepEqual(fs.readdirSync(source).sort(), ['other.nii.gz', 'volume.nii.gz']);
});

test('last panel cancellation removes partial output and an immediate re-open starts a fresh scan', async (t) => {
  const p = await productionRuntime();
  const { source, cache, proxy, register } = setup(t, p);
  const { file } = fixture(source);
  const first = register(file);
  proxy.startGzipIndex(first);
  const cancelled = proxy.getEntry(first).gzipScan;
  await cancelled.z0;
  proxy.unregisterFile(first);
  const next = register(file);
  proxy.startGzipIndex(next);
  const resumed = proxy.getEntry(next).gzipScan;
  assert.notEqual(resumed, cancelled);
  await Promise.all([cancelled.done, resumed.done]);
  assert.equal(cancelled.unpackPath, null);
  assert.ok(resumed.unpackPath);
  assert.equal(
    fs.readdirSync(cache).some((name) => name.includes('.tmp')),
    false,
  );
});

test('warm open restores an axial first frame plus full LOD, and rejects another same-shape preview', async (t) => {
  const p = await productionRuntime();
  const { source, cache } = setup(t, p);
  const a = fixture(source, 'a'),
    b = fixture(source, 'b', 300);
  async function open(file) {
    const scan = p.GzipScanSession.start(file, undefined, undefined, { directory: cache });
    await scan.done;
    assert.equal(scan.failed, false);
    assert.ok(scan.unpackPath);
    return scan;
  }
  const original = await open(a.file);
  const other = await open(b.file);
  const warm = await open(a.file);
  assert.equal((await warm.z0).sagittal.length, 0);
  assert.deepEqual(await warm.ortho, await original.ortho);
  assert.deepEqual(warm.lod, original.lod);
  fs.copyFileSync(other.unpackPath + '.preview', original.unpackPath + '.preview');
  const repair = await open(a.file);
  assert.deepEqual((await repair.z0).axial, (await original.ortho).axial);
  assert.deepEqual(await repair.ortho, await original.ortho);
  assert.deepEqual(repair.lod, original.lod);

  // Legacy previews had a valid checksum but no source identity. Simulate a
  // pre-upgrade cache containing B's preview next to A's unpacked volume.
  const legacy = serialize({
    version: 1,
    preview: await other.ortho,
    lod: await p.extractStridedVolumeFromFile(other.unpackPath, other.header, 8),
  });
  const checksum = createHash('sha256').update(legacy).digest();
  const previewFile = original.unpackPath + '.preview';
  fs.writeFileSync(previewFile, Buffer.concat([checksum, legacy]));
  const migrated = await open(a.file);
  const center = await original.ortho;
  assert.equal((await migrated.z0).axial[0], center.axial[0]);
  assert.deepEqual((await migrated.z0).axial, center.axial);
  assert.deepEqual(await migrated.ortho, center);
  assert.deepEqual(migrated.lod, original.lod);
  const saved = deserialize(fs.readFileSync(previewFile).subarray(32));
  assert.equal(saved.version, 2);
  assert.equal(saved.identity, path.basename(original.unpackPath));
});

test('zero-budget indexed batches gather split rows exactly on both frames and cancel native reads', async (t) => {
  const p = await productionRuntime();
  const { source, cache } = setup(t, p);
  const { file, raw } = fixture(source);
  const scan = p.GzipScanSession.start(file, undefined, undefined, { directory: cache, budgetBytes: 0 });
  const index = await scan.done;
  assert.ok(index);
  assert.equal(scan.unpackPath, null);
  assert.equal(fs.existsSync(cache), false);
  assert.deepEqual(fs.readdirSync(source), ['volume.nii.gz']);
  for (const axis of ['coronal', 'sagittal']) {
    for (const frame of [0, 1]) {
      const planes = await p.extractGzipPlaneBatch(file, scan.header, axis, 7, 5, frame, undefined, index);
      assert.equal(planes.length, 5);
      for (let i = 0; i < planes.length; i++)
        assert.deepEqual(planes[i], p.extractSingleSlice(raw, scan.header, axis, 7 + i, frame));
    }
  }
  const stopped = new AbortController();
  let chunks = 0;
  await assert.rejects(
    p.GzipIndex.scanRange(
      file,
      index,
      0,
      5 * 1024 ** 2,
      () => {
        chunks++;
        stopped.abort();
      },
      stopped.signal,
    ),
    { name: 'AbortError' },
  );
  assert.equal(chunks, 1);
});

test('a source directory cannot become a cache, and explicit indexes use a private managed directory', async (t) => {
  const p = await productionRuntime();
  const { source, cache } = setup(t, p);
  const { file } = fixture(source);
  const scan = p.GzipScanSession.start(file, undefined, undefined, { directory: source });
  const index = await scan.done;
  assert.ok(index);
  assert.equal(scan.unpackPath, null);
  await p.saveCachedIndex(file, index, source);
  assert.deepEqual(fs.readdirSync(source), ['volume.nii.gz']);
  await p.saveCachedIndex(file, index, cache);
  assert.equal(path.dirname(p.getIndexCachePath(file, cache)), cache);
  assert.equal((await p.loadCachedIndex(file, cache)).entries.length, index.entries.length);
  assert.deepEqual(fs.readdirSync(source), ['volume.nii.gz']);
});

test('navigation sampling remains under 3 MiB and takes voxel i * factor along each axis', async (t) => {
  const p = await productionRuntime();
  const { source, cache } = setup(t, p);
  const file = path.join(source, 'navigation.nii.gz');
  const nx = 320,
    ny = 384,
    nz = 385;
  const header = Buffer.alloc(352);
  header.writeInt32LE(348);
  header.write('n+1\0', 344);
  [3, nx, ny, nz].forEach((n, i) => header.writeInt16LE(n, 40 + i * 2));
  header.writeInt16LE(2, 70);
  header.writeInt16LE(8, 72);
  header.writeFloatLE(352, 108);
  header.writeFloatLE(2, 112);
  header.writeFloatLE(-5, 116);
  function* data() {
    yield header;
    for (let z = 0; z < nz; z++) {
      const plane = Buffer.alloc(nx * ny, z & 255);
      plane[12 * nx + 16] = (z + 81) & 255;
      yield plane;
    }
  }
  await pipeline(data(), createGzip({ level: 1 }), fs.createWriteStream(file));
  const scan = p.GzipScanSession.start(file, undefined, undefined, { directory: cache });
  await scan.done;
  const lod = scan.lod;
  assert.deepEqual([lod.factor, lod.outNx, lod.outNy, lod.outNz], [4, 80, 96, 96]);
  assert.ok(lod.volume.byteLength <= 3 * 1024 ** 2);
  assert.equal(lod.volume[(9 * 96 + 3) * 80 + 4], (9 * 4 + 81) * 2 - 5);
  assert.equal(lod.volume[(9 * 96 + 3) * 80 + 5], 9 * 4 * 2 - 5);
});

test('concurrent budgets stay separate, and eviction preserves unrelated hashed NIfTI files', async (t) => {
  const p = await productionRuntime();
  const { source, cache } = setup(t, p);
  const { file, raw } = fixture(source);
  fs.mkdirSync(cache, { mode: 0o700 });
  const unrelated = path.join(cache, 'f'.repeat(64) + '.nii');
  fs.writeFileSync(unrelated, 'independent');
  const tight = { directory: cache, budgetBytes: raw.length + 1024 };
  assert.equal(await p.unpackGzipToCache(file, tight), null);
  assert.equal(fs.readFileSync(unrelated, 'utf8'), 'independent');
  const [large, small] = await Promise.all([
    p.unpackGzipToCache(file, { directory: cache, budgetBytes: raw.length * 2 }),
    p.unpackGzipToCache(file, { directory: cache, budgetBytes: 1 }),
  ]);
  assert.ok(large);
  assert.equal(small, null);
  assert.equal(fs.readFileSync(unrelated, 'utf8'), 'independent');
});

test('same-size replacement and active rewrites invalidate the unpack even with a valid preview', async (t) => {
  const p = await productionRuntime();
  const { source, cache, proxy, register } = setup(t, p);
  const a = fixture(source, 'source-a'),
    b = fixture(source, 'source-b', 300);
  const original = p.GzipScanSession.start(a.file, undefined, undefined, { directory: cache });
  await original.done;
  const file = original.unpackPath;
  const swap = file + '.replacement';
  fs.writeFileSync(swap, b.raw);
  fs.renameSync(swap, file);
  const warm = p.GzipScanSession.start(a.file, undefined, undefined, { directory: cache });
  await warm.done;
  assert.equal(warm.failed, false);
  assert.equal(warm.unpackPath, file);
  assert.deepEqual(await warm.ortho, await original.ortho);
  assert.deepEqual(fs.readFileSync(file), a.raw);
  const id = register(a.file);
  await proxy.whenGzipIndexReady(id);
  const entry = proxy.getEntry(id);
  await proxy.validateEntrySource(entry);
  assert.equal(entry.unpackPath, file);
  const before = fs.statSync(file);
  fs.writeFileSync(file, b.raw);
  fs.utimesSync(file, before.atime, new Date(before.mtimeMs + 1000));
  await proxy.validateEntrySource(entry);
  assert.equal(entry.unpackPath, undefined);
  await proxy.whenGzipIndexReady(id);
  assert.equal(entry.unpackPath, file);
  assert.deepEqual(fs.readFileSync(file), a.raw);
});

test('unstamped legacy unpack is rebuilt once; warm hits touch the manifest only', async (t) => {
  const p = await productionRuntime();
  const { source, cache } = setup(t, p);
  const { file, raw } = fixture(source);
  let decoded = 0;
  const options = {
    directory: cache,
    onChunk: (b) => {
      decoded += b.length;
    },
  };
  const output = await p.unpackGzipToCache(file, options);
  const meta = JSON.parse(fs.readFileSync(output + '.json', 'utf8'));
  fs.writeFileSync(output + '.json', JSON.stringify({ version: 2, identity: meta.identity, bytes: raw.length }));
  assert.equal(await p.unpackGzipToCache(file, options), output);
  assert.equal(decoded, raw.length * 2);
  const stamp = await p.verifiedUnpackStamp(output);
  assert.ok(stamp);
  fs.utimesSync(output + '.json', new Date(0), new Date(0));
  assert.equal(await p.unpackGzipToCache(file, options), output);
  assert.equal(decoded, raw.length * 2);
  assert.equal(await p.verifiedUnpackStamp(output), stamp);
  assert.ok(fs.statSync(output + '.json').mtimeMs > 0);
});
