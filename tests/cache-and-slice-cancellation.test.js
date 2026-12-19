const test = require('node:test');
const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const vm = require('node:vm');
const { sourceRuntime } = require('./helpers/source-runtime');

test('eviction terminates when only active volumes remain over budget', () => {
  const ctx = sourceRuntime('src/VolumeCache.ts', ['VolumeCache']);
  const cache = new ctx.VolumeCache(3, 8);
  ctx.cache = cache;
  for (const key of ['a', 'idle', 'b']) cache.set(key, { voxelData: new Uint8Array(2) });
  cache.setActive('a', 'panel-a');
  cache.setActive('b', 'panel-b');

  // A test-runner timeout cannot interrupt a synchronous eviction loop.
  vm.runInContext("cache.set('b', { voxelData: new Uint8Array(8) })", ctx, { timeout: 500 });
  assert.equal(cache.get('idle'), undefined);
  assert.equal(cache.getCacheInfo().entries, 2);
  assert.equal(cache.totalByteSize(), 10);
  cache.setActive('a', null);
  cache.evictIfNeeded();
  assert.equal(cache.totalByteSize(), 8);
  assert.ok(cache.get('b'));
});

function indexedRequest(extract, load) {
  const res = new EventEmitter();
  const writes = [];
  res.writeHead = (status) => writes.push(status);
  res.end = () => writes.push('end');
  const { isAbortError, errorMessage } = sourceRuntime('src/errors.ts', ['isAbortError', 'errorMessage']);
  const { handleSlice } = sourceRuntime('src/proxy/slice.ts', ['handleSlice'], {
    isAbortError,
    errorMessage,
    extractSliceFromGzipIndex: extract,
  });
  const entry = { uri: { scheme: 'file' }, id: '1', headerCache: {}, gzipIndex: {} };
  const host = {
    headerPath: () => 'test.nii.gz',
    dataPath: () => 'test.nii.gz',
    ensureGzipScan: () => null,
    loadFileData: load,
  };
  return { res, writes, done: handleSlice(entry, 'coronal', 0, res, {}, host) };
}

test('cancelling a gzip index read does not start a full-volume load', async () => {
  let loads = 0;
  const { res, writes, done } = indexedRequest(
    async (_file, _index, _header, _axis, _idx, _time, signal) => {
      await Promise.resolve();
      signal.throwIfAborted();
    },
    async () => {
      loads++;
      return { header: null };
    },
  );
  res.emit('close');
  await done;
  assert.equal(loads, 0);
  assert.deepEqual(writes, []);
});

test('a real index error permits shared fallback and a closed reader gets no reply', async () => {
  let readSignal, loadSignal;
  const { res, writes, done } = indexedRequest(
    async (_file, _index, _header, _axis, _idx, _time, signal) => {
      readSignal = signal;
      throw new Error('bad checkpoint');
    },
    async (_entry, signal) => {
      loadSignal = signal;
      res.emit('close');
      return { header: null };
    },
  );
  await done;
  assert.equal(loadSignal, readSignal);
  assert.ok(readSignal.aborted);
  assert.deepEqual(writes, []);
});
