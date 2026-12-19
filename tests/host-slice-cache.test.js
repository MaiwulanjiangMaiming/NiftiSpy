const test = require('node:test');
const assert = require('node:assert/strict');
const { sourceRuntime } = require('./helpers/source-runtime');

const codec = sourceRuntime('webview/viewer/hostSlices.ts', [
  'HostSliceCache',
  'hostSliceKey',
  'planHostPrefetch',
]);

function plane(value = 1, length = 2) {
  return { data: new Float32Array(length).fill(value), width: length, height: 1, factor: 1 };
}

test('hostSliceKey separates entry, axis, index, factor and timepoint', () => {
  const base = { entryId: 'e1', axis: 'axial', index: 3, factor: 1, timeIdx: 0 };
  const key = codec.hostSliceKey(base);
  assert.match(key, /^e1\|axial\|3\|f1\|t0$/);
  const variants = [
    { ...base, entryId: 'e2' },
    { ...base, axis: 'coronal' },
    { ...base, index: 4 },
    { ...base, factor: 2 },
    { ...base, timeIdx: 1 },
  ].map(codec.hostSliceKey);
  assert.equal(new Set([key, ...variants]).size, 6);
});

test('HostSliceCache evicts by LRU and rejects a plane larger than its byte budget', () => {
  const cache = new codec.HostSliceCache(80, 4); // two 32-byte planes fit
  cache.set('a', plane(1, 8));
  cache.set('b', plane(2, 8));
  assert.equal(cache.size, 2);
  assert.equal(cache.get('a').data[0], 1);
  assert.equal(cache.has('a'), true);
  assert.equal(cache.has('missing'), false);
  cache.set('c', plane(3, 8)); // bytes: 96 > 80, evicts b (a was touched)
  assert.equal(cache.get('b'), null);
  assert.ok(cache.get('a'));
  assert.ok(cache.get('c'));
  assert.equal(cache.byteLength, 64);

  const huge = { data: new Float32Array(100), width: 10, height: 10, factor: 1 };
  assert.equal(cache.set('huge', huge), false);
  assert.equal(cache.get('huge'), null);
});

test('HostSliceCache also enforces its entry cap', () => {
  const cache = new codec.HostSliceCache(1024, 2);
  cache.set('a', plane(1));
  cache.set('b', plane(2));
  cache.set('c', plane(3));
  assert.equal(cache.size, 2);
  assert.equal(cache.get('a'), null);
  assert.ok(cache.get('b'));
  assert.ok(cache.get('c'));
});

test('planHostPrefetch walks only in the scroll direction and skips cached planes', () => {
  const plan = codec.planHostPrefetch({
    index: 10,
    direction: 1,
    maxIndex: 20,
    maxCount: 3,
    planeBytes: 100,
    byteBudget: 1000,
    isCached: (i) => i === 11,
    isInflight: (i) => i === 12,
  });
  assert.deepEqual(Array.from(plan), [13, 14, 15]);

  const backwards = codec.planHostPrefetch({
    index: 10,
    direction: -1,
    maxIndex: 20,
    maxCount: 3,
    planeBytes: 100,
    byteBudget: 1000,
    isCached: () => false,
    isInflight: () => false,
  });
  assert.deepEqual(Array.from(backwards), [9, 8, 7]);
});

test('planHostPrefetch stops at the volume edge and always allows one plane on a slow link', () => {
  const edge = codec.planHostPrefetch({
    index: 19,
    direction: 1,
    maxIndex: 20,
    maxCount: 4,
    planeBytes: 100,
    byteBudget: 10_000,
    isCached: () => false,
    isInflight: () => false,
  });
  assert.deepEqual(Array.from(edge), [20]);

  const slow = codec.planHostPrefetch({
    index: 10,
    direction: 1,
    maxIndex: 20,
    maxCount: 4,
    planeBytes: 100,
    byteBudget: 10,
    isCached: () => false,
    isInflight: () => false,
  });
  assert.deepEqual(Array.from(slow), [11], 'one plane must still prefetch when a full plane exceeds the budget');
});

test('planHostPrefetch returns nothing for invalid directions or empty windows', () => {
  const base = {
    index: 10,
    direction: 1,
    maxIndex: 20,
    maxCount: 3,
    planeBytes: 100,
    byteBudget: 1000,
    isCached: () => false,
    isInflight: () => false,
  };
  assert.deepEqual(Array.from(codec.planHostPrefetch({ ...base, maxCount: 0 })), []);
  assert.deepEqual(Array.from(codec.planHostPrefetch({ ...base, direction: 0 })), []);
  assert.deepEqual(Array.from(codec.planHostPrefetch({ ...base, index: 20 })), []);
  assert.deepEqual(Array.from(codec.planHostPrefetch({ ...base, index: -1, direction: -1 })), []);
});
