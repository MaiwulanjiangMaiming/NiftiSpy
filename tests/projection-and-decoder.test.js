const test = require('node:test');
const assert = require('node:assert/strict');
const { gzipSync } = require('node:zlib');
const { computeMIP, MipProjection, MipRunner, rotAxisAngle, cooperativeProjection, RelayDecoder, RelaySession } =
  require('./helpers/viewer-runtime')();
const identity = [1, 0, 0, 0, 1, 0, 0, 0, 1];

function view(nx, ny, nz, overrides = {}) {
  return {
    volumeData: Float64Array.from({ length: nx * ny * nz }, (_, i) => Math.sin(i * 1.75) * 100),
    header: { nx, ny, nz, dx: 1, dy: 1, dz: 1 },
    dataSlope: 1,
    dataInter: 0,
    globalMin: -1000,
    ...overrides,
  };
}
test('MIP includes near and far ends, supports reversed rays and negative slopes', () => {
  const image = view(3, 2, 4);
  image.volumeData.fill(-7);
  image.volumeData.set([5, 0, -4], 0);
  image.volumeData.set([3, 6, -5], 18);
  image.volumeData[11] = 8;
  image.volumeData[15] = 7;
  image.volumeData[4] = NaN;
  const max = computeMIP(identity, false, image);
  assert.deepEqual(max, { w: 3, h: 2, data: Float32Array.of(5, 6, -4, 7, -7, 8) });
  assert.deepEqual([...computeMIP(rotAxisAngle(0, 1, 0, Math.PI), false, image).data], [-4, 6, 5, 8, -7, 7]);
  assert.deepEqual(
    [...computeMIP(rotAxisAngle(0, 1, 0, Math.PI / 2), false, image).data],
    [5, -7, -7, 6, -7, 8, 7, -7],
  );
  assert.deepEqual(
    [...computeMIP(identity, false, { ...image, dataSlope: -3, dataInter: 5 }).data],
    [26, 26, 26, 26, 26, 26],
  );
});

test('singleton dimensions, nonfinite background, anisotropy and output limits', () => {
  const tiny = view(1, 1, 1);
  tiny.volumeData[0] = NaN;
  for (const rotation of [identity, rotAxisAngle(1, 0, 0, Math.PI / 2)]) {
    assert.deepEqual([...computeMIP(rotation, false, tiny).data], [-1000]);
    assert.deepEqual([...computeMIP(rotation, true, tiny).data], [-1000]);
  }
  const image = view(2, 1, 3);
  image.header.dx = 2;
  image.header.dy = 3;
  image.volumeData.set([3, 0, 2, 1, 0, 2]);
  assert.deepEqual(computeMIP(identity, false, image), {
    w: 4,
    h: 3,
    data: Float32Array.from([3, 3, 2, 2, 3, 3, 2, 2, 3, 3, 2, 2]),
  });
  const big = view(513, 1, 1);
  assert.equal(computeMIP(identity, false, big).w, 448);
  assert.equal(computeMIP(identity, true, big).w, 144);
});

test('slab projection and yielding fallback agree with complete rays at arbitrary rotations', async () => {
  const image = view(12, 11, 13, { dataSlope: -1.375, dataInter: 0.125 });
  Object.assign(image.header, { dx: 0.78, dy: 1.49, dz: 2.1 });
  for (const rotation of [identity, ...[0.13, 0.78, Math.PI / 2, 2.764, -1.65].map((a) => rotAxisAngle(1, -3, 2, a))]) {
    for (const drag of [false, true]) {
      const expected = computeMIP(rotation, drag, image);
      const projection = new MipProjection(rotation, drag, image);
      const pixels = projection.result.data.length;
      projection.prepare(0, pixels);
      for (let z = 0; z < 13; z += 3)
        projection.accumulate(image.volumeData.subarray(z * 132, (z + 3) * 132), z, 0, pixels);
      assert.deepEqual(projection.finish(), expected);
      assert.deepEqual(await cooperativeProjection(rotation, drag, image, new AbortController().signal), expected);
    }
  }
});

test('projection replaces obsolete work, joins identical requests, caches only completed full views', async () => {
  const runner = new MipRunner(async () => {
    throw Error('No worker');
  });
  const v = view(64, 66, 65);
  const obsolete = runner.run('first', identity, false, v);
  const active = runner.run('second', identity, false, v);
  assert.equal(active, runner.run('second', identity, false, v));
  assert.equal(await obsolete, null);
  const result = await active;
  assert.deepEqual(result, computeMIP(identity, false, v));
  const preview = await runner.run('preview', identity, true, v);
  assert.notEqual(preview, await runner.run('preview', identity, true, v));
  assert.equal(result, await runner.run('second', identity, false, v));
  const cancelled = runner.run('third', identity, false, v);
  runner.cancel();
  assert.equal(await cancelled, null);
});

test('settled axial MIP includes isolated voxels skipped by centre-only sampling on downscale', async () => {
  for (const [nx, ny] of [
    [512, 512],
    [1025, 1024],
  ]) {
    const nz = 2;
    const area = nx * ny;
    const raw = new Int16Array(area * nz);
    const image = {
      header: { nx, ny, nz, dx: 1, dy: 1, dz: 1 },
      dataSlope: -2,
      dataInter: 8,
      globalMin: -10,
      volumeData: raw,
    };
    raw[3] = -21;
    raw[area + 3 * nx] = -13;
    raw[area * nz - 1] = -25;
    const actual = computeMIP(identity, false, image);
    const { w, h } = actual;
    const expected = new Float32Array(w * h).fill(-Infinity);
    for (let i = 0; i < area; i++) {
      const x = Math.floor((((i % nx) + 0.5) * w) / nx);
      const y = Math.floor(((Math.floor(i / nx) + 0.5) * h) / ny);
      const p = y * w + x;
      expected[p] = Math.max(expected[p], 8 - 2 * raw[i], 8 - 2 * raw[i + area]);
    }
    assert.deepEqual(actual.data, expected);
    assert.deepEqual(
      (await cooperativeProjection(identity, false, image, new AbortController().signal)).data,
      expected,
    );
    const split = new MipProjection(identity, false, image);
    for (let z = 0; z < nz; z++) split.accumulate(raw.subarray(z * area, (z + 1) * area), z, 0, w * h);
    assert.deepEqual(split.finish().data, expected);
  }
});

test('invalid voxels cannot hide a finite maximum in the same MIP ray', () => {
  const image = view(2, 1, 3);
  image.volumeData.set([Infinity, -Infinity, 4, Infinity, NaN, NaN]);
  assert.deepEqual([...computeMIP(identity, false, image).data], [4, image.globalMin]);
  assert.deepEqual([...computeMIP(rotAxisAngle(0, 1, 0, Math.PI), false, image).data], [image.globalMin, 4]);
  image.header.dx = 2;
  assert.deepEqual([...computeMIP(identity, false, image).data], [4, 4, image.globalMin, image.globalMin]);
});

test('MIP cache survives switching images and timepoints and evicts the least recently used view', async () => {
  const runner = new MipRunner(async () => {
    throw new Error('No worker');
  });
  const first = view(16, 14, 7);
  const second = view(16, 14, 7);
  second.volumeData.fill(204);
  const a = await runner.run('scan-a:0', identity, false, first);
  runner.cancel();
  const b = await runner.run('scan-b:0', identity, false, second);
  assert.equal(b.data[0], 204);
  assert.notEqual(a.data[0], b.data[0]);
  const pending = runner.run('pending', identity, false, second);
  assert.equal(await runner.run('scan-a:0', identity, false, first), a);
  assert.equal(await pending, null);
  for (let i = 1; i < 8; i++) await runner.run('scan-a:' + i, identity, false, first);
  assert.equal(await runner.run('scan-a:0', identity, false, first), a);
  assert.notEqual(await runner.run('scan-b:0', identity, false, second), b);
});

function volume({ little = true, offset = 352, second = false, size = 8, padding = 3 } = {}) {
  const bytes = new Uint8Array(offset + size * size * 4 * 2 * 2 + padding);
  const v = new DataView(bytes.buffer);
  v.setInt32(0, second ? 540 : 348, little);
  bytes.set([110, 43, second ? 50 : 49, 0], second ? 4 : 344);
  for (const [i, n] of [4, size, size, 4, 2].entries()) {
    if (second) v.setBigInt64(16 + i * 8, BigInt(n), little);
    else v.setInt16(40 + i * 2, n, little);
  }
  v.setInt16(second ? 12 : 70, 4, little);
  v.setInt16(second ? 14 : 72, 16, little);
  if (second) {
    v.setBigInt64(168, BigInt(offset), little);
    v.setFloat64(176, -1.5, little);
    v.setFloat64(184, 7, little);
  } else {
    v.setFloat32(108, offset, little);
    v.setFloat32(112, -1.5, little);
    v.setFloat32(116, 7, little);
  }
  const expected = Int16Array.from({ length: size * size * 4 * 2 }, (_, i) => i - 256);
  for (const [i, n] of expected.entries()) v.setInt16(offset + i * 2, n, little);
  return { bytes, expected };
}
function split(bytes, gzip) {
  const ends = [1, 7, 113, 345, 348, 351, 352, 353, 392, 451, 535, 540, 543, 544, 719, 889].filter(
    (n) => n < bytes.length,
  );
  ends.push(bytes.length);
  return ends.map((end, index) => ({
    loadId: 'qa',
    fileSize: bytes.length,
    total: ends.length,
    validationToken: 'v1',
    isGzip: gzip,
    index,
    chunk: Uint8Array.from(bytes.subarray(index ? ends[index - 1] : 0, end)).buffer,
  }));
}
function receive(parts, session = false) {
  return new Promise((resolve) => {
    const events = [];
    const emit = (e) => {
      events.push(e);
      if (e.type !== 'relayPreview') resolve(events);
    };
    const decoder = session ? new RelaySession('worker-url', true, emit) : new RelayDecoder(emit, true);
    for (const part of parts) decoder.push(part);
  });
}
for (const gzip of [false, true])
  for (const little of [false, true])
    for (const second of [false, true]) {
      test(
        'relay ' +
          (gzip ? 'gzip' : 'raw') +
          ' ' +
          (little ? 'LE' : 'BE') +
          ' NIfTI-' +
          (second ? 2 : 1) +
          ' accepts unordered split headers and unaligned 4D payloads',
        async () => {
          const { bytes, expected } = volume({ little, second, offset: second ? 65539 : 357 });
          const parts = split(gzip ? gzipSync(bytes) : bytes, gzip);
          const events = await receive([parts[1], ...parts.slice().reverse()]);
          assert.deepEqual(
            events.map((e) => e.type),
            ['relayPreview', 'relayComplete'],
          );
          assert.deepEqual(
            events[0].axial,
            Float32Array.from(expected.subarray(0, 64), (v) => -1.5 * v + 7),
          );
          const final = events[1];
          assert.equal(final.header.version, second ? 2 : 1);
          assert.equal(final.header.littleEndian, little);
          assert.deepEqual(final.values, expected);
          assert.equal(final.values.buffer.byteLength, expected.byteLength);
          assert.equal(final.min, 7 - 1.5 * 255);
          assert.equal(final.max, 7 + 1.5 * 256);
        },
      );
    }

test('a whole image below 544 bytes and data ending exactly on a header boundary decode correctly', async () => {
  for (const size of [1, 2, 3]) {
    const { bytes, expected } = volume({ size, padding: 0 });
    const events = await receive(split(bytes, false));
    assert.deepEqual(events.at(-1).values, expected);
  }
});

test('a damaged trailer, incomplete payload or changing source never publishes a full volume', async () => {
  const { bytes } = volume({ padding: 0 });
  const bad = gzipSync(bytes);
  bad[bad.length - 8] ^= 5;
  const short = bytes.subarray(0, bytes.length - 1);
  const changed = split(bytes, false);
  changed[1].validationToken = 'v2';
  for (const parts of [
    split(bad, true),
    split(short, false),
    split(gzipSync(short), true),
    changed,
    split(new Uint8Array(544), false),
  ]) {
    const events = await receive(parts);
    assert.equal(events.at(-1).type, 'relayError');
    assert.ok(events.at(-1).error.length);
    assert.ok(!events.some((e) => e.type === 'relayComplete'));
  }
});

test('cancelled decoder ignores queued output, old chunks and late worker callbacks', async () => {
  const events = [];
  const parts = split(volume().bytes, false);
  const decoder = new RelayDecoder((e) => events.push(e), true);
  decoder.push(parts[0]);
  decoder.abort(new Error('Cancelled'));
  for (const p of parts) decoder.push(p);
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(events, []);
});

test('worker startup failure replays queued bytes exactly once and shuts down', async () => {
  const prior = global.Worker;
  let stopped = 0;
  try {
    global.Worker = class {
      postMessage() {
        queueMicrotask(() => this.onerror());
      }
      terminate() {
        stopped++;
      }
    };
    const { bytes, expected } = volume();
    const parts = split(bytes, false);
    const first = { ...parts[0], index: 0, total: 1, chunk: bytes.buffer };
    const events = await receive([first], true);
    assert.equal(stopped, 1);
    assert.deepEqual(
      events.map((e) => e.type),
      ['relayPreview', 'relayComplete'],
    );
    assert.deepEqual(events[1].values, expected);
    assert.equal(first.chunk.byteLength, bytes.length);
  } finally {
    if (prior === undefined) delete global.Worker;
    else global.Worker = prior;
  }
});
