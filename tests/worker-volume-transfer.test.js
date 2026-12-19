const test = require('node:test');
const assert = require('node:assert/strict');
const { gzipSync } = require('node:zlib');
const path = require('node:path');
const esbuild = require('esbuild');

const built = esbuild.buildSync({
  stdin: {
    contents: `
      export { TransferEngine } from './webview/worker/transfer';
      export { VolumeStream } from './webview/worker/decompress';
      export { fetchRangeBytesWithRetry, setVolumeFetchPriority } from './webview/worker/net';
    `,
    resolveDir: path.resolve(__dirname, '..'),
    loader: 'ts',
  },
  bundle: true,
  platform: 'node',
  write: false,
});
const worker = {};
new Function('module', 'require', built.outputFiles[0].text)(worker, require);
const { TransferEngine, VolumeStream, fetchRangeBytesWithRetry, setVolumeFetchPriority } = worker.exports;

function fixture({ v2 = false, le = true, nx = 3, ny = 2, nz = 3, nt = 2 } = {}) {
  const offset = v2 ? 576 : 384;
  const expected = Float64Array.from({ length: nx * ny * nz * nt }, (_, i) => i / 8);
  expected[0] = 16777217.75;
  // The production range sampler visits the first voxel of each frame.
  expected[nx * ny * nz] = -16777217.125;
  expected[expected.length - 1] = -16777217.125;
  const raw = new Uint8Array(offset + expected.byteLength + 31);
  const dv = new DataView(raw.buffer);
  dv.setInt32(0, v2 ? 540 : 348, le);
  raw.set(new TextEncoder().encode(v2 ? 'n+2\0' : 'n+1\0'), v2 ? 4 : 344);
  for (const [i, v] of [4, nx, ny, nz, nt].entries()) {
    if (v2) dv.setBigInt64(16 + i * 8, BigInt(v), le);
    else dv.setInt16(40 + i * 2, v, le);
  }
  dv.setInt16(v2 ? 12 : 70, 64, le);
  dv.setInt16(v2 ? 14 : 72, 64, le);
  if (v2) {
    dv.setBigInt64(168, BigInt(offset), le);
    dv.setFloat64(176, -2, le);
    dv.setFloat64(184, 3, le);
  } else {
    dv.setFloat32(108, offset, le);
    dv.setFloat32(112, -2, le);
    dv.setFloat32(116, 3, le);
  }
  raw.fill(255, v2 ? 544 : 352, offset);
  for (let i = 0; i < expected.length; i++) dv.setFloat64(offset + i * 8, expected[i], le);
  raw.fill(255, offset + expected.byteLength);
  return { expected, raw, offset, gz: new Uint8Array(gzipSync(raw)) };
}

function setup(
  t,
  fetch = () => {
    throw new Error('Unexpected network request');
  },
) {
  const controllers = new Map(),
    previews = new Set(),
    parsed = new Map(),
    messages = [];
  const original = { self: globalThis.self, fetch: globalThis.fetch };
  globalThis.fetch = fetch;
  globalThis.self = {
    postMessage(message, transfer = []) {
      if (message.type === 'volume') {
        assert.equal(transfer.length, 1);
        assert.equal(transfer[0], message.voxelData.buffer);
      }
      messages.push(structuredClone(message, { transfer }));
    },
  };
  t.after(() => Object.assign(globalThis, original));
  const engine = new TransferEngine({
    getHeadCache: () => new Map(),
    getVolumeControllers: () => controllers,
    getEarlyPreviewSent: () => previews,
    getHostParsedHeaders: () => parsed,
    cancelVolumeLoad: (id) => controllers.get(id)?.abort(),
    tryFetchPreviewVolume: async () => false,
  });
  return { engine, controllers, previews, parsed, messages };
}

function verify(messages, sample) {
  const volumes = messages.filter((m) => m.type === 'volume');
  assert.equal(volumes.length, 1);
  const { voxelData, header, globalMin, globalMax } = volumes[0];
  assert.ok(voxelData instanceof Float64Array);
  assert.deepEqual(voxelData, sample.expected);
  assert.equal(voxelData.byteOffset, 0);
  assert.equal(voxelData.buffer.byteLength, sample.expected.byteLength);
  assert.equal(header.voxOffset, sample.offset);
  assert.equal(header.nt, 2);
  assert.equal(globalMin, sample.expected[0] * -2 + 3);
  assert.equal(globalMax, sample.expected.at(-1) * -2 + 3);
  const previews = messages.filter((m) => m.type === 'preview');
  assert.equal(previews.length, 1);
  assert.equal(previews[0].slices.axial[1], sample.expected[1] * -2 + 3);
  const progress = messages.filter((m) => m.type === 'progress').map((m) => m.value);
  assert.deepEqual(
    progress,
    [...progress].sort((a, b) => a - b),
  );
  assert.equal(progress.at(-1), 1);
}

for (const v2 of [false, true]) {
  test(`worker NIfTI-${v2 ? 2 : 1}: single-byte stream chunks skip extensions and padding`, () => {
    const sample = fixture({ v2, le: !v2 });
    let previews = 0;
    const input = new VolumeStream(true, () => previews++);
    for (const byte of sample.raw) input.push(Uint8Array.of(byte));
    const { header, data, offset } = input.finish();
    assert.equal(header.version, v2 ? 2 : 1);
    assert.equal(offset, 0);
    assert.equal(previews, 1);
    assert.deepEqual(data, sample.raw.subarray(sample.offset, sample.offset + sample.expected.byteLength));
  });
}

for (const fallback of [false, true]) {
  test(`worker gzip fromData: ${fallback ? 'fflate' : 'native'} preserves 4D Float64 at exact transfer size`, async (t) => {
    const { engine, messages, controllers, previews } = setup(t);
    const sample = fixture({ v2: true, le: !fallback });
    if (fallback) {
      const native = globalThis.DecompressionStream;
      globalThis.DecompressionStream = undefined;
      t.after(() => {
        globalThis.DecompressionStream = native;
      });
    }
    await engine.handleLoadVolumeFromData(7, { rawData: sample.gz.buffer, isGzip: true });
    verify(messages, sample);
    assert.equal(controllers.size, 0);
    assert.equal(previews.size, 0);
  });
}

test('worker non-range gzip throttles progress and transfers one exact buffer', async (t) => {
  const sample = fixture({ nx: 64, ny: 64, nz: 32 });
  const { engine, messages } = setup(t, async () => new Response(sample.gz));
  await engine.handleLoadVolume(1, 'http://localhost/file/1', true);
  verify(messages, sample);
  assert.ok(messages.filter((m) => m.type === 'progress').length < 64);
});

test('worker out-of-order gzip ranges retain every voxel and request each range once', async (t) => {
  const sample = fixture({ nx: 32, ny: 32, nz: 8 });
  const probeSize = 40,
    chunkSize = 256,
    received = new Set();
  const { engine, messages } = setup(t, async (_, init) => {
    const [, start, end] = init.headers
      .get('Range')
      .match(/bytes=(\d+)-(\d+)/)
      .map(Number);
    assert.ok(!received.has(start), 'range was already downloaded');
    received.add(start);
    if (start === probeSize) await new Promise((r) => setTimeout(r, 20));
    return new Response(sample.gz.slice(start, end + 1), {
      status: 206,
      headers: {
        'Content-Range': `bytes ${start}-${end}/${sample.gz.length}`,
      },
    });
  });
  const signal = new AbortController().signal;
  const volume = await engine.parallelGzipDownload(
    'http://localhost/file/1',
    1,
    signal,
    sample.gz.length,
    sample.gz.slice(0, probeSize),
    chunkSize,
    2,
    1000,
  );
  engine.processRawVolume(volume, 1, signal);
  assert.equal(received.size, Math.ceil((sample.gz.length - probeSize) / chunkSize));
  verify(messages, sample);
});

test('worker cancellation interrupts an idle range body after headers and clears preview state', async (t) => {
  let cancelled = false,
    ready;
  const started = new Promise((r) => {
    ready = r;
  });
  const { engine, messages, controllers, previews } = setup(
    t,
    async () =>
      new Response(
        new ReadableStream({
          pull() {
            ready();
          },
          cancel() {
            cancelled = true;
          },
        }),
        { status: 206, headers: { 'Content-Range': 'bytes 0-262143/33554432' } },
      ),
  );
  const loading = engine.handleLoadVolume(3, 'http://localhost/file/3', true);
  await started;
  await new Promise((resolve) => setImmediate(resolve));
  controllers.get(3).abort();
  await assert.rejects(loading, { name: 'AbortError' });
  assert.ok(cancelled);
  assert.equal(controllers.size, 0);
  assert.equal(previews.size, 0);
  assert.ok(messages.every((m) => m.type !== 'volume'));
});

test('worker rejects a valid gzip stream missing the final 4D voxel', async (t) => {
  const { engine, messages } = setup(t);
  const { raw, offset, expected } = fixture();
  const short = new Uint8Array(gzipSync(raw.subarray(0, offset + expected.byteLength - 1)));
  await assert.rejects(engine.handleLoadVolumeFromData(2, { rawData: short.buffer, isGzip: true }), /truncated voxel/i);
  assert.ok(messages.every((m) => m.type !== 'volume'));
});

test('worker preserves proxy scheduling priority and rejects a shifted or short response', async (t) => {
  setVolumeFetchPriority('user');
  t.after(() => setVolumeFetchPriority('background'));
  const url = 'http://127.0.0.1:42/file/2';
  let range = 'bytes 2-3/10';
  setup(t, async (_, init) => {
    assert.equal(init.headers.get('X-NiftiSpy-Priority'), 'user');
    return new Response(Uint8Array.of(1), { status: 206, headers: { 'Content-Range': range } });
  });
  await assert.rejects(fetchRangeBytesWithRetry(url, 0, 1, 1000, undefined, 1), /range response/);
  range = 'bytes 0-1/10';
  await assert.rejects(fetchRangeBytesWithRetry(url, 0, 1, 1000, undefined, 1), /length mismatch/);
});

test('worker parallel uncompressed ranges copy only voxels with no header or trailing bytes', async (t) => {
  const sample = fixture({ nx: 64, ny: 64, nz: 8 });
  const { engine, messages } = setup(t, async (_, init) => {
    const [, start, stop] = init.headers
      .get('Range')
      .match(/bytes=(\d+)-(\d+)/)
      .map(Number);
    const end = Math.min(stop, sample.raw.length - 1);
    assert.equal(init.headers.has('X-NiftiSpy-Priority'), false, 'direct endpoints need no special headers');
    return new Response(sample.raw.slice(start, end + 1), {
      status: 206,
      headers: {
        'Content-Range': `bytes ${start}-${end}/${sample.raw.length}`,
      },
    });
  });
  await engine.handleLoadVolume(12, 'https://example.invalid/file/1', false);
  verify(messages, sample);
});

test('worker streams a host-parsed volume with unaligned prefix and no NIfTI signature', async (t) => {
  const sample = fixture();
  const prefix = 7;
  const header = {
    nx: 3,
    ny: 2,
    nz: 3,
    nt: 2,
    voxOffset: prefix,
    bytesPerVoxel: 8,
    datatype: 64,
    littleEndian: true,
    scl_slope: -2,
    scl_inter: 3,
  };
  const bytes = new Uint8Array(prefix + sample.expected.byteLength);
  bytes.set(new Uint8Array(sample.expected.buffer), prefix);
  const { engine, messages, parsed } = setup(t, async () => new Response(bytes));
  await engine.handleLoadVolume(15, 'http://localhost/file/15', false, undefined, 0, 0, header);
  verify(messages, { ...sample, offset: prefix });
  assert.equal(parsed.size, 0);
});

test('native gzip must reach a valid trailer before publishing a complete volume', async (t) => {
  const { engine, messages } = setup(t);
  const { gz } = fixture();
  gz[gz.length - 8] ^= 0xff;
  await assert.rejects(engine.handleLoadVolumeFromData(16, { rawData: gz.buffer, isGzip: true }));
  assert.ok(messages.every((m) => m.type !== 'volume'));
});

test('worker signals bytes still arriving before a long range completes without flooding progress', async (t) => {
  const { engine, messages } = setup(
    t,
    async () =>
      new Response(
        new ReadableStream({
          pull(controller) {
            clock += 500;
            controller.enqueue(Uint8Array.of(42));
            if (clock === 20000) controller.close();
          },
        }),
        { status: 206 },
      ),
  );
  const original = globalThis.performance;
  let clock = 0;
  globalThis.performance = { now: () => clock };
  t.after(() => {
    globalThis.performance = original;
  });
  const { signal } = new AbortController();
  engine.reportProgress(12, signal, 0.37, 'decompressing', true);
  await engine.readRange('http://localhost/file/1', 0, 39, 5000, signal, 12);
  assert.ok(messages.length >= 9 && messages.length <= 11);
  assert.ok(messages.every((m) => m.type === 'progress' && m.value === 0.37));
});
