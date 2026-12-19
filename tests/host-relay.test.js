const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const zlib = require('node:zlib');
const Module = require('node:module');
const esbuild = require('esbuild');
const { productionRuntime } = require('./helpers/production-runtime');

let viewerCodec;
async function loadViewerCodec() {
  return (viewerCodec ||= (async () => {
    const root = path.join(__dirname, '..');
    const built = await esbuild.build({
      stdin: { contents: `export * from './webview/viewer/hostSlices';`, resolveDir: root, loader: 'ts' },
      bundle: true,
      platform: 'node',
      format: 'cjs',
      write: false,
    });
    const filename = path.join(root, 'dist/host-relay-codec.node.cjs');
    const mod = new Module(filename, module);
    mod.filename = filename;
    mod.paths = Module._nodeModulePaths(path.dirname(filename));
    mod._compile(built.outputFiles[0].text, filename);
    return mod.exports;
  })());
}

/**
 * 64×64×8 int16 volume: mostly background with a small sphere of signal. The
 * large zero region makes gzip effective, matching a real MRI/mask plane.
 */
function fixture() {
  const nx = 64,
    ny = 64,
    nz = 8;
  const raw = Buffer.alloc(352 + nx * ny * nz * 2);
  raw.writeInt32LE(348, 0);
  raw.writeInt16LE(3, 40);
  [nx, ny, nz, 1].forEach((v, i) => raw.writeInt16LE(v, 42 + 2 * i));
  raw.writeInt16LE(4, 70); // int16
  raw.writeInt16LE(16, 72);
  [1, 1, 1, 1].forEach((v, i) => raw.writeFloatLE(v, 76 + i * 4));
  raw.writeFloatLE(352, 108); // vox_offset
  raw.writeFloatLE(2, 112); // scl_slope
  raw.writeFloatLE(10, 116); // scl_inter
  raw.write('n+1\0', 344);
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const dx = x - nx / 2,
          dy = y - ny / 2,
          dz = z - nz / 2;
        const value = dx * dx + dy * dy + dz * dz < 100 ? 100 + x + y * 2 + z * 3 : 0;
        raw.writeInt16LE(value, 352 + 2 * ((z * ny + y) * nx + x));
      }
    }
  }
  return { raw, nx, ny, nz };
}

async function setup(t) {
  const p = await productionRuntime();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'niftispy-relay-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const file = path.join(dir, 'relay.nii');
  const { raw, nx, ny, nz } = fixture();
  fs.writeFileSync(file, raw);
  const proxy = new p.LocalFileProxy();
  t.after(() => proxy.stop());
  await proxy.start();
  const url = proxy.registerFile({ scheme: 'file', fsPath: file, toString: () => `file://${file}` });
  return { p, proxy, sliceBase: url.replace('/file/', '/slice/'), raw, header: p.parseNiiHeaderQuick(raw), nx, ny, nz };
}

test('transport v2 relays a native int16 plane and gzips it for the tunnel', async t => {
  const { p, sliceBase, raw, header, nx, ny } = await setup(t);
  const result = await p.fetchHostSlice(`${sliceBase}/axial/4?t=0&factor=1`, { acceptGzip: true });
  assert.equal(result.status, 200);
  assert.equal(result.width, nx);
  assert.equal(result.height, ny);
  assert.equal(result.factor, 1);
  assert.equal(result.format, 'raw');
  assert.equal(result.dtype, 4);
  assert.equal(result.slope, 2);
  assert.equal(result.inter, 10);
  assert.equal(result.expectedBytes, nx * ny * 2);
  assert.equal(result.gzip, true, 'the proxy should gzip a compressible int16 plane');
  assert.ok(result.encodedBytes < result.expectedBytes, 'compressed plane must be smaller');

  const inflated = zlib.gunzipSync(result.data);
  assert.equal(inflated.byteLength, result.expectedBytes);
  const native = new Int16Array(inflated.buffer, inflated.byteOffset, nx * ny);
  const expected = p.extractSingleSlice(
    new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength),
    header,
    'axial',
    4,
  );
  assert.ok(expected);
  for (let i = 0; i < nx * ny; i++) {
    assert.equal(native[i] * 2 + 10, expected[i], `voxel ${i}`);
  }
});

test('transport v2 can still be asked for the legacy scaled Float32 plane', async t => {
  const { p, sliceBase, nx, ny } = await setup(t);
  const result = await p.fetchHostSlice(`${sliceBase}/axial/4?t=0&factor=1&fmt=f32`, { acceptGzip: false });
  assert.equal(result.status, 200);
  assert.equal(result.format, 'f32');
  assert.equal(result.gzip, false);
  assert.equal(result.expectedBytes, nx * ny * 4);
  const values = new Float32Array(result.data.buffer, result.data.byteOffset, result.data.byteLength / 4);
  // The fixture's background decodes to (0 * 2) + 10.
  assert.equal(values[0], 10, 'background pixel keeps scl_inter');
});

test('factor sampling shrinks the raw plane payload', async t => {
  const { p, sliceBase, nx } = await setup(t);
  const full = await p.fetchHostSlice(`${sliceBase}/coronal/32?t=0&factor=1`, { acceptGzip: false });
  const quarter = await p.fetchHostSlice(`${sliceBase}/coronal/32?t=0&factor=4`, { acceptGzip: false });
  assert.equal(full.width, nx);
  assert.equal(full.height, 8);
  assert.equal(quarter.width, Math.max(1, Math.floor(nx / 4)));
  assert.equal(quarter.height, Math.max(1, Math.floor(8 / 4)));
  assert.ok(quarter.expectedBytes < full.expectedBytes);
  assert.equal(quarter.format, 'raw');
  assert.equal(quarter.dtype, 4);
  assert.equal(quarter.expectedBytes, quarter.width * quarter.height * 2);
  assert.equal(quarter.data.byteLength, quarter.expectedBytes);
});

test('an aborted relay request rejects with AbortError', async t => {
  const { p, sliceBase } = await setup(t);
  const controller = new AbortController();
  const promise = p.fetchHostSlice(`${sliceBase}/axial/4?t=0&factor=1`, { signal: controller.signal });
  controller.abort();
  await assert.rejects(promise, (error) => error.name === 'AbortError');
});

test('rawSliceBytesPerVoxel covers the supported native formats', async () => {
  const p = await productionRuntime();
  assert.equal(p.rawSliceBytesPerVoxel(2), 1);
  assert.equal(p.rawSliceBytesPerVoxel(256), 1);
  assert.equal(p.rawSliceBytesPerVoxel(4), 2);
  assert.equal(p.rawSliceBytesPerVoxel(512), 2);
  assert.equal(p.rawSliceBytesPerVoxel(16), 0);
  assert.equal(p.rawSliceBytesPerVoxel(0), 0);
});


test('the real relay envelope decodes to the same plane as the source extractor', async t => {
  const { p, sliceBase, raw, header, nx, ny } = await setup(t);
  const codec = await loadViewerCodec();
  const result = await p.fetchHostSlice(`${sliceBase}/axial/4?t=0&factor=1`, { acceptGzip: true });
  const copy = new Uint8Array(result.data.byteLength);
  copy.set(result.data);
  const decoded = await codec.decodeHostSliceMessage({
    width: result.width,
    height: result.height,
    factor: result.factor,
    data: copy.buffer,
    gzip: result.gzip,
    sliceFormat: result.format,
    dtype: result.dtype,
    slope: result.slope,
    inter: result.inter,
  });
  const expected = p.extractSingleSlice(
    new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength),
    header,
    'axial',
    4,
  );
  assert.equal(decoded.width, nx);
  assert.equal(decoded.height, ny);
  assert.equal(decoded.data.length, nx * ny);
  for (let i = 0; i < nx * ny; i++) assert.equal(decoded.data[i], expected[i], `voxel ${i}`);
});
