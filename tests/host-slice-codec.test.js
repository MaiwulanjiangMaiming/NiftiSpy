const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const Module = require('node:module');
const esbuild = require('esbuild');
const zlib = require('node:zlib');

let codec;
async function load() {
  return (codec ||= (async () => {
    const root = path.join(__dirname, '..');
    const built = await esbuild.build({
      stdin: {
        contents: `export * from './webview/viewer/hostSlices';`,
        resolveDir: root,
        loader: 'ts',
      },
      bundle: true,
      platform: 'node',
      format: 'cjs',
      write: false,
    });
    const filename = path.join(root, 'dist/host-slice-codec.node.cjs');
    const mod = new Module(filename, module);
    mod.filename = filename;
    mod.paths = Module._nodeModulePaths(path.dirname(filename));
    mod._compile(built.outputFiles[0].text, filename);
    return mod.exports;
  })());
}

test('transport v2 decodes an uncompressed raw int16 plane with slope/inter', async () => {
  const c = await load();
  const native = new Int16Array([3, 4]);
  const decoded = await c.decodeHostSliceMessage({
    width: 2,
    height: 1,
    factor: 1,
    data: native.buffer,
    sliceFormat: 'raw',
    dtype: 4,
    slope: 2,
    inter: 1,
  });
  assert.equal(decoded.width, 2);
  assert.equal(decoded.height, 1);
  assert.equal(decoded.factor, 1);
  assert.deepEqual(Array.from(decoded.data), [7, 9]);
});

test('transport v2 inflates a gzipped raw plane before decoding', async () => {
  const c = await load();
  const native = new Int16Array([-5, 7, 100, 0]);
  const gz = zlib.gzipSync(Buffer.from(native.buffer));
  const decoded = await c.decodeHostSliceMessage({
    width: 2,
    height: 2,
    factor: 2,
    data: new Uint8Array(gz).buffer,
    gzip: true,
    sliceFormat: 'raw',
    dtype: 4,
    slope: 1,
    inter: 0,
  });
  assert.equal(decoded.factor, 2);
  assert.deepEqual(Array.from(decoded.data), [-5, 7, 100, 0]);
});

test('transport v1 Float32 planes still decode', async () => {
  const c = await load();
  const plane = new Float32Array([1.5, -2, 3]);
  const decoded = await c.decodeHostSliceMessage({ width: 3, height: 1, factor: 1, data: plane.buffer });
  assert.deepEqual(Array.from(decoded.data), [1.5, -2, 3]);
});

test('malformed transport payloads are rejected instead of rendered', async () => {
  const c = await load();
  await assert.rejects(
    c.decodeHostSliceMessage({ width: 2, height: 2, data: new Float32Array(3).buffer }),
    /does not match/,
  );
  await assert.rejects(c.decodeHostSliceMessage({ width: 0, height: 1, data: new ArrayBuffer(4) }), /dimensions/);
  await assert.rejects(
    c.decodeHostSliceMessage({
      width: 2,
      height: 1,
      data: new Int16Array([1, 2]).buffer,
      sliceFormat: 'raw',
      dtype: 16,
    }),
    /invalid raw slice payload/,
  );
  await assert.rejects(c.decodeHostSliceMessage({ width: 1, height: 1, data: undefined }), /payload/);
});

test('gzip support is detected for the viewer transport flag', async () => {
  const c = await load();
  assert.equal(c.hostSliceGzipSupported, true);
});
