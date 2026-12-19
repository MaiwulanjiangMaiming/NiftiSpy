const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const Module = require('node:module');
const esbuild = require('esbuild');

let runtime;
async function load() {
  return (runtime ||= (async () => {
    const root = path.join(__dirname, '..');
    const built = await esbuild.build({
      stdin: {
        contents: `export * from './src/proxy/previewTransport'; export * from './webview/viewer/previewCodec';`,
        resolveDir: root,
        loader: 'ts',
      },
      bundle: true,
      platform: 'node',
      format: 'cjs',
      write: false,
    });
    const filename = path.join(root, 'dist/preview-transport.node.cjs');
    const mod = new Module(filename, module);
    mod.filename = filename;
    mod.paths = Module._nodeModulePaths(path.dirname(filename));
    mod._compile(built.outputFiles[0].text, filename);
    return mod.exports;
  })());
}

function header(nx, ny, nz) {
  return {
    nx,
    ny,
    nz,
    datatype: 16,
    bitpix: 32,
    bytesPerVoxel: 4,
    voxOffset: 352,
    scl_slope: 1,
    scl_inter: 0,
    dx: 1,
    dy: 1,
    dz: 1,
    pixDims: [1, 1, 1],
    srow_x: [1, 0, 0, 0],
    srow_y: [0, 1, 0, 0],
    srow_z: [0, 0, 1, 0],
    littleEndian: true,
  };
}

function spherePlane(nx, ny) {
  const data = new Float32Array(nx * ny);
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const dx = (x - nx / 2) / (nx * 0.3);
      const dy = (y - ny / 2) / (ny * 0.3);
      const r = dx * dx + dy * dy;
      data[y * nx + x] = r < 1 ? 500 + 300 * Math.sin(x * 0.2) * Math.cos(y * 0.15) : 0;
    }
  }
  return data;
}

test('a large preview is gzipped and round-trips through the binary decoder', async () => {
  const { encodePreviewFrame, decodePreviewFrame } = await load();
  const nx = 256,
    ny = 256,
    nz = 4;
  const axial = spherePlane(nx, ny);
  const coronal = spherePlane(nx, nz * 32);
  const sagittal = spherePlane(ny, nz * 32);
  const encoded = await encodePreviewFrame(
    header(nx, ny, nz),
    { axial, coronal, sagittal },
    -100,
    900,
    { axial: 2, coronal: 1, sagittal: 3 },
  );
  assert.equal(encoded.gzip, true);
  assert.ok(encoded.frame.byteLength < axial.byteLength, 'compressed frame must beat raw Float32');

  const decoded = await decodePreviewFrame(encoded.frame, encoded.gzip);
  assert.equal(decoded.header.nx, nx);
  assert.equal(decoded.globalMin, -100);
  assert.equal(decoded.globalMax, 900);
  assert.deepEqual({ ...decoded.sliceIdx }, { axial: 2, coronal: 1, sagittal: 3 });
  assert.equal(decoded.slices.axial.length, nx * ny);
  assert.equal(decoded.slices.coronal.length, coronal.length);
  assert.equal(decoded.slices.sagittal.length, sagittal.length);
  for (let i = 0; i < 100; i++) assert.equal(decoded.slices.axial[i], axial[i]);
});

test('a tiny preview stays uncompressed', async () => {
  const { encodePreviewFrame } = await load();
  const encoded = await encodePreviewFrame(
    header(8, 8, 2),
    { axial: new Float32Array(64), coronal: new Float32Array(16), sagittal: new Float32Array(16) },
    0,
    1,
  );
  assert.equal(encoded.gzip, false);
  assert.ok(encoded.frame.byteLength > 0);
});
