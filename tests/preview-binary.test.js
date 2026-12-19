const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const esbuild = require('esbuild');

const runtime = { exports: {} };
const code = esbuild.buildSync({
  stdin: {
    contents: `
    export * from './src/nifti/previewEncoder';
    export * from './webview/viewer/previewCodec';
  `,
    loader: 'ts',
    resolveDir: path.join(__dirname, '..'),
  },
  write: false,
  platform: 'node',
  format: 'cjs',
  bundle: true,
});
new Function('module', 'exports', 'require', code.outputFiles[0].text)(runtime, runtime.exports, require);
const { encodePreviewBinary, decodePreviewBinary, computeSliceMinMax } = runtime.exports;

test('production preview encoder and viewer decoder round-trip slices without extra bytes', () => {
  const header = { nx: 2, ny: 2, nz: 2, scl_slope: 1, scl_inter: 0, descrip: '测试' };
  const slices = {
    axial: new Float32Array([0, 1, 2, 3, 4, 0]).subarray(1, 5),
    coronal: new Float32Array([5, 6, 7, 8]),
    sagittal: new Float32Array([9, 10, 11, 12]),
  };
  const indices = { axial: 1, coronal: 1, sagittal: 0 };
  const encoded = encodePreviewBinary(header, slices, 1, 12, indices);
  assert.equal(encoded.byteLength, 36 + Buffer.byteLength(JSON.stringify(header)) + 12 * 4);
  const decoded = decodePreviewBinary(
    encoded.buffer.slice(encoded.byteOffset, encoded.byteOffset + encoded.byteLength),
  );
  assert.deepEqual(decoded.header, header);
  assert.deepEqual(decoded.slices, slices);
  assert.deepEqual(decoded.sliceIdx, indices);
  assert.deepEqual([decoded.globalMin, decoded.globalMax], [1, 12]);
  assert.deepEqual(computeSliceMinMax(new Float32Array([NaN, Infinity, -Infinity])), { min: 0, max: 1 });
});
