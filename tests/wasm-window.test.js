const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const esbuild = require('esbuild');

function bridge(wasm) {
  const code = esbuild.buildSync({
    entryPoints: [path.resolve(__dirname, '../webview/wasmBridge.ts')],
    bundle: true,
    platform: 'browser',
    format: 'iife',
    globalName: 'bridge',
    write: false,
    minify: true,
  });
  // No .wasm resource is available outside of this production-style bundle.
  return new Function('WebAssembly', 'fetch', code.outputFiles[0].text + ';return bridge;')(wasm, undefined);
}
test('embedded SIMD windowing matches JS including ties, extrema, tails and zero range', async () => {
  const api = bridge(WebAssembly);
  const [first, second] = await Promise.all([api.initWasmBindings(), api.initWasmBindings()]);
  assert.ok(first);
  assert.equal(first, second);
  assert.equal(first, api.getWasmBindings());
  assert.ok(first.hasSimd());
  const data = Float32Array.from({ length: 2049 }, (_, i) => Math.sin(i * 0.718) * 4000 + 1000);
  data.set([NaN, Infinity, -Infinity, 0, 0.5, 1, 1.00001, 1.00002, 1.00003, 255, 500]);
  for (const [lo, width, min, max] of [
    [0, 1, 0, 1],
    [0, 0.3, 0, 255],
    [0, 1, 0, 0],
    [0.2, 0, 0, 1],
    [0.1, 0.35, -2048, 3000],
    [0, 1, 1, 1.00004],
  ]) {
    const expected = Uint8Array.from(data, (v) => {
      const norm = (v - min) / (max - min || 1);
      const t = Math.max(0, Math.min(1, (norm - lo) / (width || 1)));
      return (255 * t + 0.5) | 0;
    });
    assert.deepEqual(first.applyWindowLevel(data, lo, width, min, max), expected);
  }
});
test('a webview without WebAssembly can continue through the JS painter', async () => {
  const api = bridge(undefined);
  assert.equal(await api.initWasmBindings(), null);
  assert.equal(api.getWasmBindings(), null);
});
