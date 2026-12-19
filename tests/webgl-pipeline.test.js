const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const esbuild = require('esbuild');

const bundle = esbuild.buildSync({
  stdin: {
    contents: "export * from './webview/viewer/webglRenderer'; export * from './webview/volumeRaycaster';",
    loader: 'ts',
    resolveDir: path.join(__dirname, '..'),
  },
  write: false,
  format: 'iife',
  globalName: 'Graphics',
  platform: 'browser',
  bundle: true,
});

// Record the actual renderer's calls at the WebGL boundary. No driver, DOM
// or external browser executable is required for the regular test suite.
function setup(webgl2 = true) {
  const calls = [];
  const gl = new Proxy(
    {
      getError: () => 'NO_ERROR',
      getExtension: (key) => key === 'OES_texture_float',
      getParameter: () => 4096,
      getShaderParameter: () => true,
      getProgramParameter: () => true,
      getUniformLocation: (_p, name) => name,
      getAttribLocation: () => 0,
    },
    {
      get(obj, key) {
        if (key in obj) return obj[key];
        if (key.toUpperCase() === key) return key;
        return (...args) => {
          calls.push([key, ...args]);
          return {};
        };
      },
    },
  );
  const canvas = { width: 100, height: 80, getContext: () => ({ setTransform() {}, drawImage() {}, fillRect() {} }) };
  const document = {
    createElement: () => ({
      getContext: (kind) => (kind === (webgl2 ? 'webgl2' : 'webgl') ? gl : null),
      addEventListener() {},
    }),
  };
  const { WebGLRenderer, VolumeRaycaster } = new Function('document', bundle.outputFiles[0].text + ';return Graphics;')(
    document,
  );
  const renderer = new WebGLRenderer({
    getDataRange: () => ({ min: -2, max: 6 }),
    colormaps: { gray: (t) => [t * 255, t * 255, t * 255] },
  });
  const ray = new VolumeRaycaster();
  const last = (fn, name) =>
    calls
      .filter(([n, k]) => n === fn && (!name || name === k))
      .at(-1)
      ?.slice(1);
  return { renderer, ray, canvas, calls, last };
}

test('3D textures use matching integer and float formats, single frames and exact slice centres', () => {
  const { renderer, canvas, last } = setup();
  assert.equal(renderer.init(canvas), true);
  for (const [Type, format] of [
    [Int8Array, 'R8I'],
    [Uint8Array, 'R8UI'],
    [Int16Array, 'R16I'],
    [Uint16Array, 'R16UI'],
    [Int32Array, 'R32I'],
    [Uint32Array, 'R32UI'],
    [Float32Array, 'R32F'],
  ]) {
    const frame = new Type(3 * 4 * 5);
    assert.equal(renderer.uploadVolume3D(frame, 3, 4, 5), true);
    const upload = last('texImage3D');
    assert.equal(upload[2], format);
    assert.equal(upload[7], Type === Float32Array ? 'RED' : 'RED_INTEGER');
    assert.equal(upload[9], frame);
    assert.deepEqual(last('pixelStorei'), ['UNPACK_ALIGNMENT', 1]);
    for (const axis of [0, 1, 2]) {
      const depth = [5, 4, 3][axis];
      assert.equal(
        renderer.renderSlice3D(canvas, axis, depth - 1, 3, 4, 5, 0.25, 0.5, 'gray', false, false, -2, 4),
        true,
      );
      assert.deepEqual(last('uniform1f', 'u_sliceIndex'), ['u_sliceIndex', depth - 0.5]);
      assert.deepEqual(last('uniform1f', 'u_windowLevel'), ['u_windowLevel', 0.5]);
      assert.deepEqual(last('uniform1f', 'u_slope'), ['u_slope', -2]);
      assert.deepEqual(last('uniform1f', 'u_inter'), ['u_inter', 4]);
      assert.equal(renderer.renderSlice3D(canvas, axis, depth, 3, 4, 5, 0, 1, 'gray'), false);
    }
  }
  assert.equal(renderer.renderSlice3D(canvas, 0, 0, 3, 4, 5, 0, 1, 'gray', false, false, 0, 10), true);
  assert.deepEqual(last('uniform1f', 'u_slope'), ['u_slope', 1]);
  assert.deepEqual(last('uniform1f', 'u_inter'), ['u_inter', 0]);
  assert.equal(renderer.uploadVolume3D(new Int16Array(120), 3, 4, 5), false);
  assert.equal(renderer.isVolume3DReady(), false);
});

test('2D and 3D slices respect the same letterboxed destination, with or without float filtering', () => {
  for (const gl2 of [false, true]) {
    const { renderer, canvas, calls } = setup(gl2);
    assert.equal(renderer.init(canvas), true);
    const dst = { x: 25, y: 20, w: 50, h: 40 };
    calls.length = 0;
    assert.equal(renderer.renderSlice(canvas, new Float32Array(12), 3, 4, 0, 1, 'gray', false, false, dst), true);
    const quad = [-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5];
    assert.deepEqual([...calls.find((c) => c[0] === 'bufferData')[2]], quad);
    assert.equal(calls.find((c) => c[0] === 'texParameteri')[3], 'NEAREST');
    if (!gl2) continue;
    calls.length = 0;
    assert.equal(renderer.uploadVolume3D(new Float32Array(24), 3, 4, 2), true);
    assert.equal(renderer.renderSlice3D(canvas, 0, 1, 3, 4, 2, 0, 1, 'gray', false, false, 1, 0, dst), true);
    assert.deepEqual([...calls.find((c) => c[0] === 'bufferData')[2]], quad);
  }
});

test('raycaster scales Float64 data before casting and rotates around the physical volume', () => {
  const { canvas, ray, last, calls } = setup();
  assert.equal(ray.init(canvas), true);
  calls.length = 0;
  const data = Float64Array.from({ length: 8 }, (_, i) => 1e10 + i);
  assert.equal(ray.uploadVolume(data, 2, 2, 2, 1, -1e10, [2, 4, 1]), true);
  assert.deepEqual(last('texImage3D')[9], Float32Array.of(0, 1, 2, 3, 4, 5, 6, 7));
  assert.equal(calls.find((c) => c[0] === 'texParameteri')[3], 'NEAREST');
  const identity = Float32Array.from({ length: 16 }, (_, i) => +(i % 5 === 0));
  assert.equal(ray.render(identity, identity, 0.5, 1, 0, 7), true);
  assert.deepEqual(last('uniform3f', 'u_boxSize'), ['u_boxSize', 0.5, 1, 0.25]);
  assert.deepEqual(last('uniform1f', 'u_windowLevel'), ['u_windowLevel', 0.5]);
  ray.clearVolume();
  assert.equal(ray.isReady(), false);
  assert.equal(ray.render(identity, identity, 0.5, 1, 0, 7), false);
  assert.equal(ray.uploadVolume(data, 2, 2, 2, 0, 100), true);
  assert.equal(ray.uploadVolume(data, 2, 2, 1), false);
  assert.equal(ray.isReady(), false);
});
