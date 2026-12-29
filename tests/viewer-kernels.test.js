const assert = require('node:assert/strict');
const test = require('node:test');
const viewerRuntime = require('./helpers/viewer-runtime');
const api = viewerRuntime();
const { PlaneCache, PaintQueue, CompareRenderer, geometry, sameVoxelGrid, voxelToWorld, COLORMAPS } = api;

const header = { nx: 7, ny: 5, nz: 4, nt: 2, dx: 1, dy: 2, dz: 3 };
const axes = ['axial', 'coronal', 'sagittal'];
const makeData = (T, n = 280) =>
  T.from({ length: n }, (_, i) => ((i * 3271) % 4031) - 1930 + (T === Float64Array ? 2 ** -35 : 0));

for (const T of [Int8Array, Uint8Array, Int16Array, Uint16Array, Int32Array, Uint32Array, Float32Array, Float64Array]) {
  test(T.name + ' cached axes preserve native precision through scaling, time changes, reverse and jump', () => {
    const src = makeData(T),
      cache = new PlaneCache(4096, 8);
    const { nx, ny, nz } = header;
    for (const axis of axes) {
      const w = axis === 'sagittal' ? ny : nx,
        h = axis === 'axial' ? ny : nz;
      for (const t of [1, 0, 1])
        for (const [s, b] of [
          [-2.75, 1.125],
          [1, 0],
        ])
          for (const idx of [0, 1, 2, 3, 1, 2, 0, 3, 2]) {
            const expected = new Float32Array(w * h);
            for (let j = 0; j < h; j++)
              for (let i = 0; i < w; i++) {
                const x = axis === 'sagittal' ? idx : i,
                  y = axis === 'sagittal' ? i : axis === 'axial' ? j : idx,
                  z = axis === 'axial' ? idx : j;
                expected[j * w + i] = src[((t * nz + z) * ny + y) * nx + x] * s + b;
              }
            const got = cache.read(src, header, axis, idx, t, s, b);
            assert.deepEqual(got, expected);
            assert.equal(cache.read(src, header, axis, idx, t, s, b), got);
          }
    }
    const other = src.slice();
    other.fill(17);
    assert.ok(cache.read(other, header, 'axial', 1, 0, 1, 0).every((v) => v === 17));
    assert.ok(cache.getStats().planes <= 8);
    assert.ok(cache.getStats().bytes <= 4096);
    assert.equal(cache.read(src, header, 'axial', 1, 2, 1, 0).length, 0);
    cache.clear();
    assert.equal(cache.getStats().bytes, 0);
  });
}

test('cache evicts by backing allocation and recency, refuses oversized subviews', () => {
  const cache = new PlaneCache(32, 3),
    a = new Float32Array(4);
  cache.put('a', a);
  cache.put('b', a.slice(), true);
  cache.get('a');
  cache.put('c', a.slice());
  assert.equal(cache.get('b'), undefined);
  assert.equal(cache.getStats().waste, 1);
  cache.put('d', new Float32Array(64).subarray(1, 3));
  assert.equal(cache.get('d'), undefined);
  cache.put('a', new Float32Array(1));
  assert.equal(cache.getStats().bytes, 20);
});

test('input queue paints isolated input promptly, bounds bursts and cancels stale frames', async () => {
  const painted = [],
    frames = [];
  const q = new PaintQueue(
    (a) => painted.push(a),
    (f) => frames.push(f),
  );
  q.request('axial', true);
  q.request('axial', true);
  q.request('sagittal', true);
  await Promise.resolve();
  assert.deepEqual(painted, ['axial', 'sagittal']);
  for (let i = 0; i < 100; i++) q.request('coronal', false);
  assert.equal(frames.length, 1);
  frames.shift()();
  assert.deepEqual(painted, ['axial', 'sagittal', 'coronal']);
  q.request('axial', false);
  q.request('sagittal', false);
  q.delete('axial');
  frames.shift()();
  assert.equal(painted.at(-1), 'sagittal');
  q.request('axial', false);
  q.clear();
  frames.shift()();
  assert.equal(painted.length, 4);
});

function reference(data, color, min, max, low, width, continuous) {
  const pixels = new Uint8ClampedArray(data.length * 4),
    cmap = COLORMAPS[color];
  for (let i = 0; i < data.length; i++) {
    const t = Math.max(0, Math.min(1, ((data[i] - min) / (max - min || 1) - low) / (width || 1)));
    const level = continuous ? t : ((t * 255 + 0.5) | 0) / 255;
    const rgb = cmap(level) ?? cmap(0);
    pixels.set([...rgb, 255], i * 4);
  }
  return pixels;
}
for (const useWasm of [false, true])
  test('pixel parity for every map, extrema, ties, offsets and partial blocks, WASM=' + useWasm, async () => {
    const rt = viewerRuntime(useWasm ? WebAssembly : null);
    assert.equal(!!(await rt.initWasmBindings()), useWasm);
    const data = makeData(Float32Array, 4151);
    data.set([Infinity, -Infinity, NaN, 0, 0.5, 100, 1, 255, 0.004, 0.75]);
    for (const color of Object.keys(COLORMAPS))
      for (const [min, max, low, width] of [
        [-2048, 4096, 0.117, 0.489],
        [1, 1, 0, 0],
        [0, 1, 0, 1],
        [0, 255, 0.02, 0.001],
      ]) {
        for (const continuous of [false, true]) {
          const out = new Uint8ClampedArray(new ArrayBuffer(8 + data.length * 4), 4, data.length * 4);
          (continuous ? rt.colorizeComparison : rt.colorize)(data, out, color, low, width, min, max);
          const expected = reference(data, color, min, max, low, width, continuous);
          assert.ok(
            Buffer.from(out).equals(Buffer.from(expected)),
            color + ' mismatch, continuous=' + continuous + ' at ' + out.findIndex((v, i) => v !== expected[i]),
          );
        }
      }
    const big = makeData(Float32Array, 262149),
      out = new Uint8ClampedArray(4 * big.length);
    rt.colorize(big, out, 'gray', 0.01, 0.9, -2000, 2000);
    assert.deepEqual(out, reference(big, 'gray', -2000, 2000, 0.01, 0.9, false));
    // Exercise WASM growth between frames, including the retained palette.
    rt.getWasmBindings()?.applyWindowLevel(new Float32Array(700000), 0, 1, 0, 1);
    rt.colorize(big, out, 'jet', 0.25, 0.4, -2000, 2000);
    assert.deepEqual(out, reference(big, 'jet', -2000, 2000, 0.25, 0.4, false));
  });

test('the grid shortcut requires matching spacing, all affine coefficients, shape and unit scale', () => {
  const h = {
    ...header,
    sform_code: 1,
    srow_x: [0, -2, 0, 3],
    srow_y: [1, 0, 0.02, -2],
    srow_z: [0, 0.1, 3, 4],
    xyzt_units: 2,
  };
  assert.equal(sameVoxelGrid(h, { ...h }), true);
  for (const changed of [{ nx: 1 }, { srow_x: [0, -2, 0, 3.001] }, { srow_y: [1, 0, 0.01, -2] }, { xyzt_units: 1 }])
    assert.equal(sameVoxelGrid(h, { ...h, ...changed }), false);
  assert.equal(sameVoxelGrid(header, { ...header, dz: 3.0001 }), false);
  assert.equal(geometry(h), geometry(h));
});

test('native and registered sampling use the reference world plane on all axes and timepoints', () => {
  const base = {
    header: {
      ...header,
      sform_code: 1,
      srow_x: [0.96, 0.04, 0, 0.2],
      srow_y: [0.12, 1.97, 0, 0.3],
      srow_z: [0.11, 0, 3, -0.22],
    },
    data: makeData(Uint8Array),
  };
  const moving = { header: { ...header }, data: makeData(Float64Array), slope: -1.5, inter: 12 };
  let time = 0;
  const renderer = new CompareRenderer({ getTimeIdx: () => time, getImage: (i) => (i ? moving : base) });
  for (const m of [null, [1, 0, 0, 0.11, 0, 0.5, 0, -0.3, 0, 0, 1 / 3, 0.21]]) {
    moving.align = m ? { m } : undefined;
    for (time of [0, 1])
      for (const axis of axes) {
        const result = renderer.resampleOverlaySlice(base, moving, axis, 1);
        assert.equal(result.data, renderer.resampleOverlaySlice(base, moving, axis, 1).data);
        for (let j = 0; j < result.h; j++)
          for (let i = 0; i < result.w; i++) {
            const pos = axis === 'axial' ? [i, j, 1] : axis === 'coronal' ? [i, 1, j] : [1, i, j];
            const point = voxelToWorld(base.header, ...pos);
            const value = renderer.sampleImageAtWorld(moving, ...point) ?? 0;
            assert.equal(result.data[j * result.w + i], Math.fround(value));
          }
      }
  }
  const old = renderer.resampleOverlaySlice(base, moving, 'axial', 1).data;
  moving.data = new Float64Array(moving.data.length);
  assert.notEqual(renderer.resampleOverlaySlice(base, moving, 'axial', 1).data, old);
});

test('one slow frame cannot keep a steady wheel stream a frame behind', async () => {
  const frames = [],
    painted = [];
  let t = 0;
  const q = new PaintQueue(
    (a) => {
      painted.push(a);
      t += painted.length === 1 ? 11 : 1;
    },
    (f) => frames.push(f),
    () => t,
  );
  q.request('sagittal', true);
  await Promise.resolve();
  assert.equal(painted.length, 1);
  t = 16;
  q.request('sagittal', true);
  assert.equal(frames.length, 1);
  t = 31;
  frames.shift()();
  t = 33;
  q.request('sagittal', true);
  await Promise.resolve();
  assert.equal(painted.length, 3);
  t = 36;
  q.request('sagittal', true);
  t = 38;
  q.request('sagittal', true);
  assert.equal(frames.length, 1);
  frames.shift()();
  assert.equal(painted.length, 4);
});

test('fractional DPR fits once while keeping independent CSS geometry', () => {
  let sizes = 0;
  const canvas = {
    style: {},
    _w: 1,
    _h: 1,
    get width() {
      return this._w;
    },
    get height() {
      return this._h;
    },
    set width(v) {
      sizes++;
      this._w = Math.floor(v);
    },
    set height(v) {
      sizes++;
      this._h = Math.floor(v);
    },
  };
  for (let i = 0; i < 100; i++) api.fitCanvas(canvas, 333, 545, 1.25);
  assert.equal(sizes, 2);
  assert.equal(canvas.width, 416);
  assert.equal(canvas.height, 681);
  api.fitCanvas(canvas, 416, 681, 1);
  assert.equal(canvas.style.width, '416px');
  assert.equal(canvas.style.height, '681px');
  assert.equal(sizes, 2);
});

test('minimap reuses unchanged pixels during pan and respects flips, palette and source identity', () => {
  let paints = 0,
    creates = 0,
    latest;
  const ctx = {
    createImageData(width, height) {
      creates++;
      return { width, height, data: new Uint8ClampedArray(width * height * 4) };
    },
    putImageData(img) {
      paints++;
      latest = img.data.slice();
    },
  };
  const canvas = { getContext: () => ctx };
  const src = Float32Array.from([1, 2, 3, 4, 5, 6]);
  const draw = (x, y, d = src, c = 'gray') => api.paintMinimap(canvas, 3, 2, d, 3, 2, x, y, c, 0, 1, 1, 6);
  for (const x of [false, true])
    for (const y of [false, true]) {
      draw(x, y);
      draw(x, y);
      const expected = Float32Array.from(
        [0, 1, 2, 3, 4, 5],
        (i) => src[(y ? (i < 3 ? 0 : 3) : i < 3 ? 3 : 0) + (x ? 2 - (i % 3) : i % 3)],
      );
      assert.deepEqual(latest, reference(expected, 'gray', 1, 6, 0, 1, false));
    }
  assert.equal(paints, 4);
  assert.equal(creates, 1);
  draw(true, true, src, 'viridis');
  draw(true, true, src.slice(), 'viridis');
  assert.equal(paints, 6);
  assert.equal(creates, 1);
});

test('separable grid shortcut matches cursor interpolation with translated, reflected and anisotropic grids', () => {
  const base = { header: { ...header, nx: 11, ny: 13, nz: 14, dx: 0.8, dy: 1.6, dz: 1.2 } };
  const moving = {
    header: { ...header, nx: 12, ny: 9, nz: 21, sform_code: 1 },
    slope: -1.85,
    inter: 10,
    data: makeData(Float64Array, 12 * 9 * 21 * 2),
  };
  moving.data[78] = NaN;
  let t = 0;
  const renderer = new CompareRenderer({ getTimeIdx: () => t, getImage: (i) => (i ? moving : base) });
  for (const sign of [1, -1]) {
    moving.header = {
      ...moving.header,
      srow_x: [sign * 0.87, 0, 0, sign > 0 ? 0.435 : 7.7],
      srow_y: [0, 2, 0, -0.2],
      srow_z: [0, 0, sign * 1.75, sign > 0 ? -0.5 : 14],
    };
    for (t of [0, 1])
      for (const axis of axes)
        for (const idx of [0, 1, 4, 8, 10]) {
          const { data, w, h } = renderer.resampleOverlaySlice(base, moving, axis, idx);
          for (let j = 0; j < h; j++)
            for (let i = 0; i < w; i++) {
              const point = voxelToWorld(
                base.header,
                ...(axis === 'axial' ? [i, j, idx] : axis === 'coronal' ? [i, idx, j] : [idx, i, j]),
              );
              const ref = renderer.sampleImageAtWorld(moving, ...point) ?? 0;
              assert.equal(data[j * w + i], Math.fround(ref));
            }
        }
  }
});
