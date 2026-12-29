#!/usr/bin/env node
// Synthetic CPU benchmark. No files, SSH, display, VS Code or extension API.
// Browser compositing, worker startup and transfer time are deliberately excluded.
const assert = require('node:assert/strict');
const { performance } = require('node:perf_hooks');
const runtime = require('../tests/helpers/viewer-runtime');

const size = process.argv[2] ?? '256';
const profiles = {
  256: [256, 256, 256, Float32Array],
  320: [320, 384, 385, Float64Array],
  512: [512, 512, 256, Int16Array],
};
if (!Object.hasOwn(profiles, size)) throw new Error('Use npm run bench:viewer -- 256, 320 or 512');
const [nx, ny, nz, ArrayType] = profiles[size];
const header = { nx, ny, nz, nt: 1, dx: 1, dy: 1, dz: 1 };
const src = new ArrayType(nx * ny * nz);
for (let i = 0; i < src.length; i++) src[i] = (((i * 7) ^ ((i >> 5) * 43)) % 2001) - 1000;
const api = runtime(),
  js = runtime(null);
const results = [];
function measure(operation, run, n = 90, repeats = 1) {
  const times = [];
  for (let i = 0; i < n + 8; i++) {
    const start = performance.now();
    for (let j = 0; j < repeats; j++) run(i);
    if (i >= 8) times.push((performance.now() - start) / repeats);
  }
  times.sort((a, b) => a - b);
  results.push({
    operation,
    'median ms': +times[n >> 1].toFixed(4),
    'p95 ms': +times[Math.floor(n * 0.95)].toFixed(4),
  });
}

async function main() {
  const wasm = await api.initWasmBindings();
  console.log(
    process.version,
    process.platform,
    process.arch,
    [nx, ny, nz].join(' × '),
    ArrayType.name,
    'WASM SIMD:',
    wasm?.hasSimd() ?? false,
  );
  const cache = new api.PlaneCache(48 * 1024 ** 2, 64);
  const read = (axis, index) => cache.read(src, header, axis, index, 0, 1, 0);
  for (const axis of ['axial', 'coronal', 'sagittal']) {
    cache.clear();
    measure(axis + ' forward', (i) => read(axis, i + 32));
    measure(axis + ' reverse across 8 warm planes', (i) => read(axis, 129 - (i % 8)), 90, 10);
  }
  const plane = read('sagittal', 120);
  const pixels = new Uint8ClampedArray(plane.length * 4),
    ref = new Uint8ClampedArray(pixels.length);
  for (const map of ['gray', 'jet', 'viridis']) {
    const paint = (mod, out, i) => mod.colorize(plane, out, map, (i % 21) / 100, 0.85, -1000, 1000);
    paint(js, ref, 1);
    paint(api, pixels, 1);
    assert.deepEqual(pixels, ref);
    measure(map + ' JS', (i) => paint(js, ref, i), 45, 5);
    if (wasm) measure(map + ' Rust/WASM', (i) => paint(api, pixels, i), 45, 5);
    measure(
      map + ' continuous comparison',
      (i) => api.colorizeComparison(plane, pixels, map, (i % 21) / 100, 0.85, -1000, 1000),
      45,
      3,
    );
  }
  const base = { header },
    moving = { header: { ...header, dx: 0.96, dy: 1.1, dz: 0.88 }, data: src, slope: 1, inter: 0 };
  const renderer = new api.CompareRenderer({ getTimeIdx: () => 0 });
  for (const grid of ['parallel', 'oblique']) {
    if (grid === 'oblique')
      moving.header = {
        ...header,
        sform_code: 1,
        srow_x: [1, 0.15, 0, -5],
        srow_y: [-0.15, 0.99, 0.1, 10],
        srow_z: [0, -0.09, 0.98, 20],
      };
    measure(
      grid + ' sagittal interpolation',
      (i) => renderer.resampleOverlaySlice(base, moving, 'sagittal', i + 42),
      30,
    );
  }
  const v = { header, volumeData: src, dataSlope: 1, dataInter: 0, globalMin: -1000 };
  const rot = api.rotAxisAngle(1, 1, 1, 0.63);
  measure('interactive MIP (CPU only)', () => api.computeMIP(rot, true, v), 18);
  console.table(results);
  console.log('Plane cache', cache.getStats());
}
main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
