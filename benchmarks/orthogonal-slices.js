#!/usr/bin/env node
/**
 * Warm host-side extraction from a seekable int16 image. No SSH, HTTP,
 * response compression or browser painting. The isolated control uses the
 * current extractor with one plane per read job and no cache.
 *
 * node benchmarks/orthogonal-slices.js [nx=512] [nz=256]
 */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const esbuild = require('esbuild');

const nx = Number(process.argv[2] ?? 512),
  ny = nx,
  nz = Number(process.argv[3] ?? 256);
if (![nx, nz].every((v) => Number.isInteger(v) && v >= 32 && v <= 2048) || nx * ny * nz * 2 > 2 ** 30) {
  throw new RangeError('Choose dimensions from 32 to 2048, at most 1 GiB in total');
}

const output = esbuild.buildSync({
  stdin: {
    contents: `
    export { readCachedPlane } from './src/proxy/planeBatch';
    export { extractLocalSliceRaw } from './src/nifti/sliceExtractor';
    export { parseNiiHeaderQuick } from './src/nifti/headerParser';
  `,
    resolveDir: path.join(__dirname, '..'),
    loader: 'ts',
  },
  platform: 'node',
  format: 'cjs',
  bundle: true,
  write: false,
});
const runtime = { exports: {} };
new Function('module', 'exports', 'require', output.outputFiles[0].text)(runtime, runtime.exports, require);
const { readCachedPlane, extractLocalSliceRaw, parseNiiHeaderQuick } = runtime.exports;

function fixture(file) {
  const head = Buffer.alloc(352);
  head.writeInt32LE(348);
  [3, nx, ny, nz].forEach((v, i) => head.writeInt16LE(v, 40 + 2 * i));
  head.writeInt16LE(4, 70);
  head.writeInt16LE(16, 72);
  head.writeFloatLE(352, 108);
  head.writeFloatLE(2, 112);
  head.writeFloatLE(-300, 116);
  head.write('n+1\0', 344);
  fs.writeFileSync(file, head);
  const plane = Buffer.allocUnsafe(nx * ny * 2);
  for (let z = 0; z < nz; z++) {
    for (let i = 0; i < nx * ny; i++) plane.writeInt16LE(((i * 7 + z * 19) % 3000) - 1500, 2 * i);
    fs.appendFileSync(file, plane);
  }
  return parseNiiHeaderQuick(head);
}

async function main() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'niftispy-bench-'));
  const file = path.join(dir, 'seekable.nii');
  const open = fs.promises.open;
  let reads, bytes;
  try {
    const header = fixture(file);
    fs.promises.open = async (...args) => {
      const fd = await open(...args);
      if (args[0] === file) {
        const read = fd.read.bind(fd);
        fd.read = async (...params) => {
          const result = await read(...params);
          reads++;
          bytes += result.bytesRead;
          return result;
        };
      }
      return fd;
    };
    console.log(
      `${process.platform}/${process.arch} Node ${process.version}, ${nx}×${ny}×${nz} int16, 32 sequential planes, median of 3 runs`,
    );
    const signal = new AbortController().signal;
    const first = Math.floor((nx - 32) / 16) * 8;
    const results = [];
    for (const axis of ['coronal', 'sagittal']) {
      const reference = [];
      for (const mode of ['isolated', 'grouped', 'preview+full']) {
        const samples = [];
        // New entry per pass. Warm up code and file pages without retaining
        // in-memory planes from one measurement for the next.
        for (let pass = 0; pass < 4; pass++) {
          const entry = { id: 'bench', unpackPath: file };
          const times = [];
          reads = bytes = 0;
          for (let i = 0; i < 32; i++) {
            const t = performance.now();
            const idx = first + i;
            if (mode === 'preview+full') await readCachedPlane(entry, file, header, axis, idx, 0, 4, true, signal);
            const { data } =
              mode === 'isolated'
                ? await extractLocalSliceRaw(file, header, axis, idx, 0, 1, signal)
                : await readCachedPlane(entry, file, header, axis, idx, 0, 1, true, signal);
            times.push(performance.now() - t);
            if (!reference[i]) reference.push(data);
            else assert.equal(Buffer.compare(reference[i], data), 0, axis + ' ' + idx + ' mismatch');
          }
          const cached = Array.from(entry.sliceCache?.values() ?? []).reduce((n, p) => n + p.data.byteLength, 0);
          if (pass)
            samples.push({
              axis,
              mode,
              totalMs: +times.reduce((s, t) => s + t, 0).toFixed(2),
              firstMs: +times[0].toFixed(2),
              reads,
              readMiB: +(bytes / 2 ** 20).toFixed(2),
              cachedMiB: +(cached / 2 ** 20).toFixed(2),
            });
        }
        results.push(samples.sort((a, b) => a.totalMs - b.totalMs)[1]);
      }
    }
    console.table(results);
  } finally {
    fs.promises.open = open;
    fs.rmSync(dir, { recursive: true, force: true });
  }
}
main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
