// Invoked by check_formats.py with an isolated directory of generated fixtures.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';

const requireBundle = createRequire(import.meta.url);
const directory = process.argv[2];
const manifest = JSON.parse(fs.readFileSync(path.join(directory, 'references.json'), 'utf8'));
const bundle = path.join(directory, 'readers.cjs');
esbuild.buildSync({
  stdin: {
    contents: "export * from './src/formats/registry'; export * from './src/nifti/sliceExtractor';",
    loader: 'ts',
    resolveDir: fileURLToPath(new URL('../../', import.meta.url)),
  },
  bundle: true,
  platform: 'node',
  format: 'cjs',
  outfile: bundle,
});
const { parseVolumeFile, prepareParsedPayload, extractSingleSlice, extractLocalSlice } = requireBundle(bundle);

async function read(name, memory) {
  const { parsed } = await parseVolumeFile(path.join(directory, name), { memory });
  const { header, rawData, dataPath } = parsed;
  if (memory) {
    const { payload } = prepareParsedPayload(header, rawData);
    return { header, payload, plane: (axis, index, time) => extractSingleSlice(payload, header, axis, index, time) };
  }
  return { header, plane: (axis, index, time) => extractLocalSlice(dataPath, header, axis, index, time) };
}

async function checkCases(cases, memory, category) {
  let count = 0;
  for (const [name, expected] of Object.entries(cases)) {
    const { header, plane } = await read(name, memory);
    assert.deepEqual([header.nx, header.ny, header.nz, header.nt], expected.shape, name);
    if (expected.affine) {
      const actual = [header.srow_x, header.srow_y, header.srow_z];
      for (const [r, row] of expected.affine.entries()) {
        for (const [c, value] of row.entries()) {
          assert.ok(
            Math.abs(actual[r][c] - value) < 1e-6,
            `${name} affine [${r},${c}] got ${actual[r][c]}, expected ${value}`,
          );
        }
      }
    }
    for (const [time, frames] of expected.frames.entries()) {
      for (const [axis, planes] of Object.entries(frames)) {
        for (const [index, pixels] of planes.entries()) {
          assert.deepEqual(Array.from(await plane(axis, index, time)), pixels, `${name} t=${time} ${axis}=${index}`);
          count++;
        }
      }
    }
  }
  console.log(
    `${category} (${memory ? 'memory' : 'disk'}): ${Object.keys(cases).length} files, ${count} planes passed`,
  );
}

async function main() {
  assert.equal(Object.keys(manifest.numpy).length, 96);
  assert.equal(Object.keys(manifest.other).length, 13);
  for (const memory of [true, false]) {
    await checkCases(manifest.numpy, memory, 'NumPy');
    await checkCases(manifest.other, memory, 'Other fixtures');
    await assert.rejects(read('groups.dcm', memory), /Enhanced DICOM/);
    await assert.rejects(read('channels.mha', memory), /Multi-channel/);
    await assert.rejects(read('channels.nrrd', memory), /vector/);
  }
  const { header, payload } = await read('labels.npy', true);
  assert.equal(header.datatype, 64);
  assert.deepEqual(Array.from(new Float64Array(payload.buffer, payload.byteOffset, 3)), [16777216, 16777217, 16777218]);
  console.log('Unsupported layouts and original integer label precision passed');
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
