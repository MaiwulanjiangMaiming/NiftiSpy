const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const esbuild = require('esbuild');
const { execFileSync } = require('node:child_process');

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'niftispy-zarr-'));
test.after(() => fs.rmSync(dir, { recursive: true, force: true }));
const modulePath = path.join(dir, 'zarr.cjs');
esbuild.buildSync({
  entryPoints: [path.resolve(__dirname, '../src/nifti/zarrProvider.ts')],
  platform: 'node',
  bundle: true,
  outfile: modulePath,
});
const { ZarrVolumeProvider } = require(modulePath);

test('zarr: editor selector includes root and nested .zarray files', () => {
  const { customEditors } = require('../package.json').contributes;
  const editor = customEditors.find((e) => e.viewType === 'niftispy.zarr');
  const patterns = editor.selector.map((s) => s.filenamePattern);
  assert.ok(patterns.includes('*.zarr'));
  assert.ok(patterns.includes('**/.zarray'));
  if (path.posix.matchesGlob) {
    for (const name of ['.zarray', '/.zarray', 'file:/.zarray', 'sample.zarr/0/.zarray', 'other/.zarray']) {
      assert.ok(
        patterns.some((p) => path.posix.matchesGlob(name, p)),
        name,
      );
    }
    for (const name of ['.zarray.bak', 'foo.zarray', 'sample.zarr/.zattrs']) {
      assert.ok(!patterns.some((p) => path.posix.matchesGlob(name, p)), name);
    }
  }
});

test('zarr: opening a root .zarray or its absolute path resolves the same array as its directory', async () => {
  const file = path.join(dir, '.zarray');
  const meta = { zarr_format: 2, shape: [7], chunks: [3], dtype: '|u1', order: 'C', compressor: null };
  fs.writeFileSync(file, JSON.stringify(meta));
  assert.deepEqual(await new ZarrVolumeProvider(dir).getMetadata(), meta);
  assert.deepEqual(await new ZarrVolumeProvider(file).getMetadata(), meta);
  const result = execFileSync(
    process.execPath,
    [
      '-e',
      "new (require('./zarr.cjs').ZarrVolumeProvider)('.zarray').getMetadata().then(m => console.log(JSON.stringify(m)))",
    ],
    { cwd: dir, encoding: 'utf8' },
  );
  assert.deepEqual(JSON.parse(result), meta);
});

function dataset(shape, chunks, extra = {}) {
  const location = fs.mkdtempSync(path.join(dir, 'case-'));
  const meta = { zarr_format: 2, shape, chunks, dtype: '<i2', order: 'C', compressor: { id: 'zlib' }, ...extra };
  fs.writeFileSync(path.join(location, '.zarray'), JSON.stringify(meta));
  return new ZarrVolumeProvider(location);
}

test('zarr: metadata uses the storage grid, not viewer tiles', async () => {
  const result = await dataset([30, 40, 50], [3, 8, 5]).describeMetadata();
  assert.match(result, /shape \[30, 40, 50\]/);
  assert.match(result, /chunks \[3, 8, 5\]/);
  assert.match(result, /grid \[10, 5, 10\]/);
  assert.match(result, /500 logical chunks/);
  assert.match(result, /dtype <i2/);
  assert.match(result, /compressor zlib/);
  assert.doesNotMatch(result, /spacing/);
});

test('zarr: include all axes and partial edge chunks in logical counts', async () => {
  const info = await dataset([2, 30, 40, 50], [1, 3, 8, 5], { order: 'F', compressor: null }).describeMetadata();
  assert.match(info, /shape \[2, 30, 40, 50\]/);
  assert.match(info, /1000 logical chunks/);
  assert.match(info, /order F/);
  assert.match(info, /compressor none/);
  assert.match(await dataset([3, 11], [2, 4]).describeMetadata(), /6 logical chunks/);
  assert.match(await dataset([0, 11], [2, 4]).describeMetadata(), /0 logical chunks/);
  assert.match(
    await dataset([1000000001, 1000000001], [1, 1]).describeMetadata(),
    /1000000002000000001 logical chunks/,
  );
});

test('zarr: reject mismatched ranks and non-positive chunk lengths', async () => {
  await assert.rejects(dataset([2, 4], [2]).describeMetadata(), /shape or chunks/);
  await assert.rejects(dataset([2, 4], [0, 2]).describeMetadata(), /shape or chunks/);
});
