const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const zlib = require('node:zlib');
const esbuild = require('esbuild');

const { dir: root, isolatedCache } = require('./helpers/test-scratch')();
const shared = path.join(root, 'niftispy-materialized-cache');
let formats;

test.before(async () => {
  const outfile = path.join(root, 'formats.cjs');
  await esbuild.build({
    stdin: {
      contents: "export * from './src/formats/header'; export * from './src/formats/registry';",
      resolveDir: path.resolve(__dirname, '..'),
    },
    bundle: true,
    platform: 'node',
    outfile,
    plugins: [isolatedCache],
  });
  formats = require(outfile);
});

test('zero budget makes each open private and editor cleanup removes only its own copy', async () => {
  const file = path.join(root, 'pixels.nrrd');
  const header = Buffer.from('NRRD0005\ntype: uchar\ndimension: 3\nsizes: 3 1 1\nencoding: gzip\n\n');
  fs.writeFileSync(file, Buffer.concat([header, zlib.gzipSync(Buffer.from([1, 2, 3]))]));
  const open = async () => (await formats.parseVolumeFile(file, { memory: false })).parsed;
  formats.setMaterializedCacheEnabled(false);
  assert.equal(await formats.fileStamp([file]), null);
  const first = await open();
  const second = await open();
  assert.equal(fs.existsSync(shared), false);
  assert.notEqual(first.dataPath, second.dataPath);
  assert.deepEqual(first.tempFiles, [first.dataPath]);
  assert.deepEqual(second.tempFiles, [second.dataPath]);
  if (process.platform !== 'win32') {
    assert.equal(fs.statSync(first.dataPath).mode & 0o077, 0);
    assert.equal(fs.statSync(path.dirname(first.dataPath)).mode & 0o077, 0);
  }
  formats.setMaterializedCacheEnabled(true);
  await formats.removeTempVolumes(first.tempFiles);
  assert.equal(fs.existsSync(path.dirname(first.dataPath)), false);
  assert.deepEqual(fs.readFileSync(second.dataPath), Buffer.from([1, 2, 3]));
  await formats.removeTempVolumes(second.tempFiles);
  assert.equal(fs.existsSync(path.dirname(second.dataPath)), false);
});

test('turning off reuse also bypasses existing entries without invalidating open editors', async () => {
  formats.setMaterializedCacheEnabled(true);
  const data = Buffer.from([3, 4, 5]);
  const cached = await formats.writeTempVolume(data, 'existing');
  assert.equal(path.dirname(cached), shared);
  formats.setMaterializedCacheEnabled(false);
  const other = await formats.writeTempVolume(data, 'existing');
  assert.notEqual(other, cached);
  assert.deepEqual(formats.tempFilesFor(cached), []);
  await formats.removeTempVolumes([other, cached]);
  assert.equal(fs.existsSync(other), false);
  assert.deepEqual(fs.readFileSync(cached), data);
  formats.setMaterializedCacheEnabled(true);
  assert.equal(await formats.writeTempVolume(data, 'existing'), cached);
});

test('failed writes clean up empty scratch directories', async () => {
  const before = fs.readdirSync(root);
  await assert.rejects(formats.writeTempVolume(undefined), { code: 'ERR_INVALID_ARG_TYPE' });
  assert.deepEqual(fs.readdirSync(root), before);
});

test(
  'permissive cache directories and symlink entries fall back to private files',
  {
    skip: process.platform === 'win32',
  },
  async () => {
    formats.setMaterializedCacheEnabled(true);
    const data = Buffer.from([4, 5, 6]);
    const cached = await formats.writeTempVolume(data, 'permissions');
    fs.chmodSync(shared, 0o755);
    const privateFile = await formats.writeTempVolume(data, 'permissions');
    assert.deepEqual(formats.tempFilesFor(privateFile), [privateFile]);
    await formats.removeTempVolumes([privateFile]);
    fs.chmodSync(shared, 0o700);
    const target = path.join(root, 'unrelated.raw');
    fs.writeFileSync(target, Buffer.from([7, 8, 9]));
    fs.unlinkSync(cached);
    fs.symlinkSync(target, cached);
    const fallback = await formats.writeTempVolume(data, 'permissions');
    assert.deepEqual(formats.tempFilesFor(fallback), [fallback]);
    assert.deepEqual(fs.readFileSync(fallback), data);
    assert.deepEqual(fs.readFileSync(target), Buffer.from([7, 8, 9]));
    await formats.removeTempVolumes([fallback]);
  },
);

test('concurrent materializations share a successful decode and retry after a failure', async () => {
  const source = path.join(root, 'joined.npy');
  fs.writeFileSync(source, 'a');
  let calls = 0;
  const open = () =>
    formats.materializeVolume([source], 'joined', 4, async () => {
      calls++;
      await new Promise((resolve) => setImmediate(resolve));
      if (calls === 1) throw new Error('decode failed');
      return Buffer.from([1, 2, 3, 4]);
    });
  await assert.rejects(open(), /decode failed/);
  const files = await Promise.all([open(), open(), open()]);
  assert.equal(new Set(files).size, 1);
  assert.equal(calls, 2);
  await open();
  assert.equal(calls, 2);
  fs.truncateSync(files[0], 1);
  await open();
  assert.equal(calls, 3);
  assert.deepEqual(fs.readFileSync(files[0]), Buffer.from([1, 2, 3, 4]));
});

test('materialization never publishes data for a file modified during decoding', async () => {
  const source = path.join(root, 'changing.npy');
  fs.writeFileSync(source, 'first');
  await assert.rejects(
    formats.materializeVolume([source], 'test', 1, async () => {
      fs.writeFileSync(source, 'second version');
      return Buffer.from([5]);
    }),
    /changed during decoding/,
  );
  const file = await formats.materializeVolume([source], 'test', 1, async () => Buffer.from([7]));
  assert.equal(fs.readFileSync(file)[0], 7);
});
