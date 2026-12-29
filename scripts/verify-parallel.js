#!/usr/bin/env node
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const zlib = require('node:zlib');

function binding() {
  const abi = process.platform === 'linux' ? '-gnu' : process.platform === 'win32' ? '-msvc' : '';
  const file = path.resolve(__dirname, '..', `niftispy_native.${process.platform}-${process.arch}${abi}.node`);
  return require(fs.existsSync(file) ? file : '../native/index.node');
}

function synthetic() {
  const raw = Buffer.alloc(352 + 256 * 256 * 128 * 2);
  raw.writeInt32LE(348);
  [3, 256, 256, 128, 1, 1, 1, 1].forEach((n, i) => raw.writeInt16LE(n, 40 + i * 2));
  raw.writeInt16LE(512, 70);
  raw.writeInt16LE(16, 72);
  for (let i = 0; i < 8; i++) raw.writeFloatLE(1, 76 + 4 * i);
  raw.writeFloatLE(352, 108);
  raw.write('n+1\0', 344);
  for (let i = 0; i < (raw.length - 352) / 2; i++) {
    const x = (i & 255) - 128,
      y = ((i >> 8) & 255) - 128,
      z = (i >> 16) - 64;
    raw.writeUInt16LE(x * x + y * y + z * z, 352 + i * 2);
  }
  return zlib.gzipSync(raw, { level: 2 });
}

async function verify(file, native) {
  const ref = zlib.gunzipSync(fs.readFileSync(file));
  for (const method of ['fastDecompressGzipFileAsync', 'fastDecompressGzipParallelAsync']) {
    const data = await native[method](file);
    assert.equal(data.length, ref.length, method + ' returned an unexpected byte count');
    assert.ok(ref.equals(data), method + ' disagrees with zlib');
    const h = JSON.parse(native.parseHeader(data));
    assert.ok(h && h.nx > 0 && h.ny > 0 && h.nz > 0, 'Invalid NIfTI header');
  }
  return ref.length;
}

async function run(input, benchmark) {
  const native = binding();
  const directory = !input && fs.mkdtempSync(path.join(os.tmpdir(), 'niftispy-gzip-'));
  try {
    const file = input ? path.resolve(input) : path.join(directory, 'synthetic.nii.gz');
    if (directory) fs.writeFileSync(file, synthetic());
    const bytes = await verify(file, native);
    console.log(`Verified both gzip decoders against zlib and parsed the header (${bytes} bytes).`);
    if (benchmark) await benchmark(native, file, bytes);
  } finally {
    if (directory) fs.rmSync(directory, { recursive: true, force: true });
  }
}

module.exports = { run, verify };
if (require.main === module) {
  run(process.argv[2]).catch((err) => {
    console.error(err.message);
    process.exitCode = 1;
  });
}
