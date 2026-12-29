#!/usr/bin/env node
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const setRustFlags = require('./rust-flags');
const { join, resolve } = require('node:path');

const root = resolve(__dirname, '..');
const nativeDir = join(root, 'native');
const env = { ...process.env };
const target = env.CARGO_BUILD_TARGET || '';
const targetDir = resolve(nativeDir, env.CARGO_TARGET_DIR || 'target');
const stage = process.argv.includes('--stage');
const macTarget = target === 'x86_64-apple-darwin' ? 'x64' : target === 'aarch64-apple-darwin' ? 'arm64' : '';
if (stage && target && !(process.platform === 'darwin' && macTarget)) {
  throw new Error('Stage a native host build or one of the two macOS targets.');
}
const abi = process.platform === 'linux' ? '-gnu' : process.platform === 'win32' ? '-msvc' : '';
const variant = process.platform + '-' + (macTarget || process.arch) + abi;
const outputFile = stage ? join(root, 'niftispy_native.' + variant + '.node') : join(nativeDir, 'index.node');

setRustFlags(env, nativeDir, targetDir);
env.CARGO_PROFILE_RELEASE_STRIP ??= 'symbols';
const options = { cwd: nativeDir, stdio: 'inherit', env };
execFileSync('cargo', ['build', '--release', '--locked'], options);
const releaseDir = join(targetDir, target, 'release');
const candidates = ['libniftispy_native.dylib', 'libniftispy_native.so', 'niftispy_native.dll', 'niftispy_native.node'];
const built = candidates.map((file) => join(releaseDir, file)).find((file) => fs.existsSync(file));
if (!built) throw new Error('Native build finished without a N-API artifact.');

const tmp = outputFile + '.' + process.pid + '.tmp';
try {
  fs.copyFileSync(built, tmp);
  if (process.platform === 'darwin' && built.endsWith('.dylib')) {
    execFileSync('install_name_tool', ['-id', '@rpath/libniftispy_native.dylib', tmp], options);
    execFileSync('codesign', ['--sign', '-', '--force', '--timestamp=none', tmp], options);
    execFileSync('codesign', ['--verify', '--strict', tmp], options);
  }
  fs.renameSync(tmp, outputFile);
} finally {
  fs.rmSync(tmp, { force: true });
}
console.log('Copied native binding to ' + outputFile);
