#!/usr/bin/env node
// Optional regeneration only. npm run build and npm test use the tracked module.
const { execFileSync, spawnSync } = require('node:child_process');
const path = require('node:path');
const root = path.join(__dirname, '..');
const output = path.join(root, 'native-wasm', 'target', 'webview');
// Prefer the active rustup toolchain when it has the WASM target. This also
// handles macOS machines where Homebrew's host-only rustc is first on PATH.
const env = { ...process.env, RUSTFLAGS: (process.env.RUSTFLAGS || '') + ' -Ctarget-feature=+simd128 -Cstrip=symbols' };
const rustup = spawnSync('rustup', ['which', 'rustc'], { cwd: root, encoding: 'utf8' });
if (rustup.status === 0) {
  const bin = path.dirname(rustup.stdout.trim());
  if (require('node:fs').existsSync(path.resolve(bin, '../lib/rustlib/wasm32-unknown-unknown/lib'))) {
    env.PATH = bin + path.delimiter + env.PATH;
  }
}
execFileSync(
  'wasm-pack',
  [
    'build',
    'native-wasm',
    '--target',
    'web',
    '--release',
    '--no-opt',
    '--no-pack',
    '--out-dir',
    output,
    '--out-name',
    'niftispy_wasm',
    '--',
    '--locked',
    '--features',
    'window-only',
  ],
  {
    cwd: root,
    stdio: 'inherit',
    env,
  },
);
execFileSync(process.execPath, [path.join(__dirname, 'inline-wasm.js'), output], { cwd: root, stdio: 'inherit' });
