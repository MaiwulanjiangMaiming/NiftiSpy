const fs = require('node:fs');
const { homedir } = require('node:os');
const { resolve } = require('node:path');

const root = resolve(__dirname, '..');

module.exports = function setRustFlags(env, nativeDir, targetDir, extraFlags = []) {
  // Encode paths as single arguments even when the checkout contains spaces.
  // Rust applies the last matching remap. Prefer specific source paths over HOME.
  const flags = env.CARGO_ENCODED_RUSTFLAGS?.split('\x1f') || env.RUSTFLAGS?.split(/\s+/).filter(Boolean) || [];
  const prefixes = [
    [homedir(), '/user'],
    [root, '/src'],
    [env.CARGO_HOME, '/cargo'],
    [targetDir, '/target'],
  ];
  for (const [dir, replacement] of prefixes) {
    if (!dir) continue;
    const paths = new Set([resolve(nativeDir, dir)]);
    if (fs.existsSync(dir)) paths.add(fs.realpathSync(dir));
    for (const name of paths) flags.push('--remap-path-prefix=' + name + '=' + replacement);
  }
  env.CARGO_ENCODED_RUSTFLAGS = flags.concat(extraFlags).join('\x1f');
};
