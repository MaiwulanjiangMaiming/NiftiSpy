const path = require('node:path');
const esbuild = require('esbuild');

// Bundle the production modules (including the embedded binary) with the
// same browser target used by the VSIX. No vscode API or DOM is required.
module.exports = function viewerRuntime(wasm = WebAssembly) {
  const modules = [
    'viewer/planeCache',
    'viewer/pixels',
    'viewer/colormaps',
    'viewer/paintQueue',
    'viewer/compareRenderer',
    'viewer/geometry',
    'viewer/mip',
    'viewer/mipRunner',
    'viewer/relayTransfer',
    'viewer/relayDecode',
    'viewer/relaySession',
    'wasmBridge',
  ];
  const code = esbuild.buildSync({
    stdin: {
      contents: modules.map((name) => "export * from './" + name + "';").join('\n'),
      resolveDir: path.resolve(__dirname, '../../webview'),
      loader: 'ts',
    },
    target: 'es2020',
    platform: 'browser',
    bundle: true,
    write: false,
    format: 'iife',
    globalName: 'api',
  }).outputFiles[0].text;
  return new Function('WebAssembly', code + ';return api;')(wasm);
};
