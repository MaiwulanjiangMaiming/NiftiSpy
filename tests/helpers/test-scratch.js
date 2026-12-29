const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');

// Each test file owns its bundles and fixtures, including during concurrent
// runs from the same checkout. Never point a test cleanup at the live cache.
module.exports = function testScratch() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'niftispy-suite-'));
  test.after(() => fs.rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));
  const isolatedCache = {
    name: 'isolated-materialization',
    setup(build) {
      build.onResolve({ filter: /^(?:node:)?os$/ }, () => ({ path: 'os', namespace: 'test' }));
      build.onLoad({ filter: /.*/, namespace: 'test' }, () => ({
        contents: 'export const tmpdir = () => ' + JSON.stringify(dir),
      }));
    },
  };
  return { dir, isolatedCache };
};
