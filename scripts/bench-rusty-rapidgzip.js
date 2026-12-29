#!/usr/bin/env node
const assert = require('node:assert/strict');
const { performance } = require('node:perf_hooks');
const { run } = require('./verify-parallel');

async function benchmark(native, file, bytes) {
  // Verification warms both loaders. Alternate the first one to reduce ordering bias.
  const methods = [
    { name: 'Parallel', fn: 'fastDecompressGzipParallelAsync', samples: [] },
    { name: 'Oneshot', fn: 'fastDecompressGzipFileAsync', samples: [] },
  ];
  for (let i = 0; i < 6; i++) {
    for (const method of i % 2 ? methods.slice().reverse() : methods) {
      const start = performance.now();
      const result = await native[method.fn](file);
      method.samples.push(performance.now() - start);
      assert.equal(result.length, bytes, method.name + ' returned an unexpected byte count');
    }
  }
  const times = methods.map(({ name, samples }) => {
    samples.sort((a, b) => a - b);
    const mid = samples.length / 2;
    const median = (samples[mid - 1] + samples[mid]) / 2;
    const rate = (bytes / (1024 * 1024)) * (1000 / median);
    console.log(`${name} median of ${samples.length} warm runs: ${median.toFixed(2)} ms, ${rate.toFixed(1)} MiB/s`);
    return median;
  });
  console.log(`Oneshot time / parallel time: ${(times[1] / times[0]).toFixed(2)}x`);
}

run(process.argv[2], benchmark).catch((err) => {
  console.error(err.message);
  process.exitCode = 1;
});
