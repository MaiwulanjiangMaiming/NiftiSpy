#!/usr/bin/env node
/**
 * Remote-SSH slice transport benchmark (local measurements + an explicit link
 * model). It runs the production LocalFileProxy and the production relay
 * decoder against a synthetic int16 volume, so the byte counts and host-side
 * timings are real. The projected scroll latencies are a model: adjust
 * RTT/MBPS for your tunnel; they are not a live SSH measurement.
 *
 *   node benchmarks/remote-slice-transport.js [nx] [nz] [rttMs] [mbps]
 */
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const zlib = require('node:zlib');
const Module = require('node:module');
const esbuild = require('esbuild');

const root = path.join(__dirname, '..');
const out = path.join(__dirname, 'tmp');
const NX = Number(process.argv[2] || 512);
const NZ = Number(process.argv[3] || 96);
const RTT_MS = Number(process.argv[4] || 60);
const MBPS = Number(process.argv[5] || 20);
const NY = NX;

async function loadProduction() {
  const built = await esbuild.build({
    stdin: {
      contents: `
        export * from './src/LocalFileProxy';
        export * from './src/proxy/hostRelay';
        export * from './src/proxy/previewTransport';
        export { encodePreviewBinary } from './src/nifti/previewEncoder';
        export * from './src/nifti/sliceExtractor';
        export * from './src/nifti/headerParser';
        export { benchConfig } from 'vscode';
      `,
      resolveDir: root,
      loader: 'ts',
    },
    bundle: true,
    platform: 'node',
    format: 'cjs',
    write: false,
    plugins: [
      {
        name: 'vscode-boundary',
        setup(build) {
          build.onResolve({ filter: /^vscode$/ }, () => ({ path: 'vscode', namespace: 'stub' }));
          build.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({
            contents: `
              export const env = { remoteName: 'ssh-remote' };
              export const benchConfig = {};
              export const workspace = { getConfiguration: () => ({ get: (key, fallback) => benchConfig[key] ?? fallback }) };
            `,
          }));
        },
      },
    ],
  });
  const filename = path.join(out, 'remote-slice-transport.cjs');
  const mod = new Module(filename, module);
  mod.filename = filename;
  mod.paths = Module._nodeModulePaths(path.dirname(filename));
  mod._compile(built.outputFiles[0].text, filename);
  return mod.exports;
}

function makeFixture() {
  fs.mkdirSync(out, { recursive: true });
  const base = path.join(out, `transport-${NX}x${NY}x${NZ}`);
  const nii = base + '.nii';
  const gz = nii + '.gz';
  if (!fs.existsSync(gz)) {
    console.log(`[fixture] generating ${NX}x${NY}x${NZ} int16 (${(NX * NY * NZ * 2 / 1048576).toFixed(0)} MiB)`);
    const data = Buffer.alloc(352 + NX * NY * NZ * 2);
    data.writeInt32LE(348, 0);
    data.writeInt16LE(3, 40);
    [NX, NY, NZ, 1].forEach((value, index) => data.writeInt16LE(value, 42 + index * 2));
    data.writeInt16LE(4, 70);
    data.writeInt16LE(16, 72);
    [1, 1, 1, 1].forEach((value, index) => data.writeFloatLE(value, 76 + index * 4));
    data.writeFloatLE(352, 108);
    data.writeFloatLE(1, 112);
    data.write('n+1\0', 344);
    let seed = 123456789;
    for (let z = 0; z < NZ; z++) {
      for (let y = 0; y < NY; y++) {
        for (let x = 0; x < NX; x++) {
          const radius =
            ((x - NX / 2) / (NX * 0.42)) ** 2 +
            ((y - NY / 2) / (NY * 0.42)) ** 2 +
            ((z - NZ / 2) / (NZ * 0.42)) ** 2;
          if (radius >= 1) continue;
          seed ^= seed << 13;
          seed ^= seed >>> 17;
          seed ^= seed << 5;
          data.writeInt16LE(800 + Math.floor((1 - radius) * 1800) + (seed & 127), 352 + 2 * ((z * NY + y) * NX + x));
        }
      }
    }
    fs.writeFileSync(nii, data);
    fs.writeFileSync(gz, zlib.gzipSync(data, { level: 6 }));
  }
  return { nii, gz, niiBytes: fs.statSync(nii).size, gzBytes: fs.statSync(gz).size };
}

async function medianTime(fn, runs = 7) {
  const times = [];
  let last;
  for (let i = 0; i < runs; i++) {
    const start = performance.now();
    last = await fn(i);
    times.push(performance.now() - start);
  }
  times.sort((a, b) => a - b);
  return { median: times[Math.floor(times.length / 2)], last };
}

async function measureTransport(prod, proxy, entryUrl, axis, index, factor) {
  const base = entryUrl.replace('/file/', '/slice/');
  const url = `${base}/${axis}/${index}?t=0&factor=${factor}`;
  const f32 = await prod.fetchHostSlice(url + '&fmt=f32', { acceptGzip: false });
  const raw = await prod.fetchHostSlice(url, { acceptGzip: false });
  const rawGz = await prod.fetchHostSlice(url, { acceptGzip: true });
  const timed = await medianTime(() => prod.fetchHostSlice(url, { acceptGzip: true }));
  return {
    factor,
    width: raw.width,
    height: raw.height,
    f32Bytes: f32.encodedBytes,
    rawBytes: raw.encodedBytes,
    rawGzipBytes: rawGz.encodedBytes,
    rawFormat: raw.format,
    rawDtype: raw.dtype,
    gzip: rawGz.gzip,
    hostMedianMs: +timed.median.toFixed(2),
  };
}

function projection(label, bytes, rttMs = RTT_MS, mbps = MBPS) {
  const transferMs = (bytes * 8) / (mbps * 1_000_000) * 1000;
  return { label, bytes, transferMs: +transferMs.toFixed(1), totalMs: +(rttMs + transferMs).toFixed(1) };
}

async function main() {
  const prod = await loadProduction();
  const fixture = makeFixture();
  const proxy = new prod.LocalFileProxy();
  await proxy.start();
  let previewSummary = null;
  const result = {
    date: new Date().toISOString(),
    environment: { platform: process.platform, arch: process.arch, node: process.version, cpus: os.cpus().length },
    shape: [NX, NY, NZ],
    source: { niiBytes: fixture.niiBytes, gzipBytes: fixture.gzBytes },
    model: { rttMs: RTT_MS, mbps: MBPS },
    transport: [],
    preview: null,
    projections: [],
  };
  try {
    const niiUrl = proxy.registerFile({ scheme: 'file', fsPath: fixture.nii, toString: () => `file://${fixture.nii}` });
    const niiEntry = proxy.getEntry(niiUrl.split('/').pop());
    niiEntry.size = fixture.niiBytes;
    const center = Math.floor(NZ / 2);
    for (const factor of [1, 2, 4]) {
      const row = await measureTransport(prod, proxy, niiUrl, 'axial', center, factor);
      result.transport.push({ source: 'nii', ...row });
    }

    const gzUrl = proxy.registerFile({ scheme: 'file', fsPath: fixture.gz, toString: () => `file://${fixture.gz}` });
    const gzEntry = proxy.getEntry(gzUrl.split('/').pop());
    gzEntry.size = fixture.gzBytes;
    const entryId = gzUrl.split('/').pop();
    const startedAt = performance.now();
    proxy.startGzipIndex(entryId);
    await proxy.whenGzipIndexReady(entryId);
    const scanMs = performance.now() - startedAt;
    result.gzipScanMs = +scanMs.toFixed(1);
    for (const factor of [1, 2, 4]) {
      const row = await measureTransport(prod, proxy, gzUrl, 'axial', center, factor);
      result.transport.push({ source: 'nii.gz', ...row });
    }

    // Preview frame: three orthogonal Float32 planes at the volume center.
    const header = prod.parseNiiHeaderQuick(fs.readFileSync(fixture.nii));
    const axial = prod.extractSingleSlice(new Uint8Array(fs.readFileSync(fixture.nii)), header, 'axial', center);
    const coronal = prod.extractSingleSlice(new Uint8Array(fs.readFileSync(fixture.nii)), header, 'coronal', Math.floor(NY / 2));
    const sagittal = prod.extractSingleSlice(new Uint8Array(fs.readFileSync(fixture.nii)), header, 'sagittal', Math.floor(NX / 2));
    const planes = { axial, coronal, sagittal };
    const sliceIdx = { axial: center, coronal: Math.floor(NY / 2), sagittal: Math.floor(NX / 2) };
    const previewTimes = [];
    let previewFrame;
    for (let i = 0; i < 5; i++) {
      const t = performance.now();
      previewFrame = await prod.encodePreviewFrame(header, planes, 0, 3000, sliceIdx);
      previewTimes.push(performance.now() - t);
    }
    previewTimes.sort((a, b) => a - b);
    const rawPreviewBytes = prod.encodePreviewBinary(header, planes, 0, 3000, sliceIdx).byteLength;
    result.preview = {
      rawFloat32Bytes: axial.byteLength + coronal.byteLength + sagittal.byteLength,
      uncompressedFrameBytes: rawPreviewBytes,
      frameBytes: previewFrame.frame.byteLength,
      gzip: previewFrame.gzip,
      medianEncodeMs: +previewTimes[Math.floor(previewTimes.length / 2)].toFixed(1),
    };
    previewSummary = result.preview;

    const base = result.transport.find((row) => row.source === 'nii.gz' && row.factor === 1);
    const raw = result.transport.find((row) => row.source === 'nii.gz' && row.factor === 2);
    const transferMs = (bytes) => (bytes * 8) / (MBPS * 1_000_000) * 1000;
    const steady = (label, bytes, window = 2) => {
      const perPlane = transferMs(bytes);
      return {
        label,
        bytes,
        transferMs: +perPlane.toFixed(1),
        totalMs: +((RTT_MS + window * perPlane) / window).toFixed(1),
      };
    };
    result.projections.push(
      projection('v1 Float32, no prefetch', base.f32Bytes),
      projection('v2 raw+gzip, no prefetch', base.rawGzipBytes),
      steady('v2 raw+gzip, prefetch 2', base.rawGzipBytes),
      projection('v1 Float32, factor=2', raw.f32Bytes),
      projection('v2 raw+gzip, factor=2', raw.rawGzipBytes),
      steady('v2 factor=2, prefetch 2', raw.rawGzipBytes),
    );
    result.prefetchSteadyMs = {
      factor1: steady('f1', base.rawGzipBytes).totalMs,
      factor2: steady('f2', raw.rawGzipBytes).totalMs,
    };
    result.previewProjection = {
      uncompressedFrame: projection('binary frame', rawPreviewBytes),
      v2GzipFrame: projection('preview v2', previewFrame.frame.byteLength),
      encodeMs: result.preview.medianEncodeMs,
    };
  } finally {
    proxy.stop();
    prod.disposeHostSliceAgent?.();
  }

  const report = path.join(out, `remote-slice-transport-${NX}x${NZ}.json`);
  fs.writeFileSync(report, JSON.stringify(result, null, 2) + '\n');

  console.log(`\nRemote slice transport — ${NX}×${NY}×${NZ} int16, gzip ${(fixture.gzBytes / 1048576).toFixed(1)} MiB`);
  console.log(`model: RTT=${RTT_MS}ms  bandwidth=${MBPS} Mbps\n`);
  console.log('Wire bytes per center axial plane:');
  for (const row of result.transport) {
    console.log(
      `  ${row.source.padEnd(6)} factor=${String(row.factor).padEnd(2)} ${row.width}x${row.height}  ` +
        `f32=${(row.f32Bytes / 1024).toFixed(0)} KiB  raw=${(row.rawBytes / 1024).toFixed(0)} KiB  ` +
        `raw+gz=${(row.rawGzipBytes / 1024).toFixed(0)} KiB  host=${row.hostMedianMs}ms`,
    );
  }
  console.log('\nProjected per-slice latency (RTT + wire transfer):');
  console.log('  (prefetch 2 = steady-state with two planes kept in flight; first step still pays full latency)');
  for (const row of result.projections) {
    console.log(`  ${row.label.padEnd(30)} ${String(row.totalMs).padStart(7)} ms  (${(row.bytes / 1024).toFixed(0)} KiB)`);
  }
  console.log('\nFirst-preview payload:');
  console.log(
    `  binary frame ${(previewSummary.uncompressedFrameBytes / 1024).toFixed(0)} KiB → v2 gzip frame ` +
      `${(previewSummary.frameBytes / 1024).toFixed(0)} KiB  (encode ${previewSummary.medianEncodeMs}ms)`,
  );
  console.log(`\nReport: ${report}`);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
