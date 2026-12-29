import { volumeView, sampleRange } from '../../src/nifti/voxelData';
/**
 * Download / transport engine: chunked and parallel range download, streaming
 * decompression, early preview emission, raw volume parsing and the
 * `loadVolume` / `loadVolumeFromData` entry points.
 *
 * Worker state is shared through the live maps/sets exposed by `TransferHost`.
 */
import type { NiiHeader } from '../nii-parser';
import {
  MAX_RETRIES,
  RETRY_DELAY_BASE,
  DEFAULT_IDLE_TIMEOUT_MS,
  sleep,
  clampIdleTimeout,
  readStreamChunkWithWatchdog,
  readBodyWithWatchdog,
  fetchHeadersWatchdog,
  fetchRangeBytesWithRetry,
  fetchWithRetry,
  getPreferredChunkSize,
  getPreferredConcurrency,
  throwIfAborted,
} from './net';
import { computeAdaptiveParams, computeProbeSize } from './adaptive';
import {
  allocateVolume,
  writeVoxelRange,
  chunkedInput,
  gzipDecoder,
  VolumeStream,
  volumeBytes,
  type VolumeBytes,
} from './decompress';
import { asError, isAbortError } from '../../src/errors';

/** Everything the transfer engine needs from the worker message loop. */
export interface TransferHost {
  getHeadCache(): Map<string, { totalSize: number; acceptRanges: boolean }>;
  getVolumeControllers(): Map<number, AbortController>;
  getEarlyPreviewSent(): Set<number>;
  getHostParsedHeaders(): Map<number, NiiHeader>;
  cancelVolumeLoad(id: number): void;
  tryFetchPreviewVolume(
    proxyUrl: string,
    id: number,
    signal: AbortSignal,
    estimatedBps?: number,
    isGzip?: boolean,
  ): Promise<boolean>;
}

// A pool round that makes no progress at all (every chunk failed) means the
// link is down — retrying further is pointless. Otherwise, up to this many
// rounds refetch ONLY the missing chunks (resume): the decompressor stream
// and all completed-but-unfed chunks stay alive across rounds, so resume
// costs zero extra memory and zero re-download of completed bytes.
const MAX_POOL_ROUNDS = 3;

// A gzip low-res preview makes the proxy inflate the ENTIRE stream into a
// seekable disk cache before it can answer (handlePreviewVolume →
// ensureGzipScan → unpackGzipToCache). Below this compressed size the full
// volume lands sooner than that preview, and the server-side unpack competes
// with the tunnel for CPU and disk — so small gzip files skip the preview.
const GZIP_PREVIEW_MIN_BYTES = 2 * 1024 * 1024;

// Small gzip files use one continuous decompressor across the probe and
// remaining range. Do not buffer the whole download before emitting a slice.
const SINGLE_SHOT_GZIP_MAX_BYTES = 24 * 1024 * 1024;

export class TransferEngine {
  constructor(private readonly host: TransferHost) {}

  // A decompressor may emit tens of thousands of small chunks. Limit UI
  // updates while keeping the viewer's stall watchdog alive during retries.
  private readonly progress = new WeakMap<AbortSignal, { time: number; value: number }>();

  private reportProgress(id: number, signal: AbortSignal, value: number, stage: string, immediate = false): void {
    if (signal.aborted) return;
    const previous = this.progress.get(signal);
    const time = performance.now();
    // An incomplete range can take longer than the viewer's 15 s stall
    // threshold. Repeat a percentage only on real traffic and at most
    // once every two seconds. Never keep a silent connection alive.
    if (!immediate && previous && time - previous.time < (value <= previous.value ? 2000 : 60)) return;
    value = Math.max(previous?.value ?? 0, Math.min(1, value));
    this.progress.set(signal, { time, value });
    self.postMessage({ id, type: 'progress', value, stage });
  }

  private readRange(
    url: string,
    start: number,
    end: number,
    idleMs: number,
    signal: AbortSignal,
    id: number,
  ): Promise<Uint8Array> {
    return fetchRangeBytesWithRetry(url, start, end, idleMs, signal, MAX_RETRIES, () =>
      this.reportProgress(id, signal, 0.02, 'downloading (parallel)'),
    );
  }

  private finishLoad(id: number, controller: AbortController): void {
    // A superseded request must never clear a newer request's state.
    const controllers = this.host.getVolumeControllers();
    if (controllers.get(id) !== controller) return;
    controllers.delete(id);
    this.host.getEarlyPreviewSent().delete(id);
    this.host.getHostParsedHeaders().delete(id);
    controller.abort(); // Cancel a late background /preview-volume fetch.
  }

  /**
   * Stage trace for the host's "NiftiSpy Performance" output channel. Sent
   * through the worker message port (the viewer forwards it) so a stalled
   * Remote-SSH load can be diagnosed from the extension host log alone.
   */
  private log(id: number, line: string): void {
    try {
      self.postMessage({ id, type: 'log', line });
    } catch {
      /* diagnostics must never break a transfer */
    }
  }

  async handleLoadVolume(
    id: number,
    url: string,
    isGzip: boolean,
    directFetchUrl?: string,
    estimatedBps = 0,
    estimatedRttMs = 0,
    preParsedHeader?: NiiHeader,
  ): Promise<void> {
    const volumeControllers = this.host.getVolumeControllers();
    this.host.cancelVolumeLoad(id);
    const controller = new AbortController();
    volumeControllers.set(id, controller);
    const signal = controller.signal;

    // Host-parsed formats (npy/npz/nrrd/mha/mrc/mgh): the byte stream contains
    // no NIfTI header, so header discovery and the proxy's NIfTI-only
    // /preview-volume endpoint are both inapplicable. The host already sent the
    // header; we only need the voxel bytes.
    if (preParsedHeader) this.host.getHostParsedHeaders().set(id, preParsedHeader);

    // For remote files, prefer the direct URL over the localhost proxy.
    // The proxy adds a full round-trip and double-hops every byte through
    // Node.js (remote → proxy → worker). Direct fetch eliminates this,
    // cutting latency by 30-50% on high-bandwidth links.
    // If direct fetch fails (CORS, no Range support), we fall back to proxy.
    const fetchUrl = directFetchUrl || url;
    try {
      this.reportProgress(id, signal, 0.02, 'downloading', true);

      // ── Low-res preview volume (Stage 1: .nii, Stage 2: .nii.gz) ──
      // The proxy exposes /preview-volume/{id}?factor=N which streams the
      // remote file, subsamples every N-th voxel, and returns a complete
      // low-res Float32 volume. For .nii it uses parallel Range requests;
      // for .nii.gz it scans through the last sampled z, near the stream
      // end. Subsampling shrinks the response, not the required inflate span.
      // Falls back silently if the endpoint is unavailable.
      //
      // The preview is NOT fired here: the factor choice depends on the REAL
      // link bandwidth, which is only known after the range probe inside the
      // primary download path completes.  Firing early with a stale session
      // estimate would pick factor=8 on a VPN and stall the first image.
      // `firePreview` is invoked by parallelDownloadWithEarlyPreview right
      // after measurement; all fallback paths (streaming / chunked) emit
      // their own partial previews, so no path is left without one.
      // The preview goes through the localhost proxy (subsampling
      // server-side) while the full download goes direct to the remote
      // origin — different connections, fully overlapped.
      const firePreview = preParsedHeader
        ? undefined
        : (measuredBps: number) => {
            this.host.tryFetchPreviewVolume(url, id, signal, measuredBps, isGzip).catch((err) => {
              // AbortError is expected when the load is cancelled — swallow it to
              // avoid an unhandled rejection (this promise is intentionally not awaited).
              if (isAbortError(err)) return;
            });
          };

      let rawData: VolumeBytes;

      // ── Primary path: parallel download with early preview ──
      // This combines a small range probe (for link measurement + header +
      // preview) with parallel range requests (for bandwidth saturation).
      // For gzip, chunks are fed to a streaming decompressor in order,
      // overlapping download + decompress. This is 3-8x faster than
      // single-stream download on high-bandwidth links.
      // Try direct remote URL first; if it fails (CORS, no Range), fall back
      // to the localhost proxy URL.
      try {
        rawData = await this.parallelDownloadWithEarlyPreview(
          fetchUrl,
          id,
          isGzip,
          signal,
          estimatedBps,
          estimatedRttMs,
          firePreview,
        );
        throwIfAborted(signal);
      } catch (err) {
        if (isAbortError(err)) throw err;
        this.log(id, `primary path failed (${asError(err).message}) — fallback 1`);

        // If direct fetch failed and we have a different proxy URL, retry via proxy
        const retryUrl = fetchUrl !== url ? url : fetchUrl;

        // Fallback 1: streaming path (single GET, overlap download + decompress)
        try {
          rawData = await this.streamUrl(retryUrl, id, isGzip, signal);
        } catch (err2) {
          if (isAbortError(err2)) throw err2;
          this.log(id, `fallback 1 failed (${asError(err2).message}) — fallback 2`);
          const bytes = await this.downloadChunked(retryUrl, id, isGzip, signal);
          throwIfAborted(signal);
          rawData = isGzip
            ? await this.readVolumeStream(chunkedInput(bytes), id, true, signal)
            : volumeBytes(bytes, false, preParsedHeader);
        }
      }
      throwIfAborted(signal);
      this.processRawVolume(rawData, id, signal);
    } finally {
      this.finishLoad(id, controller);
    }
  }

  async handleLoadVolumeFromData(id: number, message: { rawData: ArrayBuffer; isGzip?: boolean }): Promise<void> {
    this.host.cancelVolumeLoad(id);
    const controller = new AbortController();
    this.host.getVolumeControllers().set(id, controller);
    const signal = controller.signal;
    try {
      this.reportProgress(id, signal, 0.02, 'parsing', true);
      const bytes = new Uint8Array(message.rawData);
      const volume = message.isGzip
        ? await this.readVolumeStream(chunkedInput(bytes), id, true, signal)
        : volumeBytes(bytes, false);
      throwIfAborted(signal);
      this.processRawVolume(volume, id, signal);
    } finally {
      this.finishLoad(id, controller);
    }
  }

  private async downloadChunked(url: string, id: number, isGzip: boolean, signal: AbortSignal): Promise<Uint8Array> {
    const headCache = this.host.getHeadCache();
    const chunkSize = Math.min(getPreferredChunkSize(url), 8 * 1024 * 1024);
    const MAX_CONCURRENT = Math.min(getPreferredConcurrency(url), 4);
    let totalSize = 0;
    let acceptRanges = false;
    const cached = headCache.get(url);
    if (cached) {
      totalSize = cached.totalSize;
      acceptRanges = cached.acceptRanges;
    } else {
      try {
        // For localhost proxy, HEAD is fast (no remote round-trip).
        // For remote URLs, HEAD may fail or be slow — skip if it times out.
        const headResp = await fetchWithRetry(url, { method: 'HEAD' }, MAX_RETRIES, signal);
        if (headResp.ok) {
          totalSize = Number(headResp.headers.get('Content-Length') || 0);
          acceptRanges = headResp.headers.get('Accept-Ranges') === 'bytes';
          headCache.set(url, { totalSize, acceptRanges });
        }
      } catch (err) {
        if (isAbortError(err)) throw err;
        // HEAD failed — will fall through to single GET
      }
    }

    if (totalSize > 0 && acceptRanges && totalSize > chunkSize) {
      // Calculate all chunk ranges upfront
      const ranges: { offset: number; end: number }[] = [];
      let offset = 0;
      while (offset < totalSize) {
        const end = Math.min(offset + chunkSize - 1, totalSize - 1);
        ranges.push({ offset, end });
        offset = end + 1;
      }

      // Pre-allocate result buffer and write chunks directly at correct positions
      const result = new Uint8Array(totalSize);
      let received = 0;

      // Semaphore-based parallel download pool
      let running = 0;
      let nextIdx = 0;
      let poolError: Error | null = null;

      await new Promise<void>((resolve, reject) => {
        const tryLaunch = (): void => {
          while (running < MAX_CONCURRENT && nextIdx < ranges.length && !poolError) {
            const idx = nextIdx++;
            const { offset: off, end } = ranges[idx];
            running++;

            (async () => {
              try {
                throwIfAborted(signal);
                // Watchdog-protected range fetch: chunk-level TimeoutError is
                // retried internally, so a frozen VPN fails fast per chunk
                // instead of hanging one of the pool slots forever.
                const chunkData = await this.readRange(url, off, end, DEFAULT_IDLE_TIMEOUT_MS, signal, id);
                result.set(chunkData, off);
                received += chunkData.byteLength;
                this.reportProgress(id, signal, 0.02 + (received / totalSize) * (isGzip ? 0.3 : 0.7), 'downloading');
              } catch (err) {
                poolError = asError(err);
              }

              running--;
              if (poolError) {
                reject(poolError);
                return;
              }
              if (nextIdx >= ranges.length && running === 0) {
                resolve();
              } else {
                tryLaunch();
              }
            })();
          }
          // Edge case: no ranges to download
          if (ranges.length === 0) resolve();
        };

        tryLaunch();
      });

      return result;
    }

    const resp = await fetchWithRetry(url, undefined, MAX_RETRIES, signal);
    if (!resp.ok) throw new Error(`Fetch failed: ${resp.status}`);

    const contentLength = Number(resp.headers.get('Content-Length') || 0);

    // Whole-body read with idle watchdog + progress reporting: a server that
    // stalls mid-stream fails with TimeoutError instead of hanging forever.
    return readBodyWithWatchdog(resp, DEFAULT_IDLE_TIMEOUT_MS, signal, (received) => {
      if (contentLength > 0) {
        this.reportProgress(id, signal, 0.02 + (received / contentLength) * (isGzip ? 0.3 : 0.7), 'downloading');
      }
    });
  }

  private processRawVolume(volume: VolumeBytes, id: number, signal: AbortSignal): void {
    const { header } = volume;
    const { nx, ny, nz, datatype } = header;
    const slope = header.scl_slope || 1,
      inter = header.scl_slope ? header.scl_inter || 0 : 0;
    const nativeData = volumeView(volume.data, header, volume.offset, 'owned');
    const needsConversion = slope !== 1 || inter !== 0;
    this.reportProgress(id, signal, 0.9, 'computing range', true);
    const { min, max } = sampleRange(nativeData, header);
    throwIfAborted(signal);

    // Skip preview if already sent via early streaming decompress — avoid
    // wasting CPU computing 3 slices that will be discarded.
    const earlyPreviewSent = this.host.getEarlyPreviewSent();
    const skipPreview = earlyPreviewSent.has(id);
    if (skipPreview) earlyPreviewSent.delete(id);

    if (!skipPreview) {
      const axMid = Math.floor(nz / 2);
      const coMid = Math.floor(ny / 2);
      const saMid = Math.floor(nx / 2);

      const previewSlices: { axial: Float32Array; coronal: Float32Array; sagittal: Float32Array } = {
        axial: new Float32Array(nx * ny),
        coronal: new Float32Array(0), // placeholder — GPU will render
        sagittal: new Float32Array(0), // placeholder — GPU will render
      };

      {
        const base = axMid * ny * nx;
        const src =
          nativeData instanceof Float32Array ? (nativeData as Float32Array).subarray(base, base + nx * ny) : null;
        if (src && !needsConversion) {
          previewSlices.axial.set(src);
        } else if (src && needsConversion) {
          previewSlices.axial.set(src);
          for (let i = 0; i < nx * ny; i++) previewSlices.axial[i] = previewSlices.axial[i] * slope + inter;
        } else if (needsConversion) {
          for (let i = 0; i < nx * ny; i++) {
            if (i % 4096 === 0) throwIfAborted(signal);
            previewSlices.axial[i] = (nativeData as ArrayLike<number>)[base + i] * slope + inter;
          }
        } else {
          for (let i = 0; i < nx * ny; i++) {
            if (i % 4096 === 0) throwIfAborted(signal);
            previewSlices.axial[i] = (nativeData as ArrayLike<number>)[base + i];
          }
        }
      }

      self.postMessage(
        {
          id,
          type: 'preview',
          header,
          slices: previewSlices,
          globalMin: min,
          globalMax: max,
          sliceIdx: { axial: axMid, coronal: coMid, sagittal: saMid },
          slope,
          inter,
        },
        [previewSlices.axial.buffer, previewSlices.coronal.buffer, previewSlices.sagittal.buffer],
      );
    }

    throwIfAborted(signal);
    const voxelData = nativeData;
    this.reportProgress(id, signal, 1, 'done', true);

    self.postMessage(
      {
        id,
        type: 'volume',
        header,
        voxelData,
        globalMin: min,
        globalMax: max,
        datatype,
        slope,
        inter,
      },
      [voxelData.buffer],
    );
  }

  private emitEarlyPreview(volume: VolumeBytes, id: number): void {
    if (this.host.getEarlyPreviewSent().has(id)) return;
    const { header, data, offset } = volume;
    const { nx, ny } = header;
    if (data.length - offset < nx * ny * header.bytesPerVoxel) return;
    const slope = header.scl_slope || 1;
    const inter = header.scl_slope ? header.scl_inter || 0 : 0;
    const slice = volumeView(data, { ...header, nz: 1, nt: 1 }, offset);
    const axialSlice = new Float32Array(nx * ny);
    let min = Infinity,
      max = -Infinity;
    for (let i = 0; i < axialSlice.length; i++) {
      axialSlice[i] = slice[i] * slope + inter;
      const value = axialSlice[i];
      if (!Number.isFinite(value)) continue;
      if (value < min) min = value;
      if (value > max) max = value;
    }
    if (!Number.isFinite(min)) min = 0;
    if (max <= min) max = min + 1;

    const coMid = Math.floor(ny / 2);
    const saMid = Math.floor(nx / 2);

    self.postMessage(
      {
        id,
        type: 'preview',
        partialPreview: true,
        header,
        slices: {
          axial: axialSlice,
          coronal: new Float32Array(0),
          sagittal: new Float32Array(0),
        },
        globalMin: min,
        globalMax: max,
        sliceIdx: { axial: 0, coronal: coMid, sagittal: saMid },
        slope,
        inter,
      },
      [axialSlice.buffer],
    );

    this.host.getEarlyPreviewSent().add(id);
  }

  /**
   * High-performance parallel download with early preview.
   *
   * This is the primary loading path for all files. It combines:
   *  1. A small range probe (first 1MB) to get total size + parse header + emit preview
   *  2. Parallel range requests for the rest of the file (saturates bandwidth)
   *  3. For gzip: streaming decompression fed by ordered chunk arrival
   *  4. For uncompressed: direct write to pre-allocated buffer
   *
   * This eliminates the HEAD request RTT, uses parallel downloads for
   * bandwidth saturation, and provides early preview from the probe data.
   */
  private async parallelDownloadWithEarlyPreview(
    url: string,
    id: number,
    isGzip: boolean,
    signal: AbortSignal,
    estimatedBps = 0,
    estimatedRttMs = 0,
    firePreview?: (measuredBps: number) => void,
  ): Promise<VolumeBytes> {
    // ── Step 1: Range probe to get total size + first data ──
    // Probe size is chosen by network quality: tiny on slow links for fast
    // preview, slightly larger on high-RTT links to cover bigger first slices.
    const PROBE_SIZE = computeProbeSize(estimatedBps, estimatedRttMs);

    // Probe fetch with idle-watchdog + one retry: on a stalled link the probe
    // itself would otherwise hang before any measurement exists. The watchdog
    // covers the headers phase (TTFB) — a frozen VPN never rejects the fetch
    // promise, it just leaves it pending forever. fetchWithRetry alone has no
    // such timeout, so it must not be used here.
    let probeResp: Response | null = null;
    const probeStart = performance.now();
    for (let attempt = 0; attempt < 2 && !probeResp; attempt++) {
      throwIfAborted(signal);
      try {
        probeResp = await fetchHeadersWatchdog(
          url,
          {
            headers: { Range: `bytes=0-${PROBE_SIZE - 1}` },
          },
          DEFAULT_IDLE_TIMEOUT_MS,
          signal,
        );
        // Retry only on retryable statuses; hand back others for the caller's
        // status checks below (200/206 handling).
        const st = probeResp.status;
        if (st !== 200 && st !== 206 && attempt === 0) {
          try {
            await probeResp.body?.cancel();
          } catch {
            /* ignore */
          }
          probeResp = null;
          await sleep(RETRY_DELAY_BASE, signal);
        }
      } catch (err) {
        if (isAbortError(err)) throw err;
        if (attempt === 1) throw err;
        await sleep(RETRY_DELAY_BASE, signal);
      }
    }
    // TTFB of the probe ≈ one link round trip (used as the RTT estimate).
    const probeHeaderMs = performance.now() - probeStart;
    if (!probeResp) throw new Error('Probe failed');

    // If server doesn't support ranges (returns 200), fall back to streaming
    if (probeResp.status === 200) {
      if (!probeResp.body) throw new Error('No response body for streaming');
      return this.readVolumeStream(probeResp.body, id, isGzip, signal);
    }

    if (probeResp.status !== 206) {
      throw new Error(`Probe failed: ${probeResp.status}`);
    }

    // Extract total size from Content-Range header
    let totalSize = 0;
    const contentRange = probeResp.headers.get('Content-Range') || '';
    const crMatch = contentRange.match(/\/(\d+)/);
    if (crMatch) totalSize = parseInt(crMatch[1]);

    if (!totalSize) {
      // No Content-Range — can't do parallel download, fall back
      probeResp.body?.cancel();
      return this.streamUrl(url, id, isGzip, signal);
    }

    // Check if this is a remote source to tune chunk size.
    // Direct remote URLs (not localhost proxy) are always "remote".
    // Proxy URLs may have X-Remote-Source header — set by the proxy when it
    // runs inside a remote extension host, marking that the request traversed
    // the SSH tunnel (the URL still LOOKS like 127.0.0.1 from the local side).
    const isLocalhost = url.startsWith('http://127.0.0.1') || url.startsWith('http://localhost');
    const isRemote = !isLocalhost || probeResp.headers.get('X-Remote-Source') === 'true';

    // Start decoding the probe body immediately. Waiting for its EOF hides
    // slices already received on slow links, even when the entire file fits
    // in this one response. Small gzip downloads continue with only the
    // missing range, through the same decompressor (no prefix re-download).
    if (isGzip && totalSize <= SINGLE_SHOT_GZIP_MAX_BYTES) {
      const match = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(contentRange);
      if (!match || Number(match[1]) !== 0 || !probeResp.body) throw new Error('Invalid gzip probe range');
      return this.streamingGzipRanges(
        url,
        probeResp,
        Number(match[2]) + 1,
        totalSize,
        id,
        signal,
        clampIdleTimeout(estimatedRttMs),
      );
    }

    // ── Measure the link BEFORE launching anything bandwidth-hungry ──
    // The probe is the only ground truth for THIS link right now; stale
    // session defaults (10Mbps) would pick 6MB+ chunks on a VPN.
    const bodyStart = performance.now();
    const probeData = await readBodyWithWatchdog(probeResp, DEFAULT_IDLE_TIMEOUT_MS, signal, () =>
      this.reportProgress(id, signal, 0.02, 'downloading (probe)'),
    );
    const bodyMs = Math.max(1, performance.now() - bodyStart);
    const measuredBps = Math.min((probeData.byteLength / bodyMs) * 1000 * 8, 1024 * 1024 * 1024);
    const measuredRttMs = Math.max(1, probeHeaderMs);
    // Feed the viewer's estimator so slice-quality adaptation reacts from the
    // very first load (interactive downsampling, preview factor choice).
    this.reportBandwidthSample(id, probeData.byteLength, bodyMs, measuredRttMs);

    // Now that the link is measured, fire the low-res preview fetch with a
    // factor scaled to the REAL bandwidth (it must not stall the first image).
    // Small gzip files are the exception: the proxy would have to inflate the
    // whole stream to answer, which is slower than just finishing the download.
    if (!isGzip || totalSize >= GZIP_PREVIEW_MIN_BYTES) firePreview?.(measuredBps);

    const { chunkSize: CHUNK_SIZE, maxConcurrent: MAX_CONCURRENT } = computeAdaptiveParams(
      measuredBps || estimatedBps,
      measuredRttMs || estimatedRttMs,
      isRemote,
      totalSize,
    );
    const idleMs = clampIdleTimeout(measuredRttMs || estimatedRttMs);

    const match = /^bytes 0-(\d+)\/(\d+)$/.exec(contentRange);
    if (!match || Number(match[1]) + 1 !== probeData.length || probeData.length > totalSize) {
      throw new Error('Incomplete or invalid probe range');
    }
    if (totalSize === probeData.length) {
      return volumeBytes(probeData, false, this.host.getHostParsedHeaders().get(id));
    }

    // Limit in-flight bytes. A fast probe must not turn a large file into
    // one simultaneous batch of requests competing with interactive slices.
    const chunkSize = Math.min(CHUNK_SIZE, 8 * 1024 * 1024);
    const concurrency = Math.min(MAX_CONCURRENT, Math.floor((32 * 1024 * 1024) / chunkSize));

    // ── Step 2: For gzip — streaming decompress with ordered chunk feeding ──
    if (isGzip) {
      return this.parallelGzipDownload(url, id, signal, totalSize, probeData, chunkSize, concurrency, idleMs);
    }

    // ── Step 3: For uncompressed — direct parallel download ──
    return this.parallelNiiDownload(url, id, signal, totalSize, probeData, chunkSize, concurrency, idleMs);
  }

  /**
   * Parallel gzip download with streaming decompression.
   * Downloads compressed chunks in parallel, feeds them to the decompressor
   * in order, and emits early preview from the first decompressed slice.
   */
  private async parallelGzipDownload(
    url: string,
    id: number,
    signal: AbortSignal,
    totalSize: number,
    probeData: Uint8Array,
    chunkSize: number,
    maxConcurrent: number,
    idleMs: number,
  ): Promise<VolumeBytes> {
    const ds = gzipDecoder();
    const writer = ds.writable.getWriter();
    const reader = ds.readable.getReader();
    const volume = new VolumeStream(
      true,
      (data) => this.emitEarlyPreview(data, id),
      this.host.getHostParsedHeaders().get(id),
    );
    // Decompressor/write failures are fatal — refetching network bytes cannot
    // fix a broken stream, so resume rounds must not be attempted for them.
    // Declared BEFORE the reader loop so its failure handler can record the
    // first fatal error and unblock the download pool instead of leaving it
    // waiting for chunks that can never be fed.
    let fatalStreamError: Error | null = null;

    // Concurrent decompression reader — runs alongside downloads
    const decompressPromise = (async () => {
      for (;;) {
        throwIfAborted(signal);
        const { done, value } = await reader.read();
        if (done) break;

        throwIfAborted(signal);
        volume.push(value);
        this.reportProgress(id, signal, 0.02 + volume.fraction * 0.85, 'decompressing (parallel)');
      }
    })().catch((err) => {
      // The stream is dead. Keep the FIRST failure (it is the root cause) and
      // abort the writable side so pending/future writes reject instead of
      // waiting forever for a stream that will never drain again.
      fatalStreamError = fatalStreamError || asError(err);
      void reader.cancel(fatalStreamError).catch(() => {});
      try {
        writer.abort(fatalStreamError).catch(() => {});
      } catch {
        /* writer already released — stream cleanup is best effort */
      }
    });

    const remainingStart = probeData.byteLength;
    const numChunks = Math.ceil((totalSize - remainingStart) / chunkSize);

    // Ordered chunk buffer with back-pressure — limit pending size
    const pending = new Map<number, Uint8Array>();
    const MAX_PENDING = maxConcurrent * 2;
    let nextFeedIdx = 0;
    let downloadError: Error | null = null;

    // Serialize writes in file order. Each input buffer is already
    // contiguous. Joining a batch here would duplicate all pending bytes.
    let feedingChain = Promise.resolve();
    const feedIfReady = (): Promise<void> => {
      feedingChain = feedingChain.then(async () => {
        while (pending.has(nextFeedIdx) && !fatalStreamError) {
          const data = pending.get(nextFeedIdx)!;
          pending.delete(nextFeedIdx++);
          try {
            throwIfAborted(signal);
            await writer.write(data);
          } catch (err) {
            fatalStreamError ??= asError(err);
          }
        }
      });
      return feedingChain;
    };

    // Chunks completed across ALL rounds (survives round boundaries → resume).
    const fetchedIdx = new Set<number>();
    let successCount = 0;
    let failureCount = 0;
    let effectiveMaxConcurrent = maxConcurrent;

    /**
     * One pool round: fetch every chunk not yet in `fetchedIdx`. A failing
     * chunk does NOT kill the round — in-flight chunks finish, then the round
     * ends and the caller decides whether to resume with another round.
     */
    const runPoolRound = (firstGapIdx: number): Promise<void> =>
      new Promise((resolve, reject) => {
        let running = 0;
        let launched = 0;
        let settled = false;
        const settle = (fn: () => void): void => {
          if (settled) return;
          settled = true;
          fn();
        };
        // A broken decompressor never recovers. Reject the round the moment it
        // is noticed instead of waiting for chunks that can never be fed — that
        // wait is what left the worker (and the loading bar) hanging forever.
        const rejectIfStreamBroken = (): boolean => {
          const fatal = fatalStreamError;
          if (!fatal) return false;
          settle(() => reject(fatal));
          return true;
        };
        const tryLaunch = (): void => {
          while (running < effectiveMaxConcurrent && launched < numChunks && !fatalStreamError) {
            // Leave the next index untouched when the window is full.
            // When the first missing chunk lands, the window moves with it.
            if (launched >= nextFeedIdx + MAX_PENDING && launched > firstGapIdx) break;
            const idx = launched++;
            if (fetchedIdx.has(idx)) continue;
            const start = remainingStart + idx * chunkSize;
            const end = Math.min(start + chunkSize - 1, totalSize - 1);
            running++;

            (async () => {
              const chunkStartTime = performance.now();
              try {
                throwIfAborted(signal);
                const data = await this.readRange(url, start, end, idleMs, signal, id);
                fetchedIdx.add(idx);
                successCount++;
                throwIfAborted(signal);
                this.reportBandwidthSample(id, data.byteLength, Math.max(1, performance.now() - chunkStartTime));
                pending.set(idx, data);
                await feedIfReady();
              } catch (err) {
                if (isAbortError(err)) {
                  downloadError = asError(err);
                  settle(() => reject(err));
                  return;
                }
                failureCount++;
                // Adaptive backoff: if failure rate is high, reduce concurrency
                // to ease pressure on a struggling network and avoid cascading timeouts.
                const totalAttempts = successCount + failureCount;
                if (totalAttempts > 3 && failureCount / totalAttempts > 0.15) {
                  effectiveMaxConcurrent = Math.max(2, Math.floor(effectiveMaxConcurrent / 2));
                }
                if (!downloadError) downloadError = asError(err);
              }
              running--;
              if (rejectIfStreamBroken()) return;
              // tryLaunch() launches whatever is still allowed and settles the
              // round once nothing is in flight — the only terminal condition.
              // (Settling here purely on `running === 0` would cut a round
              // short on slow links where concurrency is 1.)
              tryLaunch();
            })();
          }
          if (rejectIfStreamBroken()) return;
          if (running === 0) {
            settle(resolve);
          }
        };
        tryLaunch();
      });

    try {
      throwIfAborted(signal);
      await writer.write(probeData);
      for (let round = 0; ; round++) {
        // Lowest missing index = the head of the ordered feed gap. Chunks at
        // or below it bypass the back-pressure gate (they drain `pending`).
        let firstGapIdx = numChunks;
        for (let i = 0; i < numChunks; i++) {
          if (!fetchedIdx.has(i)) {
            firstGapIdx = i;
            break;
          }
        }
        const progressBefore = fetchedIdx.size;
        this.log(
          id,
          `gz pool round ${round}: chunks=${numChunks} fetched=${progressBefore} gap=${firstGapIdx} conc=${effectiveMaxConcurrent}`,
        );
        await runPoolRound(firstGapIdx);
        if (fatalStreamError) throw fatalStreamError;
        if (fetchedIdx.size >= numChunks) break;
        // Incomplete round — decide whether resuming is worthwhile.
        const lastErr = downloadError;
        downloadError = null;
        if (round + 1 >= MAX_POOL_ROUNDS) {
          throw lastErr || new Error('Download failed after resume rounds');
        }
        if (fetchedIdx.size === progressBefore) {
          // Zero progress in a full round: the link is effectively dead.
          throw lastErr || new Error('Download stalled: no progress');
        }
        await sleep(RETRY_DELAY_BASE * 2, signal);
      }
      await writer.close();
      await decompressPromise;
      // Surface the original stream failure (corrupt gzip, dead reader) instead
      // of returning a silently truncated volume.
      if (fatalStreamError) throw fatalStreamError;
    } catch (err) {
      downloadError = downloadError || (err as Error);
    } finally {
      if (downloadError) {
        fatalStreamError ??= downloadError;
        void reader.cancel(downloadError).catch(() => {});
        void writer.abort(downloadError).catch(() => {});
      }
    }

    throwIfAborted(signal);
    if (downloadError) throw downloadError;
    return volume.finish();
  }

  /**
   * Parallel uncompressed NIfTI download with early preview.
   * Writes chunks directly to pre-allocated buffer at correct positions.
   */
  private async parallelNiiDownload(
    url: string,
    id: number,
    signal: AbortSignal,
    totalSize: number,
    probeData: Uint8Array,
    chunkSize: number,
    maxConcurrent: number,
    idleMs: number,
  ): Promise<VolumeBytes> {
    const probe = volumeBytes(probeData, false, this.host.getHostParsedHeaders().get(id));
    const volume = allocateVolume(probe.header, totalSize);
    writeVoxelRange(volume, probeData, 0);
    this.emitEarlyPreview(probe, id);

    const remainingStart = probeData.byteLength;
    const numChunks = Math.ceil((totalSize - remainingStart) / chunkSize);

    let running = 0;
    let nextIdx = 0;
    let received = remainingStart;
    let poolError: Error | null = null;
    let successCount = 0;
    let failureCount = 0;
    let effectiveMaxConcurrent = maxConcurrent;

    const downloadPoolPromise = new Promise<void>((resolve, reject) => {
      const tryLaunch = (): void => {
        while (running < effectiveMaxConcurrent && nextIdx < numChunks && !poolError) {
          const idx = nextIdx++;
          const start = remainingStart + idx * chunkSize;
          const end = Math.min(start + chunkSize - 1, totalSize - 1);
          running++;

          (async () => {
            const chunkStartTime = performance.now();
            try {
              throwIfAborted(signal);
              // Watchdog-protected range fetch (headers + body): a frozen VPN
              // must fail fast so the pool can retry/resume instead of hanging.
              const data = await this.readRange(url, start, end, idleMs, signal, id);
              successCount++;
              writeVoxelRange(volume, data, start);
              this.reportBandwidthSample(id, data.byteLength, Math.max(1, performance.now() - chunkStartTime));
              received += data.byteLength;
              this.reportProgress(id, signal, 0.02 + (received / totalSize) * 0.85, 'downloading (parallel)');
            } catch (err) {
              if (isAbortError(err)) {
                poolError = asError(err);
              } else {
                failureCount++;
                const totalAttempts = successCount + failureCount;
                if (totalAttempts > 3 && failureCount / totalAttempts > 0.15) {
                  effectiveMaxConcurrent = Math.max(2, Math.floor(effectiveMaxConcurrent / 2));
                }
                if (!poolError) poolError = asError(err);
              }
            }
            running--;
            if (poolError) {
              reject(poolError);
              return;
            }
            if (nextIdx >= numChunks && running === 0) resolve();
            else tryLaunch();
          })();
        }
        if (numChunks === 0) resolve();
      };
      tryLaunch();
    });

    await downloadPoolPromise;
    if (poolError) throw poolError;
    return volume;
  }

  /** Feed the probe and remaining bytes into one backpressured gzip stream. */
  private async streamingGzipRanges(
    url: string,
    probe: Response,
    probeEnd: number,
    totalSize: number,
    id: number,
    signal: AbortSignal,
    idleMs: number,
  ): Promise<VolumeBytes> {
    let reader = probe.body!.getReader();
    let received = 0,
      rangeEnd = probeEnd;
    const abort = () => {
      void reader.cancel(signal.reason).catch(() => {});
    };
    signal.addEventListener('abort', abort, { once: true });
    const body = new ReadableStream<Uint8Array>({
      async pull(controller) {
        try {
          for (;;) {
            throwIfAborted(signal);
            const chunk = await readStreamChunkWithWatchdog(reader, idleMs);
            throwIfAborted(signal);
            if (!chunk.done) {
              received += chunk.value.byteLength;
              if (received > rangeEnd) throw new Error('Gzip range exceeded its declared length');
              controller.enqueue(chunk.value);
              return;
            }
            reader.releaseLock();
            if (received !== rangeEnd) throw new Error(`Short gzip range: ${received}/${rangeEnd} bytes`);
            if (received === totalSize) {
              controller.close();
              return;
            }
            const response = await fetchHeadersWatchdog(
              url,
              { headers: { Range: `bytes=${received}-${totalSize - 1}` } },
              idleMs,
              signal,
            );
            const expected = `bytes ${received}-${totalSize - 1}/${totalSize}`;
            if (response.status !== 206 || response.headers.get('Content-Range') !== expected || !response.body) {
              await response.body?.cancel();
              throw new Error('Invalid remaining gzip range');
            }
            reader = response.body.getReader();
            rangeEnd = totalSize;
          }
        } catch (error) {
          void reader.cancel(error).catch(() => {});
          controller.error(error);
        }
      },
      cancel: (reason) => reader.cancel(reason),
    });
    this.log(id, `gz streaming ${totalSize}B (probe ${probeEnd}B, incremental preview)`);
    try {
      return await this.readVolumeStream(body, id, true, signal);
    } finally {
      signal.removeEventListener('abort', abort);
    }
  }

  private async streamUrl(url: string, id: number, isGzip: boolean, signal: AbortSignal): Promise<VolumeBytes> {
    const resp = await fetchWithRetry(url, undefined, MAX_RETRIES, signal);
    if (!resp.ok) throw new Error(`Fetch failed: ${resp.status}`);
    if (!resp.body) throw new Error('No response body for streaming');
    return this.readVolumeStream(resp.body, id, isGzip, signal);
  }

  /** Same bounded output for non-range GETs, resumed probes and in-memory gzip. */
  private async readVolumeStream(
    body: ReadableStream<Uint8Array>,
    id: number,
    isGzip: boolean,
    signal: AbortSignal,
  ): Promise<VolumeBytes> {
    const volume = new VolumeStream(
      isGzip,
      (data) => this.emitEarlyPreview(data, id),
      this.host.getHostParsedHeaders().get(id),
    );
    const reader = (isGzip ? body.pipeThrough(gzipDecoder(), { signal }) : body).getReader();
    const stage = isGzip ? 'decompressing (stream)' : 'downloading (stream)';
    const abort = () => {
      void reader.cancel(signal.reason).catch(() => {});
    };
    signal.addEventListener('abort', abort, { once: true });
    try {
      for (;;) {
        throwIfAborted(signal);
        const { done, value } = await readStreamChunkWithWatchdog(reader, DEFAULT_IDLE_TIMEOUT_MS);
        throwIfAborted(signal);
        if (done) return volume.finish();
        volume.push(value);
        this.reportProgress(id, signal, 0.02 + volume.fraction * 0.85, stage);
      }
    } catch (err) {
      void reader.cancel(err).catch(() => {});
      throwIfAborted(signal);
      throw err;
    } finally {
      signal.removeEventListener('abort', abort);
      reader.releaseLock();
    }
  }

  // Report a bandwidth sample to the main thread so the shared estimator stays
  // up-to-date across loads.
  private reportBandwidthSample(id: number, bytes: number, durationMs: number, rttMs?: number): void {
    self.postMessage({ id, type: 'bandwidthSample', bytes, durationMs, rttMs });
  }
}
