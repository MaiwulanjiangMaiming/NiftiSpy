import * as vscode from 'vscode';
import * as path from 'path';
import * as fs from 'fs';
import { remoteIdentity, forwardProxyUrl } from '../proxy/remoteDispatch';
import { LocalFileProxy } from '../LocalFileProxy';
import { VolumeCache } from '../VolumeCache';
import { LoadQueue } from './loadQueue';
import { getNativeBindings } from '../nativeBridge';
import { normalizeLocalVolume } from './voxelBuffer';
import { parseNiiHeaderQuick, parseNiiHeaderBytes, type NiiHeader } from '../nifti/headerParser';
import { isWanRemote, shouldUseSliceMode } from '../remoteEnv';
import { resolveAnalyzePair, type AnalyzePair } from '../io/analyzePair';
import { computeVoxelStats } from './stats';
import { GzipVolumeLoader } from './gzipLoader';
import { isAbortError, errorMessage } from '../errors';
import { extractStridedVolumeFromFile, lodFactorFor } from '../io/gzipScan';
import { localFilePath } from '../proxy/types';
import { volumeLayout } from '../nifti/voxelData';
import { encodePreviewBytes, encodePreviewFrame } from '../proxy/previewTransport';

import type { Timing } from './types';

/** Fallback context stashed per remote-SSH dispatch (see NiiEditorProvider). */
export interface RemoteHttpFallback {
  navigation?: AbortController;
  navigationCached?: boolean;
  entryId?: string;
  webview: vscode.Webview;
  fsPath: string;
  fileSize: number;
  validationToken: string;
  signal: AbortSignal;
  isGzip: boolean;
}

/** Host state and callbacks the volume loaders need from the editor provider. */
export interface LocalVolumeHost {
  context: vscode.ExtensionContext;
  volumeCache: VolumeCache;
  loadQueue: LoadQueue;
  remoteHttpFallbacks: Map<string, RemoteHttpFallback>;
  gzipIndexStatusItems: Map<string, vscode.Disposable>;
  isWebviewActive(webviewId: string): boolean;
  logPerf(line: string): void;
  updateCacheStatusBar(): void;
  getProxy(): LocalFileProxy | null;
  setProxy(proxy: LocalFileProxy | null): void;
}

/**
 * Local and Remote-SSH volume transports: whole-volume cache hits, streaming
 * gzip, native/JS one-shot paths, remote slice mode and early previews.
 */
export class LocalVolumeLoader {
  private readonly gzipLoader: GzipVolumeLoader;
  // One loader per extension host. Entries hold only compressed wire frames
  // or <=3 MiB standalone buffers, never a view into a source volume.
  private readonly navigationFrames = new Map<
    string,
    {
      loadId: string;
      entryId: string;
      time: number;
      factor: number;
      outNx: number;
      outNy: number;
      outNz: number;
      data: ArrayBuffer;
      gzip: boolean;
      seekable: boolean;
    }
  >();

  constructor(private readonly host: LocalVolumeHost) {
    this.gzipLoader = new GzipVolumeLoader({
      parseHeader: (buf, separateImg) => this.parseNiiHeaderFromBuffer(buf, separateImg),
      sendEarlyPreviewFromBuffer: (webview, header, rawData, signal) =>
        this.sendEarlyPreviewFromBuffer(webview, header, rawData, signal),
    });
  }

  private get context(): vscode.ExtensionContext {
    return this.host.context;
  }
  private get volumeCache(): VolumeCache {
    return this.host.volumeCache;
  }
  private get loadQueue(): LoadQueue {
    return this.host.loadQueue;
  }
  private get remoteHttpFallbacks(): Map<string, RemoteHttpFallback> {
    return this.host.remoteHttpFallbacks;
  }
  private get gzipIndexStatusItems(): Map<string, vscode.Disposable> {
    return this.host.gzipIndexStatusItems;
  }
  private get proxy(): LocalFileProxy | null {
    return this.host.getProxy();
  }
  private set proxy(value: LocalFileProxy | null) {
    this.host.setProxy(value);
  }
  private isWebviewActive(webviewId: string): boolean {
    return this.host.isWebviewActive(webviewId);
  }
  private logPerf(line: string): void {
    this.host.logPerf(line);
  }
  private updateCacheStatusBar(): void {
    this.host.updateCacheStatusBar();
  }
  private parseNiiHeaderFromBuffer(buf: Uint8Array, separateImg = false): NiiHeader | null {
    return parseNiiHeaderQuick(buf, { separateImg });
  }

  async startLocalLoad(
    webview: vscode.Webview,
    webviewId: string,
    loadId: string,
    uri: vscode.Uri,
    signal: AbortSignal,
    fileSize: number = 0,
    validationToken: string = '',
    pair?: AnalyzePair,
  ): Promise<void> {
    const uriKey = uri.toString();
    // A single stat cannot validate both the header and its companion .img.
    const sourceVersion = pair?.separateImg ? '' : validationToken;
    const cached = this.volumeCache.get(uriKey, sourceVersion);
    if (cached && !isWanRemote() && !shouldUseSliceMode(fileSize, undefined, /\.nii\.gz$/i.test(uri.fsPath))) {
      this.volumeCache.setActive(uriKey, webviewId);
      // Pass the full underlying buffer + voxOffset to avoid a costly
      // buffer.slice() copy on cache-hit (second open of same file).
      const voxelBuffer = cached.voxelData.buffer;
      webview.postMessage({
        type: 'cachedVolume',
        header: cached.header,
        globalMin: cached.min,
        globalMax: cached.max,
        slope: cached.slope,
        inter: cached.inter,
        sliceIdx: {
          axial: Math.floor(cached.header.nz / 2),
          coronal: Math.floor(cached.header.ny / 2),
          sagittal: Math.floor(cached.header.nx / 2),
        },
        voxelData: voxelBuffer,
        voxOffset: cached.voxelData.byteOffset,
        voxelLength: cached.voxelData.byteLength,
        datatype: cached.header.datatype,
      });
      return;
    }

    const isActive = this.isWebviewActive(webviewId);
    this.loadQueue.enqueue({
      webviewId,
      priority: isActive ? 100 : 1,
      isRemote: false,
      abortController: signal instanceof AbortController ? signal : new AbortController(),
      execute: async () => {
        if (signal.aborted) return;
        try {
          this.volumeCache.setActive(uriKey, webviewId);
          const fsPath = uri.fsPath;
          const isGzip = fsPath.toLowerCase().endsWith('.gz');
          const perfT0 = performance.now();
          let streamTiming: Timing = {};

          // ── Optimized single-pass load ──
          // For .nii.gz: stream-decompress ONCE, send z=0 preview early,
          //   then send full volume from the same decompression pass.
          // For .nii: sample the data already in memory.
          // This eliminates the previous double-read/double-decompress bug.

          let rawData: Uint8Array;
          let header: NiiHeader | null = null;
          let streamStats: { min: number; max: number } | null = null;
          // Hoisted out of the isGzip block so the finalize path's
          // perfExtTiming (which runs for both .nii and .nii.gz) can read it.
          const isRemoteSSH = isWanRemote();

          // ── Remote-SSH fast path: HTTP port-forward streaming ──
          // The chunked postMessage path is latency-bound: each 2MB chunk
          // waits a full ext-host→renderer RPC round trip over the SSH
          // relay, so a 100-200MB volume needs 50-100 sequential awaits
          // (1-2 minutes in practice). Instead, serve the file from the
          // localhost HTTP proxy and let vscode.env.asExternalUri port-
          // forward it to the local side. The webview Worker then fetches
          // the forwarded URL directly: a raw TCP stream through SSH's
          // direct-tcpip channel (full tunnel bandwidth, backpressure,
          // no per-message RPC overhead) with overlapping decompression
          // and early preview. Falls through to the postMessage paths
          // below if port forwarding is unavailable.
          if (isRemoteSSH) {
            const dispatched = await this.tryRemoteSshHttpLoad(
              webview,
              webviewId,
              loadId,
              uri,
              fsPath,
              fileSize,
              validationToken,
              signal,
            );
            if (dispatched) return;
            // asExternalUri failed → legacy postMessage paths below.
          }

          if (isGzip) {
            // ── Remote-SSH: chunked compressed transfer ──
            // postMessage serializes its argument via structured clone SYNCHRONOUSLY
            // on the ext-host main thread. One large ArrayBuffer (e.g. 142MB) blocks
            // the main thread for hundreds of ms AND saturates the RPC channel for
            // the entire SSH transfer, freezing the IDE.
            //
            // Fix: read the compressed file in small chunks (2MB) and postMessage
            // each chunk separately. Each serialization takes ~10-20ms (not blocking),
            // and we yield to the event loop between chunks so other extensions, UI,
            // and command palette stay responsive. The webview feeds chunks to a
            // streaming DecompressionStream and shows early preview as data arrives.
            //
            // This avoids the "worker fetch of asWebviewUri URLs is unreliable across
            // VS Code versions" problem documented at the asWebviewUri assignment.
            if (isRemoteSSH) {
              const REMOTE_SSH_ONESHOT_MAX_MB = 4;
              const fileMB = fileSize / (1024 * 1024);
              if (fileSize > 0 && fileMB <= REMOTE_SSH_ONESHOT_MAX_MB) {
                // Small file: one-shot compressed postMessage (fast, minimal overhead)
                try {
                  await this.remoteSshCompressedLoad(webview, fsPath, fileSize, validationToken, signal);
                  return;
                } catch (err) {
                  this.logPerf(`[remote-ssh] oneshot failed, falling back to chunked: ${String(err)}`);
                }
              }
              // Large file (or small-file failure): chunked transfer
              await this.remoteSshChunkedLoad(webview, fsPath, fileSize, validationToken, signal);
              return;
            }
            // ── Strategy: prefer native libdeflate oneshot, fall back to streaming.
            //    Benchmarked on recon_hr.nii.gz (342MB→465MB), Apple Silicon:
            //      native libdeflate oneshot:  ~550-650ms (700-850 MB/s) ← BEST
            //      streaming (chunkSize=16MB): 1153ms (403 MB/s)
            //      gunzipSync (system zlib):   1229ms (378 MB/s) + 231ms fs read
            //      native fastDecompressGzip (zlib-ng): 1153ms (slower than system zlib on ARM64)
            //    libdeflate wins because it uses more aggressive SIMD inflate
            //    (NEON on ARM64) and avoids streaming/event-loop overhead.
            //    Trade-off: no early preview (z=0 during decompression) —
            // ── Strategy: prefer parallel (lgz + rayon), fall back to single-core
            //    oneshot (libdeflate + mmap), then streaming (zlib).
            //
            //    Benchmarked on recon_hr.nii.gz (342MB→465MB), Apple Silicon:
            //      native parallel (lgz + 8 cores):  ~150-300ms  ← BEST (expected)
            //      native oneshot (libdeflate):       ~761ms (standalone) / 1260ms (extension)
            //      streaming (chunkSize=16MB):        ~1153ms (pipelined, early preview)
            //      gunzipSync (system zlib):          ~1229ms + 231ms fs read
            //
            //    Parallel path uses lgz (speculative DEFLATE block-boundary scanner +
            //    rayon) — works on ANY gzip file, not just pigz/bgzf. Pure Rust,
            //    cross-platform (macOS/Linux/Windows, aarch64 + x86_64).
            //
            //    Fallback chain:
            //      parallel → oneshot → streaming
            //    All async variants run on libuv worker thread (not blocking JS main).
            const native = getNativeBindings();
            const SMALL_FILE_THRESHOLD_MB = 10; // Compact input for async zlib
            const PARALLEL_THRESHOLD_MB = 50; // > 50MB → native parallel (rusty-rapidgzip)
            const fileSizeMB = fileSize / (1024 * 1024); // fileSize from stat at L334

            // Detect Remote-SSH: when extension host runs on a remote server,
            // postMessage crosses the network. Early preview (z=0 slice during
            // decompression) becomes more valuable than raw decompress speed,
            // because the user sees the first image while the full volume is
            // still transferring over the network.
            //   Local:      parallel (300ms, no preview) > streaming (1150ms, preview at 50ms)
            //               because transfer is instant, decompress time dominates.
            //   Remote-SSH: streaming (preview at 50ms) > parallel (preview at 300ms)
            //               because transfer takes seconds; seeing an image early matters
            //               more than saving 850ms on decompress.
            //   Exception: very large files (>200MB) where the 850ms decompress gap
            //   is significant even vs network transfer time.
            const REMOTE_PARALLEL_THRESHOLD_MB = 200; // only use parallel on huge files when remote

            let result: {
              rawData: Uint8Array;
              header: NiiHeader;
              stats: { min: number; max: number } | null;
              timing: Timing;
            } | null = null;

            // Determine the parallel threshold based on environment:
            //   Local: > 50MB → parallel (decompress speed matters)
            //   Remote-SSH: > 200MB → parallel (only huge files justify losing early preview)
            const effectiveParallelThresholdMB = isRemoteSSH ? REMOTE_PARALLEL_THRESHOLD_MB : PARALLEL_THRESHOLD_MB;

            // 1. Large file + native parallel → rusty-rapidgzip (multi-core)
            if (fileSize > 0 && fileSizeMB > effectiveParallelThresholdMB && native?.fastDecompressGzipParallelAsync) {
              try {
                result = await this.gzipLoader.parallelLocalGzLoad(webview, fsPath, signal);
              } catch (err) {
                this.logPerf(`[parallel] failed, falling back: ${String(err)}`);
                result = null;
              }
            }

            // 2. Medium file + native oneshot → libdeflate (single-core, no stream)
            //    In Remote-SSH, only use oneshot for medium files (< threshold) where
            //    the decompress is fast enough that early preview isn't critical.
            if (
              !result &&
              fileSize > 0 &&
              fileSizeMB <= effectiveParallelThresholdMB &&
              (native?.fastDecompressGzipFileAsync || native?.fastDecompressGzipOneshot)
            ) {
              try {
                result = await this.gzipLoader.oneshotLocalGzLoad(webview, fsPath, signal);
              } catch (err) {
                this.logPerf(`[oneshot] failed, falling back: ${String(err)}`);
                result = null;
              }
            }

            // 3. Bounded asynchronous zlib when native decoding is unavailable.
            if (!result && fileSize > 0 && fileSizeMB <= SMALL_FILE_THRESHOLD_MB) {
              try {
                result = await this.gzipLoader.jsOneshotLocalGzLoad(webview, fsPath, signal);
              } catch (err) {
                this.logPerf(`[js-oneshot] failed, falling back to streaming: ${String(err)}`);
                result = null;
              }
            }

            // 4. Fallback: streaming zlib
            //    In Remote-SSH, this is the PREFERRED path for medium-to-large files
            //    (10MB–200MB) because it provides early preview (z=0 slice at ~50ms)
            //    while the full volume continues to decompress + transfer in background.
            if (!result) {
              result = await this.gzipLoader.streamingLocalGzLoad(webview, fsPath, signal);
            }

            if (!result || signal.aborted) return;
            rawData = result.rawData;
            header = result.header;
            streamStats = result.stats;
            streamTiming = result.timing;
          } else {
            // Uncompressed .nii, or Analyze .hdr + companion .img
            const headerPath = pair?.headerUri.fsPath || fsPath;
            const dataPath = pair?.dataUri.fsPath || fsPath;
            if (pair?.separateImg && headerPath !== dataPath) {
              const headerBuf = await fs.promises.readFile(headerPath, { signal });
              if (signal.aborted) return;
              header = parseNiiHeaderBytes(headerBuf, { strict: true, separateImg: true });
              if (!header) throw new Error('Invalid paired NIfTI header');
              const imgData = await fs.promises.readFile(dataPath, { signal });
              if (signal.aborted) return;
              rawData = new Uint8Array(imgData.buffer, imgData.byteOffset, imgData.byteLength);
            } else {
              const fullData = await fs.promises.readFile(fsPath, { signal });
              if (signal.aborted) return;
              rawData = new Uint8Array(fullData.buffer, fullData.byteOffset, fullData.byteLength);
              header = parseNiiHeaderBytes(rawData, { strict: true });
              if (!header) throw new Error('Invalid NIfTI header');
            }
          }

          if (signal.aborted) return;
          const perfT1 = performance.now();
          const normalized = await normalizeLocalVolume(rawData, header, signal);
          if (signal.aborted) return;
          rawData = normalized.rawData;
          header = normalized.header;
          const { voxelBytes } = normalized;
          const { min, max } = streamStats ?? computeVoxelStats(rawData, header);
          const perfT2 = performance.now();
          const voxelOnly = rawData.subarray(header.voxOffset, header.voxOffset + voxelBytes);

          if (sourceVersion) {
            this.volumeCache.set(uriKey, {
              sourceVersion,
              header,
              voxelData: voxelOnly,
              min,
              max,
              slope: header.scl_slope || 1,
              inter: header.scl_inter || 0,
            });
            this.updateCacheStatusBar();
          }

          const perfT3 = performance.now();

          // ── Avoid double copy: pass the full underlying ArrayBuffer ──
          // Previous code did `voxelOnly.buffer.slice(...)` which COPIED the
          // entire voxel region, then postMessage copied it AGAIN (VS Code
          // webview postMessage doesn't support Transferable). For a 465MB
          // Float64 volume that was ~2s of pure memcpy.
          // Now we pass the full buffer + voxOffset; the webview creates a
          // zero-copy typed-array view at the correct offset.
          const voxelBuffer = rawData.buffer;

          webview.postMessage({
            type: 'cachedVolume',
            header,
            voxelData: voxelBuffer,
            // Webview uses this to create a zero-copy typed-array view at the
            // correct offset, avoiding a costly buffer.slice() on its side too.
            voxOffset: voxelOnly.byteOffset,
            voxelLength: voxelBytes,
            datatype: header.datatype,
            globalMin: min,
            globalMax: max,
            slope: header.scl_slope || 1,
            inter: header.scl_inter || 0,
            sliceIdx: {
              axial: Math.floor(header.nz / 2),
              coronal: Math.floor(header.ny / 2),
              sagittal: Math.floor(header.nx / 2),
            },
            // The webview measures its own handler. No shared IPC clock.
            perfVoxelBytes: voxelBytes,
            perfExtTiming: {
              totalLoad: +(perfT1 - perfT0).toFixed(1),
              downcastOrStats: +(perfT2 - perfT1).toFixed(1),
              cacheSet: +(perfT3 - perfT2).toFixed(1),
              voxelBytes,
              isGzip,
              isRemoteSSH,
              stream: streamTiming,
            },
          });
        } catch (err) {
          if (!signal.aborted && !isAbortError(err)) {
            await webview.postMessage({ type: 'loadError', loadId, message: errorMessage(err) });
          }
        }
      },
    });
  }

  /** Only the latest grid request for an image may send its result. The
   * panel supplies a registered entry and time index, never a path. */
  async sendNavigationVolume(webviewId: string, loadId: string, entryId: string, time: number): Promise<void> {
    const proxy = this.proxy,
      fb = this.remoteHttpFallbacks.get(loadId);
    const entry = proxy?.getEntry?.(entryId);
    if (
      !proxy ||
      !entry ||
      entry.webviewId !== webviewId ||
      entry.loadId !== loadId ||
      !fb ||
      fb.signal.aborted ||
      entry.separateImg ||
      entry.stale ||
      !vscode.workspace.getConfiguration('niftispy').get('enableLOD', true)
    )
      return;
    const file = localFilePath(entry.dataUri);
    const header = entry.headerCache ?? entry.gzipScan?.header;
    if (
      !header ||
      !file ||
      (!entry.hostHeader && !/\.nii(?:\.gz)?$/i.test(file)) ||
      !Number.isSafeInteger(time) ||
      time < 0 ||
      time >= (header.nt || 1)
    )
      return;
    const factor = lodFactorFor(header);
    if (!factor) return;
    fb.navigation?.abort();
    const task = (fb.navigation = new AbortController());
    const cancel = () => task.abort();
    fb.signal.addEventListener('abort', cancel, { once: true });
    const current = () => !task.signal.aborted && !entry.stale && proxy.getEntry(entryId) === entry;
    try {
      if (fb.isGzip) await proxy.whenGzipIndexReady(entryId);
      if (!current()) return;
      await proxy.validateEntrySource(entry);
      const scan = entry.gzipScan;
      if (!current() || (fb.isGzip && (!scan || scan.failed))) return;
      const key = JSON.stringify([loadId, entryId, time, factor]);
      const frames = this.navigationFrames;
      const hit = frames.get(key);
      if (hit && hit.data.byteLength) {
        frames.delete(key);
        frames.set(key, hit);
        await fb.webview.postMessage({ type: 'navigationVolume', validationToken: fb.validationToken, ...hit });
        return;
      }
      const path = fb.isGzip ? (entry.unpackPath ?? scan?.residentData) : file;
      // Do not start a second whole-file inflate when the disk budget is zero.
      const lod =
        (time === 0 && scan?.lod) ||
        (path && (await extractStridedVolumeFromFile(path, header, factor, task.signal, time)));
      if (!lod || !current() || lod.volume.byteLength > 3 * 1024 * 1024) return;
      const samples = lod.volume;
      const packed = await encodePreviewBytes(
        samples.buffer instanceof ArrayBuffer && samples.byteLength === samples.buffer.byteLength
          ? samples.buffer
          : samples.slice().buffer,
      );
      if (!current()) return;
      await proxy.validateEntrySource(entry);
      if (!current() || (fb.isGzip && entry.gzipScan !== scan)) return;
      const frame = {
        loadId,
        entryId,
        time,
        seekable: !!path,
        factor: lod.factor,
        outNx: lod.outNx,
        outNy: lod.outNy,
        outNz: lod.outNz,
        data: packed.frame,
        gzip: packed.gzip,
      };
      if (!fb.navigationCached) {
        fb.navigationCached = true;
        fb.signal.addEventListener(
          'abort',
          () => {
            for (const [id, cached] of frames) if (cached.loadId === loadId) frames.delete(id);
          },
          { once: true },
        );
      }
      frames.set(key, frame);
      if (frames.size > 8) frames.delete(frames.keys().next().value!);
      await fb.webview.postMessage({ type: 'navigationVolume', validationToken: fb.validationToken, ...frame });
    } catch {
      // An optional grid must not interrupt exact planes or a full transfer.
    } finally {
      fb.signal.removeEventListener('abort', cancel);
      if (fb.navigation === task) fb.navigation = undefined;
    }
  }

  /**
   * Remote-SSH fast path. Single-file NIfTI uses host messages for both previews
   * and optional full loads. Other formats may use a forwarded proxy URL.
   *
   * Gzip files always show a host preview before any full-volume transfer;
   * their compressed byte count is not a reliable measure of image size.
   * Other files keep the size-based choice between slices and streaming.
   * Full volume loading remains available for MIP and registration.
   *
   * Returns true if the fast path was dispatched (webview will drive the
   * load); false if port forwarding is unavailable (caller falls back to
   * the postMessage paths).
   */
  async tryRemoteSshHttpLoad(
    webview: vscode.Webview,
    webviewId: string,
    loadId: string,
    uri: vscode.Uri,
    fsPath: string,
    fileSize: number,
    validationToken: string,
    signal: AbortSignal,
  ): Promise<boolean> {
    const manual =
      vscode.workspace.getConfiguration('niftispy').get<string>('fullVolumePolicy', 'adaptive') === 'manual';
    const externalSource = uri.scheme !== 'file' && uri.scheme !== 'vscode-remote';
    let entryId = '';
    try {
      if (!this.proxy) this.proxy = new LocalFileProxy(this.volumeCache, (line) => this.logPerf(line));
      const proxy = this.proxy;
      await proxy.start?.();
      const pair = await resolveAnalyzePair(uri);
      if (signal.aborted) return true;
      const proxyUrl = proxy.registerFile(
        pair.headerUri,
        pair.separateImg ? pair.dataUri : undefined,
        undefined,
        webviewId,
        loadId,
      );
      entryId = proxyUrl.split('/').pop()!;
      const isGzip = /\.nii\.gz$/i.test(fsPath);
      if (isGzip) {
        const statusItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 100);
        statusItem.text = '$(sync~spin) Preparing remote volume...';
        statusItem.show();
        this.gzipIndexStatusItems.set(loadId, statusItem);
        this.proxy.startGzipIndex(entryId, (pct: number) => {
          statusItem.text = `$(sync~spin) Preparing remote volume... ${pct}%`;
        });
        const finish = () => {
          signal.removeEventListener('abort', finish);
          if (!this.gzipIndexStatusItems.delete(loadId)) return;
          statusItem.dispose();
        };
        signal.addEventListener('abort', finish, { once: true });
        void proxy.whenGzipIndexReady(entryId).then(() => {
          finish();
          if (!signal.aborted && proxy.getEntry?.(entryId)?.gzipScan?.failed) {
            void webview.postMessage({
              type: 'loadError',
              loadId,
              message: 'Cannot verify the complete gzip volume. Check the image and reopen it.',
            });
          }
        }, finish);
      }
      // A forwarded URI can resolve even if the webview cannot read it.
      // Single-file NIfTI already has a host slice route. Stream the original
      // file bytes over that same connection only when requested.
      const external =
        isGzip || (!externalSource && /\.nii$/i.test(fsPath))
          ? { hostOnly: true, url: 'niftispy://host/file/' + entryId }
          : await forwardProxyUrl(proxyUrl, entryId, signal);
      if (signal.aborted) return true;
      // A separate .img never contains a NIfTI header for the worker.
      if (pair.separateImg) {
        external.hostOnly = true;
        external.url = 'niftispy://host/file/' + entryId;
        validationToken = loadId;
      }
      const sliceMode =
        manual || externalSource || external.hostOnly || shouldUseSliceMode(fileSize, undefined, isGzip);

      this.remoteHttpFallbacks.set(loadId, {
        webview,
        entryId: pair.separateImg || externalSource ? entryId : undefined,
        fsPath,
        fileSize,
        validationToken,
        signal,
        isGzip,
      });

      if (sliceMode) {
        let preview: Awaited<ReturnType<LocalFileProxy['extractPreviewForWebview']>> = null;
        try {
          preview = await this.proxy.extractPreviewForWebview(entryId, signal, true);
        } catch {
          this.logPerf('[remote-ssh-slice] preview extract failed');
        }
        if (signal.aborted) {
          this.remoteHttpFallbacks.delete(loadId);
          return true;
        }

        if (!preview?.header && (external.hostOnly || manual)) throw new Error('Cannot read a remote preview');
        // Ship the first image as one gzipped binary frame instead of three
        // structured-cloned Float32 planes. The viewer decodes the same format
        // /preview-bin uses, so this only changes what crosses the tunnel.
        const firstFrame = preview
          ? await encodePreviewFrame(
              preview.header,
              preview.slices,
              preview.globalMin,
              preview.globalMax,
              preview.sliceIdx,
            ).catch(() => null)
          : null;
        if (signal.aborted) {
          this.remoteHttpFallbacks.delete(loadId);
          return true;
        }
        const ok = await webview.postMessage({
          type: 'remoteSliceMode',
          sourceIdentity: remoteIdentity(uri),
          ...external,
          fileName: path.basename(fsPath),
          webviewId,
          loadId,
          fileSize,
          validationToken,
          isGzip,
          deferFullVolume: true,
          // The webview asks the host for planes instead of fetching the
          // forwarded proxy URL (which may not accept connections yet).
          hostSlices: true,
          entryId,
          header: preview?.header,
          globalMin: preview?.globalMin ?? 0,
          globalMax: preview?.globalMax ?? 1,
          slope: preview?.slope ?? 1,
          inter: preview?.inter ?? 0,
          axialFirst: preview?.axialFirst,
          sliceIdx: preview?.sliceIdx,
          ...(firstFrame
            ? { previewFrame: firstFrame.frame, previewFrameGzip: firstFrame.gzip }
            : {
                axialSlice: preview?.slices.axial,
                coronalSlice: preview?.slices.coronal,
                sagittalSlice: preview?.slices.sagittal,
              }),
          partialPreview: true,
          perfExtTiming: {
            isRemoteSSH: true,
            path: 'remote-ssh-slice',
          },
        });
        if (!ok) {
          this.remoteHttpFallbacks.delete(loadId);
          proxy.unregisterFile?.(entryId);
          return true;
        }
        // Full-volume fetches are initiated only by the viewer's policy or
        // an explicit user request, never by an independent background relay.
        if (isGzip) {
          let orthoSeq = 0;
          let orthoPosted = 0;
          const unsubscribe = this.proxy.subscribeGzipPreview(entryId, (ortho) => {
            if (signal.aborted) return;
            const seq = ++orthoSeq;
            const progressGrid = vscode.workspace.getConfiguration('niftispy').get('enableLOD', true)
              ? ortho.progressGrid
              : undefined;
            if (ortho.gridOnly) {
              if (!progressGrid) return;
              orthoPosted = seq;
              // Do not repeat the already visible axial plane on the tunnel.
              void Promise.resolve(
                webview.postMessage({
                  type: 'previewOrtho',
                  loadId,
                  previewSeq: seq,
                  scannedRows: ortho.scannedRows,
                  progressGrid,
                  ...external,
                  validationToken,
                  header: ortho.header,
                  globalMin: ortho.min,
                  globalMax: ortho.max,
                }),
              ).catch(() => {});
              return;
            }
            void encodePreviewFrame(
              ortho.header,
              { axial: ortho.axial, coronal: ortho.coronal, sagittal: ortho.sagittal },
              ortho.min,
              ortho.max,
              ortho.sliceIdx,
            )
              .then((frame) => {
                // Compression is async; never let an older frame overwrite a
                // newer one after a later preview has already been sent.
                if (signal.aborted || seq < orthoPosted) return;
                orthoPosted = seq;
                return webview.postMessage({
                  type: 'previewOrtho',
                  loadId,
                  previewSeq: seq,
                  scannedRows: ortho.scannedRows,
                  progressGrid,
                  ...external,
                  validationToken,
                  header: ortho.header,
                  globalMin: ortho.min,
                  globalMax: ortho.max,
                  slope: ortho.slope,
                  inter: ortho.inter,
                  sliceIdx: ortho.sliceIdx,
                  previewFrame: frame.frame,
                  previewFrameGzip: frame.gzip,
                });
              })
              .catch(() => {});
          });
          signal.addEventListener('abort', unsubscribe, { once: true });
          void this.sendNavigationVolume(webviewId, loadId, entryId, 0);
          // Keep progressive previews subscribed even when LOD is disabled.
          void proxy.whenGzipIndexReady(entryId).finally(() => {
            signal.removeEventListener('abort', unsubscribe);
            unsubscribe();
          });
        }
        this.logPerf('[remote-ssh-slice] dispatched preview');
        return true;
      }

      const ok = await webview.postMessage({
        type: 'remoteSshHttp',
        sourceIdentity: remoteIdentity(uri),
        ...external,
        fileName: path.basename(fsPath),
        webviewId,
        loadId,
        fileSize,
        validationToken,
        isGzip,
        perfExtTiming: {
          isRemoteSSH: true,
          path: 'remote-ssh-http',
        },
      });
      if (!ok) {
        this.remoteHttpFallbacks.delete(loadId);
        proxy.unregisterFile?.(entryId);
      }
      return true;
    } catch {
      if (entryId) this.proxy?.unregisterFile?.(entryId);
      this.remoteHttpFallbacks.delete(loadId);
      if (signal.aborted) return true;
      if (manual || externalSource) {
        await webview.postMessage({
          type: 'loadError',
          loadId,
          message: 'Cannot load remote preview. Verify the image and reopen it.',
        });
        return true;
      }
      this.logPerf('[remote-ssh-http] unavailable, falling back to postMessage transfer');
      return false;
    }
  }

  /**
   * Remote-SSH compressed transfer: read the .nii.gz file WITHOUT
   * decompressing on the extension host, and ship the compressed bytes
   * to the webview. The webview decompresses locally with the browser-
   * native DecompressionStream, avoiding a postMessage of the full
   * DECOMPRESSED volume across the SSH tunnel (3-5x network saving).
   *
   * The extension host does zero inflate work — it only does one fs read.
   * This is platform-agnostic: works on any remote (Linux/Win/Mac)
   * regardless of native module availability, because decompression runs
   * in the webview's browser engine.
   */
  private async remoteSshCompressedLoad(
    webview: vscode.Webview,
    fsPath: string,
    fileSize: number,
    validationToken: string,
    signal: AbortSignal,
  ): Promise<void> {
    const tStart = performance.now();
    // 1. Single read of the COMPRESSED file — no gunzip on the ext host.
    const compressed = await fs.promises.readFile(fsPath, { signal });
    if (signal.aborted) return;
    const tReadEnd = performance.now();

    // 2. Ship compressed bytes to the webview. The webview runs locally,
    //    so DecompressionStream inflate uses the local CPU (fast, idle),
    //    and only the small compressed payload crosses the SSH tunnel.
    webview.postMessage({
      type: 'compressedVolume',
      compressedData: compressed.buffer.slice(compressed.byteOffset, compressed.byteOffset + compressed.byteLength),
      fileName: path.basename(fsPath),
      fileSize,
      validationToken,
      perfExtTiming: {
        fsRead: +(tReadEnd - tStart).toFixed(1),
        totalLoad: +(tReadEnd - tStart).toFixed(1),
        isRemoteSSH: true,
        compressedBytes: compressed.byteLength,
        // Sentinel so handlePerfReport can label this path distinctly
        // from the in-extension decompression paths.
        path: 'remote-ssh-compressed',
      },
    });
  }

  /** Pipeline at most four 1 MiB messages. A host parser owns the voxel
   * interval of a container, which can include other arrays and metadata. */
  async remoteSshChunkedLoad(
    webview: vscode.Webview,
    fsPath: string,
    fileSize: number,
    validationToken: string,
    signal: AbortSignal,
    isGzip: boolean = true,
    loadId?: string,
    parsed?: { header: NiiHeader; fileName: string; validate(st: fs.Stats): Promise<void> },
  ): Promise<void> {
    // Bound outstanding IPC payloads so plane replies can interleave.
    const CHUNK_SIZE = 1024 * 1024;
    const MAX_INFLIGHT = 4;
    signal.throwIfAborted();
    const file = await fs.promises.open(fsPath, 'r');
    const inflight: Promise<boolean>[] = [];
    const checkVersion = (st: fs.Stats) => {
      const version = [st.mtimeMs, st.ctimeMs, st.size, st.ino].join(':');
      if ((fileSize > 0 && fileSize !== st.size) || (validationToken && validationToken !== version)) {
        throw new Error('File changed during transfer. Reopen the image.');
      }
      fileSize = st.size;
      validationToken = version;
    };
    try {
      const opened = await file.stat();
      const startOffset = parsed?.header.voxOffset ?? 0;
      if (parsed) {
        await parsed.validate(opened);
        fileSize = volumeLayout(parsed.header, opened.size).bytes;
      } else checkVersion(opened);
      const preParsedHeader = parsed ? { ...parsed.header, voxOffset: 0, volumeBytes: fileSize } : undefined;
      if (!fileSize) throw new Error('Empty image file');
      const total = Math.ceil(fileSize / CHUNK_SIZE);
      for (let index = 0; index < total; index++) {
        const start = index * CHUNK_SIZE;
        const bytes = new Uint8Array(Math.min(CHUNK_SIZE, fileSize - start));
        // A short read is not the last block. Never announce a different
        // chunk count from the number we actually send.
        for (let offset = 0; offset < bytes.length; ) {
          signal.throwIfAborted();
          const read = await file.read(bytes, offset, bytes.length - offset, startOffset + start + offset);
          if (!read.bytesRead) throw new Error('Short read. Reopen the image.');
          offset += read.bytesRead;
        }
        if (index === total - 1) {
          if (parsed) await parsed.validate(await file.stat());
          else checkVersion(await fs.promises.stat(fsPath));
        }
        signal.throwIfAborted();
        inflight.push(
          Promise.resolve(
            webview.postMessage({
              type: 'chunkedVolume',
              loadId,
              chunk: bytes.buffer,
              index,
              total,
              isGzip,
              fileName: parsed?.fileName ?? path.basename(fsPath),
              preParsedHeader,
              fileSize,
              validationToken,
              perfExtTiming: { isRemoteSSH: true, isGzip, path: 'remote-ssh-chunked', compressedBytes: fileSize },
            }),
          ).catch(() => false),
        );
        if (inflight.length >= MAX_INFLIGHT && !(await inflight.shift())) throw new Error('Image transfer interrupted');
      }
      if ((await Promise.all(inflight)).includes(false)) throw new Error('Image transfer interrupted');
    } finally {
      await file.close();
    }
  }

  private sendEarlyPreviewFromBuffer(
    webview: vscode.Webview,
    header: NiiHeader,
    buf: Buffer,
    signal: AbortSignal,
  ): void {
    try {
      const { nx, ny, voxOffset, bytesPerVoxel, datatype, scl_slope, scl_inter, littleEndian } = header;
      const sliceEnd = voxOffset + nx * ny * bytesPerVoxel;
      if (buf.length < sliceEnd) return;

      const sliceBytes = new Uint8Array(buf.buffer, buf.byteOffset + voxOffset, nx * ny * bytesPerVoxel);
      const bpv = Math.max(1, bytesPerVoxel);
      const le = littleEndian;
      const slope = scl_slope || 1;
      const inter = scl_inter || 0;
      const axialSlice = new Float32Array(nx * ny);
      const view = new DataView(sliceBytes.buffer, sliceBytes.byteOffset, sliceBytes.byteLength);

      let min = Infinity,
        max = -Infinity;
      for (let i = 0; i < nx * ny; i++) {
        const off = i * bpv;
        let val: number;
        switch (datatype) {
          case 2:
            val = sliceBytes[off];
            break;
          case 4:
            val = view.getInt16(off, le);
            break;
          case 8:
            val = view.getInt32(off, le);
            break;
          case 16:
            val = view.getFloat32(off, le);
            break;
          case 64:
            val = view.getFloat64(off, le);
            break;
          case 256:
            val = (sliceBytes[off] << 24) >> 24;
            break;
          case 512:
            val = view.getUint16(off, le);
            break;
          case 768:
            val = view.getUint32(off, le);
            break;
          default:
            val = 0;
        }
        const v = val * slope + inter;
        axialSlice[i] = v;
        if (v < min) min = v;
        if (v > max) max = v;
      }
      if (min === max) max = min + 1;

      if (!signal.aborted) {
        webview.postMessage({
          type: 'preview',
          header,
          globalMin: min,
          globalMax: max,
          slope,
          inter,
          sliceIdx: { axial: 0, coronal: Math.floor(ny / 2), sagittal: Math.floor(nx / 2) },
          axialSlice,
          coronalSlice: new Float32Array(0),
          sagittalSlice: new Float32Array(0),
          partialPreview: true,
        });
      }
    } catch {
      // Preview failed — non-critical
    }
  }

  /**
   * Send early preview from fully decompressed raw data (native path).
   */
  private sendEarlyPreviewFromRawData(
    webview: vscode.Webview,
    header: NiiHeader,
    rawData: Uint8Array,
    signal: AbortSignal,
  ): void {
    const { nx, ny, voxOffset, bytesPerVoxel, datatype, scl_slope, scl_inter, littleEndian } = header;
    const sliceBytes = rawData.subarray(voxOffset, voxOffset + nx * ny * bytesPerVoxel);
    const bpv = Math.max(1, bytesPerVoxel);
    const le = littleEndian;
    const slope = scl_slope || 1;
    const inter = scl_inter || 0;
    const axialSlice = new Float32Array(nx * ny);
    const view = new DataView(sliceBytes.buffer, sliceBytes.byteOffset, sliceBytes.byteLength);

    let min = Infinity,
      max = -Infinity;
    for (let i = 0; i < nx * ny; i++) {
      const off = i * bpv;
      let val: number;
      switch (datatype) {
        case 2:
          val = sliceBytes[off];
          break;
        case 4:
          val = view.getInt16(off, le);
          break;
        case 8:
          val = view.getInt32(off, le);
          break;
        case 16:
          val = view.getFloat32(off, le);
          break;
        case 64:
          val = view.getFloat64(off, le);
          break;
        case 256:
          val = (sliceBytes[off] << 24) >> 24;
          break;
        case 512:
          val = view.getUint16(off, le);
          break;
        case 768:
          val = view.getUint32(off, le);
          break;
        default:
          val = 0;
      }
      const v = val * slope + inter;
      axialSlice[i] = v;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    if (min === max) max = min + 1;

    if (!signal.aborted) {
      webview.postMessage({
        type: 'preview',
        header,
        globalMin: min,
        globalMax: max,
        slope,
        inter,
        sliceIdx: { axial: 0, coronal: Math.floor(ny / 2), sagittal: Math.floor(nx / 2) },
        axialSlice,
        coronalSlice: new Float32Array(0),
        sagittalSlice: new Float32Array(0),
        partialPreview: true,
      });
    }
  }
}
