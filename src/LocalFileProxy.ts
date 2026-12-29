import * as http from 'http';
import * as fs from 'fs';
import { randomBytes } from 'crypto';
import * as vscode from 'vscode';
import type { VolumeCache } from './VolumeCache';
import { isMaterializedCachePath } from './formats/header';
import { volumeLayout } from './nifti/voxelData';
import { parseNiiHeaderQuick, type NiiHeader } from './nifti/headerParser';
import { errorMessage, isAbortError } from './errors';
import { extractAxialSliceFromRange, extractLocalSlice, extractPreviewSlices } from './nifti/sliceExtractor';
import { computeSliceMinMax } from './nifti/previewEncoder';
import { readLocalFilePartial, readHttpPartial, waitForRead } from './io/fileReader';
import { compressResponse, gunzipAsync, streamingGunzipPreview, streamingHttpGunzipPreview } from './io/compression';
import { GzipIndex } from './io/gzipIndex';
import { verifiedUnpackStamp } from './io/gzipUnpack';
import { GzipScanSession, type GzipOrthoPreview } from './io/gzipScan';
import { isWanRemote } from './remoteEnv';
import { localFilePath, type FileEntry } from './proxy/types';
import { handleFile, getHttpRemoteSize, downloadHttpFileInChunks, type HttpStreamContext } from './proxy/httpStream';
import { handleSlice, handleLOD, type SliceHost } from './proxy/slice';
import { handlePreviewVolume, type PreviewHost } from './proxy/preview';
import {
  handleGzipMeta,
  handlePreview,
  handlePreviewBinary,
  handlePreviewOrtho,
  type LocalPreviewHost,
} from './proxy/localPreview';

function sourceVersion(uri: vscode.Uri, st: fs.Stats): string {
  // Shared materializations are immutable. An LRU hit updates their mtime.
  return [st.dev, st.ino, st.size, ...(isMaterializedCachePath(uri.fsPath) ? [] : [st.mtimeMs, st.ctimeMs])].join(':');
}

interface ConnectionStats {
  protocol: 'h2' | 'http/1.1';
  activeStreams: number;
  totalRequests: number;
  pushedSlices: number;
}

interface PrioritizedRequest {
  priority: number;
  cancelBackground?: () => void;
  execute: () => Promise<void>;
}

const REQUEST_PRIORITY = {
  header: 100,
  preview: 90,
  previewBin: 90,
  slice: 80,
  previewVolume: 40,
  lod: 20,
  file: 10,
  stats: 0,
} as const;

export class LocalFileProxy {
  private server: http.Server | null = null;
  private port = 0;
  private files = new Map<string, FileEntry>();
  private readonly unpackStamps = new WeakMap<FileEntry, string>();
  private idCounter = 0;
  /**
   * Capability token for every route. The webview is the only client and
   * receives the token in each registered URL; a local process or a website
   * scanning 127.0.0.1 cannot read volumes without it.
   */
  private readonly token = randomBytes(18).toString('base64url');
  private cleanupInterval: NodeJS.Timeout | null = null;
  private stats: ConnectionStats = { protocol: 'http/1.1', activeStreams: 0, totalRequests: 0, pushedSlices: 0 };
  private recentSliceRequests = new Map<string, number>(); // key -> timestamp
  private priorityQueue: PrioritizedRequest[] = [];
  private activeStreamCount = 0;
  private inflightFileStreams = new Set<{ destroy: () => void; background: boolean }>();
  private readonly httpCtx: HttpStreamContext = {
    inflightFileStreams: this.inflightFileStreams,
    remoteSizeCache: new Map<string, number>(),
  };
  private readonly sliceHost: SliceHost;
  private readonly previewHost: PreviewHost;
  private readonly localPreviewHost: LocalPreviewHost;

  constructor(
    private readonly volumeCache?: VolumeCache,
    /**
     * Optional per-request trace sink (route + status + latency). The webview
     * lives on another machine in Remote-SSH, so the only way to tell whether
     * a slice never arrived or arrived broken is to log it host-side.
     */
    private readonly accessLog?: (line: string) => void,
  ) {
    this.sliceHost = {
      headerPath: (entry) => this.headerPath(entry),
      dataPath: (entry) => this.dataPath(entry),
      parseEntryHeader: (entry, bytes) => this.parseEntryHeader(entry, bytes),
      ensureGzipScan: (entry, onProgress) => this.ensureGzipScan(entry, onProgress),
      loadFileData: (entry, signal) => this.loadFileData(entry, signal),
    };
    this.previewHost = {
      ensureGzipScan: (entry) => this.ensureGzipScan(entry),
      parseEntryHeader: (entry, bytes) => this.parseEntryHeader(entry, bytes),
      loadFileData: (entry, signal) => this.loadFileData(entry, signal),
    };
    this.localPreviewHost = {
      headerPath: (entry) => this.headerPath(entry),
      dataPath: (entry) => this.dataPath(entry),
      parseEntryHeader: (entry, bytes) => this.parseEntryHeader(entry, bytes),
      ensureGzipScan: (entry) => this.ensureGzipScan(entry),
      loadFileData: (entry, signal) => this.loadFileData(entry, signal),
    };
  }

  private starting?: Promise<void>;
  private stopped = false;

  async start(): Promise<void> {
    if (this.server) return;
    if (!this.starting) {
      this.stopped = false;
      this.starting = this.listen().finally(() => {
        this.starting = undefined;
      });
    }
    return this.starting;
  }

  private async listen(): Promise<void> {
    const maxRetries = 3;
    const configuredPort = vscode.workspace.getConfiguration('niftispy').get<number>('proxyPort', 0);
    let tryPort = configuredPort;

    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      try {
        const server = await new Promise<http.Server>((resolve, reject) => {
          // HTTP/1.1 only: browser fetch() cannot speak cleartext HTTP/2
          // (h2c is unsupported in Chromium), so an http2.createServer()
          // would reject every webview request with a protocol error.
          const createdServer = http.createServer((req, res) => {
            void this.handleRequest(req, res);
          });
          this.stats.protocol = 'http/1.1';
          // Slice fetches pause while the user reads a plane. Keep the
          // forwarded socket alive instead of paying a new connection setup.
          createdServer.keepAliveTimeout = 30_000;
          createdServer.headersTimeout = 31_000;

          createdServer.on('error', (err: NodeJS.ErrnoException) => {
            if (err.code === 'EADDRINUSE' && tryPort !== 0) {
              reject(err);
            } else {
              reject(err);
            }
          });

          createdServer.listen(tryPort, '127.0.0.1', () => {
            resolve(createdServer);
          });
        });

        if (this.stopped) {
          server.close();
          throw new DOMException('Proxy stopped', 'AbortError');
        }
        this.server = server;
        const addr = this.server.address() as { port: number };
        this.port = addr.port;
        this.server.on('error', (err: Error) => {
          console.error('LocalFileProxy server error:', err);
        });
        this.startCleanup();
        return;
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code === 'EADDRINUSE' && tryPort !== 0 && attempt < maxRetries) {
          tryPort = tryPort + 1;
          continue;
        }
        if (tryPort !== 0 && attempt >= maxRetries) {
          throw new Error(
            `NiftiSpy: Failed to start HTTP proxy after ${maxRetries} retries. Port ${configuredPort}–${tryPort} are all in use. Set niftispy.proxyPort to 0 for auto-assign.`,
          );
        }
        throw err;
      }
    }
  }

  private startCleanup(): void {
    this.cleanupInterval = setInterval(() => {
      const now = Date.now();
      for (const [, entry] of this.files.entries()) {
        if (!entry.responses?.size && entry.lastAccess && now - entry.lastAccess > 120000) {
          entry.dataCache = undefined;
          entry.previewBinaryCache = undefined;
          entry.headerCache = entry.hostHeader;
          if (entry.gzipScan?.isComplete) {
            // A warm unpacked file can serve slices directly. The preview and
            // checkpoints can be reconstructed on demand after a long idle.
            entry.gzipController?.abort();
            entry.gzipScan = undefined;
            entry.gzipController = undefined;
            entry.gzipIndex = undefined;
          }
          entry.sliceCache?.clear();
          entry.lodCache?.clear();
        } else if (entry.sliceCache) {
          for (const [key, val] of entry.sliceCache.entries()) {
            if (now - val.timestamp > 60000) entry.sliceCache.delete(key);
          }
        }
      }

      // Prune stale recent slice request tracking
      for (const [key, ts] of this.recentSliceRequests.entries()) {
        if (now - ts > 30000) this.recentSliceRequests.delete(key);
      }
    }, 30000);
  }

  private resetEntry(entry: FileEntry): void {
    this.unpackStamps.delete(entry);
    entry.sliceBatches?.forEach((job) => job.controller.abort());
    entry.sliceBatches?.clear();
    entry.pendingLoad?.controller.abort();
    entry.pendingLoad = undefined;
    entry.gzipController?.abort();
    entry.gzipController = undefined;
    entry.gzipScan = undefined;
    entry.gzipIndex = undefined;
    entry.unpackPath = undefined;
    entry.dataCache = undefined;
    entry.previewBinaryCache = undefined;
    entry.headerCache = entry.hostHeader;
    entry.sliceCache?.clear();
    entry.lodCache?.clear();
    this.httpCtx.remoteSizeCache.delete(entry.dataUri.toString());
  }

  unregisterFile(entryId: string): void {
    const entry = this.files.get(entryId);
    if (!entry) return;
    this.files.delete(entryId);
    for (const res of entry.responses || []) res.destroy();
    entry.responses?.clear();
    this.resetEntry(entry);
  }

  releaseWebview(webviewId: string, loadId?: string): void {
    for (const [id, entry] of this.files) {
      if (entry.webviewId === webviewId && (!loadId || entry.loadId === loadId)) this.unregisterFile(id);
    }
  }

  stop(): void {
    this.stopped = true;
    for (const id of this.files.keys()) this.unregisterFile(id);
    for (const handle of [...this.inflightFileStreams]) handle.destroy();
    this.priorityQueue.length = 0;
    this.httpCtx.remoteSizeCache.clear();
    if (this.cleanupInterval) {
      clearInterval(this.cleanupInterval);
      this.cleanupInterval = null;
    }
    this.server?.close();
    this.server?.closeAllConnections?.();
    this.server = null;
  }

  registerFile(
    uri: vscode.Uri,
    dataUri?: vscode.Uri,
    hostHeader?: NiiHeader,
    webviewId?: string,
    loadId?: string,
  ): string {
    const id = String(this.idCounter++);
    const data = dataUri || uri;
    let sourceStamp: string | undefined, headerStamp: string | undefined;
    const separateImg = data.toString() !== uri.toString();
    try {
      if (localFilePath(data)) sourceStamp = sourceVersion(data, fs.statSync(localFilePath(data)));
      if (separateImg && localFilePath(uri)) headerStamp = sourceVersion(uri, fs.statSync(localFilePath(uri)));
    } catch {
      /* virtual FS: no local stamp */
    }
    this.files.set(id, {
      sourceStamp,
      headerStamp,
      webviewId,
      loadId,
      lastAccess: Date.now(),
      uri,
      dataUri: data,
      separateImg,
      id,
      headerCache: hostHeader,
      hostHeader,
      sliceCache: new Map(),
      lodCache: new Map(),
    });
    return `http://127.0.0.1:${this.port}/${this.token}/file/${id}`;
  }

  getEntry(entryId: string): FileEntry | undefined {
    return this.files.get(entryId);
  }

  /**
   * Loopback URL the extension host itself can fetch. In Remote-SSH the
   * webview only reaches the proxy through VS Code's port forwarding, which
   * can be slow to establish or unavailable; the host always can.
   */
  internalFileUrl(entryId: string): string | null {
    if (!this.files.has(entryId)) return null;
    return `http://127.0.0.1:${this.port}/${this.token}/file/${entryId}`;
  }

  getEntryIdByUri(uri: vscode.Uri): string | undefined {
    const uriStr = uri.toString();
    for (const [id, entry] of this.files) {
      if (entry.uri.toString() === uriStr) return id;
    }
    return undefined;
  }

  /** Start a single gzip inflate that builds the random-access index. */
  startGzipIndex(entryId: string, onProgress?: (pct: number) => void): void {
    const entry = this.files.get(entryId);
    if (entry) this.ensureGzipScan(entry, onProgress);
  }

  whenGzipOrthoReady(entryId: string): Promise<GzipOrthoPreview | null> {
    const entry = this.files.get(entryId);
    const session = entry ? this.ensureGzipScan(entry) : null;
    if (!session) return Promise.resolve(null);
    const signal = entry?.gzipController?.signal;
    return (signal ? waitForRead(session.ortho, signal) : session.ortho).catch(() => null);
  }

  subscribeGzipPreview(entryId: string, listener: (preview: GzipOrthoPreview) => void): () => void {
    const entry = this.files.get(entryId);
    const scan = entry && this.ensureGzipScan(entry);
    if (!scan) return () => {};
    const unsubscribe = scan.subscribe(listener);
    const signal = entry.gzipController?.signal;
    signal?.addEventListener('abort', unsubscribe, { once: true });
    return () => {
      signal?.removeEventListener('abort', unsubscribe);
      unsubscribe();
    };
  }

  whenGzipIndexReady(entryId: string): Promise<GzipIndex | null> {
    const entry = this.files.get(entryId);
    const session = entry ? this.ensureGzipScan(entry) : null;
    if (!session) return Promise.resolve(null);
    const signal = entry?.gzipController?.signal;
    return signal ? waitForRead(session.done, signal).catch(() => null) : session.done;
  }

  private ensureGzipScan(entry: FileEntry, onProgress?: (pct: number) => void): GzipScanSession | null {
    const fsPath = this.headerPath(entry);
    if (!fsPath || !/\.gz$/i.test(fsPath) || entry.separateImg) return null;
    if (entry.gzipScan) return entry.gzipScan;
    entry.gzipController = new AbortController();
    const session = GzipScanSession.start(fsPath, entry.gzipController.signal, onProgress, {
      reserveMemory: this.volumeCache?.reserveScanMemory?.bind(this.volumeCache),
      directory: vscode.workspace.getConfiguration('niftispy').get<string>('remoteCacheDirectory', '') || undefined,
      budgetBytes:
        Math.max(0, vscode.workspace.getConfiguration('niftispy').get<number>('remoteCacheBudgetMB', 4096)) *
        1024 *
        1024,
    });
    entry.gzipScan = session;
    void session.done.then((idx) => {
      if (entry.gzipScan !== session) return;
      if (idx) entry.gzipIndex = idx;
      if (session.unpackPath) entry.unpackPath = session.unpackPath;
    });
    void session.z0
      .then((preview) => {
        if (entry.gzipScan !== session) return;
        if (preview.header) entry.headerCache = preview.header;
        // Warm preview repair can continue while direct slice reads are served.
        if (session.unpackPath) entry.unpackPath = session.unpackPath;
      })
      .catch(() => {});
    return session;
  }

  private readonly maxConcurrentRequests = 32;
  private activeRequests = 0;

  async validateEntrySource(entry: FileEntry, opened?: fs.Stats): Promise<void> {
    if (!entry.dataUri.fsPath || !['file', 'vscode-remote'].includes(entry.dataUri.scheme)) return;
    const st = await fs.promises.stat(entry.dataUri.fsPath);
    const stamp = sourceVersion(entry.dataUri, st);
    const headerStamp = entry.separateImg
      ? sourceVersion(entry.uri, await fs.promises.stat(this.headerPath(entry)))
      : undefined;
    if (
      (opened && sourceVersion(entry.dataUri, opened) !== stamp) ||
      (entry.sourceStamp && stamp !== entry.sourceStamp) ||
      (entry.headerStamp && headerStamp !== entry.headerStamp)
    ) {
      this.resetEntry(entry);
      entry.size = st.size;
      // Never mix planes from a new source with a previous preview/header.
      if (entry.webviewId || entry.hostHeader) {
        entry.stale = true;
        throw new Error('File changed. Reopen the image.');
      }
    }
    entry.sourceStamp = stamp;
    entry.headerStamp = headerStamp;
    const file = entry.unpackPath;
    if (file) {
      const checked = await verifiedUnpackStamp(file, this.unpackStamps.get(entry));
      if (entry.unpackPath !== file) return;
      if (checked) this.unpackStamps.set(entry, checked);
      else this.resetEntry(entry);
    }
  }

  private headerPath(entry: FileEntry): string {
    return localFilePath(entry.uri);
  }

  private dataPath(entry: FileEntry): string {
    return localFilePath(entry.dataUri || entry.uri);
  }

  private parseEntryHeader(entry: FileEntry, bytes: Uint8Array): NiiHeader | null {
    if (entry.hostHeader) return entry.hostHeader;
    return parseNiiHeaderQuick(bytes, { separateImg: !!entry.separateImg });
  }

  private enqueueRequest(priority: number, execute: () => Promise<void>, cancelBackground?: () => void): void {
    if (priority > REQUEST_PRIORITY.file) this.pauseBackgroundFileLoads();
    // Binary insert into sorted array — O(log n) instead of O(n log n) sort
    let lo = 0,
      hi = this.priorityQueue.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (this.priorityQueue[mid].priority > priority) lo = mid + 1;
      else hi = mid;
    }
    this.priorityQueue.splice(lo, 0, { priority, execute, cancelBackground });
    this.processPriorityQueue();
  }

  private pauseBackgroundFileLoads(): void {
    for (const handle of [...this.inflightFileStreams]) {
      if (handle.background) handle.destroy();
    }
    this.priorityQueue = this.priorityQueue.filter((job) => {
      job.cancelBackground?.();
      return !job.cancelBackground;
    });
  }

  private processPriorityQueue(): void {
    while (this.activeRequests < this.maxConcurrentRequests && this.priorityQueue.length > 0) {
      const job = this.priorityQueue.shift()!;
      this.activeRequests++;
      job.execute().finally(() => {
        this.activeRequests--;
        this.processPriorityQueue();
      });
    }
  }

  getStats(): ConnectionStats {
    return { ...this.stats, activeStreams: this.activeStreamCount };
  }

  /**
   * Echo CORS only for VS Code webview origins. Unknown origins get no
   * `Access-Control-Allow-Origin`, so a website cannot read a response even
   * if it guesses the localhost port.
   */
  private applySecurityHeaders(req: http.IncomingMessage, res: http.ServerResponse): void {
    const origin = req.headers.origin;
    let allowedOrigin: string | null = null;
    if (!origin) {
      // Local tests, benchmarks and curl-style clients still need the token.
      allowedOrigin = '*';
    } else if (origin === 'null') {
      allowedOrigin = 'null';
    } else if (origin.startsWith('vscode-webview://')) {
      allowedOrigin = origin;
    } else {
      try {
        const url = new URL(origin);
        if (
          url.protocol === 'https:' &&
          (url.hostname === 'vscode-cdn.net' ||
            url.hostname.endsWith('.vscode-cdn.net') ||
            url.hostname === 'vscode-webview.net' ||
            url.hostname.endsWith('.vscode-webview.net'))
        ) {
          allowedOrigin = origin;
        }
      } catch {
        // Malformed Origin: leave CORS disabled.
      }
    }

    if (allowedOrigin) res.setHeader('Access-Control-Allow-Origin', allowedOrigin);
    if (origin) res.setHeader('Vary', 'Origin');
    res.setHeader('Access-Control-Allow-Headers', 'Range, Accept-Encoding, X-NiftiSpy-Priority');
    res.setHeader(
      'Access-Control-Expose-Headers',
      'Content-Range, Content-Length, Accept-Ranges, Content-Encoding, X-Remote-Source, X-Width, X-Height, X-Factor, X-NiftiSpy-Slice-Format, X-NiftiSpy-Dtype, X-NiftiSpy-Slope, X-NiftiSpy-Inter, Server-Timing',
    );
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'no-referrer');
  }

  private async handleRequest(req: http.IncomingMessage, res: http.ServerResponse): Promise<void> {
    const _req = req as http.IncomingMessage;
    const _res = res as http.ServerResponse;

    this.applySecurityHeaders(_req, _res);
    _res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    _res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    _res.setHeader('Connection', 'keep-alive');
    _res.setHeader('Keep-Alive', 'timeout=30, max=100');
    // Only SSH / Codespaces / Tunnels pay a real RTT on 127.0.0.1: the
    // Worker keys chunk size off this flag. WSL and Dev Containers are
    // loopback-class and must not be marked remote.
    if (isWanRemote()) {
      _res.setHeader('X-Remote-Source', 'true');
    }

    const rawUrl = _req.url || '';
    const qIndex = rawUrl.indexOf('?');
    const pathname = qIndex >= 0 ? rawUrl.slice(0, qIndex) : rawUrl;
    const query = qIndex >= 0 ? new URLSearchParams(rawUrl.slice(qIndex + 1)) : new URLSearchParams();

    // Every route lives behind a per-session capability token. Without it a
    // local port scanner (or a website probing 127.0.0.1) cannot read data.
    const tokenPrefix = `/${this.token}/`;
    if (!pathname.startsWith(tokenPrefix)) {
      _res.writeHead(403);
      _res.end('Forbidden');
      return;
    }
    const routePath = pathname.slice(tokenPrefix.length - 1);

    if (_req.method === 'OPTIONS') {
      _res.writeHead(204);
      _res.end();
      return;
    }

    if (this.accessLog) {
      const accessStart = Date.now();
      // Log the route only: the path prefix is the session capability token.
      _res.once('finish', () => {
        this.accessLog?.(`[proxy] ${_req.method} ${routePath} -> ${_res.statusCode} ${Date.now() - accessStart}ms`);
      });
    }

    this.stats.totalRequests++;

    const statsMatch = routePath === '/stats';
    if (statsMatch) {
      _res.writeHead(200, { 'Content-Type': 'application/json' });
      _res.end(JSON.stringify(this.getStats()));
      return;
    }

    const headerMatch = routePath.match(/^\/header\/(\d+)$/);
    const previewMatch = routePath.match(/^\/preview\/(\d+)$/);
    const previewBinMatch = routePath.match(/^\/preview-bin\/(\d+)$/);
    const previewVolumeMatch = routePath.match(/^\/preview-volume\/(\d+)/);
    const previewOrthoMatch = routePath.match(/^\/preview-ortho\/(\d+)$/);
    const metaMatch = routePath.match(/^\/meta\/(\d+)$/);
    const sliceMatch = routePath.match(/^\/slice\/(\d+)\/(axial|coronal|sagittal)\/(\d+)$/);
    const lodMatch = routePath.match(/^\/lod\/(\d+)\/(\d+)$/);
    const fileMatch = routePath.match(/^\/file\/(\d+)$/);
    const match =
      headerMatch ||
      previewMatch ||
      previewBinMatch ||
      previewVolumeMatch ||
      previewOrthoMatch ||
      metaMatch ||
      sliceMatch ||
      lodMatch ||
      fileMatch;
    if (!match) {
      _res.writeHead(404);
      _res.end();
      return;
    }

    const entry = this.files.get(match[1]);
    if (!entry) {
      _res.writeHead(404);
      _res.end('File not found');
      return;
    }

    entry.lastAccess = Date.now();
    (entry.responses ??= new Set()).add(_res);
    _res.once('close', () => entry.responses?.delete(_res));
    const priority = headerMatch
      ? REQUEST_PRIORITY.header
      : previewMatch
        ? REQUEST_PRIORITY.preview
        : previewBinMatch
          ? REQUEST_PRIORITY.previewBin
          : previewVolumeMatch
            ? REQUEST_PRIORITY.previewVolume
            : previewOrthoMatch
              ? REQUEST_PRIORITY.preview
              : metaMatch
                ? REQUEST_PRIORITY.header
                : sliceMatch
                  ? REQUEST_PRIORITY.slice
                  : lodMatch
                    ? REQUEST_PRIORITY.lod
                    : REQUEST_PRIORITY.file;

    const backgroundFile =
      !!fileMatch && String(_req.headers['x-niftispy-priority'] || '').toLowerCase() === 'background';
    const queuedAt = performance.now();
    this.enqueueRequest(
      priority,
      async () => {
        try {
          if (_res.destroyed || !this.files.has(entry.id)) return;
          _res.setHeader('Server-Timing', `queue;dur=${(performance.now() - queuedAt).toFixed(2)}`);
          await this.validateEntrySource(entry);
          if (_res.destroyed || !this.files.has(entry.id)) return;
          if (headerMatch) {
            await this.handleHeader(entry, _res, _req);
            return;
          }
          if (metaMatch) {
            handleGzipMeta(entry, _res);
            return;
          }
          if (previewMatch) {
            await handlePreview(entry, _res, _req, this.localPreviewHost);
            return;
          }
          if (previewBinMatch) {
            await handlePreviewBinary(entry, _res, _req, this.localPreviewHost);
            return;
          }
          if (previewOrthoMatch) {
            await handlePreviewOrtho(entry, _res, _req, this.localPreviewHost);
            return;
          }
          if (previewVolumeMatch) {
            const factor = parseFactorFromPath(_req.url || '');
            await handlePreviewVolume(entry, factor, _res, _req, this.previewHost);
            return;
          }
          if (sliceMatch) {
            const timeIdx = parseInt(query.get('t') || '0', 10) || 0;
            await handleSlice(
              entry,
              sliceMatch[2],
              parseInt(sliceMatch[3], 10),
              _res,
              _req,
              this.sliceHost,
              timeIdx,
              Math.max(1, Math.min(32, Math.floor(Number(query.get('factor'))) || 1)),
              // fmt=f32 asks for scaled Float32 instead of raw int16; the
              // host-side Remote-SSH relay cannot expand raw slices.
              query.get('fmt') !== 'f32',
            );
            return;
          }
          if (lodMatch) {
            await handleLOD(entry, parseInt(lodMatch[2]), _res, _req, this.sliceHost);
            return;
          }

          await handleFile(entry, _res, _req, this.httpCtx);
        } catch {
          if (_res.destroyed || _res.writableEnded) return;
          if (_res.headersSent) {
            _res.destroy();
            return;
          }
          _res.writeHead(entry.stale ? 409 : 500);
          _res.end('Image read failed. Reopen the image if it changed.');
        }
      },
      backgroundFile ? () => _res.destroy() : undefined,
    );
  }

  private async handleHeader(entry: FileEntry, res: http.ServerResponse, req: http.IncomingMessage): Promise<void> {
    try {
      if (entry.headerCache) {
        compressResponse(Buffer.from(JSON.stringify(entry.headerCache)), req, res, 'application/json');
        return;
      }

      const fsPath = this.headerPath(entry);
      const isGzip = /\.gz(?:$|[?#])/i.test(fsPath || entry.uri.toString());

      if (isGzip) {
        const session = this.ensureGzipScan(entry);
        if (session) {
          await session.z0.catch(() => null);
          if (entry.headerCache) {
            compressResponse(Buffer.from(JSON.stringify(entry.headerCache)), req, res, 'application/json');
            return;
          }
          const idx = entry.gzipIndex || (await session.done);
          if (idx && fsPath) {
            const headerBytes = await GzipIndex.readRange(fsPath, idx, 0, 544);
            const header = this.parseEntryHeader(entry, headerBytes);
            if (header) {
              entry.headerCache = header;
              compressResponse(Buffer.from(JSON.stringify(header)), req, res, 'application/json');
              return;
            }
          }
          const unpack = entry.unpackPath || session.unpackPath;
          if (unpack) {
            const headerBytes = await readLocalFilePartial(unpack, 0, 543);
            const header = this.parseEntryHeader(entry, headerBytes);
            if (header) {
              entry.headerCache = header;
              compressResponse(Buffer.from(JSON.stringify(header)), req, res, 'application/json');
              return;
            }
          }
        }
        const { header } = await this.loadFileData(entry);
        compressResponse(Buffer.from(JSON.stringify(header)), req, res, 'application/json');
        return;
      }

      let headerBytes: Uint8Array;
      if (fsPath) {
        headerBytes = await readLocalFilePartial(fsPath, 0, 543);
      } else if (entry.uri.scheme === 'http' || entry.uri.scheme === 'https') {
        headerBytes = await readHttpPartial(entry.uri.toString(), 0, 543);
      } else {
        const { rawData } = await this.loadFileData(entry);
        headerBytes = rawData.subarray(0, 544);
      }

      const header = this.parseEntryHeader(entry, headerBytes);
      if (!header) {
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'Failed to parse NIfTI header' }));
        return;
      }

      entry.headerCache = header;
      compressResponse(Buffer.from(JSON.stringify(header)), req, res, 'application/json');
    } catch (err) {
      res.writeHead(500, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: errorMessage(err) }));
    }
  }

  public async loadFileData(
    entry: FileEntry,
    signal?: AbortSignal,
  ): Promise<{ rawData: Uint8Array; header: NiiHeader | null }> {
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');

    if (entry.dataCache && entry.headerCache) {
      entry.lastAccess = Date.now();
      return { rawData: entry.dataCache, header: entry.headerCache };
    }

    // Each reader may leave independently. Stop the shared read only when
    // the last user leaves, or immediately when the registration is revoked.
    if (!entry.pendingLoad) {
      const controller = new AbortController();
      const promise = this.readFileData(entry, controller.signal).finally(() => {
        if (entry.pendingLoad?.controller === controller) entry.pendingLoad = undefined;
      });
      entry.pendingLoad = { controller, promise, users: 0 };
    }
    const job = entry.pendingLoad;
    job.users++;
    const consumer = signal ? AbortSignal.any([signal, job.controller.signal]) : job.controller.signal;
    try {
      return await waitForRead(job.promise, consumer);
    } finally {
      if (--job.users === 0 && entry.pendingLoad === job) {
        entry.pendingLoad = undefined;
        job.controller.abort();
      }
    }
  }

  private async readFileData(entry: FileEntry, signal: AbortSignal) {
    const fileUri = entry.dataUri || entry.uri;
    let rawData = entry.dataCache;
    if (!rawData) {
      const filePath = this.dataPath(entry);
      if (filePath) {
        rawData = await fs.promises.readFile(filePath, { signal });
      } else if (fileUri.scheme === 'http' || fileUri.scheme === 'https') {
        const size = entry.size || (await getHttpRemoteSize(fileUri.toString(), this.httpCtx, signal));
        signal.throwIfAborted();
        entry.size = size;
        rawData = await downloadHttpFileInChunks(fileUri.toString(), size, signal);
      } else rawData = await vscode.workspace.fs.readFile(fileUri);
      signal.throwIfAborted();
      if (/\.gz$/i.test(fileUri.path || filePath)) rawData = await gunzipAsync(rawData, signal);
    }
    const header =
      entry.headerCache ||
      this.parseEntryHeader(entry, entry.separateImg ? await vscode.workspace.fs.readFile(entry.uri) : rawData);
    signal.throwIfAborted();
    if (!header) throw new Error('Invalid image header');
    volumeLayout(header, rawData.length);
    // This cache belongs to the open file only. Never promote unversioned
    // proxy reads into the local cache (or truncate a 4-D image to frame 0).
    entry.headerCache = header;
    entry.dataCache = rawData;
    entry.lastAccess = Date.now();
    return { rawData, header };
  }

  async extractPreviewForWebview(
    entryId: string,
    signal?: AbortSignal,
    axialFirst = false,
  ): Promise<{
    header: NiiHeader;
    slices: { axial: Float32Array; coronal: Float32Array; sagittal: Float32Array };
    globalMin: number;
    globalMax: number;
    sliceIdx: { axial: number; coronal: number; sagittal: number };
    slope: number;
    inter: number;
    partialPreview?: boolean;
    axialFirst?: boolean;
  } | null> {
    const entry = this.files.get(entryId);
    if (!entry) return null;

    const fsPath = this.dataPath(entry);
    const uriStr = entry.uri.toString();
    const isGzip = /\.gz(?:$|[?#])/i.test(fsPath || uriStr);
    const isLocal = !!fsPath;

    try {
      if (isLocal && !isGzip) {
        if (!entry.headerCache) {
          const headerBytes = await readLocalFilePartial(this.headerPath(entry), 0, 543);
          const header = this.parseEntryHeader(entry, headerBytes);
          if (!header) return null;
          entry.headerCache = header;
        }

        const header = entry.headerCache;
        volumeLayout(header, (await fs.promises.stat(fsPath)).size);
        const { nx, ny, nz } = header;
        const axMid = Math.floor(nz / 2);
        const coMid = Math.floor(ny / 2);
        const saMid = Math.floor(nx / 2);
        // On large raw frames, reading the middle sagittal slice can touch
        // almost every page. Show the contiguous plane first and let the
        // normal cancellable slice requests fill in the other two views.
        const early =
          axialFirst &&
          !entry.separateImg &&
          (entry.hostHeader || /\.nii$/i.test(fsPath)) &&
          nx * ny * nz * header.bytesPerVoxel >= 64 * 1024 ** 2;
        const axial = extractLocalSlice(fsPath, header, 'axial', axMid, 0, 1, signal);
        if (early) {
          const plane = await axial;
          if (plane) {
            const { min, max } = computeSliceMinMax(plane);
            // Constant or empty centre slices need the other planes to set a useful window.
            if (plane.some((v) => Number.isFinite(v) && v > min)) {
              return {
                header,
                slices: { axial: plane, coronal: new Float32Array(0), sagittal: new Float32Array(0) },
                globalMin: min,
                globalMax: max,
                sliceIdx: { axial: axMid, coronal: coMid, sagittal: saMid },
                slope: header.scl_slope || 1,
                inter: header.scl_inter || 0,
                partialPreview: true,
                axialFirst: true,
              };
            }
          }
        }
        const [axialSlice, coronalSlice, sagittalSlice] = await Promise.all([
          axial,
          extractLocalSlice(fsPath, header, 'coronal', coMid, 0, 1, signal),
          extractLocalSlice(fsPath, header, 'sagittal', saMid, 0, 1, signal),
        ]);
        if (!axialSlice || !coronalSlice || !sagittalSlice) throw new Error('Incomplete image preview');
        const { min, max } = computeSliceMinMax(axialSlice, coronalSlice, sagittalSlice);
        return {
          header,
          slices: { axial: axialSlice, coronal: coronalSlice, sagittal: sagittalSlice },
          globalMin: min,
          globalMax: max,
          sliceIdx: { axial: axMid, coronal: coMid, sagittal: saMid },
          slope: header.scl_slope || 1,
          inter: header.scl_inter || 0,
          partialPreview: true,
        };
      }

      if (isLocal && isGzip) {
        const session = this.ensureGzipScan(entry);
        if (session) {
          const preview = signal ? await waitForRead(session.z0, signal) : await session.z0;
          if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
          entry.headerCache = preview.header;
          return {
            header: preview.header,
            slices: { axial: preview.axial, coronal: preview.coronal, sagittal: preview.sagittal },
            globalMin: preview.min,
            globalMax: preview.max,
            sliceIdx: preview.sliceIdx,
            slope: preview.slope,
            inter: preview.inter,
            partialPreview: true,
          };
        }
        const { header, axialSlice } = await streamingGunzipPreview(fsPath!, signal);
        if (!header) return null;
        const { nx, ny } = header;
        let min = Infinity,
          max = -Infinity;
        for (let i = 0; i < axialSlice.length; i++) {
          if (axialSlice[i] < min) min = axialSlice[i];
          if (axialSlice[i] > max) max = axialSlice[i];
        }
        return {
          header,
          slices: { axial: axialSlice, coronal: new Float32Array(0), sagittal: new Float32Array(0) },
          globalMin: min,
          globalMax: max,
          // streamingGunzipPreview now returns z=0 slice for instant preview
          sliceIdx: { axial: 0, coronal: Math.floor(ny / 2), sagittal: Math.floor(nx / 2) },
          slope: header.scl_slope || 1,
          inter: header.scl_inter || 0,
          partialPreview: true,
        };
      }

      // HTTP remote URI: use HTTP Range requests to fetch only the header + middle axial slice
      const isHttpRemote = entry.uri.scheme === 'http' || entry.uri.scheme === 'https';
      if (isHttpRemote) {
        if (isGzip) {
          try {
            const { header, axialSlice } = await streamingHttpGunzipPreview(uriStr, signal);
            if (!header) return null;
            entry.headerCache = header;
            const { nx, ny } = header;
            let min = Infinity,
              max = -Infinity;
            for (let i = 0; i < axialSlice.length; i++) {
              if (axialSlice[i] < min) min = axialSlice[i];
              if (axialSlice[i] > max) max = axialSlice[i];
            }
            return {
              header,
              slices: { axial: axialSlice, coronal: new Float32Array(0), sagittal: new Float32Array(0) },
              globalMin: min,
              globalMax: max,
              // streamingHttpGunzipPreview now returns z=0 slice for instant preview
              sliceIdx: { axial: 0, coronal: Math.floor(ny / 2), sagittal: Math.floor(nx / 2) },
              slope: header.scl_slope || 1,
              inter: header.scl_inter || 0,
              partialPreview: true,
            };
          } catch {
            // Fall through to full download
          }
        } else {
          try {
            const headerBytes = await readHttpPartial(uriStr, 0, 543, signal);
            const header = this.parseEntryHeader(entry, headerBytes);
            if (!header) return null;
            entry.headerCache = header;

            const { nx, ny, voxOffset, bytesPerVoxel } = header;
            // Use z=0 slice for instant preview (right after header)
            const sliceStart = voxOffset;
            const sliceEnd = voxOffset + nx * ny * bytesPerVoxel - 1;
            const sliceBytes = await readHttpPartial(uriStr, sliceStart, sliceEnd, signal);
            const axialSlice = extractAxialSliceFromRange(sliceBytes, header);

            let min = Infinity,
              max = -Infinity;
            for (let i = 0; i < axialSlice.length; i++) {
              if (axialSlice[i] < min) min = axialSlice[i];
              if (axialSlice[i] > max) max = axialSlice[i];
            }

            return {
              header,
              slices: { axial: axialSlice, coronal: new Float32Array(0), sagittal: new Float32Array(0) },
              globalMin: min,
              globalMax: max,
              sliceIdx: { axial: 0, coronal: Math.floor(ny / 2), sagittal: Math.floor(nx / 2) },
              slope: header.scl_slope || 1,
              inter: header.scl_inter || 0,
              partialPreview: true,
            };
          } catch {
            // Fall through to full download
          }
        }
      }

      // Non-HTTP remote URIs (e.g. vscode-remote://): fall back to full download
      const { rawData, header } = await this.loadFileData(entry, signal);
      if (!header) return null;

      const slices = extractPreviewSlices(rawData, header);
      if (!slices) return null;

      const { min, max } = computeSliceMinMax(slices.axial, slices.coronal, slices.sagittal);

      return {
        header,
        slices,
        globalMin: min,
        globalMax: max,
        sliceIdx: {
          axial: Math.floor(header.nz / 2),
          coronal: Math.floor(header.ny / 2),
          sagittal: Math.floor(header.nx / 2),
        },
        slope: header.scl_slope || 1,
        inter: header.scl_inter || 0,
      };
    } catch (err) {
      if (isAbortError(err)) return null;
      this.accessLog?.('[proxy] preview extraction failed');
      return null;
    }
  }
}

/**
 * Parse the `factor` query parameter from a request path.
 * Returns 4 if the parameter is missing or invalid.
 */
function parseFactorFromPath(path: string): number {
  const qIdx = path.indexOf('?');
  if (qIdx < 0) return 4;
  const params = new URLSearchParams(path.slice(qIdx + 1));
  const f = parseInt(params.get('factor') || '4', 10);
  return Number.isFinite(f) ? f : 4;
}
