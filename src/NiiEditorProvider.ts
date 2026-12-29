import * as vscode from 'vscode';
import * as path from 'path';
import * as fs from 'fs';
import * as os from 'os';
import { remoteIdentity } from './proxy/remoteDispatch';
import { localFilePath } from './proxy/types';
import { LocalFileProxy } from './LocalFileProxy';
import { disposeHostSliceAgent, fetchHostSlice } from './proxy/hostRelay';
import { encodePreviewFrame } from './proxy/previewTransport';
import { LoadQueue } from './editor/loadQueue';
import { computeVoxelStats } from './editor/stats';
import { buildViewerHtml } from './editor/html';
import { LocalVolumeLoader, type RemoteHttpFallback } from './editor/localLoader';
import { VolumeCache, type CachedVolume } from './VolumeCache';
import { volumeLayout } from './nifti/voxelData';
import { SLICE_MODE_MIN_BYTES } from './volumePolicy';
import { getNativeBindings, setNativeAccelerationPolicy } from './nativeBridge';
import type { NiiHeader } from './nifti/headerParser';
import { prepareParsedPayload } from './formats/payload';
import { findVolumeFormat, VOLUME_EXTENSIONS } from './formats/registry';
import { readRange, removeTempVolumes, writeTempVolume, setMaterializedCacheEnabled } from './formats/header';
import type { ParsedVolume, VolumeFormat } from './formats/types';
import { isWanRemote, shouldUseSliceMode } from './remoteEnv';
import { resolveAnalyzePair, isAnalyzeHeaderPath } from './io/analyzePair';
import { errorMessage, isAbortError } from './errors';

interface PerfReportMessage {
  format?: string;
  isGzip?: boolean;
  voxelBytes: number;
  viewSetupMs?: number;
  relay?: {
    previewMs?: number;
    waitMs?: number;
    transferDecodeMs: number;
    requestMs?: number;
    autoMs?: number;
  };
  ext?: {
    isRemoteSSH?: boolean;
    totalLoad?: number;
    downcastOrStats?: number;
    cacheSet?: number;
    stream?: {
      headerParse?: number;
      totalDecompress?: number;
      statsCompute?: number;
      nativeBackend?: string;
    };
  };
}

/** Cap for the on-disk webview trace; stops writing instead of growing forever. */
const DIAG_FILE_MAX_BYTES = 4 * 1024 * 1024;

export class NiiEditorProvider implements vscode.CustomReadonlyEditorProvider {
  private proxy: LocalFileProxy | null = null;
  private volumeCache: VolumeCache;
  private loadQueue: LoadQueue;
  private webviewCounter = 0;
  private activeWebviews = new Map<string, { panel: vscode.WebviewPanel; abortController: AbortController }>();
  private gzipIndexStatusItems = new Map<string, vscode.Disposable>();
  private chunkProgressItem: vscode.StatusBarItem | null = null;
  private nativeStatusBarItem: vscode.StatusBarItem | null = null;
  private cacheStatusBarItem: vscode.StatusBarItem | null = null;
  private debugStatusBarItem: vscode.StatusBarItem | null = null;
  private nativeFallbackWarned = false;
  private readonly wasmReadyPanels = new Set<string>();
  private perfChannel: vscode.OutputChannel | null = null;
  /** Materialized raw volumes (npz/mgz/gzip nrrd/...) per load. */
  private parsedTempFiles = new Map<string, string[]>();
  // Remote-SSH fast-path fallback contexts, keyed by per-dispatch loadId.
  // If the webview cannot fetch the port-forwarded proxy URL (forwarding
  // blocked, CSP, tunnel hiccup), it reports back and we fall back to the
  // chunked postMessage transfer from this stashed context.
  private readonly remoteHttpFallbacks = new Map<string, RemoteHttpFallback>();
  private readonly pendingFallbacks = new Map<string, { id?: number; controller: AbortController }>();
  private loadIdCounter = 0;
  private readonly loader: LocalVolumeLoader;

  /**
   * Unique per dispatched load. A webview can own several volumes (Add Image /
   * compare), so fallback contexts must never be keyed by webviewId alone.
   */
  private newLoadId(): string {
    return `${Date.now().toString(36)}-${this.loadIdCounter++}`;
  }
  // Debug mode: when on, perf reports are written to the OutputChannel AND
  // the panel is auto-revealed. Toggled by clicking the $(bug) status bar item.
  // Persists across sessions via workspaceState. Initial value also honors
  // the "niftispy.showPerfReport" setting for backward compatibility.
  private debugMode = false;
  /** Diagnostics file (see persistDiag); '' means unavailable this session. */
  private diagFile: string | null = null;
  private diagBytes = 0;

  constructor(
    private readonly context: vscode.ExtensionContext,
    volumeCache: VolumeCache,
  ) {
    this.volumeCache = volumeCache;
    this.loadQueue = new LoadQueue();
    this.applyPolicy();
    const changes = vscode.workspace.onDidChangeConfiguration?.((event) => {
      if (
        event.affectsConfiguration('niftispy.nativeAcceleration') ||
        event.affectsConfiguration('niftispy.remoteCacheBudgetMB')
      ) {
        this.applyPolicy();
        if (this.nativeStatusBarItem) this.updateNativeStatus();
      }
    });
    if (changes) this.context.subscriptions.push(changes);
    this.cacheStatusBarItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 97);
    this.updateCacheStatusBar();
    this.cacheStatusBarItem.show();
    this.perfChannel = vscode.window.createOutputChannel('NiftiSpy Performance');

    // Restore debug mode: prefer workspaceState (button toggle), fall back to
    // the showPerfReport setting for users who already had it enabled.
    const saved = this.context.workspaceState.get<boolean | undefined>('niftispy.debugMode', undefined);
    if (saved !== undefined) {
      this.debugMode = saved;
    } else {
      this.debugMode = vscode.workspace.getConfiguration('niftispy').get<boolean>('showPerfReport', false);
    }

    // Debug toggle button in the status bar
    this.debugStatusBarItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 96);
    this.updateDebugStatusBar();
    this.debugStatusBarItem.command = 'niftispy.toggleDebugMode';
    this.debugStatusBarItem.show();

    this.loader = new LocalVolumeLoader({
      context: this.context,
      volumeCache: this.volumeCache,
      loadQueue: this.loadQueue,
      remoteHttpFallbacks: this.remoteHttpFallbacks,
      gzipIndexStatusItems: this.gzipIndexStatusItems,
      isWebviewActive: (id) => this.isWebviewActive(id),
      logPerf: (line) => this.logPerf(line),
      updateCacheStatusBar: () => this.updateCacheStatusBar(),
      getProxy: () => this.proxy,
      setProxy: (proxy) => {
        this.proxy = proxy;
      },
    });
  }

  private applyPolicy(): 'auto' | 'off' | 'force' {
    const config = vscode.workspace.getConfiguration('niftispy');
    const policy = config.get<'off' | 'auto' | 'force'>('nativeAcceleration', 'auto');
    setNativeAccelerationPolicy(policy);
    setMaterializedCacheEnabled(config.get<number>('remoteCacheBudgetMB', 4096) > 0);
    return policy;
  }

  private updateNativeStatus(): void {
    const policy = this.applyPolicy();
    const native = policy !== 'off' && getNativeBindings();
    const wasm = this.wasmReadyPanels.size > 0;
    const status = (this.nativeStatusBarItem ??= vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 98));
    status.text = native
      ? '$(bolt) NiftiSpy: Native available' + (wasm ? ' + WASM' : '')
      : '$(code) NiftiSpy: ' + (wasm ? 'WASM + JS' : 'JS');
    status.color = new vscode.ThemeColor(
      !native && policy === 'force' ? 'notificationsWarningIcon.foreground' : 'statusBar.foreground',
    );
    status.show();
    if (!native && policy === 'force' && !this.nativeFallbackWarned) {
      this.nativeFallbackWarned = true;
      void vscode.window.showInformationMessage('NiftiSpy: Native acceleration unavailable. Using JavaScript.');
    }
  }

  /** Toggle debug mode on/off (bound to status bar click command). */
  public toggleDebugMode(): void {
    this.debugMode = !this.debugMode;
    this.context.workspaceState.update('niftispy.debugMode', this.debugMode);
    this.updateDebugStatusBar();
    if (this.debugMode && this.perfChannel) {
      this.perfChannel.show(true);
      this.logPerf(`┌─ NiftiSpy debug mode ON — perf reports will appear here ─`);
    }
  }

  private updateDebugStatusBar(): void {
    if (!this.debugStatusBarItem) return;
    this.debugStatusBarItem.text = this.debugMode ? '$(bug) NiftiSpy Debug: ON' : '$(bug) NiftiSpy Debug';
    this.debugStatusBarItem.tooltip = this.debugMode
      ? 'NiftiSpy debug mode is ON. Click to turn off (hide perf reports).'
      : 'NiftiSpy debug mode is OFF. Click to turn on and show perf reports on each volume load.';
  }

  private logPerf(line: string): void {
    if (!this.perfChannel || !this.debugMode) return;
    // Diagnostic output is opt-in. Redact URLs including capability tokens.
    line = line.replace(/(?:https?|file|vscode-remote):\/\/[^\s]+/gi, '[redacted]').slice(0, 2048);
    this.perfChannel.appendLine(line);
    this.perfChannel.show(true);
    this.persistDiag(line);
  }

  /**
   * Mirror the perf/webview trace to a file inside the remote global storage.
   * A Remote-SSH webview console is not written anywhere on disk, so after a
   * "the image does not follow my scroll" report this file is the only
   * evidence of what the webview and the proxy actually did.
   */
  private persistDiag(line: string): void {
    if (this.diagFile === null) {
      try {
        const dir = this.context.globalStorageUri.fsPath;
        fs.mkdirSync(dir, { recursive: true });
        this.diagFile = path.join(dir, 'niftispy-webview.log');
        const version = (this.context.extension?.packageJSON?.version as string | undefined) || '?';
        const stamp = `${new Date().toISOString()} NiftiSpy ${version} remote=${vscode.env.remoteName || 'local'}\n`;
        fs.writeFileSync(this.diagFile, stamp, { mode: 0o600 });
        fs.chmodSync(this.diagFile, 0o600);
        this.diagBytes = stamp.length;
      } catch {
        this.diagFile = '';
        return;
      }
    }
    if (!this.diagFile || this.diagBytes > DIAG_FILE_MAX_BYTES) return;
    const entry = `${new Date().toISOString()} ${line}\n`;
    this.diagBytes += entry.length;
    try {
      fs.appendFile(this.diagFile, entry, () => {});
    } catch {
      /* tracing must never break a load */
    }
  }

  /** Per-request abort handles for the Remote-SSH host slice relay. */
  private readonly hostSliceCancels = new Map<string, AbortController>();
  private sliceRelayLogs = 0;

  /**
   * Serve one Remote-SSH slice over the host's own loopback proxy.
   *
   * The webview used to fetch the port-forwarded URL directly. In practice the
   * forward can take tens of seconds to accept connections (or be refused), so
   * the wheel changed sliceIdx while nothing came back. The host always
   * reaches 127.0.0.1, and one plane is small enough to relay via postMessage.
   *
   * Transport v2 returns the proxy's native 8/16-bit plane (usually gzipped)
   * instead of expanding it to Float32 here. That halves or quarters the bytes
   * crossing the tunnel and lets the webview decode without another host copy.
   * Requests carry an explicit id so a stale wheel tick can cancel the remote
   * extraction before it burns CPU or bandwidth.
   */
  private async handleHostSliceRequest(
    msg: {
      requestId?: number;
      entryId?: string;
      axis?: string;
      index?: number;
      factor?: number;
      timeIdx?: number;
      transport?: number;
      supportsGzip?: boolean;
      prefetch?: boolean;
      managedPrefetch?: boolean;
    },
    webview: vscode.Webview,
    webviewId: string,
  ): Promise<void> {
    const requestId = Number(msg.requestId) || 0;
    const entryId = String(msg.entryId || '');
    const axis = msg.axis === 'coronal' || msg.axis === 'sagittal' ? msg.axis : 'axial';
    const index = Math.max(0, Math.floor(Number(msg.index) || 0));
    const factor = Math.max(1, Math.min(32, Math.floor(Number(msg.factor) || 1)));
    const timeIdx = Math.max(0, Math.floor(Number(msg.timeIdx) || 0));
    const transport = Math.max(1, Math.min(2, Math.floor(Number(msg.transport) || 1)));
    const prefetch = !!msg.prefetch;
    // Cross-axis reads are expensive on indexed gzip. Once the volume
    // is seekable on disk or in RAM, normal prefetch can resume.
    const entry = this.proxy?.getEntry(entryId);
    const entrySource = entry ? (entry.dataUri || entry.uri).toString() : '';
    const slowCandidate = transport >= 2 && axis !== 'axial' && /\.gz(?:$|[?#])/i.test(entrySource);

    const reply = (payload: Record<string, unknown>) =>
      void webview.postMessage({ type: 'sliceResponse', requestId, axis, index, factor, ...payload });

    const base = this.proxy?.internalFileUrl(entryId);
    if (!base || !entry || entry.webviewId !== webviewId) {
      reply({ error: `proxy entry ${entryId || '(none)'} is not registered` });
      return;
    }

    // Legacy transport (v1) still asks for scaled Float32: it is the format
    // older webviews validate with `body.length === width * height * 4`.
    const query = `?t=${timeIdx}&factor=${factor}` + (transport >= 2 ? '' : '&fmt=f32');
    const sliceUrl = `${base.replace(/\/file\/\d+$/, '/slice/' + entryId)}/${axis}/${index}${query}`;
    const cancelKey = `${webviewId}:${requestId}`;
    const controller = new AbortController();
    if (requestId) {
      this.cancelHostSlice(webviewId, requestId);
      this.hostSliceCancels.set(cancelKey, controller);
    }
    const startedAt = performance.now();
    try {
      const result = await fetchHostSlice(sliceUrl, {
        acceptGzip: transport >= 2 && msg.supportsGzip !== false,
        priority: prefetch ? 'background' : 'user',
        timeoutMs: slowCandidate ? 120_000 : 30_000,
        signal: controller.signal,
      });

      if (controller.signal.aborted || !this.proxy?.getEntry(entryId)) return;
      if (transport >= 2) {
        reply({
          width: result.width,
          height: result.height,
          factor: result.factor,
          data: toStandaloneArrayBuffer(result.data),
          sliceFormat: result.format,
          dtype: result.dtype,
          slope: result.slope,
          inter: result.inter,
          gzip: result.gzip,
          entryId,
          timeIdx,
          prefetch,
          transport,
          wireBytes: result.encodedBytes,
          serverTiming: result.serverTiming,
          // Decide after the fetch: a scan that completed while this request
          // waited may have made the following planes cheap to prefetch.
          slow: slowCandidate && !entry.unpackPath && !entry.gzipScan?.residentData,
        });
      } else {
        if (result.format !== 'f32' || result.gzip) {
          reply({ error: 'legacy slice relay received a non-Float32 payload' });
          return;
        }
        reply({
          width: result.width,
          height: result.height,
          data: toStandaloneArrayBuffer(result.data),
        });
      }

      if (!prefetch) {
        this.sliceRelayLogs++;
        if (this.sliceRelayLogs <= 3 || this.sliceRelayLogs % 50 === 0) {
          const kb = (result.encodedBytes / 1024).toFixed(0);
          this.logPerf(
            `[host-slice] ${axis} idx=${index} f=${factor} ${result.width}x${result.height} ${result.format}${result.gzip ? '+gz' : ''} ${kb}KB ${(performance.now() - startedAt).toFixed(0)}ms (#${this.sliceRelayLogs})`,
          );
        }
      }
    } catch (err) {
      // The webview cancels superseded requests explicitly; an AbortError is
      // an expected outcome, not a load failure worth reporting.
      if (controller.signal.aborted || isAbortError(err) || !this.proxy?.getEntry(entryId)) return;
      if (entry.stale && !entry.notified) {
        entry.notified = true;
        void vscode.window.showWarningMessage('NiftiSpy: Image changed on disk. Reopen the image to refresh it.');
      }
      reply({ error: entry.stale ? 'Image changed on disk. Reopen the image.' : errorMessage(err) });
      this.logPerf(`[host-slice] ${axis} idx=${index} failed: ${errorMessage(err)}`);
    } finally {
      if (requestId && this.hostSliceCancels.get(cancelKey) === controller) {
        this.hostSliceCancels.delete(cancelKey);
      }
    }
  }

  /** Abort one in-flight host relay request (stale wheel tick / prefetch). */
  private cancelHostSlice(webviewId: string, requestId: number): void {
    if (!requestId) return;
    this.hostSliceCancels.get(`${webviewId}:${requestId}`)?.abort();
  }

  private handlePerfReport(msg: PerfReportMessage): void {
    const { ext, relay } = msg;
    const format = msg.format && /^\.[a-z0-9]{1,8}$/.test(msg.format) ? msg.format : msg.isGzip ? '.nii.gz' : '.nii';
    const size = (msg.voxelBytes / (1024 * 1024)).toFixed(1);
    const lines = [
      `NiftiSpy Load Performance Report${ext?.isRemoteSSH ? ' [Remote-SSH]' : ''}`,
      `${format} · ${size} MiB of voxels`,
    ];
    const duration = (label: string, ms?: number) => {
      if (typeof ms === 'number' && Number.isFinite(ms) && ms >= 0) lines.push(`  ${label}: ${ms.toFixed(1)} ms`);
    };
    if (relay) {
      lines.push('Webview · full volume relay');
      duration('Config to first axial preview', relay.previewMs);
      duration('Request to first chunk', relay.waitMs);
      duration('First chunk to decoded volume (transfer and decode overlap)', relay.transferDecodeMs);
      duration('Decoded volume to render submission', msg.viewSetupMs);
      duration('Request to render submission', relay.requestMs);
      duration('Config to render submission (automatic)', relay.autoMs);
    } else {
      const stream = ext?.stream;
      lines.push('Extension host · stages can overlap');
      duration('Load before normalization', ext?.totalLoad);
      if (msg.isGzip && stream) {
        const backend = stream.nativeBackend;
        if (['system-zlib', 'libdeflate', 'rusty-rapidgzip'].includes(backend ?? ''))
          lines.push(`  Decoder: ${backend}`);
        duration('Read and decompress', stream.totalDecompress);
        duration('Header parse', stream.headerParse);
        duration('Display range', stream.statsCompute);
      }
      duration('Normalization and remaining statistics', ext?.downcastOrStats);
      duration('Cache update', ext?.cacheSet);
      duration('Webview receipt to render submission (excludes IPC)', msg.viewSetupMs);
    }
    lines.push('Display compositing is not measured.');
    this.logPerf(lines.join('\n'));
  }

  /** Deliver a message to the currently focused NiftiSpy webview, if any. */
  postToActiveWebview(message: Record<string, unknown>): void {
    for (const [, entry] of this.activeWebviews) {
      if (entry.panel.active) {
        entry.panel.webview.postMessage(message);
        return;
      }
    }
  }

  dispose(): void {
    // Terminate all active webview abort controllers
    for (const [, entry] of this.activeWebviews) {
      entry.abortController.abort();
    }
    this.activeWebviews.clear();
    this.wasmReadyPanels.clear();
    this.remoteHttpFallbacks.clear();
    this.pendingFallbacks.clear();
    for (const [, controller] of this.hostSliceCancels) controller.abort();
    this.hostSliceCancels.clear();
    disposeHostSliceAgent();
    // Cancel all queued loads
    this.loadQueue.cancel('__all__');
    // Drop materialized parser scratch volumes
    for (const [, files] of this.parsedTempFiles) {
      void removeTempVolumes(files);
    }
    this.parsedTempFiles.clear();
    // Close HTTP proxy server
    this.proxy?.stop();
    this.proxy = null;
    // Dispose all status bar items
    this.cacheStatusBarItem?.dispose();
    this.nativeStatusBarItem?.dispose();
    this.debugStatusBarItem?.dispose();
    this.perfChannel?.dispose();
    this.chunkProgressItem?.dispose();
    for (const [, item] of this.gzipIndexStatusItems) {
      item.dispose();
    }
    this.gzipIndexStatusItems.clear();
  }

  private updateCacheStatusBar(): void {
    if (!this.cacheStatusBarItem) return;
    const info = this.volumeCache.getCacheInfo();
    const mb = Math.round(info.totalBytes / (1024 * 1024));
    this.cacheStatusBarItem.text = `$(database) NiftiSpy: ${info.entries}/${info.maxEntries} vol, ${mb} MB`;
  }

  async openCustomDocument(
    uri: vscode.Uri,
    _openContext: vscode.CustomDocumentOpenContext,
    _token: vscode.CancellationToken,
  ): Promise<vscode.CustomDocument> {
    return { uri, dispose: () => {} };
  }

  async resolveCustomEditor(
    document: vscode.CustomDocument,
    webviewPanel: vscode.WebviewPanel,
    _token: vscode.CancellationToken,
  ): Promise<void> {
    const webview = webviewPanel.webview;
    const webviewId = String(this.webviewCounter++);
    const images = new Map<
      string,
      { fileName: string; uri: vscode.Uri; controller: AbortController; signal: AbortSignal; version: string }
    >();
    let session: AbortController | undefined;
    let disposed = false;
    webview.options = {
      enableScripts: true,
      localResourceRoots: [
        vscode.Uri.joinPath(this.context.extensionUri, 'dist'),
        vscode.Uri.joinPath(document.uri, '.'),
      ],
    };
    const releaseImage = (loadId: string) => {
      const image = images.get(loadId);
      if (!image) return;
      image.controller.abort();
      images.delete(loadId);
      this.proxy?.releaseWebview(webviewId, loadId);
      this.remoteHttpFallbacks.delete(loadId);
      this.pendingFallbacks.delete(loadId);
      const temps = this.parsedTempFiles.get(loadId);
      this.parsedTempFiles.delete(loadId);
      if (temps) void removeTempVolumes(temps);
      if (![...images.values()].some((other) => other.uri.toString() === image.uri.toString())) {
        this.volumeCache.releaseWebview(webviewId, image.uri.toString());
      }
    };
    const release = () => {
      if (!session) return;
      session.abort();
      for (const [key, controller] of this.hostSliceCancels) {
        if (key.startsWith(webviewId + ':')) {
          controller.abort();
          this.hostSliceCancels.delete(key);
        }
      }
      for (const id of images.keys()) releaseImage(id);
      if (this.wasmReadyPanels.delete(webviewId)) this.updateNativeStatus();
      this.loadQueue.cancel(webviewId);
      this.proxy?.releaseWebview(webviewId);
      this.volumeCache.releaseWebview(webviewId);
      this.activeWebviews.delete(webviewId);
      this.updateCacheStatusBar();
    };
    webviewPanel.onDidChangeViewState(() => {
      if (webviewPanel.active) {
        this.loadQueue.promote(webviewId);
        for (const image of images.values()) {
          this.volumeCache.setActive(image.uri.toString(), webviewId);
          const file = localFilePath(image.uri);
          if (!file || !image.version) continue;
          void fs.promises
            .stat(file)
            .then(
              (stat) => [stat.mtimeMs, stat.ctimeMs, stat.size, stat.ino].join(':'),
              () => null,
            )
            .then((version) => {
              if (!image.signal.aborted && image.version && version !== image.version) {
                image.version = '';
                void vscode.window.showWarningMessage(
                  'NiftiSpy: An open image changed on disk. Reopen the image to refresh it.',
                );
              }
            });
        }
      }
    });
    webviewPanel.onDidDispose(() => {
      disposed = true;
      release();
    });
    // Every dispatch owns an immutable signal and id. A slow result from a
    // closed/reloaded panel cannot update the next image in that panel.
    const dispatch = async (uri: vscode.Uri, added: boolean, sessionSignal: AbortSignal) => {
      if (sessionSignal.aborted) return;
      const controller = new AbortController();
      const signal = AbortSignal.any([sessionSignal, controller.signal]);
      const loadId = this.newLoadId();
      const fileName = path.basename(uri.fsPath || uri.path);
      const target = Object.create(webview, {
        postMessage: {
          value: (message: Record<string, unknown>) =>
            signal.aborted ? Promise.resolve(false) : webview.postMessage({ ...message, loadId }),
        },
      }) as vscode.Webview;
      const config = vscode.workspace.getConfiguration('niftispy');
      const policy = config.get<'off' | 'auto' | 'force'>('nativeAcceleration', 'auto');
      this.updateNativeStatus();
      const format = findVolumeFormat(uri.fsPath || uri.path);
      const pair = await resolveAnalyzePair(uri);
      const filePath = localFilePath(pair.dataUri);
      const isRemote = !filePath;
      const wan = isWanRemote();
      const isGzip = !format && /\.gz$/i.test(pair.dataUri.path || filePath);
      const fullVolumePolicy = config.get<string>('fullVolumePolicy', 'adaptive');
      let fileSize = 0;
      let validationToken = '';
      try {
        if (filePath) {
          const stat = await fs.promises.stat(filePath);
          fileSize = stat.size;
          validationToken = [stat.mtimeMs, stat.ctimeMs, stat.size, stat.ino].join(':');
        } else {
          const stat = await vscode.workspace.fs.stat(pair.dataUri);
          fileSize = Number(stat.size);
          if (stat.mtime) validationToken = [stat.mtime, stat.size].join(':');
        }
      } catch {
        // Unverified reads cannot reuse data from a previous open.
      }
      if (signal.aborted) return;
      images.set(loadId, { fileName, uri, signal, controller, version: pair.separateImg ? '' : validationToken });
      const defer =
        isRemote ||
        (wan && (fullVolumePolicy === 'manual' || pair.separateImg || shouldUseSliceMode(fileSize, undefined, isGzip)));
      await target.postMessage({
        type: added ? 'newImage' : 'config',
        enableLOD: config.get('enableLOD', true),
        defaultColormap: config.get('defaultColormap', 'gray'),
        previewMode: config.get('previewMode', 'binary'),
        renderBackend: config.get('renderBackend', 'canvas'),
        fullVolumePolicy,
        nativeAcceleration: policy,
        isRemote,
        isRemoteSsh: wan || isRemote,
        deferFullVolume: defer,
        skipHttpFallback: !!format || isRemote || wan,
        hostParsed: !!format,
        fileUrl: isRemote || wan ? 'niftispy://host/pending/' + loadId : webview.asWebviewUri(pair.dataUri).toString(),
        fileName,
        isGzip,
        webviewId,
        fileSize,
        validationToken: pair.separateImg ? loadId : validationToken,
      });
      if (signal.aborted) return;
      try {
        if (format) {
          await this.loadParsedVolume(target, webviewId, loadId, uri, signal, format, validationToken);
        } else if (isAnalyzeHeaderPath(uri.fsPath || uri.path) && !pair.separateImg) {
          throw new Error('Matching .img file not found next to the .hdr file.');
        } else if (isRemote) {
          await this.loader.tryRemoteSshHttpLoad(
            target,
            webviewId,
            loadId,
            uri,
            uri.path,
            fileSize,
            validationToken,
            signal,
          );
        } else {
          await this.loader.startLocalLoad(target, webviewId, loadId, uri, signal, fileSize, validationToken, pair);
        }
      } catch (err) {
        if (!signal.aborted) await target.postMessage({ type: 'loadError', message: errorMessage(err) });
      }
    };

    webview.onDidReceiveMessage(async (msg) => {
      if (disposed) return;
      if (msg.type === 'ready') {
        release();
        session = new AbortController();
        this.activeWebviews.set(webviewId, { panel: webviewPanel, abortController: session });
        await dispatch(document.uri, false, session.signal);
      } else if (!session || session.signal.aborted) return;
      else if (msg.type === 'releaseImage') {
        releaseImage(String(msg.loadId || ''));
      } else if (msg.type === 'wasmReady') {
        this.wasmReadyPanels.add(webviewId);
        this.updateNativeStatus();
      } else if (msg.type === 'navigationRequest') {
        const loadId = String(msg.loadId || '');
        const fb = this.remoteHttpFallbacks.get(loadId);
        if (!fb || fb.signal !== images.get(loadId)?.signal || fb.signal.aborted) return;
        await this.loader.sendNavigationVolume(webviewId, loadId, String(msg.entryId || ''), msg.time);
      } else if (msg.type === 'cancelHostTransfer') {
        const loadId = String(msg.loadId || '');
        const pending = this.pendingFallbacks.get(loadId);
        if (images.has(loadId) && pending && pending.id !== undefined && pending.id === msg.transferId) {
          pending.controller.abort();
          this.pendingFallbacks.delete(loadId);
        }
      } else if (msg.type === 'remoteHttpFallback') {
        const loadId = String(msg.loadId || '');
        const fb = this.remoteHttpFallbacks.get(loadId);
        if (!fb || fb.signal !== images.get(loadId)?.signal || fb.signal.aborted) {
          await webview.postMessage({
            type: 'loadError',
            loadId,
            message: 'The remote connection was interrupted. Reopen the file to retry.',
          });
          return;
        }
        const id = Number.isSafeInteger(msg.transferId) && msg.transferId > 0 ? Number(msg.transferId) : undefined;
        const previous = this.pendingFallbacks.get(loadId);
        if (previous && (id === undefined || previous.id === id)) return;
        previous?.controller.abort();
        const transfer = { id, controller: new AbortController() };
        this.pendingFallbacks.set(loadId, transfer);
        const signal = AbortSignal.any([fb.signal, transfer.controller.signal]);
        // A retry can start before the previous IPC queue is empty. Bind
        // every reply, including errors, to this attempt as well as the file.
        const target = Object.create(fb.webview, {
          postMessage: {
            value: (message: Record<string, unknown>) =>
              signal.aborted
                ? Promise.resolve(false)
                : fb.webview.postMessage(id === undefined ? message : { ...message, transferId: id }),
          },
        }) as vscode.Webview;
        try {
          if (fb.entryId) {
            // Use the exact parsed snapshot that provided the preview, even
            // for a detached payload or an in-memory virtual file system.
            const proxy = this.proxy;
            const entry = proxy?.getEntry(fb.entryId);
            if (!proxy || !entry || entry.webviewId !== webviewId || entry.loadId !== loadId || entry.stale)
              throw new Error('Reopen the image to resume.');
            if (entry.hostHeader) {
              const image = images.get(loadId)!;
              const header = entry.hostHeader;
              if (fb.fileSize > SLICE_MODE_MIN_BYTES) {
                await this.loader.remoteSshChunkedLoad(
                  target,
                  fb.fsPath,
                  fb.fileSize,
                  fb.validationToken,
                  signal,
                  false,
                  loadId,
                  {
                    header,
                    fileName: image.fileName,
                    validate: (stat) => proxy.validateEntrySource(entry, stat),
                  },
                );
                return;
              }
              await proxy.validateEntrySource(entry);
              if (signal.aborted) return;
              // Only the chosen member belongs to the image. A tiny array
              // can live inside a much larger archive.
              const key = image.uri.toString();
              const version = fb.validationToken === loadId || !localFilePath(image.uri) ? '' : fb.validationToken;
              const cached = this.volumeCache.get(key, version);
              if (cached) {
                this.volumeCache.setActive(key, webviewId);
                this.postCachedVolume(target, cached);
                return;
              }
              const raw = await readRange(fb.fsPath, header.voxOffset, header.voxOffset + fb.fileSize);
              await proxy.validateEntrySource(entry);
              if (!signal.aborted)
                this.publishParsedVolume(target, key, { ...header, voxOffset: 0 }, raw, signal, version);
              return;
            }
            await proxy.validateEntrySource(entry);
            const { rawData, header } = await proxy.loadFileData(entry, signal);
            if (!header) throw new Error('Cannot decode the remote volume.');
            if (!signal.aborted) this.publishParsedVolume(target, entry.uri.toString(), { ...header }, rawData, signal);
          } else {
            await this.loader.remoteSshChunkedLoad(
              target,
              fb.fsPath,
              fb.fileSize,
              fb.validationToken,
              signal,
              fb.isGzip,
              loadId,
            );
          }
        } catch (err) {
          if (!signal.aborted) await target.postMessage({ type: 'loadError', loadId, message: errorMessage(err) });
        } finally {
          if (this.pendingFallbacks.get(loadId) === transfer) this.pendingFallbacks.delete(loadId);
        }
      } else if (msg.type === 'webviewLog') {
        // Webview/worker stage trace. Only reachable from the perf channel, so
        // a stalled fast-path load can be diagnosed after the fact.
        this.logPerf(`[webview] ${String(msg.line || '')}`);
      } else if (msg.type === 'sliceRequest') {
        // Remote-SSH slice mode: the webview asks the host for one plane and
        // the host reads it over its own loopback proxy. The webview's direct
        // path depends on VS Code's port forwarding (slow to come up, and
        // sometimes refused outright), which is why wheel scrolling appeared
        // dead until the forwarded URL finally answered.
        await this.handleHostSliceRequest(msg, webview, webviewId);
      } else if (msg.type === 'sliceCancel') {
        this.cancelHostSlice(webviewId, Number(msg.requestId) || 0);
      } else if (msg.type === 'perfReport') {
        this.handlePerfReport(msg);
      } else if (msg.type === 'selectImage') {
        const signal = session.signal;
        const files = await vscode.window.showOpenDialog({
          canSelectMany: false,
          filters: { Volumes: ['nii', 'nii.gz', 'hdr', 'img', ...VOLUME_EXTENSIONS.map((ext) => ext.slice(1))] },
          title: 'Select Image File',
        });
        if (files?.length) await dispatch(files[0], true, signal);
      } else if (msg.type === 'exportSlice') {
        const { axis, sliceIndex, data } = msg;
        if (
          !['axial', 'coronal', 'sagittal', 'mip'].includes(axis) ||
          !Number.isSafeInteger(sliceIndex) ||
          sliceIndex < 0
        )
          return;
        const name =
          images.get(String(msg.loadId || ''))?.fileName ||
          msg.fileName ||
          path.basename(document.uri.fsPath || document.uri.path);
        const safeName = Array.from(String(name), (char) => (char.charCodeAt(0) < 32 ? '_' : char)).join('');
        const baseName =
          path.win32
            .basename(safeName)
            .replace(/(\.nii\.gz|\.[^.]*)$/i, '')
            .replace(/[<>:"/\\|?*]/g, '_')
            .replace(/^\.+/, '')
            .slice(0, 128) || 'image';
        const time = Number.isSafeInteger(msg.timeIdx) && msg.timeIdx > 0 ? '_t' + msg.timeIdx : '';
        const defaultName =
          (axis === 'mip' ? baseName + '_mip' : [baseName, axis, sliceIndex].join('_')) + time + '.png';
        const saveUri = await vscode.window.showSaveDialog({
          defaultUri: vscode.Uri.joinPath(document.uri, '..', defaultName),
          filters: { 'PNG Images': ['png'] },
          title: 'Export Slice as PNG',
        });
        if (saveUri && data) {
          const pngData = new Uint8Array(data);
          await vscode.workspace.fs.writeFile(saveUri, pngData);
          vscode.window.showInformationMessage(`Slice exported to ${saveUri.fsPath}`);
        }
      } else if (msg.type === 'openExternal') {
        const { url } = msg;
        if (typeof url === 'string' && url.startsWith('https://github.com/MaiwulanjiangMaiming/NiftiSpy/issues')) {
          await vscode.env.openExternal(vscode.Uri.parse(url));
        }
      } else if (msg.type === 'getTemplate') {
        // Registration flow, step 1: resolve the template volume for the
        // requested mode and ship its raw bytes to the webview. The MNI path
        // remembers the chosen file in the user-level `niftispy.mniTemplatePath`
        // setting so subsequent runs start instantly; the custom path always
        // asks. Errors land back in the webview as regStatus failures so the
        // sidebar button state recovers cleanly.
        try {
          const cfg = vscode.workspace.getConfiguration('niftispy');
          let tplPath = msg.mode === 'mni' ? cfg.get<string>('mniTemplatePath') || '' : '';
          if (!tplPath) {
            const picked = await vscode.window.showOpenDialog({
              canSelectMany: false,
              title:
                msg.mode === 'mni'
                  ? 'Select MNI standard template (e.g. MNI152_T1_2mm.nii.gz)'
                  : 'Select custom template volume',
              filters: { 'NIfTI volumes': ['nii', 'gz'] },
            });
            if (!picked || picked.length === 0) {
              webview.postMessage({
                type: 'regStatus',
                requestId: msg.requestId,
                mode: msg.mode,
                ok: false,
                cancelled: true,
                message: 'Template selection cancelled',
              });
              return;
            }
            tplPath = picked[0].fsPath;
            if (msg.mode === 'mni') {
              await cfg.update('mniTemplatePath', tplPath, vscode.ConfigurationTarget.Global);
            }
          }
          const tplUri = vscode.Uri.file(tplPath);
          const bytes = new Uint8Array(await vscode.workspace.fs.readFile(tplUri));
          // postMessage clones buffers (no transfer-list support), so hand it
          // a standalone ArrayBuffer of exact payload size.
          webview.postMessage({
            type: 'templateData',
            requestId: msg.requestId,
            mode: msg.mode,
            name: path.basename(tplPath),
            bytes,
          });
        } catch (err) {
          webview.postMessage({
            type: 'regStatus',
            requestId: msg.requestId,
            mode: msg.mode,
            ok: false,
            message: `Template load failed: ${errorMessage(err)}`,
          });
        }
      }
    });
    webview.html = buildViewerHtml(
      webview,
      this.context.extensionUri,
      (this.context.extension.packageJSON as { version?: string }).version || 'unknown',
    );
  }

  private postCachedVolume(
    webview: vscode.Webview,
    cached: Omit<CachedVolume, 'timestamp' | 'byteSize' | 'activeWebviewId'>,
  ): void {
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
      voxelData: cached.voxelData.buffer,
      voxOffset: cached.voxelData.byteOffset,
      voxelLength: cached.voxelData.byteLength,
      datatype: cached.header.datatype,
    });
  }

  private async loadParsedVolume(
    webview: vscode.Webview,
    webviewId: string,
    loadId: string,
    uri: vscode.Uri,
    signal: AbortSignal,
    format: VolumeFormat,
    validationToken: string,
  ): Promise<void> {
    const uriKey = uri.toString();
    const isRemote = !localFilePath(uri) || isWanRemote();

    const cached = !isRemote && this.volumeCache.get(uriKey, validationToken);
    if (cached) {
      this.volumeCache.setActive(uriKey, webviewId);
      this.postCachedVolume(webview, cached);
      return;
    }

    this.volumeCache.setActive(uriKey, webviewId);

    if (isRemote) {
      const dispatched = await this.startParsedRemoteLoad(
        webview,
        webviewId,
        loadId,
        uri,
        format,
        validationToken,
        signal,
      );
      if (dispatched) return;
    }

    try {
      const { parsed, tempFiles } = await this.parseVolumeUri(uri, format, true);
      if (tempFiles.length) this.trackParsedTemps(loadId, tempFiles, signal);
      if (signal.aborted) return;
      if (!parsed.rawData) throw new Error('parser produced no voxel data');
      this.publishParsedVolume(
        webview,
        uriKey,
        parsed.header,
        parsed.rawData,
        signal,
        parsed.detached ? '' : validationToken,
      );
    } catch (err) {
      if (signal.aborted) return;
      const message = errorMessage(err);
      webview.postMessage({ type: 'loadError', message });
      vscode.window.showErrorMessage(`NiftiSpy: cannot open ${path.basename(uri.fsPath || uri.path)} — ${message}`);
    }
  }

  /**
   * Serve all host-parsed data from the registered, seekable voxel range.
   * The same host connection carries exact planes, navigation and optional
   * full loads, without waiting for a forwarded port or sending a container.
   */
  private async startParsedRemoteLoad(
    webview: vscode.Webview,
    webviewId: string,
    loadId: string,
    uri: vscode.Uri,
    format: VolumeFormat,
    validationToken: string,
    signal: AbortSignal,
  ): Promise<boolean> {
    const manual =
      vscode.workspace.getConfiguration('niftispy').get<string>('fullVolumePolicy', 'adaptive') === 'manual';
    let entryId = '';
    try {
      const { parsed, tempFiles } = await this.parseVolumeUri(uri, format, false);
      this.trackParsedTemps(loadId, tempFiles, signal);
      if (signal.aborted) return true;
      if (!parsed.dataPath) {
        if (!parsed.rawData) throw new Error('No voxels returned by image parser');
        parsed.dataPath = await writeTempVolume(parsed.rawData);
        this.trackParsedTemps(loadId, [parsed.dataPath], signal);
        if (signal.aborted) return true;
      }

      this.proxy ??= new LocalFileProxy(this.volumeCache, (line) => this.logPerf(line));
      const proxy = this.proxy;
      await proxy.start();
      if (signal.aborted) return true;
      const dataUri = vscode.Uri.file(parsed.dataPath);
      const proxyUrl = proxy.registerFile(dataUri, undefined, parsed.header, webviewId, loadId);
      entryId = proxyUrl.split('/').pop()!;
      if (parsed.detached || !validationToken) validationToken = loadId;
      const dataSize = volumeLayout(parsed.header, (await fs.promises.stat(parsed.dataPath)).size).bytes;
      if (signal.aborted) return true;
      const fileName = path.basename(uri.fsPath || uri.path);
      this.remoteHttpFallbacks.set(loadId, {
        webview,
        signal,
        entryId,
        fileSize: dataSize,
        validationToken,
        fsPath: parsed.dataPath,
        isGzip: false,
      });

      let preview: Awaited<ReturnType<LocalFileProxy['extractPreviewForWebview']>> = null;
      try {
        preview = await proxy.extractPreviewForWebview(entryId, signal, true);
      } catch {
        this.logPerf('[remote-ssh-slice] parsed preview failed, dispatching header only');
      }
      if (signal.aborted) return true;
      const header = preview?.header || parsed.header;
      const firstFrame = preview
        ? await encodePreviewFrame(
            preview.header,
            preview.slices,
            preview.globalMin,
            preview.globalMax,
            preview.sliceIdx,
          ).catch(() => null)
        : null;
      if (signal.aborted) return true;
      await webview.postMessage({
        type: 'remoteSliceMode',
        sourceIdentity: remoteIdentity(uri),
        url: 'niftispy://host/file/' + entryId,
        hostOnly: true,
        fileName,
        webviewId,
        loadId,
        fileSize: dataSize,
        validationToken,
        isGzip: false,
        hostParsed: true,
        axialFirst: preview?.axialFirst,
        deferFullVolume: true,
        hostSlices: true,
        entryId,
        header,
        globalMin: preview?.globalMin ?? 0,
        globalMax: preview?.globalMax ?? 1,
        slope: header.scl_slope || 1,
        inter: header.scl_inter || 0,
        sliceIdx: preview?.sliceIdx ?? {
          axial: 0,
          coronal: Math.floor(header.ny / 2),
          sagittal: Math.floor(header.nx / 2),
        },
        ...(firstFrame
          ? { previewFrame: firstFrame.frame, previewFrameGzip: firstFrame.gzip }
          : {
              axialSlice: preview?.slices.axial,
              coronalSlice: preview?.slices.coronal,
              sagittalSlice: preview?.slices.sagittal,
            }),
        partialPreview: true,
        perfExtTiming: { isRemoteSSH: true, path: 'remote-parsed-slice' },
      });
      return true;
    } catch (err) {
      if (entryId) this.proxy?.unregisterFile(entryId);
      this.remoteHttpFallbacks.delete(loadId);
      if (signal.aborted) return true;
      if (manual) throw err;
      this.logPerf('[parsed] remote dispatch failed, reading in host');
      return false;
    }
  }

  /**
   * Parsers read from disk; virtual file systems (vscode-vfs) are materialized
   * once so the same path-based parsers can run.
   */
  private async parseVolumeUri(
    uri: vscode.Uri,
    format: VolumeFormat,
    memory: boolean,
  ): Promise<{ parsed: ParsedVolume; tempFiles: string[] }> {
    const fsPath = uri.fsPath;
    // file:// and vscode-remote:// paths both exist on the extension host.
    if (fsPath && (uri.scheme === 'file' || uri.scheme.startsWith('vscode-remote'))) {
      try {
        const parsed = await format.parse(fsPath, { memory });
        return { parsed, tempFiles: parsed.tempFiles || [] };
      } catch (err) {
        if ((err as NodeJS.ErrnoException)?.code !== 'ENOENT') throw err;
      }
    }
    const bytes = new Uint8Array(await vscode.workspace.fs.readFile(uri));
    const dir = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'niftispy-'));
    const file = path.join(dir, path.basename(fsPath || uri.path));
    try {
      await fs.promises.writeFile(file, bytes);
      const parsed = await format.parse(file, { memory: true });
      return { parsed, tempFiles: [file, ...(parsed.tempFiles || [])] };
    } catch (err) {
      await removeTempVolumes([file]);
      throw err;
    }
  }

  private trackParsedTemps(loadId: string, files: string[], signal: AbortSignal): void {
    if (!files.length) return;
    if (signal.aborted) {
      void removeTempVolumes(files);
      return;
    }
    const existing = this.parsedTempFiles.get(loadId);
    if (existing) existing.push(...files);
    else this.parsedTempFiles.set(loadId, [...files]);
  }

  private publishParsedVolume(
    webview: vscode.Webview,
    uriKey: string,
    header: NiiHeader,
    rawData: Uint8Array,
    signal: AbortSignal,
    sourceVersion = '',
  ): void {
    if (signal.aborted) return;
    const slope = header.scl_slope || 1;
    const inter = header.scl_slope ? header.scl_inter || 0 : 0;

    // Publish every timepoint so header.nt always matches the bytes on the
    // wire. Keep Float64 precision and normalize byte order before sending.
    const prepared = prepareParsedPayload(header, rawData);
    // A pooled parser buffer can contain unrelated file data outside this
    // view. postMessage clones the whole ArrayBuffer, including unused bytes.
    const payload =
      prepared.payload.byteOffset || prepared.payload.byteLength !== prepared.payload.buffer.byteLength
        ? new Uint8Array(prepared.payload)
        : prepared.payload;
    const { min, max } =
      prepared.min !== undefined && prepared.max !== undefined
        ? { min: prepared.min, max: prepared.max }
        : computeVoxelStats(payload, header);
    const volume = { sourceVersion, header, voxelData: payload, min, max, slope, inter };
    if (sourceVersion) {
      this.volumeCache.set(uriKey, volume);
      this.updateCacheStatusBar();
    }
    this.postCachedVolume(webview, volume);
  }

  private isWebviewActive(webviewId: string): boolean {
    const entry = this.activeWebviews.get(webviewId);
    return !!entry && entry.panel.active;
  }

  private showChunkProgress(loaded: number, total: number): void {
    if (!this.chunkProgressItem) {
      this.chunkProgressItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 99);
    }
    const pct = total > 0 ? Math.round((loaded / total) * 100) : 0;
    this.chunkProgressItem.text = `$(database) Chunks: ${loaded}/${total} (${pct}%)`;
    this.chunkProgressItem.show();
  }

  private hideChunkProgress(): void {
    if (this.chunkProgressItem) {
      this.chunkProgressItem.hide();
    }
  }
}

/**
 * postMessage structured-clones an ArrayBuffer; Node Buffers can be slices of
 * a larger pool allocation, so hand the webview an exact, standalone buffer.
 */
function toStandaloneArrayBuffer(data: Buffer): ArrayBuffer {
  if (data.byteOffset === 0 && data.byteLength === data.buffer.byteLength) {
    return data.buffer as ArrayBuffer;
  }
  return data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
}
