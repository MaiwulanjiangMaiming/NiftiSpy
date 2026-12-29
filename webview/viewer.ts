import { RelaySession } from './viewer/relaySession';
import type { RelayChunk } from './viewer/relayTransfer';
import { volumeView, volumeLayout } from '../src/nifti/voxelData';
import { NiiHeader, DATATYPE_NAMES } from './nii-parser';
import { errorMessage, isAbortError } from '../src/errors';
import { NavigationCache, navigationSlice, readNavigationVolume } from './viewer/navigation';
import type { Axis, TypedArray, VolumeImage } from './viewer/types';
import { toGpuTypedArray } from './viewer/types';
import { RegistrationController, matchesAlignmentReference } from './viewer/registration';
import { CompareRenderer } from './viewer/compareRenderer';
import { WebGPURenderer } from './webgpuRenderer';
import { WebGLRenderer } from './viewer/webglRenderer';
import { COLORMAPS } from './viewer/colormaps';
import { MipRunner } from './viewer/mipRunner';
import { rotAxisAngle, mul3 } from './viewer/mip';
import { drawMeasurements, type Measurement } from './viewer/measure';
import { showToast, initTooltipSystem } from './viewer/ui';
import { BandwidthEstimator } from './viewer/pools';
import {
  HostSliceCache,
  decodeHostSliceMessage,
  inflateGzipSlice,
  hostSliceGzipSupported,
  hostSliceKey,
  planHostPrefetch,
  type HostSlicePayload,
} from './viewer/hostSlices';
import { spatialLabel } from './viewer/spatialUnits';
import { voxelToWorld, worldToVoxel, spatialUnitToMm, voxelRectangleArea } from './viewer/geometry';
import {
  getHeaderAxisDir,
  computeOrientationFromSform,
  computeOrientationFromQform,
  computeFlipsForHeader,
} from './viewer/orientation';
import { VolumeRaycaster } from './volumeRaycaster';
import { getVolumeCacheDB, makeTypedArrayFromBuffer } from './SliceCacheDB';
import { shouldAutoloadFullVolume as evaluateFullVolumePolicy, SLICE_MODE_MIN_BYTES } from '../src/volumePolicy';
import { PaintQueue } from './viewer/paintQueue';
import { PlanePainter, fitCanvas, paintMinimap } from './viewer/pixels';
import { PlaneCache, objectId } from './viewer/planeCache';
import { initWasmBindings } from './wasmBridge';
import {
  decodePreviewBinary,
  decodePreviewFrame,
  sliceHasSignal,
  toFloat32Array,
  toPreviewSlice,
  type PreviewData,
  type SliceIdxMessage,
} from './viewer/previewCodec';
import { setupInteraction as setupInteractionImpl, type InteractionHost } from './viewer/interaction';

interface VsCodeApi {
  postMessage(message: unknown): void;
  getState?(): unknown;
  setState?(state: unknown): void;
}
declare function acquireVsCodeApi(): VsCodeApi;
const vscode = acquireVsCodeApi();

interface SliceFrame {
  scannedRows?: number;
  approximate?: boolean;
  index: number;
  time: number;
  data: Float32Array;
  width: number;
  height: number;
  factor: number;
}

interface ViewerConfig {
  previewMode: 'binary' | 'json';
  renderBackend: 'auto' | 'webgl' | 'canvas';
  fullVolumePolicy: 'manual' | 'debounced' | 'eager' | 'adaptive';
  nativeAcceleration: 'off' | 'auto' | 'force';
}

interface PerformanceProfile {
  tier: 'high' | 'medium' | 'low';
  gpuAvailable: boolean;
  maxTextureSize: number;
  max3DTextureSize: number;
  cores: number;
  memoryMB: number;
}

type RenderBackend = 'webgpu' | 'webgl3d' | 'webgl2d' | 'canvas2d';

interface NiftiWindowGlobals {
  WORKER_URL?: string;
  REG_WORKER_URL?: string;
  __NII_WORKER_BLOB_URL__?: string;
  __NII_REG_WORKER_BLOB_URL__?: string;
  __niftiPerf?: unknown;
  requestIdleCallback?: typeof requestIdleCallback;
}
const win = window as Window & NiftiWindowGlobals;

interface WorkerStreamMessage extends PreviewData {
  id?: number;
  type: string;
  value?: number;
  stage?: string;
  error?: string;
  /** Diagnostic line forwarded to the host output channel ('log' messages). */
  line?: string;
  bytes?: number;
  durationMs?: number;
  rttMs?: number;
  voxelData?:
    | Int8Array
    | Uint8Array
    | Int16Array
    | Uint16Array
    | Int32Array
    | Uint32Array
    | Float32Array
    | Float64Array;
  factor?: number;
}

interface CacheStatsMessage {
  type: string;
  cacheHits?: number;
  cacheMisses?: number;
  cacheSize?: number;
  cacheEntries?: number;
}

interface RelayClock {
  firstChunkAt: number;
  requestedAt?: number;
  automatic: boolean;
}

interface CachedVolumeMessage {
  relayClock?: RelayClock;
  loadId?: string;
  header: NiiHeader;
  globalMin: number;
  globalMax: number;
  slope: number;
  inter: number;
  voxelData: unknown;
  voxOffset: number;
  voxelLength: number;
  datatype: number;
  sliceIdx: SliceIdxMessage;
  perfExtTiming?: Record<string, unknown>;
  perfVoxelBytes?: number;
}

interface ChunkedVolumeMessage extends RelayChunk {
  perfExtTiming?: Record<string, unknown>;
}

interface LodDataMessage {
  level: number;
  axial?: ArrayBuffer | number[];
  axialW?: number;
  axialH?: number;
  coronal?: ArrayBuffer | number[];
  coronalW?: number;
  coronalH?: number;
  sagittal?: ArrayBuffer | number[];
  sagittalW?: number;
  sagittalH?: number;
}

const DEBUG =
  typeof window !== 'undefined' &&
  typeof URLSearchParams !== 'undefined' &&
  new URLSearchParams(window.location.search).has('debug');

const images: VolumeImage[] = [];
let activeImageIdx = 0;
let compareMode = false;

let header: NiiHeader | null = null;
let volumeData:
  | Int8Array
  | Uint8Array
  | Int16Array
  | Uint16Array
  | Int32Array
  | Uint32Array
  | Float32Array
  | Float64Array
  | null = null;
const sabAvailable = typeof SharedArrayBuffer !== 'undefined';
let dataSlope = 1;
let dataInter = 0;
let globalMin = 0;
let globalMax = 1;
let initialWindowWidth = 1.0;
let initialWindowLevel = 0.5;

// Memory usage tracking
let totalVolumeBytes = 0;
let sharedBufferBytes = 0;
let workerCopyBytes = 0;

const sliceIdx = { axial: 0, coronal: 0, sagittal: 0 };
let timeIdx = 0;
let windowWidth = 1.0;
let windowLevel = 0.5;

let overlayOpacity = 0.5;
type CompareLayout = 'overlay' | 'sideBySide';
let compareLayout: CompareLayout = 'overlay';
// Indices of the two images taking part in compare mode, chosen via the
// per-image checkboxes in the sidebar (exactly two must be checked).
let compareIdxA = 0;
let compareIdxB = 1;
/** Compare-pair accessor with index clamping after removals. */
function cmpImg(which: 0 | 1): VolumeImage | null {
  if (images.length === 0) return null;
  const a = Math.min(compareIdxA, images.length - 1);
  const b = Math.min(compareIdxB, images.length - 1);
  const img = images[which === 0 ? a : b];
  if (!img) return null;
  // A transform only applies to the reference grid used for that registration.
  if (which === 1 && img.align && !matchesAlignmentReference(img, images[a])) return { ...img, align: undefined };
  return img;
}
let colormap = 'gray';
let fileUrl = '';
let directUrl = ''; // Original remote URL for direct fetch (bypasses proxy)
let isGzip = false;
let fileName = '';
let crosshairVisible = true;
let isRemoteSource = false;
// When true, do not auto-download the full volume (large Remote-SSH files /
// HTTP remotes). Scrolling uses /slice; MIP/registration still require a
// manual or explicit full load.
let deferFullVolume = false;
let currentFileSize = 0;
// WebviewId assigned by the extension host (used to route fallback
// requests such as 'remoteHttpFallback' back to the right webview).
let currentWebviewId = '';
// Unique id for the load currently being dispatched. A webview can own
// several images (Add Image / compare), so fallback messages must carry the
// loadId instead of relying on webviewId alone.
let currentLoadId = '';
// Remote-SSH slice mode: when the host offers to relay planes, every wheel
// step goes through postMessage instead of the port-forwarded proxy URL. The
// forward can be unavailable (connection refused) or take tens of seconds to
// come up, during which the slice index changed but no pixels ever arrived.
let hostSliceMode = false;
let hostSliceEntryId = '';
let hostSliceSeq = 0;

interface HostSliceFrame {
  type: 'slice';
  axis: Axis;
  index: number;
  factor: number;
  width: number;
  height: number;
  data: Float32Array;
  fromCache?: boolean;
  /** Bytes actually received from the host (compressed/native), for link stats. */
  wireBytes?: number;
  /** True when the host had to scan the gzip stream instead of reading disk. */
  slow?: boolean;
}

interface PendingHostSlice {
  resolve: (v: HostSliceFrame) => void;
  reject: (e: unknown) => void;
  timer: ReturnType<typeof setTimeout>;
  cleanup: () => void;
  axis: Axis;
  index: number;
  factor: number;
  timeIdx: number;
}

const hostSlicePending = new Map<number, PendingHostSlice>();

/**
 * Recently displayed host-relayed planes. Without this every scroll-back paid
 * the full postMessage round trip plus remote extraction again; with it the
 * predictive prefetch below can keep sequential scrolling ahead of the wheel.
 */
const hostSliceCache = new HostSliceCache();

interface HostPrefetchEntry {
  timeIdx: number;
  superseded?: boolean;
  requestId: number;
  axis: Axis;
  index: number;
  factor: number;
  timer: number;
}
const hostPrefetchInflight = new Map<string, HostPrefetchEntry>();
const lastPlaneTime: Partial<Record<Axis, number>> = {};
const missStartedAt: Partial<Record<Axis, number>> = {};
const hostPrefetchLastIndex: Partial<Record<Axis, number>> = {};
const hostPrefetchDirection: Partial<Record<Axis, 1 | -1>> = {};
// Coronal/sagittal planes of a gzip source without a seekable cache require a
// full-stream scan on the host. Prefetching those would multiply that cost.
const hostSliceSlow: Partial<Record<Axis, boolean>> = {};
// Whether a real host response has established the slow/fast state for this
// axis. Preview-cache hits do not prove that neighbouring planes are cheap.
const hostSliceSlowKnown: Partial<Record<Axis, boolean>> = {};
let fullVolumeLoaded = false;
let interactionInitialized = false;
// Low-res preview state (Stage 1: strided sub-sampling)
let isLowResPreview = false;
let lowResFactor = 1;
let lowResBadge: HTMLDivElement | null = null;

// Measurement tools state
let measureMode = false;
const measurements: Measurement[] = [];
let measureDragStart: { x: number; y: number; axis: Axis } | null = null;
let measureClickPending: { x: number; y: number; axis: Axis } | null = null;

// Accessibility state
let highContrastPreferred = false;
try {
  highContrastPreferred = window.matchMedia('(prefers-contrast: more)').matches;
} catch {
  /* optional API unavailable */
}
let focusedCanvas: Axis | null = null;

// LOD (Level of Detail) progressive loading
interface LODSliceData {
  data: Float32Array;
  w: number;
  h: number;
}
interface LODLevelData {
  axial: LODSliceData | null;
  coronal: LODSliceData | null;
  sagittal: LODSliceData | null;
}
const lodData: Record<number, LODLevelData> = {};
const currentLOD: Record<Axis, number> = { axial: 2, coronal: 2, sagittal: 2 };
let enableLOD = true;
let lodUpgradeTimer: number | null = null;
let lastScrollTime = 0;

let remotePreviewToken = '';
// Progressive orthogonal previews are compressed asynchronously; a later
// frame can finish decoding first. Only the newest sequence may paint.
let remoteOrthoSeq = 0;

const MAX_RESIDENT_IMAGE_DATA = 4;
const MAX_PARALLEL_VOLUME_LOADS = 2;
const ACTIVE_FULL_LOAD_DEBOUNCE_MS = 180;

// ── Fast-path stall watchdog ─────────────────────────────────────────
// The Remote-SSH fast path fetches the port-forwarded proxy URL from a
// Worker. When the tunnel stalls without erroring (no rejection, no timeout,
// no message), the spinner used to stay up forever and nothing was reported
// to the host, so its chunked-transfer fallback never ran. Any progress from
// the worker resets this timer; silence beyond the budget falls back to the
// host-side chunked transfer explicitly.
const FAST_PATH_STALL_MS = 15_000;
interface FastPathWatchdog {
  loadId: string;
  timer: number | null;
  lastSignal: number;
  fired: boolean;
}
let fastPathWatchdog: FastPathWatchdog | null = null;

function clearFastPathWatchdog(): void {
  if (!fastPathWatchdog) return;
  if (fastPathWatchdog.timer !== null) window.clearTimeout(fastPathWatchdog.timer);
  fastPathWatchdog = null;
}

/** Any byte of progress proves the tunnel is alive — reset the stall timer. */
function noteFastPathSignal(): void {
  if (fastPathWatchdog) fastPathWatchdog.lastSignal = Date.now();
}

function startFastPathWatchdog(loadId: string): void {
  clearFastPathWatchdog();
  const state: FastPathWatchdog = { loadId, timer: null, lastSignal: Date.now(), fired: false };
  fastPathWatchdog = state;
  const tick = (): void => {
    if (fastPathWatchdog !== state || state.fired) return;
    const idle = Date.now() - state.lastSignal;
    if (idle < FAST_PATH_STALL_MS) {
      state.timer = window.setTimeout(tick, 1000);
      return;
    }
    state.fired = true;
    const reason = `fast path stalled: no progress for ${Math.round(idle / 1000)}s`;
    vscode.postMessage({ type: 'webviewLog', line: `[remote-ssh-http] ${reason} — falling back` });
    vscode.postMessage({
      type: 'remoteHttpFallback',
      webviewId: currentWebviewId,
      loadId,
      reason,
    });
    loadingText.textContent = 'Retrying with chunked transfer...';
    updateProgress(0.02, 'Retrying with chunked transfer...');
    // Stop the stalled worker so it cannot race the host-side transfer.
    volumeWorkerCancels.get(fileUrl)?.();
    clearFastPathWatchdog();
  };
  state.timer = window.setTimeout(tick, 1000);
}

/** Race a promise against a deadline so a hung browser API cannot block a load. */
function withTimeout<T>(promise: Promise<T>, timeoutMs: number, label: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = window.setTimeout(() => reject(new Error(`${label} timed out after ${timeoutMs}ms`)), timeoutMs);
    promise.then(
      (value) => {
        window.clearTimeout(timer);
        resolve(value);
      },
      (err) => {
        window.clearTimeout(timer);
        reject(err);
      },
    );
  });
}

let activeVolumeLoads = 0;
type VolumeLoadPriority = 'active' | 'background';
type VolumeLoadReason = 'user' | 'auto';
interface QueuedVolumeLoad {
  key: string;
  priority: VolumeLoadPriority;
  reason: VolumeLoadReason;
  cancelled: boolean;
  run: () => void;
  reject: (reason?: unknown) => void;
}
const volumeLoadQueue: QueuedVolumeLoad[] = [];
let nextStreamRequestId = 2000;
let activeVolumeLoadKey: string | null = null;
const volumeWorkers = new Map<string, Worker>();
const volumeWorkerCancels = new Map<string, () => void>();
const volumeLoadReasons = new Map<string, VolumeLoadReason>();
let activeLoadDebounceTimer: number | null = null;
let scheduledActiveIndex: number | null = null;

// Per-axis AbortController for cancelling stale slice requests
const sliceAbortControllers = new Map<Axis, AbortController>();
const interactiveAxes = new Set<Axis>();

const currentSlices: Record<Axis, SliceFrame | null> = {
  axial: null,
  coronal: null,
  sagittal: null,
};

const viewFlips: Record<string, { flipX: boolean; flipY: boolean }> = {
  axial: { flipX: false, flipY: false },
  coronal: { flipX: false, flipY: false },
  sagittal: { flipX: false, flipY: false },
};

const perfMonitor = {
  previewLoads: [] as number[],
  fullLoads: [] as number[],
  sliceTimings: [] as unknown[],
  renderTimes: [] as number[],
  failures: 0,
  evictions: 0,
};

// NOTE: worker-side OffscreenCanvas slice rendering was removed.
// transferControlToOffscreen() irreversibly transfers ownership of the
// display canvas away from the main thread: afterwards getContext('2d')
// returns null forever and assigning canvas.width THROWS, so every main-
// thread painter (canvas2d fallback, compare mode, prefetch blit, GL blit)
// died mid-render and the viewport went blank while info panels kept
// updating. All GPU backends now render into private canvases and blit.

// FPS Counter
const fpsCounter = {
  frames: [] as number[],
  lastTime: 0,

  recordFrame(): void {
    const now = performance.now();
    this.frames.push(now);
    // Remove entries older than 1 second
    const cutoff = now - 1000;
    while (this.frames.length > 0 && this.frames[0] < cutoff) {
      this.frames.shift();
    }
    this.lastTime = now;
  },

  getFPS(): number {
    return this.frames.length;
  },
};

const viewerConfig: ViewerConfig = {
  previewMode: 'binary',
  renderBackend: 'auto',
  fullVolumePolicy: 'adaptive',
  nativeAcceleration: 'auto',
};

const previewRequestCache = new Map<string, Promise<PreviewData | null>>();
let thumbnailObserver: IntersectionObserver | null = null;

// Disk cache statistics (updated from worker responses)
const diskCacheStats = {
  cacheHits: 0,
  cacheMisses: 0,
  cacheSize: 0,
  cacheEntries: 0,
};

let lastStatsRequest = -Infinity;
function requestDiskCacheStats(): void {
  if (slicePool && performance.now() - lastStatsRequest >= 1000) {
    lastStatsRequest = performance.now();
    slicePool
      .dispatch<CacheStatsMessage>({ type: 'getCacheStats' })
      .then((msg) => {
        if (msg && msg.type === 'cacheStats') {
          diskCacheStats.cacheHits = msg.cacheHits || 0;
          diskCacheStats.cacheMisses = msg.cacheMisses || 0;
          diskCacheStats.cacheSize = msg.cacheSize || 0;
          diskCacheStats.cacheEntries = msg.cacheEntries || 0;
        }
      })
      .catch(() => {});
  }
}

function publishPerfMonitor() {
  win.__niftiPerf = {
    renderBackend,
    glAxes: sliceGL?.isReady() ? 3 : 0,
    glContexts: sliceGL?.isReady() ? 1 : 0,
    previewLoads: [...perfMonitor.previewLoads],
    fullLoads: [...perfMonitor.fullLoads],
    sliceTimings: [...perfMonitor.sliceTimings],
    renderTimes: [...perfMonitor.renderTimes],
    failures: perfMonitor.failures,
    evictions: perfMonitor.evictions,
    queuedLoads: volumeLoadQueue.length,
    activeLoads: activeVolumeLoads,
    residentImages: images.filter((img) => !!img.data).length,
    activeVolumeLoadKey,
    scheduledActiveIndex,
    fps: fpsCounter.getFPS(),
    memory: {
      totalVolumeBytes,
      residentVolumeBytes: images.reduce((sum, img) => sum + (img.data?.buffer.byteLength ?? 0), 0),
      residentBudgetBytes,
      sharedBufferBytes,
      workerCopyBytes,
      sabAvailable,
      savedBytes: workerCopyBytes > 0 ? workerCopyBytes - sharedBufferBytes : 0,
    },
    prefetch: sliceRenderCache.getStats(),
    diskCache: { ...diskCacheStats },
  };
  // Request fresh stats from workers for next publish
  requestDiskCacheStats();
}

function makeAbortError(): Error {
  const err = new Error('Load superseded by newer selection');
  err.name = 'AbortError';
  return err;
}

let nextWorkerRequestId = 1;
// Requests are tracked together with the worker that owns them so a crashed
// or wedged worker can be settled instead of leaving the caller hanging.
const workerRequests = new Map<
  number,
  { worker: Worker; resolve: (value: unknown) => void; reject: (reason?: unknown) => void }
>();
const sliceQualityTimers: Partial<Record<Axis, number>> = {};

// Row-major 3x3 identity for the MIP virtual trackball (see computeMIP).
const MIP_IDENTITY: number[] = [1, 0, 0, 0, 1, 0, 0, 0, 1];

const viewState = {
  axial: { zoom: 1, panX: 0, panY: 0 },
  coronal: { zoom: 1, panX: 0, panY: 0 },
  sagittal: { zoom: 1, panX: 0, panY: 0 },
  mip: { rot: MIP_IDENTITY.slice() },
};

let maximizedView: string | null = null;
let sidebarCollapsed = false;
let sidebarWidth = 180;

const perfProfile = detectPerformance();
// Soft ceiling for reloadable volumes. Never drop the visible image, the
// compared pair, a running operation or an image without a reload path.
const residentBudgetBytes = Math.min(1024, Math.max(256, perfProfile.memoryMB / 4)) * 1024 * 1024;
const planeBudgetMiB = perfProfile.tier === 'high' ? 48 : perfProfile.tier === 'medium' ? 24 : 12;
const sliceRenderCache = new PlaneCache(planeBudgetMiB * 1024 * 1024, 64);
const slicePainter = new PlanePainter();
const PRELOAD_RANGE = perfProfile.tier === 'high' ? 5 : perfProfile.tier === 'medium' ? 3 : 1;

// Each GL pass blits into a different visible Canvas2D surface. Since the
// passes are synchronous, all axes can share one private context and texture.
let sliceGL: WebGLRenderer | undefined;
const webgpuRenderers: Partial<Record<Axis, WebGPURenderer>> = {};
let webgpuAvailable = false;
let webgpuChecked = false;
let renderBackend: RenderBackend = 'canvas2d';

// Sync detection: WebGL2 getContext is synchronous — no need for async.
// WebGPU is checked asynchronously later (non-blocking, graceful upgrade).
function detectBestRenderBackendSync(): RenderBackend {
  try {
    const testCanvas = document.createElement('canvas');
    const gl2 = testCanvas.getContext('webgl2') as WebGL2RenderingContext | null;
    if (gl2) {
      const max3D = gl2.getParameter(gl2.MAX_3D_TEXTURE_SIZE) || 0;
      if (max3D >= 256) return 'webgl3d';
      return 'webgl2d';
    }
  } catch {
    /* optional API unavailable */
  }
  return 'canvas2d';
}

function applyRenderBackend(configValue: string): void {
  // Only explicit WebGL opts in. Keep diagnostics and prefetch consistent with the active painter.
  renderBackend = configValue === 'webgl' ? detectBestRenderBackendSync() : 'canvas2d';
}

applyRenderBackend('auto');

let volumeRaycaster: VolumeRaycaster | null = null;
let renderMode: 'slice' | 'volume' = 'slice';
let mipInitialized = false;
let volumeRotationMatrix = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]) as Float32Array;
let volumeZoom = 1.0;
let isDraggingVolume = false;
let lastVolumeMouseX = 0;
let lastVolumeMouseY = 0;

const bandwidthEstimator = new BandwidthEstimator();

function shouldAutoloadFullVolume(): boolean {
  return evaluateFullVolumePolicy({
    policy: viewerConfig.fullVolumePolicy,
    fileSize: currentFileSize,
    sliceMode: deferFullVolume,
    quality: bandwidthEstimator.qualityLevel,
    gzip: isGzip,
    expandedBytes: header ? header.nx * header.ny * header.nz * (header.nt || 1) * header.bytesPerVoxel : undefined,
    deviceMemoryGiB: (navigator as Navigator & { deviceMemory?: number }).deviceMemory,
  });
}

function volumeHasTimepoint(t: number): boolean {
  if (!header || !volumeData) return false;
  const frame = header.nx * header.ny * header.nz;
  return volumeData.length >= (Math.max(0, t) + 1) * frame;
}

function slicePrefetchCount(): number {
  if (isVerySlowLink()) return 1;
  if (bandwidthEstimator.qualityLevel === 'high') return 4;
  return Math.min(PRELOAD_RANGE, 3);
}

// Warm up the TCP/TLS connection for a remote URL as early as possible and
// measure the round-trip time. On high-latency links this hides the handshake
// cost from the first real Range request.
const warmupCache = new Map<string, Promise<void>>();
function isWarmupable(url: string): boolean {
  return url.startsWith('http://') || url.startsWith('https://');
}
async function warmupConnection(url: string): Promise<void> {
  if (!isWarmupable(url)) return;
  const cached = warmupCache.get(url);
  if (cached) return cached;
  const promise = (async () => {
    try {
      const start = performance.now();
      // Use HEAD when allowed; fallback to a tiny Range request.  Both warm
      // the connection without transferring meaningful data.
      const controller = new AbortController();
      const timeout = window.setTimeout(() => controller.abort(), 5000);
      let resp: Response | undefined;
      try {
        resp = await fetch(url, { method: 'HEAD', signal: controller.signal, mode: 'cors' });
      } catch {
        // HEAD may be disallowed; try a single-byte Range request.
        controller.abort();
        const ctrl2 = new AbortController();
        const t2 = window.setTimeout(() => ctrl2.abort(), 5000);
        resp = await fetch(url, {
          method: 'GET',
          headers: { Range: 'bytes=0-0' },
          signal: ctrl2.signal,
          mode: 'cors',
        });
        window.clearTimeout(t2);
      } finally {
        window.clearTimeout(timeout);
      }
      if (resp) {
        // Ensure response body is consumed so the connection can be reused.
        try {
          await resp.body?.cancel();
        } catch {
          /* ignore */
        }
        const rtt = performance.now() - start;
        bandwidthEstimator.addRttSample(rtt);
        if (DEBUG) console.log('[NiftiSpy] connection warmup RTT:', rtt.toFixed(1), 'ms for', url);
      }
    } catch (err) {
      if (DEBUG) console.log('[NiftiSpy] connection warmup failed:', errorMessage(err));
    }
  })();
  warmupCache.set(url, promise);
  return promise;
}

function injectPreconnectHint(url: string): void {
  if (!isWarmupable(url)) return;
  try {
    const u = new URL(url);
    const origin = u.origin;
    if (!origin || origin === location.origin) return;
    const id = 'preconnect-' + origin.replace(/[^a-z0-9]/gi, '-');
    if (document.getElementById(id)) return;
    const link = document.createElement('link');
    link.id = id;
    link.rel = 'preconnect';
    link.href = origin;
    link.crossOrigin = 'anonymous';
    document.head.appendChild(link);
    const dns = document.createElement('link');
    dns.id = id + '-dns';
    dns.rel = 'dns-prefetch';
    dns.href = origin;
    document.head.appendChild(dns);
  } catch {
    // ignore malformed URLs
  }
}

// TRIANGLE_STRIP destination quad in NDC for a device-pixel rect on a canvas.
// Matches the CPU painter's zoom/pan geometry (image rect centered in the
// container + pan offsets); a missing dst covers the full canvas.
function detectPerformance(): PerformanceProfile {
  const nav = navigator as Navigator & { deviceMemory?: number };
  const cores = nav.hardwareConcurrency || 4;
  const memoryMB = nav.deviceMemory ? nav.deviceMemory * 1024 : 4096;

  let gpuAvailable = false;
  let maxTextureSize = 4096;
  let max3DTextureSize = 0;
  try {
    const testCanvas = document.createElement('canvas');
    const gl = testCanvas.getContext('webgl2') || testCanvas.getContext('webgl');
    if (gl) {
      gpuAvailable = true;
      maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
      if (gl instanceof WebGL2RenderingContext) {
        max3DTextureSize = gl.getParameter(gl.MAX_3D_TEXTURE_SIZE) || 0;
      }
    }
  } catch {
    /* optional API unavailable */
  }

  let tier: 'high' | 'medium' | 'low';
  if (cores >= 8 && memoryMB >= 4096 && gpuAvailable) {
    tier = 'high';
  } else if (cores >= 4 && memoryMB >= 2048) {
    tier = 'medium';
  } else {
    tier = 'low';
  }

  return { tier, gpuAvailable, maxTextureSize, max3DTextureSize, cores, memoryMB };
}

// --- Measurement Tools ---
function canvasToVoxel(axis: Axis, cx: number, cy: number): [number, number, number] | null {
  if (!header) return null;
  const { nx, ny, nz, dx, dy, dz } = header;
  const pixelW = axis === 'sagittal' ? ny * dy : nx * dx;
  const pixelH = axis === 'axial' ? ny * dy : nz * dz;
  const canvas = canvases[axis];
  const container = canvas.parentElement!;
  const dw = container.clientWidth;
  const dh = container.clientHeight;
  const vs = viewState[axis];
  const ar = pixelW / pixelH;
  let cw: number, ch: number;
  if (dw / dh > ar) {
    ch = dh;
    cw = ch * ar;
  } else {
    cw = dw;
    ch = cw / ar;
  }
  cw *= vs.zoom;
  ch *= vs.zoom;
  const imgLeft = (dw - cw) / 2 + vs.panX;
  const imgTop = (dh - ch) / 2 + vs.panY;
  const flips = viewFlips[axis];
  const nx_c = flips?.flipX ? 1 - (cx - imgLeft) / cw : (cx - imgLeft) / cw;
  const ny_c = flips?.flipY ? 1 - (cy - imgTop) / ch : (cy - imgTop) / ch;
  if (nx_c < 0 || nx_c > 1 || ny_c < 0 || ny_c > 1) return null;
  if (axis === 'axial') return [nx_c * nx, (1 - ny_c) * ny, sliceIdx.axial];
  if (axis === 'coronal') return [nx_c * nx, sliceIdx.coronal, (1 - ny_c) * nz];
  return [sliceIdx.sagittal, nx_c * ny, (1 - ny_c) * nz];
}

function computeLineDistance(axis: Axis, x1: number, y1: number, x2: number, y2: number): number {
  if (!header) return 0;
  const v1 = canvasToVoxel(axis, x1, y1);
  const v2 = canvasToVoxel(axis, x2, y2);
  if (!v1 || !v2) return 0;
  const [wx1, wy1, wz1] = voxelToWorld(header, v1[0], v1[1], v1[2]);
  const [wx2, wy2, wz2] = voxelToWorld(header, v2[0], v2[1], v2[2]);
  return Math.sqrt((wx2 - wx1) ** 2 + (wy2 - wy1) ** 2 + (wz2 - wz1) ** 2);
}

function computeRoiArea(axis: Axis, x1: number, y1: number, x2: number, y2: number): number {
  if (!header) return 0;
  const v1 = canvasToVoxel(axis, x1, y1);
  const v2 = canvasToVoxel(axis, x2, y2);
  if (!v1 || !v2) return 0;
  const vx = canvasToVoxel(axis, x2, y1);
  const vy = canvasToVoxel(axis, x1, y2);
  return vx && vy ? voxelRectangleArea(header, v1, vx, vy) : 0;
}

function paintMeasurements(): void {
  if (!header || compareMode) {
    drawMeasurements([], highContrastPreferred);
    return;
  }
  const { nx, ny, nz, dx, dy, dz } = header;
  const visible: Measurement[] = [];
  for (const m of measurements) {
    const axis = m.axis;
    if (m.image !== images[activeImageIdx]?.header || m.t !== timeIdx || m.slice !== sliceIdx[axis]) continue;
    const container = canvases[axis].parentElement!;
    const vs = viewState[axis],
      dw = container.clientWidth,
      dh = container.clientHeight;
    const ar = (axis === 'sagittal' ? ny * dy : nx * dx) / (axis === 'axial' ? ny * dy : nz * dz);
    const cw = Math.min(dw, dh * ar) * vs.zoom,
      ch = cw / ar;
    const left = (dw - cw) / 2 + vs.panX,
      top = (dh - ch) / 2 + vs.panY;
    const [u1, v1, u2, v2] = m.uv;
    visible.push({ ...m, x1: left + u1 * cw, y1: top + v1 * ch, x2: left + u2 * cw, y2: top + v2 * ch });
  }
  drawMeasurements(visible, highContrastPreferred);
}

function clearMeasurements(): void {
  measureClickPending = measureDragStart = null;
  measurements.length = 0;
  paintMeasurements();
}

// --- Accessibility ---
function a11yAnnounce(text: string): void {
  const el = document.getElementById('a11y-announce');
  if (el) el.textContent = text;
}

// --- Input Validation ---
function validateSliceIndex(axis: Axis, idx: number): number {
  if (!header) return 0;
  const max = axis === 'axial' ? header.nz - 1 : axis === 'coronal' ? header.ny - 1 : header.nx - 1;
  return Math.max(0, Math.min(max, Math.round(idx)));
}

function validateWindowLevel(ww: number, wl: number): { windowWidth: number; windowLevel: number } {
  return {
    windowWidth: isFinite(ww) && ww > 0 ? ww : 1,
    windowLevel: isFinite(wl) ? wl : 0.5,
  };
}

function restartCrashedWorker(axis: Axis): void {
  const idx = AXIS_TO_WORKER_IDX[axis];
  const oldWorker = sliceWorkers[idx];
  if (oldWorker) {
    oldWorker.terminate();
    sliceWorkers[idx] = null;
  }
  // Worker will be recreated on next use via getSliceWorker
  console.warn(`[NiftiSpy] Restarted worker for ${axis}`);
}

const loading = document.getElementById('loading') as HTMLDivElement;
const loadingText = document.getElementById('loading-text') as HTMLSpanElement;
const loadingDetail = document.getElementById('loading-detail') as HTMLSpanElement;
const progress = document.getElementById('progress-bar') as HTMLDivElement;

const canvases = {
  axial: document.getElementById('axial') as HTMLCanvasElement,
  coronal: document.getElementById('coronal') as HTMLCanvasElement,
  sagittal: document.getElementById('sagittal') as HTMLCanvasElement,
  mip: document.getElementById('mip') as HTMLCanvasElement,
};

const compareRenderer = new CompareRenderer({
  getImages: () => images,
  getImage: (which) => cmpImg(which),
  getSliceIdx: () => sliceIdx,
  getTimeIdx: () => timeIdx,
  getLayout: () => compareLayout,
  getOverlayOpacity: () => overlayOpacity,
  getCanvases: () => canvases,
  getViewState: () => ({
    axial: viewState.axial,
    coronal: viewState.coronal,
    sagittal: viewState.sagittal,
  }),
  getWindow: () => ({ width: windowWidth, level: windowLevel }),
  isCrosshairVisible: () => crosshairVisible,
  isMipInitialized: () => mipInitialized && fullVolumeLoaded,
  paintMIP: () => paintMIP(),
  updateAllInfo: () => updateAllInfo(),
  updateDirectionLabels: (axis) => updateDirectionLabels(axis),
  updateCrosshair: (axis, w, h, zoom, panX, panY, cw, ch) => updateCrosshair(axis, w, h, zoom, panX, panY, cw, ch),
  updateScaleBar: (axis, pixelW, pixelH, zoom, cw) => updateScaleBar(axis, pixelW, pixelH, zoom, cw),
  updateMinimap: (axis, w, h, zoom, panX, panY, cw, ch, data) =>
    updateMinimap(axis, w, h, zoom, panX, panY, cw, ch, data),
  extractSliceFromImage: (img, axis, idx) => extractSliceFromImage(img, axis, idx),
});

const sliceWorkers: (Worker | null)[] = [];
const AXIS_TO_WORKER_IDX: Record<Axis, number> = { axial: 0, coronal: 1, sagittal: 2 };
let cachedBlobUrl: string | null = null;
let blobUrlPromise: Promise<string> | null = null;
const WORKER_SCRIPT_TIMEOUT_MS = 20_000;
// A slice the viewer asked for must settle (or be abandoned) inside this
// window. Requests used to hang forever when a worker died or an IndexedDB
// lookup wedged, and because refreshSlices waited on all three axes the
// viewer simply stopped repainting while pan/zoom kept working.
const SLICE_REQUEST_TIMEOUT_MS = 15_000;

type WorkerPayload = Record<string, unknown> & { signal?: AbortSignal };

class SliceWorkerPool {
  static identity: Record<string, unknown> | null = null;
  private attach(worker: Worker) {
    attachWorkerRouter(worker);
    if (SliceWorkerPool.identity) worker.postMessage(SliceWorkerPool.identity);
  }
  private workers: Worker[] = [];
  private idle: Worker[] = [];
  private maxSize: number;
  private blobUrl: string | null = null;
  private queue: Array<{ payload: WorkerPayload; resolve: (v: unknown) => void; reject: (e: unknown) => void }> = [];
  private terminated = false;

  constructor(maxSize: number) {
    this.maxSize = maxSize;
  }

  async init(): Promise<void> {
    this.blobUrl = await ensureWorkerBlobUrl();
    const initialSize = Math.min(this.maxSize, 3);
    for (let i = 0; i < initialSize; i++) {
      const w = new Worker(this.blobUrl);
      this.attach(w);
      this.workers.push(w);
      this.idle.push(w);
    }
  }

  dispatch<T = unknown>(payload: WorkerPayload): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      const resolveUnknown = (v: unknown) => resolve(v as T);
      const idleWorker = this.idle.shift();
      if (idleWorker) {
        this.exec(idleWorker, payload, resolveUnknown, reject);
      } else if (this.workers.length < this.maxSize) {
        const w = new Worker(this.blobUrl!);
        this.attach(w);
        this.workers.push(w);
        this.exec(w, payload, resolveUnknown, reject);
      } else {
        this.queue.push({ payload, resolve: resolveUnknown, reject });
      }
    });
  }

  private exec(
    worker: Worker,
    payload: WorkerPayload,
    resolve: (v: unknown) => void,
    reject: (e: unknown) => void,
  ): void {
    // AbortSignal cannot be structured-cloned into a Worker. Keep it on the
    // caller side (requestSliceFrame ignores replies after abort) and skip
    // queued requests that have already become obsolete.
    const { signal, ...message } = payload;
    if (signal?.aborted) {
      reject(makeAbortError());
      this.release(worker);
      return;
    }
    const id = nextWorkerRequestId++;
    let settled = false;
    // Bare setTimeout (not window.setTimeout) keeps this pool usable in the
    // isolated worker test runtime, which injects only global timers.
    let timer: ReturnType<typeof setTimeout> | null = null;
    const finish = (kind: 'resolve' | 'reject', value: unknown) => {
      if (settled) return;
      settled = true;
      if (timer !== null) clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      workerRequests.delete(id);
      if (kind === 'resolve') resolve(value);
      else reject(value);
      this.release(worker);
    };
    const onAbort = () => {
      // Without this the pool kept every aborted request's worker pinned until
      // the request settled on its own; fast scrolling starved all workers and
      // no slice was ever rendered again.
      const pending = workerRequests.get(id);
      if (pending) pending.reject(makeAbortError());
    };
    workerRequests.set(id, {
      worker,
      resolve: (msg: unknown) => finish('resolve', msg),
      reject: (err?: unknown) => finish('reject', err),
    });
    // A request that never answers must not wedge the pool: reject it, then
    // replace the worker because its fetch may still be stuck.
    timer = setTimeout(() => {
      const pending = workerRequests.get(id);
      if (!pending) return;
      pending.reject(new Error(`Slice request timed out after ${SLICE_REQUEST_TIMEOUT_MS / 1000}s`));
      this.retire(worker);
    }, SLICE_REQUEST_TIMEOUT_MS);
    signal?.addEventListener('abort', onAbort, { once: true });
    try {
      worker.postMessage({ ...message, id });
    } catch (err) {
      workerRequests.get(id)?.reject(err);
    }
  }

  private release(worker: Worker): void {
    if (this.terminated || !this.workers.includes(worker)) return;
    if (this.queue.length > 0) {
      const next = this.queue.shift()!;
      this.exec(worker, next.payload, next.resolve, next.reject);
    } else if (!this.idle.includes(worker)) {
      this.idle.push(worker);
    }
  }

  /** Drop a worker that crashed or never answered and replace it, so wedged
   *  requests can never exhaust the pool. */
  retire(worker: Worker): void {
    if (!this.workers.includes(worker)) return;
    this.workers = this.workers.filter((w) => w !== worker);
    this.idle = this.idle.filter((w) => w !== worker);
    worker.terminate();
    for (const [, pending] of [...workerRequests]) {
      if (pending.worker === worker) pending.reject(new Error('Slice worker was replaced'));
    }
    if (this.terminated || !this.blobUrl || this.workers.length >= this.maxSize) return;
    const replacement = new Worker(this.blobUrl);
    this.attach(replacement);
    this.workers.push(replacement);
    this.release(replacement);
  }

  broadcast(message: Record<string, unknown>): void {
    for (const w of this.workers) w.postMessage(message);
  }

  terminate(): void {
    this.terminated = true;
    const workers = this.workers;
    for (const w of workers) {
      for (const [, pending] of [...workerRequests]) {
        if (pending.worker === w) pending.reject(makeAbortError());
      }
      w.terminate();
    }
    for (const entry of this.queue) entry.reject(makeAbortError());
    this.workers = [];
    this.idle = [];
    this.queue = [];
  }

  setErrorHandler(handler: (err: ErrorEvent) => void): void {
    for (const w of this.workers) w.onerror = handler;
  }
}

let slicePool: SliceWorkerPool | null = null;
let slicePoolInit: Promise<void> | null = null;

async function ensureWorkerBlobUrl(): Promise<string> {
  if (win.__NII_WORKER_BLOB_URL__) return win.__NII_WORKER_BLOB_URL__!;
  if (cachedBlobUrl) return cachedBlobUrl;
  // Memoize the in-flight fetch: without this, every caller started its own
  // request for the worker script, and a request that never settles left the
  // volume spinner up forever (no error, no host fallback).
  if (!blobUrlPromise) {
    blobUrlPromise = (async () => {
      const ctrl = new AbortController();
      const timer = window.setTimeout(() => ctrl.abort(new Error('worker script timeout')), WORKER_SCRIPT_TIMEOUT_MS);
      let workerSrc: string;
      try {
        const workerResp = await fetch(win.WORKER_URL!, { signal: ctrl.signal });
        if (!workerResp.ok) throw new Error(`Worker fetch failed: ${workerResp.status}`);
        workerSrc = await workerResp.text();
      } catch (err) {
        if (ctrl.signal.aborted) {
          throw new Error(`Worker script load timed out after ${WORKER_SCRIPT_TIMEOUT_MS / 1000}s`);
        }
        throw err;
      } finally {
        window.clearTimeout(timer);
      }
      const blob = new Blob([workerSrc], { type: 'application/javascript' });
      cachedBlobUrl = URL.createObjectURL(blob);
      win.__NII_WORKER_BLOB_URL__ = cachedBlobUrl;
      return cachedBlobUrl;
    })().finally(() => {
      blobUrlPromise = null;
    });
  }
  return blobUrlPromise;
}

function attachWorkerRouter(worker: Worker) {
  if ((worker as Worker & { __routerAttached?: boolean }).__routerAttached) return;
  (worker as Worker & { __routerAttached?: boolean }).__routerAttached = true;
  worker.onmessage = (ev) => {
    const msg = ev.data;
    if (msg?.type === 'bandwidthSample') {
      if (msg.timing) {
        perfMonitor.sliceTimings.push(msg.timing);
        if (perfMonitor.sliceTimings.length > 100) perfMonitor.sliceTimings.shift();
      }
      bandwidthEstimator.addSample(msg.bytes || 0, msg.durationMs || 0);
      return;
    }
    const pending = workerRequests.get(msg.id);
    if (pending && msg?.type !== 'progress' && msg?.type !== 'preview' && msg?.type !== 'volume') {
      workerRequests.delete(msg.id);
      if (msg.type === 'error') pending.reject(new Error(msg.error || 'Worker error'));
      else pending.resolve(msg);
      return;
    }
  };
  // Worker crash recovery
  worker.onerror = (e: ErrorEvent) => {
    console.error('[NiftiSpy] Worker error:', e.message);
    // A dead worker can never answer the requests queued on it; settle them so
    // the caller can retry instead of waiting forever.
    for (const [, pending] of [...workerRequests]) {
      if (pending.worker === worker) pending.reject(new Error(e.message || 'Slice worker crashed'));
    }
    // Find which axis this worker belongs to and restart it
    const idx = sliceWorkers.indexOf(worker);
    if (idx >= 0) {
      const axis = (['axial', 'coronal', 'sagittal'] as Axis[])[idx];
      if (axis) restartCrashedWorker(axis);
    } else if (slicePool) {
      slicePool.retire(worker);
    }
  };
}

async function getSlicePool(): Promise<SliceWorkerPool> {
  if (!slicePool) {
    const maxWorkers = Math.min(navigator.hardwareConcurrency || 4, 6);
    const pool = new SliceWorkerPool(maxWorkers);
    slicePool = pool;
    slicePoolInit = pool.init().catch((err) => {
      sliceDiag('pool', `[slice] worker pool init failed: ${errorMessage(err)}`, 2);
      pool.terminate();
      slicePool = null;
      slicePoolInit = null;
      throw err;
    });
  }
  // All three axes can request their first slice concurrently. Every caller
  // must wait until the pool has a blob URL and its initial workers.
  await slicePoolInit;
  return slicePool!;
}

async function ensureAllSliceWorkers(): Promise<void> {
  await getSlicePool();
}

function broadcastToSliceWorkers(message: Record<string, unknown>): void {
  if (message.type === 'setFileHash') {
    SliceWorkerPool.identity = message;
  }
  if (slicePool) slicePool.broadcast(message);
  for (const worker of sliceWorkers) {
    if (worker) worker.postMessage(message);
  }
}

function cancelVolumeLoadByKey(key: string | null): void {
  if (!key) return;
  const cancel = volumeWorkerCancels.get(key);
  if (cancel) {
    cancel();
    return;
  }
  const worker = volumeWorkers.get(key);
  volumeLoadReasons.delete(key);
  if (!worker) return;
  volumeWorkers.delete(key);
  if (activeVolumeLoadKey === key) activeVolumeLoadKey = null;
  worker.terminate();
  publishPerfMonitor();
}

function cancelAutoVolumeLoads(): void {
  for (const [key, reason] of [...volumeLoadReasons]) {
    if (reason === 'auto') cancelVolumeLoadByKey(key);
  }
  for (const entry of volumeLoadQueue) {
    if (entry.reason !== 'auto') continue;
    entry.cancelled = true;
    entry.reject(makeAbortError());
  }
  for (let i = volumeLoadQueue.length - 1; i >= 0; i--) {
    if (volumeLoadQueue[i].reason === 'auto') volumeLoadQueue.splice(i, 1);
  }
  if (preloadTimer) {
    window.clearTimeout(preloadTimer);
    preloadTimer = null;
  }
  if (activeLoadDebounceTimer) {
    window.clearTimeout(activeLoadDebounceTimer);
    activeLoadDebounceTimer = null;
  }
}

function onUserScrollSlices(): void {
  lastScrollTime = Date.now();
  // Prove the wheel/slider actually reached the slice-mode navigation path;
  // without this, a missing repaint is indistinguishable from a lost event.
  sliceDiag('scroll', '[slice] user scroll');
  // A wheel event should not keep cancelling the only download that
  // will remove the network from subsequent scrolls.
  if (fullVolumeLoaded && preloadTimer !== null) {
    window.clearTimeout(preloadTimer);
    preloadTimer = null;
  }
}

function cancelQueuedVolumeLoads(exceptKey?: string): void {
  for (const entry of volumeLoadQueue) {
    if (exceptKey && entry.key === exceptKey) continue;
    entry.cancelled = true;
    entry.reject(makeAbortError());
  }
  for (let i = volumeLoadQueue.length - 1; i >= 0; i--) {
    if (!exceptKey || volumeLoadQueue[i].key !== exceptKey) volumeLoadQueue.splice(i, 1);
  }
  publishPerfMonitor();
}

async function reprioritizeVolumeLoad(key: string, priority: VolumeLoadPriority): Promise<void> {
  if (priority !== 'active') return;
  cancelQueuedVolumeLoads(key);
  // Only cancel the active load when at capacity. With MAX_PARALLEL_VOLUME_LOADS > 1
  // we let the previous load continue in the background so the user can keep
  // browsing the first image while the second loads.
  if (activeVolumeLoadKey && activeVolumeLoadKey !== key && activeVolumeLoads >= MAX_PARALLEL_VOLUME_LOADS) {
    cancelVolumeLoadByKey(activeVolumeLoadKey);
  }
}

function queueVolumeLoad<T>(
  key: string,
  task: () => Promise<T>,
  priority: VolumeLoadPriority = 'background',
  reason: VolumeLoadReason = 'auto',
): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const entry: QueuedVolumeLoad = {
      key,
      priority,
      reason,
      cancelled: false,
      reject,
      run: () => {
        if (entry.cancelled) {
          reject(makeAbortError());
          return;
        }
        activeVolumeLoads++;
        activeVolumeLoadKey = key;
        volumeLoadReasons.set(key, reason);
        publishPerfMonitor();
        task()
          .then(resolve, reject)
          .finally(() => {
            activeVolumeLoads = Math.max(0, activeVolumeLoads - 1);
            if (activeVolumeLoadKey === key) activeVolumeLoadKey = null;
            volumeLoadReasons.delete(key);
            const next = volumeLoadQueue.shift();
            next?.run();
            publishPerfMonitor();
          });
      },
    };
    if (activeVolumeLoads < MAX_PARALLEL_VOLUME_LOADS) entry.run();
    else if (priority === 'active') volumeLoadQueue.unshift(entry);
    else volumeLoadQueue.push(entry);
    publishPerfMonitor();
  });
}

function evictInactiveImageData(preferredIndices: number[] = []) {
  const keep = new Set([activeImageIdx, ...preferredIndices]);
  if (compareMode && images.length >= 2) {
    // Protect the actual compare pair — not positions 0/1, which are
    // unrelated when the user compared e.g. images 3 and 5.
    keep.add(compareIdxA);
    keep.add(compareIdxB);
  }
  const loaded = images.map((img, idx) => ({ img, idx })).filter(({ img }) => !!img.data);
  let count = loaded.length;
  let bytes = loaded.reduce((sum, { img }) => sum + img.data!.buffer.byteLength, 0);
  if (count <= MAX_RESIDENT_IMAGE_DATA && bytes <= residentBudgetBytes) return;
  // Compare mode becomes visible only after both selected images resolve.
  // Hold the first one while the second is still loading.
  if (
    !compareMode &&
    images[compareIdxA]?.selected &&
    images[compareIdxB]?.selected &&
    (images[compareIdxA]?.loadPromise ||
      images[compareIdxB]?.loadPromise ||
      preferredIndices.includes(compareIdxA) ||
      preferredIndices.includes(compareIdxB))
  ) {
    keep.add(compareIdxA);
    keep.add(compareIdxB);
  }
  loaded.sort((a, b) => a.img.lastAccess - b.img.lastAccess);
  for (const { img, idx } of loaded) {
    if (count <= MAX_RESIDENT_IMAGE_DATA && bytes <= residentBudgetBytes) break;
    if (keep.has(idx) || img.loadPromise) continue;
    const reloadable = img.route?.hostOnly
      ? !!(img.loadId && img.route.entryId && (img.preParsedHeader || img.route.gzip || /\.nii$/i.test(img.name)))
      : !!(img.url || img.directUrl);
    if (!reloadable) continue;
    bytes -= img.data!.buffer.byteLength;
    count--;
    img.data = null;
    if (img.state === 'ready') img.state = 'preview';
    perfMonitor.evictions++;
  }
  publishPerfMonitor();
}

function tryUploadVolume3D() {
  if (!volumeData || !header) {
    volumeRaycaster?.clearVolume();
    return;
  }
  const { nx, ny, nz } = header;
  const n = nx * ny * nz;
  const rayBytes = renderMode === 'volume' ? n * Float32Array.BYTES_PER_ELEMENT : 0;
  const textureBytes = n * volumeData.BYTES_PER_ELEMENT;
  // A single native scalar texture covers all three slice planes. For
  // larger volumes, or when narrowing would lose scaling precision, use
  // on-demand 2D textures. Keep full frames on the viewer side.
  if (
    renderBackend === 'webgl3d' &&
    perfProfile.gpuAvailable &&
    textureBytes <= 512 * 1024 ** 2 &&
    textureBytes + rayBytes <= 1024 ** 3 &&
    !(volumeData instanceof Float64Array || volumeData instanceof Int32Array || volumeData instanceof Uint32Array)
  ) {
    const renderer = getOrCreateRenderer('axial', false);
    if (renderer && !renderer.isVolume3DReady())
      renderer.uploadVolume3D(toGpuTypedArray(volumeData.subarray(0, n)), nx, ny, nz);
  }
  if (
    renderBackend === 'webgpu' &&
    n * 4 * 3 + rayBytes <= 1024 ** 3 &&
    !(volumeData instanceof Float64Array || volumeData instanceof Int32Array || volumeData instanceof Uint32Array)
  ) {
    for (const device of Object.values(webgpuRenderers)) {
      if (device?.isReady() && !device.hasVolume3D())
        device.uploadVolume3D(toGpuTypedArray(volumeData.subarray(0, n)), nx, ny, nz);
    }
  }
  if (rayBytes > 1024 ** 3) {
    volumeRaycaster?.clearVolume();
    return;
  }

  // Lazy-init VolumeRaycaster only when user switches to volume mode
  // Avoids wasting GPU memory + upload time for the common slice-only workflow
  if (renderMode === 'volume') {
    if (!volumeRaycaster) {
      initVolumeRaycaster();
    }
    if (volumeRaycaster) {
      const gpuData = volumeData.subarray(timeIdx * n, (timeIdx + 1) * n);
      volumeRaycaster.uploadVolume(gpuData, nx, ny, nz, dataSlope, dataInter, [header.dx, header.dy, header.dz]);
    }
  }
}

function applyImageState(img: VolumeImage, preserveSlices = false) {
  measureClickPending = measureDragStart = null;
  header = img.header;
  timeIdx = Math.max(0, Math.min(timeIdx, (header?.nt || 1) - 1));
  computeViewFlips();
  volumeData = img.data;
  fullVolumeLoaded = !!img.data;
  dataSlope = img.slope;
  dataInter = img.inter;
  globalMin = img.min;
  globalMax = img.max;
  fileName = img.name;
  img.lastAccess = Date.now();
  // Release the old working set on image switches.
  sliceRenderCache.clear();
  // Clear old GPU 3D textures so the new volume's data gets uploaded.
  // Without this, isVolume3DReady() stays true from the previous image and
  // tryUploadVolume3D() skips the upload — rendering stale data after a switch.
  {
    sliceGL?.clearVolume3D();
    for (const axis of ['axial', 'coronal', 'sagittal'] as const) {
      webgpuRenderers[axis]?.clearVolume3D();
    }
  }
  tryUploadVolume3D();
  if (!preserveSlices && img.preview) {
    setCurrentSlice('axial', new Float32Array(img.preview.axial), img.header!.nx, img.header!.ny, 1);
    setCurrentSlice('coronal', new Float32Array(img.preview.coronal), img.header!.nx, img.header!.nz, 1);
    setCurrentSlice('sagittal', new Float32Array(img.preview.sagittal), img.header!.ny, img.header!.nz, 1);
  }
  // Keep the header info panel in sync with the newly active image (it reads
  // the global `header`, which was just swapped above).
  if (headerPanelVisible) updateHeaderPanel();
}

// Both worker downloads and IndexedDB restores must finish the visible UI.
// Worker "done" only means parsing finished; the image is ready after render.
function displayLoadedImage(img: VolumeImage): void {
  // The volume is in memory — the fast path (if any) finished, so stop
  // watching for a stall.
  clearFastPathWatchdog();
  const h = img.header;
  if (isLowResPreview && lowResFactor > 1) {
    sliceIdx.axial = Math.min(h!.nz - 1, Math.round(sliceIdx.axial * lowResFactor));
    sliceIdx.coronal = Math.min(h!.ny - 1, Math.round(sliceIdx.coronal * lowResFactor));
    sliceIdx.sagittal = Math.min(h!.nx - 1, Math.round(sliceIdx.sagittal * lowResFactor));
  } else if (!header || (!volumeData && sliceIdx.axial === 0 && !interactiveAxes.size)) {
    // No preview, or only the early z=0 preview: start at the volume center.
    sliceIdx.axial = Math.floor(h!.nz / 2);
    sliceIdx.coronal = Math.floor(h!.ny / 2);
    sliceIdx.sagittal = Math.floor(h!.nx / 2);
  }
  resetHostSliceState();
  img.navigation = img.scanningGrid = undefined;
  applyImageState(img, true);
  hideLowResBadge();
  updateFileInfo();
  updateSliderValues();
  renderAllViews();
  updateImagePicker();
  updateProgress(1, '', '');
  loading.style.display = 'none';
  setupInteraction();
}

async function loadVolumeViaWorker(
  loadKey: string,
  url: string,
  gz: boolean,
  progress?: (msg: WorkerStreamMessage) => void,
  directFetchUrl?: string,
  preParsedHeader?: NiiHeader,
): Promise<WorkerStreamMessage> {
  const worker = new Worker(await ensureWorkerBlobUrl());
  const requestId = nextStreamRequestId++;
  return new Promise((resolve, reject) => {
    volumeWorkers.set(loadKey, worker);
    publishPerfMonitor();
    const cleanup = () => {
      if (volumeWorkers.get(loadKey) === worker) {
        volumeWorkers.delete(loadKey);
        volumeWorkerCancels.delete(loadKey);
      }
      worker.terminate();
      publishPerfMonitor();
    };
    volumeWorkerCancels.set(loadKey, () => {
      cleanup();
      reject(makeAbortError());
    });
    worker.onmessage = (ev) => {
      const msg = ev.data as WorkerStreamMessage;
      if (msg.id !== requestId) return;
      if (msg.type === 'progress' || msg.type === 'preview' || msg.type === 'previewVolume') {
        noteFastPathSignal();
        progress?.(msg);
        return;
      }
      if (msg.type === 'log') {
        noteFastPathSignal();
        if (msg.line) vscode.postMessage({ type: 'webviewLog', line: `[worker] ${msg.line}` });
        return;
      }
      if (msg.type === 'bandwidthSample') {
        bandwidthEstimator.addSample(msg.bytes || 0, msg.durationMs || 0);
        if (msg.rttMs) bandwidthEstimator.addRttSample(msg.rttMs);
        return;
      }
      if (msg.type === 'cancelled') {
        cleanup();
        reject(makeAbortError());
        return;
      }
      if (msg.type === 'error') {
        cleanup();
        reject(new Error(msg.error || 'Load failed'));
        return;
      }
      if (msg.type === 'volume') {
        cleanup();
        resolve(msg);
      }
    };
    worker.onerror = (err) => {
      cleanup();
      reject(new Error(err.message || 'Worker error'));
    };
    // Optionally pass a recent bandwidth + RTT estimate so the Worker can choose
    // an initial chunk size tuned for the current network.
    worker.postMessage({
      id: requestId,
      type: 'loadVolume',
      url,
      isGzip: gz,
      directUrl: directFetchUrl || '',
      preParsedHeader: preParsedHeader || null,
      estimatedBps: bandwidthEstimator?.estimatedBps ?? 0,
      estimatedRttMs: bandwidthEstimator?.estimatedRttMs ?? 0,
      priority: volumeLoadReasons.get(loadKey) === 'user' ? 'user' : 'background',
    });
  });
}

let activationStartedAt = 0;
function scheduleActiveImageLoad(index: number, gridReady = false): void {
  if (activeLoadDebounceTimer !== null) window.clearTimeout(activeLoadDebounceTimer);
  const img = images[index];
  scheduledActiveIndex = index;
  if (!gridReady) activationStartedAt = performance.now();
  publishPerfMonitor();
  // Give previews a head start. Overlap expensive scans with the network
  // on large files. An early grid releases either timer after the debounce.
  const waitForGrid = isGzip && hostSliceMode && enableLOD && !img?.navigation;
  const overlap = waitForGrid && currentFileSize >= 64 * 1024 * 1024 && bandwidthEstimator.qualityLevel !== 'low';
  const deadline = activationStartedAt + (overlap ? 300 : waitForGrid ? 1400 : ACTIVE_FULL_LOAD_DEBOUNCE_MS);
  const run = () => {
    if (activeLoadDebounceTimer !== timer) return;
    window.clearTimeout(timer);
    activeLoadDebounceTimer = null;
    if (
      scheduledActiveIndex !== index ||
      activeImageIdx !== index ||
      img !== images[index] ||
      img?.data ||
      !shouldAutoloadFullVolume()
    )
      return;
    void ensureImageData(index, 'active', 'auto').catch((err) => {
      if (!isAbortError(err)) console.error('Failed to activate image:', err);
    });
  };
  const timer = (activeLoadDebounceTimer = window.setTimeout(run, Math.max(0, deadline - performance.now())));
  // Unfocused, visible Electron windows can clamp even a 1 ms timer to 1 s.
  const check = () => {
    if (activeLoadDebounceTimer !== timer) return;
    if (performance.now() >= deadline) run();
    else requestAnimationFrame(check);
  };
  requestAnimationFrame(check);
}

// ── Anticipatory preload of the next image ──────────────────────────
// After the active image finishes loading, we speculatively start loading
// the NEXT image in the background.  This way, when the user clicks "next",
// the data is either already in memory, in IndexedDB (instant restore), or
// mid-download (much shorter wait).  The preload uses 'background' priority
// so it never cancels or interferes with an active load.
let preloadTimer: number | null = null;
function isVerySlowLink(): boolean {
  return bandwidthEstimator.qualityLevel === 'low';
}

async function ensureFullVolumeForTool(): Promise<boolean> {
  if (volumeData && fullVolumeLoaded) return true;
  try {
    await ensureImageData(activeImageIdx, 'active', 'user');
    return !!(volumeData && fullVolumeLoaded);
  } catch {
    return false;
  }
}

function maybeScheduleFullVolume(index: number): void {
  if (!shouldAutoloadFullVolume()) return;
  const policy = viewerConfig.fullVolumePolicy;
  const small = currentFileSize > 0 && currentFileSize <= SLICE_MODE_MIN_BYTES;
  if (policy === 'eager' || (policy === 'adaptive' && (small || !deferFullVolume))) {
    void ensureImageData(index, 'active', 'auto').catch((err) => {
      if (!isAbortError(err)) {
        loadingText.textContent = 'Error: ' + errorMessage(err);
      }
    });
    return;
  }
  scheduleActiveImageLoad(index);
}

bandwidthEstimator.onQualityChange(() => {
  if (bandwidthEstimator.qualityLevel === 'low') {
    cancelAutoVolumeLoads();
    cancelInactiveHostTransfers(currentLoadId);
    return;
  }
  if (header && shouldAutoloadFullVolume() && !fullVolumeLoaded) {
    maybeScheduleFullVolume(activeImageIdx);
  }
});

function scheduleNextImagePreload(currentIdx: number): void {
  if (viewerConfig.fullVolumePolicy === 'manual' || deferFullVolume || isVerySlowLink()) return;
  if (preloadTimer) {
    window.clearTimeout(preloadTimer);
    preloadTimer = null;
  }
  // Delay 800ms so the active image's render + GPU upload settle first,
  // and the user has time to start scrolling before we consume bandwidth.
  preloadTimer = window.setTimeout(() => {
    preloadTimer = null;
    if (viewerConfig.fullVolumePolicy === 'manual' || deferFullVolume || isVerySlowLink()) return;
    const nextIdx = currentIdx + 1;
    if (nextIdx >= images.length) return;
    const nextImg = images[nextIdx];
    if (!nextImg || nextImg.data || nextImg.loadPromise) return;
    // Warm the TCP/TLS connection so the actual download starts faster
    if (nextImg.route?.hostOnly || nextImg.state === 'loading') return;
    if (currentIdx !== activeImageIdx || compareMode || !images[currentIdx]?.data) return;
    const estimate =
      nextImg.header?.volumeBytes || nextImg.preParsedHeader?.volumeBytes || nextImg.route?.fileSize || 0;
    if (images[currentIdx].data!.buffer.byteLength + estimate > residentBudgetBytes) return;
    const nextUrl = nextImg.directUrl || nextImg.url;
    injectPreconnectHint(nextUrl);
    void warmupConnection(nextUrl);
    // Trigger background load (checks IndexedDB first, then remote)
    void ensureImageData(nextIdx, 'background').catch(() => {});
  }, 800);
}

async function ensureImageData(
  index: number,
  priority: VolumeLoadPriority = 'background',
  reason: VolumeLoadReason = 'auto',
): Promise<void> {
  const img = images[index];
  if (!img) return;
  if (!img.data && img.route?.hostOnly) {
    if (
      reason === 'auto' &&
      ((!img.preParsedHeader && !img.route.gzip && !/\.nii$/i.test(img.name)) ||
        priority !== 'active' ||
        index !== activeImageIdx ||
        !shouldAutoloadFullVolume())
    )
      return;
    return requestHostVolume(img, reason);
  }
  const loadKey = img.sourceVersion ? img.url + '|' + img.sourceVersion : img.url;
  await reprioritizeVolumeLoad(loadKey, priority);
  if (img.data) {
    img.lastAccess = Date.now();
    evictInactiveImageData([index, activeImageIdx]);
    if (index === activeImageIdx) scheduleNextImagePreload(index);
    return;
  }
  if (img.loadPromise) {
    await img.loadPromise;
    return;
  }
  img.state = 'loading';
  img.loadPromise = queueVolumeLoad(
    loadKey,
    async () => {
      const startedAt = performance.now();

      // ── Try IndexedDB volume cache first ────────────────────────────
      // If the image was previously evicted from memory (img.data = null) but
      // the full volume is still on disk, restore it instantly instead of
      // re-downloading from the remote server.  This is what makes repeated
      // clicking between images feel instant.
      try {
        // Guard against a wedged IndexedDB: open/get can hang indefinitely in a
        // sandboxed webview, and the volume download must never wait on the
        // cache (that hang looked exactly like a stuck fast-path load).
        const h = img.header;
        const bytes = h ? h.nx * h.ny * h.nz * (h.nt || 1) * (h.bytesPerVoxel || 4) : 0;
        const cached =
          bytes > 64 * 1024 * 1024
            ? null
            : await withTimeout(getVolumeCacheDB().get(loadKey), 3000, 'Volume cache read');
        if (
          cached &&
          cached.voxelData.byteLength ===
            cached.header.nx *
              cached.header.ny *
              cached.header.nz *
              (cached.header.nt || 1) *
              (cached.header.bytesPerVoxel || 4)
        ) {
          img.header = cached.header;
          img.data = makeTypedArrayFromBuffer(cached.voxelData, cached.datatype);
          img.min = cached.min;
          img.max = cached.max;
          img.slope = cached.slope;
          img.inter = cached.inter;
          img.state = 'ready';
          img.lastAccess = Date.now();
          perfMonitor.fullLoads.push(performance.now() - startedAt);
          publishPerfMonitor();
          if (images[activeImageIdx] === img) displayLoadedImage(img);
          evictInactiveImageData([index, activeImageIdx]);
          if (index === activeImageIdx) scheduleNextImagePreload(index);
          return;
        }
      } catch {
        // Cache read failed — fall through to remote download
      }

      let lastError: unknown = null;
      for (let attempt = 0; attempt < 2; attempt++) {
        try {
          const gz = !img.preParsedHeader && ((img.name && img.name.endsWith('.gz')) || img.url.endsWith('.gz'));
          const result = await loadVolumeViaWorker(
            loadKey,
            img.url,
            gz,
            (msg) => {
              if (
                msg.type === 'preview' &&
                !isLowResPreview &&
                images[activeImageIdx] === img &&
                !img.data &&
                !((deferFullVolume || msg.partialPreview) && img.preview?.axial.length)
              ) {
                // A host preview can already show meaningful anatomy at the user's
                // current position. A later streaming z=0 must not replace it.
                showPartialPreviewFromMessage(msg, { fetchMissingSlices: false });
              }
              if (
                msg.type === 'previewVolume' &&
                images[activeImageIdx] === img &&
                !img.data &&
                !(deferFullVolume && img.preview)
              ) {
                // Low-res preview arrived — render immediately so the user sees
                // something while the full-resolution download continues.
                img.header = msg.header;
                img.min = msg.globalMin;
                img.max = msg.globalMax;
                img.slope = msg.slope || 1;
                img.inter = msg.inter || 0;
                img.state = 'preview';
                img.lastAccess = Date.now();

                header = msg.header;
                computeViewFlips();
                globalMin = msg.globalMin;
                globalMax = msg.globalMax;
                dataSlope = msg.slope || 1;
                dataInter = msg.inter || 0;
                volumeData = msg.voxelData!;

                const h = msg.header;
                sliceIdx.axial = Math.floor(h.nz / 2);
                sliceIdx.coronal = Math.floor(h.ny / 2);
                sliceIdx.sagittal = Math.floor(h.nx / 2);

                updateFileInfo();
                updateSliderValues();
                const loadingEl = document.getElementById('loading');
                if (loadingEl) loadingEl.style.display = 'none';
                renderAllViews();
                setupInteraction();
                showLowResBadge(msg.factor || 4);
                updateImagePicker();
              }
              if (images[activeImageIdx] === img && msg.type === 'progress') {
                updateProgress(0.5 + (msg.value ?? 0) * 0.5, undefined, msg.stage ? `${msg.stage}...` : undefined);
              }
            },
            img.directUrl,
            img.preParsedHeader,
          );
          img.header = result.header;
          img.data = result.voxelData!;
          img.min = result.globalMin;
          img.max = result.globalMax;
          img.slope = result.slope || 1;
          img.inter = result.inter || 0;
          img.state = 'ready';
          img.lastAccess = Date.now();
          perfMonitor.fullLoads.push(performance.now() - startedAt);
          publishPerfMonitor();

          // ── Persist full volume to IndexedDB for instant restore later ──
          // Fire-and-forget: if IndexedDB is full or unavailable, just skip.
          // IndexedDB clones the full buffer synchronously on the UI thread.
          if (img.data && img.data.byteLength <= 64 * 1024 * 1024) {
            const volBuf =
              img.data.byteOffset === 0 && img.data.byteLength === img.data.buffer.byteLength
                ? img.data.buffer
                : img.data.buffer.slice(img.data.byteOffset, img.data.byteOffset + img.data.byteLength);
            getVolumeCacheDB()
              .put({
                key: loadKey,
                header: result.header,
                voxelData: volBuf instanceof ArrayBuffer ? volBuf : new Uint8Array(volBuf).slice().buffer,
                datatype: result.header.datatype,
                min: result.globalMin,
                max: result.globalMax,
                slope: result.slope || 1,
                inter: result.inter || 0,
              })
              .catch(() => {});
          }

          if (images[activeImageIdx] === img) displayLoadedImage(img);
          evictInactiveImageData([index, activeImageIdx]);
          if (index === activeImageIdx) scheduleNextImagePreload(index);
          return;
        } catch (err) {
          if (isAbortError(err)) throw err;
          lastError = err;
        }
      }
      perfMonitor.failures++;
      publishPerfMonitor();
      if (reason === 'user' && img.route && img.loadId) {
        img.loadPromise = undefined;
        return requestHostVolume(img, reason);
      }
      throw lastError;
    },
    priority,
    reason,
  )
    .catch((err) => {
      img.state = isAbortError(err) ? 'preview' : 'error';
      throw err;
    })
    .finally(() => {
      img.loadPromise = undefined;
    });
  await img.loadPromise;
}

function setCurrentSlice(axis: Axis, data: Float32Array, width: number, height: number, factor = 1) {
  currentSlices[axis] = { data, width, height, factor, index: sliceIdx[axis], time: timeIdx };
}

function getAxisGeometry(
  axis: Axis,
  hdr: NiiHeader = header!,
): { width: number; height: number; pixelW: number; pixelH: number; maxIndex: number } {
  if (axis === 'axial') {
    return { width: hdr.nx, height: hdr.ny, pixelW: hdr.nx * hdr.dx, pixelH: hdr.ny * hdr.dy, maxIndex: hdr.nz - 1 };
  }
  if (axis === 'coronal') {
    return { width: hdr.nx, height: hdr.nz, pixelW: hdr.nx * hdr.dx, pixelH: hdr.nz * hdr.dz, maxIndex: hdr.ny - 1 };
  }
  return { width: hdr.ny, height: hdr.nz, pixelW: hdr.ny * hdr.dy, pixelH: hdr.nz * hdr.dz, maxIndex: hdr.nx - 1 };
}

function getActiveDownsample(): number {
  const quality = bandwidthEstimator.qualityLevel;
  if (perfProfile.tier === 'low' || quality === 'low') return 4;
  if (perfProfile.tier === 'medium' || quality === 'medium') return 2;
  return 1;
}

const HOST_SLICE_TIMEOUT_MS = 12_000;
const HOST_SLICE_TRANSPORT = 2;

function hostSliceCacheKey(axis: Axis, index: number, factor: number, tIdx = timeIdx): string {
  return hostSliceKey({ entryId: hostSliceEntryId, axis, index, factor, timeIdx: tIdx });
}

function cancelHostSliceRequest(requestId: number): void {
  if (!requestId) return;
  vscode.postMessage({
    type: 'sliceCancel',
    requestId,
    entryId: hostSliceEntryId,
    webviewId: currentWebviewId,
  });
}

/**
 * Ask the extension host for one plane. In Remote-SSH the host reads it over
 * its own loopback proxy, which avoids depending on VS Code's port forward.
 *
 * Transport v2 keeps native 8/16-bit planes (raw) and lets the host gzip them
 * for the tunnel. A local cache answers the common scroll-back case without a
 * round trip at all.
 */
function requestSliceFromHost(
  axis: Axis,
  factor: number,
  index: number,
  signal: AbortSignal,
  timeIndex = timeIdx,
  warm = false,
): Promise<HostSliceFrame> {
  const key = hostSliceCacheKey(axis, index, factor, timeIndex);
  let cached = hostSliceCache.get(key);
  // Downsampled interactive requests can reuse a full-resolution plane that is
  // already resident (the preview seeds one, and the post-scroll upgrade caches
  // another). That is better than a round trip and costs no extra bandwidth.
  if (!cached && factor > 1) {
    for (const alternative of [1, 2, 4]) {
      if (alternative >= factor) continue;
      const value = hostSliceCache.get(hostSliceCacheKey(axis, index, alternative, timeIndex));
      if (value) {
        cached = value;
        break;
      }
    }
  }
  if (cached) {
    return Promise.resolve({
      type: 'slice',
      axis,
      index,
      factor: cached.factor,
      width: cached.width,
      height: cached.height,
      data: cached.data,
      fromCache: true,
      slow: cached.slow,
    });
  }

  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(makeAbortError());
      return;
    }
    // Promote a predicted plane instead of competing with it for the same
    // file read and SSH bandwidth. Its envelope already carries our key.
    const prediction = hostPrefetchInflight.get(key);
    if (prediction) {
      window.clearTimeout(prediction.timer);
      hostPrefetchInflight.delete(key);
    }
    const requestId = prediction?.requestId ?? ++hostSliceSeq;
    // A gzip coronal/sagittal plane without the host's seekable cache may need
    // a full-stream scan. Do not abandon it after the normal one-RTT budget.
    const timeoutMs = isGzip && axis !== 'axial' ? 120_000 : HOST_SLICE_TIMEOUT_MS;
    let cancelled = false;
    const settle = (fn: () => void) => {
      const pending = hostSlicePending.get(requestId);
      if (!pending) return;
      hostSlicePending.delete(requestId);
      pending.cleanup();
      fn();
    };
    const cancelRemote = () => {
      if (cancelled) return;
      cancelled = true;
      cancelHostSliceRequest(requestId);
    };
    const onAbort = () => {
      // Keep up to two cheap, almost-arrived planes per axis available
      // for reversal. Old canvases never receive their results.
      if (
        warm &&
        hostPrefetchInflight.size < 9 &&
        [...hostPrefetchInflight.values()].filter((v) => v.axis === axis && v.superseded).length < 2
      ) {
        trackHostPrefetch(key, requestId, axis, index, factor, timeIndex, true);
      } else cancelRemote();
      settle(() => {
        reject(makeAbortError());
      });
    };
    const timer = setTimeout(() => {
      cancelRemote();
      settle(() => {
        reject(new Error(`Host slice request timed out after ${timeoutMs / 1000}s`));
      });
    }, timeoutMs);
    const cleanup = () => {
      clearTimeout(timer);
      signal.removeEventListener('abort', onAbort);
    };
    hostSlicePending.set(requestId, {
      resolve,
      reject,
      timer,
      cleanup,
      axis,
      index,
      factor,
      timeIdx: timeIndex,
    });
    signal.addEventListener('abort', onAbort, { once: true });
    if (prediction) return;
    vscode.postMessage({
      type: 'sliceRequest',
      requestId,
      entryId: hostSliceEntryId,
      webviewId: currentWebviewId,
      axis,
      index,
      factor,
      timeIdx: timeIndex,
      transport: HOST_SLICE_TRANSPORT,
      supportsGzip: hostSliceGzipSupported,
      managedPrefetch: true,
      prefetch: false,
    });
  });
}

function trackHostPrefetch(
  key: string,
  requestId: number,
  axis: Axis,
  index: number,
  factor: number,
  time: number,
  superseded = false,
): void {
  const timer = window.setTimeout(
    () => {
      if (hostPrefetchInflight.get(key)?.requestId !== requestId) return;
      hostPrefetchInflight.delete(key);
      cancelHostSliceRequest(requestId);
    },
    superseded ? 1000 : HOST_SLICE_TIMEOUT_MS,
  );
  hostPrefetchInflight.set(key, { requestId, axis, index, factor, timeIdx: time, timer, superseded });
}

function sendHostSlicePrefetch(axis: Axis, index: number, factor: number, time = timeIdx): void {
  if (!hostSliceMode || !hostSliceEntryId) return;
  const key = hostSliceCacheKey(axis, index, factor, time);
  if (hostSliceCache.has(key) || hostPrefetchInflight.has(key) || hostPrefetchInflight.size >= 9) return;
  const requestId = ++hostSliceSeq;
  trackHostPrefetch(key, requestId, axis, index, factor, time);
  vscode.postMessage({
    type: 'sliceRequest',
    requestId,
    entryId: hostSliceEntryId,
    webviewId: currentWebviewId,
    axis,
    index,
    factor,
    timeIdx: time,
    transport: HOST_SLICE_TRANSPORT,
    supportsGzip: hostSliceGzipSupported,
    managedPrefetch: true,
    prefetch: true,
  });
}

/** On-demand volumes have no bulk transfer to fill the first wheel step.
 * Prime immediate neighbours once after the first complete, seekable grid.
 * Bound the decoded footprint across all views and timepoints together. */
function primeHostNeighbours(): void {
  if (
    !header ||
    timeIdx !== 0 ||
    interactiveAxes.size ||
    !hostSliceMode ||
    shouldAutoloadFullVolume() ||
    isVerySlowLink()
  )
    return;
  let budget = 2 * 1024 * 1024;
  const axes = ['axial', 'coronal', 'sagittal'] as const;
  for (const step of [1, -1, 0]) {
    if (step === 0 && (header.nt || 1) < 2) break;
    for (const axis of axes) {
      const { width, height, maxIndex } = getAxisGeometry(axis);
      const bytes = width * height * 4;
      const index = sliceIdx[axis] + step;
      if (index < 0 || index > maxIndex || bytes > budget) continue;
      hostPrefetchLastIndex[axis] = sliceIdx[axis];
      lastPlaneTime[axis] = timeIdx;
      sendHostSlicePrefetch(axis, index, 1, step === 0 ? 1 : timeIdx);
      budget -= bytes;
    }
  }
}

/** Slide a bounded window ahead of the INPUT, including cache hits. Waiting
 * for a reply plus a timer meant a fast wheel could outrun every prefetch. */
function scheduleHostSlicePrefetch(axis: Axis, index: number, temporal: boolean): void {
  if (!hostSliceMode || !header || hostSliceSlow[axis] || (isGzip && !hostSliceSlowKnown[axis])) return;
  const previous = temporal ? lastPlaneTime[axis] : hostPrefetchLastIndex[axis];
  const position = temporal ? timeIdx : index;
  const direction =
    previous === undefined || previous === position ? (hostPrefetchDirection[axis] ?? 1) : position > previous ? 1 : -1;
  hostPrefetchLastIndex[axis] = index;
  lastPlaneTime[axis] = timeIdx;
  hostPrefetchDirection[axis] = direction;
  const geometry = getAxisGeometry(axis);
  const limit = temporal ? (header.nt || 1) - 1 : geometry.maxIndex;
  const bytes = geometry.width * geometry.height * 4;
  // Allow ~100 ms of spatial lookahead at 60 Hz. The three timepoint
  // views share the same overall budget, including on a fast slider drag.
  const budget = temporal ? 1024 * 1024 : 3 * 1024 * 1024;
  const depth = Math.min(
    temporal ? 3 : 6,
    Math.floor(budget / bytes),
    bandwidthEstimator.qualityLevel === 'low' ? 1 : 6,
  );
  const jump = previous !== undefined && Math.abs(position - previous) > 2;
  // A promoted entry was already removed by requestSliceFromHost.
  for (const [key, pending] of hostPrefetchInflight) {
    if (pending.axis !== axis || pending.superseded) continue;
    const sameTrack = temporal ? pending.index === index : pending.timeIdx === timeIdx;
    const delta = ((temporal ? pending.timeIdx : pending.index) - position) * direction;
    if (!jump && sameTrack && delta > 0 && delta <= depth) continue;
    window.clearTimeout(pending.timer);
    hostPrefetchInflight.delete(key);
    cancelHostSliceRequest(pending.requestId);
  }
  if (jump || depth < 1) return;
  const key = (n: number) => hostSliceCacheKey(axis, temporal ? index : n, 1, temporal ? n : timeIdx);
  const targets = planHostPrefetch({
    index: position,
    direction,
    maxIndex: limit,
    maxCount: depth,
    maxDistance: depth,
    planeBytes: bytes,
    byteBudget: budget,
    isCached: (n) => hostSliceCache.has(key(n)),
    isInflight: (n) => hostPrefetchInflight.has(key(n)),
  });
  for (const n of targets) sendHostSlicePrefetch(axis, temporal ? index : n, 1, temporal ? n : timeIdx);
}

async function handleSliceResponse(msg: {
  requestId?: number;
  entryId?: string;
  axis?: Axis;
  index?: number;
  factor?: number;
  timeIdx?: number;
  width?: number;
  height?: number;
  data?: ArrayBuffer | ArrayBufferView | number[];
  error?: string;
  prefetch?: boolean;
  gzip?: boolean;
  sliceFormat?: 'raw' | 'f32';
  dtype?: number;
  slope?: number;
  inter?: number;
  wireBytes?: number;
  slow?: boolean;
}): Promise<void> {
  const requestId = Number(msg.requestId) || 0;
  let pending = hostSlicePending.get(requestId);
  const responseEntry = String(msg.entryId || hostSliceEntryId);
  const axis: Axis = msg.axis === 'coronal' || msg.axis === 'sagittal' ? msg.axis : 'axial';
  const index = Math.max(0, Number(msg.index) || 0);
  const factor = Math.max(1, Number(msg.factor) || 1);
  const responseTimeIdx = Math.max(0, Number(msg.timeIdx) || 0);
  const responseKey = hostSliceKey({
    entryId: responseEntry,
    axis,
    index,
    factor,
    timeIdx: responseTimeIdx,
  });

  const dropPrefetch = () => {
    const entry = hostPrefetchInflight.get(responseKey);
    if (!entry || entry.requestId !== requestId) return;
    window.clearTimeout(entry.timer);
    hostPrefetchInflight.delete(responseKey);
  };

  if (msg.error) {
    if (pending) {
      hostSlicePending.delete(requestId);
      pending.cleanup();
      pending.reject(new Error(msg.error));
    }
    dropPrefetch();
    return;
  }

  let payload: HostSlicePayload;
  try {
    payload = await decodeHostSliceMessage(msg);
    // A prefetch may have become foreground while decompressing.
    pending = hostSlicePending.get(requestId);
  } catch (err) {
    pending = hostSlicePending.get(requestId);
    if (pending) {
      hostSlicePending.delete(requestId);
      pending.cleanup();
      pending.reject(err);
    }
    dropPrefetch();
    return;
  }

  if (
    pending &&
    (pending.axis !== axis ||
      pending.index !== index ||
      pending.factor !== factor ||
      pending.timeIdx !== responseTimeIdx)
  ) {
    hostSlicePending.delete(requestId);
    pending.cleanup();
    pending.reject(new Error('host slice response does not match its request'));
    dropPrefetch();
    return;
  }

  // A late plane for a superseded image must not enter the new image's cache.
  if (responseEntry === hostSliceEntryId) {
    hostSliceCache.set(responseKey, {
      data: payload.data,
      width: payload.width,
      height: payload.height,
      factor: payload.factor,
      slow: !!msg.slow,
    });
  }
  dropPrefetch();

  if (!pending) {
    // Prefetch replies (or a target whose caller already timed out) are useful
    // in the cache above but have nobody to resolve.
    return;
  }
  hostSlicePending.delete(requestId);
  pending.cleanup();
  pending.resolve({
    type: 'slice',
    axis,
    index,
    factor: payload.factor,
    width: payload.width,
    height: payload.height,
    data: payload.data,
    wireBytes: Number(msg.wireBytes) || payload.data.byteLength,
    slow: !!msg.slow,
  });
}

function resetHostSlicePending(): void {
  // Abandoned, not failed: a new image or load path superseded them. The host
  // must be told as well, or it keeps extracting a plane nobody will render.
  for (const [requestId, pending] of hostSlicePending) {
    pending.cleanup();
    cancelHostSliceRequest(requestId);
    pending.reject(makeAbortError());
  }
  hostSlicePending.clear();
}

/** Drop every client-side relay artefact when a new image/transport starts. */
function resetHostSliceState(): void {
  navigationCache.clear();
  for (const controller of sliceAbortControllers.values()) controller.abort();
  sliceAbortControllers.clear();
  interactiveAxes.clear();
  for (const axis of ['axial', 'coronal', 'sagittal'] as const) {
    window.clearTimeout(sliceQualityTimers[axis]);
    delete sliceQualityTimers[axis];
  }
  for (const [key, entry] of hostPrefetchInflight) {
    window.clearTimeout(entry.timer);
    cancelHostSliceRequest(entry.requestId);
    hostPrefetchInflight.delete(key);
  }
  hostSliceCache.clear();
  for (const axis of ['axial', 'coronal', 'sagittal'] as Axis[]) {
    delete hostPrefetchLastIndex[axis];
    delete lastPlaneTime[axis];
    delete missStartedAt[axis];
    delete hostPrefetchDirection[axis];
    delete hostSliceSlow[axis];
    delete hostSliceSlowKnown[axis];
  }
  resetHostSlicePending();
}

/**
 * Seed the relay cache with the planes the first preview already paid for, so
 * the first wheel tick around the initial slice is a local hit.
 */
function seedHostSliceCacheFromPreview(msg: PreviewData, opts?: { axialOnly?: boolean }): void {
  if (!hostSliceMode || !hostSliceEntryId || !msg.header || !msg.sliceIdx) return;
  const hdr = msg.header;
  // Progressive orthogonal frames fill coronal/sagittal rows only up to the
  // scanned z, so those planes are partial until the scan finishes. Seeding one
  // would make a later exact-index request return an incomplete image. The
  // axial plane is always complete; only it is safe to seed from progress.
  const planes: Array<{ axis: Axis; data: Float32Array; width: number; height: number }> = [
    { axis: 'axial', data: toFloat32Array(msg.axialSlice, 'axial', msg), width: hdr.nx, height: hdr.ny },
  ];
  if (!opts?.axialOnly) {
    planes.push(
      { axis: 'coronal', data: toFloat32Array(msg.coronalSlice, 'coronal', msg), width: hdr.nx, height: hdr.nz },
      { axis: 'sagittal', data: toFloat32Array(msg.sagittalSlice, 'sagittal', msg), width: hdr.ny, height: hdr.nz },
    );
  }
  for (const plane of planes) {
    if (!plane.data.length || plane.data.length !== plane.width * plane.height) continue;
    if (!sliceHasSignal(plane.data)) continue;
    const index = Number(msg.sliceIdx[plane.axis]);
    if (!Number.isFinite(index)) continue;
    // Previews are always extracted for the first timepoint. Do not key them
    // under a timepoint the user may have selected while the scan was running.
    hostSliceCache.set(hostSliceCacheKey(plane.axis, index, 1, 0), {
      data: plane.data,
      width: plane.width,
      height: plane.height,
      factor: 1,
    });
  }
}

async function requestSliceFrame(axis: Axis, factor = 1, warm = false): Promise<boolean> {
  if (!header) return false;
  const source = currentLoadId;
  // Abort any previous slice request for this axis
  const prevController = sliceAbortControllers.get(axis);
  if (prevController) prevController.abort();
  const controller = new AbortController();
  sliceAbortControllers.set(axis, controller);
  const signal = controller.signal;

  const geometry = getAxisGeometry(axis);
  const requestedIndex = sliceIdx[axis];
  const requestedTimeIdx = timeIdx;
  const requestStartedAt = performance.now();
  try {
    const response = hostSliceMode
      ? await requestSliceFromHost(axis, factor, requestedIndex, signal, requestedTimeIdx, warm)
      : await (
          await getSlicePool()
        ).dispatch<{
          type: 'slice';
          axis: Axis;
          index: number;
          factor: number;
          width: number;
          height: number;
          data: Float32Array;
          wireBytes?: number;
          slow?: boolean;
        }>({
          type: 'fetchSlice',
          url: fileUrl,
          directUrl: directUrl,
          axis,
          index: requestedIndex,
          factor,
          prefetch: slicePrefetchCount(),
          maxIndex: geometry.maxIndex,
          timeIdx: requestedTimeIdx,
          signal,
        });
    if (
      signal.aborted ||
      source !== currentLoadId ||
      requestedTimeIdx !== timeIdx ||
      volumeData ||
      response.index !== sliceIdx[axis]
    )
      return false;
    if (!response.data?.length || response.data.length !== response.width * response.height)
      throw new Error('Invalid slice dimensions');
    sliceDiag(
      `frame-ok:${axis}`,
      `[slice] ${axis} idx=${response.index}/${geometry.maxIndex} factor=${response.factor || factor} ${response.width}x${response.height} bytes=${response.data?.length || 0}`,
      3,
    );
    setCurrentSlice(
      axis,
      response.data,
      response.width || geometry.width,
      response.height || geometry.height,
      response.factor,
    );
    if (hostSliceMode) {
      // Host-relayed planes bypass the slice worker, so this is the only place
      // that can teach the bandwidth estimator how fast the relay really is.
      // Cache hits are excluded: they say nothing about the tunnel.
      const fromCache = 'fromCache' in response && !!response.fromCache;
      if (!fromCache) {
        const bytes =
          response.wireBytes ?? (response.width || geometry.width) * (response.height || geometry.height) * 4;
        // A whole-stream gzip scan measures disk/CPU time, not link quality.
        // Tiny, compressible planes primarily measure latency. Treating their
        // transfer rate as bandwidth cancels healthy background downloads.
        if (!response.slow && bytes >= 64 * 1024)
          bandwidthEstimator.addSample(bytes, Math.max(1, performance.now() - requestStartedAt));
        hostSliceSlow[axis] = !!response.slow;
        hostSliceSlowKnown[axis] = true;
      }
    }
    return true;
  } catch (err) {
    if (signal.aborted || isAbortError(err)) return false;
    sliceDiag(
      `frame-fail:${axis}`,
      `[slice] ${axis} idx=${requestedIndex} factor=${factor} -> ${errorMessage(err)}`,
      4,
    );
    throw err;
  } finally {
    if (sliceAbortControllers.get(axis) === controller) sliceAbortControllers.delete(axis);
  }
}

// Consecutive per-axis failures, used to report a broken slice endpoint once
// instead of on every wheel tick.
const sliceFailureCounts: Record<Axis, number> = { axial: 0, coronal: 0, sagittal: 0 };

/**
 * Bounded slice-mode trace. The host mirrors every 'webviewLog' line into its
 * output channel and a diagnostics file, which is the only way to see what a
 * Remote-SSH webview did after the fact (its DevTools console is not on disk).
 */
const sliceDiagCounts: Record<string, number> = {};
function sliceDiag(key: string, line: string, max = 4): void {
  const count = (sliceDiagCounts[key] || 0) + 1;
  sliceDiagCounts[key] = count;
  if (count > max) return;
  vscode.postMessage({ type: 'webviewLog', line });
}

function reportSliceFailure(axis: Axis, error: unknown): void {
  const count = ++sliceFailureCounts[axis];
  if (count === 1 || count === 5 || count % 25 === 0) {
    vscode.postMessage({
      type: 'webviewLog',
      line: `[slice] ${axis} fetch failed (${count}x): ${errorMessage(error)}`,
    });
  }
  if (count === 5) showToast('Slice fetch failed — see the NiftiSpy output for details');
}

// Electron may clamp timers in a visible but unfocused window to 1 s.
// Race the timer against the display clock. A replacement timer or a
// source change invalidates the previous callback, including on reversal.
function scheduleExactSlice(axis: Axis, delay: number, draw: () => void): void {
  const deadline = performance.now() + delay;
  const finish = () => {
    if (sliceQualityTimers[axis] !== timer) return;
    window.clearTimeout(timer);
    delete sliceQualityTimers[axis];
    draw();
  };
  const check = () => {
    if (sliceQualityTimers[axis] !== timer) return;
    if (performance.now() >= deadline) finish();
    else requestAnimationFrame(check);
  };
  const timer = window.setTimeout(finish, delay);
  sliceQualityTimers[axis] = timer;
  requestAnimationFrame(check);
}

async function refreshSlices(axes: Axis[], interactive = false, temporal = false) {
  if (!header || volumeHasTimepoint(timeIdx)) return;
  const factor = interactive ? getActiveDownsample() : 1;
  const loadId = currentLoadId;
  const t = timeIdx;
  const started = performance.now();
  await Promise.all(
    axes.map(async (axis) => {
      const idx = sliceIdx[axis];
      interactiveAxes.add(axis);
      window.clearTimeout(sliceQualityTimers[axis]);
      delete sliceQualityTimers[axis];
      const current = () => currentLoadId === loadId && t === timeIdx && idx === sliceIdx[axis] && !volumeData;
      updateSliceInfo(axis);
      if (crosshairVisible) updateCoordInfoFromCenter();
      const draw = async (quality: number, warm = false) => {
        if (!current()) return false;
        try {
          if (!(await requestSliceFrame(axis, quality, warm)) || !current()) return false;
          sliceFailureCounts[axis] = 0;
          updateSingleView(axis);
          return true;
        } catch (err) {
          if (current() && !isAbortError(err)) reportSliceFailure(axis, err);
          return false;
        }
      };
      if (interactive && hostSliceMode) {
        const cached = hostSliceCache.get(hostSliceCacheKey(axis, idx, 1, t));
        if (cached) {
          sliceAbortControllers.get(axis)?.abort();
          delete missStartedAt[axis];
          setCurrentSlice(axis, cached.data, cached.width, cached.height, 1);
          scheduleSingleViewRender(axis);
          scheduleHostSlicePrefetch(axis, idx, temporal);
          return;
        }
        const img = images[activeImageIdx];
        const nav = img?.navigation ?? img?.scanningGrid;
        const preview = () => {
          if (!current() || !nav) return;
          const shown = currentSlices[axis];
          if (shown?.index === idx && shown.time === t && shown.factor === 1) return;
          const frame = navigationSlice(nav, axis, idx, t);
          if (frame) {
            currentSlices[axis] = frame;
            scheduleSingleViewRender(axis);
          }
        };
        // Whole-stream reads are the exception: coalesce them until idle.
        const slow = isGzip && axis !== 'axial' && (!hostSliceSlowKnown[axis] || hostSliceSlow[axis]);
        if (slow && nav && (nav.time ?? 0) === t) {
          sliceAbortControllers.get(axis)?.abort();
          preview();
          scheduleExactSlice(axis, 75, () => void draw(1));
          return;
        }
        // Race the exact request against a short visual grace period. On
        // a fast link no lower-resolution frame ever reaches the canvas.
        const elapsed = performance.now() - (missStartedAt[axis] ??= started);
        if (nav) {
          const grace = hostPrefetchInflight.has(hostSliceCacheKey(axis, idx, 1, t)) ? 65 : 45;
          if (elapsed >= grace) preview();
          else scheduleExactSlice(axis, grace - elapsed, preview);
        }
        const dims = getAxisGeometry(axis);
        const result = draw(1, !slow && dims.width * dims.height * 4 <= 1024 * 1024);
        if (!slow) scheduleHostSlicePrefetch(axis, idx, temporal);
        if (await result) {
          delete missStartedAt[axis];
          window.clearTimeout(sliceQualityTimers[axis]);
          delete sliceQualityTimers[axis];
        }
        return;
      }
      // Only the winning coarse response owns a follow-up. A cancelled request
      // must not re-arm a timer that cancels the new full-quality request.
      if ((await draw(factor)) && factor > 1 && current()) {
        scheduleExactSlice(axis, 120, () => void draw(1));
      }
    }),
  );
  if (loadId === currentLoadId) {
    perfMonitor.renderTimes.push(performance.now() - started);
    if (perfMonitor.renderTimes.length > 100) perfMonitor.renderTimes.shift();
    publishPerfMonitor();
  }
}

function extractSlice(axis: Axis, idx: number): Float32Array {
  if (!header || !volumeData) return new Float32Array(0);
  return sliceRenderCache.read(volumeData, header, axis, idx, timeIdx, dataSlope, dataInter);
}

function getOrCreateRenderer(axis: Axis, restore = true): WebGLRenderer | null {
  if (viewerConfig.renderBackend !== 'webgl' || !perfProfile.gpuAvailable) return null;
  const existing = sliceGL;
  if (existing?.isReady()) return existing;
  // Replace a dead renderer (e.g. after webglcontextlost destroyed it).
  const renderer = new WebGLRenderer({
    getDataRange: () => ({ min: globalMin, max: globalMax }),
    colormaps: COLORMAPS,
  });
  if (!renderer.init(canvases[axis])) return null;
  sliceGL = renderer;
  // A fresh renderer has an empty 3D texture; re-upload in the background so
  // the zero-CPU uniform-only slice path comes back after context loss.
  if (restore && volumeData && header && renderBackend === 'webgl3d') {
    const source = volumeData;
    queueMicrotask(() => {
      if (source === volumeData && sliceGL === renderer && !renderer.isVolume3DReady()) tryUploadVolume3D();
    });
  }
  return renderer;
}

async function getOrCreateWebGPURenderer(axis: Axis): Promise<WebGPURenderer | null> {
  if (!webgpuChecked) {
    webgpuAvailable = await WebGPURenderer.isAvailable();
    webgpuChecked = true;
  }
  if (!webgpuAvailable) return null;

  const existing = webgpuRenderers[axis];
  if (existing?.isReady()) return existing;

  const renderer = new WebGPURenderer();
  const ok = await renderer.init(canvases[axis]);
  if (!ok) return null;
  webgpuRenderers[axis] = renderer;
  // A fresh renderer has an empty 3D texture (init is async and usually
  // completes long after tryUploadVolume3D ran); re-upload in the background
  // so the WebGPU slice path actually becomes active.
  if (volumeData && header && renderBackend === 'webgpu') queueMicrotask(tryUploadVolume3D);
  return renderer;
}

function initVolumeRaycaster(): boolean {
  if (volumeRaycaster) return volumeRaycaster.isReady();
  const axialCanvas = canvases.axial;
  if (!axialCanvas) return false;
  volumeRaycaster = new VolumeRaycaster();
  return volumeRaycaster.init(axialCanvas);
}

function renderVolume3D(): void {
  if (!volumeRaycaster || !volumeRaycaster.isReady() || !header) return;

  const canvas = canvases.axial;
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const container = canvas.parentElement!;
  if (!container.clientWidth || !container.clientHeight) return;
  fitCanvas(canvas, container.clientWidth, container.clientHeight, dpr);

  const aspect = canvas.width / canvas.height;
  const fov = Math.PI / 4;
  const near = 0.1;
  const far = 10.0;
  const f = 1.0 / Math.tan(fov / 2);

  const projMatrix = new Float32Array(16);
  projMatrix[0] = f / aspect;
  projMatrix[5] = f;
  projMatrix[10] = (far + near) / (near - far);
  projMatrix[11] = -1;
  projMatrix[14] = (2 * far * near) / (near - far);

  // Build view matrix: translate back, then apply arcball rotation
  const viewMatrix = new Float32Array(16);
  // Start with rotation
  for (let i = 0; i < 16; i++) viewMatrix[i] = volumeRotationMatrix[i];
  // Apply translation in column 3
  viewMatrix[12] = 0;
  viewMatrix[13] = 0;
  viewMatrix[14] = -3.0 / volumeZoom;
  viewMatrix[15] = 1;

  volumeRaycaster.render(viewMatrix, projMatrix, windowLevel, windowWidth || 1, globalMin, globalMax - globalMin || 1);
}

function setupVolumeInteraction(): void {
  const canvas = canvases.axial;
  if (!canvas) return;

  canvas.addEventListener('mousedown', (e: MouseEvent) => {
    if (renderMode !== 'volume') return;
    isDraggingVolume = true;
    lastVolumeMouseX = e.clientX;
    lastVolumeMouseY = e.clientY;
  });

  window.addEventListener('mousemove', (e: MouseEvent) => {
    if (!isDraggingVolume) return;
    const dx = e.clientX - lastVolumeMouseX;
    const dy = e.clientY - lastVolumeMouseY;
    lastVolumeMouseX = e.clientX;
    lastVolumeMouseY = e.clientY;

    // Arcball rotation: map mouse coords to NDC
    const rect = canvas!.getBoundingClientRect();
    const prevX = (2 * (e.clientX - dx - rect.left)) / rect.width - 1;
    const prevY = 1 - (2 * (e.clientY - dy - rect.top)) / rect.height;
    const currX = (2 * (e.clientX - rect.left)) / rect.width - 1;
    const currY = 1 - (2 * (e.clientY - rect.top)) / rect.height;

    const deltaRot = VolumeRaycaster.arcballRotation(prevX, prevY, currX, currY);
    volumeRotationMatrix = multiply4x4(deltaRot as Float32Array, volumeRotationMatrix as Float32Array) as Float32Array;
    renderVolume3D();
  });

  window.addEventListener('mouseup', () => {
    isDraggingVolume = false;
  });

  canvas.addEventListener(
    'wheel',
    (e: WheelEvent) => {
      if (renderMode !== 'volume') return;
      e.preventDefault();
      volumeZoom *= e.deltaY > 0 ? 0.9 : 1.1;
      volumeZoom = Math.max(0.1, Math.min(10, volumeZoom));
      renderVolume3D();
    },
    { passive: false },
  );
}

function multiply4x4(a: Float32Array | ArrayLike<number>, b: Float32Array | ArrayLike<number>): Float32Array {
  const out = new Float32Array(16);
  const aa = a as ArrayLike<number>,
    bb = b as ArrayLike<number>;
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      out[i * 4 + j] = 0;
      for (let k = 0; k < 4; k++) {
        out[i * 4 + j] += aa[i * 4 + k] * bb[k * 4 + j];
      }
    }
  }
  return out;
}

// GPU-only slice rendering — skips CPU extractSlice entirely.
// Only used when WebGL3D/WebGPU texture is uploaded and ready.
function paintSlice3D(axis: string, w: number, h: number, pixelW: number, pixelH: number) {
  fpsCounter.recordFrame();
  if (!header) return;

  const canvas = canvases[axis as keyof typeof canvases];
  if (!canvas) return;

  const vs = viewState[axis as keyof typeof viewState] as { zoom: number; panX: number; panY: number };
  const zoom = vs.zoom;
  const panX = vs.panX;
  const panY = vs.panY;

  const dpr = window.devicePixelRatio || 1;
  const container = canvas.parentElement!;
  const dw = container.clientWidth;
  const dh = container.clientHeight;
  if (dw === 0 || dh === 0) return;

  const ar = pixelW / pixelH;
  let cw: number, ch: number;
  if (dw / dh > ar) {
    ch = dh;
    cw = Math.floor(dh * ar);
  } else {
    cw = dw;
    ch = Math.floor(dw / ar);
  }

  cw = Math.floor(cw * zoom);
  ch = Math.floor(ch * zoom);

  fitCanvas(canvas, dw, dh, dpr);
  const dst = { x: ((dw - cw) / 2 + panX) * dpr, y: ((dh - ch) / 2 + panY) * dpr, w: cw * dpr, h: ch * dpr };
  const renderer = getOrCreateRenderer(axis as Axis);
  const flips = viewFlips[axis] || { flipX: false, flipY: false };
  const axisIdx = axis === 'axial' ? 0 : axis === 'coronal' ? 1 : 2;

  const webgpuRenderer = webgpuRenderers[axis as Axis];
  if (
    renderBackend === 'webgpu' &&
    webgpuRenderer &&
    webgpuRenderer.isReady() &&
    webgpuRenderer.renderSlice3D(
      axisIdx,
      sliceIdx[axis as Axis],
      header.nx,
      header.ny,
      header.nz,
      windowLevel,
      windowWidth || 1,
      colormap,
      flips.flipX,
      flips.flipY,
      dataSlope,
      dataInter,
      globalMin,
      globalMax - globalMin || 1,
    )
  ) {
    updateDirectionLabels(axis);
    updateCrosshair(axis, w, h, zoom, panX, panY, cw, ch);
    updateScaleBar(axis, pixelW, pixelH, zoom, cw);
    updateMinimap(axis, w, h, zoom, panX, panY, cw, ch);
    return;
  }

  if (
    renderer &&
    renderer.renderSlice3D(
      canvas,
      axisIdx,
      sliceIdx[axis as Axis],
      header.nx,
      header.ny,
      header.nz,
      windowLevel - windowWidth * 0.5,
      windowWidth || 1,
      colormap,
      flips.flipX,
      flips.flipY,
      dataSlope,
      dataInter,
      dst,
    )
  ) {
    updateDirectionLabels(axis);
    updateCrosshair(axis, w, h, zoom, panX, panY, cw, ch);
    updateScaleBar(axis, pixelW, pixelH, zoom, cw);
    updateMinimap(axis, w, h, zoom, panX, panY, cw, ch);
    return;
  }

  // Should not reach here if volume3D is ready, but fallback gracefully
  paintSlice(
    axis,
    extractSlice(axis as 'axial' | 'coronal' | 'sagittal', sliceIdx[axis as Axis]),
    w,
    h,
    pixelW,
    pixelH,
  );
}

function paintSlice(axis: string, data: Float32Array, w: number, h: number, pixelW: number, pixelH: number) {
  fpsCounter.recordFrame();

  if (renderMode === 'volume' && axis === 'axial' && volumeRaycaster?.isReady()) {
    renderVolume3D();
    return;
  }

  const canvas = canvases[axis as keyof typeof canvases];
  if (!canvas || !data || data.length === 0) return;

  const vs = viewState[axis as keyof typeof viewState] as { zoom: number; panX: number; panY: number };
  const zoom = vs.zoom;
  const panX = vs.panX;
  const panY = vs.panY;

  const dpr = window.devicePixelRatio || 1;
  const container = canvas.parentElement!;
  const dw = container.clientWidth;
  const dh = container.clientHeight;
  if (dw === 0 || dh === 0) return;

  const ar = pixelW / pixelH;
  let cw: number, ch: number;
  if (dw / dh > ar) {
    ch = dh;
    cw = Math.floor(dh * ar);
  } else {
    cw = dw;
    ch = Math.floor(dw / ar);
  }

  cw = Math.floor(cw * zoom);
  ch = Math.floor(ch * zoom);

  fitCanvas(canvas, dw, dh, dpr);
  const dst = { x: ((dw - cw) / 2 + panX) * dpr, y: ((dh - ch) / 2 + panY) * dpr, w: cw * dpr, h: ch * dpr };
  const frame = !volumeData ? currentSlices[axis as Axis] : null;
  const scannedRows = frame?.data === data ? frame.scannedRows : undefined;
  const renderer = scannedRows ? null : getOrCreateRenderer(axis as Axis);
  const flips = viewFlips[axis] || { flipX: false, flipY: false };

  if (renderBackend === 'webgpu' && !webgpuChecked) {
    getOrCreateWebGPURenderer(axis as Axis).then(() => {});
  }

  // Try 3D texture paths (WebGPU or WebGL2) when volume is uploaded
  if (
    timeIdx === 0 &&
    volumeData &&
    renderBackend !== 'canvas2d' &&
    renderBackend !== 'webgl2d' &&
    renderer &&
    renderer.isVolume3DReady() &&
    header
  ) {
    const axisIdx = axis === 'axial' ? 0 : axis === 'coronal' ? 1 : 2;

    const webgpuRenderer = webgpuRenderers[axis as Axis];
    if (
      renderBackend === 'webgpu' &&
      webgpuRenderer &&
      webgpuRenderer.isReady() &&
      webgpuRenderer.renderSlice3D(
        axisIdx,
        sliceIdx[axis as Axis],
        header.nx,
        header.ny,
        header.nz,
        windowLevel,
        windowWidth || 1,
        colormap,
        flips.flipX,
        flips.flipY,
        dataSlope,
        dataInter,
        globalMin,
        globalMax - globalMin || 1,
      )
    ) {
      updateDirectionLabels(axis);
      updateCrosshair(axis, w, h, zoom, panX, panY, cw, ch);
      updateScaleBar(axis, pixelW, pixelH, zoom, cw);
      updateMinimap(axis, w, h, zoom, panX, panY, cw, ch);
      return;
    }

    if (
      renderer.renderSlice3D(
        canvas,
        axisIdx,
        sliceIdx[axis as Axis],
        header.nx,
        header.ny,
        header.nz,
        windowLevel - windowWidth * 0.5,
        windowWidth || 1,
        colormap,
        flips.flipX,
        flips.flipY,
        dataSlope,
        dataInter,
        dst,
      )
    ) {
      updateDirectionLabels(axis);
      updateCrosshair(axis, w, h, zoom, panX, panY, cw, ch);
      updateScaleBar(axis, pixelW, pixelH, zoom, cw);
      updateMinimap(axis, w, h, zoom, panX, panY, cw, ch);
      return;
    }
  }

  // Fallback to 2D rendering when volume3D is not ready (still loading) or 3D path failed
  // renderSlice() handles zoom/pan via canvas transform, so no zoom/pan restriction needed
  if (
    renderBackend !== 'canvas2d' &&
    renderer &&
    data &&
    data.length > 0 &&
    renderer.renderSlice(
      canvas,
      data,
      w,
      h,
      windowLevel - windowWidth * 0.5,
      windowWidth || 1,
      colormap,
      flips.flipX,
      flips.flipY,
      dst,
    )
  ) {
    updateDirectionLabels(axis);
    updateCrosshair(axis, w, h, zoom, panX, panY, cw, ch);
    updateScaleBar(axis, pixelW, pixelH, zoom, cw);
    updateMinimap(axis, w, h, zoom, panX, panY, cw, ch);
    return;
  }

  const ctx = canvas.getContext('2d')!;
  ctx.imageSmoothingEnabled = false;
  const raster = slicePainter.draw(
    axis,
    data,
    w,
    h,
    colormap,
    windowLevel - windowWidth * 0.5,
    windowWidth,
    globalMin,
    globalMax,
  );
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const imgLeft = (dw - cw) / 2 + panX;
  const imgTop = (dh - ch) / 2 + panY;
  const finalScaleX = flips.flipX ? (-cw * dpr) / w : (cw * dpr) / w;
  const finalScaleY = flips.flipY ? (ch * dpr) / h : (-ch * dpr) / h;
  const finalOffsetX = flips.flipX ? (imgLeft + cw) * dpr : imgLeft * dpr;
  const finalOffsetY = flips.flipY ? imgTop * dpr : (imgTop + ch) * dpr;

  ctx.save();
  ctx.translate(finalOffsetX, finalOffsetY);
  ctx.scale(finalScaleX, finalScaleY);
  ctx.drawImage(raster, 0, 0);
  if (scannedRows) {
    // Mask unvisited rows in storage coordinates so mirroring, zoom and
    // palette changes cannot make unknown values look like measured tissue.
    ctx.fillStyle = '#252932';
    ctx.fillRect(0, scannedRows, w, h - scannedRows);
  }
  ctx.restore();

  updateDirectionLabels(axis);
  updateCrosshair(axis, w, h, zoom, panX, panY, cw, ch);
  updateScaleBar(axis, pixelW, pixelH, zoom, cw);
  updateMinimap(axis, w, h, zoom, panX, panY, cw, ch, data);
}

// ITK-Snap style: Get dominant anatomical axis and direction from a srow vector
// Returns { axis: 0(R/L), 1(A/P), 2(S/I), dir: 1(+), -1(-) }
function computeViewFlips() {
  if (!header) return;
  const flips = computeFlipsForHeader(header);
  viewFlips.axial = flips.axial;
  viewFlips.coronal = flips.coronal;
  viewFlips.sagittal = flips.sagittal;
}

// ITK-Snap style letter mapping: [anatomical axis][direction index]
// direction 0 = negative (L/P/I), direction 1 = positive (R/A/S)
const letters: string[][] = [
  ['L', 'R'],
  ['P', 'A'],
  ['I', 'S'],
];

// Compute orientation labels from sform matrix (ITK-SNAP approach)
// Analyzes direction cosines to determine anatomical orientation for each view axis
function getCoordLabelX(axis: string): { left: string; right: string } {
  if (!header || !header.srow_x || !header.srow_y || !header.srow_z) {
    // Fallback to hardcoded defaults
    if (axis === 'sagittal') return { left: 'A', right: 'P' };
    return { left: 'R', right: 'L' };
  }

  const dirInfo = getHeaderAxisDir(header, axis === 'sagittal' ? 1 : 0);
  const flips = viewFlips[axis] || { flipX: false, flipY: false };

  // The label depends on the dominant anatomical direction and whether we flip
  // dirInfo.dir > 0 means the voxel axis goes in the positive anatomical direction (R/A/S)
  // When flipX is true, we reverse the display, so left/right swap
  const positiveLabel = letters[dirInfo.axis][1]; // R, A, or S
  const negativeLabel = letters[dirInfo.axis][0]; // L, P, or I

  if (dirInfo.dir > 0) {
    // Voxel axis goes positive (R/A/S direction)
    // Without flip: left=negative, right=positive
    // With flip: left=positive, right=negative
    return flips.flipX ? { left: positiveLabel, right: negativeLabel } : { left: negativeLabel, right: positiveLabel };
  } else {
    // Voxel axis goes negative (L/P/I direction)
    // Without flip: left=positive, right=negative
    // With flip: left=negative, right=positive
    return flips.flipX ? { left: negativeLabel, right: positiveLabel } : { left: positiveLabel, right: negativeLabel };
  }
}

function getCoordLabelY(axis: string): { top: string; bottom: string } {
  if (!header || !header.srow_x || !header.srow_y || !header.srow_z) {
    // Fallback to hardcoded defaults
    if (axis === 'axial') return { top: 'A', bottom: 'P' };
    return { top: 'S', bottom: 'I' };
  }

  const dirInfo = getHeaderAxisDir(header, axis === 'axial' ? 1 : 2);
  const flips = viewFlips[axis] || { flipX: false, flipY: false };

  const positiveLabel = letters[dirInfo.axis][1]; // R, A, or S
  const negativeLabel = letters[dirInfo.axis][0]; // L, P, or I

  // Screen Y: top is lower pixel index, bottom is higher
  // dirInfo.dir > 0 means voxel axis goes positive anatomical direction
  // flipY reverses the display vertically
  if (dirInfo.dir > 0) {
    // Voxel axis goes positive (R/A/S)
    // Without flip: top=positive, bottom=negative (image row 0 = top = positive end)
    // With flip: top=negative, bottom=positive
    return flips.flipY ? { top: negativeLabel, bottom: positiveLabel } : { top: positiveLabel, bottom: negativeLabel };
  } else {
    // Voxel axis goes negative (L/P/I)
    // Without flip: top=negative, bottom=positive
    // With flip: top=positive, bottom=negative
    return flips.flipY ? { top: positiveLabel, bottom: negativeLabel } : { top: negativeLabel, bottom: positiveLabel };
  }
}

// ── Container size cache: kill forced layouts in the scroll hot path ──
// updateCrosshair runs up to 4x per scroll frame (paintSlice3D once +
// updateAllCrosshairs 3x) and every call forced a synchronous layout via
// getBoundingClientRect. Sizes only change on window/sidebar resize or
// maximize toggle - all caught by a ResizeObserver.
const containerSizeCache = new Map<string, { width: number; height: number }>();
let containerSizeObserver: ResizeObserver | null = null;

function getContainerSize(axis: string): { width: number; height: number } {
  const cached = containerSizeCache.get(axis);
  if (cached) return cached;
  const container = canvases[axis as keyof typeof canvases]?.parentElement;
  if (!container) return { width: 0, height: 0 };
  if (!containerSizeObserver) {
    try {
      containerSizeObserver = new ResizeObserver(() => containerSizeCache.clear());
    } catch {
      containerSizeObserver = null;
    }
  }
  containerSizeObserver?.observe(container);
  const r = container.getBoundingClientRect();
  const size = { width: r.width, height: r.height };
  if (size.width > 0 && size.height > 0) containerSizeCache.set(axis, size);
  return size;
}

function updateCrosshair(
  axis: string,
  w: number,
  h: number,
  zoom: number,
  panX: number,
  panY: number,
  _cw: number,
  _ch: number,
) {
  const container = canvases[axis as keyof typeof canvases]?.parentElement;
  if (!container) return;
  const crosshair = container.querySelector('.crosshair') as HTMLDivElement;
  const crosshairH = container.querySelector('.crosshair-h') as HTMLDivElement;
  const crosshairV = container.querySelector('.crosshair-v') as HTMLDivElement;
  if (!crosshair || !crosshairH || !crosshairV) return;

  // Side-by-side compare mode paints crosshairs INTO the canvas (one per
  // image half, see paintSideBySideSlice, which also hides this DOM node).
  // The DOM crosshair must stay hidden there: re-showing it — e.g. via
  // updateAllCrosshairs() during a pan drag (updateSingleView compare
  // branch) — rendered a SECOND, mispositioned crosshair (its position math
  // assumes a single full-width image, not the SBS split layout) that only
  // disappeared on the next full render (renderAllViews skips the call).
  const sbsCompare = compareMode && compareLayout === 'sideBySide' && images.length >= 2;
  crosshair.style.display = crosshairVisible && !sbsCompare ? 'block' : 'none';
  // In compare mode the views are painted from the compare pair's geometry
  // (img0), not the ACTIVE image — using the global header here put the
  // crosshair at a different scale/position than the painted image whenever
  // the user had switched the active image after entering compare.
  const cmpActive = compareMode && images.length >= 2 ? cmpImg(0) : null;
  const hActive = cmpActive ? cmpActive.header : header;
  if (!crosshairVisible || sbsCompare || !hActive) return;

  const cursorX = sliceIdx.sagittal;
  const cursorY = sliceIdx.coronal;
  const cursorZ = sliceIdx.axial;

  let sliceX: number, sliceY: number;

  if (axis === 'axial') {
    sliceX = cursorX;
    sliceY = cursorY;
  } else if (axis === 'coronal') {
    sliceX = cursorX;
    sliceY = cursorZ;
  } else {
    sliceX = cursorY;
    sliceY = cursorZ;
  }

  const nx_axis = axis === 'sagittal' ? hActive.ny : hActive.nx;
  const ny_axis = axis === 'sagittal' ? hActive.nz : axis === 'coronal' ? hActive.nz : hActive.ny;
  const cx_norm = sliceX / (nx_axis - 1 || 1);
  const cy_norm = sliceY / (ny_axis - 1 || 1);

  // Cached container size (ResizeObserver-invalidated) - avoids a forced
  // synchronous layout on every crosshair update in the scroll hot path.
  const containerRect = getContainerSize(axis);

  const pixelW =
    axis === 'axial' ? hActive.nx * hActive.dx : axis === 'coronal' ? hActive.nx * hActive.dx : hActive.ny * hActive.dy;
  const pixelH =
    axis === 'axial' ? hActive.ny * hActive.dy : axis === 'coronal' ? hActive.nz * hActive.dz : hActive.nz * hActive.dz;
  const ar = pixelW / pixelH;
  let imgW: number, imgH: number;
  if (containerRect.width / containerRect.height > ar) {
    imgH = containerRect.height;
    imgW = imgH * ar;
  } else {
    imgW = containerRect.width;
    imgH = imgW / ar;
  }
  imgW *= zoom;
  imgH *= zoom;

  const imgLeft = (containerRect.width - imgW) / 2 + panX;
  const imgTop = (containerRect.height - imgH) / 2 + panY;

  const flips = cmpActive
    ? computeFlipsForHeader(hActive)[axis as 'axial' | 'coronal' | 'sagittal']
    : viewFlips[axis] || { flipX: false, flipY: false };
  const screenX = flips.flipX ? imgLeft + (1 - cx_norm) * imgW : imgLeft + cx_norm * imgW;
  const screenY = flips.flipY ? imgTop + cy_norm * imgH : imgTop + (1 - cy_norm) * imgH;

  crosshairH.style.top = screenY + 'px';
  crosshairV.style.left = screenX + 'px';
}

/** Update the crosshair DOM position for a single axis using current viewState. */
function updateCrosshairPosition(axis: 'axial' | 'coronal' | 'sagittal') {
  const vs = viewState[axis];
  // updateCrosshair reads container dims via getBoundingClientRect(); w/h/cw/ch are unused.
  updateCrosshair(axis, 0, 0, vs.zoom, vs.panX, vs.panY, 0, 0);
}

/** Update crosshair positions in all three orthogonal views. */
function updateAllCrosshairs(painted?: Axis) {
  if (!crosshairVisible || (compareMode && compareLayout === 'sideBySide')) return;
  for (const a of ['axial', 'coronal', 'sagittal'] as const) {
    if (a !== painted && (!maximizedView || maximizedView === a)) updateCrosshairPosition(a);
  }
}

function updateScaleBar(axis: string, pixelW: number, pixelH: number, zoom: number, cw: number) {
  if (!header) return;
  const container = canvases[axis as keyof typeof canvases]?.parentElement;
  if (!container) return;
  const scaleBar = container.querySelector('.scale-bar') as HTMLDivElement;
  if (!scaleBar || cw <= 0) return;

  const mmPerScreenPixel = (pixelW * spatialUnitToMm(header.xyzt_units)) / cw;
  void zoom;

  const targetWidth = Math.min(50, cw * 0.35);
  const maxMm = targetWidth * mmPerScreenPixel;
  if (!(maxMm > 0) || !Number.isFinite(maxMm)) return;
  const decade = 10 ** Math.floor(Math.log10(maxMm));
  const barMm = Number(((maxMm >= 5 * decade ? 5 : maxMm >= 2 * decade ? 2 : 1) * decade).toPrecision(4));
  const barPixels = barMm / mmPerScreenPixel;

  scaleBar.style.width = barPixels + 'px';
  const label = scaleBar.querySelector('span');
  if (label) {
    const text = `${barMm} ${spatialLabel(header, fileName)}`;
    if (label.textContent !== text) label.textContent = text;
  }
}

function updateMinimap(
  axis: string,
  w: number,
  h: number,
  zoom: number,
  panX: number,
  panY: number,
  cw: number,
  ch: number,
  existingSliceData?: Float32Array,
) {
  const container = canvases[axis as keyof typeof canvases]?.parentElement;
  if (!container) return;
  const minimap = container.querySelector('.minimap') as HTMLDivElement;
  const minimapCanvas = minimap?.querySelector('.minimap-canvas') as HTMLCanvasElement;
  const rect = minimap?.querySelector('.minimap-rect') as HTMLDivElement;
  if (!minimap || !rect) return;

  if (zoom <= 1.1 || (!volumeData && currentSlices[axis as Axis]?.scannedRows)) {
    minimap.classList.add('hidden');
    return;
  }
  minimap.classList.remove('hidden');

  const mw = minimap.clientWidth;
  const mh = minimap.clientHeight;

  if (minimapCanvas && header) {
    const data = existingSliceData || extractSlice(axis as Axis, sliceIdx[axis as Axis]);
    const img = compareMode ? cmpImg(0) : null;
    const flips = img?.header ? computeFlipsForHeader(img.header)[axis as Axis] : viewFlips[axis];
    paintMinimap(
      minimapCanvas,
      mw,
      mh,
      data,
      w,
      h,
      !!flips?.flipX,
      !!flips?.flipY,
      img?.colormap ?? colormap,
      windowLevel - windowWidth * 0.5,
      windowWidth,
      img?.min ?? globalMin,
      img?.max ?? globalMax,
    );
  }

  const rw = mw / zoom;
  const rh = mh / zoom;

  const dw = container.clientWidth;
  const dh = container.clientHeight;
  const maxPanX = Math.max(0, (cw - dw) / 2);
  const maxPanY = Math.max(0, (ch - dh) / 2);

  const rawNormPanX = maxPanX > 0 ? (panX + maxPanX) / (2 * maxPanX) : 0.5;
  const rawNormPanY = maxPanY > 0 ? (panY + maxPanY) / (2 * maxPanY) : 0.5;
  const normPanX = 1 - rawNormPanX;
  const normPanY = 1 - rawNormPanY;

  const rx = Math.max(0, Math.min(mw - rw, normPanX * mw - rw / 2));
  const ry = Math.max(0, Math.min(mh - rh, normPanY * mh - rh / 2));

  rect.style.width = rw + 'px';
  rect.style.height = rh + 'px';
  rect.style.left = rx + 'px';
  rect.style.top = ry + 'px';
}

function updateDirectionLabels(axis: string) {
  const container = canvases[axis as keyof typeof canvases]?.parentElement;
  if (!container) return;

  const labels = container.querySelectorAll('.dir-label');
  const labelsX = getCoordLabelX(axis);
  const labelsY = getCoordLabelY(axis);

  labels.forEach((label) => {
    const el = label as HTMLElement;
    const pos = el.className.split(' ').find((c) => c.startsWith('dir-'));
    const text =
      pos === 'dir-l'
        ? labelsX.left
        : pos === 'dir-r'
          ? labelsX.right
          : pos === 'dir-a'
            ? labelsY.top
            : pos === 'dir-p'
              ? labelsY.bottom
              : null;
    if (text !== null && text !== el.textContent) el.textContent = text;
  });
}

function paintVolumePlane(axis: Axis) {
  // Skip the actual strided gather/shader work for maximized layouts.
  if (maximizedView && axis !== maximizedView) return;
  const { width, height, pixelW, pixelH } = getAxisGeometry(axis);
  if (renderMode === 'volume' && axis === 'axial' && volumeRaycaster?.isReady()) {
    renderVolume3D();
    return;
  }
  if (
    renderMode !== 'volume' &&
    timeIdx === 0 &&
    renderBackend !== 'canvas2d' &&
    renderBackend !== 'webgl2d' &&
    sliceGL?.isVolume3DReady()
  ) {
    paintSlice3D(axis, width, height, pixelW, pixelH);
  } else {
    paintSlice(axis, extractSlice(axis, sliceIdx[axis]), width, height, pixelW, pixelH);
  }
}

function renderAllViews() {
  if (!header) return;
  pendingAxisRenders.clear();
  const { nx, ny, nz, dx, dy, dz } = header;

  if (!compareMode) {
    ['axial', 'coronal', 'sagittal'].forEach((axis) => {
      const label = document.getElementById(`overlay-label-${axis}`);
      if (label) label.style.display = 'none';
      const sbsL = document.getElementById(`sbs-l-${axis}`);
      const sbsR = document.getElementById(`sbs-r-${axis}`);
      if (sbsL) sbsL.style.display = 'none';
      if (sbsR) sbsR.style.display = 'none';
    });
  }

  if (compareMode && images.length >= 2) {
    // The compare pair renders from its OWN image data — never gate this on
    // the ACTIVE image's volumeData. Clicking an unloaded image in the picker
    // must not collapse the overlay/SBS views into the single-image preview.
    compareRenderer.renderCompareViews();
    if (crosshairVisible) updateCoordInfoFromCenter();
    paintMeasurements();
    return;
  }

  if (volumeHasTimepoint(timeIdx)) {
    for (const axis of ['axial', 'coronal', 'sagittal'] as const) paintVolumePlane(axis);
    if (!maximizedView || maximizedView === 'mip') scheduleMIPRender(false);
  } else {
    if (images[activeImageIdx]?.navigation && (!maximizedView || maximizedView === 'mip')) scheduleMIPRender(false);
    // LOD-aware rendering: use best available LOD level
    for (const axis of ['axial', 'coronal', 'sagittal'] as const) {
      const lodLevel = currentLOD[axis];
      const lod = lodData[lodLevel];
      const lodSlice = lod?.[axis];
      const fallback = currentSlices[axis];

      if (enableLOD && lodSlice && timeIdx === 0 && !interactiveAxes.has(axis)) {
        const pixelW = axis === 'sagittal' ? ny * dy : nx * dx;
        const pixelH = axis === 'axial' ? ny * dy : nz * dz;
        paintSlice(axis, lodSlice.data, lodSlice.w, lodSlice.h, pixelW, pixelH);
      } else if (fallback && fallback.index === sliceIdx[axis] && fallback.time === timeIdx) {
        const pixelW = axis === 'sagittal' ? ny * dy : nx * dx;
        const pixelH = axis === 'axial' ? ny * dy : nz * dz;
        paintSlice(axis, fallback.data, fallback.width, fallback.height, pixelW, pixelH);
      }
    }
  }

  updateAllInfo();
  if (crosshairVisible) updateCoordInfoFromCenter();
  paintMeasurements();
}

function updateCoordInfoFromCenter() {
  const coordEl = document.getElementById('coord-info');
  if (!coordEl || !header) return;

  const cx = sliceIdx.sagittal;
  const cy = sliceIdx.coronal;
  const cz = sliceIdx.axial;

  if (compareMode && images.length >= 2) {
    const img0 = cmpImg(0);
    const img1 = cmpImg(1);
    if (!img0?.data || !img1?.data) {
      coordEl.textContent = '';
      return;
    }
    const h0 = img0.header;
    if (cx < 0 || cx >= h0!.nx || cy < 0 || cy >= h0!.ny || cz < 0 || cz >= h0!.nz) {
      coordEl.textContent = '';
      return;
    }
    const [wx, wy, wz] = voxelToWorld(h0!, cx, cy, cz);
    const v0 = compareRenderer.sampleImageAtWorld(img0, wx, wy, wz);
    const v1 = compareRenderer.sampleImageAtWorld(img1, wx, wy, wz)?.toFixed(4) ?? '---';
    coordEl.textContent = `x=${cx} y=${cy} z=${cz}\n${img0.name}: ${v0?.toFixed(4) ?? '---'}\n${img1.name}: ${v1}`;
    return;
  }

  if (cx < 0 || cx >= header.nx || cy < 0 || cy >= header.ny || cz < 0 || cz >= header.nz) {
    coordEl.textContent = '';
    return;
  }
  let val: number;
  if (!volumeData && Object.values(currentSlices).some((f) => f?.approximate)) {
    coordEl.textContent = 'Preview…';
    return;
  }
  if (volumeData) {
    if (!volumeHasTimepoint(timeIdx)) {
      coordEl.textContent = '';
      return;
    }
    val = volumeData[((timeIdx * header.nz + cz) * header.ny + cy) * header.nx + cx] * dataSlope + dataInter;
  } else if (currentSlices.axial && currentSlices.axial.index === cz && currentSlices.axial.time === timeIdx) {
    // Slice mode frames can be downsampled (factor > 1), so the full-resolution
    // voxel coordinate has to be mapped into the slice's own grid. Indexing the
    // small buffer with cx/cy returned undefined and .toFixed() threw inside
    // renderAllViews, which aborted every scroll repaint.
    const slice = currentSlices.axial;
    const sx = Math.min(slice.width - 1, Math.max(0, Math.round((cx / header.nx) * slice.width)));
    const sy = Math.min(slice.height - 1, Math.max(0, Math.round((cy / header.ny) * slice.height)));
    const sample = slice.data[sy * slice.width + sx];
    if (!Number.isFinite(sample)) {
      coordEl.textContent = '';
      return;
    }
    val = sample;
  } else {
    coordEl.textContent = '';
    return;
  }
  coordEl.textContent = `x=${cx} y=${cy} z=${cz}\nValue: ${val.toFixed(4)}`;
}

function extractSliceFromImage(img: VolumeImage, axis: Axis, idx: number): Float32Array {
  const h = img.header;
  if (!h || !img.data) return new Float32Array(0);
  const t = Math.min(timeIdx, Math.max(0, (h.nt || 1) - 1));
  const max = axis === 'axial' ? h.nz : axis === 'coronal' ? h.ny : h.nx;
  return sliceRenderCache.read(img.data, h, axis, Math.max(0, Math.min(max - 1, idx)), t, img.slope, img.inter);
}

const mipRunner = new MipRunner(ensureWorkerBlobUrl);
let mipRequest = 0;
let mipSource = '';
function cancelProjection(): void {
  mipInitialized = false;
  ++mipRequest;
  mipRunner.cancel();
  mipSource = '';
  const label = canvases.mip.parentElement?.querySelector('.vi');
  if (label) label.textContent = 'Drag to rotate';
}
async function paintMIP(interactive = false, explicit = true): Promise<boolean> {
  const request = ++mipRequest;
  const canvas = canvases.mip;
  const container = canvas.parentElement!;
  if (!header || !container.clientWidth || !container.clientHeight) {
    mipRunner.cancel();
    return false;
  }
  const img = images[activeImageIdx];
  const grid = !volumeData && img?.navigation?.time === timeIdx ? img.navigation : undefined;
  const label = container.querySelector('.vi');
  if (!grid && (!volumeData || !fullVolumeLoaded)) {
    if (!explicit) return false;
    if (label) label.textContent = 'Loading 3D…';
    if (!(await ensureFullVolumeForTool()) || img !== images[activeImageIdx] || request !== mipRequest) {
      if (request === mipRequest && label) label.textContent = '3D unavailable · click to retry';
      return false;
    }
  }
  const src = grid?.data ?? volumeData;
  if (!src || (!grid && !volumeHasTimepoint(timeIdx))) return false;
  const t = timeIdx,
    h = header;
  const { nx, ny, nz, dx, dy, dz } = grid
    ? {
        nx: grid.outNx,
        ny: grid.outNy,
        nz: grid.outNz,
        dx: h.dx * grid.factor,
        dy: h.dy * grid.factor,
        dz: h.dz * grid.factor,
      }
    : h;
  const frame = nx * ny * nz;
  mipInitialized = true;
  const rotation = viewState.mip.rot.slice();
  const source = `${objectId(src)}:${objectId(h)}:${t}:${dataSlope}:${dataInter}:${globalMin}`;
  const key = `${source}:${rotation.join(',')}:${interactive}`;
  if (source !== mipSource) {
    canvas.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
    mipSource = source;
  }
  if (label) label.textContent = interactive ? 'Preview' : 'Computing…';
  try {
    const mip = await mipRunner.run(key, rotation, interactive, {
      header: { nx, ny, nz, dx, dy, dz },
      volumeData: grid ? grid.data : src.subarray(t * frame, (t + 1) * frame),
      dataSlope: grid ? 1 : dataSlope,
      dataInter: grid ? 0 : dataInter,
      globalMin,
    });
    if (
      !mip ||
      request !== mipRequest ||
      img !== images[activeImageIdx] ||
      (grid ? img.navigation !== grid || !!volumeData : src !== volumeData) ||
      t !== timeIdx ||
      h !== header ||
      rotation.some((n, i) => n !== viewState.mip.rot[i])
    )
      return false;
    const outW = mip.w,
      outH = mip.h;
    const dw = container.clientWidth,
      dh = container.clientHeight;
    if (!dw || !dh) return false;
    const dpr = window.devicePixelRatio || 1;
    const ar = outW / outH;
    let cw: number, ch: number;
    if (dw / dh > ar) {
      ch = dh;
      cw = Math.floor(dh * ar);
    } else {
      cw = dw;
      ch = Math.floor(dw / ar);
    }

    canvas.style.width = cw + 'px';
    canvas.style.height = ch + 'px';
    const width = Math.max(1, Math.round(cw * dpr)),
      height = Math.max(1, Math.round(ch * dpr));
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    const ctx = canvas.getContext('2d')!;
    ctx.imageSmoothingEnabled = false;
    const tc = slicePainter.draw(
      'mip',
      mip.data,
      outW,
      outH,
      colormap,
      windowLevel - windowWidth * 0.5,
      windowWidth,
      globalMin,
      globalMax,
    );
    ctx.drawImage(tc, 0, 0, width, height);
    if (label) label.textContent = grid ? '3D preview · drag to rotate' : interactive ? 'Preview' : 'Drag to rotate';
    return true;
  } catch (err) {
    if (request === mipRequest) {
      if (label) label.textContent = 'Projection failed';
      console.error('MIP failed:', err);
    }
    return false;
  }
}

// Latest input wins, including pointer-up in the same frame as a move.
let mipRenderScheduled = false;
let mipInteractivePending = false;
function scheduleMIPRender(interactive: boolean): void {
  mipInteractivePending = interactive;
  if (mipRenderScheduled) return;
  mipRenderScheduled = true;
  requestPaint(() => {
    mipRenderScheduled = false;
    if (
      !compareMode &&
      (fullVolumeLoaded || images[activeImageIdx]?.navigation?.time === timeIdx) &&
      (!maximizedView || maximizedView === 'mip')
    )
      void paintMIP(mipInteractivePending, false);
  });
}

const pendingAxisRenders = new PaintQueue(updateSingleView, requestPaint);

function requestPaint(callback: () => void): number {
  let done = false;
  const run = () => {
    if (done) return;
    done = true;
    window.clearTimeout(timeout);
    callback();
  };
  const timeout = window.setTimeout(run, 150);
  return requestAnimationFrame(run);
}
function scheduleSingleViewRender(axis: Axis): void {
  if (!header) return;
  const { width, height } = getAxisGeometry(axis);
  pendingAxisRenders.request(
    axis,
    !compareMode &&
      renderMode === 'slice' &&
      renderBackend === 'canvas2d' &&
      document.visibilityState === 'visible' &&
      width * height <= 512 * 1024,
  );
}

function updateSingleView(axis: 'axial' | 'coronal' | 'sagittal') {
  // A direct synchronous call supersedes any scheduled render for this axis
  // (prevents double-painting when bulk paths like renderAllViews run).
  pendingAxisRenders.delete(axis);
  if (!header) return;
  const { nx, ny, nz, dx, dy, dz } = header;

  if (compareMode && images.length >= 2) {
    compareRenderer.renderCompareViews(axis);
    updateSliceInfo(axis);
    updateSliderValues();
    if (crosshairVisible) updateCoordInfoFromCenter();
    updateAllCrosshairs(axis);
    return;
  }

  if (volumeHasTimepoint(timeIdx)) {
    paintVolumePlane(axis);
  } else {
    // LOD-aware rendering for single view update
    const lodLevel = currentLOD[axis];
    const lod = lodData[lodLevel];
    const lodSlice = lod?.[axis];
    const fallback = currentSlices[axis];

    const pixelW = axis === 'sagittal' ? ny * dy : nx * dx;
    const pixelH = axis === 'axial' ? ny * dy : nz * dz;

    if (enableLOD && lodSlice && timeIdx === 0 && !interactiveAxes.has(axis)) {
      paintSlice(axis, lodSlice.data, lodSlice.w, lodSlice.h, pixelW, pixelH);
    } else if (fallback && fallback.index === sliceIdx[axis] && fallback.time === timeIdx) {
      paintSlice(axis, fallback.data, fallback.width, fallback.height, pixelW, pixelH);
    }
  }

  updateSliceInfo(axis);
  updateSliderValues();
  if (crosshairVisible) updateCoordInfoFromCenter();

  // Scrolling one axis moves the crosshair in the other two views — update all.
  updateAllCrosshairs(axis);
  if (measurements.length || measureDragStart) paintMeasurements();
}

function updateAllInfo() {
  if (!header) return;
  updateSliceInfo('axial');
  updateSliceInfo('coronal');
  updateSliceInfo('sagittal');
  updateSliderValues();
}

function updateSliceInfo(axis: 'axial' | 'coronal' | 'sagittal') {
  if (!header) return;
  const el = document.getElementById(`${axis}-info`);
  if (!el) return;
  const max = axis === 'axial' ? header.nz : axis === 'coronal' ? header.ny : header.nx;
  const shown = currentSlices[axis];
  const pending = !volumeData && (!shown || shown.index !== sliceIdx[axis] || shown.time !== timeIdx);
  const prefix = `${sliceIdx[axis] + 1}/${max}`;
  let text = pending ? `Loading ${prefix}…` : prefix;
  if (!pending && !volumeData && shown) {
    if (shown.scannedRows) text += ` · Preview · ${Math.floor((100 * shown.scannedRows) / shown.height)}% scanned`;
    else if (shown.factor > 1) text += (shown.approximate ? ' · Preview 1/' : ' · 1/') + shown.factor;
  }
  if (el.textContent !== text) el.textContent = text;
}

function updateSliderValues() {
  if (!header) return;

  const sliders = [
    { axis: 'axial', slider: 'axial-slider', sideSlider: 'axial-slider-side', val: 'axial-val', max: header.nz - 1 },
    {
      axis: 'coronal',
      slider: 'coronal-slider',
      sideSlider: 'coronal-slider-side',
      val: 'coronal-val',
      max: header.ny - 1,
    },
    {
      axis: 'sagittal',
      slider: 'sagittal-slider',
      sideSlider: 'sagittal-slider-side',
      val: 'sagittal-val',
      max: header.nx - 1,
    },
  ];

  for (const s of sliders) {
    const sl = document.getElementById(s.slider) as HTMLInputElement;
    const ssl = document.getElementById(s.sideSlider) as HTMLInputElement;
    const vl = document.getElementById(s.val) as HTMLSpanElement;
    const max = String(s.max);
    const current = String(sliceIdx[s.axis as Axis]);
    for (const input of [sl, ssl]) {
      if (!input) continue;
      if (input.max !== max) input.max = max;
      if (input.value !== current) input.value = current;
    }
    if (vl && vl.textContent !== current) vl.textContent = current;
  }

  const nt = Math.max(1, header.nt || 1);
  const timeRow = document.getElementById('time-slider-row') as HTMLElement | null;
  const tsl = document.getElementById('time-slider-side') as HTMLInputElement | null;
  const tvl = document.getElementById('time-val') as HTMLSpanElement | null;
  if (timeRow) timeRow.style.display = nt > 1 ? '' : 'none';
  const current = String(Math.min(timeIdx, nt - 1));
  if (tsl) {
    const max = String(nt - 1);
    if (tsl.max !== max) tsl.max = max;
    if (tsl.value !== current) tsl.value = current;
    if (tsl.getAttribute('aria-valuemax') !== max) tsl.setAttribute('aria-valuemax', max);
    if (tsl.getAttribute('aria-valuenow') !== current) tsl.setAttribute('aria-valuenow', current);
  }
  if (tvl && tvl.textContent !== current) tvl.textContent = current;
}

function updateFileInfo() {
  if (!header) return;
  const { nx, ny, nz, nt, dx, dy, dz, datatype, isGzip: gz } = header;
  const dtName = DATATYPE_NAMES[datatype] ?? `dt=${datatype}`;

  const fileNameEl = document.getElementById('file-name') as HTMLSpanElement;
  const fileDetailEl = document.getElementById('file-detail') as HTMLDivElement;
  const formatBadge = document.getElementById('format-badge') as HTMLSpanElement;

  if (fileNameEl) fileNameEl.textContent = fileName;
  if (formatBadge) formatBadge.style.display = fileName.endsWith('.zarr') ? 'inline-block' : 'none';
  if (fileDetailEl) {
    const unit = spatialLabel(header, fileName);
    const scale = spatialUnitToMm(header.xyzt_units);
    const values = [
      `${nx}×${ny}×${nz}${nt > 1 ? '×' + nt : ''}`,
      [dx, dy, dz].map((x) => Number((x * scale).toPrecision(4))).join('×') + ' ' + unit,
      dtName + (gz ? ' (gz)' : ''),
    ];
    fileDetailEl.replaceChildren(
      ...values.map((text) => {
        const span = document.createElement('span');
        span.textContent = text;
        return span;
      }),
    );
  }
}

function autoContrast() {
  if (globalMin === globalMax) return;

  // Fit the displayed frame in each image's own normalized space. A
  // different timepoint, NaN or Infinity must not poison the slider values.
  const samples: number[] = [];
  const add = (
    src: TypedArray | undefined,
    min: number,
    max: number,
    s = 1,
    b = 0,
    start = 0,
    count = src?.length ?? 0,
    limit = 3000,
  ) => {
    if (!src?.length) return;
    const stop = Math.min(start + count, src.length),
      step = Math.max(1, Math.ceil(count / limit));
    const span = max - min || 1;
    for (let i = start; i < stop; i += step) {
      const value = (src[i] * s + b - min) / span;
      if (Number.isFinite(value)) samples.push(value);
    }
  };
  const addVolume = (src: TypedArray, h: NiiHeader, min: number, max: number, s: number, b: number) => {
    const frame = h.nx * h.ny * h.nz;
    const t = Math.min(timeIdx, (h.nt || 1) - 1);
    add(src, min, max, s, b, frame * t, frame, 10000);
  };
  if (compareMode && images.length >= 2) {
    for (const which of [0, 1] as const) {
      const img = cmpImg(which);
      if (!img?.header) continue;
      if (img.data) addVolume(img.data, img.header, img.min, img.max, img.slope, img.inter);
      else if (!timeIdx && img.preview) for (const src of Object.values(img.preview)) add(src, img.min, img.max);
    }
  } else if (volumeData && header && volumeHasTimepoint(timeIdx)) {
    addVolume(volumeData, header, globalMin, globalMax, dataSlope, dataInter);
  } else {
    for (const src of Object.values(currentSlices)) if (src?.time === timeIdx) add(src.data, globalMin, globalMax);
  }

  if (samples.length === 0) return;
  samples.sort((a, b) => a - b);

  const p1Idx = Math.floor(samples.length * 0.01);
  const p99Idx = Math.floor(samples.length * 0.99);
  const p1 = samples[p1Idx];
  const p99 = samples[p99Idx];
  if (!(p99 > p1)) return;

  // W/L is in normalized [0,1] space — works for all images
  windowLevel = (p1 + p99) / 2;
  windowWidth = p99 - p1;

  const wwSlider = document.getElementById('ww-slider') as HTMLInputElement;
  const wlSlider = document.getElementById('wl-slider') as HTMLInputElement;
  if (wwSlider) wwSlider.value = String(Math.round(windowWidth * 100));
  if (wlSlider) wlSlider.value = String(Math.round(windowLevel * 100));

  renderAllViews();
}

function resetViews() {
  sliceIdx.axial = Math.floor((header?.nz || 1) / 2);
  sliceIdx.coronal = Math.floor((header?.ny || 1) / 2);
  sliceIdx.sagittal = Math.floor((header?.nx || 1) / 2);

  viewState.axial = { zoom: 1, panX: 0, panY: 0 };
  viewState.coronal = { zoom: 1, panX: 0, panY: 0 };
  viewState.sagittal = { zoom: 1, panX: 0, panY: 0 };
  viewState.mip = { rot: MIP_IDENTITY.slice() };

  windowWidth = initialWindowWidth;
  windowLevel = initialWindowLevel;

  const wwSlider = document.getElementById('ww-slider') as HTMLInputElement;
  const wlSlider = document.getElementById('wl-slider') as HTMLInputElement;
  if (wwSlider) wwSlider.value = String(Math.round(windowWidth * 100));
  if (wlSlider) wlSlider.value = String(Math.round(windowLevel * 100));

  renderAllViews();
}

function handleKeyboardAction(action: string) {
  if (!header) return;
  if (action === 'scrollSliceUp' || action === 'scrollSliceDown') {
    const delta = action === 'scrollSliceUp' ? -1 : 1;
    // Scroll the currently maximized view, or all views
    const axes: Axis[] = maximizedView ? [maximizedView as Axis] : ['axial', 'coronal', 'sagittal'];
    for (const axis of axes) {
      const max = axis === 'axial' ? header.nz - 1 : axis === 'coronal' ? header.ny - 1 : header.nx - 1;
      const newIdx = Math.max(0, Math.min(max, sliceIdx[axis] + delta));
      if (newIdx !== sliceIdx[axis]) {
        sliceIdx[axis] = newIdx;
        if (volumeHasTimepoint(timeIdx)) updateSingleView(axis);
        else void refreshSlices([axis], true);
      }
    }
  } else if (action === 'setViewAxial') {
    toggleMaximize('axial');
  } else if (action === 'setViewCoronal') {
    toggleMaximize('coronal');
  } else if (action === 'setViewSagittal') {
    toggleMaximize('sagittal');
  } else if (action === 'resetView') {
    resetViews();
  }
}

let headerPanelVisible = false;

function renderColormapPreview() {
  const canvas = document.getElementById('colormap-preview') as HTMLCanvasElement;
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  const activeImg = images[activeImageIdx];
  const activeColormap = activeImg?.colormap || colormap;
  const cmapFn = COLORMAPS[activeColormap];
  if (!cmapFn) return;
  const imgData = ctx.createImageData(w, h);
  for (let x = 0; x < w; x++) {
    const t = x / (w - 1);
    const [r, g, b] = cmapFn(t);
    for (let y = 0; y < h; y++) {
      const idx = (y * w + x) * 4;
      imgData.data[idx] = r;
      imgData.data[idx + 1] = g;
      imgData.data[idx + 2] = b;
      imgData.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

function updateHeaderPanel(info?: NiiHeader) {
  const h = info ? info : header;
  if (!h) return;
  const content = document.getElementById('header-info-content');
  if (!content) return;

  const rows: [string, string][] = [
    ['Dimensions', `${h.nx} × ${h.ny} × ${h.nz}`],
    [
      'Voxel Size',
      [h.dx, h.dy, h.dz].map((x) => Number((x * spatialUnitToMm(h.xyzt_units)).toPrecision(6))).join(' × ') +
        ' ' +
        spatialLabel(h, fileName),
    ],
    ['Data Type', DATATYPE_NAMES[h.datatype] ?? `dt=${h.datatype}`],
    ['scl_slope', String(h.scl_slope ?? 1)],
    ['scl_inter', String(h.scl_inter ?? 0)],
    ['qform_code', String(h.qform_code ?? 0)],
    ['sform_code', String(h.sform_code ?? 0)],
  ];

  if (h.srow_x && h.srow_y && h.srow_z) {
    rows.push(['sform R', `[${h.srow_x.map((v: number) => v.toFixed(2)).join(', ')}]`]);
    rows.push(['sform A', `[${h.srow_y.map((v: number) => v.toFixed(2)).join(', ')}]`]);
    rows.push(['sform S', `[${h.srow_z.map((v: number) => v.toFixed(2)).join(', ')}]`]);
  }

  if (h.qoffset_x !== undefined) {
    rows.push(['qoffset', `(${h.qoffset_x.toFixed(2)}, ${h.qoffset_y.toFixed(2)}, ${h.qoffset_z.toFixed(2)})`]);
  }

  // Compute orientation from sform/qform matrix — never show "unknown"
  let orientation: string | undefined = h.orientation;
  if ((!orientation || orientation === 'unknown') && h.srow_x && h.srow_y && h.srow_z) {
    orientation = computeOrientationFromSform(h.srow_x, h.srow_y, h.srow_z);
  }
  // Fallback: try qform quaternion if sform didn't work
  if ((!orientation || orientation === 'unknown') && h.qform_code > 0 && h.quatern_b !== undefined) {
    orientation = computeOrientationFromQform(h);
  }
  if (!orientation) orientation = 'unknown';
  rows.push(['Orientation', orientation]);

  // Header strings come from the input file. Keep them as plain text.
  content.replaceChildren(
    ...rows.map(([key, value]) => {
      const row = document.createElement('div');
      row.className = 'header-row';
      const label = document.createElement('span');
      label.className = 'header-key';
      label.textContent = key;
      const val = document.createElement('span');
      val.className = 'header-val';
      val.title = 'Click to copy';
      val.textContent = String(value);
      row.append(label, val);
      return row;
    }),
  );

  // Add click-to-copy handlers
  content.querySelectorAll('.header-val').forEach((el) => {
    el.addEventListener('click', () => {
      const text = el.textContent || '';
      navigator.clipboard
        .writeText(text)
        .then(() => {
          el.classList.add('copied');
          setTimeout(() => el.classList.remove('copied'), 800);
        })
        .catch(() => {});
    });
  });
}

function toggleMaximize(view: string) {
  if (compareMode && compareLayout === 'sideBySide') return;
  const viewsContainer = document.getElementById('views') as HTMLDivElement;
  const viewContainers = document.querySelectorAll('.vc');

  if (maximizedView === view) {
    maximizedView = null;
    viewsContainer.classList.remove('single-view');
    viewContainers.forEach((vc) => vc.classList.remove('hidden'));
  } else {
    maximizedView = view;
    viewsContainer.classList.add('single-view');
    viewContainers.forEach((vc) => {
      if (vc.id === `${view}-c`) {
        vc.classList.remove('hidden');
      } else {
        vc.classList.add('hidden');
      }
    });
  }

  requestAnimationFrame(() => {
    renderAllViews();
    if (maximizedView === 'mip' && !volumeData && !images[activeImageIdx]?.navigation) void paintMIP();
  });
}

function applyPreviewData(previewData: PreviewData) {
  header = previewData.header;
  computeViewFlips();
  globalMin = previewData.globalMin;
  globalMax = previewData.globalMax;
  dataSlope = previewData.slope || 1;
  dataInter = previewData.inter || 0;
  sliceIdx.axial = previewData.sliceIdx.axial;
  sliceIdx.coronal = previewData.sliceIdx.coronal;
  sliceIdx.sagittal = previewData.sliceIdx.sagittal;

  // Reuse preview slice arrays directly — avoid unnecessary copy.
  // If slices are empty (placeholder), skip them.
  const axialPreview = toPreviewSlice(previewData.slices?.axial);
  const coronalPreview = toPreviewSlice(previewData.slices?.coronal);
  const sagittalPreview = toPreviewSlice(previewData.slices?.sagittal);
  const axialSlice = axialPreview.length > 0 ? axialPreview : null;
  const coronalSlice = coronalPreview.length > 0 ? coronalPreview : null;
  const sagittalSlice = sagittalPreview.length > 0 ? sagittalPreview : null;
  if (axialSlice) setCurrentSlice('axial', axialSlice, header!.nx, header!.ny, 1);
  if (coronalSlice) setCurrentSlice('coronal', coronalSlice, header!.nx, header!.nz, 1);
  if (sagittalSlice) setCurrentSlice('sagittal', sagittalSlice, header!.ny, header!.nz, 1);

  windowLevel = 0.5;
  windowWidth = 1.0;
  initialWindowWidth = windowWidth;
  initialWindowLevel = windowLevel;

  if (headerPanelVisible) updateHeaderPanel();
}

function setPrimaryImageFromPreview(previewData: PreviewData) {
  images[activeImageIdx] = {
    ...images[activeImageIdx],
    header: previewData.header,
    data: null,
    min: previewData.globalMin,
    max: previewData.globalMax,
    name: fileName,
    url: fileUrl,
    directUrl: directUrl,
    slope: previewData.slope || 1,
    inter: previewData.inter || 0,
    colormap: colormap,
    preview: {
      axial: toPreviewSlice(previewData.slices?.axial),
      coronal: toPreviewSlice(previewData.slices?.coronal),
      sagittal: toPreviewSlice(previewData.slices?.sagittal),
    },
    state: 'preview',
    lastAccess: Date.now(),
  };
  publishPerfMonitor();
}

async function fetchWithRetry(url: string): Promise<ArrayBuffer | null> {
  for (let attempt = 0; attempt < 3; attempt++) {
    const fetchStart = Date.now();
    const resp = await fetch(url);
    if (resp.ok) {
      const payload = await resp.arrayBuffer();
      const fetchDuration = Date.now() - fetchStart;
      const contentLength = Number(resp.headers.get('Content-Length') || 0);
      bandwidthEstimator.addSample(contentLength || payload.byteLength, Math.max(1, fetchDuration));
      return payload;
    }
    const retryable = resp.status === 408 || resp.status === 425 || resp.status === 429 || resp.status >= 500;
    if (!retryable || attempt === 2) return null;
    await new Promise((resolve) => window.setTimeout(resolve, 200 * Math.pow(2, attempt)));
  }
  return null;
}

async function fetchPreviewData(url: string = fileUrl): Promise<PreviewData | null> {
  if (previewRequestCache.has(url)) {
    return previewRequestCache.get(url)!;
  }
  const request = (async () => {
    const startedAt = performance.now();
    let previewData: PreviewData | null = null;
    if (viewerConfig.previewMode === 'binary') {
      const previewBinUrl = url.replace('/file/', '/preview-bin/');
      const buffer = await fetchWithRetry(previewBinUrl);
      if (buffer) {
        previewData = decodePreviewBinary(buffer);
      }
    }
    if (!previewData) {
      const previewUrl = url.replace('/file/', '/preview/');
      const buffer = await fetchWithRetry(previewUrl);
      if (buffer) {
        previewData = decodePreviewBinary(buffer);
      }
    }
    if (previewData) {
      perfMonitor.previewLoads.push(performance.now() - startedAt);
      publishPerfMonitor();
    }
    return previewData;
  })().finally(() => {
    previewRequestCache.delete(url);
  });
  previewRequestCache.set(url, request);
  return request;
}

let directPreviewReceived = false;
let directPreviewTimer: number | null = null;

// Independent decoders and manual full-volume promises, keyed by host load ID.
const transfers = new Map<string, RelaySession>();
let nextHostTransfer = 0;
const waitingForVolume = new Map<
  string,
  { id: number; reason: VolumeLoadReason; requestedAt: number; finish: (err?: unknown) => void }
>();

function cancelInactiveHostTransfers(keep?: string): void {
  for (const [loadId, wait] of waitingForVolume) {
    if (loadId !== keep && wait.reason === 'auto') finishHostLoad(loadId, makeAbortError());
  }
}

function finishHostLoad(loadId: string, err?: unknown) {
  if (err) {
    transfers.get(loadId)?.abort(err);
    transfers.delete(loadId);
  }
  waitingForVolume.get(loadId)?.finish(err);
  if (err) {
    const img = images.find((x) => x.loadId === loadId);
    if (img) img.state = img.preview || (img.header && isAbortError(err)) ? 'preview' : 'error';
    if (img?.preview && loadId === currentLoadId && hostSliceMode) showSliceModeBadge();
    if (loadId === currentLoadId && !isAbortError(err)) {
      if (img?.preview) showToast(errorMessage(err));
      else {
        loading.style.display = 'flex';
        updateProgress(0, 'Error: ' + errorMessage(err));
      }
    }
  }
}

async function requestHostVolume(img: VolumeImage, reason: VolumeLoadReason = 'user'): Promise<void> {
  if (img.data) return;
  const loadId = img.loadId!;
  if (img.loadPromise) {
    const pending = waitingForVolume.get(loadId);
    if (pending && reason === 'user') pending.reason = 'user';
    return img.loadPromise;
  }
  const transferId = ++nextHostTransfer;
  img.state = 'loading';
  if (img === images[activeImageIdx]) {
    const button = lowResBadge?.querySelector('button');
    if (button) {
      button.disabled = true;
      button.textContent = 'Loading full volume…';
    }
  }
  const promise = new Promise<void>((resolve, reject) => {
    const timeout = window.setTimeout(
      () => finishHostLoad(loadId, new Error('Volume transfer timed out. Retry.')),
      180000,
    );
    waitingForVolume.set(loadId, {
      requestedAt: performance.now(),
      id: transferId,
      reason,
      finish(err) {
        window.clearTimeout(timeout);
        waitingForVolume.delete(loadId);
        if (err) {
          vscode.postMessage({ type: 'cancelHostTransfer', loadId, transferId });
          reject(err);
        } else resolve();
      },
    });
    vscode.postMessage({
      type: 'remoteHttpFallback',
      loadId,
      transferId,
      webviewId: currentWebviewId,
      reason: 'Requested full volume',
    });
  }).finally(() => {
    if (img.loadPromise === promise) img.loadPromise = undefined;
  });
  img.loadPromise = promise;
  return img.loadPromise;
}

// ─────────────────────────────────────────────────────────────────────────
// Registration to template space (MNI standard / custom) — sidebar flow.
// The affine search runs in a dedicated regWorker; this section only wires
// the sidebar buttons, mirrors progress into the status box, and stores the
// estimated transform on the moving image (ITK-SNAP style: the original
// volume data is never resampled or modified).
// ─────────────────────────────────────────────────────────────────────────

const registration = new RegistrationController({
  getTimeIndex: () => timeIdx,
  getImages: () => images,
  getActiveIndex: () => activeImageIdx,
  getHeader: () => header,
  getVolumeData: () => volumeData,
  isFullVolumeLoaded: () => fullVolumeLoaded,
  ensureFullVolume: () => ensureFullVolumeForTool(),
  ensureImage: (index, priority, reason) => ensureImageData(index, priority, reason),
  getComparedImage: (which) => cmpImg(which),
  getCompareIndices: () => ({ a: compareIdxA, b: compareIdxB }),
  setCompareIndices: (a, b) => {
    compareIdxA = a;
    compareIdxB = b;
  },
  enterCompareOverlayUI: () => enterCompareOverlayUI(),
  clearCompareCaches: () => {
    compareRenderer.clearCaches();
  },
  showToast,
  postMessage: (message) => vscode.postMessage(message),
  getRegWorkerUrl: () => win.REG_WORKER_URL,
  getCachedRegWorkerUrl: () => win.__NII_REG_WORKER_BLOB_URL__,
  setCachedRegWorkerUrl: (url) => {
    win.__NII_REG_WORKER_BLOB_URL__ = url;
  },
});

function activateReference(img: VolumeImage) {
  cancelInactiveHostTransfers(img.loadId);
  if (images[activeImageIdx] !== img) {
    rememberTime();
    timeIdx = img.time ?? timeIdx;
  }
  resetHostSliceState();
  activeImageIdx = images.indexOf(img);
  currentLoadId = img.loadId || '';
  fileUrl = img.url;
  directUrl = img.directUrl;
  hostSliceMode = false;
  hostSliceEntryId = '';
  deferFullVolume = false;
  hideLowResBadge();
}
function enterCompareOverlayUI(): void {
  compareMode = true;
  compareLayout = 'overlay';
  const btnCompare = document.getElementById('btn-compare') as HTMLButtonElement | null;
  btnCompare?.classList.add('active');
  if (btnCompare) btnCompare.textContent = '◑ Overlay';
  const overlayControls = document.getElementById('overlay-controls');
  if (overlayControls) overlayControls.style.display = 'block';
  const img0 = cmpImg(0);
  const img1 = cmpImg(1);
  if (!img0 || !img1) return;
  activateReference(img0);
  applyImageState(img0, true);
  const cmapSelect = document.getElementById('colormap') as HTMLSelectElement | null;
  if (cmapSelect && img0) {
    cmapSelect.value = img0.colormap;
    colormap = img0.colormap;
  }
  const overlayCmapSelect = document.getElementById('overlay-colormap') as HTMLSelectElement | null;
  if (overlayCmapSelect && img1) {
    overlayCmapSelect.value = img1.colormap;
  }
  renderColormapPreview();
  sliceIdx.axial = Math.min(sliceIdx.axial, img0.header!.nz - 1);
  sliceIdx.coronal = Math.min(sliceIdx.coronal, img0.header!.ny - 1);
  sliceIdx.sagittal = Math.min(sliceIdx.sagittal, img0.header!.nx - 1);
  updateImagePicker();
  updateFileInfo();
  updateSliderValues();
  renderAllViews();
}

const navigationCache = new NavigationCache();
let gridRequest: number | undefined;
function requestNavigationGrid(): void {
  if (gridRequest !== undefined) window.clearTimeout(gridRequest);
  gridRequest = undefined;
  const img = images[activeImageIdx],
    t = timeIdx,
    route = img?.route;
  if (route && hostSliceMode && !img.data && enableLOD) {
    // A time change keeps the old grid in the LRU, never on the new frame.
    if (img.navigation && img.navigation.time !== t) {
      navigationCache.set(route, img.navigation);
      img.navigation = undefined;
    }
    img.navigation ??= navigationCache.get(route, t);
    if (img.navigation) scheduleMIPRender(false);
  }
  if (
    !enableLOD ||
    !hostSliceMode ||
    !route?.entryId ||
    img.data ||
    !img.loadId ||
    img.navigation?.time === t ||
    (!img.preParsedHeader && !/\.nii(?:\.gz)?$/i.test(img.name))
  )
    return;
  const send = () => {
    if (
      img !== images[activeImageIdx] ||
      t !== timeIdx ||
      img.route !== route ||
      img.data ||
      img.navigation?.time === t
    )
      return;
    vscode.postMessage({ type: 'navigationRequest', loadId: img.loadId, entryId: route.entryId, time: t });
  };
  if ((img.header?.nt || 1) > 1) {
    const deadline = performance.now() + 80;
    const finish = () => {
      if (gridRequest !== timer) return;
      window.clearTimeout(timer);
      gridRequest = undefined;
      send();
    };
    const check = () => {
      if (gridRequest !== timer) return;
      if (performance.now() >= deadline) finish();
      else requestAnimationFrame(check);
    };
    const timer = (gridRequest = window.setTimeout(finish, 80));
    requestAnimationFrame(check);
  } else send();
}

window.addEventListener('DOMContentLoaded', () => {
  publishPerfMonitor();
  // Pre-warm the Worker blob URL so the first loadVolumeViaWorker()
  // doesn't pay the fetch+text+Blob creation cost (~150-200ms).
  // This runs in parallel with the IPC round-trip for the 'ready' → 'config'
  // messages, so it's effectively free.
  ensureWorkerBlobUrl().catch(() => {});
  vscode.postMessage({ type: 'ready' });
});

window.addEventListener('message', async (e) => {
  const msg = e.data;
  if (msg.transferId !== undefined && waitingForVolume.get(msg.loadId)?.id !== msg.transferId) return;
  if (msg.type === 'navigationVolume') {
    if (!enableLOD || !msg.loadId) return;
    const img = images.find((im) => im.loadId === msg.loadId);
    if (
      !img?.header ||
      img.data ||
      !img.route ||
      img.route.entryId !== msg.entryId ||
      img.route.token !== (msg.validationToken || '')
    )
      return;
    const route = img.route;
    const time = msg.time ?? 0;
    try {
      const data = msg.gzip ? await inflateGzipSlice(msg.data) : msg.data;
      if (img.data || !images.includes(img) || route !== img.route) return;
      const grid = readNavigationVolume({ ...msg, data }, img.header);
      if (!grid || grid.rows !== grid.outNz) return;
      if (img === images[activeImageIdx]) navigationCache.set(route, grid);
      if (time !== (img === images[activeImageIdx] ? timeIdx : (img.time ?? 0))) return;
      img.scanningGrid = undefined;
      img.navigation = grid;
      if (msg.seekable && img === images[activeImageIdx]) {
        for (const axis of ['axial', 'coronal', 'sagittal'] as const) {
          hostSliceSlow[axis] = false;
          hostSliceSlowKnown[axis] = true;
        }
      }
    } catch {
      return;
    }
    // Fill a missing plane immediately if a wheel arrived before the grid.
    // Leave the exact fetch (or its debounce timer) running.
    if (img.navigation && img === images[activeImageIdx] && !volumeData && hostSliceMode) {
      scheduleMIPRender(false);
      if (msg.seekable) primeHostNeighbours();
      if (activeLoadDebounceTimer !== null && scheduledActiveIndex === activeImageIdx && !img.loadPromise) {
        scheduleActiveImageLoad(activeImageIdx, true);
      }
      for (const axis of interactiveAxes) {
        const shown = currentSlices[axis];
        if (shown?.index === sliceIdx[axis] && shown.time === timeIdx && !shown.scannedRows) continue;
        const frame = navigationSlice(img.navigation, axis, sliceIdx[axis], timeIdx);
        if (frame) {
          currentSlices[axis] = frame;
          scheduleSingleViewRender(axis);
        }
      }
    }
    return;
  }
  if (msg.loadId && msg.loadId !== currentLoadId && msg.type !== 'newImage' && msg.type !== 'config') {
    const target = images.find((im) => im.loadId === msg.loadId);
    if (!target) return;
    if (msg.type === 'loadError') {
      finishHostLoad(msg.loadId, new Error(msg.message));
      return;
    }
    if (msg.type === 'remoteSliceMode' || msg.type === 'remoteSshHttp') {
      target.url = msg.url;
      target.directUrl = '';
      target.preParsedHeader = msg.hostParsed ? msg.header : undefined;
      target.route = routeFromMessage(msg);
      target.sourceVersion = msg.validationToken || msg.loadId;
      if (msg.header) target.header = msg.header;
      if (msg.type === 'remoteSshHttp')
        void ensureImageData(images.indexOf(target), 'background').catch((err) => finishHostLoad(msg.loadId, err));
      return;
    }
    if (!['cachedVolume', 'compressedVolume', 'chunkedVolume'].includes(msg.type)) return;
  }

  if (msg.type === 'sliceResponse') {
    void handleSliceResponse(msg).catch((err) => {
      // decodeHostSliceMessage handles expected failures; this is the last
      // line of defence so a malformed reply cannot leave a wheel request
      // pending until its timeout.
      const requestId = Number(msg.requestId) || 0;
      const pending = hostSlicePending.get(requestId);
      if (!pending) return;
      hostSlicePending.delete(requestId);
      pending.cleanup();
      pending.reject(err);
    });
    return;
  }

  if (msg.type === 'newImage') {
    cancelInactiveHostTransfers();
    clearFastPathWatchdog();
    if (directPreviewTimer) {
      window.clearTimeout(directPreviewTimer);
      directPreviewTimer = null;
    }
    resetHostSliceState();
    remoteOrthoSeq = 0;
    hostSliceMode = false;
    hostSliceEntryId = '';
    currentLoadId = msg.loadId || currentLoadId;
    const target = msg.directUrl || msg.fileUrl;
    if (isWarmupable(target)) {
      injectPreconnectHint(target);
      void warmupConnection(target);
    }
    loadNewImage(msg.fileUrl, msg.fileName, msg.isGzip, msg.isRemote, msg.directUrl);
    images[activeImageIdx].sourceVersion = msg.validationToken || currentLoadId;
    broadcastToSliceWorkers({
      type: 'setFileHash',
      fileName,
      fileSize: msg.fileSize || 0,
      identity: fileUrl + '|' + images[activeImageIdx].sourceVersion,
    });
    return;
  }

  // Registration flow, step 2: template bytes arrived from the host, hand
  // them to the registration worker along with the current volume.
  if (msg.type === 'templateData') {
    registration.handleTemplateData(msg);
    return;
  }

  if (msg.type === 'regStatus') {
    // Host-side failure / cancellation before any worker was started.
    registration.handleHostFailure(String(msg.message || ''), !!msg.cancelled, msg.requestId);
    return;
  }

  if (msg.type === 'loadError') {
    transfers.get(msg.loadId)?.abort(new Error(msg.message));
    transfers.delete(msg.loadId);
    finishHostLoad(msg.loadId || currentLoadId, new Error(msg.message || 'Image loading failed'));
    if (images[activeImageIdx]?.preview) return;
    // Host-parsed formats (e.g. .npy) report parse/read failures directly;
    // there is no HTTP fallback that could recover them.
    if (directPreviewTimer) {
      window.clearTimeout(directPreviewTimer);
      directPreviewTimer = null;
    }
    loading.style.display = 'flex';
    updateProgress(0, 'Error: ' + (msg.message || 'Failed to load file'));
    return;
  }

  if (msg.type === 'remoteSshHttp') {
    // Remote-SSH small-file path: the extension host registered the file in
    // the localhost HTTP proxy and port-forwarded it via asExternalUri. The
    // Worker streams the forwarded URL — full tunnel bandwidth, overlapping
    // decompression, early preview — instead of one postMessage per chunk.
    directPreviewReceived = true;
    resetHostSliceState();
    remoteOrthoSeq = 0;
    hostSliceMode = false;
    hostSliceEntryId = '';
    if (directPreviewTimer) {
      window.clearTimeout(directPreviewTimer);
      directPreviewTimer = null;
    }

    fileUrl = msg.url;
    directUrl = ''; // force the Worker to fetch the proxy URL
    fileName = msg.fileName || fileName;
    currentLoadId = msg.loadId || currentLoadId;
    // Trust the host: it knows whether this entry is gzip-backed. Falling back
    // to the file name keeps older hosts working.
    isGzip = msg.isGzip !== undefined ? !!msg.isGzip : fileName.endsWith('.gz');
    isRemoteSource = true;
    deferFullVolume = false;

    // Host-parsed formats (npy/npz/nrrd/mha/mrc/mgh) ship their NIfTI-shaped
    // header here; the Worker must not try to parse the bytes as NIfTI.
    if (msg.hostParsed) msg.preParsedHeader = msg.header;

    if (msg.validationToken && fileName) {
      broadcastToSliceWorkers({
        type: 'setFileHash',
        fileName,
        fileSize: msg.fileSize || 0,
        identity: `${msg.sourceIdentity || msg.url || fileUrl}|${msg.validationToken || ''}`,
      });
      broadcastToSliceWorkers({
        type: 'invalidateCache',
        fileName,
        fileSize: msg.fileSize || 0,
        validationToken: msg.validationToken,
      });
    }

    if (images.length === 0) {
      images.push({
        header: null,
        data: null,
        min: 0,
        max: 1,
        name: fileName,
        url: fileUrl,
        directUrl: '',
        slope: 1,
        inter: 0,
        colormap: colormap,
        state: 'loading',
        lastAccess: Date.now(),
        preParsedHeader: msg.preParsedHeader || undefined,
      });
      activeImageIdx = 0;
    } else {
      const idx = activeImageIdx;
      images[idx].url = fileUrl;
      images[idx].directUrl = '';
      images[idx].name = fileName;
      images[idx].preParsedHeader = msg.preParsedHeader || undefined;
      activeImageIdx = idx;
    }
    publishPerfMonitor();

    loadingText.textContent = 'Streaming volume...';
    updateProgress(0.02, 'Streaming volume (fast path)...', 'Stream');
    setupInteraction();

    // A tunnel that goes silent must not leave the spinner up: 15s without
    // progress reports back to the host, which resumes the chunked transfer.
    startFastPathWatchdog(msg.loadId || currentLoadId);

    void ensureImageData(activeImageIdx, 'active').catch((err) => {
      if (isAbortError(err)) return;
      clearFastPathWatchdog();
      vscode.postMessage({
        type: 'webviewLog',
        line: `[remote-ssh-http] fast path failed: ${(err as Error)?.message || String(err)}`,
      });
      vscode.postMessage({
        type: 'remoteHttpFallback',
        webviewId: currentWebviewId,
        loadId: msg.loadId || currentLoadId,
        reason: (err as Error)?.message || String(err),
      });
      loadingText.textContent = 'Retrying with chunked transfer...';
      updateProgress(0.02, 'Retrying with chunked transfer...');
    });
    return;
  }

  if (msg.type === 'remoteSliceMode') {
    resetHostSliceState();
    remoteOrthoSeq = 0;

    remotePreviewToken = msg.validationToken || '';
    const dispatchLoadId = msg.loadId || currentLoadId;
    currentLoadId = dispatchLoadId;
    // A cached grid may arrive while the first compressed plane is decoding.
    const loadingImage = images[activeImageIdx];
    if (loadingImage && msg.header) {
      loadingImage.route = routeFromMessage(msg);
      loadingImage.header = msg.header;
      loadingImage.navigation = undefined;
    }
    // Preview and navigation work before any optional full transfer.
    directPreviewReceived = true;
    if (directPreviewTimer) {
      window.clearTimeout(directPreviewTimer);
      directPreviewTimer = null;
    }

    // Compact first image: one gzipped binary frame instead of three Float32
    // planes cloned through the extension host. Decode before the branch that
    // decides between the ready preview and the preview fetch fallback.
    if (msg.previewFrame) {
      try {
        const decoded = await decodePreviewFrame(msg.previewFrame, !!msg.previewFrameGzip);
        msg.header = decoded.header;
        msg.globalMin = decoded.globalMin;
        msg.globalMax = decoded.globalMax;
        msg.slope = decoded.slope;
        msg.inter = decoded.inter;
        msg.sliceIdx = decoded.sliceIdx;
        msg.axialSlice = toFloat32Array(decoded.slices?.axial, 'axial', decoded);
        msg.coronalSlice = toFloat32Array(decoded.slices?.coronal, 'coronal', decoded);
        msg.sagittalSlice = toFloat32Array(decoded.slices?.sagittal, 'sagittal', decoded);
        // Decoding is async (gzip). A new dispatch may have replaced this load
        // while it ran; never let the stale branch clobber its transport.
        if (dispatchLoadId !== currentLoadId) return;
      } catch (err) {
        if (dispatchLoadId !== currentLoadId) return;
        // The host also sends geometry. Retry planes individually before any full-file fallback.
        if (!msg.header) {
          if (msg.hostOnly || viewerConfig.fullVolumePolicy === 'manual') {
            loadingText.textContent = 'Preview unavailable. Reopen to retry.';
            return;
          }
          vscode.postMessage({
            type: 'remoteHttpFallback',
            webviewId: currentWebviewId,
            loadId: dispatchLoadId,
            reason: `preview frame decode failed: ${errorMessage(err)}`,
          });
          return;
        }
        msg.axialSlice = msg.coronalSlice = msg.sagittalSlice = undefined;
      }
    }

    fileUrl = msg.url;
    directUrl = '';
    fileName = msg.fileName || fileName;
    // Prefer host-relayed planes when the host offers them: no dependency on
    // the port-forward accepting connections.
    hostSliceMode = !!msg.hostSlices && !!msg.entryId;
    hostSliceEntryId = hostSliceMode ? String(msg.entryId) : '';
    // Keep the compressed flag truthful instead of assuming raw: formats the
    // host already parsed (npz/npy/...) arrive as raw voxels, while .nii.gz
    // stays compressed for the gzip-aware paths.
    isGzip = msg.isGzip !== undefined ? !!msg.isGzip : !msg.hostParsed && /\.nii\.gz$/i.test(fileName);
    isRemoteSource = true;
    deferFullVolume = true;
    if (msg.fileSize) currentFileSize = msg.fileSize;
    {
      let origin = '(unparsable)';
      try {
        origin = new URL(fileUrl).origin;
      } catch {
        /* keep placeholder */
      }
      const h = msg.header;
      sliceDiag(
        'mode',
        `[slice-mode] gz=${isGzip} size=${msg.fileSize || 0} header=${h ? `${h.nx}x${h.ny}x${h.nz}` : 'none'} url=${origin} route=${fileUrl.includes('/file/') ? 'file' : 'other'} hostParsed=${!!msg.hostParsed} hostSlices=${hostSliceMode ? `entry=${hostSliceEntryId}` : 'no'}`,
        1,
      );
    }
    // Slice mode also supports host-parsed formats: slices come from the
    // remote /slice endpoint and the header is already NIfTI-shaped.
    if (msg.hostParsed) msg.preParsedHeader = msg.header;

    if (msg.validationToken && fileName) {
      broadcastToSliceWorkers({
        type: 'setFileHash',
        fileName,
        fileSize: msg.fileSize || 0,
        identity: `${msg.sourceIdentity || msg.url || fileUrl}|${msg.validationToken || ''}`,
      });
      broadcastToSliceWorkers({
        type: 'invalidateCache',
        fileName,
        fileSize: msg.fileSize || 0,
        validationToken: msg.validationToken,
      });
    }

    const target = images[activeImageIdx];
    if (target) {
      target.route = routeFromMessage(msg);
      target.sourceVersion = msg.validationToken || currentLoadId;
    }
    if (msg.header) {
      seedHostSliceCacheFromPreview(msg);
      showPartialPreviewFromMessage(msg, { fetchMissingSlices: true });
      if (!isGzip) requestNavigationGrid();
      maybeScheduleFullVolume(activeImageIdx);
    } else {
      loadingText.textContent = 'Loading preview...';
      setupInteraction();
      if (msg.hostOnly) {
        loadingText.textContent = 'Host preview unavailable. Reopen to retry.';
        finishHostLoad(dispatchLoadId, new Error('Host preview unavailable'));
        return;
      }
      void fetchPreviewData(fileUrl)
        .then((previewData) => {
          if (currentLoadId !== dispatchLoadId) return;
          if (!previewData?.header) {
            vscode.postMessage({
              type: 'remoteHttpFallback',
              webviewId: currentWebviewId,
              loadId: msg.loadId || currentLoadId,
              reason: 'slice-mode preview unavailable',
            });
            return;
          }
          applyPreviewData(previewData);
          setPrimaryImageFromPreview(previewData);
          updateFileInfo();
          updateSliderValues();
          updateImagePicker();
          renderAllViews();
          loading.style.display = 'none';
          showSliceModeBadge();
          void refreshSlices(['axial', 'coronal', 'sagittal'], false).catch(() => {});
          maybeScheduleFullVolume(activeImageIdx);
        })
        .catch((err) => {
          vscode.postMessage({
            type: 'remoteHttpFallback',
            webviewId: currentWebviewId,
            loadId: msg.loadId || currentLoadId,
            reason: (err as Error)?.message || String(err),
          });
        });
    }
    return;
  }

  if (msg.type === 'previewOrtho') {
    // Reject frames from a superseded load before their sequence number can
    // advance the guard for the new one.
    if (msg.url && msg.url !== fileUrl) return;
    if (msg.validationToken && msg.validationToken !== remotePreviewToken) return;
    const previewSeq = Number(msg.previewSeq) || 0;
    if (previewSeq) {
      if (previewSeq < remoteOrthoSeq) return;
      remoteOrthoSeq = previewSeq;
    }
    if (msg.previewFrame) {
      try {
        const decoded = await decodePreviewFrame(msg.previewFrame, !!msg.previewFrameGzip);
        msg.header = decoded.header;
        msg.globalMin = decoded.globalMin;
        msg.globalMax = decoded.globalMax;
        msg.slope = decoded.slope;
        msg.inter = decoded.inter;
        msg.sliceIdx = decoded.sliceIdx;
        msg.axialSlice = toFloat32Array(decoded.slices?.axial, 'axial', decoded);
        msg.coronalSlice = toFloat32Array(decoded.slices?.coronal, 'coronal', decoded);
        msg.sagittalSlice = toFloat32Array(decoded.slices?.sagittal, 'sagittal', decoded);
        if ((msg.loadId && msg.loadId !== currentLoadId) || (previewSeq && previewSeq < remoteOrthoSeq)) return;
      } catch {
        // A later slice fetch or the next ortho frame will fill the views.
        return;
      }
    }
    seedHostSliceCacheFromPreview(msg, { axialOnly: true });
    applyRemoteOrthoPreview(msg);
    return;
  }

  if (msg.type === 'preview') {
    if (fullVolumeLoaded || timeIdx !== 0 || interactiveAxes.size > 0) return;
    directPreviewReceived = true;
    if (directPreviewTimer) {
      window.clearTimeout(directPreviewTimer);
      directPreviewTimer = null;
    }
    handleDirectPreview(msg);
    return;
  }

  if (msg.type === 'chunkedVolume') {
    // Remote-SSH large-file path: ext host sends the compressed .nii.gz in
    // small bounded chunks to avoid blocking the main thread with one
    // huge postMessage. We feed each chunk to a streaming DecompressionStream
    // and show early preview as soon as enough data is decompressed.
    const foreground = !msg.loadId || msg.loadId === currentLoadId;
    if (foreground) directPreviewReceived = true;
    if (foreground && directPreviewTimer) {
      window.clearTimeout(directPreviewTimer);
      directPreviewTimer = null;
    }
    void handleChunkedVolume(msg);
    return;
  }

  if (msg.type === 'compressedVolume') {
    // Remote-SSH fast path: extension host shipped the COMPRESSED .nii.gz
    // bytes (small) instead of the decompressed volume (large). We
    // decompress locally with the browser-native DecompressionStream,
    // which runs in the renderer's internal thread pool (non-blocking),
    // then reuse handleCachedVolume for rendering. This avoids pushing
    // the full decompressed volume across the SSH tunnel.
    const foreground = !msg.loadId || msg.loadId === currentLoadId;
    if (foreground) directPreviewReceived = true;
    if (foreground && directPreviewTimer) {
      window.clearTimeout(directPreviewTimer);
      directPreviewTimer = null;
    }
    handleChunkedVolume({
      ...msg,
      chunk: msg.compressedData,
      index: 0,
      total: 1,
      isGzip: true,
      fileSize: msg.compressedData.byteLength,
    });
    return;
  }

  if (msg.type === 'cachedVolume') {
    const foreground = !msg.loadId || msg.loadId === currentLoadId;
    if (foreground) directPreviewReceived = true;
    if (foreground && directPreviewTimer) {
      window.clearTimeout(directPreviewTimer);
      directPreviewTimer = null;
    }
    try {
      handleCachedVolume(msg);
    } catch (err) {
      finishHostLoad(msg.loadId || currentLoadId, err);
    }
    return;
  }

  if (msg.type === 'lodData') {
    if (timeIdx === 0 && !interactiveAxes.size && !fullVolumeLoaded) handleLODData(msg);
    return;
  }

  if (msg.type === 'keyboard') {
    handleKeyboardAction(msg.action);
    return;
  }

  if (msg.type === 'headerInfo') {
    updateHeaderPanel(msg.headerInfo);
    return;
  }

  if (msg.type !== 'config') return;
  const configuredAt = performance.now();
  clearPreviousView();
  mipInitialized = false;
  sliceRenderCache.clear();
  slicePainter.clear();
  compareRenderer.clearCaches();

  broadcastToSliceWorkers({ type: 'cancelVolumeLoad', id: 0 });
  fileUrl = msg.fileUrl;
  directUrl = msg.directUrl || '';
  currentWebviewId = msg.webviewId || '';
  currentLoadId = msg.loadId || '';
  for (const [id, t] of transfers) {
    t.abort(makeAbortError());
    transfers.delete(id);
  }
  for (const id of waitingForVolume.keys()) finishHostLoad(id, makeAbortError());
  images.length = 0;
  activeImageIdx = 0;
  timeIdx = 0;
  header = null;
  compareMode = false;
  clearMeasurements();
  // A new dispatch must not inherit
  // the previous image's host-relay routing.
  resetHostSliceState();
  remoteOrthoSeq = 0;
  hostSliceMode = false;
  hostSliceEntryId = '';
  const targetUrl = directUrl || fileUrl;
  if (isWarmupable(targetUrl)) {
    injectPreconnectHint(targetUrl);
    void warmupConnection(targetUrl);
  }
  fileName = msg.fileName;
  isGzip = !msg.hostParsed && fileName.endsWith('.gz');
  isRemoteSource = !!msg.isRemote;
  deferFullVolume = !!msg.deferFullVolume;
  currentFileSize = msg.fileSize || currentFileSize;
  viewerConfig.previewMode = msg.previewMode || viewerConfig.previewMode;
  applyRenderBackend(msg.renderBackend || viewerConfig.renderBackend);
  viewerConfig.renderBackend = msg.renderBackend || viewerConfig.renderBackend;
  viewerConfig.fullVolumePolicy = msg.fullVolumePolicy || viewerConfig.fullVolumePolicy;
  viewerConfig.nativeAcceleration = msg.nativeAcceleration || viewerConfig.nativeAcceleration;
  if (msg.renderMode === 'volume' || msg.renderMode === 'slice') {
    renderMode = msg.renderMode;
    if (renderMode === 'volume') {
      mipInitialized = true;
      // VolumeRaycaster will be initialized lazily in tryUploadVolume3D
    }
  }
  fullVolumeLoaded = false;
  volumeData = null;
  currentSlices.axial = null;
  currentSlices.coronal = null;
  currentSlices.sagittal = null;
  colormap = msg.defaultColormap || 'gray';
  enableLOD = msg.enableLOD !== undefined ? msg.enableLOD : true;

  // Reset LOD state for new volume
  for (const k of Object.keys(lodData)) delete lodData[Number(k)];
  currentLOD.axial = 2;
  currentLOD.coronal = 2;
  currentLOD.sagittal = 2;

  // Send file hash to slice workers for IndexedDB cache key generation
  if (msg.fileName) {
    const fileSize = msg.fileSize || 0;
    broadcastToSliceWorkers({
      type: 'setFileHash',
      fileName: msg.fileName,
      fileSize,
      identity: fileUrl + '|' + (msg.validationToken || currentLoadId),
    });
  }

  // Cache invalidation: if validation token changed, invalidate cached slices
  if (msg.validationToken && msg.fileName) {
    const fileSize = msg.fileSize || 0;
    broadcastToSliceWorkers({
      type: 'invalidateCache',
      fileName: msg.fileName,
      fileSize,
      validationToken: msg.validationToken,
    });
  }

  const cmapSelect = document.getElementById('colormap') as HTMLSelectElement;
  if (cmapSelect && msg.defaultColormap) cmapSelect.value = msg.defaultColormap;
  renderColormapPreview();

  images.push({
    loadId: currentLoadId,
    configuredAt,
    sourceVersion: msg.validationToken || currentLoadId,
    header: null,
    data: null,
    name: fileName,
    url: fileUrl,
    directUrl,
    min: 0,
    max: 1,
    slope: 1,
    inter: 0,
    colormap,
    state: 'loading',
    lastAccess: Date.now(),
  });
  directPreviewReceived = false;
  if (msg.isRemoteSsh) {
    // Remote-SSH: startLocalLoad is dispatching the port-forwarded HTTP
    // fast path ('remoteSshHttp' follows) or, if forwarding failed, the
    // legacy chunked/cached postMessage path. Either message drives the
    // UI from here — no HTTP-preview fallback timer.
    loadingText.textContent = 'Preparing volume stream...';
    updateProgress(0.01, 'Preparing volume stream...');
  } else if (msg.skipHttpFallback) {
    // Host-parsed formats (e.g. .npy) deliver a cachedVolume directly. An
    // HTTP preview fallback would re-download and misparse the file.
    loadingText.textContent = 'Preparing volume stream...';
    updateProgress(0.01, 'Preparing volume stream...');
  } else {
    // Use a shorter timeout for remote files — the Worker's streaming path
    // provides early preview, so we don't need to wait 800ms for the
    // Extension Host preview. For local files, 400ms is still enough.
    const previewTimeout = isRemoteSource ? 300 : 400;
    directPreviewTimer = window.setTimeout(() => {
      directPreviewTimer = null;
      if (!directPreviewReceived) {
        fallbackToHttpPreview();
      }
    }, previewTimeout);
  }
});

function showSliceModeBadge(): void {
  if (!lowResBadge) {
    lowResBadge = document.createElement('div');
    lowResBadge.id = 'lowres-badge';
    lowResBadge.style.cssText =
      'position:fixed;top:12px;right:12px;background:rgba(0,0,0,0.78);color:#ffd54f;padding:6px 12px;border-radius:6px;font-size:12px;font-family:monospace;z-index:9999;pointer-events:none;border:1px solid rgba(255,213,79,0.45);';
    document.body.appendChild(lowResBadge);
  }
  lowResBadge.textContent = 'Preview · ';
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = 'Load full volume';
  button.title = 'Download the complete volume into memory';
  button.style.cssText =
    'pointer-events:auto;color:inherit;background:none;border:0;text-decoration:underline;cursor:pointer;font:inherit;padding:0';
  button.onclick = async () => {
    const img = images[activeImageIdx];
    if (!img) return;
    button.disabled = true;
    button.textContent = 'Loading…';
    try {
      await ensureImageData(activeImageIdx, 'active', 'user');
      if (images[activeImageIdx] === img && img.data) hideLowResBadge();
    } catch (err) {
      if (images[activeImageIdx] === img && !isAbortError(err))
        showToast('Unable to load volume: ' + errorMessage(err));
    } finally {
      button.disabled = false;
      button.textContent = 'Load full volume';
    }
  };
  lowResBadge.append(button);
  lowResBadge.style.display = 'block';
}

function applyRemoteOrthoPreview(msg: PreviewData): void {
  if ((volumeData && fullVolumeLoaded) || (msg.url && msg.url !== fileUrl)) return;
  if (msg.validationToken && msg.validationToken !== remotePreviewToken) return;
  if (timeIdx !== 0) return;
  const hdr = (msg.header || header) as NiiHeader | null;
  if (!hdr) return;
  const active = images[activeImageIdx];
  if (msg.progressGrid && enableLOD && active && !active.navigation && !volumeData) {
    const grid = readNavigationVolume(msg.progressGrid, hdr);
    if (
      grid &&
      grid.rows &&
      grid.rows < grid.outNz &&
      msg.scannedRows &&
      (grid.rows - 1) * grid.factor < msg.scannedRows
    ) {
      active.scanningGrid = grid;
      for (const a of ['coronal', 'sagittal', 'axial'] as const) {
        const shown = currentSlices[a];
        if (a === 'axial' && !interactiveAxes.has(a)) continue;
        if (shown?.index === sliceIdx[a] && shown.time === timeIdx && !shown.scannedRows) continue;
        const preview = navigationSlice(grid, a, sliceIdx[a], timeIdx);
        if (preview) currentSlices[a] = preview;
      }
    }
  }
  const partial = msg.scannedRows && msg.scannedRows < hdr.nz ? msg.scannedRows : undefined;
  if (active && !partial) active.scanningGrid = undefined;
  for (const axis of ['axial', 'coronal', 'sagittal'] as Axis[]) {
    if (interactiveAxes.has(axis)) continue;
    const plane = toFloat32Array(msg[`${axis}Slice`], axis, msg);
    const w = axis === 'sagittal' ? hdr.ny : hdr.nx;
    const h = axis === 'axial' ? hdr.ny : hdr.nz;
    if (plane.length === w * h) {
      sliceIdx[axis] = msg.sliceIdx?.[axis] ?? sliceIdx[axis];
      setCurrentSlice(axis, plane, w, h, 1);
      if (partial && axis !== 'axial' && currentSlices[axis]) {
        currentSlices[axis]!.scannedRows = partial;
        currentSlices[axis]!.approximate = true;
      }
    }
  }
  if (msg.globalMax > msg.globalMin) {
    globalMin = msg.globalMin;
    globalMax = msg.globalMax;
  }
  rememberExactPreview();
  updateSliderValues();
  renderAllViews();
}

// Keep only the planes from one fully resolved, first-frame preview.
// A delayed response must never overwrite a different image or the user's window.
function rememberExactPreview(adjustRange = false): void {
  const img = images[activeImageIdx];
  if (
    img &&
    (['axial', 'coronal', 'sagittal'] as const).every((axis) => {
      const frame = currentSlices[axis];
      return frame?.factor === 1 && !frame.approximate && frame.time === 0 && frame.index === sliceIdx[axis];
    })
  ) {
    if (adjustRange && windowWidth === initialWindowWidth && windowLevel === initialWindowLevel) {
      for (const axis of ['coronal', 'sagittal'] as const) {
        for (const v of currentSlices[axis]!.data) {
          if (!Number.isFinite(v)) continue;
          if (v < globalMin) globalMin = v;
          if (v > globalMax) globalMax = v;
        }
      }
    }
    img.min = globalMin;
    img.max = globalMax;
    img.previewIndex = { ...sliceIdx };
    img.preview = {
      axial: currentSlices.axial!.data,
      coronal: currentSlices.coronal!.data,
      sagittal: currentSlices.sagittal!.data,
    };
  }
}

function showPartialPreviewFromMessage(msg: PreviewData, opts?: { fetchMissingSlices?: boolean }): void {
  if (volumeData && fullVolumeLoaded) return;
  if (msg.deferFullVolume) deferFullVolume = true;

  if (!msg.header) {
    loadingText.textContent = 'Loading volume...';
    updateProgress(0.25, 'Reading volume data...');
    return;
  }

  header = msg.header;
  const hdr = header as NiiHeader;
  computeViewFlips();
  globalMin = msg.globalMin ?? 0;
  globalMax = msg.globalMax ?? 1;
  dataSlope = msg.slope || 1;
  dataInter = msg.inter || 0;
  if (msg.sliceIdx) {
    sliceIdx.axial = msg.sliceIdx.axial ?? 0;
    sliceIdx.coronal = msg.sliceIdx.coronal ?? Math.floor(hdr.ny / 2);
    sliceIdx.sagittal = msg.sliceIdx.sagittal ?? Math.floor(hdr.nx / 2);
  } else {
    sliceIdx.axial = 0;
    sliceIdx.coronal = Math.floor(hdr.ny / 2);
    sliceIdx.sagittal = Math.floor(hdr.nx / 2);
  }

  const axial = toFloat32Array(msg.axialSlice, 'axial', msg);
  const coronal = toFloat32Array(msg.coronalSlice, 'coronal', msg);
  const sagittal = toFloat32Array(msg.sagittalSlice, 'sagittal', msg);

  if (axial.length > 0) {
    setCurrentSlice('axial', axial, hdr.nx, hdr.ny, 1);
    if (globalMax <= globalMin) {
      let mn = Infinity,
        mx = -Infinity;
      for (let i = 0; i < axial.length; i++) {
        if (axial[i] < mn) mn = axial[i];
        if (axial[i] > mx) mx = axial[i];
      }
      if (mn === mx) mx = mn + 1;
      globalMin = mn;
      globalMax = mx;
    }
  }
  if (coronal.length > 0 && sliceHasSignal(coronal)) {
    setCurrentSlice('coronal', coronal, hdr.nx, hdr.nz, 1);
  }
  if (sagittal.length > 0 && sliceHasSignal(sagittal)) {
    setCurrentSlice('sagittal', sagittal, hdr.ny, hdr.nz, 1);
  }

  windowLevel = 0.5;
  windowWidth = 1.0;
  initialWindowWidth = windowWidth;
  initialWindowLevel = windowLevel;

  if (!images[activeImageIdx]) {
    setPrimaryImageFromDirectPreview(msg, axial, coronal, sagittal);
  } else {
    const img = images[activeImageIdx];
    img.header = msg.header;
    img.min = globalMin;
    img.max = globalMax;
    img.slope = dataSlope;
    img.inter = dataInter;
    img.state = 'preview';
    img.previewIndex = { ...sliceIdx };
    img.url = fileUrl;
    img.directUrl = directUrl;
    if (msg.preParsedHeader) img.preParsedHeader = msg.preParsedHeader;
    img.preview = {
      axial,
      coronal: currentSlices.coronal?.data || coronal,
      sagittal: currentSlices.sagittal?.data || sagittal,
    };
  }

  updateFileInfo();
  updateSliderValues();
  updateImagePicker();
  renderAllViews();
  const previewImage = images[activeImageIdx];
  if (axial.length && previewImage?.configuredAt != null) previewImage.previewAt ??= performance.now();
  loading.style.display = 'none';
  updateProgress(0.35, deferFullVolume ? 'Slices on demand' : 'Loading volume...');
  setupInteraction();
  if (headerPanelVisible) updateHeaderPanel();

  if (deferFullVolume) {
    showSliceModeBadge();
    if (opts?.fetchMissingSlices) {
      // Host-relayed gzip slice mode fills coronal/sagittal from the scan's
      // progressive previewOrtho frames. Asking immediately would queue two
      // host requests behind the full gzip scan (handleSlice waits for the
      // seekable cache) and duplicate that preview.
      const awaitOrthoPreview = typeof hostSliceMode !== 'undefined' && hostSliceMode && isGzip;
      if (!awaitOrthoPreview || !currentSlices.axial) {
        const missing: Axis[] = [];
        if (!currentSlices.axial) missing.push('axial');
        if (!currentSlices.coronal) missing.push('coronal');
        if (!currentSlices.sagittal) missing.push('sagittal');
        if (missing.length > 0) {
          const pending = refreshSlices(missing, false);
          if (msg.axialFirst) {
            const img = images[activeImageIdx];
            const load = currentLoadId;
            void pending
              .then(() => {
                if (
                  load !== currentLoadId ||
                  img !== images[activeImageIdx] ||
                  volumeData ||
                  timeIdx !== 0 ||
                  !msg.sliceIdx ||
                  msg.sliceIdx.axial !== sliceIdx.axial ||
                  msg.sliceIdx.coronal !== sliceIdx.coronal ||
                  msg.sliceIdx.sagittal !== sliceIdx.sagittal
                )
                  return;
                const min = globalMin,
                  max = globalMax;
                rememberExactPreview(true);
                if (min !== globalMin || max !== globalMax) renderAllViews();
              })
              .catch(() => {});
          } else void pending.catch(() => {});
        }
      }
    }
  }
}

function handleDirectPreview(msg: PreviewData): void {
  // Remote streaming fast path: Extension Host skipped the preview download
  // because the Worker will stream the remote file directly (overlapping
  // download + decompress + early slice extraction). Start the Worker
  // immediately instead of falling back to the 800ms preview re-fetch.
  if (msg.remoteStreaming === true) {
    if (msg.deferFullVolume) deferFullVolume = true;
    // Cancel the fallback timer — the Worker streaming path will provide
    // early preview, no need for the HTTP preview fallback.
    if (directPreviewTimer) {
      clearTimeout(directPreviewTimer);
      directPreviewTimer = null;
    }
    directPreviewReceived = true;

    const source = currentLoadId;
    publishPerfMonitor();

    loadingText.textContent = 'Streaming from remote...';
    updateProgress(0.02, 'Streaming remote file...', 'Stream');
    setupInteraction();

    if (deferFullVolume) {
      void fetchPreviewData()
        .then((previewData) => {
          if (source !== currentLoadId || fullVolumeLoaded) return;
          if (previewData && previewData.header) {
            applyPreviewData(previewData);
            setPrimaryImageFromPreview(previewData);
            updateFileInfo();
            updateSliderValues();
            updateImagePicker();
            renderAllViews();
            loading.style.display = 'none';
            showSliceModeBadge();
            void refreshSlices(['axial', 'coronal', 'sagittal'], false).catch(() => {});
          }
        })
        .catch(() => {});
      return;
    }

    void ensureImageData(activeImageIdx, 'active').catch((err) => {
      if (!isAbortError(err)) {
        loadingText.textContent = 'Error: ' + errorMessage(err);
      }
    });
    return;
  }

  if (msg.deferFullVolume) deferFullVolume = true;

  // First axial / ortho preview: paint immediately so Remote-SSH users see
  // an image before the full volume (which may never be downloaded).
  if (msg.partialPreview) {
    showPartialPreviewFromMessage(msg, { fetchMissingSlices: deferFullVolume });
    if (!deferFullVolume) maybeScheduleFullVolume(activeImageIdx);
    return;
  }

  header = msg.header;
  computeViewFlips();
  globalMin = msg.globalMin;
  globalMax = msg.globalMax;
  dataSlope = msg.slope || 1;
  dataInter = msg.inter || 0;
  sliceIdx.axial = msg.sliceIdx.axial;
  sliceIdx.coronal = msg.sliceIdx.coronal;
  sliceIdx.sagittal = msg.sliceIdx.sagittal;

  const axial = toFloat32Array(msg.axialSlice, 'axial', msg);
  const coronal = toFloat32Array(msg.coronalSlice, 'coronal', msg);
  const sagittal = toFloat32Array(msg.sagittalSlice, 'sagittal', msg);

  if (axial.length === 0) {
    fallbackToHttpPreview();
    return;
  }

  setCurrentSlice('axial', axial, header!.nx, header!.ny, 1);
  setCurrentSlice('coronal', coronal, header!.nx, header!.nz, 1);
  setCurrentSlice('sagittal', sagittal, header!.ny, header!.nz, 1);

  windowLevel = 0.5;
  windowWidth = 1.0;
  initialWindowWidth = windowWidth;
  initialWindowLevel = windowLevel;

  setPrimaryImageFromDirectPreview(msg, axial, coronal, sagittal);
  updateFileInfo();
  updateSliderValues();
  updateImagePicker();
  renderAllViews();
  loading.style.display = 'none';
  updateProgress(0.5);
  setupInteraction();

  maybeScheduleFullVolume(activeImageIdx);
}

// Host-relayed gzip and uncompressed .nii share one assembler. A background
// load may complete while another image owns the visible canvas.
function handleChunkedVolume(msg: ChunkedVolumeMessage): void {
  const loadId = msg.loadId || currentLoadId;
  const target = images.find((img) => img.loadId === loadId);
  if (target?.data || (target?.route?.hostOnly && !waitingForVolume.has(loadId))) return;
  try {
    let transfer = transfers.get(loadId);
    if (!transfer) {
      const request = waitingForVolume.get(loadId);
      const relayClock = {
        firstChunkAt: performance.now(),
        requestedAt: request?.requestedAt,
        automatic: request?.reason === 'auto',
      };
      const timing = msg.perfExtTiming;
      const url = win.__NII_WORKER_BLOB_URL__ || cachedBlobUrl;
      transfer = new RelaySession(url || undefined, !header && currentLoadId === loadId, (event) => {
        if (transfers.get(loadId) !== transfer) return;
        if (event.type === 'relayPreview') {
          if (loadId === currentLoadId && !header) {
            const h = event.header;
            showPartialPreviewFromMessage({
              header: h,
              axialSlice: event.axial,
              globalMin: 0,
              globalMax: 0,
              slope: h.scl_slope || 1,
              inter: h.scl_inter || 0,
              sliceIdx: { axial: 0, coronal: Math.floor(h.ny / 2), sagittal: Math.floor(h.nx / 2) },
              partialPreview: true,
            });
          }
          return;
        }
        transfers.delete(loadId);
        if (event.type === 'relayError') {
          finishHostLoad(loadId, new Error(event.error));
          return;
        }
        const { header: h, values, min, max } = event;
        try {
          handleCachedVolume(
            {
              loadId,
              header: h,
              voxelData: values,
              voxOffset: 0,
              datatype: h.datatype,
              voxelLength: values.byteLength,
              globalMin: min,
              globalMax: max,
              slope: h.scl_slope || 1,
              inter: h.scl_inter || 0,
              sliceIdx: { axial: Math.floor(h.nz / 2), coronal: Math.floor(h.ny / 2), sagittal: Math.floor(h.nx / 2) },
              relayClock,
              perfExtTiming: { ...timing, isRemoteSSH: true, isGzip: msg.isGzip },
              perfVoxelBytes: values.byteLength,
            },
            values,
          );
        } catch (err) {
          finishHostLoad(loadId, err);
        }
      });
      transfers.set(loadId, transfer);
    }
    const fraction = transfer.push({ ...msg, loadId });
    if (loadId === currentLoadId && transfers.get(loadId) === transfer)
      updateProgress(0.05 + 0.55 * fraction, 'Streaming volume...');
  } catch (err) {
    transfers.get(loadId)?.abort(err);
    transfers.delete(loadId);
    finishHostLoad(loadId, err);
  }
}

// Compute durations using the webview clock only. Transfer and worker decode overlap.
function relayDurations(clock: RelayClock, img: VolumeImage, decodedAt: number, renderAt: number) {
  const { firstChunkAt, requestedAt, automatic } = clock;
  const { configuredAt, previewAt } = img;
  return {
    previewMs: configuredAt != null && previewAt != null ? previewAt - configuredAt : undefined,
    waitMs: requestedAt != null ? firstChunkAt - requestedAt : undefined,
    transferDecodeMs: decodedAt - firstChunkAt,
    requestMs: requestedAt != null ? renderAt - requestedAt : undefined,
    autoMs: automatic && configuredAt != null ? renderAt - configuredAt : undefined,
  };
}

function handleCachedVolume(msg: CachedVolumeMessage, decodedVoxels?: TypedArray): void {
  const receiveTime = performance.now();
  const loadId = msg.loadId || currentLoadId;
  const target = images.find((im) => im.loadId === loadId);
  if (loadId !== currentLoadId && !target) return;
  const data = msg.voxelData;
  const raw =
    data instanceof ArrayBuffer
      ? new Uint8Array(data)
      : ArrayBuffer.isView(data)
        ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
        : Array.isArray(data)
          ? new Uint8Array(new Float32Array(data).buffer)
          : null;
  if (!raw) throw new Error('Missing voxel data');
  const off = data instanceof ArrayBuffer ? (msg.voxOffset ?? 0) : 0;
  const expected = volumeLayout(msg.header, raw.byteLength, off).bytes;
  if (msg.voxelLength !== undefined && msg.voxelLength !== expected)
    throw new Error('Incorrect voxel length for the declared dimensions');
  // The relay has already checked and converted byte order in its worker.
  const decoded = decodedVoxels ?? volumeView(raw, msg.header, off);
  const img: VolumeImage = target ?? {
    loadId,
    header: null,
    data: null,
    min: 0,
    max: 1,
    slope: 1,
    inter: 0,
    name: fileName,
    url: fileUrl,
    directUrl,
    colormap,
    state: 'loading',
    lastAccess: Date.now(),
  };
  Object.assign(img, {
    data: decoded,
    navigation: undefined,
    scanningGrid: undefined,
    header: msg.header,
    min: msg.globalMin,
    max: msg.globalMax,
    slope: msg.slope || 1,
    inter: msg.inter || 0,
    state: 'ready',
    lastAccess: Date.now(),
  });
  if (!target) images.push(img);
  finishHostLoad(loadId);
  if (loadId !== currentLoadId) {
    evictInactiveImageData([images.indexOf(img)]);
    updateImagePicker();
    return;
  }
  activeImageIdx = images.indexOf(img);
  clearFastPathWatchdog();
  const extTiming = msg.perfExtTiming || null;
  const voxelBytes = msg.perfVoxelBytes || 0;
  // A full volume can arrive while Remote-SSH slice streaming is active
  // (background relay). Retire the relay so scrolling switches to the
  // in-memory volume, and keep the slice position the user is looking at
  // instead of jumping to the message's defaults.
  const wasSliceRelay = hostSliceMode && !!header;
  if (hostSliceMode) {
    resetHostSliceState();
    hostSliceMode = false;
    hostSliceEntryId = '';
  }
  deferFullVolume = false;
  const wasPartialPreview = !wasSliceRelay && sliceIdx.axial === 0 && header && header.nz > 1;
  header = msg.header;
  computeViewFlips();
  globalMin = msg.globalMin;
  globalMax = msg.globalMax;
  dataSlope = msg.slope || 1;
  dataInter = msg.inter || 0;
  if (!wasSliceRelay || !header) {
    sliceIdx.axial = msg.sliceIdx.axial;
    sliceIdx.coronal = msg.sliceIdx.coronal;
    sliceIdx.sagittal = msg.sliceIdx.sagittal;

    // If we were showing z=0 preview, navigate to center slice now
    if (wasPartialPreview && header) {
      sliceIdx.axial = Math.floor(header.nz / 2);
      sliceIdx.coronal = Math.floor(header.ny / 2);
      sliceIdx.sagittal = Math.floor(header.nx / 2);
    }
  }

  volumeData = decoded;
  fullVolumeLoaded = true;
  timeIdx = Math.min(timeIdx, Math.max(0, (header.nt || 1) - 1));
  sliceRenderCache.clear();
  compareRenderer.clearCaches();
  sliceGL?.clearVolume3D();
  for (const axis of ['axial', 'coronal', 'sagittal'] as const) {
    webgpuRenderers[axis]?.clearVolume3D();
  }
  totalVolumeBytes = decoded.byteLength;
  sharedBufferBytes = workerCopyBytes = 0;
  tryUploadVolume3D();

  // A background completion must not undo interactive window/level edits.
  if (!wasSliceRelay) {
    windowWidth = initialWindowWidth = 1.0;
    windowLevel = initialWindowLevel = 0.5;
  }

  const wwSlider = document.getElementById('ww-slider') as HTMLInputElement;
  const wlSlider = document.getElementById('wl-slider') as HTMLInputElement;
  if (wwSlider) wwSlider.value = String(Math.round(windowWidth * 100));
  if (wlSlider) wlSlider.value = String(Math.round(windowLevel * 100));

  evictInactiveImageData([activeImageIdx]);
  publishPerfMonitor();

  updateFileInfo();
  updateSliderValues();
  updateImagePicker();
  renderAllViews();
  loading.style.display = 'none';
  updateProgress(1.0);
  setupInteraction();
  if (volumeData) hideLowResBadge();

  if (headerPanelVisible) updateHeaderPanel();

  if (!volumeData) {
    maybeScheduleFullVolume(activeImageIdx);
  }

  // Draw calls have returned. Neither IPC before receipt nor display compositing
  // can be inferred from the setup interval.
  if (extTiming) {
    const renderAt = performance.now();
    vscode.postMessage({
      type: 'perfReport',
      voxelBytes,
      isGzip: !!extTiming.isGzip,
      format: img.preParsedHeader ? img.name.match(/\.[a-z0-9]{1,8}$/i)?.[0].toLowerCase() : undefined,
      viewSetupMs: renderAt - receiveTime,
      relay: msg.relayClock ? relayDurations(msg.relayClock, img, receiveTime, renderAt) : undefined,
      ext: extTiming,
    });
  }
  // Don't count idle time if this image is later evicted and reloaded.
  img.configuredAt = img.previewAt = undefined;
}

function handleLODData(msg: LodDataMessage): void {
  if (!enableLOD || !header) return;
  const level = msg.level as number;

  // LOD0 means full volume is ready — upgrade all axes to LOD0
  if (level === 0) {
    // Full volume data is already available via volumeData
    // Just upgrade current LOD and re-render
    for (const axis of ['axial', 'coronal', 'sagittal'] as const) {
      if (currentLOD[axis] > 0) {
        currentLOD[axis] = 0;
      }
    }
    renderAllViews();
    return;
  }

  // Store LOD slice data
  if (!lodData[level]) {
    lodData[level] = { axial: null, coronal: null, sagittal: null };
  }
  const ld = lodData[level];

  if (msg.axial && msg.axialW && msg.axialH) {
    ld.axial = {
      data:
        msg.axial instanceof ArrayBuffer
          ? new Float32Array(msg.axial)
          : Array.isArray(msg.axial)
            ? new Float32Array(msg.axial)
            : new Float32Array(0),
      w: msg.axialW,
      h: msg.axialH,
    };
  }
  if (msg.coronal && msg.coronalW && msg.coronalH) {
    ld.coronal = {
      data:
        msg.coronal instanceof ArrayBuffer
          ? new Float32Array(msg.coronal)
          : Array.isArray(msg.coronal)
            ? new Float32Array(msg.coronal)
            : new Float32Array(0),
      w: msg.coronalW,
      h: msg.coronalH,
    };
  }
  if (msg.sagittal && msg.sagittalW && msg.sagittalH) {
    ld.sagittal = {
      data:
        msg.sagittal instanceof ArrayBuffer
          ? new Float32Array(msg.sagittal)
          : Array.isArray(msg.sagittal)
            ? new Float32Array(msg.sagittal)
            : new Float32Array(0),
      w: msg.sagittalW,
      h: msg.sagittalH,
    };
  }

  // If volumeData is not yet loaded, show LOD data immediately
  if (!volumeData) {
    for (const axis of ['axial', 'coronal', 'sagittal'] as const) {
      if (ld[axis] && currentLOD[axis] > level) {
        currentLOD[axis] = level;
      }
    }
    renderAllViews();
  }
}

function scheduleLODUpgrade(axis: Axis): void {
  if (!enableLOD || volumeData || interactiveAxes.has(axis)) return;
  lastScrollTime = Date.now();

  // While scrolling, stay at LOD2
  if (currentLOD[axis] > 2) {
    currentLOD[axis] = 2;
    updateSingleView(axis);
  }

  // Clear any pending upgrade timer
  if (lodUpgradeTimer) {
    window.clearTimeout(lodUpgradeTimer);
    lodUpgradeTimer = null;
  }

  // After 300ms of no scrolling, upgrade to LOD1
  lodUpgradeTimer = window.setTimeout(() => {
    const elapsed = Date.now() - lastScrollTime;
    if (elapsed < 280) return; // still scrolling

    if (!volumeData && currentLOD[axis] > 1 && lodData[1]?.[axis]) {
      currentLOD[axis] = 1;
      updateSingleView(axis);
      // Apply cross-fade transition
      applyLODTransition(axis);
    }

    // After 1000ms total of no scrolling, upgrade to LOD0
    lodUpgradeTimer = window.setTimeout(() => {
      const elapsed2 = Date.now() - lastScrollTime;
      if (elapsed2 < 980) return;

      if (!volumeData && currentLOD[axis] > 0) {
        currentLOD[axis] = 0;
        updateSingleView(axis);
        applyLODTransition(axis);
      }
      lodUpgradeTimer = null;
    }, 700);
  }, 300);
}

function applyLODTransition(axis: Axis): void {
  const canvas = canvases[axis];
  if (!canvas) return;
  canvas.style.transition = 'opacity 0.2s ease-in-out';
  canvas.style.opacity = '0.7';
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      canvas.style.opacity = '1';
      setTimeout(() => {
        canvas.style.transition = '';
      }, 200);
    });
  });
}

function setPrimaryImageFromDirectPreview(
  msg: PreviewData,
  axial: Float32Array,
  coronal: Float32Array,
  sagittal: Float32Array,
): void {
  images[activeImageIdx] = {
    ...images[activeImageIdx],
    header: msg.header,
    data: null,
    min: msg.globalMin,
    max: msg.globalMax,
    name: fileName,
    url: fileUrl,
    directUrl: directUrl,
    slope: msg.slope || 1,
    inter: msg.inter || 0,
    colormap: colormap,
    preview: { axial, coronal, sagittal },
    state: 'preview',
    lastAccess: Date.now(),
    preParsedHeader: msg.preParsedHeader || undefined,
  };
  publishPerfMonitor();
}

async function fallbackToHttpPreview(): Promise<void> {
  const source = currentLoadId;
  try {
    loadingText.textContent = 'Loading preview...';
    updateProgress(0.01, 'Fetching preview...', 'Preview');

    await ensureAllSliceWorkers();
    if (source !== currentLoadId || fullVolumeLoaded) return;
    if (slicePool) {
      slicePool.setErrorHandler((err) => {
        loadingText.textContent = 'Worker error: ' + (err.message || 'unknown');
      });
    }

    try {
      const previewData = await fetchPreviewData();
      if (source !== currentLoadId || fullVolumeLoaded) return;
      if (previewData && previewData.header && previewData.slices) {
        applyPreviewData(previewData);
        setPrimaryImageFromPreview(previewData);
        updateFileInfo();
        updateSliderValues();
        updateImagePicker();
        renderAllViews();
        loading.style.display = 'none';
        updateProgress(0.5);
        setupInteraction();
        maybeScheduleFullVolume(activeImageIdx);
        return;
      }
    } catch {
      /* optional preview path unavailable */
    }

    if (source !== currentLoadId || fullVolumeLoaded) return;
    if (viewerConfig.fullVolumePolicy === 'manual' && isRemoteSource) {
      showSliceModeBadge();
      loadingText.textContent = 'Preview unavailable. Load the full volume to continue.';
      return;
    }
    await ensureImageData(activeImageIdx, 'active', 'auto');
  } catch (err) {
    if (source === currentLoadId && !fullVolumeLoaded && !isAbortError(err))
      loadingText.textContent = 'Error: ' + errorMessage(err);
  }
}

function showLowResBadge(factor: number) {
  isLowResPreview = true;
  lowResFactor = factor;
  if (!lowResBadge) {
    lowResBadge = document.createElement('div');
    lowResBadge.id = 'lowres-badge';
    lowResBadge.style.cssText =
      'position:fixed;top:12px;right:12px;background:rgba(0,0,0,0.78);color:#ffd54f;padding:6px 12px;border-radius:6px;font-size:12px;font-family:monospace;z-index:9999;pointer-events:none;border:1px solid rgba(255,213,79,0.45);';
    document.body.appendChild(lowResBadge);
  }
  const denom = factor * factor * factor;
  lowResBadge.textContent = `低分辨率预览 (1/${denom} 数据) · 正在加载完整分辨率…`;
  lowResBadge.style.display = 'block';
}

function hideLowResBadge() {
  isLowResPreview = false;
  if (lowResBadge) lowResBadge.style.display = 'none';
}

function updateProgress(value: number, text?: string, detail?: string) {
  progress.style.width = `${Math.min(100, value * 100)}%`;
  if (text !== undefined) loadingText.textContent = text;
  if (detail !== undefined) loadingDetail.textContent = detail;
}

function clearPreviousView() {
  cancelProjection();
  pendingAxisRenders.clear();
  for (const k of Object.keys(lodData)) delete lodData[Number(k)];
  currentLOD.axial = currentLOD.sagittal = currentLOD.coronal = 2;
  if (lodUpgradeTimer !== null) window.clearTimeout(lodUpgradeTimer);
  lodUpgradeTimer = null;
  for (const axis of ['axial', 'sagittal', 'coronal', 'mip'] as const) {
    const canvas = canvases[axis];
    canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
  }
  const coord = document.getElementById('coord-info');
  if (coord) coord.textContent = '';
  drawMeasurements([], highContrastPreferred);
  measureClickPending = measureDragStart = null;
}
function exitCompareMode() {
  if (!compareMode) return;
  compareMode = false;
  compareLayout = 'overlay';
  const button = document.getElementById('btn-compare');
  if (button) {
    button.classList.remove('active');
    button.textContent = '⊞ Compare';
  }
  const controls = document.getElementById('overlay-controls');
  if (controls) controls.style.display = 'none';
}

function rememberTime() {
  if (images[activeImageIdx]) images[activeImageIdx].time = timeIdx;
}
function routeFromMessage(m: {
  entryId?: string;
  hostOnly?: boolean;
  validationToken?: string;
  isGzip?: boolean;
  fileSize?: number;
  sourceIdentity?: string;
  url?: string;
  loadId?: string;
}) {
  return {
    entryId: m.entryId || '',
    hostOnly: !!m.hostOnly,
    token: m.validationToken || '',
    gzip: !!m.isGzip,
    fileSize: m.fileSize || 0,
    identity: (m.sourceIdentity || m.url || '') + '|' + (m.validationToken || m.loadId),
  };
}
async function switchToImage(idx: number, saveTime = true) {
  if (idx < 0 || idx >= images.length) return;

  cancelInactiveHostTransfers(images[idx].loadId);
  const prevHeader = header;
  const prevSliceIdx = { ...sliceIdx };

  if (saveTime) rememberTime();
  exitCompareMode();
  clearPreviousView();
  resetHostSliceState();
  activeImageIdx = idx;
  const img = images[idx];
  currentLoadId = img.loadId || '';
  timeIdx = img.time || 0;
  fileUrl = img.url;
  directUrl = img.directUrl;
  const route = img.route;
  hostSliceEntryId = route?.entryId || '';
  hostSliceMode = !!hostSliceEntryId && !img.data;
  deferFullVolume = hostSliceMode;
  currentFileSize = route?.fileSize || 0;
  isGzip = route?.gzip ?? /\.gz$/i.test(img.name);
  remotePreviewToken = route?.token || '';
  remoteOrthoSeq = 0;
  currentSlices.axial = currentSlices.coronal = currentSlices.sagittal = null;
  broadcastToSliceWorkers({
    type: 'setFileHash',
    fileName: img.name,
    fileSize: currentFileSize,
    identity: route?.identity || img.url + '|' + img.sourceVersion,
  });
  if (!img.header) {
    volumeData = null;
    header = null;
    fullVolumeLoaded = false;
    volumeRaycaster?.clearVolume();
    loading.style.display = 'flex';
    if (img.state === 'error') {
      updateProgress(0, 'Error loading ' + img.name + '. Reopen to retry.');
      return;
    }
    updateProgress(0, 'Loading ' + img.name + '...');
    if (route?.hostOnly || img.state === 'loading') return;
  }
  applyImageState(img, true);
  loading.style.display = 'none';
  hideLowResBadge();
  if (!img.data) showSliceModeBadge();

  if (header) {
    if (prevHeader && images.length > 1) {
      const [wx, wy, wz] = voxelToWorld(prevHeader, prevSliceIdx.sagittal, prevSliceIdx.coronal, prevSliceIdx.axial);
      const [vx, vy, vz] = worldToVoxel(header, wx, wy, wz);
      sliceIdx.sagittal = Math.max(0, Math.min(header.nx - 1, Math.round(vx)));
      sliceIdx.coronal = Math.max(0, Math.min(header.ny - 1, Math.round(vy)));
      sliceIdx.axial = Math.max(0, Math.min(header.nz - 1, Math.round(vz)));
    } else {
      sliceIdx.axial = Math.min(sliceIdx.axial, header.nz - 1);
      sliceIdx.coronal = Math.min(sliceIdx.coronal, header.ny - 1);
      sliceIdx.sagittal = Math.min(sliceIdx.sagittal, header.nx - 1);
    }
  }
  viewState.axial = { zoom: 1, panX: 0, panY: 0 };
  viewState.coronal = { zoom: 1, panX: 0, panY: 0 };
  viewState.sagittal = { zoom: 1, panX: 0, panY: 0 };
  viewState.mip = { rot: MIP_IDENTITY.slice() };
  if (!img.data) {
    requestNavigationGrid();
    if (
      img.previewIndex &&
      timeIdx === 0 &&
      img.previewIndex.axial === sliceIdx.axial &&
      img.previewIndex.coronal === sliceIdx.coronal &&
      img.previewIndex.sagittal === sliceIdx.sagittal
    )
      primeSliceFramesFromPreview(img);
    void refreshSlices(['axial', 'coronal', 'sagittal'], true).catch(() => {});
  }

  initialWindowWidth = windowWidth;
  initialWindowLevel = windowLevel;

  const cmapSelect = document.getElementById('colormap') as HTMLSelectElement;
  const overlayCmapSelect = document.getElementById('overlay-colormap') as HTMLSelectElement;
  if (cmapSelect && images[activeImageIdx]) {
    cmapSelect.value = images[activeImageIdx].colormap;
    colormap = images[activeImageIdx].colormap;
  }
  if (overlayCmapSelect && cmpImg(1)) {
    overlayCmapSelect.value = cmpImg(1)!.colormap;
  }
  renderColormapPreview();

  updateFileInfo();
  updateSliderValues();
  updateImagePicker();
  renderAllViews();
  if (!img.data) {
    maybeScheduleFullVolume(idx);
  } else {
    scheduledActiveIndex = null;
    if (activeLoadDebounceTimer) {
      window.clearTimeout(activeLoadDebounceTimer);
      activeLoadDebounceTimer = null;
    }
    publishPerfMonitor();
    // Image is ready — speculatively preload the next one in the background
    scheduleNextImagePreload(idx);
  }
}

function updateImagePicker() {
  const picker = document.getElementById('image-list');
  if (!picker) return;
  if (!thumbnailObserver && 'IntersectionObserver' in window) {
    thumbnailObserver = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          const canvas = entry.target as HTMLCanvasElement;
          const index = Number(canvas.dataset.imageIdx || '-1');
          if (index >= 0 && images[index]) {
            renderThumbnail(canvas, images[index]);
          }
          thumbnailObserver?.unobserve(canvas);
        }
      },
      { root: picker, rootMargin: '48px' },
    );
  }
  picker.innerHTML = '';
  images.forEach((img, idx) => {
    const item = document.createElement('div');
    item.className = 'image-item' + (idx === activeImageIdx ? ' active' : '');

    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.className = 'image-item-cmp';
    cb.checked = !!img.selected;
    cb.title = 'Select for compare (exactly two)';
    cb.style.margin = '0 6px 0 2px';
    cb.style.flexShrink = '0';
    cb.style.cursor = 'pointer';
    cb.addEventListener('click', (e) => e.stopPropagation());
    cb.addEventListener('change', () => {
      if (cb.checked && images.filter((im) => im.selected).length >= 2) {
        cb.checked = false;
        showToast('Cannot compare more than two images.');
        return;
      }
      img.selected = cb.checked;
    });
    item.appendChild(cb);

    const thumb = document.createElement('div');
    thumb.className = 'image-item-thumb';
    const thumbCanvas = document.createElement('canvas');
    thumb.appendChild(thumbCanvas);
    item.appendChild(thumb);

    const name = document.createElement('span');
    name.className = 'image-item-name';
    name.textContent = img.align ? `${img.name} ⇄` : img.name;
    name.title = img.align
      ? `${img.name} — aligned to ${img.align.ref} (stored transform, original data untouched)`
      : img.name;
    item.appendChild(name);

    if (images.length > 1) {
      const remove = document.createElement('div');
      remove.className = 'image-item-remove';
      remove.textContent = '×';
      remove.title = 'Remove image';
      remove.addEventListener('click', (e) => {
        e.stopPropagation();
        if (images.length > 1) {
          const removed = images[idx];
          if (removed.loadId) {
            transfers.get(removed.loadId)?.abort(makeAbortError());
            transfers.delete(removed.loadId);
            finishHostLoad(removed.loadId, makeAbortError());
          }
          if (removed.loadId) vscode.postMessage({ type: 'releaseImage', loadId: removed.loadId });
          rememberTime();
          images.splice(idx, 1);
          if (idx < activeImageIdx) activeImageIdx--;
          compareRenderer.clearCaches();
          exitCompareMode();
          if (activeImageIdx >= images.length) activeImageIdx = images.length - 1;
          void switchToImage(activeImageIdx, false);
        }
      });
      item.appendChild(remove);
    }

    item.addEventListener('click', () => void switchToImage(idx));
    picker.appendChild(item);
    thumbCanvas.dataset.imageIdx = String(idx);
    if (idx === activeImageIdx || idx < 3 || !thumbnailObserver) {
      const renderThumb = () => renderThumbnail(thumbCanvas, img);
      if ('requestIdleCallback' in window) {
        win.requestIdleCallback?.(renderThumb, { timeout: 120 });
      } else {
        globalThis.setTimeout(renderThumb, 0);
      }
    } else {
      thumbnailObserver.observe(thumbCanvas);
    }
  });
}

function renderThumbnail(canvas: HTMLCanvasElement, img: VolumeImage) {
  if (!img.header) return;
  const { nx, ny, nz } = img.header;
  const slice = img.preview?.axial ? new Float32Array(img.preview.axial) : new Float32Array(nx * ny);
  if (!img.preview?.axial && img.data) {
    const sliceIdx = Math.floor(nz / 2);
    const base = sliceIdx * nx * ny;
    const s = img.slope,
      t = img.inter;
    const needScale = s !== 1 || t !== 0;
    if (needScale) {
      for (let i = 0; i < nx * ny; i++) slice[i] = img.data[base + i] * s + t;
    } else {
      for (let i = 0; i < nx * ny; i++) slice[i] = img.data[base + i];
    }
  }

  const dpr = 2;
  canvas.width = 32 * dpr;
  canvas.height = 32 * dpr;
  const ctx = canvas.getContext('2d')!;
  ctx.imageSmoothingEnabled = false;

  const w = nx,
    h = ny;
  const imgData = ctx.createImageData(w, h);
  const pixels = imgData.data;
  const cmapFn = COLORMAPS[img.colormap] || COLORMAPS.gray;
  const lo = windowLevel - windowWidth * 0.5;
  const hi = windowLevel + windowWidth * 0.5;
  const range = hi - lo || 1;
  const dataRange = img.max - img.min || 1;

  for (let i = 0; i < w * h; i++) {
    const norm = (slice[i] - img.min) / dataRange;
    const t = Math.round(Math.max(0, Math.min(1, (norm - lo) / range)) * 255) / 255;
    const [r, g, b] = cmapFn(t);
    const idx = i * 4;
    pixels[idx] = r;
    pixels[idx + 1] = g;
    pixels[idx + 2] = b;
    pixels[idx + 3] = 255;
  }

  const tc = document.createElement('canvas');
  tc.width = w;
  tc.height = h;
  const tctx = tc.getContext('2d')!;
  tctx.putImageData(imgData, 0, 0);

  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.save();
  ctx.translate(0, canvas.height);
  ctx.scale((32 * dpr) / w, (-32 * dpr) / h);
  ctx.drawImage(tc, 0, 0);
  ctx.restore();
}

function primeSliceFramesFromPreview(img: VolumeImage): void {
  if (!img.preview) return;
  setCurrentSlice('axial', new Float32Array(img.preview.axial), img.header!.nx, img.header!.ny, 1);
  setCurrentSlice('coronal', new Float32Array(img.preview.coronal), img.header!.nx, img.header!.nz, 1);
  setCurrentSlice('sagittal', new Float32Array(img.preview.sagittal), img.header!.ny, img.header!.nz, 1);
}

async function loadNewImage(url: string, name: string, _gz: boolean, _remote?: boolean, newDirectUrl?: string) {
  rememberTime();
  volumeRaycaster?.clearVolume();
  sliceGL?.clearVolume3D();
  hideLowResBadge();
  exitCompareMode();
  clearPreviousView();
  sliceRenderCache.clear();
  directUrl = newDirectUrl || '';
  fileUrl = url;
  fileName = name;
  isGzip = !!_gz;
  isRemoteSource = !!_remote;
  timeIdx = 0;
  volumeData = null;
  header = null;
  fullVolumeLoaded = false;
  currentSlices.axial = currentSlices.coronal = currentSlices.sagittal = null;
  loading.style.display = 'flex';
  updateProgress(0, 'Loading ' + name + '...');
  activeImageIdx = images.length;
  images.push({
    loadId: currentLoadId,
    header: null,
    data: null,
    min: 0,
    max: 1,
    name,
    url,
    directUrl: directUrl,
    slope: 1,
    inter: 0,
    colormap: colormap,
    state: 'loading',
    lastAccess: Date.now(),
  });
  updateImagePicker();
}

const interactionHost: InteractionHost = {
  get header() {
    return header;
  },
  get images() {
    return images;
  },
  get sliceIdx() {
    return sliceIdx;
  },
  get viewState() {
    return viewState;
  },
  get measurements() {
    return measurements;
  },
  get canvases() {
    return canvases;
  },
  get viewFlips() {
    return viewFlips;
  },
  get currentSlices() {
    return currentSlices;
  },
  get fullVolumeLoaded() {
    return fullVolumeLoaded;
  },
  get volumeData() {
    return volumeData;
  },
  get dataSlope() {
    return dataSlope;
  },
  get dataInter() {
    return dataInter;
  },
  get perfProfile() {
    return perfProfile;
  },
  get registration() {
    return registration;
  },
  get compareRenderer() {
    return compareRenderer;
  },
  get maximizedView() {
    return maximizedView;
  },
  get mipIdentity() {
    return MIP_IDENTITY;
  },
  get interactionInitialized() {
    return interactionInitialized;
  },
  set interactionInitialized(v) {
    interactionInitialized = v;
  },
  get windowWidth() {
    return windowWidth;
  },
  set windowWidth(v) {
    windowWidth = v;
  },
  get windowLevel() {
    return windowLevel;
  },
  set windowLevel(v) {
    windowLevel = v;
  },
  get colormap() {
    return colormap;
  },
  set colormap(v) {
    colormap = v;
  },
  get compareMode() {
    return compareMode;
  },
  set compareMode(v) {
    compareMode = v;
  },
  get compareLayout() {
    return compareLayout;
  },
  set compareLayout(v) {
    compareLayout = v;
  },
  get compareIdxA() {
    return compareIdxA;
  },
  set compareIdxA(v) {
    compareIdxA = v;
  },
  get compareIdxB() {
    return compareIdxB;
  },
  set compareIdxB(v) {
    compareIdxB = v;
  },
  get overlayOpacity() {
    return overlayOpacity;
  },
  set overlayOpacity(v) {
    overlayOpacity = v;
  },
  get crosshairVisible() {
    return crosshairVisible;
  },
  set crosshairVisible(v) {
    crosshairVisible = v;
  },
  get measureMode() {
    return measureMode;
  },
  set measureMode(v) {
    measureMode = v;
  },
  get measureDragStart() {
    return measureDragStart;
  },
  set measureDragStart(v) {
    measureDragStart = v;
  },
  get measureClickPending() {
    return measureClickPending;
  },
  set measureClickPending(v) {
    measureClickPending = v;
  },
  get activeImageIdx() {
    return activeImageIdx;
  },
  set activeImageIdx(v) {
    if (images[v]) activateReference(images[v]);
  },
  get timeIdx() {
    return timeIdx;
  },
  set timeIdx(v) {
    if (v === timeIdx) return;
    timeIdx = v;
    if (mipInitialized) {
      cancelProjection();
      const canvas = canvases.mip;
      canvas.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
    }
    requestNavigationGrid();
    if (!volumeData && !images[activeImageIdx]?.navigation && hostSliceMode) {
      const label = canvases.mip.parentElement?.querySelector('.vi');
      if (label) label.textContent = enableLOD ? 'Waiting for 3D preview · click to load' : 'Click to load 3D';
    }
    measureClickPending = measureDragStart = null;
    if (header && volumeData && renderMode === 'volume' && volumeRaycaster && volumeHasTimepoint(v)) {
      const { nx, ny, nz } = header,
        n = nx * ny * nz;
      volumeRaycaster.uploadVolume(volumeData.subarray(v * n, (v + 1) * n), nx, ny, nz, dataSlope, dataInter, [
        header.dx,
        header.dy,
        header.dz,
      ]);
    }
  },
  get headerPanelVisible() {
    return headerPanelVisible;
  },
  set headerPanelVisible(v) {
    headerPanelVisible = v;
  },
  get sidebarCollapsed() {
    return sidebarCollapsed;
  },
  set sidebarCollapsed(v) {
    sidebarCollapsed = v;
  },
  get sidebarWidth() {
    return sidebarWidth;
  },
  set sidebarWidth(v) {
    sidebarWidth = v;
  },
  get highContrastPreferred() {
    return highContrastPreferred;
  },
  set highContrastPreferred(v) {
    highContrastPreferred = v;
  },
  get focusedCanvas() {
    return focusedCanvas;
  },
  set focusedCanvas(v) {
    focusedCanvas = v;
  },
  get mipInitialized() {
    return mipInitialized;
  },
  set mipInitialized(v) {
    mipInitialized = v;
  },
  get activeLoadDebounceTimer() {
    return activeLoadDebounceTimer;
  },
  set activeLoadDebounceTimer(v) {
    activeLoadDebounceTimer = v;
  },
  get scheduledActiveIndex() {
    return scheduledActiveIndex;
  },
  set scheduledActiveIndex(v) {
    scheduledActiveIndex = v;
  },
  postMessage(message: unknown) {
    vscode.postMessage(message);
  },
  initTooltipSystem,
  initWasmBindings,
  showToast,
  renderAllViews,
  validateWindowLevel,
  a11yAnnounce,
  renderColormapPreview,
  autoContrast,
  resetViews,
  ensureImageData: (index, priority) => ensureImageData(index, priority, 'user'),
  cmpImg,
  updateImagePicker,
  updateFileInfo,
  updateSliderValues,
  applyImageState,
  updateCoordInfoFromCenter,
  clearMeasurements,
  updateHeaderPanel,
  toggleMaximize,
  validateSliceIndex,
  onUserScrollSlices,
  scheduleSingleViewRender,
  volumeHasTimepoint,
  refreshSlices,
  scheduleLODUpgrade,
  computeRoiArea,
  computeLineDistance,
  updateSingleView,
  getAxisGeometry,
  paintMIP,
  scheduleMIPRender,
  setupVolumeInteraction,
  handleKeyboardAction,
  drawMeasurements: paintMeasurements,
  computeFlipsForHeader,
  voxelToWorld,
  worldToVoxel,
  rotAxisAngle,
  mul3,
};

// Tooltip system: data-tip based, inspired by Project_Manager
function setupInteraction() {
  setupInteractionImpl(interactionHost);
}
