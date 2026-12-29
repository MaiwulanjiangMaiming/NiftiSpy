import * as fs from 'fs';
import { readResidentGzip, type ReserveMemory, type ResidentGzip } from './residentGzip';
import { basename } from 'path';
import { serialize, deserialize } from 'v8';
import { createHash } from 'crypto';
import { parseNiiHeaderQuick, timepointByteOffset, type NiiHeader } from '../nifti/headerParser';
import { decodeVoxel, extractAxialSliceFromRange, extractLocalSlice } from '../nifti/sliceExtractor';
import { GzipIndex } from './gzipIndex';
import { unpackGzipToCache, persistGzipPreview, pinGzipCache, GzipCacheOptions } from './gzipUnpack';
import { readLocalFilePartial } from './fileReader';

export const GZIP_LOD_FACTOR = 8;
const MAX_LOD_BYTES = 3 * 1024 ** 2;

// Sample from voxel (0,0,0) of the first frame. Keep the original floor
// convention so any power-of-two level can be coarsened without re-sampling.
export function lodFactorFor(h: NiiHeader): number {
  for (const f of [2, 4, GZIP_LOD_FACTOR, 16, 32]) {
    const n = (v: number) => Math.max(1, Math.floor(v / f));
    if (4 * n(h.nx) * n(h.ny) * n(h.nz) <= MAX_LOD_BYTES) return f;
  }
  return 0;
}

function lodHeader(h: NiiHeader, factor: number, nx: number, ny: number, nz: number): NiiHeader {
  const scale = (row: number[]) => row.map((v, i) => (i < 3 ? v * factor : v));
  const dx = h.dx * factor,
    dy = h.dy * factor,
    dz = h.dz * factor;
  return {
    ...h,
    nx,
    ny,
    nz,
    nt: 1,
    ndim: 3,
    dx,
    dy,
    dz,
    pixDims: [dx, dy, dz],
    totalVoxels3D: nx * ny * nz,
    sliceSizeXY: nx * ny,
    volumeBytes: nx * ny * nz * 4,
    datatype: 16,
    bytesPerVoxel: 4,
    bitpix: 32,
    voxOffset: 0,
    scl_slope: 1,
    scl_inter: 0,
    srow_x: scale(h.srow_x),
    srow_y: scale(h.srow_y),
    srow_z: scale(h.srow_z),
    ...(h.sform ? { sform: h.sform.map(scale) } : {}),
  };
}

export interface GzipOrthoPreview {
  scannedRows?: number;
  progressGrid?: ReturnType<typeof scanNavigationPrefix>;
  gridOnly?: boolean;
  header: NiiHeader;
  axial: Float32Array;
  coronal: Float32Array;
  sagittal: Float32Array;
  min: number;
  max: number;
  sliceIdx: { axial: number; coronal: number; sagittal: number };
  slope: number;
  inter: number;
}

export interface GzipLodVolume {
  header: NiiHeader;
  factor: number;
  volume: Float32Array;
  outNx: number;
  outNy: number;
  outNz: number;
  min: number;
  max: number;
}

/**
 * Interactive orthogonal preview, drawn only from completed z rows.
 * Subsample the existing grid in RAM without a second file pass.
 * Keep this message small next to the bulk download on a narrow link.
 */
export function scanNavigationPrefix(lod: GzipLodVolume, scannedRows: number, early = false) {
  for (let stride = 1; lod.factor * stride <= 32; stride *= 2) {
    const factor = lod.factor * stride;
    const outNx = Math.max(1, Math.floor(lod.outNx / stride));
    const outNy = Math.max(1, Math.floor(lod.outNy / stride));
    const outNz = Math.max(1, Math.floor(lod.outNz / stride));
    const rows = Math.min(outNz, Math.ceil(scannedRows / factor));
    if (rows < 1 || rows >= outNz) return;
    if (4 * outNx * outNy * rows > (early ? 96 : 192) * 1024) continue;
    const data = new Float32Array(outNx * outNy * rows);
    for (let z = 0, k = 0; z < rows; z++)
      for (let y = 0; y < outNy; y++) {
        const base = (z * stride * lod.outNy + y * stride) * lod.outNx;
        for (let x = 0; x < outNx; x++) data[k++] = lod.volume[base + x * stride];
      }
    return { factor, outNx, outNy, outNz, rows, data: data.buffer };
  }
}

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (err: Error) => void;
}

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (err: Error) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function scanStamp(st: fs.Stats): string {
  return [st.dev, st.ino, st.size, st.mtimeMs, st.ctimeMs].join(':');
}

/** One shared scan publishes useful previews and prepares seekable remote reads. */
export class GzipScanSession {
  header: NiiHeader | null = null;
  axial0: Float32Array | null = null;
  coronal: Float32Array | null = null;
  sagittal: Float32Array | null = null;
  lod: GzipLodVolume | null = null;
  index: GzipIndex | null = null;
  unpackPath: string | null = null;
  private resident?: ResidentGzip;
  get residentData(): Uint8Array | undefined {
    return this.resident?.data;
  }
  private releaseResident() {
    this.resident?.release();
    this.resident = undefined;
  }
  readonly z0: Promise<GzipOrthoPreview>;
  readonly ortho: Promise<GzipOrthoPreview>;
  readonly done: Promise<GzipIndex | null>;
  private readonly z0Defer = deferred<GzipOrthoPreview>();
  private readonly orthoDefer = deferred<GzipOrthoPreview>();
  private readonly doneDefer = deferred<GzipIndex | null>();
  private z0Settled = false;
  private orthoSettled = false;
  private completed = false;
  failed = false;
  private latest: GzipOrthoPreview | null = null;
  private listeners = new Set<(preview: GzipOrthoPreview) => void>();
  private static active = new Map<string, GzipScanSession>();

  constructor() {
    this.z0 = this.z0Defer.promise;
    this.ortho = this.orthoDefer.promise;
    this.done = this.doneDefer.promise;
    this.z0.catch(() => {});
    this.ortho.catch(() => {});
  }

  get isComplete(): boolean {
    return this.completed;
  }

  subscribe(listener: (preview: GzipOrthoPreview) => void): () => void {
    if (!this.completed) this.listeners.add(listener);
    if (this.latest) listener(this.latest);
    return () => this.listeners.delete(listener);
  }

  private readonly controller = new AbortController();
  private readonly consumers = new Set<{ signal?: AbortSignal; progress?: (pct: number) => void }>();
  private progress = -1;
  private sourceStamp = '';

  static start(
    fsPath: string,
    signal?: AbortSignal,
    onProgress?: (pct: number) => void,
    options: GzipCacheOptions & { reserveMemory?: ReserveMemory } = {},
  ): GzipScanSession {
    // Share the actual preview collector and fallback index, not just the final
    // disk pathname. A panel closing releases only its own interest in the scan.
    let stamp = '';
    try {
      stamp = scanStamp(fs.statSync(fsPath));
    } catch {
      /* the asynchronous read reports a missing source */
    }
    const defaultKey = JSON.stringify([fsPath, stamp, options.budgetBytes]);
    const key = options.directory ? JSON.stringify([defaultKey, options.directory]) : defaultKey;
    const active = this.active.get(key);
    if (!signal?.aborted && active && !active.completed && !active.controller.signal.aborted) {
      active.attach(signal, onProgress);
      return active;
    }
    const session = new GzipScanSession();
    session.sourceStamp = stamp;
    session.attach(signal, onProgress);
    if (!signal?.aborted) {
      this.active.set(key, session);
      // A caller without any cache preference can join an existing direct scan.
      if (options.budgetBytes === undefined && !this.active.has(defaultKey)) this.active.set(defaultKey, session);
    }
    void session
      .run(fsPath, session.controller.signal, (pct) => session.notify(pct), options)
      .finally(() => {
        if (this.active.get(key) === session) this.active.delete(key);
        if (this.active.get(defaultKey) === session) this.active.delete(defaultKey);
      });
    return session;
  }

  private attach(signal?: AbortSignal, progress?: (pct: number) => void): void {
    const consumer = { signal, progress };
    this.consumers.add(consumer);
    const detach = () => {
      this.consumers.delete(consumer);
      if (!this.consumers.size) {
        if (!this.completed) this.controller.abort();
        this.releaseResident();
      }
    };
    if (signal?.aborted) return detach();
    if (signal && this.unpackPath) pinGzipCache(this.unpackPath, signal);
    signal?.addEventListener('abort', detach, { once: true });
    void this.done.then(() => {
      // Hold the reservation only while one of its owning panels is open.
      if (this.resident && signal && !signal.aborted) {
        consumer.progress = undefined;
        return;
      }
      signal?.removeEventListener('abort', detach);
      detach();
    });
  }

  private notify(pct: number): void {
    if (pct <= this.progress) return;
    this.progress = pct;
    for (const consumer of this.consumers) {
      try {
        consumer.progress?.(pct);
      } catch {
        /* a closed status bar cannot invalidate a shared scan */
      }
    }
  }

  private publish(preview: GzipOrthoPreview): void {
    this.latest = preview;
    for (const listener of this.listeners) {
      try {
        listener(preview);
      } catch {
        /* a subscriber must not break the stream */
      }
    }
  }

  private async run(
    fsPath: string,
    signal?: AbortSignal,
    onProgress?: (pct: number) => void,
    options: GzipCacheOptions & { reserveMemory?: ReserveMemory } = {},
  ): Promise<void> {
    let collector = new NiftiInflateCollector();
    const started = Date.now();
    let lastPublished = 0,
      earlyPublished = false,
      centerPublished = false;
    const step = () => {
      if (collector.header) this.header = collector.header;
      if (collector.axial0 && !this.z0Settled) this.settleZ0(collector.snapshot(true));
      const now = Date.now();
      // A long scan need not reach the centre before orthogonal scrolling.
      // Send only the sampled prefix here. The first full-size orthogonal
      // planes follow at the centre, and the final frame follows validation.
      if (
        !earlyPublished &&
        !collector.centerReady &&
        collector.axial0 &&
        collector.lod &&
        this.header &&
        this.header.volumeBytes >= 64 * 1024 ** 2 &&
        collector.rows * 5 >= this.header.nz &&
        collector.rows * 3 <= this.header.nz &&
        now - started >= 100
      ) {
        earlyPublished = true;
        const grid = scanNavigationPrefix(collector.lod, collector.rows, true);
        if (grid) this.publish({ ...collector.snapshot(true), gridOnly: true, progressGrid: grid });
      }
      if (collector.centerReady && (!centerPublished || now - lastPublished >= 500) && !collector.orthoComplete) {
        const h = collector.header;
        if (h && 4 * (h.nx * h.ny + h.nx * h.nz + h.ny * h.nz) <= 4 * 1024 ** 2) {
          const frame = collector.snapshot(false);
          if (!centerPublished && collector.lod && h.volumeBytes >= 64 * 1024 * 1024)
            frame.progressGrid = scanNavigationPrefix(collector.lod, frame.scannedRows!);
          this.publish(frame);
          lastPublished = now;
          centerPublished = true;
        }
      }
    };
    collector.onSlice = step;
    let decoded = 0;
    const consume = (chunk: Uint8Array, offset: number) => {
      decoded = offset + chunk.length;
      collector.push(chunk, offset);
    };
    try {
      const unpacked = await unpackGzipToCache(fsPath, { ...options, signal, onProgress, onChunk: consume });
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
      if (unpacked) {
        this.unpackPath = unpacked;
        for (const user of this.consumers) if (user.signal) pinGzipCache(unpacked, user.signal);
        if (!collector.orthoComplete) {
          if (!(await this.restorePreview(unpacked))) {
            await this.previewFromUnpack(unpacked, signal);
            await this.savePreview(unpacked, options.budgetBytes);
          }
        } else {
          this.finishCollector(collector);
          await this.savePreview(unpacked, options.budgetBytes);
        }
        this.completed = true;
        this.doneDefer.resolve(null);
        return;
      }
      // A diskless host can serve all axes directly from the same verified
      // scan. The independent host memory budget is shared by all panels.
      if (options.reserveMemory && [...this.consumers].some((c) => !!c.signal)) {
        collector = new NiftiInflateCollector();
        collector.onSlice = step;
        this.resident = await readResidentGzip(fsPath, options.reserveMemory, consume, signal, onProgress);
        if (this.resident) {
          if (this.sourceStamp && scanStamp(await fs.promises.stat(fsPath)) !== this.sourceStamp)
            throw new Error('Source changed during gzip scan');
          signal?.throwIfAborted();
          if (!collector.orthoComplete) throw new Error('Incomplete NIfTI volume');
          this.finishCollector(collector);
          this.completed = true;
          this.doneDefer.resolve(null);
          return;
        }
      }
      // Read-only / quota-limited hosts retain the gzip checkpoint fallback.
      collector = new NiftiInflateCollector();
      collector.onSlice = step;
      // No unbudgeted sidecar files on a read-only/quota-limited host.
      this.index = await GzipIndex.buildIndex(fsPath, signal, onProgress, consume, true);
      signal?.throwIfAborted();
      if (this.sourceStamp && scanStamp(await fs.promises.stat(fsPath)) !== this.sourceStamp)
        throw new Error('Source changed during gzip scan');
      const header = collector.header;
      if (!collector.orthoComplete || !header || decoded < header.voxOffset + header.volumeBytes)
        throw new Error('Incomplete NIfTI volume');
      this.finishCollector(collector);
      this.completed = true;
      this.doneDefer.resolve(this.index);
    } catch (err) {
      this.releaseResident();
      this.failed = !signal?.aborted;
      this.index = null;
      this.unpackPath = null;
      const error = err instanceof Error ? err : new Error(String(err));
      if (!this.z0Settled) this.z0Defer.reject(error);
      if (!this.orthoSettled) this.orthoDefer.reject(error);
      this.completed = true;
      this.doneDefer.resolve(null);
    } finally {
      this.listeners.clear();
    }
  }

  private finishCollector(collector: NiftiInflateCollector): void {
    if (!collector.orthoComplete) throw new Error('Truncated NIfTI volume');
    this.header = collector.header;
    this.lod = collector.lod;
    const preview = collector.snapshot(false, true);
    this.axial0 = preview.axial;
    this.coronal = preview.coronal;
    this.sagittal = preview.sagittal;
    this.settleZ0(preview);
    this.settleOrtho(preview);
    this.publish(preview);
  }

  private settleZ0(preview: GzipOrthoPreview): void {
    if (this.z0Settled) return;
    this.z0Settled = true;
    this.z0Defer.resolve(preview);
  }
  private settleOrtho(preview: GzipOrthoPreview): void {
    if (this.orthoSettled) return;
    this.orthoSettled = true;
    this.orthoDefer.resolve(preview);
  }

  private async previewFromUnpack(file: string, signal?: AbortSignal): Promise<void> {
    const header = parseNiiHeaderQuick(await readLocalFilePartial(file, 0, 543));
    if (!header) throw new Error('Invalid unpacked NIfTI header');
    const sliceIdx = {
      axial: Math.floor(header.nz / 2),
      coronal: Math.floor(header.ny / 2),
      sagittal: Math.floor(header.nx / 2),
    };
    // Even if preview persistence was over budget, a single direct read
    // suffices for first display. Rebuild both orthogonal views and the LOD
    // together in one sequential pass, never re-opening once per plane.
    const axial = await extractLocalSlice(file, header, 'axial', sliceIdx.axial, 0, 1, signal);
    if (!axial) throw new Error('Incomplete cached axial slice');
    let min = Infinity,
      max = -Infinity;
    for (const v of axial)
      if (Number.isFinite(v)) {
        min = Math.min(min, v);
        max = Math.max(max, v);
      }
    if (!Number.isFinite(min)) min = 0;
    this.header = header;
    this.settleZ0({
      header,
      axial,
      coronal: new Float32Array(0),
      sagittal: new Float32Array(0),
      sliceIdx,
      min,
      max: max > min ? max : min + 1,
      slope: header.scl_slope || 1,
      inter: header.scl_inter || 0,
    });
    const collector = new NiftiInflateCollector();
    const end = header.voxOffset + header.totalVoxels3D * header.bytesPerVoxel - 1;
    let offset = 0;
    for await (const chunk of fs.createReadStream(file, { end, highWaterMark: 1024 ** 2, signal })) {
      collector.push(chunk, offset);
      offset += chunk.length;
    }
    this.finishCollector(collector);
  }

  private async savePreview(file: string, budgetBytes?: number): Promise<void> {
    if (!this.latest) return;
    const p = this.latest;
    const bytes =
      p.axial.byteLength + p.coronal.byteLength + p.sagittal.byteLength + (this.lod?.volume.byteLength || 0);
    if (bytes > 16 * 1024 ** 2) return;
    try {
      const payload = serialize({ version: 2, identity: basename(file), preview: p, lod: this.lod });
      if (payload.length > 16 * 1024 ** 2) return;
      const checksum = createHash('sha256').update(payload).digest();
      await persistGzipPreview(file, Buffer.concat([checksum, payload]), budgetBytes);
    } catch {
      /* The seekable volume remains usable without a persisted preview. */
    }
  }

  private async restorePreview(file: string): Promise<boolean> {
    try {
      const st = await fs.promises.lstat(file + '.preview');
      if (!st.isFile() || st.size > 16 * 1024 ** 2 + 32) return false;
      const bytes = await fs.promises.readFile(file + '.preview');
      if (!createHash('sha256').update(bytes.subarray(32)).digest().equals(bytes.subarray(0, 32))) return false;
      const value = deserialize(bytes.subarray(32)),
        p = value.preview;
      // A v1 checksum protects the bytes, but cannot bind them to this image.
      // Regenerate unbound previews from the already unpacked volume.
      if (
        value.version !== 2 ||
        value.identity !== basename(file) ||
        !(p?.axial instanceof Float32Array) ||
        !(p.coronal instanceof Float32Array) ||
        !(p.sagittal instanceof Float32Array)
      )
        return false;
      const h = p.header;
      if (!h || p.axial.length !== h.nx * h.ny || p.coronal.length !== h.nx * h.nz || p.sagittal.length !== h.ny * h.nz)
        return false;
      const actual = parseNiiHeaderQuick(await readLocalFilePartial(file, 0, 543));
      if (
        !actual ||
        actual.nx !== h.nx ||
        actual.ny !== h.ny ||
        actual.nz !== h.nz ||
        actual.nt !== h.nt ||
        actual.littleEndian !== h.littleEndian ||
        actual.datatype !== h.datatype ||
        actual.voxOffset !== h.voxOffset ||
        actual.scl_slope !== h.scl_slope ||
        actual.scl_inter !== h.scl_inter
      )
        return false;
      this.header = actual;
      p.header = actual;
      const lod = value.lod;
      if (
        lod &&
        (!(lod.volume instanceof Float32Array) ||
          ![2, 4, GZIP_LOD_FACTOR, 16, 32].includes(lod.factor) ||
          lod.volume.byteLength > MAX_LOD_BYTES ||
          lod.volume.length !== lod.outNx * lod.outNy * lod.outNz ||
          lod.outNx !== Math.max(1, Math.floor(h.nx / lod.factor)) ||
          lod.outNy !== Math.max(1, Math.floor(h.ny / lod.factor)) ||
          lod.outNz !== Math.max(1, Math.floor(h.nz / lod.factor)))
      )
        return false;
      this.lod = lod ? { ...lod, header: lodHeader(actual, lod.factor, lod.outNx, lod.outNy, lod.outNz) } : null;
      this.settleZ0({ ...p, coronal: new Float32Array(0), sagittal: new Float32Array(0) });
      this.settleOrtho(p);
      this.publish(p);
      return true;
    } catch {
      return false;
    }
  }
}

// Empty lead-in slices are common in registered MRI volumes. Avoid decoding
// and allocating a full Float32 plane for each one while finding a first view.
function allZero(bytes: Uint8Array): boolean {
  const start = Math.min(bytes.byteLength, (4 - (bytes.byteOffset & 3)) & 3);
  let i = 0;
  while (i < start) if (bytes[i++]) return false;
  if (i === bytes.byteLength) return true;
  const words = new Uint32Array(bytes.buffer, bytes.byteOffset + start, Math.floor((bytes.byteLength - start) / 4));
  for (let j = 0; j < words.length; j++) if (words[j]) return false;
  i += words.byteLength;
  while (i < bytes.byteLength) if (bytes[i++]) return false;
  return true;
}

class NiftiInflateCollector {
  header: NiiHeader | null = null;
  axial0: Float32Array | null = null;
  coronal: Float32Array | null = null;
  sagittal: Float32Array | null = null;
  lod: GzipLodVolume | null = null;
  orthoComplete = false;
  centerReady = false;
  onSlice?: () => void;
  private axialIndex = 0;
  get rows(): number {
    return this.z;
  }

  private readonly prefix = Buffer.alloc(544);
  private scratch?: Buffer;
  private filled = 0;
  private z = 0;
  private min = Infinity;
  private max = -Infinity;
  private coMid = 0;
  private saMid = 0;
  private sliceBytes = 0;
  private lodFactor = GZIP_LOD_FACTOR;
  private outNx = 0;
  private outNy = 0;
  private outNz = 0;

  push(chunk: Uint8Array, decompressedOffset: number): void {
    if (this.orthoComplete) return;
    if (!this.header) {
      const n = Math.min(chunk.byteLength, this.prefix.length - decompressedOffset);
      this.prefix.set(chunk.subarray(0, n), decompressedOffset);
      const used = decompressedOffset + n;
      if (used < 348) return;
      this.header = parseNiiHeaderQuick(this.prefix.subarray(0, used));
      if (!this.header) {
        if (used >= this.prefix.length) throw new Error('Invalid NIfTI header');
        return;
      }
      this.allocFromHeader();
    }

    // Skip extension bytes in-place. A complete plane needs no copy, and a
    // split plane is assembled once into a single re-used scratch buffer.
    const { nz, voxOffset } = this.header;
    let cursor = Math.max(0, voxOffset - decompressedOffset);
    while (this.z < nz && cursor < chunk.length) {
      const available = chunk.length - cursor;
      if (!this.filled && available >= this.sliceBytes) {
        this.consumeSlice(chunk.subarray(cursor, cursor + this.sliceBytes), this.z);
        cursor += this.sliceBytes;
      } else {
        const n = Math.min(available, this.sliceBytes - this.filled);
        this.scratch ??= Buffer.allocUnsafe(this.sliceBytes);
        this.scratch.set(chunk.subarray(cursor, cursor + n), this.filled);
        cursor += n;
        this.filled += n;
        if (this.filled < this.sliceBytes) return;
        this.consumeSlice(this.scratch, this.z);
        this.filled = 0;
      }
      this.z++;
      if (this.z === nz) {
        this.scratch = undefined;
        this.orthoComplete = true;
        if (this.min === this.max) this.max = this.min + 1;
        if (this.lod) {
          if (!Number.isFinite(this.lod.min)) this.lod.min = 0;
          if (!(this.lod.max > this.lod.min)) this.lod.max = this.lod.min + 1;
        }
      }
      this.onSlice?.();
    }
  }

  snapshot(axialOnly: boolean, final = false): GzipOrthoPreview {
    const header = this.header!;
    const { nx, ny, nz } = header;
    return {
      header,
      scannedRows: this.z,
      axial: this.axial0 || new Float32Array(nx * ny),
      coronal: axialOnly
        ? new Float32Array(0)
        : (final ? this.coronal : this.coronal?.slice()) || new Float32Array(nx * nz),
      sagittal: axialOnly
        ? new Float32Array(0)
        : (final ? this.sagittal : this.sagittal?.slice()) || new Float32Array(ny * nz),
      min: this.min === Infinity ? 0 : this.min,
      max: this.max === -Infinity || this.max === this.min ? (this.min === Infinity ? 1 : this.min + 1) : this.max,
      sliceIdx: {
        axial: this.axialIndex,
        coronal: this.coMid,
        sagittal: this.saMid,
      },
      slope: header.scl_slope || 1,
      inter: header.scl_inter || 0,
    };
  }

  private allocFromHeader(): void {
    const header = this.header!;
    const { nx, ny, nz, bytesPerVoxel } = header;
    this.sliceBytes = nx * ny * Math.max(1, bytesPerVoxel);
    if (Math.max(this.sliceBytes, 4 * nx * ny, 4 * nx * nz, 4 * ny * nz) > 256 * 1024 ** 2)
      throw new Error('NIfTI preview plane exceeds supported size');
    this.coMid = Math.floor(ny / 2);
    this.saMid = Math.floor(nx / 2);
    this.coronal = new Float32Array(nx * nz);
    this.sagittal = new Float32Array(ny * nz);
    this.lodFactor = lodFactorFor(header);
    if (!this.lodFactor) return;
    this.outNx = Math.max(1, Math.floor(nx / this.lodFactor));
    this.outNy = Math.max(1, Math.floor(ny / this.lodFactor));
    this.outNz = Math.max(1, Math.floor(nz / this.lodFactor));
    const loHeader = lodHeader(header, this.lodFactor, this.outNx, this.outNy, this.outNz);
    this.lod = {
      header: loHeader,
      factor: this.lodFactor,
      volume: new Float32Array(this.outNx * this.outNy * this.outNz),
      outNx: this.outNx,
      outNy: this.outNy,
      outNz: this.outNz,
      min: Infinity,
      max: -Infinity,
    };
  }

  private consumeSlice(sliceBytes: Uint8Array, z: number): void {
    const header = this.header!;
    const { nx, ny } = header;
    const bpv = Math.max(1, header.bytesPerVoxel);
    const view = new DataView(sliceBytes.buffer, sliceBytes.byteOffset, sliceBytes.byteLength);

    // Skip uniform background planes, but always provide a center plane for empty volumes.
    if (z === Math.floor(header.nz / 2) || (!this.axial0 && !allZero(sliceBytes))) {
      const axial = extractAxialSliceFromRange(sliceBytes, header);
      let lo = Infinity,
        hi = -Infinity;
      for (const v of axial)
        if (Number.isFinite(v)) {
          lo = Math.min(lo, v);
          hi = Math.max(hi, v);
        }
      const background = header.scl_inter || 0;
      if (hi > lo || hi !== background || z === Math.floor(header.nz / 2)) {
        this.axial0 = axial;
        this.axialIndex = z;
        this.min = Math.min(this.min, lo);
        this.max = Math.max(this.max, hi);
      }
    }
    if (z === Math.floor(header.nz / 2)) this.centerReady = true;

    if (this.coronal) {
      for (let x = 0; x < nx; x++) {
        const v = decodeVoxel(sliceBytes, (this.coMid * nx + x) * bpv, header, view);
        this.coronal[z * nx + x] = v;
        if (v < this.min) this.min = v;
        if (v > this.max) this.max = v;
      }
    }
    if (this.sagittal) {
      for (let y = 0; y < ny; y++) {
        const v = decodeVoxel(sliceBytes, (y * nx + this.saMid) * bpv, header, view);
        this.sagittal[z * ny + y] = v;
        if (v < this.min) this.min = v;
        if (v > this.max) this.max = v;
      }
    }

    if (this.lod && z % this.lodFactor === 0) {
      const outZ = z / this.lodFactor;
      if (outZ < this.outNz) {
        const base = outZ * this.outNy * this.outNx;
        for (let oy = 0; oy < this.outNy; oy++) {
          const srcY = oy * this.lodFactor;
          for (let ox = 0; ox < this.outNx; ox++) {
            const srcX = ox * this.lodFactor;
            const v = decodeVoxel(sliceBytes, (srcY * nx + srcX) * bpv, header, view);
            this.lod.volume[base + oy * this.outNx + ox] = v;
            const sampled = this.lod.volume[base + oy * this.outNx + ox];
            if (Number.isFinite(sampled)) {
              if (sampled < this.lod.min) this.lod.min = sampled;
              if (sampled > this.lod.max) this.lod.max = sampled;
            }
          }
        }
      }
    }
  }
}

export async function previewFromGzipIndex(
  fsPath: string,
  index: GzipIndex,
  signal?: AbortSignal,
): Promise<GzipOrthoPreview> {
  const headerBytes = await GzipIndex.readRange(fsPath, index, 0, 544, signal);
  const header = parseNiiHeaderQuick(headerBytes);
  if (!header) throw new Error('Failed to parse NIfTI header from gzip index');
  const { nx, ny, nz } = header;
  const axialIndex = Math.floor(nz / 2);
  const [axial, coronal, sagittal] = await Promise.all([
    extractSliceFromGzipIndex(fsPath, index, header, 'axial', axialIndex, 0, signal),
    extractSliceFromGzipIndex(fsPath, index, header, 'coronal', Math.floor(ny / 2), 0, signal),
    extractSliceFromGzipIndex(fsPath, index, header, 'sagittal', Math.floor(nx / 2), 0, signal),
  ]);
  if (!axial || !coronal || !sagittal) throw new Error('Incomplete indexed preview');
  let min = Infinity,
    max = -Infinity;
  for (let i = 0; i < axial.length; i++) {
    if (axial[i] < min) min = axial[i];
    if (axial[i] > max) max = axial[i];
  }
  if (min === max) max = min + 1;
  return {
    header,
    axial,
    coronal,
    sagittal,
    min,
    max,
    sliceIdx: { axial: axialIndex, coronal: Math.floor(ny / 2), sagittal: Math.floor(nx / 2) },
    slope: header.scl_slope || 1,
    inter: header.scl_inter || 0,
  };
}

export async function extractStridedVolumeFromFile(
  file: string | Uint8Array,
  header: NiiHeader,
  factor: number,
  signal?: AbortSignal,
  time = 0,
): Promise<GzipLodVolume> {
  signal?.throwIfAborted();
  if (!Number.isInteger(time) || time < 0 || time >= (header.nt || 1)) throw new Error('Invalid navigation frame');
  const f = Math.max(2, Math.min(32, Math.floor(factor) || GZIP_LOD_FACTOR));
  const outNx = Math.max(1, Math.floor(header.nx / f)),
    outNy = Math.max(1, Math.floor(header.ny / f)),
    outNz = Math.max(1, Math.floor(header.nz / f));
  const count = outNx * outNy * outNz;
  if (!Number.isSafeInteger(count) || count * 4 > MAX_LOD_BYTES) throw new Error('Navigation grid exceeds budget');
  const { nx, ny, nz, bytesPerVoxel: bpv } = header;
  const frameStart = header.voxOffset + timepointByteOffset(header, time);
  const frameEnd = frameStart + nx * ny * nz * bpv;
  const step = f * bpv;
  const stride = nx * step;
  // Read closely spaced samples together, but do not turn sparse rows on a
  // remote filesystem into megabytes of unused I/O. Never bridge a z gap.
  const cap = 1024 * 1024;
  const cols = Math.min(outNx, 1 + Math.floor((cap - bpv) / step));
  const width = (cols - 1) * step + bpv;
  const sparse = stride - width > 8192 || stride > Math.max(4096, width * 8 + step * 2);
  const rows = sparse ? 1 : Math.min(outNy, 1 + Math.floor((cap - width) / stride));
  const volume = new Float32Array(count);
  let min = Infinity,
    max = -Infinity;
  const fd = typeof file === 'string' ? await fs.promises.open(file, 'r') : undefined;
  try {
    const source = typeof file === 'string' ? undefined : file;
    const size = source?.byteLength ?? (await fd!.stat()).size;
    if (!Number.isSafeInteger(frameEnd) || frameEnd > size) throw new Error('Truncated NIfTI voxel data');
    const bytes = source ?? Buffer.allocUnsafe((rows - 1) * stride + width);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let z = 0; z < outNz; z++) {
      const start = frameStart + z * ny * stride;
      for (let y = 0; y < outNy; y += rows) {
        const n = Math.min(rows, outNy - y);
        for (let x = 0; x < outNx; x += cols) {
          signal?.throwIfAborted();
          const m = Math.min(cols, outNx - x);
          const pos = start + y * stride + x * step;
          if (fd) {
            const length = (n - 1) * stride + (m - 1) * step + bpv;
            for (let read = 0; read < length; ) {
              const { bytesRead } = await fd.read(bytes, read, length - read, pos + read);
              signal?.throwIfAborted();
              if (!bytesRead) throw new Error('Truncated NIfTI voxel data');
              read += bytesRead;
            }
          }
          for (let r = 0; r < n; r++) {
            const row = (fd ? 0 : pos) + r * stride;
            const dest = (z * outNy + y + r) * outNx + x;
            for (let i = 0; i < m; i++) {
              const v = Math.fround(decodeVoxel(bytes, row + i * step, header, view));
              volume[dest + i] = v;
              if (Number.isFinite(v)) {
                if (v < min) min = v;
                if (v > max) max = v;
              }
            }
          }
        }
      }
      if (!fd && (z & 7) === 7) await new Promise<void>((resolve) => setImmediate(resolve));
    }
    signal?.throwIfAborted();
  } finally {
    await fd?.close();
  }
  const loHeader = lodHeader(header, f, outNx, outNy, outNz);
  if (!Number.isFinite(min)) min = 0;
  return { header: loHeader, factor: f, volume, outNx, outNy, outNz, min, max: max > min ? max : min + 1 };
}

export async function extractStridedVolumeFromIndex(
  fsPath: string,
  index: GzipIndex,
  factor: number,
  signal?: AbortSignal,
): Promise<GzipLodVolume> {
  const f = Math.max(2, Math.min(32, Math.floor(factor) || 8));
  const headerBytes = await GzipIndex.readRange(fsPath, index, 0, 544, signal);
  const header = parseNiiHeaderQuick(headerBytes);
  if (!header) throw new Error('Failed to parse NIfTI header from gzip index');
  const { nx, ny, nz, voxOffset, bytesPerVoxel } = header;
  const bpv = Math.max(1, bytesPerVoxel);
  const sliceSize = nx * ny * bpv;
  const outNx = Math.max(1, Math.floor(nx / f));
  const outNy = Math.max(1, Math.floor(ny / f));
  const outNz = Math.max(1, Math.floor(nz / f));
  const volume = new Float32Array(outNx * outNy * outNz);
  let min = Infinity,
    max = -Infinity;

  for (let oz = 0; oz < outNz; oz++) {
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
    const srcZ = oz * f;
    const start = voxOffset + srcZ * sliceSize;
    const sliceBytes = await GzipIndex.readRange(fsPath, index, start, start + sliceSize, signal);
    const view = new DataView(sliceBytes.buffer, sliceBytes.byteOffset, sliceBytes.byteLength);
    const base = oz * outNy * outNx;
    for (let oy = 0; oy < outNy; oy++) {
      const srcY = oy * f;
      for (let ox = 0; ox < outNx; ox++) {
        const v = decodeVoxel(sliceBytes, (srcY * nx + ox * f) * bpv, header, view);
        volume[base + oy * outNx + ox] = v;
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
  }
  if (min === max) max = min + 1;

  const loHeader: NiiHeader = { ...header };
  loHeader.nx = outNx;
  loHeader.ny = outNy;
  loHeader.nz = outNz;
  loHeader.dx = (header.dx || 1) * f;
  loHeader.dy = (header.dy || 1) * f;
  loHeader.dz = (header.dz || 1) * f;
  loHeader.pixDims = [loHeader.dx, loHeader.dy, loHeader.dz];
  if (Array.isArray(header.sform)) {
    const sform = header.sform.map((row: number[]) => [...row]);
    for (const row of sform) {
      row[0] *= f;
      row[1] *= f;
      row[2] *= f;
    }
    loHeader.sform = sform;
  }

  return { header: loHeader, factor: f, volume, outNx, outNy, outNz, min, max };
}

/**
 * Extract one orthogonal slice from a gzip file using a single inflate walk
 * for coronal/sagittal (instead of one inflate per z).
 */
export async function extractSliceFromGzipIndex(
  fsPath: string,
  index: GzipIndex,
  header: NiiHeader,
  axis: string,
  idx: number,
  timeIdx = 0,
  signal?: AbortSignal,
): Promise<Float32Array | null> {
  const { nx, ny, nz, voxOffset } = header;
  const bpv = Math.max(1, header.bitpix / 8);
  const tOff = timepointByteOffset(header, timeIdx);
  const base = voxOffset + tOff;

  if (axis === 'axial') {
    if (idx < 0 || idx >= nz) return null;
    const sliceStart = base + idx * nx * ny * bpv;
    const sliceBytes = await GzipIndex.readRange(fsPath, index, sliceStart, sliceStart + nx * ny * bpv, signal);
    return extractAxialSliceFromRange(sliceBytes, header);
  }

  if (axis !== 'coronal' && axis !== 'sagittal') return null;
  if (idx < 0 || idx >= (axis === 'coronal' ? ny : nx)) return null;
  return (await extractGzipPlaneBatch(fsPath, header, axis, idx, 1, timeIdx, signal, index))[0];
}

/** Gather adjacent full-resolution planes in one traversal, decoding rows
 * directly into scaled Float32 output. Only a split row needs scratch space. */
export async function extractGzipPlaneBatch(
  fsPath: string,
  header: NiiHeader,
  axis: 'coronal' | 'sagittal',
  firstIndex: number,
  count: number,
  timeIdx: number,
  signal: AbortSignal | undefined,
  index: GzipIndex,
): Promise<Float32Array[]> {
  signal?.throwIfAborted();
  const { nx, ny, nz, voxOffset, bytesPerVoxel: bpv } = header;
  const coronal = axis === 'coronal';
  if (
    !Number.isInteger(count) ||
    count <= 0 ||
    !Number.isInteger(firstIndex) ||
    firstIndex < 0 ||
    firstIndex + count > (coronal ? ny : nx)
  )
    throw new RangeError('Invalid gzip slice batch');
  const width = coronal ? nx : 1;
  const rowSize = width * count * bpv;
  const rows = coronal ? nz : ny * nz;
  const stride = (coronal ? ny * nx : nx) * bpv;
  const first = voxOffset + timepointByteOffset(header, timeIdx) + firstIndex * width * bpv;
  const last = first + (rows - 1) * stride + rowSize;
  const planes = Array.from({ length: count }, () => new Float32Array(rows * width));
  const scratch = new Uint8Array(rowSize);
  const scratchView = new DataView(scratch.buffer);
  let row = 0;
  await GzipIndex.scanRange(
    fsPath,
    index,
    first,
    last,
    (abs, chunk) => {
      const view = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
      const end = abs + chunk.length;
      while (row < rows) {
        const off = first + row * stride;
        if (off >= end) break;
        const split = off < abs || off + rowSize > end;
        if (split) {
          const begin = Math.max(off, abs);
          scratch.set(chunk.subarray(begin - abs, Math.min(end, off + rowSize) - abs), begin - off);
          if (off + rowSize > end) break;
        }
        const bytes = split ? scratch : chunk;
        const dv = split ? scratchView : view;
        let pos = split ? 0 : off - abs;
        for (let i = 0; i < count; i++) {
          const plane = planes[i];
          for (let x = 0; x < width; x++, pos += bpv) plane[row * width + x] = decodeVoxel(bytes, pos, header, dv);
        }
        row++;
      }
    },
    signal,
  );
  if (row !== rows) throw new Error('Truncated gzip slice');
  return planes;
}
