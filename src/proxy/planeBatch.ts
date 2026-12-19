import { waitForRead } from '../io/fileReader';
import type { NiiHeader } from '../nifti/headerParser';
import { decodeVoxel, readLocalPlanes, supportsRawSlice, type PlaneRows } from '../nifti/sliceExtractor';
import type { FileEntry, RawSliceMeta } from './types';

export interface CachedPlane {
  data: Buffer;
  timestamp: number;
  raw?: RawSliceMeta;
  /** Full width, with every rowStep-th row retained. Absent on legacy wire responses. */
  rowStep?: number;
}

export interface SliceBatchJob {
  controller: AbortController;
  users: number;
  promise: Promise<CachedPlane[]>;
}

export type InflatePlanes = (first: number, count: number, signal: AbortSignal) => Promise<Float32Array[]>;

// Neighbours live in the regular per-entry LRU and obey its eviction/expiry.
// Bound speculative work separately: at most 8 planes or 4 MiB per group.
// Large individual planes are served on demand without additional neighbours.
const MAX_GROUP_BYTES = 4 * 1024 * 1024;
const MAX_CONCURRENT_BATCHES = 3;
const MAX_SLICE_CACHE_ENTRIES = 64;
const MAX_SLICE_CACHE_BYTES = 64 * 1024 * 1024;

export function trimSliceCache(entry: FileEntry): void {
  const cache = entry.sliceCache;
  if (!cache) return;
  let bytes = 0;
  for (const value of cache.values()) bytes += value.data.length;
  while (cache.size > MAX_SLICE_CACHE_ENTRIES || bytes > MAX_SLICE_CACHE_BYTES) {
    const oldest = cache.keys().next().value;
    if (oldest === undefined) break;
    const value = cache.get(oldest);
    cache.delete(oldest);
    if (value) bytes -= value.data.length;
  }
}

export function rawSliceMeta(header: NiiHeader): RawSliceMeta | null {
  if (!header || !supportsRawSlice(header)) return null;
  const scaled = Number.isFinite(header.scl_slope) && header.scl_slope !== 0;
  return {
    dtype: header.datatype,
    slope: scaled ? header.scl_slope : 1,
    inter: scaled ? header.scl_inter || 0 : 0,
  };
}

// Keep a single canonical uncompressed representation in the cache. A legacy
// Float32 client or a coarse view does not cause another read of the same data.
function wirePlane(
  plane: CachedPlane,
  header: NiiHeader,
  width: number,
  height: number,
  factor: number,
  allowRaw: boolean,
) {
  const { data, raw } = plane;
  if (factor === 1 && (!raw || allowRaw)) return { data, raw };
  const w = Math.max(1, Math.floor(width / factor)),
    h = Math.max(1, Math.floor(height / factor));
  const stride = width * (factor / (plane.rowStep || 1));
  const bpv = header.bytesPerVoxel;
  if (raw && allowRaw) {
    const out = Buffer.allocUnsafe(w * h * bpv);
    let dest = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const src = (y * stride + x * factor) * bpv;
        out[dest++] = data[src];
        if (bpv === 2) out[dest++] = data[src + 1];
      }
    }
    return { data: out, raw };
  }
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const values = raw ? null : new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const src = y * stride + x * factor;
      out[y * w + x] = values ? values[src] : decodeVoxel(data, src * bpv, header, view);
    }
  }
  return { data: Buffer.from(out.buffer), raw: undefined };
}

function priorRows(cache: Map<string, CachedPlane>, keys: string[], step: number): PlaneRows | undefined {
  const rowStep = cache.get(keys[0])?.rowStep;
  if (!rowStep || rowStep <= step || rowStep % step !== 0) return;
  const planes: PlaneRows['planes'] = [];
  for (const key of keys) {
    const plane = cache.get(key);
    if (!plane || plane.rowStep !== rowStep) return;
    const { data } = plane;
    planes.push(plane.raw ? data : new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4));
  }
  return { planes, rowStep };
}

/** Deduplicate adjacent, mixed-resolution and mixed-wire requests, including the
 * indexed gzip fallback. A cancellation only stops a job when its last reader leaves. */
export async function readCachedPlane(
  entry: FileEntry,
  file: string,
  header: NiiHeader,
  axis: string,
  index: number,
  time: number,
  factor: number,
  allowRaw: boolean,
  signal: AbortSignal,
  inflate?: InflatePlanes,
) {
  const limit = axis === 'axial' ? header.nz : axis === 'coronal' ? header.ny : axis === 'sagittal' ? header.nx : 0;
  if (
    !Number.isSafeInteger(time) ||
    time < 0 ||
    time >= (header.nt || 1) ||
    !Number.isSafeInteger(index) ||
    index < 0 ||
    index >= limit ||
    !Number.isInteger(factor) ||
    factor < 1 ||
    factor > 32
  )
    return null;
  const width = axis === 'sagittal' ? header.ny : header.nx;
  const height = axis === 'axial' ? header.ny : header.nz;
  const raw = inflate ? undefined : (rawSliceMeta(header) ?? undefined);
  const planeBytes = width * height * (raw ? header.bytesPerVoxel : 4);
  const groupSize = axis === 'axial' ? 1 : Math.max(1, Math.min(8, Math.floor(MAX_GROUP_BYTES / planeBytes)));
  const first = Math.floor(index / groupSize) * groupSize;
  const count = Math.min(groupSize, limit - first);
  const prefix = `rows:${axis}:${time}:${raw ? 'raw' : 'f32'}:`;
  const groupKey = prefix + first;
  const keys = Array.from({ length: count }, (_, i) => prefix + (first + i));
  const key = keys[index - first];
  const cache = (entry.sliceCache ??= new Map<string, CachedPlane>());
  const jobs = (entry.sliceBatches ??= new Map<string, SliceBatchJob>());
  const { sourceStamp, headerStamp } = entry;
  const validate = (consumer: AbortSignal) => {
    consumer.throwIfAborted();
    if (entry.stale || entry.sourceStamp !== sourceStamp || entry.headerStamp !== headerStamp)
      throw new Error('Source changed during slice extraction');
  };
  // A compact axial plane is one contiguous read. Gzip has already had to
  // inflate every row. Both can answer a subsequent full request immediately.
  const step = inflate || (axis === 'axial' && planeBytes <= 1024 * 1024) ? 1 : factor;
  const build = async (jobSignal: AbortSignal): Promise<CachedPlane[]> => {
    const previous = priorRows(cache, keys, step);
    const result = inflate
      ? { planes: await inflate(first, count, jobSignal), rowStep: 1 }
      : await readLocalPlanes(
          file,
          header,
          axis,
          first,
          time,
          { count, rowStep: step, colStep: 1, raw: !!raw, previous },
          jobSignal,
        );
    validate(jobSignal);
    const expected = width * Math.max(1, Math.floor(height / step)) * (raw ? header.bytesPerVoxel : 4);
    if (!result || result.planes.length !== count || result.planes.some((p) => p.byteLength !== expected))
      throw new Error('Incomplete slice batch');
    const timestamp = Date.now();
    const planes = result.planes.map((p) => ({
      data: Buffer.from(p.buffer, p.byteOffset, p.byteLength),
      raw,
      rowStep: step,
      timestamp,
    }));
    // An uncachable outlier must not evict the rest of the working set.
    if (expected > MAX_SLICE_CACHE_BYTES) return planes;
    for (let i = 0; i < count; i++) {
      // Expiry can leave a partially resident group. A neighbouring preview
      // must not downgrade an already available finer plane.
      const retainedStep = cache.get(keys[i])?.rowStep;
      if (retainedStep && step % retainedStep === 0) continue;
      cache.delete(keys[i]);
      cache.set(keys[i], planes[i]);
    }
    trimSliceCache(entry);
    return planes;
  };

  for (;;) {
    validate(signal);
    const hit = cache.get(key);
    if (hit?.rowStep && factor % hit.rowStep === 0) {
      hit.timestamp = Date.now();
      cache.delete(key);
      cache.set(key, hit);
      return { ...wirePlane(hit, header, width, height, factor, allowRaw), source: 'memory' };
    }
    let job = jobs.get(groupKey);
    const shared = !!job;
    if (!job) {
      // A fast scroll must not launch one full stack scan per wheel tick.
      if (jobs.size >= MAX_CONCURRENT_BATCHES) {
        const slot = Promise.race(Array.from(jobs.values(), (j) => j.promise.catch(() => undefined)));
        await waitForRead(slot, signal);
        continue;
      }
      const controller = new AbortController();
      const promise = build(controller.signal).finally(() => {
        if (jobs.get(groupKey)?.controller === controller) jobs.delete(groupKey);
      });
      job = { controller, users: 0, promise };
      jobs.set(groupKey, job);
    }
    job.users++;
    try {
      const result = await waitForRead(job.promise, signal);
      validate(signal);
      const plane = result[index - first];
      // A fine request may have joined a preview. Its next iteration upgrades
      // the resident rows rather than issuing another complete stack scan.
      if (factor % (plane.rowStep || 1) !== 0) continue;
      return {
        ...wirePlane(plane, header, width, height, factor, allowRaw),
        source: shared ? 'shared' : inflate ? 'gzip' : entry.unpackPath ? 'disk' : 'source',
      };
    } finally {
      if (--job.users === 0 && jobs.get(groupKey) === job) {
        jobs.delete(groupKey);
        job.controller.abort();
      }
    }
  }
}
