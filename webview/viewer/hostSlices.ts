import { decodeRawSlice } from '../sliceFrame';

/**
 * Client-side cache and planning helpers for Remote-SSH host-relayed planes.
 *
 * The host relay answers one postMessage per plane. Without a client cache a
 * user who scrolls one slice forward and one back pays the full RPC + host
 * extraction cost again. The cache keeps recently displayed planes for the
 * duration of the load, and the prefetch planner turns the measured link
 * budget into a small, direction-aware set of neighbours to pull ahead.
 */

export interface HostSliceKeyParts {
  entryId: string;
  axis: string;
  index: number;
  factor: number;
  timeIdx: number;
}

export interface HostSliceValue {
  data: Float32Array;
  width: number;
  height: number;
  factor: number;
  /** Host says this plane required a full-stream scan (index-only fallback). */
  slow?: boolean;
}

export interface HostSlicePayload {
  data: Float32Array;
  width: number;
  height: number;
  factor: number;
}

/** Wire shape of a transport-v2 `sliceResponse` from the extension host. */
export interface HostSliceWireMessage {
  width?: number;
  height?: number;
  factor?: number;
  data?: ArrayBuffer | ArrayBufferView | number[];
  gzip?: boolean;
  sliceFormat?: 'raw' | 'f32';
  dtype?: number;
  slope?: number;
  inter?: number;
}

export const hostSliceGzipSupported = typeof DecompressionStream !== 'undefined';

/** Inflate on Chromium's stream thread pool, never on the renderer thread. */
export async function inflateGzipSlice(data: ArrayBuffer): Promise<ArrayBuffer> {
  const ds = new DecompressionStream('gzip') as TransformStream<Uint8Array, Uint8Array>;
  const stream = new Blob([data]).stream().pipeThrough(ds);
  return await new Response(stream).arrayBuffer();
}

/**
 * Decode the transport-v2 envelope: optional gzip, then native integer or f32.
 * Keeping this here (instead of inside the 6k-line viewer) makes the wire
 * contract directly testable against the real relay output.
 */
export async function decodeHostSliceMessage(msg: HostSliceWireMessage): Promise<HostSlicePayload> {
  const width = Number(msg.width) || 0;
  const height = Number(msg.height) || 0;
  if (!width || !height) throw new Error('malformed host slice dimensions');

  let buffer: ArrayBuffer;
  const raw = msg.data;
  if (raw instanceof ArrayBuffer) buffer = raw;
  else if (ArrayBuffer.isView(raw)) {
    buffer = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength).slice().buffer;
  } else if (Array.isArray(raw)) {
    const view = new Float32Array(raw);
    buffer = view.buffer;
  } else {
    throw new Error('malformed host slice payload');
  }

  if (msg.gzip) {
    if (!hostSliceGzipSupported) throw new Error('gzip slice transport is not supported by this webview');
    buffer = await inflateGzipSlice(buffer);
  }

  const factor = Math.max(1, Number(msg.factor) || 1);
  if (msg.sliceFormat === 'raw') {
    const decoded = decodeRawSlice(
      buffer,
      Number(msg.dtype) || 0,
      Number(msg.slope) || 1,
      Number(msg.inter) || 0,
      width,
      height,
    );
    if (!decoded) throw new Error('invalid raw slice payload');
    return { data: decoded, width, height, factor };
  }

  if (buffer.byteLength !== width * height * 4) {
    throw new Error(`host slice payload ${buffer.byteLength}B does not match ${width}x${height} float32`);
  }
  return { data: new Float32Array(buffer), width, height, factor };
}

export function hostSliceKey(parts: HostSliceKeyParts): string {
  return `${parts.entryId}|${parts.axis}|${parts.index}|f${parts.factor}|t${parts.timeIdx}`;
}

/**
 * Bounded LRU keyed by source identity + axis + index + factor + timepoint.
 * `maxBytes` is the decoded Float32 footprint, which is what the webview keeps
 * resident; the wire payload is usually smaller (raw integer + gzip).
 */
export class HostSliceCache {
  private readonly entries = new Map<string, HostSliceValue>();
  private bytes = 0;

  constructor(
    private readonly maxBytes: number = 96 * 1024 * 1024,
    private readonly maxEntries: number = 128,
  ) {}

  get size(): number {
    return this.entries.size;
  }

  get byteLength(): number {
    return this.bytes;
  }

  /** Membership check that does not disturb LRU order (used by prefetch). */
  has(key: string): boolean {
    return this.entries.has(key);
  }

  get(key: string): HostSliceValue | null {
    const value = this.entries.get(key);
    if (!value) return null;
    // Refresh LRU position without rebuilding the value.
    this.entries.delete(key);
    this.entries.set(key, value);
    return value;
  }

  set(key: string, value: HostSliceValue): boolean {
    const incoming = value.data.byteLength;
    // A single plane larger than the budget would evict everything else and
    // still not fit; skip it instead of thrashing the cache.
    if (incoming > this.maxBytes) return false;
    const previous = this.entries.get(key);
    if (previous) {
      this.entries.delete(key);
      this.bytes -= previous.data.byteLength;
    }
    this.entries.set(key, value);
    this.bytes += incoming;
    this.trim();
    return true;
  }

  clear(): void {
    this.entries.clear();
    this.bytes = 0;
  }

  private trim(): void {
    while (this.entries.size > this.maxEntries || this.bytes > this.maxBytes) {
      const oldest = this.entries.keys().next().value;
      if (oldest === undefined) break;
      const value = this.entries.get(oldest);
      this.entries.delete(oldest);
      if (value) this.bytes -= value.data.byteLength;
    }
  }
}

export interface HostPrefetchPlanInput {
  /** Currently displayed index on this axis. */
  index: number;
  /** +1 when the user scrolls toward higher indices, -1 otherwise. */
  direction: 1 | -1;
  maxIndex: number;
  maxCount: number;
  /** Do not walk past this many positions on a warm reversal. */
  maxDistance?: number;
  /** Decoded plane size (Float32), used for the memory budget. */
  planeBytes: number;
  /** How many decoded bytes may be spent on this prefetch burst. */
  byteBudget: number;
  isCached(index: number): boolean;
  isInflight(index: number): boolean;
}

/**
 * Nearest-first, direction-only neighbour plan.
 *
 * The budget check keeps a fast link from pulling 8 full planes after every
 * wheel tick, while still allowing one plane on a slow link (where the next
 * step would otherwise pay a full round trip).
 */
export function planHostPrefetch(input: HostPrefetchPlanInput): number[] {
  const { index, direction, maxIndex, maxCount, planeBytes, byteBudget } = input;
  if (direction !== 1 && direction !== -1) return [];
  if (!Number.isFinite(index) || !Number.isFinite(maxIndex) || !Number.isFinite(maxCount)) return [];
  const count = Math.max(0, Math.floor(maxCount));
  if (!count) return [];
  const budget = Math.max(0, byteBudget);
  const out: number[] = [];
  let spent = 0;
  // Look further than `count` so cached/in-flight neighbours do not consume
  // the whole window and stop the plan early.
  const horizon = Math.min(input.maxDistance ?? Infinity, Math.max(count * 3, count + 4));
  for (let delta = 1; delta <= horizon && out.length < count; delta++) {
    const neighbour = index + delta * direction;
    if (neighbour < 0 || neighbour > maxIndex) break;
    if (input.isCached(neighbour) || input.isInflight(neighbour)) continue;
    const fits = spent + planeBytes <= budget;
    if (!fits && out.length > 0) break;
    // Always allow one plane when the caller asked for prefetching: on a slow
    // link a single plane is exactly the latency this is designed to hide.
    out.push(neighbour);
    spent += planeBytes;
  }
  return out;
}
