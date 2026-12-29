import type { NiiHeader } from './nifti/headerParser';

export interface CachedVolume {
  header: NiiHeader;
  voxelData: Int8Array | Uint8Array | Int16Array | Uint16Array | Int32Array | Uint32Array | Float32Array | Float64Array;
  min: number;
  max: number;
  slope: number;
  inter: number;
  /** File version captured at dispatch for a single-file local load. */
  sourceVersion?: string;
  timestamp: number;
  byteSize: number;
  activeWebviewId: string | null;
}

interface LRUNode {
  key: string;
  entry: CachedVolume;
  prev: LRUNode | null;
  next: LRUNode | null;
}

const MAX_BYTES = 2 * 1024 * 1024 * 1024;
const DEFAULT_MAX_ENTRIES = 5;

export class VolumeCache {
  private map = new Map<string, LRUNode>();
  private head: LRUNode | null = null; // most recently used
  private tail: LRUNode | null = null; // least recently used
  private _totalBytes = 0;
  private residentBytes = 0;

  /** Reserve a bounded share for active random-access gzip readers. A
   * concurrent scan must account for reservations which are still inflating. */
  reserveScanMemory(bytes: number): (() => void) | undefined {
    if (
      !Number.isSafeInteger(bytes) ||
      bytes <= 0 ||
      this.residentBytes + bytes > Math.min(512 * 1024 ** 2, this.maxBytes / 2) ||
      this.totalByteSize() + bytes > this.maxBytes
    )
      return;
    this.residentBytes += bytes;
    let held = true;
    return () => {
      if (held) this.residentBytes -= bytes;
      held = false;
    };
  }
  // A typed-array view may pin a much larger allocation shared by several entries.
  private readonly backingRefs = new Map<ArrayBufferLike, number>();

  private retain(entry: CachedVolume): void {
    const buffer = entry.voxelData.buffer;
    const refs = this.backingRefs.get(buffer) || 0;
    if (!refs) this._totalBytes += buffer.byteLength;
    this.backingRefs.set(buffer, refs + 1);
  }

  private release(entry: CachedVolume): void {
    const buffer = entry.voxelData.buffer;
    const refs = this.backingRefs.get(buffer) || 0;
    if (refs > 1) this.backingRefs.set(buffer, refs - 1);
    else if (this.backingRefs.delete(buffer)) this._totalBytes -= entry.byteSize;
  }

  clear(): void {
    this.head = this.tail = null;
    this.map.clear();
    this.backingRefs.clear();
    this._totalBytes = 0;
  }

  releaseWebview(webviewId: string, uri?: string): void {
    for (const { key, entry } of this.map.values()) {
      if ((!uri || key === uri) && entry.activeWebviewId === webviewId) entry.activeWebviewId = null;
    }
    this.evictIfNeeded();
  }

  private readonly maxEntries: number;
  private readonly maxBytes: number;

  constructor(maxEntries = DEFAULT_MAX_ENTRIES, maxBytes = MAX_BYTES) {
    this.maxEntries = maxEntries;
    this.maxBytes = maxBytes;
  }

  private removeNode(node: LRUNode): void {
    if (node.prev) node.prev.next = node.next;
    else this.head = node.next;
    if (node.next) node.next.prev = node.prev;
    else this.tail = node.prev;
    node.prev = null;
    node.next = null;
  }

  private addToHead(node: LRUNode): void {
    node.prev = null;
    node.next = this.head;
    if (this.head) this.head.prev = node;
    this.head = node;
    if (!this.tail) this.tail = node;
  }

  private moveToHead(node: LRUNode): void {
    if (node === this.head) return;
    this.removeNode(node);
    this.addToHead(node);
  }

  get(uri: string, sourceVersion?: string): CachedVolume | undefined {
    const node = this.map.get(uri);
    if (!node) return undefined;
    // An empty version means stat failed. Never use an unverified entry in that case.
    if (sourceVersion !== undefined && (!sourceVersion || node.entry.sourceVersion !== sourceVersion)) return undefined;
    node.entry.timestamp = Date.now();
    this.moveToHead(node);
    return node.entry;
  }

  set(uri: string, volume: Omit<CachedVolume, 'timestamp' | 'byteSize' | 'activeWebviewId'>): void {
    const existing = this.map.get(uri);
    if (existing) {
      this.release(existing.entry);
      existing.entry.sourceVersion = volume.sourceVersion;
      existing.entry.header = volume.header;
      existing.entry.voxelData = volume.voxelData;
      existing.entry.min = volume.min;
      existing.entry.max = volume.max;
      existing.entry.slope = volume.slope;
      existing.entry.inter = volume.inter;
      existing.entry.byteSize = volume.voxelData.buffer.byteLength;
      existing.entry.timestamp = Date.now();
      this.retain(existing.entry);
      this.moveToHead(existing);
    } else {
      const entry: CachedVolume = {
        ...volume,
        timestamp: Date.now(),
        byteSize: volume.voxelData.buffer.byteLength,
        activeWebviewId: null,
      };
      const node: LRUNode = { key: uri, entry, prev: null, next: null };
      this.map.set(uri, node);
      this.addToHead(node);
      this.retain(entry);
    }
    this.evictIfNeeded();
  }

  setActive(uri: string, webviewId: string | null): void {
    const node = this.map.get(uri);
    if (node) {
      node.entry.activeWebviewId = webviewId;
    }
  }

  totalByteSize(): number {
    return this._totalBytes + this.residentBytes;
  }

  evictIfNeeded(): void {
    // Visit each entry at most once. Active volumes may exceed the budget on their own.
    let node = this.tail;
    while (node && (this.map.size > this.maxEntries || this.totalByteSize() > this.maxBytes)) {
      const prev = node.prev;
      if (node.entry.activeWebviewId === null) {
        this.removeNode(node);
        this.map.delete(node.key);
        this.release(node.entry);
      }
      node = prev;
    }
  }

  cleanup(): void {
    const ACTIVE_TTL_MS = 5 * 60 * 1000;
    const IDLE_TTL_MS = 60 * 1000;
    const now = Date.now();
    let node = this.tail;
    while (node) {
      const prev = node.prev;
      // TTL based on active status, not age
      const ttl = node.entry.activeWebviewId !== null ? ACTIVE_TTL_MS : IDLE_TTL_MS;
      const age = now - node.entry.timestamp;
      if (age > ttl) {
        this.removeNode(node);
        this.map.delete(node.key);
        this.release(node.entry);
      }
      node = prev;
    }
  }

  getCacheInfo(): { entries: number; totalBytes: number; maxEntries: number; maxBytes: number } {
    return {
      entries: this.map.size,
      totalBytes: this.totalByteSize(),
      maxEntries: this.maxEntries,
      maxBytes: this.maxBytes,
    };
  }
}
