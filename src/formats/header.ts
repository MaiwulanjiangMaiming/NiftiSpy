import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { createHash } from 'crypto';
import { detectOrientation, type NiiHeader } from '../nifti/headerParser';

/** NIfTI datatype → bytes per voxel. */
export const DATATYPE_BYTES: Record<number, number> = {
  2: 1, // uint8
  4: 2, // int16
  8: 4, // int32
  16: 4, // float32
  64: 8, // float64
  256: 1, // int8
  512: 2, // uint16
  768: 4, // uint32
};

export interface HeaderSpec {
  nx: number;
  ny: number;
  nz: number;
  nt?: number;
  dx?: number;
  dy?: number;
  dz?: number;
  dt?: number;
  datatype: number;
  voxOffset: number;
  littleEndian?: boolean;
  slope?: number;
  inter?: number;
  sform?: number[][];
  descrip?: string;
  /** NIfTI xyzt_units. Leave unknown unless the source specifies a unit. */
  units?: number;
}

/** Build the exact NIfTI-shaped header consumed by the viewer/proxy. */
export function makeNiftiHeader(spec: HeaderSpec): NiiHeader {
  const nx = Math.max(1, Math.floor(spec.nx));
  const ny = Math.max(1, Math.floor(spec.ny));
  const nz = Math.max(1, Math.floor(spec.nz));
  const nt = Math.max(1, Math.floor(spec.nt || 1));
  const dx = spec.dx || 1;
  const dy = spec.dy || 1;
  const dz = spec.dz || 1;
  const bytes = DATATYPE_BYTES[spec.datatype];
  if (!bytes || !Number.isSafeInteger(nx * ny * nz * nt * bytes + spec.voxOffset) || spec.voxOffset < 0) {
    throw new Error('invalid volume layout or byte count');
  }
  const sform = spec.sform && spec.sform.length === 3 ? spec.sform : null;

  return {
    version: 1,
    ndim: nt > 1 ? 4 : 3,
    nx,
    ny,
    nz,
    nt,
    nu: 1,
    dx,
    dy,
    dz,
    dt: spec.dt || 1,
    datatype: spec.datatype,
    bitpix: bytes * 8,
    voxOffset: spec.voxOffset,
    scl_slope: spec.slope ?? 1,
    scl_inter: spec.inter ?? 0,
    littleEndian: spec.littleEndian !== false,
    isGzip: false,
    bytesPerVoxel: bytes,
    totalVoxels3D: nx * ny * nz,
    sliceSizeXY: nx * ny,
    volumeBytes: nx * ny * nz * nt * bytes,
    qform_code: 0,
    sform_code: sform ? 1 : 0,
    quatern_b: 0,
    quatern_c: 0,
    quatern_d: 0,
    qoffset_x: 0,
    qoffset_y: 0,
    qoffset_z: 0,
    srow_x: sform ? sform[0] : [dx, 0, 0, 0],
    srow_y: sform ? sform[1] : [0, dy, 0, 0],
    srow_z: sform ? sform[2] : [0, 0, dz, 0],
    pixDims: [dx, dy, dz],
    descrip: (spec.descrip || '').slice(0, 80),
    xyzt_units: spec.units ?? 0,
    orientation: sform ? detectOrientation(sform[0], sform[1], sform[2]) : 'unknown',
  };
}

export async function readFileBytes(filePath: string): Promise<Uint8Array> {
  const buf = await fs.promises.readFile(filePath);
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

export async function readRange(filePath: string, start: number, endExclusive: number): Promise<Uint8Array> {
  const length = Math.max(0, endExclusive - start);
  const out = new Uint8Array(length);
  if (!length) return out;
  const fh = await fs.promises.open(filePath, 'r');
  try {
    let done = 0;
    while (done < length) {
      const r = await fh.read(out, done, length - done, start + done);
      if (!r.bytesRead) break;
      done += r.bytesRead;
    }
    return done === length ? out : out.subarray(0, done);
  } finally {
    await fh.close();
  }
}

/** Read the leading text header of NRRD/MetaImage and locate the data start. */
export async function readTextHeader(
  filePath: string,
  marker: RegExp,
  maxBytes = 4 * 1024 * 1024,
): Promise<{ text: string; dataStart: number }> {
  const stat = await fs.promises.stat(filePath);
  const bytes = await readRange(filePath, 0, Math.min(stat.size, maxBytes));
  const text = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('latin1');
  const match = marker.exec(text);
  if (!match) {
    // Detached NRRD headers may terminate at EOF without a blank separator.
    if (stat.size === bytes.length && /^NRRD\d{4}\r?\n/.test(text) && /^data\s*file\s*:\s*[^-\s]/im.test(text)) {
      return { text, dataStart: bytes.length };
    }
    throw new Error('unterminated text header');
  }
  const dataStart = match.index + match[0].length;
  // Binary payloads may contain arbitrary text resembling header fields.
  return { text: text.slice(0, dataStart), dataStart };
}

let tempCounter = 0;

/**
 * Keep reusable raw files separate from editor-owned temporary volumes.
 * A zero remote cache budget bypasses both reuse and publication of raw files.
 */
const MATERIALIZED_DIR = path.join(os.tmpdir(), 'niftispy-materialized-cache');
const MATERIALIZED_BUDGET = 2 * 1024 * 1024 * 1024;
const MATERIALIZED_MIN_AGE_MS = 10 * 60 * 1000;
let pruneScheduled = false;
let materializedCacheEnabled = true;

/** Applies to subsequent opens. Existing shared files may still serve other editors. */
export function setMaterializedCacheEnabled(enabled: boolean): void {
  materializedCacheEnabled = enabled;
}

function privateMode(st: fs.Stats): boolean {
  return process.platform === 'win32' || (st.uid === process.getuid?.() && (st.mode & 0o077) === 0);
}

async function isPrivateCacheDirectory(): Promise<boolean> {
  const st = await fs.promises.lstat(MATERIALIZED_DIR);
  return st.isDirectory() && privateMode(st);
}

/** Identity of the source file(s) used as a materialization cache key. */
export async function fileStamp(paths: string[]): Promise<string | null> {
  if (!materializedCacheEnabled) return null;
  try {
    const stats = await Promise.all(paths.map((p) => fs.promises.stat(p)));
    // Some network file systems return missing or imprecise inode numbers.
    return stats
      .map((st, i) => JSON.stringify([path.resolve(paths[i]), st.dev, st.size, st.mtimeMs, st.ctimeMs, st.ino]))
      .join('|');
  } catch {
    return null;
  }
}

export function isMaterializedCachePath(file: string): boolean {
  return path.dirname(file) === MATERIALIZED_DIR;
}

/** Materialized files are shared; per-editor cleanup must not delete them. */
export function tempFilesFor(file: string): string[] {
  return isMaterializedCachePath(file) ? [] : [file];
}

function rawCacheFile(cacheKey: string): string {
  return path.join(MATERIALIZED_DIR, createHash('sha256').update(cacheKey).digest('hex') + '.raw');
}

async function lookupRaw(file: string, bytes: number): Promise<boolean> {
  const st = await fs.promises.lstat(file);
  if (!st.isFile() || !privateMode(st) || st.nlink !== 1) throw new Error('Unsafe volume cache entry');
  if (st.size !== bytes) return false;
  // Avoid extra metadata writes while rapidly switching between tabs.
  if (Date.now() - st.mtimeMs > 1000) await fs.promises.utimes(file, new Date(), new Date()).catch(() => {});
  scheduleMaterializedPrune();
  return true;
}

const creating = new Map<string, Promise<string>>();

/** Check the immutable disk payload before reading, inflating or converting the source.
 * Concurrent editors may share a published result, never a private scratch file.
 */
export async function materializeVolume(
  sources: string[],
  variant: string,
  bytes: number,
  decode: () => Promise<Uint8Array>,
  initialStamp?: string | null,
): Promise<string> {
  const stamp = initialStamp === undefined ? await fileStamp(sources) : initialStamp;
  if (!stamp || !materializedCacheEnabled || bytes > MATERIALIZED_BUDGET) return writeTempVolume(await decode());
  const key = variant + ':' + stamp;
  const pending = creating.get(key);
  if (pending) {
    const file = await pending;
    if (materializedCacheEnabled && isMaterializedCachePath(file)) return file;
    return writeTempVolume(await decode());
  }
  const work = async () => {
    const file = rawCacheFile(key);
    try {
      if ((await isPrivateCacheDirectory()) && (await lookupRaw(file, bytes))) return file;
    } catch {
      // A cache miss or unsafe cache entry must not prevent opening the image.
    }
    const data = await decode();
    if (data.byteLength !== bytes) throw new Error('Incorrect materialized volume size');
    if (materializedCacheEnabled && (await fileStamp(sources)) !== stamp)
      throw new Error('Volume changed during decoding. Reopen the image.');
    return writeTempVolume(data, key);
  };
  const task = work();
  creating.set(key, task);
  try {
    return await task;
  } finally {
    creating.delete(key);
  }
}

/** Persist a materialized volume under a private temp directory (or cache). */
export async function writeTempVolume(data: Uint8Array, cacheKey?: string): Promise<string> {
  if (!cacheKey || !materializedCacheEnabled || data.byteLength > MATERIALIZED_BUDGET) {
    const dir = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'niftispy-'));
    const file = path.join(dir, `volume-${process.pid}-${tempCounter++}.raw`);
    try {
      await fs.promises.writeFile(file, data, { mode: 0o600, flag: 'wx' });
      return file;
    } catch (err) {
      await removeTempVolumes([file]);
      throw err;
    }
  }

  try {
    await fs.promises.mkdir(MATERIALIZED_DIR, { recursive: true, mode: 0o700 });
    // mkdir's mode is ignored if a shared temporary directory already exists.
    if (!(await isPrivateCacheDirectory())) return writeTempVolume(data);
    const file = rawCacheFile(cacheKey);
    try {
      if (await lookupRaw(file, data.byteLength)) return file;
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== 'ENOENT') throw err;
    }

    const tmp = `${file}.${process.pid}.${tempCounter++}.tmp`;
    const handle = await fs.promises.open(tmp, 'wx', 0o600);
    try {
      try {
        await handle.writeFile(data);
      } finally {
        await handle.close();
      }
      await fs.promises.rename(tmp, file);
    } catch (err) {
      await fs.promises.rm(tmp, { force: true }).catch(() => {});
      throw err;
    }
    scheduleMaterializedPrune();
    return file;
  } catch {
    // Cache is optional; fall back to a per-open temp.
    return writeTempVolume(data);
  }
}

function scheduleMaterializedPrune(): void {
  if (pruneScheduled) return;
  pruneScheduled = true;
  const timer = setTimeout(() => {
    pruneScheduled = false;
    void pruneMaterializedCache();
  }, 1000);
  timer.unref?.();
}

async function pruneMaterializedCache(): Promise<void> {
  try {
    if (!materializedCacheEnabled || !(await isPrivateCacheDirectory())) return;
    const names = await fs.promises.readdir(MATERIALIZED_DIR);
    const entries: Array<{ file: string; size: number; mtimeMs: number }> = [];
    for (const name of names) {
      // Include files from older versions which used 40-character names.
      if (!/^(?:[a-f0-9]{40}|[a-f0-9]{64})\.raw$/.test(name)) continue;
      const file = path.join(MATERIALIZED_DIR, name);
      const st = await fs.promises.lstat(file).catch(() => null);
      if (st?.isFile() && privateMode(st)) entries.push({ file, size: st.size, mtimeMs: st.mtimeMs });
    }
    let total = entries.reduce((sum, e) => sum + e.size, 0);
    if (total <= MATERIALIZED_BUDGET) return;
    entries.sort((a, b) => a.mtimeMs - b.mtimeMs);
    const now = Date.now();
    for (const entry of entries) {
      if (total <= MATERIALIZED_BUDGET) break;
      // Only evict files that have not been touched recently, so an open
      // editor's random-access reads cannot be pulled out from under it.
      if (now - entry.mtimeMs < MATERIALIZED_MIN_AGE_MS) continue;
      await fs.promises.rm(entry.file, { force: true }).catch(() => {});
      total -= entry.size;
    }
  } catch {
    // Pruning is best-effort.
  }
}

/** Remove all files produced by writeTempVolume (and their private dirs). */
export async function removeTempVolumes(files: string[] | undefined): Promise<void> {
  if (!files || files.length === 0) return;
  await Promise.all(
    files.map(async (file) => {
      try {
        const dir = path.dirname(file);
        // Shared artifacts are pruned centrally. Only remove our own file
        // and its empty editor directory, never recursively remove siblings.
        if (dir === MATERIALIZED_DIR) return;
        await fs.promises.rm(file, { force: true });
        if (path.basename(dir).startsWith('niftispy-') && path.dirname(dir) === os.tmpdir()) {
          await fs.promises.rmdir(dir);
        }
      } catch {
        // temp cleanup must never fail the editor
      }
    }),
  );
}

/** In-place byte swap for 2/4/8-byte big-endian data. */
export function swapBytes(data: Uint8Array, bytes: number): Uint8Array {
  if (bytes < 2) return data;
  const copy = data.byteOffset === 0 && data.byteLength === data.buffer.byteLength ? data : new Uint8Array(data);
  const buffer = Buffer.from(copy.buffer, copy.byteOffset, copy.byteLength);
  if (bytes === 2) buffer.swap16();
  else if (bytes === 4) buffer.swap32();
  else if (bytes === 8) buffer.swap64();
  else throw new Error('unsupported bytes per voxel');
  return copy;
}

/** Big-endian raw volume → little-endian copy (viewer/GPU assume LE). */
export function ensureLittleEndian(data: Uint8Array, bytes: number): Uint8Array {
  return swapBytes(data, bytes);
}

/** Convert a Node Buffer / typed array into an exact-size Uint8Array copy. */
export function toU8(data: Uint8Array): Uint8Array {
  if (data.byteOffset === 0 && data.byteLength === data.buffer.byteLength) return data;
  return new Uint8Array(data);
}

/** Create a raw-data view for a typed array (little-endian typed arrays). */
export function typedToU8(data: ArrayBufferView): Uint8Array {
  return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
}

/** Minimal sform from direction cosines + spacing + origin. */
/**
 * sform from per-axis world directions (columns) in RAS.
 * `directions[j]` is the direction of voxel axis `j`.
 */
export function sformFromDirections(
  directions: number[][],
  spacing: [number, number, number],
  origin: [number, number, number],
): number[][] {
  const sform = [
    [0, 0, 0, origin[0]],
    [0, 0, 0, origin[1]],
    [0, 0, 0, origin[2]],
  ];
  for (let axis = 0; axis < 3; axis++) {
    const dir = directions[axis] || [0, 0, 0];
    for (let row = 0; row < 3; row++) {
      sform[row][axis] = (dir[row] || 0) * spacing[axis];
    }
  }
  return sform;
}

export function normalize3(v: number[]): number[] {
  const n = Math.hypot(v[0] || 0, v[1] || 0, v[2] || 0);
  return n > 0 ? [v[0] / n, v[1] / n, v[2] / n] : [0, 0, 0];
}

export function cross3(a: number[], b: number[]): number[] {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

/** LPS → RAS coordinate/direction conversion. */
export function lpsToRas(v: number[]): number[] {
  return [-v[0], -v[1], v[2]];
}
