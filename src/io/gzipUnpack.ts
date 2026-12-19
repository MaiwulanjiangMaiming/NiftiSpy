import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import * as zlib from 'zlib';
import { createHash, randomUUID } from 'crypto';
import { Transform } from 'stream';
import { pipeline } from 'stream/promises';
import { parseNiiHeaderQuick } from '../nifti/headerParser';
import { waitForRead } from './fileReader';

export interface GzipCacheOptions {
  directory?: string;
  budgetBytes?: number;
  signal?: AbortSignal;
  onChunk?: (chunk: Buffer, offset: number) => void;
  onProgress?: (pct: number) => void;
}
const DEFAULT_BUDGET = 4 * 1024 ** 3;
interface CacheBuild {
  promise: Promise<string | null>;
  controller: AbortController;
  budget: number;
  clients: number;
  settled: boolean;
}
const inflight = new Map<string, CacheBuild>();
// Serialise reservations as well as eviction: concurrent volumes share one budget.
let reservationQueue: Promise<unknown> = Promise.resolve();
const reservations = new Map<string, number>();

// A volume being viewed must not disappear under a concurrent LRU eviction.
// Pins store no voxel data and are released at idle cleanup or panel disposal.
const pins = new Map<string, number>();
export function pinGzipCache(file: string, signal: AbortSignal): void {
  if (signal.aborted) return;
  pins.set(file, (pins.get(file) || 0) + 1);
  signal.addEventListener(
    'abort',
    () => {
      const left = (pins.get(file) || 1) - 1;
      if (left) pins.set(file, left);
      else pins.delete(file);
    },
    { once: true },
  );
}

export function gzipCacheDirectory(directory?: string): string {
  return path.resolve(directory || path.join(os.tmpdir(), 'niftispy-cache-v2'));
}

/** Require a private directory on the host, distinct from the source folder
 * (including aliases). A bad setting is a cache miss, never a sidecar. */
export async function prepareCacheDirectory(source: string, dir: string, create = true): Promise<boolean> {
  try {
    if (path.resolve(path.dirname(source)) === path.resolve(dir)) return false;
    if (create) await fs.promises.mkdir(dir, { recursive: true, mode: 0o700 });
    const stat = await fs.promises.lstat(dir);
    if (
      !stat.isDirectory() ||
      (process.platform !== 'win32' &&
        (stat.uid !== process.getuid?.() || (stat.mode & 0o077) !== 0 || (create && !(stat.mode & 0o200))))
    )
      return false;
    const [parent, realDir, realSource] = await Promise.all([
      fs.promises.realpath(path.dirname(source)),
      fs.promises.realpath(dir),
      fs.promises.realpath(source),
    ]);
    return parent !== realDir && path.dirname(realSource) !== realDir;
  } catch {
    return false;
  }
}

/** gzip ISIZE is only a hint: sizes above 4 GiB wrap around. */
export async function readGzipISize(gzPath: string): Promise<number> {
  const fd = await fs.promises.open(gzPath, 'r');
  try {
    const stat = await fd.stat();
    if (stat.size < 8) return 0;
    const buf = Buffer.alloc(4);
    const { bytesRead } = await fd.read(buf, 0, 4, stat.size - 4);
    if (bytesRead !== 4) throw new Error('Truncated gzip trailer');
    return buf.readUInt32LE(0);
  } finally {
    await fd.close();
  }
}

export async function gzipCacheIdentity(
  gzPath: string,
  directory?: string,
): Promise<{ key: string; output: string; identity: string }> {
  const real = await fs.promises.realpath(gzPath);
  const st = await fs.promises.stat(real);
  const identity = JSON.stringify([os.hostname(), real, st.dev, st.ino, st.size, st.mtimeMs, st.ctimeMs]);
  const key = createHash('sha256').update(identity).digest('hex');
  return {
    key,
    identity: key,
    output: path.join(gzipCacheDirectory(directory), key + '.nii'),
  };
}

// Inventory only managed names, including orphaned metadata. Run independent
// stats in parallel, and charge in-flight reservations only to their directory.
async function usage(dir: string) {
  const groups = new Map<string, { file: string; bytes: number; used: number }>();
  const names = await fs.promises.readdir(dir);
  await Promise.all(
    names.map(async (name) => {
      const match = /^([a-f0-9]{64}\.(?:nii|niftispy-index))(?:\.json|\.preview)?$/.exec(name);
      if (!match) return;
      const stat = await fs.promises.lstat(path.join(dir, name)).catch((error) => {
        if (error.code !== 'ENOENT') throw error;
        return null;
      });
      if (!stat) return;
      const file = path.join(dir, match[1]);
      const entry = groups.get(file) || { file, bytes: 0, used: 0 };
      entry.bytes += stat.size;
      if (name === match[1] + '.json') entry.used = stat.mtimeMs;
      groups.set(file, entry);
    }),
  );
  for (const [file, bytes] of reservations) {
    if (path.dirname(file) !== dir) continue;
    const entry = groups.get(file) || { file, bytes: 0, used: 0 };
    entry.bytes = Math.max(entry.bytes, bytes);
    groups.set(file, entry);
  }
  const entries = [...groups.values()];
  const used = entries.reduce((sum, e) => sum + e.bytes, 0);
  return { entries, used };
}

// LRU touches metadata only. Keep data timestamps stable so an equal-length
// rewrite or a replacement between two slice requests cannot mix volumes.
function unpackStamp(st: fs.Stats): string {
  return [st.dev, st.ino, st.size, st.mtimeMs, st.ctimeMs].join(':');
}

async function readManifest(file: string) {
  const name = file + '.json';
  const st = await fs.promises.lstat(name);
  if (!st.isFile() || st.size > 1024) throw new Error('Invalid cache manifest');
  const meta = JSON.parse(await fs.promises.readFile(name, 'utf8'));
  if (meta.identity !== path.basename(file, '.nii')) throw new Error('Incorrect cache identity');
  return { meta, size: st.size };
}

/** The first read verifies the persisted stamp; subsequent reads only stat the volume. */
export async function verifiedUnpackStamp(file: string, expected?: string): Promise<string | null> {
  try {
    const st = await fs.promises.lstat(file);
    if (!st.isFile()) return null;
    const stamp = unpackStamp(st);
    if (expected) return expected === stamp ? stamp : null;
    const { meta } = await readManifest(file);
    return meta.version === 3 && meta.bytes === st.size && meta.stamp === stamp ? stamp : null;
  } catch {
    return null;
  }
}

// A configured directory may contain unrelated hashed .nii files. Never
// evict one without our matching metadata, even if its filename looks valid.
async function managedVolume(file: string): Promise<boolean> {
  try {
    const { meta } = await readManifest(file);
    return meta.version === 2 || meta.version === 3;
  } catch {
    return false;
  }
}

async function reserve(output: string, bytes: number, budget: number): Promise<boolean> {
  const operation = reservationQueue.then(async () => {
    if (!Number.isFinite(budget) || bytes > budget || budget <= 0) return false;
    const dir = path.dirname(output);
    const { entries, used: total } = await usage(dir);
    let used = total;
    for (const e of entries.sort((a, b) => a.used - b.used)) {
      if (used + bytes <= budget) break;
      if (pins.has(e.file) || reservations.has(e.file) || inflight.has(e.file) || e.file === output) continue;
      if (!e.file.endsWith('.nii') || !(await managedVolume(e.file))) continue;
      const remove = (file: string) =>
        fs.promises.unlink(file).then(
          () => true,
          (error) => error.code === 'ENOENT',
        );
      if (!(await remove(e.file))) continue;
      const removed = await Promise.all(['.json', '.preview'].map((suffix) => remove(e.file + suffix)));
      if (removed.every(Boolean)) used -= e.bytes;
    }
    if (used + bytes > budget) return false;
    if (bytes) {
      try {
        const disk = await fs.promises.statfs(dir);
        if (Number(disk.bavail) * Number(disk.bsize) < bytes + 64 * 1024 ** 2) return false;
      } catch {
        /* statfs is unavailable on some remote file systems. */
      }
      reservations.set(output, bytes);
    }
    return true;
  });
  reservationQueue = operation.catch(() => {});
  return operation;
}

/** Native streaming inflate into an atomic, identity-validated, quota-bound seekable cache. */
export async function unpackGzipToCache(gzPath: string, options: GzipCacheOptions = {}): Promise<string | null> {
  if (options.signal?.aborted) throw new DOMException('Aborted', 'AbortError');
  if (options.budgetBytes !== undefined && options.budgetBytes <= 0) return null;
  const info = await gzipCacheIdentity(gzPath, options.directory);
  let job = inflight.get(info.output);
  const budget = options.budgetBytes ?? DEFAULT_BUDGET;
  if (job && (job.controller.signal.aborted || job.budget !== budget)) {
    const pending = job.promise.catch(() => {});
    if (options.signal) await waitForRead(pending, options.signal);
    else await pending;
    return unpackGzipToCache(gzPath, options);
  }
  if (!job) {
    const controller = new AbortController();
    job = { controller, budget, clients: 0, settled: false, promise: Promise.resolve(null) };
    const current = job;
    current.promise = build(gzPath, info, { ...options, signal: controller.signal }).finally(() => {
      current.settled = true;
      if (inflight.get(info.output) === current) inflight.delete(info.output);
    });
    inflight.set(info.output, current);
  }
  const shared = job;
  shared.clients++;
  return new Promise<string | null>((resolve, reject) => {
    let finished = false;
    const finish = () => {
      if (finished) return false;
      finished = true;
      options.signal?.removeEventListener('abort', abort);
      shared.clients--;
      if (!shared.clients && !shared.settled) shared.controller.abort();
      return true;
    };
    const abort = () => {
      const lastConsumer = shared.clients === 1;
      if (!finish()) return;
      const error = new DOMException('Aborted', 'AbortError');
      // The final consumer observes cancellation only after temporary files are removed.
      if (lastConsumer)
        shared.promise.then(
          () => reject(error),
          () => reject(error),
        );
      else reject(error);
    };
    options.signal?.addEventListener('abort', abort, { once: true });
    if (options.signal?.aborted) abort();
    shared.promise.then(
      (value) => {
        if (finish()) resolve(value);
      },
      (error) => {
        if (finish()) reject(error);
      },
    );
  });
}

async function build(
  gzPath: string,
  info: Awaited<ReturnType<typeof gzipCacheIdentity>>,
  options: GzipCacheOptions,
): Promise<string | null> {
  const { output, identity } = info;
  const budget = options.budgetBytes ?? DEFAULT_BUDGET;
  if (budget <= 0) return null;
  if (!(await prepareCacheDirectory(gzPath, path.dirname(output)))) return null;
  try {
    const [{ meta, size }, st] = await Promise.all([readManifest(output), fs.promises.lstat(output)]);
    if (!st.isFile()) return null;
    // Version 2 had no unpacked-file stamp. Rebuild once from the source.
    if (meta.version === 3 && st.size === meta.bytes && meta.stamp === unpackStamp(st)) {
      if (st.size + size > budget) return null;
      let fits = await reserve(output, 0, budget).catch(() => false);
      if (!fits && !pins.has(output)) {
        await fs.promises.unlink(output + '.preview').catch(() => {});
        fits = await reserve(output, 0, budget).catch(() => false);
      }
      if (!fits) return null;
      await fs.promises.utimes(output + '.json', new Date(), new Date()).catch(() => {});
      options.onProgress?.(100);
      return output;
    }
  } catch {
    /* A missing/partial cache entry is rebuilt. */
  }
  if (pins.has(output)) return null;
  if (await fs.promises.lstat(output).catch(() => null)) {
    if (!(await managedVolume(output))) return null;
  }
  for (const suffix of ['', '.json', '.preview']) await fs.promises.unlink(output + suffix).catch(() => {});
  const hint = await readGzipISize(gzPath);
  // ISIZE cannot be trusted to size the reservation; the header below validates the true length.
  if (!(await reserve(output, Math.max(544, hint) + 1024, budget).catch(() => false))) return null;
  const tmp = output + '.' + randomUUID() + '.tmp';
  let offset = 0,
    expected = 0,
    headerBytes = Buffer.alloc(0);
  try {
    const input = fs.createReadStream(gzPath, { highWaterMark: 1024 * 1024 });
    const tap = new Transform({
      transform(chunk: Buffer, _encoding, callback) {
        try {
          if (!expected) {
            headerBytes = Buffer.concat([headerBytes, chunk.subarray(0, 544 - headerBytes.length)]);
            const h = parseNiiHeaderQuick(headerBytes);
            if (h) {
              expected =
                h.voxOffset + h.nx * h.ny * h.nz * Math.max(1, h.nt || 1) * Math.max(1, h.nu || 1) * h.bytesPerVoxel;
              if (
                !Number.isSafeInteger(expected) ||
                expected < 348 ||
                expected > budget ||
                expected > (reservations.get(output) || 0)
              ) {
                // A wrapping ISIZE must not bypass the reserved disk budget.
                throw new Error('NIfTI volume exceeds disk cache reservation');
              }
              headerBytes = Buffer.alloc(0);
            } else if (headerBytes.length >= 544) throw new Error('Invalid NIfTI header');
          }
          if (offset + chunk.length > budget || offset + chunk.length > (reservations.get(output) || 0))
            throw new Error('Disk cache budget exceeded');
          options.onChunk?.(chunk, offset);
          offset += chunk.length;
          options.onProgress?.(expected ? Math.min(99, Math.floor((offset / expected) * 100)) : 0);
          callback(null, chunk);
        } catch (error) {
          callback(error as Error);
        }
      },
    });
    await pipeline(
      input,
      zlib.createGunzip({ chunkSize: 512 * 1024 }),
      tap,
      fs.createWriteStream(tmp, { flags: 'wx', mode: 0o600, highWaterMark: 1024 ** 2 }),
      { signal: options.signal },
    );
    if (!expected || offset < expected || offset >>> 0 !== hint)
      throw new Error('Truncated or inconsistent gzip volume');
    if ((await gzipCacheIdentity(gzPath, options.directory)).identity !== identity)
      throw new Error('Source changed during decompression');
    const before = await fs.promises.lstat(tmp);
    options.signal?.throwIfAborted();
    await fs.promises.rename(tmp, output);
    try {
      // rename may itself advance ctime. Record the final data inode.
      const st = await fs.promises.lstat(output);
      if (
        !st.isFile() ||
        st.dev !== before.dev ||
        st.ino !== before.ino ||
        st.size !== offset ||
        st.mtimeMs !== before.mtimeMs
      )
        throw new Error('Unpacked file changed during publication');
      const metadata = JSON.stringify({ version: 3, identity, bytes: offset, stamp: unpackStamp(st) });
      await fs.promises.writeFile(tmp + '.json', metadata, { mode: 0o600, flag: 'wx' });
      options.signal?.throwIfAborted();
      await fs.promises.rename(tmp + '.json', output + '.json');
    } catch (error) {
      await fs.promises.unlink(output).catch(() => {});
      throw error;
    }
    options.onProgress?.(100);
    return output;
  } catch (error) {
    if (options.signal?.aborted) throw error;
    return null;
  } finally {
    reservations.delete(output);
    await fs.promises.unlink(tmp).catch(() => {});
    await fs.promises.unlink(tmp + '.json').catch(() => {});
  }
}

/** Persist only when metadata and preview fit alongside completed and in-flight volumes. */
export async function persistGzipPreview(file: string, data: Buffer, budgetBytes = DEFAULT_BUDGET): Promise<void> {
  const operation = reservationQueue.then(async () => {
    if (!(await fs.promises.stat(file).catch(() => null))) return;
    const dir = path.dirname(file);
    const { used } = await usage(dir);
    const previous = await fs.promises.lstat(file + '.preview').catch(() => null);
    if (used - (previous?.size || 0) + data.length > budgetBytes) return;
    const tmp = file + '.' + randomUUID() + '.tmp';
    try {
      await fs.promises.writeFile(tmp, data, { mode: 0o600 });
      await fs.promises.rename(tmp, file + '.preview');
    } finally {
      await fs.promises.unlink(tmp).catch(() => {});
    }
  });
  reservationQueue = operation.catch(() => {});
  await operation;
}
