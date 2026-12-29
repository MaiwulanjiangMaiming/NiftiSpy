import { MipProjection, type MipResult, type MipView } from './mip';
import type { TypedArray } from './types';
import type { MipRequest } from '../worker/projection';

const slabBytes = 2 * 1024 * 1024;

/** Main thread fallback (and small drag previews). MessageChannel yields to
 * input/rendering, even when Electron throttles nested setTimeout calls. */
export function cooperativeProjection(
  rot: number[],
  interactive: boolean,
  view: MipView,
  signal: AbortSignal,
): Promise<MipResult | null> {
  return new Promise((resolve, reject) => {
    const projection = new MipProjection(rot, interactive, view);
    const count = projection.result.data.length;
    const channel = new MessageChannel();
    const close = () => {
      channel.port1.close();
      channel.port2.close();
    };
    const { nx, ny, nz } = view.header;
    const stride = interactive
      ? 256
      : Math.max(1, Math.min(128, Math.floor(32768 / Math.max(nx, ny, nz, (nx * ny * nz) / count))));
    let pos = 0;
    channel.port1.onmessage = () => {
      try {
        if (signal.aborted) {
          close();
          resolve(null);
          return;
        }
        const until = performance.now() + 2;
        do {
          const next = Math.min(pos + stride, count);
          projection.prepare(pos, next);
          projection.accumulate(view.volumeData, 0, pos, next);
          pos = next;
        } while (pos < count && performance.now() < until);
        if (pos < count) channel.port2.postMessage(0);
        else {
          close();
          resolve(projection.finish());
        }
      } catch (err) {
        close();
        reject(err);
      }
    };
    channel.port2.postMessage(0);
  });
}

function backgroundProjection(
  worker: Worker,
  rotation: number[],
  view: MipView,
  signal: AbortSignal,
): Promise<MipResult | null> {
  const { volumeData: src, ...settings } = view;
  const { nx, ny, nz } = settings.header;
  const plane = nx * ny,
    step = Math.max(1, Math.floor(slabBytes / (plane * src.BYTES_PER_ELEMENT)));
  return new Promise<MipResult | null>((resolve, reject) => {
    let startZ = 0;
    let timer: ReturnType<typeof setTimeout>;
    const stop = () => {
      clearTimeout(timer);
      signal.removeEventListener('abort', cancel);
      worker.terminate();
    };
    const cancel = () => {
      stop();
      resolve(null);
    };
    const fail = () => {
      stop();
      reject(new Error('Projection worker unavailable'));
    };
    const post = (request: MipRequest, transfers: Transferable[] = []) => {
      clearTimeout(timer);
      timer = setTimeout(fail, 15000);
      worker.postMessage(request, transfers);
    };
    worker.onerror = fail;
    worker.onmessageerror = fail;
    worker.onmessage = ({ data }) => {
      if (signal.aborted) {
        cancel();
        return;
      }
      if (data.type === 'mipDone') {
        stop();
        resolve(data.result);
        return;
      }
      if (data.type !== 'mipReady' || startZ >= nz) {
        fail();
        return;
      }
      const end = Math.min(nz, startZ + step);
      try {
        const slice = src.subarray(startZ * plane, end * plane);
        // Only the scratch slab is transferable. Keep the original volume
        // and any neighbouring time points available for simultaneous input.
        const Ctor = src.constructor as new (buffer: ArrayBuffer, offset: number, n: number) => TypedArray;
        const slab = new Ctor(data.buffer ?? new ArrayBuffer(slice.byteLength), 0, slice.length);
        slab.set(slice);
        post({ type: 'mipSlab', data: slab, startZ, last: end === nz }, [slab.buffer as ArrayBuffer]);
        startZ = end;
      } catch {
        fail();
      }
    };
    signal.addEventListener('abort', cancel, { once: true });
    try {
      post({ type: 'mipStart', settings, rotation });
    } catch {
      fail();
    }
  });
}

/** A single latest request. Cache intensities only; color, viewport and
 * window changes do not invalidate a projection. */
export class MipRunner {
  // Each settled result is at most 448² float32 pixels. Eight recent
  // views (under 6.2 MiB total) can survive image and timepoint switches
  // without retaining a reference to any source volume or worker.
  private readonly complete = new Map<string, MipResult>();
  private active?: { key: string; abort: AbortController; promise: Promise<MipResult | null> };
  constructor(private readonly url: () => Promise<string>) {}

  cancel(): void {
    this.active?.abort.abort();
    this.active = undefined;
  }

  run(key: string, rot: number[], interactive: boolean, view: MipView): Promise<MipResult | null> {
    if (this.active?.key === key) return this.active.promise;
    this.cancel();
    const cached = !interactive && this.complete.get(key);
    if (cached) {
      this.complete.delete(key);
      this.complete.set(key, cached);
      return Promise.resolve(cached);
    }
    const abort = new AbortController();
    const promise = this.compute(rot.slice(), interactive, view, abort.signal)
      .then((result) => {
        if (abort.signal.aborted) return null;
        if (result && !interactive) {
          this.complete.set(key, result);
          if (this.complete.size > 8) this.complete.delete(this.complete.keys().next().value!);
        }
        return result;
      })
      .finally(() => {
        if (this.active?.abort === abort) this.active = undefined;
      });
    this.active = { key, abort, promise };
    return promise;
  }

  private async compute(rot: number[], interactive: boolean, view: MipView, signal: AbortSignal) {
    const planeBytes = view.header.nx * view.header.ny * view.volumeData.BYTES_PER_ELEMENT;
    if (!interactive && planeBytes <= slabBytes * 2 && typeof Worker !== 'undefined') {
      try {
        const url = await this.url();
        if (signal.aborted) return null;
        return await backgroundProjection(new Worker(url), rot, view, signal);
      } catch {
        // CSP, missing worker script, or an unsupported transfer. The
        // untouched input remains available to the bounded fallback.
      }
    }
    if (signal.aborted) return null;
    return cooperativeProjection(rot, interactive, view, signal);
  }
}
