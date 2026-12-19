/**
 * Extension-host side of the Remote-SSH slice relay.
 *
 * In a Remote-SSH window the webview cannot reliably reach VS Code's forwarded
 * proxy port: the forward may take seconds to accept connections or be refused
 * outright. The host can always reach its own loopback proxy, so it fetches one
 * plane here and posts the bytes to the webview.
 *
 * Transport v1 always requested scaled Float32 (`fmt=f32`). That is simple but
 * doubles (int16) or quadruples (int8) the bytes that must cross the SSH tunnel.
 * Transport v2 keeps the proxy's native integer plane and lets the proxy gzip
 * it, then the webview expands it with `decodeRawSlice` after inflating. The
 * relay also keeps a keep-alive HTTP agent so a burst of prefetches reuses one
 * loopback connection instead of opening a socket per plane.
 */
import * as http from 'http';

export type HostSliceFormat = 'raw' | 'f32';

export interface HostSliceRelayOptions {
  /** Ask the proxy for `Content-Encoding: gzip` (only useful across a tunnel). */
  acceptGzip?: boolean;
  priority?: 'user' | 'background';
  timeoutMs?: number;
  signal?: AbortSignal;
}

export interface HostSliceRelayResult {
  status: number;
  width: number;
  height: number;
  factor: number;
  format: HostSliceFormat;
  /** NIfTI datatype code for raw planes, 0 for Float32 planes. */
  dtype: number;
  slope: number;
  inter: number;
  /** Body is gzip-compressed; the webview must inflate before decoding. */
  gzip: boolean;
  /** Wire bytes exactly as received (compressed when `gzip` is true). */
  data: Buffer;
  /** Uncompressed plane size, used to validate the decoded payload. */
  expectedBytes: number;
  encodedBytes: number;
  serverTiming: string;
}

let agent: http.Agent | null = null;

function relayAgent(): http.Agent {
  if (!agent) {
    agent = new http.Agent({
      keepAlive: true,
      maxSockets: 8,
      maxFreeSockets: 8,
      // A forwarded tunnel can go silent without closing the socket; keep the
      // free pool small and let the per-request timeout own the live socket.
      timeout: 30_000,
    });
  }
  return agent;
}

/** Release pooled loopback sockets when the owning provider is disposed. */
export function disposeHostSliceAgent(): void {
  agent?.destroy();
  agent = null;
}

/** Bytes per voxel for the raw slice formats the proxy can emit. */
export function rawSliceBytesPerVoxel(dtype: number): number {
  if (dtype === 2 || dtype === 256) return 1;
  if (dtype === 4 || dtype === 512) return 2;
  return 0;
}

function headerNumber(value: string | string[] | undefined, fallback: number): number {
  const raw = Array.isArray(value) ? value[0] : value;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : fallback;
}

/**
 * Fetch one plane from the host's own loopback proxy.
 *
 * Requests are bounded by `timeoutMs` and can be cancelled through `signal`;
 * the proxy aborts its extraction when the response socket closes, so a stale
 * wheel tick stops costing remote CPU as soon as the host drops the request.
 */
export function fetchHostSlice(url: string, options: HostSliceRelayOptions = {}): Promise<HostSliceRelayResult> {
  return new Promise<HostSliceRelayResult>((resolve, reject) => {
    const timeoutMs = options.timeoutMs ?? 30_000;
    const headers: Record<string, string> = {
      'X-NiftiSpy-Priority': options.priority === 'background' ? 'background' : 'user',
    };
    if (options.acceptGzip) headers['Accept-Encoding'] = 'gzip';

    let settled = false;
    const finish = (fn: () => void): void => {
      if (settled) return;
      settled = true;
      fn();
    };

    const req = http.get(url, { agent: relayAgent(), timeout: timeoutMs, headers, signal: options.signal }, (res) => {
      const chunks: Buffer[] = [];
      res.on('data', (chunk: Buffer) => chunks.push(chunk));
      res.on('error', (err) => finish(() => reject(err)));
      res.on('end', () => {
        if (settled) return;
        const status = res.statusCode || 0;
        if (status !== 200) {
          finish(() => reject(new Error(`slice HTTP ${status}`)));
          return;
        }
        const width = headerNumber(res.headers['x-width'], 0);
        const height = headerNumber(res.headers['x-height'], 0);
        const factor = Math.max(1, Math.floor(headerNumber(res.headers['x-factor'], 1)));
        if (!width || !height) {
          finish(() => reject(new Error('slice response is missing X-Width/X-Height')));
          return;
        }
        const format: HostSliceFormat =
          String(res.headers['x-niftispy-slice-format'] || '').toLowerCase() === 'raw' ? 'raw' : 'f32';
        const dtype = format === 'raw' ? Math.floor(headerNumber(res.headers['x-niftispy-dtype'], 0)) : 0;
        const slope = headerNumber(res.headers['x-niftispy-slope'], 1) || 1;
        const inter = headerNumber(res.headers['x-niftispy-inter'], 0);
        const bytesPerVoxel = format === 'raw' ? rawSliceBytesPerVoxel(dtype) : 4;
        if (!bytesPerVoxel) {
          finish(() => reject(new Error(`unsupported raw slice dtype ${dtype}`)));
          return;
        }
        const expectedBytes = width * height * bytesPerVoxel;
        const gzip = String(res.headers['content-encoding'] || '')
          .toLowerCase()
          .split(',')
          .some((part) => part.trim() === 'gzip');
        const data = Buffer.concat(chunks);
        // Compressed bodies can only be size-checked after inflating; the
        // webview owns that check. Plain bodies are validated here so a
        // truncated loopback response never reaches the renderer.
        if (!gzip && data.byteLength !== expectedBytes) {
          finish(() =>
            reject(
              new Error(
                `slice payload ${data.byteLength}B does not match ${width}x${height} (${expectedBytes}B expected)`,
              ),
            ),
          );
          return;
        }
        finish(() =>
          resolve({
            status,
            width,
            height,
            factor,
            format,
            dtype,
            slope,
            inter,
            gzip,
            data,
            expectedBytes,
            encodedBytes: data.byteLength,
            serverTiming: String(res.headers['server-timing'] || ''),
          }),
        );
      });
    });

    req.on('timeout', () => {
      req.destroy(new Error(`host slice request timed out after ${timeoutMs}ms`));
    });
    req.on('error', (err) => finish(() => reject(err)));
    options.signal?.addEventListener(
      'abort',
      () => {
        req.destroy(new DOMException('Aborted', 'AbortError'));
      },
      { once: true },
    );
  });
}
