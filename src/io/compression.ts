import * as http from 'http';
import { isWanRemote } from '../remoteEnv';
import * as https from 'https';
import * as fs from 'fs';
import * as stream from 'stream';
import * as zlib from 'zlib';
import { decodeVoxel, extractAxialSliceFromRange } from '../nifti/sliceExtractor';
import { parseNiiHeaderQuick, type NiiHeader } from '../nifti/headerParser';
import { getAgentForUrl } from './fileReader';

export function shouldCompress(req: http.IncomingMessage): boolean {
  const acceptEncoding = req.headers['accept-encoding'] || '';
  if (!acceptEncoding.split(',').some((part) => /^\s*gzip\s*(?:;\s*q=(?!0(?:\.0*)?\s*$)[0-9.]+)?\s*$/i.test(part)))
    return false;
  // A localhost port forwarded by Remote-SSH still crosses the network.
  const host = req.headers['host'] || '';
  if (!isWanRemote() && /^(127\.0\.0\.1|localhost|\[::1\])(?::|$)/i.test(host)) return false;
  return true;
}

export function compressResponse(
  data: Buffer,
  req: http.IncomingMessage,
  res: http.ServerResponse,
  contentType: string,
  extraHeaders?: Record<string, string>,
): void {
  const headers: Record<string, string> = {
    'Content-Type': contentType,
    ...extraHeaders,
  };

  const queuedTiming = res.getHeader('Server-Timing');
  if (queuedTiming && extraHeaders?.['Server-Timing'])
    headers['Server-Timing'] = `${queuedTiming}, ${extraHeaders['Server-Timing']}`;
  const priorVary = res.getHeader('Vary');
  res.setHeader('Vary', priorVary ? `${String(priorVary)}, Accept-Encoding` : 'Accept-Encoding');
  const encodeStartedAt = performance.now();
  const send = (compressed?: Buffer) => {
    if (res.destroyed || res.writableEnded) return;
    const body = compressed && compressed.length < data.length ? compressed : data;
    if (body !== data) headers['Content-Encoding'] = 'gzip';
    headers['Content-Length'] = String(body.length);
    if (headers['Server-Timing'])
      headers['Server-Timing'] += `, encode;dur=${(performance.now() - encodeStartedAt).toFixed(2)}`;
    res.writeHead(200, headers);
    res.end(body);
  };
  if (data.length >= 1024 && shouldCompress(req)) {
    // Larger planes use libuv's zlib worker pool, leaving the extension host responsive.
    if (data.length < 64 * 1024) send(zlib.gzipSync(data, { level: 1 }));
    else zlib.gzip(data, { level: 1 }, (error, compressed) => send(error ? undefined : compressed));
  } else send();
}

export function gunzipAsync(data: Uint8Array, signal?: AbortSignal): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    zlib.gunzip(Buffer.from(data.buffer, data.byteOffset, data.byteLength), (err, result) => {
      if (signal?.aborted) {
        reject(new DOMException('Aborted', 'AbortError'));
        return;
      }
      if (err) reject(err);
      else resolve(new Uint8Array(result.buffer, result.byteOffset, result.byteLength));
    });
  });
}

type GzipSource = { type: 'file'; path: string } | { type: 'http'; url: string };

function openGzipStream(source: GzipSource, signal?: AbortSignal): Promise<stream.Readable> {
  signal?.throwIfAborted();
  if (source.type === 'file') return Promise.resolve(fs.createReadStream(source.path, { signal }));
  return new Promise((resolve, reject) => {
    const transport = source.url.startsWith('https:') ? https : http;
    const request = transport.get(source.url, { agent: getAgentForUrl(source.url), signal }, (response) => {
      if (response.statusCode !== 200) {
        response.destroy();
        reject(new Error('HTTP ' + response.statusCode));
        return;
      }
      resolve(response);
    });
    request.once('error', reject);
    request.setTimeout(30_000, () => request.destroy(new Error('Gzip preview request timed out')));
  });
}

/** One sequential read. Retain at most the current sampled plane, even when
 * a slow source sends small chunks or the header has a large extension. */
async function* gzipPlanes(source: GzipSource, step: number, signal?: AbortSignal) {
  const input = await openGzipStream(source, signal);
  const gunzip = zlib.createGunzip();
  const onAbort = () => gunzip.destroy(new DOMException('Aborted', 'AbortError'));
  input.once('error', (err) => gunzip.destroy(err));
  signal?.addEventListener('abort', onAbort, { once: true });
  try {
    signal?.throwIfAborted();
    input.pipe(gunzip);
    let header: NiiHeader | null = null;
    let prefix = Buffer.alloc(0);
    let offset = 0,
      planeStart = 0,
      planeSize = 0;
    let pieces: Buffer[] = [];
    for await (const chunk of gunzip) {
      signal?.throwIfAborted();
      if (!header) {
        prefix = Buffer.concat([prefix, chunk.subarray(0, 540 - prefix.length)]);
        header = parseNiiHeaderQuick(prefix);
        if (!header && prefix.length >= 540) throw new Error('Invalid NIfTI header');
        if (header) {
          planeStart = header.voxOffset;
          planeSize = header.nx * header.ny * header.bytesPerVoxel;
        }
      }
      const end = offset + chunk.length;
      while (header && planeStart < end) {
        const start = Math.max(planeStart, offset);
        const planeEnd = planeStart + planeSize;
        pieces.push(chunk.subarray(start - offset, Math.min(planeEnd, end) - offset));
        if (planeEnd > end) break;
        yield { header, bytes: pieces.length === 1 ? pieces[0] : Buffer.concat(pieces) };
        pieces = [];
        planeStart += step * planeSize;
      }
      offset = end;
    }
    throw new Error('Stream ended before enough data for the NIfTI preview');
  } finally {
    signal?.removeEventListener('abort', onAbort);
    input.destroy();
    gunzip.destroy();
  }
}

async function firstGzipPlane(source: GzipSource, signal?: AbortSignal) {
  for await (const { header, bytes } of gzipPlanes(source, 1, signal)) {
    return { header, axialSlice: extractAxialSliceFromRange(bytes, header) };
  }
  throw new Error('Missing first NIfTI slice');
}

export function streamingGunzipPreview(fsPath: string, signal?: AbortSignal) {
  return firstGzipPlane({ type: 'file', path: fsPath }, signal);
}

export function streamingHttpGunzipPreview(url: string, signal?: AbortSignal) {
  return firstGzipPlane({ type: 'http', url }, signal);
}

export interface VolumePreviewResult {
  header: NiiHeader;
  volume: Float32Array;
  min: number;
  max: number;
  outNx: number;
  outNy: number;
  outNz: number;
}

/**
 * Stream-download + decompress a .nii.gz file and extract a strided
 * sub-sampled volume, resolving as soon as all needed z-slices have been
 * decompressed — WITHOUT waiting for the full file to download.
 *
 * Subsampling reduces output bytes and voxel conversion work. Gzip still
 * requires sequential inflation through the last sampled z (near EOF).
 */
export async function streamingGunzipPreviewVolume(
  source: GzipSource,
  factor: number,
  signal?: AbortSignal,
): Promise<VolumePreviewResult> {
  const f = Math.max(2, Math.min(32, Math.floor(factor) || 4));
  let volume: Float32Array | undefined;
  let min = Infinity,
    max = -Infinity,
    nextZ = 0;
  for await (const { header, bytes } of gzipPlanes(source, f, signal)) {
    const outNx = Math.max(1, Math.floor(header.nx / f));
    const outNy = Math.max(1, Math.floor(header.ny / f));
    const outNz = Math.max(1, Math.floor(header.nz / f));
    volume ??= new Float32Array(outNx * outNy * outNz);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let y = 0; y < outNy; y++) {
      for (let x = 0; x < outNx; x++) {
        const off = (y * header.nx + x) * f * header.bytesPerVoxel;
        const v = decodeVoxel(bytes, off, header, view);
        volume[(nextZ * outNy + y) * outNx + x] = v;
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
    if (++nextZ === outNz) {
      if (!Number.isFinite(min)) min = 0;
      if (!Number.isFinite(max) || min === max) max = min + 1;
      return { header, volume, min, max, outNx, outNy, outNz };
    }
  }
  throw new Error('Missing NIfTI preview volume');
}
