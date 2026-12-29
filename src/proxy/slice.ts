import * as http from 'http';
import { compressResponse } from '../io/compression';
import { GzipIndex } from '../io/gzipIndex';
import { extractGzipPlaneBatch, extractSliceFromGzipIndex, type GzipScanSession } from '../io/gzipScan';
import { readHttpPartial, readLocalFilePartial, waitForRead } from '../io/fileReader';
import { timepointByteOffset } from '../nifti/headerParser';
import { extractAxialSliceFromRange, extractSingleSlice, downsampleSlice, sampleSlice } from '../nifti/sliceExtractor';
import type { NiiHeader } from '../nifti/headerParser';
import { errorMessage, isAbortError } from '../errors';
import type { FileEntry, RawSliceMeta } from './types';
import { readCachedPlane, trimSliceCache, type InflatePlanes } from './planeBatch';
export { rawSliceMeta, trimSliceCache } from './planeBatch';

/** Proxy services the slice handler needs; keeps the router free of them. */
export interface SliceHost {
  headerPath(entry: FileEntry): string;
  dataPath(entry: FileEntry): string;
  parseEntryHeader(entry: FileEntry, bytes: Uint8Array): NiiHeader | null;
  ensureGzipScan(entry: FileEntry, onProgress?: (pct: number) => void): GzipScanSession | null;
  loadFileData(entry: FileEntry, signal?: AbortSignal): Promise<{ rawData: Uint8Array; header: NiiHeader | null }>;
}

export function sliceHeaders(
  header: NiiHeader,
  axis: string,
  factor: number,
  startedAt: number,
  cache: string,
  raw?: RawSliceMeta,
): Record<string, string> {
  const headers: Record<string, string> = {
    'X-Width': String(Math.max(1, Math.floor((axis === 'sagittal' ? header.ny : header.nx) / factor))),
    'X-Height': String(Math.max(1, Math.floor((axis === 'axial' ? header.ny : header.nz) / factor))),
    'X-Factor': String(factor),
    'Server-Timing': `slice;dur=${(performance.now() - startedAt).toFixed(2)};desc="${cache}"`,
  };
  if (raw) {
    headers['X-NiftiSpy-Slice-Format'] = 'raw';
    headers['X-NiftiSpy-Dtype'] = String(raw.dtype);
    headers['X-NiftiSpy-Slope'] = String(raw.slope);
    headers['X-NiftiSpy-Inter'] = String(raw.inter);
  }
  return headers;
}

export async function handleSlice(
  entry: FileEntry,
  axis: string,
  idx: number,
  res: http.ServerResponse,
  req: http.IncomingMessage,
  host: SliceHost,
  timeIdx = 0,
  factor = 1,
  /**
   * The worker and v2 host relay can decode native integer slices. The
   * legacy relay requests scaled Float32 instead with allowRaw=false.
   */
  allowRaw = true,
): Promise<void> {
  const startedAt = performance.now();
  const ac = new AbortController();
  res.once('close', () => {
    if (!res.writableEnded) ac.abort();
  });
  try {
    if (
      !Number.isInteger(factor) ||
      factor < 1 ||
      factor > 32 ||
      timeIdx < 0 ||
      !Number.isSafeInteger(timeIdx) ||
      !Number.isSafeInteger(idx) ||
      idx < 0 ||
      (entry.headerCache && timeIdx >= (entry.headerCache.nt || 1))
    ) {
      res.writeHead(416);
      res.end('Invalid slice or timepoint');
      return;
    }
    const cacheKey = `${entry.id}:${axis}:${idx}:${timeIdx}:${factor}${allowRaw ? '' : ':f32'}`;
    const cached = entry.sliceCache?.get(cacheKey);
    if (cached) {
      cached.timestamp = Date.now();
      entry.sliceCache!.delete(cacheKey);
      entry.sliceCache!.set(cacheKey, cached);
      const h = entry.headerCache!;
      compressResponse(
        cached.data,
        req,
        res,
        'application/octet-stream',
        sliceHeaders(h, axis, factor, startedAt, 'memory', cached.raw),
      );
      return;
    }

    const headerFs = host.headerPath(entry);
    const dataFs = entry.unpackPath || host.dataPath(entry);
    const isGzip = !entry.unpackPath && /\.gz(?:$|[?#])/i.test(dataFs || (entry.dataUri || entry.uri).toString());

    const reply = (slice: Float32Array) => {
      if (ac.signal.aborted) return;
      const h = entry.headerCache!;
      if (factor > 1)
        slice = sampleSlice(slice, axis === 'sagittal' ? h.ny : h.nx, axis === 'axial' ? h.ny : h.nz, factor);
      const buf = Buffer.from(slice.buffer, slice.byteOffset, slice.byteLength);
      entry.sliceCache?.set(cacheKey, { data: buf, timestamp: Date.now() });
      trimSliceCache(entry);
      compressResponse(
        buf,
        req,
        res,
        'application/octet-stream',
        sliceHeaders(
          h,
          axis,
          factor,
          startedAt,
          entry.gzipScan?.residentData ? 'memory' : entry.unpackPath ? 'disk' : 'source',
        ),
      );
    };

    const servePlanes = async (header: NiiHeader, inflate?: InflatePlanes) => {
      const plane = await readCachedPlane(
        entry,
        dataFs,
        header,
        axis,
        idx,
        timeIdx,
        factor,
        allowRaw,
        ac.signal,
        inflate,
      );
      if (ac.signal.aborted) return;
      if (!plane) {
        res.writeHead(416);
        res.end('Invalid slice or timepoint');
        return;
      }
      compressResponse(
        plane.data,
        req,
        res,
        'application/octet-stream',
        sliceHeaders(header, axis, factor, startedAt, plane.source, plane.raw),
      );
    };

    if (dataFs && !isGzip) {
      if (!entry.headerCache) {
        const headerReadPath = entry.unpackPath || headerFs || dataFs;
        const headerBytes = await readLocalFilePartial(headerReadPath, 0, 543);
        const header = host.parseEntryHeader(entry, headerBytes);
        if (!header) {
          res.writeHead(500);
          res.end('Failed to parse header');
          return;
        }
        entry.headerCache = header;
      }
      await servePlanes(entry.headerCache);
      return;
    }

    if (dataFs && isGzip) {
      const session = host.ensureGzipScan(entry);
      if (!entry.gzipIndex && session) {
        const built = await waitForRead(session.done, ac.signal);
        if (ac.signal.aborted) return;
        if (built) entry.gzipIndex = built;
        if (session.unpackPath) entry.unpackPath = session.unpackPath;
        if (session.residentData && session.header) {
          const header = (entry.headerCache = session.header);
          const plane = extractSingleSlice(session.residentData, header, axis, idx, timeIdx);
          if (!plane) {
            res.writeHead(416);
            res.end('Invalid slice or timepoint');
            return;
          }
          reply(plane);
          return;
        }
      }
    }

    if (entry.unpackPath) {
      return handleSlice(entry, axis, idx, res, req, host, timeIdx, factor, allowRaw);
    }

    if (dataFs && isGzip && entry.gzipIndex) {
      if (!entry.headerCache) {
        const headerBytes = await GzipIndex.readRange(dataFs, entry.gzipIndex, 0, 544, ac.signal);
        const header = host.parseEntryHeader(entry, headerBytes);
        if (!header) {
          res.writeHead(500);
          res.end('Failed to parse header');
          return;
        }
        entry.headerCache = header;
      }
      if (timeIdx >= (entry.headerCache.nt || 1)) {
        res.writeHead(416);
        res.end('Invalid timepoint');
        return;
      }
      // A non-seekable gzip stream must inflate through the requested frame.
      // Gather adjacent planes in that pass, with the same sharing and cache
      // limits as local reads. A failed batch must not allocate the full file.
      if (entry.sliceCache && (axis === 'coronal' || axis === 'sagittal')) {
        const header = entry.headerCache;
        const index = entry.gzipIndex;
        await servePlanes(header, (first, count, signal) =>
          extractGzipPlaneBatch(dataFs, header, axis, first, count, timeIdx, signal, index),
        );
        return;
      }
      try {
        const slice = await extractSliceFromGzipIndex(
          dataFs,
          entry.gzipIndex,
          entry.headerCache,
          axis,
          idx,
          timeIdx,
          ac.signal,
        );
        if (!slice) {
          res.writeHead(404);
          res.end('Slice not found');
          return;
        }
        reply(slice);
        return;
      } catch (err) {
        // A cancelled slice must never trigger a full-volume inflate.
        if (ac.signal.aborted || isAbortError(err)) throw err;
      }
    }

    if (dataFs && isGzip && !entry.gzipIndex) {
      host.ensureGzipScan(entry);
    }

    const fileUri = entry.dataUri || entry.uri;
    const uriStr = fileUri.toString();
    const isHttpRemote = fileUri.scheme === 'http' || fileUri.scheme === 'https';

    if (isHttpRemote && !isGzip) {
      if (!entry.headerCache) {
        try {
          const headerUri = entry.uri.toString();
          const headerBytes = await readHttpPartial(headerUri, 0, 543, ac.signal);
          const header = host.parseEntryHeader(entry, headerBytes);
          if (!header) {
            res.writeHead(500);
            res.end('Failed to parse header');
            return;
          }
          entry.headerCache = header;
        } catch {
          res.writeHead(500);
          res.end('Failed to fetch header via HTTP Range');
          return;
        }
      }
      const header = entry.headerCache;
      const { nx, ny, voxOffset, bytesPerVoxel } = header;
      if (timeIdx >= (header.nt || 1) || (axis === 'axial' && idx >= header.nz)) {
        res.writeHead(416);
        res.end('Invalid slice or timepoint');
        return;
      }
      const tOff = timepointByteOffset(header, timeIdx);

      try {
        if (axis === 'axial') {
          const sliceStart = voxOffset + tOff + idx * nx * ny * bytesPerVoxel;
          const sliceEnd = sliceStart + nx * ny * bytesPerVoxel - 1;
          const sliceBytes = await readHttpPartial(uriStr, sliceStart, sliceEnd, ac.signal);
          reply(extractAxialSliceFromRange(sliceBytes, header));
          return;
        }

        // Coronal/sagittal slices access scattered voxels across many axial
        // slices. Serving them with one tiny Range request per z-row causes
        // massive round-trip overhead on remote files. Instead, fetch the
        // full volume once using parallel chunked ranges and extract locally.
        // Subsequent slice requests are then served from entry.dataCache.
        const { rawData } = await host.loadFileData(entry, ac.signal);
        const slice = extractSingleSlice(rawData, header, axis, idx, timeIdx);
        if (!slice) {
          res.writeHead(404);
          res.end('Slice not found');
          return;
        }
        reply(slice);
        return;
      } catch {
        res.writeHead(500);
        res.end('Failed to fetch slice via HTTP Range');
        return;
      }
    }

    // loadFileData tracks each reader so cancellation cannot abort a sibling.
    if (ac.signal.aborted) return;
    const { rawData, header } = await host.loadFileData(entry, ac.signal);
    if (ac.signal.aborted) return;
    if (!header) {
      res.writeHead(500);
      res.end('No header');
      return;
    }

    const slice = extractSingleSlice(rawData, header, axis, idx, timeIdx);
    if (!slice) {
      res.writeHead(404);
      res.end('Slice not found');
      return;
    }

    reply(slice);
  } catch (err) {
    if (ac.signal.aborted) return;
    res.writeHead(500);
    res.end(errorMessage(err));
  }
}

export async function handleLOD(
  entry: FileEntry,
  level: number,
  res: http.ServerResponse,
  req: http.IncomingMessage,
  host: SliceHost,
): Promise<void> {
  const ac = new AbortController();
  res.once('close', () => {
    if (!res.writableEnded) ac.abort();
  });
  try {
    const cached = entry.lodCache?.get(level);
    if (cached) {
      const result = { header: cached.header, axial: Array.from(cached.data) };
      compressResponse(Buffer.from(JSON.stringify(result)), req, res, 'application/json');
      return;
    }

    const { rawData, header } = await host.loadFileData(entry, ac.signal);
    if (!header) {
      res.writeHead(500);
      res.end('No header');
      return;
    }

    const factor = Math.pow(2, level);
    const { nx, ny, nz } = header;
    const axMid = Math.floor(nz / 2);
    const axialSlice = extractSingleSlice(rawData, header, 'axial', axMid);
    if (!axialSlice) {
      res.writeHead(500);
      res.end('Failed to extract slice');
      return;
    }

    const downsampled = downsampleSlice(axialSlice, nx, ny, factor);
    const lodHeader = { ...header, nx: downsampled.w, ny: downsampled.h, nz: 1 };

    entry.lodCache?.set(level, { header: lodHeader, data: downsampled.data, timestamp: Date.now() });

    const result = { header: lodHeader, axial: Array.from(downsampled.data) };
    compressResponse(Buffer.from(JSON.stringify(result)), req, res, 'application/json');
  } catch (err) {
    if (ac.signal.aborted) return;
    res.writeHead(500);
    res.end(errorMessage(err));
  }
}
