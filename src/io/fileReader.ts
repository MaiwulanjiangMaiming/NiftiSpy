import * as fs from 'fs';
import * as http from 'http';
import * as https from 'https';

// High-performance keep-alive agents with generous socket pools.
// The proxy multiplexes many parallel range requests onto the remote;
// the default Node agent (maxSockets=Infinity but no keep-alive) is
// too slow because every request opens a new TCP+TLS connection.
export const httpAgent = new http.Agent({
  keepAlive: true,
  keepAliveMsecs: 5000, // send keep-alive probe every 5s
  maxSockets: 64,
  maxFreeSockets: 32,
  timeout: 60000,
  scheduling: 'lifo', // reuse most recent socket (warm cache)
});
export const httpsAgent = new https.Agent({
  keepAlive: true,
  keepAliveMsecs: 5000,
  maxSockets: 64,
  maxFreeSockets: 32,
  timeout: 60000,
  scheduling: 'lifo',
});

/** Pick the right keep-alive agent for a URL. */
export function getAgentForUrl(url: string): http.Agent | https.Agent {
  return url.startsWith('https:') ? httpsAgent : httpAgent;
}

const HTTP_TIMEOUT_MS = 30_000; // 30s request timeout — prevent infinite hangs

export function readLocalFilePartial(fsPath: string, start: number, end: number): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    const stream = fs.createReadStream(fsPath, { start, end, highWaterMark: 4 * 1024 * 1024 });
    stream.on('data', (chunk) => {
      if (Buffer.isBuffer(chunk)) chunks.push(chunk);
    });
    stream.on('end', () => {
      const total = chunks.reduce((s, c) => s + c.length, 0);
      const result = Buffer.alloc(total);
      let offset = 0;
      for (const chunk of chunks) {
        chunk.copy(result, offset);
        offset += chunk.length;
      }
      resolve(new Uint8Array(result.buffer, result.byteOffset, result.byteLength));
    });
    stream.on('error', reject);
  });
}

export async function readHttpPartial(
  urlStr: string,
  start: number,
  end: number,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  const target = new Uint8Array(end - start + 1);
  const length = await readRange(urlStr, start, end, target, 0, signal, true);
  return target.subarray(0, length);
}

/** Read exactly one block, without allowing a server to overwrite another range. */
export function readHttpPartialInto(
  urlStr: string,
  start: number,
  end: number,
  target: Uint8Array,
  offset: number,
  signal?: AbortSignal,
): Promise<number> {
  return readRange(urlStr, start, end, target, offset, signal, false);
}

function readRange(
  urlStr: string,
  start: number,
  end: number,
  target: Uint8Array,
  offset: number,
  signal: AbortSignal | undefined,
  allowEof: boolean,
): Promise<number> {
  return new Promise((resolve, reject) => {
    const want = end - start + 1;
    if (
      ![start, end, offset].every(Number.isSafeInteger) ||
      start < 0 ||
      want <= 0 ||
      offset < 0 ||
      offset + want > target.length
    ) {
      reject(new Error('Invalid HTTP byte range'));
      return;
    }
    signal?.throwIfAborted();
    const mod = urlStr.startsWith('https:') ? https : http;
    const req = mod.get(
      urlStr,
      {
        agent: getAgentForUrl(urlStr),
        signal,
        headers: { Range: 'bytes=' + start + '-' + end, 'Accept-Encoding': 'identity' },
      },
      (res) => {
        const fail = (message: string) => {
          reject(new Error(message));
          res.destroy();
        };
        let expected = want;
        res.on('error', reject);
        if (res.statusCode === 206) {
          const range = /^bytes (\d+)-(\d+)\/(\d+|\*)$/i.exec(res.headers['content-range'] || '');
          const total = Number(range?.[3]);
          const last = allowEof && Number.isSafeInteger(total) ? Math.min(end, total - 1) : end;
          if (!range || Number(range[1]) !== start || Number(range[2]) !== last || last < start) {
            fail('Mismatched HTTP Content-Range');
            return;
          }
          expected = last - start + 1;
        } else if (res.statusCode === 200 && start === 0) {
          const length = Number(res.headers['content-length']);
          // Only accept an ignored Range for a full-file request or a short
          // header probe that happens to contain the whole file.
          if (!Number.isSafeInteger(length) || length > want || (!allowEof && length !== want)) {
            fail('Server ignored HTTP Range');
            return;
          }
          expected = length;
        } else {
          fail('Unexpected range response HTTP ' + res.statusCode);
          return;
        }
        let written = 0;
        res.on('data', (chunk: Buffer) => {
          if (written + chunk.length > expected) {
            fail('Oversized HTTP byte range');
            return;
          }
          target.set(chunk, offset + written);
          written += chunk.length;
        });
        res.on('end', () => {
          if (written !== expected) reject(new Error('Short HTTP byte range'));
          else resolve(written);
        });
      },
    );
    req.on('error', reject);
    req.setTimeout(HTTP_TIMEOUT_MS, () => req.destroy(new Error('HTTP request timed out')));
  });
}

/** Cancel just this wait, without interrupting a shared scan or download. */
export function waitForRead<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise((resolve, reject) => {
    const cancel = () => reject(new DOMException('Aborted', 'AbortError'));
    if (signal.aborted) cancel();
    else signal.addEventListener('abort', cancel, { once: true });
    work.then(resolve, reject).finally(() => signal.removeEventListener('abort', cancel));
  });
}
