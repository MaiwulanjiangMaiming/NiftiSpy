import { RelayDecoder, type RelayEvent } from './relayDecode';
import type { RelayChunk } from './relayTransfer';

/** Don't detach even the first chunk until the worker confirms startup.
 * Unsupported workers can then replay the short queue through the same
 * parser. No additional whole-file copy crosses the worker boundary. */
export class RelaySession {
  private worker?: Worker;
  private local?: RelayDecoder;
  private queue?: RelayChunk[] = [];
  private timer?: ReturnType<typeof setTimeout>;
  private closed = false;
  private received = 0;
  private readonly emit: (event: RelayEvent) => void;
  constructor(
    url: string | undefined,
    private readonly preview: boolean,
    onEvent: (event: RelayEvent) => void,
  ) {
    this.emit = (event) => {
      if (this.closed) return;
      if (event.type !== 'relayPreview') this.abort(new Error('Decoder completed'));
      onEvent(event);
    };
    if (!url || typeof Worker === 'undefined') {
      this.fallback();
      return;
    }
    try {
      const worker = (this.worker = new Worker(url));
      worker.onmessage = ({ data }) => {
        if (this.worker !== worker || this.closed) return;
        if (data.type === 'relayReady') {
          const queue = this.queue;
          this.queue = undefined;
          clearTimeout(this.timer);
          if (queue) for (const part of queue) this.send(part);
        } else this.emit(data);
      };
      worker.onmessageerror = worker.onerror = () => {
        if (this.worker !== worker) return;
        if (this.queue) this.fallback();
        else this.emit({ type: 'relayError', error: 'Volume decoder stopped. Retry loading.' });
      };
      this.timer = setTimeout(() => this.fallback(), 1500);
      worker.postMessage({ type: 'relayStart', preview });
    } catch {
      this.fallback();
    }
  }
  private fallback(): void {
    if (this.closed || !this.queue) return;
    clearTimeout(this.timer);
    this.worker?.terminate();
    this.worker = undefined;
    this.local = new RelayDecoder(this.emit, this.preview);
    const queue = this.queue;
    this.queue = undefined;
    for (const part of queue) this.local.push(part);
  }
  private send(chunk: RelayChunk): void {
    if (this.closed) return;
    if (this.local) this.local.push(chunk);
    else {
      try {
        this.worker!.postMessage({ type: 'relayPart', chunk }, [chunk.chunk]);
      } catch {
        this.emit({ type: 'relayError', error: 'Invalid volume transfer' });
      }
    }
  }
  push(chunk: RelayChunk): number {
    this.received += chunk.chunk.byteLength;
    if (this.queue) {
      this.queue.push(chunk);
      if (this.queue.length >= 8) this.fallback();
    } else this.send(chunk);
    return Math.min(1, this.received / chunk.fileSize);
  }
  abort(reason: unknown): void {
    if (this.closed) return;
    this.closed = true;
    clearTimeout(this.timer);
    this.queue = undefined;
    this.local?.abort(reason);
    this.worker?.terminate();
    this.worker = undefined;
  }
}
