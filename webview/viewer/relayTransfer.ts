import type { NiiHeader } from '../nii-parser';
/** A transfer owns its decoder and out-of-order queue. Routing is by load, never by active tab. */
export interface RelayChunk {
  loadId: string;
  index: number;
  total: number;
  fileSize: number;
  validationToken: string;
  isGzip: boolean;
  preParsedHeader?: NiiHeader;
  chunk: ArrayBuffer;
}
export class RelayTransfer {
  readonly body: ReadableStream<Uint8Array>;
  private controller!: ReadableStreamDefaultController<Uint8Array>;
  private next = 0;
  private bytes = 0;
  private pending = new Map<number, Uint8Array>();
  private deadline: ReturnType<typeof setTimeout> | undefined;
  readonly info: Omit<RelayChunk, 'chunk' | 'index'>;
  constructor(
    { loadId, total, fileSize, validationToken, isGzip, preParsedHeader }: RelayChunk,
    private timeoutMs = 60000,
  ) {
    if (!loadId || !Number.isSafeInteger(total) || total < 1 || !Number.isSafeInteger(fileSize) || fileSize < total)
      throw new Error('Invalid transfer dimensions');
    if (preParsedHeader && isGzip) throw new Error('Parsed relays require raw voxels');
    this.info = { loadId, total, fileSize, validationToken, isGzip, preParsedHeader };
    const input = new ReadableStream<Uint8Array>({
      start: (c) => {
        this.controller = c;
      },
    });
    this.body = isGzip
      ? input.pipeThrough(new DecompressionStream('gzip') as TransformStream<Uint8Array, Uint8Array>)
      : input;
  }
  abort(reason: unknown): void {
    clearTimeout(this.deadline);
    this.pending.clear();
    this.controller.error(reason);
  }
  push(message: RelayChunk): number {
    const { loadId, index, total, fileSize, chunk, isGzip, validationToken } = message;
    const expected = this.info;
    if (
      expected.loadId !== loadId ||
      expected.total !== total ||
      expected.fileSize !== fileSize ||
      expected.validationToken !== validationToken ||
      expected.isGzip !== isGzip ||
      !!expected.preParsedHeader !== !!message.preParsedHeader ||
      (expected.preParsedHeader &&
        message.preParsedHeader &&
        (
          [
            'nx',
            'ny',
            'nz',
            'nt',
            'nu',
            'datatype',
            'bytesPerVoxel',
            'littleEndian',
            'voxOffset',
            'scl_slope',
            'scl_inter',
          ] as const
        ).some((key) => !Object.is(expected.preParsedHeader![key], message.preParsedHeader![key])))
    )
      throw new Error('File changed during transfer');
    if (!Number.isSafeInteger(index) || index < 0 || index >= total || !chunk.byteLength)
      throw new Error('Invalid chunk index or size');
    if (index < this.next || this.pending.has(index)) return this.bytes / fileSize;
    this.bytes += chunk.byteLength;
    if (this.bytes > fileSize) throw new Error('Transfer exceeds declared size');
    this.pending.set(index, new Uint8Array(chunk));
    while (this.pending.has(this.next)) {
      this.controller.enqueue(this.pending.get(this.next)!);
      this.pending.delete(this.next++);
    }
    clearTimeout(this.deadline);
    if (this.next === total) {
      if (this.bytes !== fileSize) throw new Error('Truncated transfer');
      this.controller.close();
    } else {
      this.deadline = setTimeout(
        () => this.abort(new Error('Missing volume chunks. Retry loading the image.')),
        this.timeoutMs,
      );
    }
    return this.bytes / fileSize;
  }
}
