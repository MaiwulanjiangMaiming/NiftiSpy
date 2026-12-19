import { Gunzip } from 'fflate';
import { parseNiiHeaderBytes, type NiiHeader } from '../../src/nifti/headerParser';
import { volumeLayout } from '../../src/nifti/voxelData';

/** Keep the source offset in the header, even when only voxels are transferred. */
export interface VolumeBytes {
  header: NiiHeader;
  data: Uint8Array;
  offset: number;
}

export function volumeBytes(data: Uint8Array, isGzip: boolean, supplied?: NiiHeader): VolumeBytes {
  const header = supplied ?? parseNiiHeaderBytes(data, { isGzip, strict: true })!;
  return { header, data, offset: header.voxOffset };
}

export function allocateVolume(header: NiiHeader, available = Number.MAX_SAFE_INTEGER): VolumeBytes {
  const { bytes } = volumeLayout(header, available);
  return { header, data: new Uint8Array(bytes), offset: 0 };
}

/** Copy only the part of a stream chunk or range belonging to the voxel array. */
export function writeVoxelRange(output: VolumeBytes, chunk: Uint8Array, start: number): void {
  const { header, data } = output;
  const from = Math.max(0, header.voxOffset - start);
  const to = Math.max(0, start - header.voxOffset);
  if (from >= chunk.length || to >= data.length) return;
  data.set(chunk.subarray(from, from + data.length - to), to);
}

/**
 * The first 348 or 540 bytes tell us how much to allocate, including time.
 * Never retain extensions, trailing padding or unused capacity in a buffer
 * transferred to the viewer. Keep reading through EOF to validate gzip.
 */
export class VolumeStream {
  private readonly prefix = new Uint8Array(540);
  private position = 0;
  private output?: VolumeBytes;
  private previewReady = false;

  constructor(
    private readonly isGzip: boolean,
    private readonly onPreview: (volume: VolumeBytes) => void,
    supplied?: NiiHeader,
  ) {
    if (supplied) this.output = allocateVolume(supplied);
  }

  push(chunk: Uint8Array): void {
    const start = this.position;
    this.position += chunk.length;
    if (!this.output) {
      this.prefix.set(chunk.subarray(0, this.prefix.length - start), start);
      if (this.position < 348) return;
      const size = new DataView(this.prefix.buffer);
      if ((size.getInt32(0, true) === 540 || size.getInt32(0, false) === 540) && this.position < 540) return;
      // Parsing occurs before voxOffset, even with one-byte network chunks.
      this.output = allocateVolume(parseNiiHeaderBytes(this.prefix, { isGzip: this.isGzip, strict: true })!);
    }
    const { header } = this.output;
    writeVoxelRange(this.output, chunk, start);
    if (!this.previewReady && this.position >= header.voxOffset + header.nx * header.ny * header.bytesPerVoxel) {
      this.previewReady = true;
      this.onPreview(this.output);
    }
  }

  get fraction(): number {
    return this.output ? Math.min(1, this.position / (this.output.header.voxOffset + this.output.data.length)) : 0;
  }

  finish(): VolumeBytes {
    if (!this.output) throw new Error('Truncated NIfTI header');
    const expected = this.output.header.voxOffset + this.output.data.length;
    if (this.position < expected)
      throw new Error(`Truncated voxel data (expected ${expected}, received ${this.position})`);
    return this.output;
  }
}

/** Use the same incremental pipeline when native gzip is unavailable. */
export function gzipDecoder(): TransformStream<Uint8Array, Uint8Array> {
  if (typeof DecompressionStream !== 'undefined') {
    return new DecompressionStream('gzip') as TransformStream<Uint8Array, Uint8Array>;
  }
  let decoder: Gunzip;
  return new TransformStream<Uint8Array, Uint8Array>({
    start(controller) {
      decoder = new Gunzip((bytes) => {
        if (bytes.length) controller.enqueue(bytes);
      });
    },
    transform(bytes) {
      decoder.push(bytes);
    },
    flush() {
      decoder.push(new Uint8Array(), true);
    },
  });
}

/** Bound decoder queues without copying the input supplied to the worker. */
export function chunkedInput(bytes: Uint8Array): ReadableStream<Uint8Array> {
  let offset = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (offset === bytes.length) return controller.close();
      const end = Math.min(offset + 256 * 1024, bytes.length);
      controller.enqueue(bytes.subarray(offset, end));
      offset = end;
    },
  });
}
