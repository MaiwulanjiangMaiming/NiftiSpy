import { parseNiiHeader, type NiiHeader } from '../nii-parser';
import { sampleRange, volumeLayout, volumeView, type VoxelArray } from '../../src/nifti/voxelData';
import { RelayTransfer, type RelayChunk } from './relayTransfer';
import { errorMessage } from '../../src/errors';

export type RelayEvent =
  | { type: 'relayPreview'; header: NiiHeader; axial: Float32Array }
  | { type: 'relayComplete'; header: NiiHeader; values: VoxelArray; min: number; max: number }
  | { type: 'relayError'; error: string };

type Emit = (event: RelayEvent) => void;

/** One streaming parser shared by the dedicated worker and its no-worker
 * fallback. The allocation begins at the first voxel, even for unaligned
 * NIfTI offsets and files with very large extension or padding regions. */
export async function decodeRelay(transfer: RelayTransfer, emit: Emit, preview: boolean): Promise<void> {
  const reader = transfer.body.getReader();
  const prefix = new Uint8Array(544);
  let offset = 0,
    header: NiiHeader | undefined,
    payload: Uint8Array | undefined;
  function copy(chunk: Uint8Array, position: number) {
    const start = position - header!.voxOffset;
    const from = Math.max(0, -start),
      to = Math.min(chunk.length, payload!.length - start);
    if (from < to) payload!.set(chunk.subarray(from, to), start + from);
  }
  try {
    // Host-parsed arrays contain only voxels. In particular, the first 544
    // bytes need not exist and must never be interpreted as a NIfTI header.
    const parsed = transfer.info.preParsedHeader;
    if (parsed) {
      const { bytes } = volumeLayout(parsed, transfer.info.fileSize);
      if (parsed.voxOffset !== 0 || bytes !== transfer.info.fileSize) throw new Error('Invalid parsed volume layout');
      header = parsed;
      payload = new Uint8Array(bytes);
    }
    for (;;) {
      const { done, value } = await reader.read();
      if (!header) {
        if (value) prefix.set(value.subarray(0, prefix.length - offset), offset);
        const next = offset + (value?.length ?? 0);
        if (!done && next < prefix.length) {
          offset = next;
          continue;
        }
        header = parseNiiHeader(
          next >= prefix.length ? prefix.buffer : prefix.slice(0, next).buffer,
          transfer.info.isGzip,
        );
        const { bytes } = volumeLayout(header, Number.MAX_SAFE_INTEGER);
        if (!transfer.info.isGzip && header.voxOffset + bytes > transfer.info.fileSize)
          throw new Error('Truncated relayed volume');
        payload = new Uint8Array(bytes);
        // Earlier short chunks may include voxels after the NIfTI-1 header.
        if (offset > header.voxOffset) copy(prefix.subarray(0, offset), 0);
      }
      if (value) {
        copy(value, offset);
        offset += value.length;
      }
      if (done) break;
      if (preview && offset >= header.voxOffset + header.nx * header.ny * header.bytesPerVoxel) {
        preview = false;
        const values = volumeView(payload!, { ...header, nz: 1, nt: 1 }, 0);
        const axial = new Float32Array(values.length);
        const slope = header.scl_slope || 1,
          inter = header.scl_slope ? header.scl_inter || 0 : 0;
        for (let i = 0; i < values.length; i++) axial[i] = values[i] * slope + inter;
        emit({ type: 'relayPreview', header, axial });
      }
    }
    if (!header || !payload || offset < header.voxOffset + payload.length) throw new Error('Truncated relayed volume');
    const values = volumeView(payload, header, 0, 'owned');
    emit({ type: 'relayComplete', header, values, ...sampleRange(values, header) });
  } finally {
    reader.releaseLock();
  }
}

/** One instance per load. Timers, ordering checks and the gzip trailer
 * check belong to the decoder, independently of the currently visible tab. */
export class RelayDecoder {
  private transfer?: RelayTransfer;
  private closed = false;

  constructor(
    private readonly emit: Emit,
    private readonly preview: boolean,
  ) {}

  push(chunk: RelayChunk): void {
    if (this.closed) return;
    try {
      if (!this.transfer) {
        this.transfer = new RelayTransfer(chunk);
        void decodeRelay(
          this.transfer,
          (event) => {
            if (!this.closed) this.emit(event);
            if (event.type === 'relayComplete') this.closed = true;
          },
          this.preview,
        ).catch((err) => this.fail(err));
      }
      this.transfer.push(chunk);
    } catch (err) {
      this.fail(err);
    }
  }

  private fail(err: unknown): void {
    if (this.closed) return;
    this.abort(err);
    this.emit({
      type: 'relayError',
      error: errorMessage(err).trim() || 'Invalid or incomplete volume stream. Retry loading the image.',
    });
  }

  abort(reason: unknown): void {
    this.closed = true;
    this.transfer?.abort(reason);
  }
}
