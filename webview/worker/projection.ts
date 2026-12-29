import { MipProjection, type MipSettings } from '../viewer/mip';
import type { TypedArray } from '../viewer/types';

let projection: MipProjection | null = null;
export type MipRequest =
  | { type: 'mipStart'; rotation: number[]; settings: MipSettings }
  | { type: 'mipSlab'; data: TypedArray; startZ: number; last: boolean };

// This is a private worker per settled projection. Acknowledge each slab
// and return the allocation before the viewer sends another one.
export function projectSlab(msg: MipRequest): void {
  if (msg.type === 'mipStart') {
    projection = new MipProjection(msg.rotation, false, msg.settings);
    projection.prepare(0, projection.result.data.length);
    self.postMessage({ type: 'mipReady' });
    return;
  }
  if (!projection) throw new Error('Missing projection geometry');
  projection.accumulate(msg.data, msg.startZ, 0, projection.result.data.length);
  if (!msg.last) {
    self.postMessage({ type: 'mipReady', buffer: msg.data.buffer }, [msg.data.buffer as ArrayBuffer]);
    return;
  }
  const result = projection.finish();
  projection = null;
  self.postMessage({ type: 'mipDone', result }, [result.data.buffer]);
}
