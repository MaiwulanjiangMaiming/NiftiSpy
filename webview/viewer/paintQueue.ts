import type { Axis } from './types';

/**
 * Spaced wheel events can paint at the end of their own handler. Use input
 * cadence (not the previous RAF timestamp) so a single expensive frame does
 * not permanently shift every following paint one frame behind the wheel.
 * Keep burst input, slow canvases and comparison views frame-coalesced.
 */
export class PaintQueue {
  private readonly pending = new Set<Axis>();
  private queued = false;
  private lastInput = -Infinity;
  private lastCost = 0;

  constructor(
    private readonly draw: (axis: Axis) => void,
    private readonly schedule: (callback: () => void) => void,
    private readonly now: () => number = () => performance.now(),
  ) {}

  request(axis: Axis, fast: boolean): void {
    this.pending.add(axis);
    const now = this.now();
    const interval = now - this.lastInput;
    this.lastInput = now;
    if (this.queued) return;
    this.queued = true;
    const run = () => {
      this.queued = false;
      if (!this.pending.size) return;
      const start = this.now();
      const axes = [...this.pending];
      this.pending.clear();
      for (const a of axes) this.draw(a);
      this.lastCost = this.now() - start;
    };
    if (fast && interval >= 12 && (this.lastCost <= interval * 0.5 || interval > 100)) queueMicrotask(run);
    else this.schedule(run);
  }

  delete(axis: Axis): void {
    this.pending.delete(axis);
  }
  clear(): void {
    this.pending.clear();
  }
}
