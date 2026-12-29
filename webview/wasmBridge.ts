/**
 * Optional WASM painter. Parsing, orientation and scalar decoding stay in the
 * shared TypeScript path. Bytes are embedded in the bundle because a VS Code
 * webview cannot resolve wasm-pack's relative URL inside an IIFE.
 */
import { WASM_BASE64 } from './wasm/wasmBase64';
import init, { PixelPainter, wasm_apply_window_level, wasm_has_simd } from './wasm/niftispy_wasm';

export interface WasmBindings {
  applyWindowLevel(data: Float32Array, low: number, width: number, min: number, max: number): Uint8Array;
  hasSimd(): boolean;
  paint(
    data: Float32Array,
    pixels: Uint8ClampedArray,
    palette: Uint32Array | null,
    low: number,
    width: number,
    min: number,
    span: number,
  ): void;
}

let bindings: WasmBindings | null = null;
let loading: Promise<WasmBindings | null> | undefined;

async function load(): Promise<WasmBindings | null> {
  try {
    const binary = atob(WASM_BASE64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    const { memory } = await init({ module_or_path: bytes });
    // Guard against an old center/width ABI paired with a newly built viewer.
    const sample = wasm_apply_window_level(new Float32Array([-10, 0, 5, 10, 20]), 0.25, 0.5, -5, 15);
    if (sample.length !== 5 || !sample.every((value, i) => value === [0, 0, 128, 255, 255][i])) return null;
    const capacity = 256 * 1024;
    let painter: PixelPainter | undefined;
    let currentPalette: Uint32Array | null = null;
    bindings = {
      applyWindowLevel: wasm_apply_window_level,
      hasSimd: wasm_has_simd,
      paint(data, pixels, palette, low, width, min, span) {
        // Reacquire the views on every call since memory.grow invalidates them.
        painter ??= new PixelPainter(capacity);
        const input = new Float32Array(memory.buffer, painter.input_ptr(), capacity);
        const output = new Uint8Array(memory.buffer, painter.output_ptr(), 4 * capacity);
        if (palette && palette !== currentPalette) {
          new Uint32Array(memory.buffer, painter.palette_ptr(), 256).set(palette);
          currentPalette = palette;
        }
        for (let start = 0; start < data.length; start += capacity) {
          const size = Math.min(data.length - start, capacity);
          input.set(size === data.length ? data : data.subarray(start, start + size));
          painter.paint(size, low, width, min, span, !palette);
          pixels.set(size === capacity ? output : output.subarray(0, size * 4), start * 4);
        }
      },
    };
    return bindings;
  } catch {
    // CSP restrictions and runtimes without SIMD use the same JS calculation.
    return null;
  }
}

export function initWasmBindings(): Promise<WasmBindings | null> {
  return (loading ??= load());
}

export function getWasmBindings(): WasmBindings | null {
  return bindings;
}
