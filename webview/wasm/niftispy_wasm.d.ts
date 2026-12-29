/* tslint:disable */
/* eslint-disable */

export class PixelPainter {
    free(): void;
    [Symbol.dispose](): void;
    input_ptr(): number;
    constructor(capacity: number);
    output_ptr(): number;
    paint(len: number, lo: number, width: number, min: number, span: number, gray: boolean): void;
    palette_ptr(): number;
}

export function wasm_apply_window_level(data: Float32Array, window_low: number, window_width: number, global_min: number, global_max: number): Uint8Array;

export function wasm_has_simd(): boolean;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_pixelpainter_free: (a: number, b: number) => void;
    readonly pixelpainter_input_ptr: (a: number) => number;
    readonly pixelpainter_new: (a: number) => number;
    readonly pixelpainter_output_ptr: (a: number) => number;
    readonly pixelpainter_paint: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly pixelpainter_palette_ptr: (a: number) => number;
    readonly wasm_apply_window_level: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly wasm_has_simd: () => number;
    readonly __wbindgen_add_to_stack_pointer: (a: number) => number;
    readonly __wbindgen_export: (a: number, b: number) => number;
    readonly __wbindgen_export2: (a: number, b: number, c: number) => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
