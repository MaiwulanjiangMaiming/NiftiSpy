import { objectId } from './planeCache';
import { COLORMAPS } from './colormaps';
import { getWasmBindings } from '../wasmBridge';

// Build from the existing functions via Uint8ClampedArray. This preserves
// ties-to-even conversion, alpha and the machine's native channel order.
const palettes = new Map<string, Uint32Array>();

export function paletteFor(name: string): Uint32Array {
  if (!Object.hasOwnProperty.call(COLORMAPS, name)) name = 'gray';
  let lut = palettes.get(name);
  if (!lut) {
    const rgba = new Uint8ClampedArray(256 * 4);
    const color = COLORMAPS[name];
    for (let g = 0; g < 256; g++) {
      const [r, green, b] = color(g / 255);
      rgba.set([r, green, b, 255], 4 * g);
    }
    lut = new Uint32Array(rgba.buffer);
    palettes.set(name, lut);
  }
  return lut;
}

export function colorize(
  data: Float32Array,
  pixels: Uint8ClampedArray,
  name: string,
  low: number,
  width: number,
  min: number,
  max: number,
): void {
  const range = width || 1;
  const span = max - min || 1;
  const palette = paletteFor(name);
  const painter = getWasmBindings();
  if (painter && data.length >= 2048) {
    painter.paint(data, pixels, name === 'gray' ? null : palette, low, range, min, span);
    return;
  }
  const words = new Uint32Array(pixels.buffer, pixels.byteOffset, data.length);
  for (let i = 0; i < data.length; ++i) {
    const v = (((data[i] - min) / span - low) / range) * 255 + 0.5;
    words[i] = palette[v < 0 ? 0 : v > 255 ? 255 : v | 0];
  }
}

/** Reuse only the latest canvas for each visible layer. A complete key
 *  includes the actual plane object (also identifies resampling transform,
 *  time, source and resolution), and all color parameters. */
export class PlanePainter {
  private layers = new Map<string, { key: string; canvas: HTMLCanvasElement; rgba: ImageData }>();

  clear(): void {
    this.layers.clear();
  }

  draw(
    layer: string,
    data: Float32Array,
    w: number,
    h: number,
    name: string,
    low: number,
    width: number,
    min: number,
    max: number,
    paint: typeof colorize = colorize,
  ): HTMLCanvasElement {
    const key = `${objectId(data)}:${w}:${h}:${name}:${low}:${width}:${min}:${max}`;
    let slot = this.layers.get(layer);
    if (slot?.key === key) return slot.canvas;
    if (!slot || slot.canvas.width !== w || slot.canvas.height !== h) {
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      slot = { key: '', canvas, rgba: canvas.getContext('2d')!.createImageData(w, h) };
      // Retain at most 8 MiB of RGBA scratch and one canvas per layer.
      if (w * h <= 2 * 1024 * 1024) this.layers.set(layer, slot);
      else this.layers.delete(layer);
    }
    paint(data, slot.rgba.data, name, low, width, min, max);
    slot.canvas.getContext('2d')!.putImageData(slot.rgba, 0, 0);
    slot.key = key;
    return slot.canvas;
  }
}

// Comparison has continuous channel intensities; unlike the single-image
// painter it must not round to the nearest palette bin before interpolation.
export function colorizeComparison(
  data: Float32Array,
  pixels: Uint8ClampedArray,
  name: string,
  low: number,
  width: number,
  min: number,
  max: number,
): void {
  const span = max - min || 1;
  const range = width || 1;
  if (name === 'viridis' || name === 'inferno') {
    const lut = paletteFor(name);
    const words = new Uint32Array(pixels.buffer, pixels.byteOffset, data.length);
    for (let i = 0; i < data.length; ++i) {
      const v = (((data[i] - min) / span - low) / range) * 255;
      words[i] = lut[v < 0 ? 0 : v > 255 ? 255 : v | 0];
    }
    return;
  }
  for (let i = 0, k = 0; i < data.length; ++i, k += 4) {
    const t = Math.max(0, Math.min(1, ((data[i] - min) / span - low) / range));
    if (name === 'jet') {
      const a = 4 * t;
      pixels[k] = 255 * (1.5 - Math.abs(a - 3));
      pixels[k + 1] = 255 * (1.5 - Math.abs(a - 2));
      pixels[k + 2] = 255 * (1.5 - Math.abs(a - 1));
    } else if (name === 'hot') {
      const a = 3 * t;
      pixels[k] = 255 * a;
      pixels[k + 1] = 255 * (a - 1);
      pixels[k + 2] = 255 * (a - 2);
    } else if (name === 'cool') {
      pixels[k] = 255 * (1 - t);
      pixels[k + 1] = 255 * t;
      pixels[k + 2] = 255;
    } else {
      pixels[k] = pixels[k + 1] = pixels[k + 2] = 255 * t;
    }
    pixels[k + 3] = 255;
  }
}

/** Canvas bitmap dimensions are integers. A fractional comparison would
 * allocate and clear the bitmap on every paint at e.g. 125% display scale. */
export function fitCanvas(canvas: HTMLCanvasElement, dw: number, dh: number, dpr: number): void {
  const width = Math.max(1, Math.round(dw * dpr)),
    height = Math.max(1, Math.round(dh * dpr));
  const sw = dw + 'px',
    sh = dh + 'px';
  if (canvas.style.width !== sw) canvas.style.width = sw;
  if (canvas.style.height !== sh) canvas.style.height = sh;
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
}

// Moving the viewport rectangle does not change the minimap image.
// Sample only the tiny bitmap, retaining the original nearest-neighbour
// mapping even if a browser scales drawImage using different pixel centres.
const minimaps = new WeakMap<HTMLCanvasElement, { key: string; rgba: ImageData }>();
export function paintMinimap(
  canvas: HTMLCanvasElement,
  mw: number,
  mh: number,
  src: Float32Array,
  w: number,
  h: number,
  flipX: boolean,
  flipY: boolean,
  name: string,
  low: number,
  width: number,
  min: number,
  max: number,
): void {
  if (!mw || !mh || src.length !== w * h) return;
  const key = `${objectId(src)}:${w}:${h}:${flipX}:${flipY}:${name}:${low}:${width}:${min}:${max}`;
  let slot = minimaps.get(canvas);
  if (slot?.key === key && canvas.width === mw && canvas.height === mh) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  if (canvas.width !== mw) canvas.width = mw;
  if (canvas.height !== mh) canvas.height = mh;
  if (!slot || slot.rgba.width !== mw || slot.rgba.height !== mh) {
    slot = { key: '', rgba: ctx.createImageData(mw, mh) };
    minimaps.set(canvas, slot);
  }
  const words = new Uint32Array(slot.rgba.data.buffer, slot.rgba.data.byteOffset, mw * mh);
  const palette = paletteFor(name);
  const span = max - min || 1,
    range = width || 1;
  for (let my = 0, i = 0; my < mh; my++) {
    const y = Math.floor((my / mh) * h),
      row = (flipY ? y : h - 1 - y) * w;
    for (let mx = 0; mx < mw; mx++, i++) {
      const x = Math.floor((mx / mw) * w);
      const value = src[row + (flipX ? w - 1 - x : x)];
      const level = (((value - min) / span - low) / range) * 255 + 0.5;
      words[i] = palette[level < 0 ? 0 : level > 255 ? 255 : level | 0];
    }
  }
  ctx.putImageData(slot.rgba, 0, 0);
  slot.key = key;
}
