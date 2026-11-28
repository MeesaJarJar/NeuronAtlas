/** 2D concept-attention overlay composited over the generated image. */

import { clamp01, emphasize, heatColor } from "../palette";
import type { ActivationSet } from "../types";

const GRID = 64;
const SIZE = 512;

let LUT: Uint8ClampedArray | null = null;

function rampLut(): Uint8ClampedArray {
  if (LUT) return LUT;
  LUT = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const [r, g, b] = heatColor(i / 255);
    LUT[i * 3] = Math.round(r * 255);
    LUT[i * 3 + 1] = Math.round(g * 255);
    LUT[i * 3 + 2] = Math.round(b * 255);
  }
  return LUT;
}

function percentileMax(src: Float32Array, offset: number, n: number, p = 0.99): number {
  const copy = new Float32Array(n);
  copy.set(src.subarray(offset, offset + n));
  copy.sort();
  const idx = Math.min(n - 1, Math.max(0, Math.floor(n * p)));
  return copy[idx] || 1e-9;
}

function sampleBilinear(src: Float32Array, x: number, y: number): number {
  const fx = (x + 0.5) / SIZE;
  const fy = (y + 0.5) / SIZE;
  const px = fx * GRID - 0.5;
  const py = fy * GRID - 0.5;
  const x0 = Math.max(0, Math.min(GRID - 1, Math.floor(px)));
  const y0 = Math.max(0, Math.min(GRID - 1, Math.floor(py)));
  const x1 = Math.min(GRID - 1, x0 + 1);
  const y1 = Math.min(GRID - 1, y0 + 1);
  const tx = Math.max(0, Math.min(1, px - x0));
  const ty = Math.max(0, Math.min(1, py - y0));
  const a = src[y0 * GRID + x0];
  const b = src[y0 * GRID + x1];
  const c = src[y1 * GRID + x0];
  const d = src[y1 * GRID + x1];
  return (a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty;
}

/**
 * Build a normalized 64x64 map for one concept. `layer` = -1 averages all
 * layers after per-layer percentile normalization, so every depth contributes.
 */
export function buildConceptMap(a: ActivationSet, concept: number, layer = -1): Float32Array {
  const out = new Float32Array(GRID * GRID);
  if (concept < 0 || !a.layers.length) return out;
  const chosen = layer >= 0 ? [a.layers[layer]] : a.layers;
  let used = 0;
  for (const lp of chosen) {
    if (!lp) continue;
    const { res } = lp.info;
    const n = res * res;
    const off = concept * n;
    if (off + n > lp.attn.length) continue;
    const max = percentileMax(lp.attn, off, n);
    for (let y = 0; y < GRID; y++) {
      const sy = Math.min(res - 1, Math.floor((y * res) / GRID));
      for (let x = 0; x < GRID; x++) {
        const sx = Math.min(res - 1, Math.floor((x * res) / GRID));
        out[y * GRID + x] += Math.min(1, lp.attn[off + sy * res + sx] / max);
      }
    }
    used++;
  }
  if (used > 1) {
    for (let i = 0; i < out.length; i++) out[i] /= used;
  }
  // Per-map contrast stretch.
  let max = 0;
  for (let i = 0; i < out.length; i++) max = Math.max(max, out[i]);
  if (max > 1e-9) {
    for (let i = 0; i < out.length; i++) out[i] = emphasize(out[i] / max, 0.82);
  }
  return out;
}

export interface OverlayState {
  concept: number;
  layer: number;
  opacity: number;
  enabled: boolean;
}

/** Paints the concept heatmap into a 512x512 canvas (CSS-blended with screen). */
export function drawOverlay(canvas: HTMLCanvasElement, a: ActivationSet | null, state: OverlayState): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  if (canvas.width !== SIZE || canvas.height !== SIZE) {
    canvas.width = SIZE;
    canvas.height = SIZE;
  }
  if (!a || !state.enabled || state.concept < 0 || state.opacity <= 0) {
    ctx.clearRect(0, 0, SIZE, SIZE);
    return;
  }
  const map = buildConceptMap(a, state.concept, state.layer);
  const lut = rampLut();
  const img = ctx.createImageData(SIZE, SIZE);
  const data = img.data;
  const alphaScale = clamp01(state.opacity) * 0.92;
  let i = 0;
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const v = clamp01(sampleBilinear(map, x, y));
      // Ignore the very low tail so the image stays readable.
      const aVal = v < 0.12 ? 0 : Math.pow((v - 0.12) / 0.88, 1.05) * alphaScale;
      const li = Math.min(255, Math.max(0, Math.round(v * 255))) * 3;
      data[i] = lut[li];
      data[i + 1] = lut[li + 1];
      data[i + 2] = lut[li + 2];
      data[i + 3] = Math.round(aVal * 255);
      i += 4;
    }
  }
  ctx.putImageData(img, 0, 0);
}

/** Mean attention of a concept per layer, normalized 0..1 for the layer rail. */
export function conceptLayerMeans(a: ActivationSet, concept: number): Float32Array {
  const out = new Float32Array(a.layers.length);
  if (concept < 0) return out;
  let max = 0;
  for (let i = 0; i < a.layers.length; i++) {
    const { res } = a.layers[i].info;
    const n = res * res;
    const off = concept * n;
    let sum = 0;
    for (let p = 0; p < n; p++) sum += a.layers[i].attn[off + p];
    out[i] = sum / n;
    max = Math.max(max, out[i]);
  }
  if (max > 1e-9) for (let i = 0; i < out.length; i++) out[i] /= max;
  return out;
}

/** Composite base image + overlay for PNG export. */
export function compositeForExport(a: ActivationSet, state: OverlayState): HTMLCanvasElement {
  const out = document.createElement("canvas");
  out.width = SIZE;
  out.height = SIZE;
  const ctx = out.getContext("2d")!;
  ctx.putImageData(a.image, 0, 0);
  const layerCanvas = document.createElement("canvas");
  layerCanvas.width = SIZE;
  layerCanvas.height = SIZE;
  drawOverlay(layerCanvas, a, { ...state, enabled: true });
  ctx.globalCompositeOperation = "screen";
  ctx.globalAlpha = state.enabled ? 1 : 0;
  ctx.drawImage(layerCanvas, 0, 0);
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = "source-over";
  return out;
}
