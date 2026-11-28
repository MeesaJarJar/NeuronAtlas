/** 2D concept-attention overlay composited over the generated image. */

import { clamp01, emphasize, heatColor, hexToRgb, tokenColor } from "../palette";
import type { ActivationSet, OverlayMode } from "../types";

const GRID = 64;
const SIZE = 512;
/** Keep a few recently used layer maps in memory; each map is ~0.4 MB. */
const MAP_CACHE_LIMIT = 4;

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

/* ── entropy ramp: deep blue → teal → warm yellow ─────────────────────────── */

const ENTROPY_STOPS: Array<[number, [number, number, number]]> = [
  [0.0, [0.016, 0.031, 0.12]],
  [0.22, [0.027, 0.11, 0.3]],
  [0.45, [0.035, 0.33, 0.46]],
  [0.64, [0.06, 0.62, 0.55]],
  [0.8, [0.36, 0.82, 0.56]],
  [0.92, [0.96, 0.78, 0.34]],
  [1.0, [1.0, 0.95, 0.68]],
];

export function entropyColor(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t));
  let a = ENTROPY_STOPS[0];
  let b = ENTROPY_STOPS[ENTROPY_STOPS.length - 1];
  for (let i = 1; i < ENTROPY_STOPS.length; i++) {
    if (x <= ENTROPY_STOPS[i][0]) {
      a = ENTROPY_STOPS[i - 1];
      b = ENTROPY_STOPS[i];
      break;
    }
  }
  const span = b[0] - a[0] || 1;
  const u = Math.min(1, Math.max(0, (x - a[0]) / span));
  const smooth = u * u * (3 - 2 * u);
  return [
    a[1][0] + (b[1][0] - a[1][0]) * smooth,
    a[1][1] + (b[1][1] - a[1][1]) * smooth,
    a[1][2] + (b[1][2] - a[1][2]) * smooth,
  ];
}

let ENTROPY_LUT: Uint8ClampedArray | null = null;

function entropyLut(): Uint8ClampedArray {
  if (ENTROPY_LUT) return ENTROPY_LUT;
  ENTROPY_LUT = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const [r, g, b] = entropyColor(i / 255);
    ENTROPY_LUT[i * 3] = Math.round(r * 255);
    ENTROPY_LUT[i * 3 + 1] = Math.round(g * 255);
    ENTROPY_LUT[i * 3 + 2] = Math.round(b * 255);
  }
  return ENTROPY_LUT;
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

/* ── dominant / entropy maps ──────────────────────────────────────────────── */

interface DominantData {
  /** GRID*GRID RGB triples, token palette color per site. */
  colors: Uint8ClampedArray;
  /** GRID*GRID 0..1 alpha, faint where the winner barely beats the runner-up. */
  alpha: Float32Array;
}

const tokenMapCache = new WeakMap<ActivationSet, Map<number, Float32Array[]>>();
const dominantCache = new WeakMap<ActivationSet, Map<number, DominantData>>();
const entropyCache = new WeakMap<ActivationSet, Map<number, Float32Array>>();
const tokenRgbCache = new WeakMap<ActivationSet, Array<[number, number, number]>>();

function cacheSlot<T>(cache: WeakMap<ActivationSet, Map<number, T>>, a: ActivationSet): Map<number, T> {
  let byLayer = cache.get(a);
  if (!byLayer) {
    byLayer = new Map<number, T>();
    cache.set(a, byLayer);
  }
  return byLayer;
}

function remember<T>(byLayer: Map<number, T>, layer: number, value: T): T {
  byLayer.set(layer, value);
  while (byLayer.size > MAP_CACHE_LIMIT) {
    const oldest = byLayer.keys().next().value;
    if (oldest === undefined) break;
    byLayer.delete(oldest);
  }
  return value;
}

/** Per-token normalized 64x64 maps for one layer (or all layers when -1). */
function tokenMaps(a: ActivationSet, layer: number): Float32Array[] {
  const byLayer = cacheSlot(tokenMapCache, a);
  const hit = byLayer.get(layer);
  if (hit) return hit;
  const maps: Float32Array[] = [];
  for (let c = 0; c < a.tokens.length; c++) maps.push(buildConceptMap(a, c, layer));
  return remember(byLayer, layer, maps);
}

function tokenRgb(a: ActivationSet, index: number): [number, number, number] {
  let colors = tokenRgbCache.get(a);
  if (!colors) {
    colors = [];
    tokenRgbCache.set(a, colors);
  }
  const cached = colors[index];
  if (cached) return cached;
  const hex = a.tokens[index]?.color;
  const parsed = hex && /^#[0-9a-f]{6}$/i.test(hex) ? hexToRgb(hex) : hexToRgb(tokenColor(index));
  const rgb: [number, number, number] = [
    Math.round(parsed[0] * 255),
    Math.round(parsed[1] * 255),
    Math.round(parsed[2] * 255),
  ];
  colors[index] = rgb;
  return rgb;
}

function dominantData(a: ActivationSet, layer: number): DominantData {
  const byLayer = cacheSlot(dominantCache, a);
  const hit = byLayer.get(layer);
  if (hit) return hit;

  const colors = new Uint8ClampedArray(GRID * GRID * 3);
  const alpha = new Float32Array(GRID * GRID);
  const maps = tokenMaps(a, layer);
  const n = maps.length;
  const palette: Array<[number, number, number]> = [];
  for (let c = 0; c < n; c++) palette.push(tokenRgb(a, c));

  const sites = GRID * GRID;
  for (let p = 0; p < sites; p++) {
    let top = 0;
    let second = 0;
    let winner = 0;
    for (let c = 0; c < n; c++) {
      const v = maps[c][p];
      if (v > top) {
        second = top;
        top = v;
        winner = c;
      } else if (v > second) {
        second = v;
      }
    }
    if (top <= 1e-6) continue;
    // Confidence blends the normalized winner value with the margin over the
    // runner-up, so near-ties stay faint instead of painting hard boundaries.
    const margin = n > 1 ? clamp01((top - second) / Math.max(top, 1e-9)) : 1;
    const confidence = clamp01(top) * (0.16 + 0.84 * margin);
    alpha[p] = clamp01(Math.pow(confidence, 0.9));
    const rgb = palette[winner];
    colors[p * 3] = rgb[0];
    colors[p * 3 + 1] = rgb[1];
    colors[p * 3 + 2] = rgb[2];
  }

  return remember(byLayer, layer, { colors, alpha });
}

/** Categorical dominant-token map: GRID*GRID RGB triples. */
export function buildDominantMap(a: ActivationSet, layer = -1): Uint8ClampedArray {
  return dominantData(a, layer).colors.slice();
}

/** Confidence (alpha) for the dominant-token map, GRID*GRID 0..1. */
export function buildDominantConfidence(a: ActivationSet, layer = -1): Float32Array {
  return dominantData(a, layer).alpha.slice();
}

function entropyMap(a: ActivationSet, layer: number): Float32Array {
  const byLayer = cacheSlot(entropyCache, a);
  const hit = byLayer.get(layer);
  if (hit) return hit;

  const out = new Float32Array(GRID * GRID);
  if (!a.layers.length || !a.tokens.length) return remember(byLayer, layer, out);
  const chosen = layer >= 0 ? [a.layers[layer]] : a.layers;
  let used = 0;

  for (const probe of chosen) {
    if (!probe) continue;
    const res = probe.info.res;
    const n = res * res;
    if (!(n > 0)) continue;
    const available = Math.min(a.tokens.length, Math.floor(probe.attn.length / n));
    if (available <= 0) continue;
    // Normalized Shannon entropy over the renormalized prompt-token row.
    const invLog = available > 1 ? 1 / Math.log(available) : 0;

    for (let gy = 0; gy < GRID; gy++) {
      const sy = Math.min(res - 1, Math.floor((gy * res) / GRID));
      for (let gx = 0; gx < GRID; gx++) {
        const sx = Math.min(res - 1, Math.floor((gx * res) / GRID));
        const p = sy * res + sx;
        let sum = 0;
        for (let c = 0; c < available; c++) {
          const v = probe.attn[c * n + p];
          if (v > 0) sum += v;
        }
        if (sum <= 1e-12) continue;
        let h = 0;
        for (let c = 0; c < available; c++) {
          const q = probe.attn[c * n + p] / sum;
          if (q > 0) h -= q * Math.log(q);
        }
        out[gy * GRID + gx] += h * invLog;
      }
    }
    used++;
  }

  if (used > 1) {
    for (let i = 0; i < out.length; i++) out[i] /= used;
  }
  for (let i = 0; i < out.length; i++) out[i] = clamp01(out[i]);
  return remember(byLayer, layer, out);
}

/** Normalized per-site entropy over prompt tokens, GRID*GRID 0..1. */
export function buildEntropyMap(a: ActivationSet, layer = -1): Float32Array {
  return entropyMap(a, layer).slice();
}

export interface OverlayState {
  concept: number;
  layer: number;
  opacity: number;
  enabled: boolean;
  /** Visualization flavor. Defaults to "concept" for backwards compatibility. */
  mode?: OverlayMode;
}

/** Paints the selected overlay mode into a 512x512 canvas (CSS-blended with screen). */
export function drawOverlay(canvas: HTMLCanvasElement, a: ActivationSet | null, state: OverlayState): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  if (canvas.width !== SIZE || canvas.height !== SIZE) {
    canvas.width = SIZE;
    canvas.height = SIZE;
  }

  const mode: OverlayMode = state.mode ?? "concept";
  const needsConcept = mode === "concept";
  const empty =
    !a ||
    !state.enabled ||
    state.opacity <= 0 ||
    (needsConcept && state.concept < 0) ||
    (!needsConcept && a.tokens.length === 0);
  if (empty) {
    ctx.clearRect(0, 0, SIZE, SIZE);
    return;
  }

  const alphaScale = clamp01(state.opacity) * 0.92;
  if (mode === "dominant") {
    drawDominant(ctx, a, state.layer, alphaScale);
    return;
  }
  if (mode === "entropy") {
    drawEntropy(ctx, a, state.layer, alphaScale);
    return;
  }

  const map = buildConceptMap(a, state.concept, state.layer);
  const lut = rampLut();
  const img = ctx.createImageData(SIZE, SIZE);
  const data = img.data;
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

/** Nearest-neighbor categorical paint; each 64x64 site keeps its winner. */
function drawDominant(
  ctx: CanvasRenderingContext2D,
  a: ActivationSet,
  layer: number,
  alphaScale: number,
): void {
  const { colors, alpha } = dominantData(a, layer);
  const img = ctx.createImageData(SIZE, SIZE);
  const data = img.data;
  let i = 0;
  for (let y = 0; y < SIZE; y++) {
    const row = (y >> 3) * GRID;
    for (let x = 0; x < SIZE; x++) {
      const site = row + (x >> 3);
      data[i] = colors[site * 3];
      data[i + 1] = colors[site * 3 + 1];
      data[i + 2] = colors[site * 3 + 2];
      data[i + 3] = Math.round(clamp01(alpha[site]) * alphaScale * 255);
      i += 4;
    }
  }
  ctx.putImageData(img, 0, 0);
}

/** Smooth entropy field through the blue→teal→yellow ramp. */
function drawEntropy(
  ctx: CanvasRenderingContext2D,
  a: ActivationSet,
  layer: number,
  alphaScale: number,
): void {
  const map = entropyMap(a, layer);
  const lut = entropyLut();
  const img = ctx.createImageData(SIZE, SIZE);
  const data = img.data;
  let i = 0;
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const v = clamp01(sampleBilinear(map, x, y));
      const li = Math.min(255, Math.round(v * 255)) * 3;
      data[i] = lut[li];
      data[i + 1] = lut[li + 1];
      data[i + 2] = lut[li + 2];
      data[i + 3] = Math.round(Math.pow(v, 1.15) * alphaScale * 255);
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
