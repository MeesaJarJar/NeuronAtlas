/**
 * Pure map, colormap and centroid helpers for the 3D volume lenses.
 *
 * The volume renderer wraps these 64x64 RGBA buffers in DataTextures. Nothing
 * here touches WebGL or the DOM, so the normalization, signed/entropy ramps and
 * route-centroid math can be exercised directly.
 */

import type { LayerProbe } from "../types";
import { clamp01, emphasize, heatColor, normalizeSlice } from "../palette";

export const SLICE_TEX_SIZE = 64;

export type Rgb = readonly [number, number, number];
export type Rgba = readonly [number, number, number, number];

/** Attention centroid in normalized plane coordinates. */
export interface SliceCentroid {
  /** 0..1, left -> right. */
  u: number;
  /** 0..1, top -> bottom; attention row 0 is the top edge of the plane. */
  v: number;
  /** Sum of the positive finite attention weights used. */
  mass: number;
}

type RampStop = readonly [number, Rgb];

/** Hermite-interpolated color ramp over x in 0..1. */
function sampleRamp(stops: readonly RampStop[], x: number): Rgb {
  const t = clamp01(x);
  const first = stops[0];
  if (t <= first[0]) return first[1];
  for (let i = 1; i < stops.length; i++) {
    const hi = stops[i];
    if (t <= hi[0]) {
      const lo = stops[i - 1];
      const span = hi[0] - lo[0] || 1;
      const u = clamp01((t - lo[0]) / span);
      const k = u * u * (3 - 2 * u);
      return [
        lo[1][0] + (hi[1][0] - lo[1][0]) * k,
        lo[1][1] + (hi[1][1] - lo[1][1]) * k,
        lo[1][2] + (hi[1][2] - lo[1][2]) * k,
      ];
    }
  }
  return stops[stops.length - 1][1];
}

/**
 * Signed difference ramp. The midpoint is near-black so tiny deltas fade into
 * the backing card; decreases run amber/orange, increases run blue/cyan.
 */
const DELTA_RAMP: readonly RampStop[] = [
  [0.0, [1.0, 0.62, 0.18]],
  [0.2, [0.94, 0.38, 0.09]],
  [0.42, [0.34, 0.13, 0.035]],
  [0.5, [0.025, 0.04, 0.07]],
  [0.58, [0.02, 0.22, 0.42]],
  [0.8, [0.09, 0.62, 0.92]],
  [1.0, [0.58, 0.96, 1.0]],
];

/** Map a signed delta in -1..1 to amber (decrease) ... near-black ... cyan (increase). */
export function deltaColor(t: number): Rgb {
  return sampleRamp(DELTA_RAMP, (Math.min(1, Math.max(-1, t)) + 1) * 0.5);
}

/** Low entropy (committed) is dark blue; high entropy (diffuse) is warm. */
const ENTROPY_RAMP: readonly RampStop[] = [
  [0.0, [0.015, 0.04, 0.14]],
  [0.28, [0.02, 0.2, 0.4]],
  [0.52, [0.02, 0.52, 0.62]],
  [0.72, [0.18, 0.78, 0.7]],
  [0.88, [0.86, 0.8, 0.42]],
  [1.0, [1.0, 0.55, 0.22]],
];

/** Map normalized entropy 0..1 to dark blue -> teal -> warm. */
export function entropyColor(t: number): Rgb {
  return sampleRamp(ENTROPY_RAMP, t);
}

/**
 * Robust absolute scale: the requested percentile of |values|, falling back to
 * the maximum when the percentile lands on an all-zero tail. Returns 0 when
 * every value is zero or non-finite.
 */
export function robustAbsPeak(values: Float32Array, percentile = 0.99): number {
  if (!values.length) return 0;
  const abs = new Float32Array(values.length);
  let max = 0;
  for (let i = 0; i < values.length; i++) {
    const value = Math.abs(values[i]);
    const safe = Number.isFinite(value) ? value : 0;
    abs[i] = safe;
    if (safe > max) max = safe;
  }
  if (!(max > 0)) return 0;
  abs.sort();
  const p = Number.isFinite(percentile) ? Math.min(1, Math.max(0, percentile)) : 0.99;
  const index = Math.min(abs.length - 1, Math.floor(abs.length * p));
  return abs[index] > 0 ? abs[index] : max;
}

/** Bilinear lookup in a row-major res x res slice. */
function sampleBilinear(
  values: Float32Array,
  res: number,
  u: number,
  v: number,
): number {
  const fx = u * res - 0.5;
  const fy = v * res - 0.5;
  const x0 = Math.min(res - 1, Math.max(0, Math.floor(fx)));
  const y0 = Math.min(res - 1, Math.max(0, Math.floor(fy)));
  const x1 = Math.min(res - 1, x0 + 1);
  const y1 = Math.min(res - 1, y0 + 1);
  const tx = Math.min(1, Math.max(0, fx - x0));
  const ty = Math.min(1, Math.max(0, fy - y0));
  const a = values[y0 * res + x0];
  const b = values[y0 * res + x1];
  const c = values[y1 * res + x0];
  const d = values[y1 * res + x1];
  return (a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty;
}

/**
 * Resample a source slice to a square RGBA buffer. Rows are flipped when
 * written so attention row 0 is uploaded at the top of the plane (matching the
 * DataTexture's flipY = false setting).
 */
function rasterize(
  values: Float32Array,
  res: number,
  texSize: number,
  shade: (value: number) => Rgba,
): Uint8Array {
  const size = Math.max(1, Math.floor(texSize));
  const bytes = new Uint8Array(size * size * 4);
  for (let py = 0; py < size; py++) {
    const v = 1 - (py + 0.5) / size;
    for (let px = 0; px < size; px++) {
      const u = (px + 0.5) / size;
      const [r, g, b, a] = shade(sampleBilinear(values, res, u, v));
      const i = (py * size + px) * 4;
      bytes[i] = Math.round(clamp01(r) * 255);
      bytes[i + 1] = Math.round(clamp01(g) * 255);
      bytes[i + 2] = Math.round(clamp01(b) * 255);
      bytes[i + 3] = Math.round(clamp01(a) * 255);
    }
  }
  return bytes;
}

/** Existing concept lens: percentile-normalized attention -> cyan heat ramp. */
export function buildConceptPixels(
  probe: LayerProbe | null,
  concept: number,
  alphaGain: number,
  texSize = SLICE_TEX_SIZE,
): Uint8Array | null {
  if (!probe || !Number.isInteger(concept) || concept < 0) return null;
  const res = probe.info.res;
  if (!Number.isInteger(res) || res <= 0) return null;
  const n = res * res;
  const offset = concept * n;
  if (offset + n > probe.attn.length) return null;

  const { data } = normalizeSlice(probe.attn, offset, n, 0.995);
  return rasterize(data, res, texSize, (value) => {
    const t = emphasize(value, 0.62);
    const [r, g, b] = heatColor(t);
    return [r, g, b, (0.04 + 0.96 * t) * alphaGain];
  });
}

/**
 * Raw signed difference `edited - original` for one concept, or null when the
 * pair is missing, resolutions disagree, or the concept is out of range.
 */
export function computeDeltaMap(
  original: LayerProbe | null,
  edited: LayerProbe | null,
  concept: number,
): Float32Array | null {
  if (!original || !edited || !Number.isInteger(concept) || concept < 0) return null;
  const res = original.info.res;
  if (!Number.isInteger(res) || res <= 0 || edited.info.res !== res) return null;
  const n = res * res;
  const offset = concept * n;
  if (offset + n > original.attn.length || offset + n > edited.attn.length) return null;

  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const d = edited.attn[offset + i] - original.attn[offset + i];
    out[i] = Number.isFinite(d) ? d : 0;
  }
  return out;
}

/**
 * Signed delta texture. Each layer is scaled by its own p99 of |delta| so a
 * small local edit stays visible; near-zero sites are fully transparent.
 */
export function buildDeltaPixels(
  original: LayerProbe | null,
  edited: LayerProbe | null,
  concept: number,
  alphaGain: number,
  texSize = SLICE_TEX_SIZE,
): Uint8Array | null {
  const map = computeDeltaMap(original, edited, concept);
  if (!map || !original) return null;
  const peak = robustAbsPeak(map, 0.99);
  if (!(peak > 1e-12)) return null;

  return rasterize(map, original.info.res, texSize, (value) => {
    const t = Math.min(1, Math.max(-1, value / peak));
    const [r, g, b] = deltaColor(t);
    const mag = Math.abs(t);
    const dead = 0.035;
    const alpha = mag <= dead ? 0 : Math.pow((mag - dead) / (1 - dead), 0.7);
    return [r, g, b, alpha * alphaGain];
  });
}

/**
 * Per-site normalized entropy over the prompt-token attention maps:
 * p_t = a[t*n+s] / sum_t a[t*n+s], H = -sum p log p / log(nTokens).
 *
 * `nTokens` is capped by the maps actually present in `probe.attn`. Degenerate
 * (zero-mass or non-finite) sites are left at 0.
 */
export function computeEntropyMap(
  probe: LayerProbe | null,
  nTokens: number,
): Float32Array | null {
  if (!probe) return null;
  const res = probe.info.res;
  if (!Number.isInteger(res) || res <= 0) return null;
  const n = res * res;
  const available = Math.floor(probe.attn.length / n);
  const requested = Number.isFinite(nTokens) ? Math.floor(nTokens) : 0;
  const count = Math.min(Math.max(0, requested), available);
  if (count < 2) return null;

  const invLog = 1 / Math.log(count);
  const out = new Float32Array(n);
  let anyMass = false;

  for (let s = 0; s < n; s++) {
    let mass = 0;
    for (let t = 0; t < count; t++) {
      const value = probe.attn[t * n + s];
      if (value > 0 && Number.isFinite(value)) mass += value;
    }
    if (!(mass > 1e-12)) continue;
    anyMass = true;

    let entropy = 0;
    const inv = 1 / mass;
    for (let t = 0; t < count; t++) {
      const value = probe.attn[t * n + s];
      const p = value > 0 && Number.isFinite(value) ? value * inv : 0;
      if (p > 0) entropy -= p * Math.log(p);
    }
    out[s] = clamp01(entropy * invLog);
  }

  return anyMass ? out : null;
}

/** Entropy texture: dark blue (committed) -> teal -> warm (diffuse). */
export function buildEntropyPixels(
  probe: LayerProbe | null,
  nTokens: number,
  alphaGain: number,
  texSize = SLICE_TEX_SIZE,
): Uint8Array | null {
  if (!probe) return null;
  const map = computeEntropyMap(probe, nTokens);
  if (!map) return null;

  return rasterize(map, probe.info.res, texSize, (value) => {
    const t = clamp01(value);
    const [r, g, b] = entropyColor(t);
    return [r, g, b, (0.1 + 0.9 * t) * alphaGain];
  });
}

/**
 * Weighted attention centroid for one concept. Returns null when the concept
 * is out of range or its map has zero or non-finite mass, which is how the
 * route skips empty layers.
 */
export function attentionCentroid(
  probe: LayerProbe | null,
  concept: number,
): SliceCentroid | null {
  if (!probe || !Number.isInteger(concept) || concept < 0) return null;
  const res = probe.info.res;
  if (!Number.isInteger(res) || res <= 0) return null;
  const n = res * res;
  const offset = concept * n;
  if (offset + n > probe.attn.length) return null;

  let mass = 0;
  let sumX = 0;
  let sumY = 0;
  for (let y = 0; y < res; y++) {
    const row = offset + y * res;
    for (let x = 0; x < res; x++) {
      const w = probe.attn[row + x];
      if (!(w > 0) || !Number.isFinite(w)) continue;
      mass += w;
      sumX += w * (x + 0.5);
      sumY += w * (y + 0.5);
    }
  }

  if (
    !(mass > 1e-12) ||
    !Number.isFinite(mass) ||
    !Number.isFinite(sumX) ||
    !Number.isFinite(sumY)
  ) {
    return null;
  }

  return {
    u: clamp01(sumX / mass / res),
    v: clamp01(sumY / mass / res),
    mass,
  };
}
