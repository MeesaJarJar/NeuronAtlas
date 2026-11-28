/** Concept colors, heat ramps, and layer accents. */

export const TOKEN_COLORS = [
  "#6ee7ff",
  "#a78bfa",
  "#ffb454",
  "#5eead4",
  "#f472b6",
  "#93c5fd",
  "#facc15",
  "#fb7185",
  "#34d399",
  "#c084fc",
  "#38bdf8",
  "#fb923c",
  "#a3e635",
  "#e879f9",
  "#fcd34d",
  "#22d3ee",
  "#f87171",
  "#818cf8",
  "#4ade80",
  "#f0abfc",
  "#fde68a",
  "#7dd3fc",
  "#fca5a5",
  "#86efac",
] as const;

export const MAX_CONCEPTS = TOKEN_COLORS.length;

export function tokenColor(i: number): string {
  return TOKEN_COLORS[i % TOKEN_COLORS.length];
}

export function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace("#", "");
  return [
    parseInt(h.slice(0, 2), 16) / 255,
    parseInt(h.slice(2, 4), 16) / 255,
    parseInt(h.slice(4, 6), 16) / 255,
  ];
}

/** Cyan → teal → violet → white ramp used by the volume. */
const HEAT_STOPS: Array<[number, [number, number, number]]> = [
  [0.0, [0.016, 0.027, 0.06]],
  [0.16, [0.035, 0.08, 0.17]],
  [0.34, [0.055, 0.19, 0.33]],
  [0.52, [0.09, 0.41, 0.5]],
  [0.68, [0.24, 0.75, 0.87]],
  [0.82, [0.62, 0.9, 1.0]],
  [0.92, [0.77, 0.71, 1.0]],
  [1.0, [1.0, 1.0, 1.0]],
];

/** Returns linear-ish sRGB floats 0..1. */
export function heatColor(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t));
  let a = HEAT_STOPS[0];
  let b = HEAT_STOPS[HEAT_STOPS.length - 1];
  for (let i = 1; i < HEAT_STOPS.length; i++) {
    if (x <= HEAT_STOPS[i][0]) {
      a = HEAT_STOPS[i - 1];
      b = HEAT_STOPS[i];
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

export function heatCss(t: number, alpha = 1): string {
  const [r, g, b] = heatColor(t);
  return `rgba(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)}, ${alpha})`;
}

/** 16 layer accents, deep blue → cyan → magenta. */
export const LAYER_COLORS = [
  "#3b82f6",
  "#4f8df8",
  "#5f9bf6",
  "#63a9f0",
  "#5fb7e8",
  "#57c4e0",
  "#50d0d6",
  "#4bdccb",
  "#5ce4bb",
  "#72e7a8",
  "#8ae7a0",
  "#a7e3a4",
  "#c4d9b2",
  "#d8c1d8",
  "#dfa8e6",
  "#e08dff",
];

export function layerColor(i: number): string {
  return LAYER_COLORS[i % LAYER_COLORS.length];
}

/** Normalize a Float32Array slice to 0..1 using a percentile. */
export function normalizeSlice(
  src: Float32Array,
  offset: number,
  length: number,
  percentile = 0.995,
): { data: Float32Array; max: number } {
  const scratch = new Float32Array(length);
  scratch.set(src.subarray(offset, offset + length));
  scratch.sort();
  const idx = Math.min(length - 1, Math.max(0, Math.floor(length * percentile)));
  const max = scratch[idx] || 1e-6;
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) out[i] = Math.min(1, src[offset + i] / max);
  return { data: out, max };
}

/** Signed power curve used to make low attention values readable. */
export function emphasize(x: number, gamma = 0.62): number {
  return Math.pow(Math.min(1, Math.max(0, x)), gamma);
}

export function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}
