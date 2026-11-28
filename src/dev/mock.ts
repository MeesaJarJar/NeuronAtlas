/**
 * Development-only synthetic activations so the visualization modules can be
 * built and reviewed before the 2.4 GB weights finish downloading.
 * Never imported by the production boot path.
 */
import type { ActivationSet, ConceptToken, LayerProbe, ManifestLayer } from "../types";
import { tokenColor } from "../palette";

const LABELS: Array<[string, ManifestLayer["block"], number, number, number]> = [
  ["D0.0", "down", 64, 5, 320],
  ["D0.1", "down", 64, 5, 320],
  ["D1.0", "down", 32, 10, 640],
  ["D1.1", "down", 32, 10, 640],
  ["D2.0", "down", 16, 20, 1280],
  ["D2.1", "down", 16, 20, 1280],
  ["M0.0", "mid", 8, 20, 1280],
  ["U1.0", "up", 16, 20, 1280],
  ["U1.1", "up", 16, 20, 1280],
  ["U1.2", "up", 16, 20, 1280],
  ["U2.0", "up", 32, 10, 640],
  ["U2.1", "up", 32, 10, 640],
  ["U2.2", "up", 32, 10, 640],
  ["U3.0", "up", 64, 5, 320],
  ["U3.1", "up", 64, 5, 320],
  ["U3.2", "up", 64, 5, 320],
];

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rnd: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rnd();
  while (v === 0) v = rnd();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function makeImage(): ImageData {
  const S = 512;
  const data = new Uint8ClampedArray(S * S * 4);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const i = (y * S + x) * 4;
      const t = y / S;
      let r = 8 + 26 * (1 - t);
      let g = 14 + 44 * (1 - t);
      let b = 30 + 86 * (1 - t);
      // mountains
      const m = 0.55 + 0.15 * Math.sin(x * 0.008) + 0.08 * Math.sin(x * 0.021 + 1.4);
      if (t > m) {
        r = 16 + 20 * (t - m);
        g = 24 + 30 * (t - m);
        b = 34 + 38 * (t - m);
      }
      // cabin
      const cx = 300;
      const cy = 330;
      if (x > cx && x < cx + 78 && y > cy && y < cy + 62) {
        r = 54;
        g = 32;
        b = 22;
        if (x > cx + 20 && x < cx + 44 && y > cy + 20 && y < cy + 46) {
          r = 255;
          g = 186;
          b = 96;
        }
      }
      // roof
      if (y > cy - 34 && y < cy && Math.abs(x - (cx + 39)) < (y - (cy - 34)) * 1.15) {
        r = 74;
        g = 84;
        b = 96;
      }
      // moon
      const dx = x - 404;
      const dy = y - 96;
      if (dx * dx + dy * dy < 22 * 22) {
        r = 224;
        g = 236;
        b = 255;
      }
      // grain
      const n = (Math.random() - 0.5) * 5;
      data[i] = r + n;
      data[i + 1] = g + n;
      data[i + 2] = b + n;
      data[i + 3] = 255;
    }
  }
  return new ImageData(data, S, S);
}

export function makeMockActivations(prompt = "a cinematic photo of a snowy cabin in a pine forest at dusk, warm window light"): ActivationSet {
  const rnd = mulberry32(7);
  const words = prompt
    .replace(/[^\p{L}\p{N}\s,]/gu, "")
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 14);
  const tokens: ConceptToken[] = words.map((w, i) => ({
    index: i + 1,
    id: 1000 + i,
    text: w,
    color: tokenColor(i),
  }));

  const layers: LayerProbe[] = LABELS.map(([label, block, res, heads, channels], li) => {
    const info: ManifestLayer = {
      index: li,
      key: label,
      label,
      block,
      res,
      heads,
      channels,
      q: "",
      k: "",
      v: "",
      dtype: "float16",
    };
    const attn = new Float32Array(tokens.length * res * res);
    // Each concept gets a drifting blob; centres move smoothly with depth.
    for (let c = 0; c < tokens.length; c++) {
      const phase = c * 1.7;
      const cx = 0.5 + 0.26 * Math.sin(phase + li * 0.21);
      const cy = 0.5 + 0.24 * Math.cos(phase * 0.8 + li * 0.17);
      const sigma = 0.12 + 0.05 * Math.sin(li * 0.4 + c);
      const base = 0.02 + 0.012 * ((c * 7 + li * 3) % 5);
      let sum = 0;
      for (let y = 0; y < res; y++) {
        for (let x = 0; x < res; x++) {
          const u = (x + 0.5) / res;
          const v = (y + 0.5) / res;
          const d2 = (u - cx) ** 2 + (v - cy) ** 2;
          const val = base + Math.exp(-d2 / (2 * sigma * sigma)) * (0.7 + 0.3 * Math.sin(li + c));
          attn[c * res * res + y * res + x] = val;
          sum += val;
        }
      }
      for (let i = 0; i < res * res; i++) attn[c * res * res + i] /= sum;
    }

    const v = new Float32Array(tokens.length * channels);
    for (let c = 0; c < tokens.length; c++) {
      const centre = Math.floor(((c * 37 + li * 13) % channels) * 0.9);
      for (let ch = 0; ch < channels; ch++) {
        const d = Math.abs(ch - centre);
        v[c * channels + ch] = Math.exp(-(d * d) / (2 * 18 * 18)) * 1.6 + gaussian(rnd) * 0.12;
      }
    }
    return { info, attn, v };
  });

  const importance = new Float32Array(tokens.length);
  let max = 0;
  for (let c = 0; c < tokens.length; c++) {
    let s = 0;
    for (const l of layers) {
      const n = l.info.res * l.info.res;
      let m = 0;
      for (let i = 0; i < n; i++) m += l.attn[c * n + i];
      s += m / n;
    }
    importance[c] = s;
    max = Math.max(max, s);
  }
  for (let c = 0; c < tokens.length; c++) importance[c] /= max || 1;

  const shareTotal = importance.reduce((sum, value) => sum + value, 0);
  const attentionShare = new Float32Array(tokens.length);
  if (shareTotal > 0) {
    for (let c = 0; c < tokens.length; c++) attentionShare[c] = (importance[c] / shareTotal) * 100;
  }

  return {
    prompt,
    seed: 7,
    tokens,
    layers,
    importance,
    attentionShare,
    image: makeImage(),
    timings: { textEncoder: 120, unet: 840, vae: 210, probe: 95, total: 1265 },
  };
}
