/**
 * Token x layer attention matrix.
 *
 * Rows are prompt concepts, columns are the 16 cross-attention layers. Cell
 * alpha is the concept's mean normalized attention in that layer, mapped
 * through a global 98th percentile. A 3px token-color bar runs down each row,
 * the primary row is outlined, and the focused layer column is marked.
 */

import type { ActivationSet } from "../types";
import { emphasize, hexToRgb, normalizeSlice, tokenColor } from "../palette";

export interface MatrixViewOptions {
  onPick?: (concept: number, layer: number) => void;
}

export interface MatrixView {
  setActivations(a: ActivationSet | null): void;
  setPrimary(concept: number): void;
  setLayer(layer: number): void;
  resize(): void;
}

const BAR_W = 3;
const PAD_LEFT = BAR_W + 2;
const BG = "#05080f";

export function createMatrixView(
  canvas: HTMLCanvasElement,
  opts: MatrixViewOptions = {},
): MatrixView {
  const ctx = canvas.getContext("2d");

  let activation: ActivationSet | null = null;
  let primary = -1;
  let layer = -1;
  let means: Float32Array | null = null;
  let nConcepts = 0;
  let nLayers = 0;
  let maxMean = 1;
  let minMean = 0;
  let cssW = 0;
  let cssH = 0;
  let dpr = 1;
  let raf = 0;
  let colorCache: Array<[number, number, number]> = [];

  function colorFor(index: number): [number, number, number] {
    const cached = colorCache[index];
    if (cached) return cached;
    const hex = activation?.tokens[index]?.color ?? tokenColor(index);
    const rgb = hexToRgb(hex);
    colorCache[index] = rgb;
    return rgb;
  }

  /** hexToRgb returns 0..1 floats; CSS rgb() needs 0..255. */
  function rgba(rgb: [number, number, number], alpha: number): string {
    return `rgba(${Math.round(rgb[0] * 255)}, ${Math.round(rgb[1] * 255)}, ${Math.round(
      rgb[2] * 255,
    )}, ${alpha})`;
  }

  function computeMeans(a: ActivationSet): Float32Array {
    const concepts = a.tokens.length;
    const layers = a.layers.length;
    const out = new Float32Array(concepts * layers);

    for (let li = 0; li < layers; li++) {
      const probe = a.layers[li];
      if (!probe) continue;
      const res = probe.info.res;
      const n = res * res;
      if (n <= 0) continue;

      for (let c = 0; c < concepts; c++) {
        const offset = c * n;
        if (offset + n > probe.attn.length) continue;
        // Raw spatial means scale with 1/res^2, which would make the 64x64
        // columns invisible beside the 8x8 bottleneck. Normalize each slice
        // with the same p99.5 the volume uses before taking the spatial mean;
        // the alpha mapping below is still a single global percentile.
        const { data } = normalizeSlice(probe.attn, offset, n, 0.995);
        let sum = 0;
        for (let i = 0; i < n; i++) sum += data[i];
        out[c * layers + li] = sum / n;
      }
    }
    return out;
  }

  function updateScale(): void {
    if (!means || means.length === 0) {
      maxMean = 1;
      minMean = 0;
      return;
    }
    const sorted = Float32Array.from(means);
    sorted.sort();
    // p98 is the ceiling; a low percentile floor gives the narrow mock
    // distribution enough dynamic range to read as a matrix, not stripes.
    const high = Math.min(sorted.length - 1, Math.max(0, Math.floor(sorted.length * 0.98)));
    const low = Math.min(sorted.length - 1, Math.max(0, Math.floor(sorted.length * 0.02)));
    maxMean = sorted[high] || 1e-6;
    minMean = sorted[low] || 0;
  }

  interface Layout {
    showLabels: boolean;
    padTop: number;
    matrixW: number;
    matrixH: number;
    rowH: number;
    cellW: number;
  }

  function layout(): Layout {
    const showLabels = cssW > 600;
    const padTop = showLabels ? 10 : 1;
    const concepts = Math.max(1, nConcepts);
    const layers = Math.max(1, nLayers);
    const matrixW = Math.max(1, cssW - PAD_LEFT - 1);
    const matrixH = Math.max(1, cssH - padTop - 1);
    return {
      showLabels,
      padTop,
      matrixW,
      matrixH,
      rowH: Math.max(2, matrixH / concepts),
      cellW: matrixW / layers,
    };
  }

  function drawEmpty(w: number, h: number): void {
    if (!ctx) return;
    const cols = 16;
    const cw = (w - PAD_LEFT - 1) / cols;
    ctx.fillStyle = "rgba(38, 51, 80, 0.16)";
    for (let i = 0; i < cols; i++) {
      ctx.fillRect(PAD_LEFT + i * cw + 0.5, 1, Math.max(0.5, cw - 1), h - 2);
    }
  }

  function draw(): void {
    if (!ctx) return;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w < 1 || h < 1) return;

    dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pw = Math.max(1, Math.round(w * dpr));
    const ph = Math.max(1, Math.round(h * dpr));
    if (canvas.width !== pw) canvas.width = pw;
    if (canvas.height !== ph) canvas.height = ph;

    cssW = w;
    cssH = h;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = BG;
    ctx.fillRect(0, 0, w, h);

    if (!activation || !means || nConcepts === 0 || nLayers === 0) {
      drawEmpty(w, h);
      return;
    }

    const { showLabels, padTop, matrixW, matrixH, rowH, cellW } = layout();

    // label strip is part of the canvas; cells stay untouched below it
    if (showLabels) {
      ctx.font =
        '500 6.5px ui-monospace, "SFMono-Regular", "Cascadia Code", Menlo, Consolas, monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (let li = 0; li < nLayers; li++) {
        const info = activation.layers[li]?.info;
        const label = info?.label ?? `L${li}`;
        const x = PAD_LEFT + li * cellW + cellW / 2;
        ctx.fillStyle =
          layer === li ? "rgba(133, 239, 255, 0.95)" : "rgba(108, 124, 153, 0.78)";
        ctx.fillText(label, x, 4.8);
      }
    }

    // cells; a touch of white keeps dim rows from sinking into the panel
    const WHITE_MIX = 0.2;
    for (let c = 0; c < nConcepts; c++) {
      const [r, g, b] = colorFor(c);
      const cellRgb: [number, number, number] = [
        r + (1 - r) * WHITE_MIX,
        g + (1 - g) * WHITE_MIX,
        b + (1 - b) * WHITE_MIX,
      ];
      const y = padTop + c * rowH;
      const span = Math.max(1e-9, maxMean - minMean);
      for (let li = 0; li < nLayers; li++) {
        const mean = means[c * nLayers + li];
        const t = emphasize(Math.min(1, Math.max(0, (mean - minMean) / span)), 0.7);
        const alpha = 0.18 + 0.82 * t;
        const x = PAD_LEFT + li * cellW;
        ctx.fillStyle = rgba(cellRgb, Number(alpha.toFixed(3)));
        ctx.fillRect(
          x + 0.5,
          y + 0.5,
          Math.max(0.5, cellW - 1),
          Math.max(0.5, rowH - 1),
        );
      }
    }

    // token bars
    for (let c = 0; c < nConcepts; c++) {
      const [r, g, b] = colorFor(c);
      const y = padTop + c * rowH;
      ctx.fillStyle = rgba([r, g, b], 0.92);
      ctx.fillRect(0, y + 0.5, BAR_W, Math.max(1, rowH - 1));
    }

    // focused layer column: dim the rest, then outline in instrument cyan
    if (layer >= 0 && layer < nLayers) {
      ctx.fillStyle = "rgba(5, 8, 15, 0.24)";
      for (let li = 0; li < nLayers; li++) {
        if (li === layer) continue;
        ctx.fillRect(PAD_LEFT + li * cellW + 0.5, padTop, Math.max(0.5, cellW - 1), matrixH);
      }
      const x = PAD_LEFT + layer * cellW;
      ctx.strokeStyle = "rgba(133, 239, 255, 0.95)";
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, padTop + 0.5, Math.max(1, cellW - 1), matrixH - 1);
    }

    // primary concept row; near-white reads over any token hue and sits in
    // the 1px gaps so the outline is not swallowed by a bright cell
    if (primary >= 0 && primary < nConcepts) {
      const y = padTop + primary * rowH;
      ctx.strokeStyle = "rgba(232, 240, 255, 0.85)";
      ctx.lineWidth = 1;
      ctx.strokeRect(0.5, y - 0.5, w - 1, Math.max(1, rowH + 1));
    }
  }

  function schedule(): void {
    if (raf) return;
    raf = requestAnimationFrame(() => {
      raf = 0;
      draw();
    });
  }

  function hitTest(event: MouseEvent): { concept: number; layer: number } | null {
    if (!activation || !means || nConcepts === 0 || nLayers === 0) return null;
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left - canvas.clientLeft;
    const y = event.clientY - rect.top - canvas.clientTop;
    const { padTop, matrixW, rowH, cellW } = layout();
    if (x < PAD_LEFT || x > PAD_LEFT + matrixW || y < padTop) return null;
    const layerIndex = Math.floor((x - PAD_LEFT) / cellW);
    const conceptIndex = Math.floor((y - padTop) / rowH);
    if (conceptIndex < 0 || conceptIndex >= nConcepts) return null;
    if (layerIndex < 0 || layerIndex >= nLayers) return null;
    return { concept: conceptIndex, layer: layerIndex };
  }

  canvas.addEventListener("mousemove", (event) => {
    canvas.style.cursor = hitTest(event) ? "pointer" : "crosshair";
  });
  canvas.addEventListener("mouseleave", () => {
    canvas.style.cursor = "crosshair";
  });
  canvas.addEventListener("click", (event) => {
    const hit = hitTest(event);
    if (hit) opts.onPick?.(hit.concept, hit.layer);
  });

  const observer = new ResizeObserver(() => schedule());
  observer.observe(canvas);

  return {
    setActivations(next: ActivationSet | null): void {
      activation = next;
      colorCache = [];
      if (!next) {
        means = null;
        nConcepts = 0;
        nLayers = 0;
        primary = -1;
        maxMean = 1;
      } else {
        means = computeMeans(next);
        nConcepts = next.tokens.length;
        nLayers = next.layers.length;
        if (primary >= nConcepts) primary = -1;
        updateScale();
      }
      schedule();
    },

    setPrimary(concept: number): void {
      const valid =
        activation !== null && concept >= 0 && concept < activation.tokens.length;
      primary = valid ? Math.round(concept) : -1;
      schedule();
    },

    setLayer(next: number): void {
      layer =
        Number.isFinite(next) && next >= 0 && (nLayers === 0 || next < nLayers)
          ? Math.round(next)
          : -1;
      schedule();
    },

    resize(): void {
      draw();
    },
  };
}
