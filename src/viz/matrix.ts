/**
 * Attention matrices over prompt concepts.
 *
 * `layers` mode (default): rows are prompt concepts, columns are the 16
 * cross-attention layers. Cell alpha is the concept's mean normalized
 * attention in that layer, mapped through a global percentile. A 3px
 * token-color bar runs down each row, the primary row is outlined, and the
 * focused layer column is marked.
 *
 * `coactivation` mode: rows and columns are prompt concepts. Each concept's
 * normalized spatial attention map is resampled to 64x64 per layer, averaged
 * across layers, and compared with every other concept by cosine similarity.
 * The diagonal is 1. Color is a sequential cyan/violet ramp stretched between
 * the 5th and 95th percentile of the off-diagonal pairs. Clicking a cell picks
 * the row token with layer -1 (i.e. "all layers").
 */

import type { ActivationSet, MatrixMode } from "../types";
import { emphasize, hexToRgb, normalizeSlice, tokenColor } from "../palette";

export interface MatrixViewOptions {
  /**
   * Cell click. Layer mode passes the probed layer; co-activation mode passes
   * -1 ("all layers") because a cell aggregates every layer.
   */
  onPick?: (concept: number, layer: number) => void;
}

export interface MatrixView {
  setActivations(a: ActivationSet | null): void;
  setPrimary(concept: number): void;
  setLayer(layer: number): void;
  /** Switch between the token x layer and token x token renderings. */
  setMode(mode: MatrixMode): void;
  resize(): void;
}

const BAR_W = 3;
const PAD_LEFT = BAR_W + 2;
const BG = "#05080f";
const COACT_GRID = 64;
const LABEL_FONT =
  '500 6.5px ui-monospace, "SFMono-Regular", "Cascadia Code", Menlo, Consolas, monospace';

/** Sequential ramp for cosine similarity: near-black -> violet -> cyan -> white. */
const COACT_STOPS: Array<[number, [number, number, number]]> = [
  [0.0, [0.02, 0.035, 0.08]],
  [0.28, [0.16, 0.11, 0.34]],
  [0.52, [0.36, 0.27, 0.7]],
  [0.72, [0.42, 0.57, 0.95]],
  [0.88, [0.43, 0.88, 1.0]],
  [1.0, [0.88, 0.97, 1.0]],
];

function coactColor(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t));
  let a = COACT_STOPS[0];
  let b = COACT_STOPS[COACT_STOPS.length - 1];
  for (let i = 1; i < COACT_STOPS.length; i++) {
    if (x <= COACT_STOPS[i][0]) {
      a = COACT_STOPS[i - 1];
      b = COACT_STOPS[i];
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

export function createMatrixView(
  canvas: HTMLCanvasElement,
  opts: MatrixViewOptions = {},
): MatrixView {
  const ctx = canvas.getContext("2d");

  let activation: ActivationSet | null = null;
  let primary = -1;
  let layer = -1;
  let mode: MatrixMode = "layers";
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

  // Token x token cosine matrix, computed lazily and cached per activation.
  let coactivation: Float32Array | null = null;
  let coactN = 0;
  let coactLo = 0;
  let coactHi = 1;
  let coactHover = -1;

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

  /* ── token x token co-activation ─────────────────────────────────────── */

  /**
   * Build one averaged 64x64 map per concept.
   *
   * Every layer slice is normalized by its own p99.5 (so resolutions mix
   * evenly), nearest-neighbour resampled to 64x64, accumulated, then divided
   * by the number of contributing layers. We deliberately skip the extra
   * per-map max/contrast stretch used by the image overlay: cosine similarity
   * is only meaningful on the normalized maps themselves, not on stretched
   * copies.
   */
  function buildCoactivationMaps(a: ActivationSet): Float32Array | null {
    const concepts = a.tokens.length;
    if (concepts === 0) return null;
    const maps = new Float32Array(concepts * COACT_GRID * COACT_GRID);
    let usedLayers = 0;

    for (const probe of a.layers) {
      if (!probe) continue;
      const res = probe.info.res;
      const sites = res * res;
      if (!Number.isFinite(res) || sites <= 0) continue;
      // Only use layers that can supply every concept slice.
      if (probe.attn.length < concepts * sites) continue;

      for (let c = 0; c < concepts; c++) {
        const { data } = normalizeSlice(probe.attn, c * sites, sites, 0.995);
        const mapOffset = c * COACT_GRID * COACT_GRID;
        for (let y = 0; y < COACT_GRID; y++) {
          const sy = Math.min(res - 1, Math.floor((y * res) / COACT_GRID));
          for (let x = 0; x < COACT_GRID; x++) {
            const sx = Math.min(res - 1, Math.floor((x * res) / COACT_GRID));
            maps[mapOffset + y * COACT_GRID + x] += data[sy * res + sx];
          }
        }
      }
      usedLayers++;
    }

    if (usedLayers === 0) return null;
    if (usedLayers > 1) {
      const inv = 1 / usedLayers;
      for (let i = 0; i < maps.length; i++) maps[i] *= inv;
    }
    return maps;
  }

  /** Pairwise cosine similarity over the averaged maps. */
  function buildCoactivation(a: ActivationSet): boolean {
    const n = a.tokens.length;
    const maps = buildCoactivationMaps(a);
    if (!maps) {
      coactivation = null;
      coactN = 0;
      return false;
    }

    const size = COACT_GRID * COACT_GRID;
    const norms = new Float64Array(n);
    for (let c = 0; c < n; c++) {
      const offset = c * size;
      let sum = 0;
      for (let i = 0; i < size; i++) {
        const value = maps[offset + i];
        sum += value * value;
      }
      norms[c] = Math.sqrt(sum);
    }

    const out = new Float32Array(n * n);
    for (let row = 0; row < n; row++) {
      for (let col = row; col < n; col++) {
        if (row === col) {
          out[row * n + col] = 1;
          continue;
        }
        const denom = norms[row] * norms[col];
        let similarity = 0;
        if (denom > 1e-12) {
          const rowOffset = row * size;
          const colOffset = col * size;
          let dot = 0;
          for (let i = 0; i < size; i++) dot += maps[rowOffset + i] * maps[colOffset + i];
          similarity = dot / denom;
        }
        if (!Number.isFinite(similarity)) similarity = 0;
        similarity = Math.max(-1, Math.min(1, similarity));
        out[row * n + col] = similarity;
        out[col * n + row] = similarity;
      }
    }

    // Stretch the display ramp over the off-diagonal distribution; raw cosine
    // values tend to sit in a narrow high band because maps share a baseline.
    const offDiagonal = new Float32Array(Math.max(0, n * (n - 1)));
    let at = 0;
    for (let row = 0; row < n; row++) {
      for (let col = 0; col < n; col++) {
        if (col !== row) offDiagonal[at++] = out[row * n + col];
      }
    }
    let lo = 0;
    let hi = 1;
    if (offDiagonal.length > 0) {
      offDiagonal.sort();
      const lowIndex = Math.floor((offDiagonal.length - 1) * 0.05);
      const highIndex = Math.floor((offDiagonal.length - 1) * 0.95);
      lo = offDiagonal[lowIndex];
      hi = offDiagonal[highIndex];
    }

    coactivation = out;
    coactN = n;
    coactLo = lo;
    coactHi = hi;
    return true;
  }

  interface CoLayout {
    showRowLabels: boolean;
    showColLabels: boolean;
    labelW: number;
    labelH: number;
    barsY: number;
    gridX: number;
    gridY: number;
    cellW: number;
    cellH: number;
    matrixW: number;
    matrixH: number;
  }

  function coLayout(): CoLayout {
    const n = Math.max(1, nConcepts);
    // The app grows the canvas to 200px in co-activation mode. Use the extra
    // height for row labels first; column labels only appear when the columns
    // are wide enough for a readable token name.
    const estimatedRowH = (cssH - (1 + BAR_W + 1) - 1) / n;
    const showRowLabels = cssW >= 300 && estimatedRowH >= 8.5;
    const labelW = showRowLabels ? 44 : 0;
    const estimatedCellW = (cssW - PAD_LEFT - labelW - 1) / n;
    const showColLabels = showRowLabels && estimatedCellW >= 19;
    const labelH = showColLabels ? 9 : 0;
    const gridX = PAD_LEFT + labelW;
    const barsY = 1 + labelH;
    const gridY = barsY + BAR_W + 1;
    const availableW = Math.max(1, cssW - gridX - 1);
    const availableH = Math.max(1, cssH - gridY - 1);
    const cellW = availableW / n;
    const cellH = availableH / n;
    return {
      showRowLabels,
      showColLabels,
      labelW,
      labelH,
      barsY,
      gridX,
      gridY,
      cellW,
      cellH,
      matrixW: cellW * n,
      matrixH: cellH * n,
    };
  }

  function fitLabel(text: string, maxWidth: number): string {
    if (!ctx || maxWidth <= 2) return "";
    ctx.font = LABEL_FONT;
    if (ctx.measureText(text).width <= maxWidth) return text;
    let shortened = text;
    while (shortened.length > 0 && ctx.measureText(`${shortened}…`).width > maxWidth) {
      shortened = shortened.slice(0, -1);
    }
    return shortened.length > 0 ? `${shortened}…` : "";
  }

  function updateHoverTitle(hit: { row: number; col: number } | null): void {
    if (!activation || !coactivation || !hit) {
      canvas.removeAttribute("title");
      return;
    }
    const rowToken = activation.tokens[hit.row]?.text ?? `concept ${hit.row}`;
    const colToken = activation.tokens[hit.col]?.text ?? `concept ${hit.col}`;
    const similarity = coactivation[hit.row * nConcepts + hit.col] ?? 0;
    canvas.title = `${rowToken} × ${colToken} · cosine ${similarity.toFixed(2)}`;
  }

  /* ── shared layout / drawing ──────────────────────────────────────────── */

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
    if (mode === "coactivation" && nConcepts > 0) {
      const n = nConcepts;
      const gridY = 5;
      const cw = (w - PAD_LEFT - 1) / n;
      const ch = Math.max(1, (h - gridY - 1) / n);
      ctx.fillStyle = "rgba(38, 51, 80, 0.14)";
      for (let row = 0; row < n; row++) {
        for (let col = 0; col < n; col++) {
          ctx.fillRect(
            PAD_LEFT + col * cw + 0.5,
            gridY + row * ch + 0.5,
            Math.max(0.5, cw - 1),
            Math.max(0.5, ch - 1),
          );
        }
      }
      return;
    }
    const cols = 16;
    const cw = (w - PAD_LEFT - 1) / cols;
    ctx.fillStyle = "rgba(38, 51, 80, 0.16)";
    for (let i = 0; i < cols; i++) {
      ctx.fillRect(PAD_LEFT + i * cw + 0.5, 1, Math.max(0.5, cw - 1), h - 2);
    }
  }

  function drawLayerMatrix(w: number): void {
    if (!ctx || !activation || !means) return;
    const { showLabels, padTop, matrixW, matrixH, rowH, cellW } = layout();

    // label strip is part of the canvas; cells stay untouched below it
    if (showLabels) {
      ctx.font = LABEL_FONT;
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

  function drawCoactivation(w: number, h: number): void {
    if (!ctx || !activation) return;
    if (!coactivation || coactN !== nConcepts) {
      if (!buildCoactivation(activation)) {
        drawEmpty(w, h);
        return;
      }
    }
    if (!coactivation) return;

    const n = nConcepts;
    const {
      showRowLabels,
      showColLabels,
      labelW,
      labelH,
      barsY,
      gridX,
      gridY,
      cellW,
      cellH,
      matrixW,
      matrixH,
    } = coLayout();

    ctx.textBaseline = "middle";
    if (showColLabels) {
      ctx.font = LABEL_FONT;
      ctx.textAlign = "center";
      for (let col = 0; col < n; col++) {
        const label = fitLabel(
          activation.tokens[col]?.text ?? `#${col}`,
          Math.max(2, cellW - 2),
        );
        ctx.fillStyle =
          primary === col ? "rgba(232, 240, 255, 0.92)" : "rgba(108, 124, 153, 0.78)";
        ctx.fillText(label, gridX + col * cellW + cellW / 2, 1 + labelH / 2);
      }
    }
    if (showRowLabels) {
      ctx.font = LABEL_FONT;
      ctx.textAlign = "right";
      // labelW is 44px here; leave the token bar at x=0 untouched.
      const maxLabelW = Math.max(2, labelW - 4);
      for (let row = 0; row < n; row++) {
        const label = fitLabel(
          activation.tokens[row]?.text ?? `#${row}`,
          maxLabelW,
        );
        ctx.fillStyle =
          primary === row ? "rgba(232, 240, 255, 0.92)" : "rgba(108, 124, 153, 0.78)";
        ctx.fillText(label, gridX - 4, gridY + row * cellH + cellH / 2);
      }
    }

    // column token bars
    for (let col = 0; col < n; col++) {
      const [r, g, b] = colorFor(col);
      ctx.fillStyle = rgba([r, g, b], 0.9);
      ctx.fillRect(
        gridX + col * cellW + 0.5,
        barsY,
        Math.max(0.5, cellW - 1),
        BAR_W,
      );
    }

    // row token bars
    for (let row = 0; row < n; row++) {
      const [r, g, b] = colorFor(row);
      ctx.fillStyle = rgba([r, g, b], 0.9);
      ctx.fillRect(0, gridY + row * cellH + 0.5, BAR_W, Math.max(1, cellH - 1));
    }

    // cells
    const span = coactHi - coactLo;
    for (let row = 0; row < n; row++) {
      const y = gridY + row * cellH;
      for (let col = 0; col < n; col++) {
        const value = coactivation[row * n + col];
        let t = 0.55;
        if (span > 1e-6) t = (value - coactLo) / span;
        else if (row === col) t = 1;
        t = Math.min(1, Math.max(0, t));
        const [r, g, b] = coactColor(t);
        const alpha = 0.35 + 0.65 * t;
        ctx.fillStyle = rgba([r, g, b], Number(alpha.toFixed(3)));
        ctx.fillRect(
          gridX + col * cellW + 0.5,
          y + 0.5,
          Math.max(0.5, cellW - 1),
          Math.max(0.5, cellH - 1),
        );
      }
    }

    // thin frame so the dense grid reads as a matrix block
    ctx.strokeStyle = "rgba(38, 51, 80, 0.7)";
    ctx.lineWidth = 1;
    ctx.strokeRect(gridX - 0.5, gridY - 0.5, matrixW + 1, matrixH + 1);

    // primary row and column crosshair
    if (primary >= 0 && primary < n) {
      const rowY = gridY + primary * cellH;
      ctx.strokeStyle = "rgba(232, 240, 255, 0.88)";
      ctx.lineWidth = 1;
      ctx.strokeRect(gridX + 0.5, rowY + 0.5, Math.max(1, matrixW - 1), Math.max(1, cellH - 1));

      const colX = gridX + primary * cellW;
      ctx.strokeStyle = "rgba(133, 239, 255, 0.82)";
      ctx.strokeRect(colX + 0.5, gridY + 0.5, Math.max(1, cellW - 1), Math.max(1, matrixH - 1));
    }

    // hovered cell
    if (coactHover >= 0 && coactHover < n * n) {
      const row = Math.floor(coactHover / n);
      const col = coactHover % n;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.7)";
      ctx.lineWidth = 1;
      ctx.strokeRect(
        gridX + col * cellW + 0.5,
        gridY + row * cellH + 0.5,
        Math.max(1, cellW - 1),
        Math.max(1, cellH - 1),
      );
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

    if (!activation || nConcepts === 0) {
      drawEmpty(w, h);
      return;
    }

    if (mode === "coactivation") {
      drawCoactivation(w, h);
      return;
    }

    if (!means || nLayers === 0) {
      drawEmpty(w, h);
      return;
    }
    drawLayerMatrix(w);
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

  function coactivationHit(event: MouseEvent): { row: number; col: number } | null {
    if (!activation || !coactivation || nConcepts === 0) return null;
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left - canvas.clientLeft;
    const y = event.clientY - rect.top - canvas.clientTop;
    const { gridX, gridY, cellW, cellH, matrixW, matrixH } = coLayout();
    if (x < gridX || y < gridY || x >= gridX + matrixW || y >= gridY + matrixH) {
      return null;
    }
    const col = Math.min(nConcepts - 1, Math.max(0, Math.floor((x - gridX) / cellW)));
    const row = Math.min(nConcepts - 1, Math.max(0, Math.floor((y - gridY) / cellH)));
    return { row, col };
  }

  canvas.addEventListener("mousemove", (event) => {
    if (mode === "coactivation") {
      const hit = coactivationHit(event);
      canvas.style.cursor = hit ? "pointer" : "crosshair";
      const index = hit ? hit.row * nConcepts + hit.col : -1;
      if (index !== coactHover) {
        coactHover = index;
        updateHoverTitle(hit);
        schedule();
      }
      return;
    }
    canvas.style.cursor = hitTest(event) ? "pointer" : "crosshair";
  });
  canvas.addEventListener("mouseleave", () => {
    canvas.style.cursor = "crosshair";
    canvas.removeAttribute("title");
    if (coactHover !== -1) {
      coactHover = -1;
      schedule();
    }
  });
  canvas.addEventListener("click", (event) => {
    if (mode === "coactivation") {
      const hit = coactivationHit(event);
      if (!hit) return;
      // Co-activation cells only identify the row token; there is no single
      // layer behind the aggregate. Consumers that require a real layer get
      // -1 ("all layers"), and a throwing callback must not break rendering.
      try {
        opts.onPick?.(hit.row, -1);
      } catch (error) {
        console.warn("[matrix] onPick failed in coactivation mode", error);
      }
      return;
    }
    const hit = hitTest(event);
    if (hit) opts.onPick?.(hit.concept, hit.layer);
  });

  const observer = new ResizeObserver(() => schedule());
  observer.observe(canvas);

  return {
    setActivations(next: ActivationSet | null): void {
      activation = next;
      colorCache = [];
      coactivation = null;
      coactN = 0;
      coactHover = -1;
      canvas.removeAttribute("title");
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

    setMode(next: MatrixMode): void {
      const normalized: MatrixMode = next === "coactivation" ? "coactivation" : "layers";
      if (mode === normalized) return;
      mode = normalized;
      coactHover = -1;
      canvas.removeAttribute("title");
      schedule();
    },

    resize(): void {
      draw();
    },
  };
}
