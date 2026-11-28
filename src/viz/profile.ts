/**
 * Compact per-layer attention profile.
 *
 * A 16-bar canvas strip: muted original series and a cyan edited series when a
 * steered activation set exists. Both series share one y scale so the A/B
 * comparison is honest; values are raw spatial means of the selected concept.
 */

import type { ActivationSet } from "../types";

export interface LayerProfileView {
  setActivations(original: ActivationSet | null, edited: ActivationSet | null, concept: number): void;
  resize(): void;
}

/** Raw mean attention of one concept over each layer's spatial sites. */
export function layerMeans(a: ActivationSet, concept: number): Float32Array {
  const out = new Float32Array(a.layers.length);
  if (!Number.isFinite(concept) || concept < 0) return out;
  const c = Math.round(concept);
  for (let i = 0; i < a.layers.length; i++) {
    const probe = a.layers[i];
    if (!probe) continue;
    const { res } = probe.info;
    const n = res * res;
    if (!(n > 0)) continue;
    const off = c * n;
    if (off + n > probe.attn.length) continue;
    let sum = 0;
    for (let p = 0; p < n; p++) sum += probe.attn[off + p];
    out[i] = sum / n;
  }
  return out;
}

const ORIGINAL_FILL = "rgba(132, 148, 178, 0.52)";
const ORIGINAL_SOLO = "rgba(146, 163, 194, 0.78)";
const EDITED_FILL = "#6ee7ff";
const EDITED_GLOW = "rgba(110, 231, 255, 0.42)";
const MUTED = "rgba(130, 146, 176, 0.9)";
const DIM = "rgba(88, 101, 129, 0.9)";
const GRID_LINE = "rgba(38, 51, 80, 0.44)";
const BASE_LINE = "rgba(38, 51, 80, 0.9)";
const MONO = 'ui-monospace, "SFMono-Regular", "Cascadia Code", "JetBrains Mono", Menlo, Consolas, monospace';

export function createLayerProfile(canvas: HTMLCanvasElement): LayerProfileView {
  const ctx = canvas.getContext("2d");

  let original: ActivationSet | null = null;
  let edited: ActivationSet | null = null;
  let concept = -1;
  let raf = 0;
  let lastCssW = 360;
  let lastCssH = 90;

  function schedule(): void {
    if (raf || !ctx) return;
    raf = window.requestAnimationFrame(() => {
      raf = 0;
      draw();
    });
  }

  function bar(
    x: number,
    width: number,
    height: number,
    baseY: number,
    fill: string,
    glow: boolean,
  ): void {
    if (!ctx || height <= 0) return;
    ctx.save();
    if (glow) {
      ctx.shadowColor = EDITED_GLOW;
      ctx.shadowBlur = 7;
    }
    ctx.fillStyle = fill;
    ctx.fillRect(x, baseY - height, width, height);
    ctx.restore();
  }

  function draw(): void {
    if (!ctx) return;

    let cssW = canvas.clientWidth;
    let cssH = canvas.clientHeight;
    if (!(cssW > 0)) cssW = lastCssW;
    if (!(cssH > 0)) cssH = lastCssH;
    lastCssW = cssW;
    lastCssH = cssH;

    const dpr = Math.min(3, Math.max(1, window.devicePixelRatio || 1));
    const pxW = Math.max(1, Math.round(cssW * dpr));
    const pxH = Math.max(1, Math.round(cssH * dpr));
    if (canvas.width !== pxW || canvas.height !== pxH) {
      canvas.width = pxW;
      canvas.height = pxH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    if (!Number.isFinite(concept) || concept < 0) return;

    const count = Math.max(original?.layers.length ?? 0, edited?.layers.length ?? 0);
    if (!count) return;

    const orig = original ? layerMeans(original, concept) : null;
    const edit = edited ? layerMeans(edited, concept) : null;
    let max = 0;
    if (orig) for (let i = 0; i < orig.length; i++) max = Math.max(max, orig[i]);
    if (edit) for (let i = 0; i < edit.length; i++) max = Math.max(max, edit[i]);
    if (!(max > 1e-9)) max = 1;

    const hasEdited = Boolean(edited);
    const padX = 3;
    const padTop = hasEdited ? 13 : 8;
    const padBottom = 13;
    const chartW = Math.max(1, cssW - padX * 2);
    const chartH = Math.max(1, cssH - padTop - padBottom);
    const baseY = padTop + chartH;
    const slot = chartW / count;
    const labelSize = Math.max(5.5, Math.min(7.5, slot * 0.34));

    /* legend (canvas only) */
    if (hasEdited) {
      ctx.font = `500 6px ${MONO}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      let x = padX;
      ctx.fillStyle = ORIGINAL_FILL;
      ctx.fillRect(x, 2.5, 4, 4);
      ctx.fillStyle = MUTED;
      ctx.fillText("original", x + 6, 4.7);
      x += 6 + ctx.measureText("original").width + 8;
      ctx.fillStyle = EDITED_FILL;
      ctx.fillRect(x, 2.5, 4, 4);
      ctx.fillStyle = MUTED;
      ctx.fillText("edited", x + 6, 4.7);
    }

    /* horizontal guides */
    ctx.strokeStyle = GRID_LINE;
    ctx.lineWidth = 1;
    for (let g = 1; g <= 3; g++) {
      const y = Math.round(baseY - (chartH * g) / 4) + 0.5;
      ctx.beginPath();
      ctx.moveTo(padX, y);
      ctx.lineTo(padX + chartW, y);
      ctx.stroke();
    }
    const baseline = Math.round(baseY) + 0.5;
    ctx.strokeStyle = BASE_LINE;
    ctx.beginPath();
    ctx.moveTo(padX, baseline);
    ctx.lineTo(padX + chartW, baseline);
    ctx.stroke();

    /* bars */
    for (let i = 0; i < count; i++) {
      const x = padX + i * slot;
      const vO = orig && i < orig.length ? Math.min(1, Math.max(0, orig[i] / max)) : 0;
      const vE = edit && i < edit.length ? Math.min(1, Math.max(0, edit[i] / max)) : 0;

      if (hasEdited) {
        const inner = Math.max(2, slot - 2);
        const w = Math.max(1, (inner - 1) / 2);
        const x1 = x + (slot - (w * 2 + 1)) / 2;
        bar(x1, w, vO > 0 ? Math.max(1, vO * chartH) : 0, baseY, ORIGINAL_FILL, false);
        bar(x1 + w + 1, w, vE > 0 ? Math.max(1, vE * chartH) : 0, baseY, EDITED_FILL, true);
      } else {
        const w = Math.max(1, slot * 0.62);
        bar(x + (slot - w) / 2, w, vO > 0 ? Math.max(1, vO * chartH) : 0, baseY, ORIGINAL_SOLO, false);
      }
    }

    /* layer labels, drawn on the canvas */
    const labels = original?.layers ?? edited?.layers ?? [];
    ctx.font = `500 ${labelSize.toFixed(1)}px ${MONO}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillStyle = MUTED;
    for (let i = 0; i < count; i++) {
      const label = labels[i]?.info.label ?? String(i);
      ctx.fillStyle = i < labels.length ? MUTED : DIM;
      ctx.fillText(label, padX + i * slot + slot / 2, baseY + 3, Math.max(4, slot - 1));
    }
  }

  return {
    setActivations(nextOriginal: ActivationSet | null, nextEdited: ActivationSet | null, nextConcept: number): void {
      original = nextOriginal;
      edited = nextEdited;
      concept = Number.isFinite(nextConcept) ? Math.round(nextConcept) : -1;
      schedule();
    },

    resize(): void {
      if (raf) {
        window.cancelAnimationFrame(raf);
        raf = 0;
      }
      draw();
    },
  };
}
