/**
 * Per-head attention contact sheet for one cross-attention layer.
 *
 * Requires the optional heads model (`unet-probed-heads.onnx`) and the
 * `attnHeads` fields in the manifest. The head-averaged app works without it.
 */
import { clamp01, emphasize, heatColor } from "../palette";
import type { ActivationSet } from "../types";
import "./headSheet.css";

export interface HeadSheet {
  open(a: ActivationSet, concept: number, layer: number): void;
  close(): void;
  destroy(): void;
}

const TILE = 160;
const GRID = 64;

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function drawHead(
  canvas: HTMLCanvasElement,
  a: ActivationSet,
  concept: number,
  layer: number,
  head: number,
): void {
  const ctx = canvas.getContext("2d");
  const probe = a.layers[layer];
  if (!ctx || !probe?.attnHeads) return;
  const res = probe.info.res;
  const sites = res * res;
  const heads = probe.info.headCount ?? probe.info.heads;
  if (head < 0 || head >= heads) return;
  const src = probe.attnHeads.subarray(
    (head * a.tokens.length + concept) * sites,
    (head * a.tokens.length + concept + 1) * sites,
  );
  if (src.length !== sites) return;

  const sorted = Float32Array.from(src);
  sorted.sort();
  const p = Math.min(sites - 1, Math.max(0, Math.floor(sites * 0.995)));
  const max = sorted[p] || 1e-9;

  const img = ctx.createImageData(TILE, TILE);
  const data = img.data;
  let i = 0;
  for (let y = 0; y < TILE; y++) {
    const sy = Math.min(res - 1, Math.floor((y * res) / TILE));
    for (let x = 0; x < TILE; x++) {
      const sx = Math.min(res - 1, Math.floor((x * res) / TILE));
      const t = emphasize(clamp01(src[sy * res + sx] / max), 0.72);
      const [r, g, b] = heatColor(t);
      data[i] = Math.round(r * 255);
      data[i + 1] = Math.round(g * 255);
      data[i + 2] = Math.round(b * 255);
      data[i + 3] = 255;
      i += 4;
    }
  }
  ctx.putImageData(img, 0, 0);
}

class HeadSheetImpl implements HeadSheet {
  private readonly modal: HTMLDivElement;
  private readonly card: HTMLDivElement;
  private readonly grid: HTMLDivElement;
  private readonly title: HTMLHeadingElement;
  private readonly meta: HTMLSpanElement;
  private readonly note: HTMLParagraphElement;
  private readonly closeButton: HTMLButtonElement;
  private isOpen = false;
  private destroyed = false;
  private previousOverflow = "";
  private previousFocus: HTMLElement | null = null;

  constructor() {
    this.modal = el("div", "head-sheet-modal");
    this.modal.hidden = true;
    this.modal.setAttribute("role", "dialog");
    this.modal.setAttribute("aria-modal", "true");
    this.card = el("div", "head-sheet-card");

    const head = el("header", "head-sheet-head");
    const wrap = el("div", "head-sheet-title-wrap");
    wrap.append(el("span", "head-sheet-eyebrow", "per-head attention"));
    this.title = el("h2", "head-sheet-title", "HEAD CONTACT SHEET");
    this.meta = el("span", "head-sheet-meta", "");
    wrap.append(this.title, this.meta);
    this.closeButton = el("button", "head-sheet-close");
    this.closeButton.type = "button";
    this.closeButton.setAttribute("aria-label", "Close head contact sheet");
    this.closeButton.textContent = "x";
    head.append(wrap, this.closeButton);

    this.grid = el("div", "head-sheet-grid");
    this.note = el("p", "head-sheet-note", "");
    this.card.append(head, this.note, this.grid);
    this.modal.append(this.card);
    document.body.append(this.modal);

    this.closeButton.addEventListener("click", () => this.close());
    this.modal.addEventListener("click", (event) => {
      if (event.target === this.modal) this.close();
    });
  }

  open(a: ActivationSet, concept: number, layer: number): void {
    if (this.destroyed) return;
    if (!this.isOpen) {
      this.previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      this.previousOverflow = document.body.style.overflow;
      document.body.style.overflow = "hidden";
      document.addEventListener("keydown", this.onKeydown, true);
    }
    this.isOpen = true;
    this.modal.hidden = false;

    const probe = a.layers[layer];
    const token = a.tokens[concept];
    const heads = probe?.info.headCount ?? probe?.info.heads ?? 0;
    this.meta.textContent = probe
      ? `${token?.text ?? "token"} · ${probe.info.label} · ${probe.info.res}² · ${heads} heads`
      : `${token?.text ?? "token"} · no layer`;

    this.grid.replaceChildren();
    if (!probe || !probe.attnHeads || heads <= 0) {
      this.note.hidden = false;
      this.note.textContent =
        "Per-head attention is not loaded. Run the per-head model preparation, reload the model, then reopen this sheet.";
      return;
    }
    this.note.hidden = true;
    for (let h = 0; h < heads; h++) {
      const tile = el("div", "head-sheet-tile");
      const canvas = el("canvas", "head-sheet-canvas");
      canvas.width = TILE;
      canvas.height = TILE;
      drawHead(canvas, a, concept, layer, h);
      const caption = el("span", "head-sheet-caption", `head ${h}`);
      tile.append(canvas, caption);
      this.grid.append(tile);
    }
    this.closeButton.focus();
  }

  close(): void {
    if (!this.isOpen) {
      this.modal.hidden = true;
      return;
    }
    this.isOpen = false;
    this.modal.hidden = true;
    document.removeEventListener("keydown", this.onKeydown, true);
    document.body.style.overflow = this.previousOverflow;
    this.previousFocus?.focus();
    this.previousFocus = null;
  }

  destroy(): void {
    if (this.destroyed) return;
    this.close();
    this.destroyed = true;
    this.modal.remove();
  }

  private readonly onKeydown = (event: KeyboardEvent): void => {
    if (!this.isOpen) return;
    if (event.key === "Escape") {
      event.preventDefault();
      this.close();
    }
  };
}

export function createHeadSheet(): HeadSheet {
  return new HeadSheetImpl();
}
