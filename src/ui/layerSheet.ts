/**
 * Layer contact sheet modal.
 *
 * A 4x4 grid of every cross-attention layer for the selected prompt token.
 * Tiles are rendered from the same normalized concept map as the image
 * overlay, so the sheet is a spatial A/B browse across depth.
 */

import { clamp01, heatColor, tokenColor } from "../palette";
import type { ActivationSet } from "../types";
import { buildConceptMap } from "../viz/overlay";
import "./layerSheet.css";

export interface LayerSheet {
  open(a: ActivationSet, concept: number, layer: number, onPick: (layer: number) => void): void;
  close(): void;
  destroy(): void;
}

const TILE = 192;
const GRID = 64;
const MAX_LAYERS = 16;

interface Cell {
  button: HTMLButtonElement;
  canvas: HTMLCanvasElement;
  caption: HTMLSpanElement;
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function drawTile(canvas: HTMLCanvasElement, a: ActivationSet, concept: number, layer: number): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const map = buildConceptMap(a, concept, layer);
  const img = ctx.createImageData(TILE, TILE);
  const data = img.data;
  let i = 0;
  for (let y = 0; y < TILE; y++) {
    const sy = Math.min(GRID - 1, Math.floor((y * GRID) / TILE));
    const row = sy * GRID;
    for (let x = 0; x < TILE; x++) {
      const sx = Math.min(GRID - 1, Math.floor((x * GRID) / TILE));
      const [r, g, b] = heatColor(clamp01(map[row + sx]));
      data[i] = Math.round(r * 255);
      data[i + 1] = Math.round(g * 255);
      data[i + 2] = Math.round(b * 255);
      data[i + 3] = 255;
      i += 4;
    }
  }
  ctx.putImageData(img, 0, 0);
}

class LayerSheetImpl implements LayerSheet {
  private readonly modal: HTMLDivElement;
  private readonly card: HTMLDivElement;
  private readonly grid: HTMLDivElement;
  private readonly tokenDot: HTMLSpanElement;
  private readonly tokenName: HTMLSpanElement;
  private readonly layerCount: HTMLSpanElement;
  private readonly empty: HTMLParagraphElement;
  private readonly closeButton: HTMLButtonElement;

  private cells: Cell[] = [];
  private activation: ActivationSet | null = null;
  private concept = -1;
  private selected = -1;
  private onPick: ((layer: number) => void) | null = null;
  private isOpen = false;
  private destroyed = false;
  private previousFocus: HTMLElement | null = null;
  private previousOverflow = "";
  private focusRaf = 0;

  constructor() {
    const uid = `layer-sheet-${Math.random().toString(36).slice(2, 8)}`;

    this.modal = el("div", "layer-sheet-modal");
    this.modal.hidden = true;
    this.modal.setAttribute("role", "dialog");
    this.modal.setAttribute("aria-modal", "true");
    this.modal.setAttribute("aria-labelledby", `${uid}-title`);

    this.card = el("div", "layer-sheet-card");

    const head = el("header", "layer-sheet-head");
    const titleWrap = el("div", "layer-sheet-title-wrap");
    titleWrap.append(el("span", "layer-sheet-eyebrow", "cross-attention · spatial"));

    const title = el("h2", "layer-sheet-title", "LAYER CONTACT SHEET");
    title.id = `${uid}-title`;
    titleWrap.append(title);

    const meta = el("div", "layer-sheet-meta");
    this.tokenDot = el("span", "layer-sheet-dot");
    this.tokenDot.setAttribute("aria-hidden", "true");
    this.tokenName = el("span", "layer-sheet-token", "concept");
    this.layerCount = el("span", "layer-sheet-count", "all 16 layers");
    meta.append(this.tokenDot, this.tokenName, el("span", "layer-sheet-sep", "·"), this.layerCount);
    titleWrap.append(meta);

    this.closeButton = el("button", "layer-sheet-close");
    this.closeButton.type = "button";
    this.closeButton.setAttribute("aria-label", "Close layer contact sheet");
    this.closeButton.append(el("span", "", "×"));
    head.append(titleWrap, this.closeButton);

    this.grid = el("div", "layer-sheet-grid");
    this.grid.setAttribute("role", "group");
    this.grid.setAttribute("aria-label", "Cross-attention layers");

    this.empty = el("p", "layer-sheet-empty", "No layers available.");
    this.empty.hidden = true;

    const foot = el("footer", "layer-sheet-foot");
    foot.append(
      el("span", "layer-sheet-hint", "hover to preview · click to pin"),
      el("span", "layer-sheet-esc", "esc to close"),
    );

    this.card.append(head, this.grid, this.empty, foot);
    this.modal.append(this.card);
    document.body.append(this.modal);

    this.closeButton.addEventListener("click", () => this.close());
    this.modal.addEventListener("click", (event) => {
      if (event.target === this.modal) this.close();
    });
  }

  open(a: ActivationSet, concept: number, layer: number, onPick: (layer: number) => void): void {
    if (this.destroyed) return;

    this.activation = a;
    this.concept = Number.isFinite(concept) ? Math.round(concept) : -1;
    this.onPick = onPick;
    const count = Math.min(MAX_LAYERS, a.layers.length);
    this.selected =
      Number.isFinite(layer) && layer >= 0 && layer < count ? Math.round(layer) : -1;

    if (!this.isOpen) {
      this.isOpen = true;
      this.previousFocus =
        document.activeElement instanceof HTMLElement ? document.activeElement : null;
      this.previousOverflow = document.body.style.overflow;
      document.body.style.overflow = "hidden";
      document.addEventListener("keydown", this.onKeydown, true);
    }

    this.renderHeader();
    this.buildTiles();
    this.applySelected();
    this.modal.hidden = false;
    this.scheduleFocus();
  }

  close(): void {
    if (this.focusRaf) {
      window.cancelAnimationFrame(this.focusRaf);
      this.focusRaf = 0;
    }
    if (!this.isOpen) {
      this.modal.hidden = true;
      return;
    }
    this.isOpen = false;
    this.modal.hidden = true;
    document.removeEventListener("keydown", this.onKeydown, true);
    document.body.style.overflow = this.previousOverflow;
    this.previousOverflow = "";
    this.clearTiles();
    this.activation = null;
    this.concept = -1;
    this.selected = -1;
    this.onPick = null;

    const previous = this.previousFocus;
    this.previousFocus = null;
    if (previous && document.contains(previous)) previous.focus();
  }

  destroy(): void {
    if (this.destroyed) return;
    this.close();
    this.destroyed = true;
    this.modal.remove();
  }

  private renderHeader(): void {
    const a = this.activation;
    const token = a && this.concept >= 0 ? a.tokens[this.concept] : undefined;
    const count = a ? Math.min(MAX_LAYERS, a.layers.length) : 0;
    this.tokenName.textContent = token?.text ?? "no concept";
    this.tokenDot.style.background = token?.color ?? tokenColor(Math.max(0, this.concept));
    this.tokenDot.style.boxShadow = `0 0 9px ${token?.color ?? tokenColor(Math.max(0, this.concept))}`;
    this.layerCount.textContent = count === MAX_LAYERS ? "all 16 layers" : `all ${count} layers`;
    this.empty.hidden = count > 0;
  }

  private buildTiles(): void {
    this.clearTiles();
    const a = this.activation;
    if (!a) return;
    const count = Math.min(MAX_LAYERS, a.layers.length);

    for (let i = 0; i < count; i++) {
      const info = a.layers[i].info;
      const button = el("button", "layer-sheet-cell");
      button.type = "button";
      button.dataset.layer = String(i);
      button.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-label", `${info.label}, ${info.res} by ${info.res}, layer ${i + 1} of ${count}`);

      const canvas = el("canvas", "layer-sheet-canvas");
      canvas.width = TILE;
      canvas.height = TILE;
      canvas.setAttribute("aria-hidden", "true");

      const caption = el("span", "layer-sheet-caption");
      caption.textContent = `${info.label} · ${info.res}²`;

      button.append(canvas, caption);
      button.addEventListener("pointerenter", () => this.preview(i));
      button.addEventListener("click", () => this.select(i, "always"));

      this.grid.append(button);
      this.cells.push({ button, canvas, caption });
      drawTile(canvas, a, this.concept, i);
    }
  }

  private clearTiles(): void {
    this.grid.replaceChildren();
    this.cells = [];
  }

  private preview(index: number): void {
    if (index < 0 || index >= this.cells.length) return;
    this.selected = index;
    this.applySelected();
  }

  private select(index: number, notify: "changed" | "always"): void {
    if (index < 0 || index >= this.cells.length) return;
    const changed = this.selected !== index;
    this.selected = index;
    this.applySelected();
    if (notify === "always" || changed) this.onPick?.(index);
  }

  private applySelected(): void {
    for (let i = 0; i < this.cells.length; i++) {
      const cell = this.cells[i];
      const on = i === this.selected;
      cell.button.classList.toggle("selected", on);
      cell.button.setAttribute("aria-pressed", on ? "true" : "false");
    }
  }

  private scheduleFocus(): void {
    if (this.focusRaf) return;
    this.focusRaf = window.requestAnimationFrame(() => {
      this.focusRaf = 0;
      if (!this.isOpen) return;
      const cell = this.selected >= 0 ? this.cells[this.selected] : undefined;
      (cell?.button ?? this.closeButton).focus();
    });
  }

  private readonly onKeydown = (event: KeyboardEvent): void => {
    if (!this.isOpen) return;
    if (event.key === "Escape") {
      event.preventDefault();
      this.close();
      return;
    }
    if (event.key !== "Tab") return;

    const focusables = Array.from(
      this.card.querySelectorAll<HTMLElement>("button:not([disabled])"),
    ).filter((element) => !element.hidden && (element.offsetWidth > 0 || element.offsetHeight > 0));
    if (focusables.length === 0) {
      event.preventDefault();
      this.closeButton.focus();
      return;
    }
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    const active = document.activeElement;
    if (event.shiftKey) {
      if (active === first || !this.modal.contains(active)) {
        event.preventDefault();
        last.focus();
      }
    } else if (active === last || !this.modal.contains(active)) {
      event.preventDefault();
      first.focus();
    }
  };
}

export function createLayerSheet(): LayerSheet {
  return new LayerSheetImpl();
}
