/** First-run model preparation overlay. */

import type { ConceptToken } from "../types";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T | null;

type RowState = "pending" | "active" | "done" | "error";

const ROW_INDEX: Record<string, number> = {
  text_encoder: 0,
  textEncoder: 0,
  unet: 1,
  vae: 2,
  vaeDecoder: 2,
};

const ROW_LABEL = ["text encoder", "unet + probes", "vae decoder"];

export interface BootCallbacks {
  onLoad: () => void;
  onEnter: () => void;
}

export class BootPanel {
  private rowEls: HTMLElement[] = [];
  private loadBtn: HTMLButtonElement | null;
  private enterBtn: HTMLButtonElement | null;
  private bar: HTMLElement | null;
  private statusEl: HTMLElement | null;
  private done = false;

  constructor(private cb: BootCallbacks) {
    this.rowEls = Array.from(document.querySelectorAll<HTMLElement>(".boot-model"));
    this.loadBtn = $<HTMLButtonElement>("btnBootLoad");
    this.enterBtn = $<HTMLButtonElement>("btnBootClose");
    this.bar = $("bootProgress");
    this.statusEl = $("bootStatus");

    this.loadBtn?.addEventListener("click", () => {
      if (this.loadBtn?.disabled) return;
      this.cb.onLoad();
    });
    this.enterBtn?.addEventListener("click", () => this.hide());
  }

  setRow(model: string, state: RowState, detail?: string): void {
    const idx = ROW_INDEX[model];
    const row = idx == null ? undefined : this.rowEls[idx];
    if (!row) return;
    row.classList.remove("active", "done", "error");
    if (state === "active") row.classList.add("active");
    if (state === "done") row.classList.add("done");
    if (state === "error") row.classList.add("error");
    const st = row.querySelector<HTMLElement>(".bm-state");
    if (st) {
      st.textContent =
        state === "active" ? (detail ?? "loading") : state === "done" ? (detail ?? "cached") : state === "error" ? (detail ?? "failed") : "pending";
    }
  }

  setProgress(fraction: number, text?: string): void {
    const pct = Math.max(0, Math.min(1, fraction)) * 100;
    if (this.bar) this.bar.style.width = `${pct.toFixed(2)}%`;
    if (text && this.statusEl) this.statusEl.textContent = text;
  }

  setStatus(text: string): void {
    if (this.statusEl) this.statusEl.textContent = text;
  }

  setLoading(on: boolean): void {
    if (this.loadBtn) {
      this.loadBtn.disabled = on || this.done;
      this.loadBtn.textContent = on ? "Loading…" : this.done ? "Reload network" : "Load SD-Turbo";
    }
  }

  markReady(modelSizeLabel = "ready"): void {
    this.done = true;
    for (let i = 0; i < 3; i++) this.setRowSpace(i, modelSizeLabel);
    if (this.loadBtn) this.loadBtn.textContent = "Network cached";
    if (this.enterBtn) this.enterBtn.disabled = false;
  }

  private setRowSpace(i: number, label: string) {
    const row = this.rowEls[i];
    if (!row) return;
    row.classList.add("done");
    const st = row.querySelector<HTMLElement>(".bm-state");
    if (st) st.textContent = label;
    const size = row.querySelector<HTMLElement>(".bm-size");
    if (size && this.done) size.textContent = "cached";
  }

  fail(message: string): void {
    this.setLoading(false);
    this.setStatus(message);
  }

  hide(): void {
    if (!this.done) return;
    $("boot")?.classList.add("hidden");
    document.body.classList.add("atlas-live");
    this.cb.onEnter();
  }

  show(): void {
    $("boot")?.classList.remove("hidden");
  }
}

/** Compact concept chips shared by the prompt sidebar and legend. */
export function renderConceptChips(
  container: HTMLElement,
  tokens: ConceptToken[],
  selected: number[],
  primary: number,
  onPick: (index: number, additive: boolean) => void,
  shares?: Float32Array,
): void {
  container.innerHTML = "";
  if (!tokens.length) {
    const p = document.createElement("p");
    p.className = "empty-note";
    p.textContent = "Prompt tokens appear here after a render. Each color is a concept channel through the network.";
    container.appendChild(p);
    return;
  }
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    const share = shares?.[i];
    const hasShare = typeof share === "number" && Number.isFinite(share);
    const chip = document.createElement("button");
    chip.className = "token-chip" + (i === primary ? " active" : "") + (selected.includes(i) ? " sel" : "");
    chip.style.setProperty("--tok", t.color);
    chip.title = hasShare
      ? `${t.text} · ${share.toFixed(2)}% of prompt attention · token #${t.index} · id ${t.id}`
      : `token #${t.index} · id ${t.id}`;
    const dot = document.createElement("i");
    const label = document.createElement("span");
    label.textContent = t.text;
    const w = document.createElement("span");
    w.className = "w";
    w.textContent = String(i).padStart(2, "0");
    chip.append(dot, label, w);
    if (hasShare) {
      const pct = document.createElement("span");
      pct.className = "pct";
      pct.textContent = `${share.toFixed(1)}%`;
      chip.append(pct);
    }
    chip.addEventListener("click", (e) => onPick(i, e.shiftKey || e.metaKey || e.ctrlKey));
    container.appendChild(chip);
  }
}

export { ROW_LABEL };
