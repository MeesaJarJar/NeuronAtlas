/**
 * Standalone dev harness for the paint mask controller.
 * Open http://127.0.0.1:5173/dev/paint.html.
 */

import "../styles.css";
import { makeMockActivations } from "./mock";
import { createPaintLayer } from "../viz/paint";
import type { PaintLayer } from "../viz/paint";
import { TOKEN_COLORS } from "../palette";

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Harness markup is missing #${id}`);
  return el as T;
}

interface MaskStats {
  cells: number;
  nonZero: number;
  max: number;
  hasPaint: boolean;
}

const stage = byId<HTMLDivElement>("paintStage");
const imageCanvas = byId<HTMLCanvasElement>("imageCanvas");
const paintCanvas = byId<HTMLCanvasElement>("paintCanvas");
const resSeg = byId<HTMLDivElement>("resSeg");
const colorChips = byId<HTMLDivElement>("colorChips");
const colorValue = byId<HTMLSpanElement>("colorValue");
const brushRange = byId<HTMLInputElement>("brushRange");
const brushValue = byId<HTMLSpanElement>("brushValue");
const enableToggle = byId<HTMLInputElement>("enableToggle");
const enableHint = byId<HTMLSpanElement>("enableHint");
const resetButton = byId<HTMLButtonElement>("btnReset");
const statusChip = byId<HTMLSpanElement>("statusChip");
const resChip = byId<HTMLSpanElement>("resChip");
const statHas = byId<HTMLSpanElement>("statHas");
const statNonZero = byId<HTMLSpanElement>("statNonZero");
const statMax = byId<HTMLSpanElement>("statMax");
const statRes = byId<HTMLSpanElement>("statRes");
const paintLog = byId<HTMLDivElement>("paintLog");

const logLines: string[] = [];
let currentRes = 64;
let lastCommit: Float32Array | null = null;

function log(message: string): void {
  console.log(`[paint harness] ${message}`);
  const stamp = new Date().toLocaleTimeString([], { hour12: false });
  logLines.unshift(`${stamp}  ${message}`);
  logLines.length = Math.min(logLines.length, 9);
  paintLog.textContent = logLines.join("\n");
}

function summarize(mask: Float32Array): MaskStats {
  let nonZero = 0;
  let max = 0;
  for (let i = 0; i < mask.length; i++) {
    const value = mask[i];
    if (value > 0) {
      nonZero++;
      if (value > max) max = value;
    }
  }
  return { cells: mask.length, nonZero, max, hasPaint: nonZero > 0 };
}

function previewMask(mask: Float32Array, limit = 10): string {
  const values: string[] = [];
  let nonZero = 0;
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] <= 0) continue;
    nonZero++;
    if (values.length < limit) values.push(mask[i].toFixed(2));
  }
  const more = nonZero > values.length ? `, … +${nonZero - values.length}` : "";
  return `[${values.join(", ")}${more}]`;
}

function updateStats(stats: MaskStats = summarize(layer.getMask())): void {
  statHas.textContent = stats.hasPaint ? "true" : "false";
  statHas.style.color = stats.hasPaint ? "var(--accent)" : "var(--muted)";
  statNonZero.textContent = `${stats.nonZero} / ${stats.cells}`;
  statMax.textContent = stats.max.toFixed(3);
  resChip.textContent = `${currentRes} × ${currentRes}`;
  statusChip.textContent = stats.hasPaint ? `painted · ${stats.nonZero} cells` : "ready · paint a region";
}

function brushLabel(): string {
  const fraction = Number(brushRange.value) / 100;
  const imagePx = fraction * 512;
  const cells = Math.max(1, fraction * currentRes);
  return `${Math.round(fraction * 100)}% · ${imagePx.toFixed(0)} px · ${cells.toFixed(1)} cells`;
}

function updateBrush(): void {
  brushValue.textContent = brushLabel();
}

function setRes(next: number): void {
  layer.setRes(next);
  currentRes = next;
  lastCommit = null;
  for (const button of Array.from(resSeg.querySelectorAll<HTMLButtonElement>("button"))) {
    button.classList.toggle("active", Number(button.dataset.res) === next);
  }
  statRes.textContent = `${next} × ${next}`;
  updateBrush();
  updateStats();
  log(`res → ${next} × ${next} · mask cleared`);
}

const mock = makeMockActivations();
const imageCtx = imageCanvas.getContext("2d");
if (!imageCtx) throw new Error("Harness requires a 2D context for the mock render");
imageCtx.putImageData(mock.image, 0, 0);

const layer: PaintLayer = createPaintLayer(paintCanvas, {
  onPaint: () => {
    updateStats();
  },
  onCommit: (mask) => {
    const stats = summarize(mask);
    lastCommit = mask;
    updateStats(stats);
    log(
      `commit · hasPaint=${stats.hasPaint} · ${stats.nonZero}/${stats.cells} cells · max ${stats.max.toFixed(3)} · mask ${previewMask(mask)}`,
    );
    console.log("[paint harness] commit", {
      res: currentRes,
      hasPaint: stats.hasPaint,
      nonZero: stats.nonZero,
      max: stats.max,
      mask,
    });
  },
});

// Initial state mirrors the controls.
for (const button of Array.from(resSeg.querySelectorAll<HTMLButtonElement>("button"))) {
  button.addEventListener("click", () => setRes(Number(button.dataset.res)));
}

TOKEN_COLORS.slice(0, 6).forEach((hex, index) => {
  const chip = document.createElement("button");
  chip.type = "button";
  chip.className = "color-chip";
  chip.dataset.color = hex;
  chip.style.background = hex;
  chip.title = hex;
  chip.setAttribute("aria-label", `Mask color ${hex}`);
  if (index === 0) chip.classList.add("active");
  chip.addEventListener("click", () => {
    layer.setColor(hex);
    colorValue.textContent = hex;
    colorValue.style.color = hex;
    for (const other of Array.from(colorChips.querySelectorAll<HTMLButtonElement>(".color-chip"))) {
      other.classList.toggle("active", other === chip);
    }
    log(`color → ${hex}`);
  });
  colorChips.appendChild(chip);
});

brushRange.addEventListener("input", () => {
  layer.setBrush(Number(brushRange.value) / 100);
  updateBrush();
});
brushRange.addEventListener("change", () => {
  log(`brush → ${brushLabel()}`);
});

enableToggle.addEventListener("change", () => {
  const on = enableToggle.checked;
  layer.setEnabled(on);
  enableHint.textContent = on ? "pointer events auto · drag to paint" : "pointer events none · clicks pass through";
  stage.classList.toggle("paint-paused", !on);
  log(`enabled → ${on}`);
});

resetButton.addEventListener("click", () => {
  layer.reset();
  lastCommit = null;
  updateStats();
  log(`reset · hasPaint=false · 0/${currentRes * currentRes} cells`);
});

layer.setBrush(Number(brushRange.value) / 100);
layer.setColor(TOKEN_COLORS[0]);
layer.setRes(currentRes);
statRes.textContent = `${currentRes} × ${currentRes}`;
resChip.textContent = `${currentRes} × ${currentRes}`;
colorValue.textContent = TOKEN_COLORS[0];
colorValue.style.color = TOKEN_COLORS[0];
updateBrush();
updateStats();
log("ready · mock render 512 × 512 · drag on the image to paint");

// Dev-only handle for console experiments and automated visual checks.
interface HarnessHandle {
  layer: PaintLayer;
  summary: () => MaskStats;
  lastCommit: () => Float32Array | null;
  res: () => number;
  setRes: (next: number) => void;
  setEnabled: (on: boolean) => void;
}

(window as unknown as { __paintHarness?: HarnessHandle }).__paintHarness = {
  layer,
  summary: () => summarize(layer.getMask()),
  lastCommit: () => lastCommit,
  res: () => currentRes,
  setRes,
  setEnabled: (on: boolean) => {
    enableToggle.checked = on;
    enableToggle.dispatchEvent(new Event("change"));
  },
};

window.addEventListener("beforeunload", () => layer.destroy());
