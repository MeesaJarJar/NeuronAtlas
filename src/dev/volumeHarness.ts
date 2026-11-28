/**
 * Standalone dev harness for the 3D activation volume, layer rail and
 * token x layer matrix. Open http://127.0.0.1:5173/dev/volume.html.
 */

import "../styles.css";
import { makeMockActivations } from "./mock";
import { createVolumeView } from "../viz/volume3d";
import { createMatrixView } from "../viz/matrix";
import { createLayerRail } from "../ui/layerRail";
import { normalizeSlice } from "../palette";
import type { ActivationSet, ViewMode } from "../types";

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Harness markup is missing #${id}`);
  return el as T;
}

const stage = byId<HTMLDivElement>("volumeCanvas");
const railEl = byId<HTMLDivElement>("layerRail");
const matrixCanvas = byId<HTMLCanvasElement>("matrixCanvas");
const conceptList = byId<HTMLDivElement>("conceptChips");
const hudToken = byId<HTMLSpanElement>("hudToken");
const hudDot = byId<HTMLSpanElement>("hudDot");
const matrixHint = byId<HTMLSpanElement>("matrixHint");
const statusChip = byId<HTMLSpanElement>("statusChipText");
const conceptChip = byId<HTMLSpanElement>("conceptChipText");
const pickLog = byId<HTMLDivElement>("pickLog");
const rotateButton = byId<HTMLButtonElement>("btnRotate");
const resetButton = byId<HTMLButtonElement>("btnResetView");

let data: ActivationSet | null = null;
let layer = -1;
let rotation = true;
const logLines: string[] = [];

function log(message: string): void {
  console.log(`[volume harness] ${message}`);
  const stamp = new Date().toLocaleTimeString([], { hour12: false });
  logLines.unshift(`${stamp}  ${message}`);
  logLines.length = Math.min(logLines.length, 7);
  pickLog.textContent = logLines.join("\n");
}

function layerLabel(index: number): string {
  return data?.layers[index]?.info.label ?? `layer ${index}`;
}

function selectLayer(next: number): void {
  layer = next >= 0 ? next : -1;
  view.setLayer(layer);
  rail.setActive(layer);
  matrix.setLayer(layer);
  matrixHint.textContent =
    layer >= 0
      ? `${layerLabel(layer)} · click a cell to focus`
      : "mean attention · click a cell to focus";
}

function selectConcept(next: number): void {
  if (!data || next < 0 || next >= data.tokens.length) return;
  const token = data.tokens[next];
  view.setConcept(next);
  matrix.setPrimary(next);
  hudToken.textContent = `${token.text} · ${data.layers.length} layers`;
  hudDot.style.background = token.color;
  hudDot.style.color = token.color;
  conceptChip.textContent = token.text;
  matrixHint.textContent =
    layer >= 0
      ? `${layerLabel(layer)} · click a cell to focus`
      : "mean attention · click a cell to focus";
  for (const chip of Array.from(conceptList.querySelectorAll<HTMLButtonElement>(".token-chip"))) {
    chip.classList.toggle("active", Number(chip.dataset.concept) === next);
  }
  log(`concept → ${token.text} (#${next})`);
}

function buildConceptChips(a: ActivationSet): void {
  conceptList.textContent = "";
  a.tokens.forEach((token, index) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "token-chip";
    chip.dataset.concept = String(index);
    chip.style.setProperty("--tok", token.color);

    const dot = document.createElement("i");
    const text = document.createElement("span");
    text.textContent = token.text;
    const weight = document.createElement("span");
    weight.className = "w";
    weight.textContent = String(Math.round((a.importance[index] ?? 0) * 100));

    chip.append(dot, text, weight);
    chip.addEventListener("click", () => selectConcept(index));
    conceptList.appendChild(chip);
  });
}

function layerWeights(a: ActivationSet): Float32Array {
  const out = new Float32Array(a.layers.length);
  let max = 0;
  for (let li = 0; li < a.layers.length; li++) {
    const probe = a.layers[li];
    const n = probe.info.res * probe.info.res;
    let layerSum = 0;
    for (let c = 0; c < a.tokens.length; c++) {
      const offset = c * n;
      if (offset + n > probe.attn.length) continue;
      const { data: slice } = normalizeSlice(probe.attn, offset, n, 0.995);
      let sum = 0;
      for (let i = 0; i < n; i++) sum += slice[i];
      layerSum += sum / n;
    }
    out[li] = layerSum / Math.max(1, a.tokens.length);
    max = Math.max(max, out[li]);
  }
  if (max > 0) {
    for (let i = 0; i < out.length; i++) out[i] /= max;
  }
  return out;
}

const view = createVolumeView(stage, {
  onLayerPick: (picked) => {
    log(`slice → ${layerLabel(picked)}`);
    selectLayer(layer === picked ? -1 : picked);
  },
});

// Dev-only handle for console experiments and automated visual checks.
(window as unknown as { __atlasVolume?: unknown }).__atlasVolume = view;

const matrix = createMatrixView(matrixCanvas, {
  onPick: (pickedConcept, pickedLayer) => {
    const text = data?.tokens[pickedConcept]?.text ?? `#${pickedConcept}`;
    log(`matrix → ${text} / ${layerLabel(pickedLayer)}`);
    selectConcept(pickedConcept);
    selectLayer(pickedLayer);
  },
});

const rail = createLayerRail(railEl, (picked) => {
  log(`rail → ${layerLabel(picked)}`);
  selectLayer(layer === picked ? -1 : picked);
});

view.setRotation(rotation);

for (const button of Array.from(document.querySelectorAll<HTMLButtonElement>("#modeSeg button"))) {
  button.addEventListener("click", () => {
    const mode = (button.dataset.mode === "cloud" ? "cloud" : "volume") as ViewMode;
    view.setMode(mode);
    for (const other of Array.from(
      document.querySelectorAll<HTMLButtonElement>("#modeSeg button"),
    )) {
      other.classList.toggle("active", other === button);
    }
    statusChip.textContent = mode === "cloud" ? "cloud · no SOM" : "mock activations";
    matrixHint.textContent =
      mode === "cloud"
        ? "cloud mode · train a SOM to populate (dim stack)"
        : layer >= 0
          ? `${layerLabel(layer)} · click a cell to focus`
          : "mean attention · click a cell to focus";
    log(`mode → ${mode}${mode === "cloud" ? " (no SOM: dim stack)" : ""}`);
  });
}

rotateButton.addEventListener("click", () => {
  rotation = !rotation;
  view.setRotation(rotation);
  rotateButton.classList.toggle("active", rotation);
  log(`auto-rotate → ${rotation ? "on" : "off"}`);
});

resetButton.addEventListener("click", () => {
  view.resetView();
  log("reset view");
});

const mock = makeMockActivations();
data = mock;

view.setActivations(mock);
matrix.setActivations(mock);
rail.setLayers(mock.layers.map((probe) => probe.info));
rail.setWeights(layerWeights(mock));
buildConceptChips(mock);

const snowy = mock.tokens.findIndex((token) => token.text.toLowerCase() === "snowy");
selectConcept(snowy >= 0 ? snowy : Math.min(2, mock.tokens.length - 1));
selectLayer(-1);

statusChip.textContent = `mock · ${mock.tokens.length} concepts`;
log(`loaded mock activations · ${mock.tokens.length} concepts × ${mock.layers.length} layers`);

window.addEventListener("beforeunload", () => view.destroy());
