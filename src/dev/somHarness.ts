/**
 * Standalone SOM development harness.
 *
 * Served by Vite at /dev/som.html. It generates the synthetic activation set,
 * trains the map in a worker on load, and wires the canvas + inspector exactly
 * the way the production panel will use them.
 */
import "../styles.css";
import type { ActivationSet, SomResult, SomTargetMode } from "../types";
import { makeMockActivations } from "./mock";
import { buildSomRequest, trainSom } from "../som/somClient";
import { createSomView } from "../viz/somView";
import {
  clearInspector,
  renderInspector,
  renderSomLegend,
} from "../ui/inspector";

function byId<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`SOM harness: missing #${id}`);
  return element as T;
}

const canvas = byId<HTMLCanvasElement>("somCanvas");
const stage = byId<HTMLDivElement>("somStage");
const status = byId<HTMLSpanElement>("somStatus");
const hoverHint = byId<HTMLSpanElement>("somHover");
const legend = byId<HTMLDivElement>("somLegend");
const inspector = byId<HTMLDivElement>("inspector");
const inspectorId = byId<HTMLSpanElement>("inspectorId");
const trainButton = byId<HTMLButtonElement>("btnTrainSom");
const modeSelect = byId<HTMLSelectElement>("somTarget");
const umatrixToggle = byId<HTMLInputElement>("somUmatrix");
const chip = byId<HTMLSpanElement>("harnessChip");
const chipText = byId<HTMLSpanElement>("harnessChipText");

const activations: ActivationSet = makeMockActivations();
let result: SomResult | null = null;
let busy = false;

const view = createSomView(canvas, {
  onHover(cell: number): void {
    if (!result || cell < 0) {
      hoverHint.textContent = "cell —";
      return;
    }
    const grid = result.grid;
    const count = result.counts[cell] || 0;
    hoverHint.textContent = `cell ${cell % grid},${Math.floor(cell / grid)} · ${count} ${
      result.mode === "spatial" ? "sites" : "neurons"
    }`;
  },
  onPick(cell: number): void {
    selectCell(cell);
  },
});

function selectCell(cell: number): void {
  if (!result) return;
  const grid = result.grid;
  view.setSelected(cell);
  inspectorId.textContent = `cell ${cell % grid},${Math.floor(cell / grid)}`;
  renderInspector(inspector, { result, activations, cell });
}

async function trainMap(mode: SomTargetMode): Promise<void> {
  if (busy) return;
  busy = true;
  trainButton.disabled = true;
  modeSelect.disabled = true;
  chip.className = "chip busy";
  chipText.textContent = "training";
  status.textContent = "building request…";
  hoverHint.textContent = "cell —";
  inspectorId.textContent = "—";
  clearInspector(inspector);

  try {
    const request = buildSomRequest(activations, mode);
    const wallStart = performance.now();
    const trained = await trainSom(request, (progress) => {
      status.textContent = `${progress.stage} · ${Math.round(progress.fraction * 100)}%`;
    });
    result = trained;

    view.setResult(trained, activations.tokens);
    view.setUmatrix(umatrixToggle.checked);
    stage.classList.add("has-map");
    renderSomLegend(legend, trained, activations.tokens);

    // Focus the densest cell so the inspector has something to show.
    let bestCell = -1;
    let bestCount = 0;
    const cells = trained.grid * trained.grid;
    for (let cell = 0; cell < cells; cell++) {
      if (trained.counts[cell] > bestCount) {
        bestCount = trained.counts[cell];
        bestCell = cell;
      }
    }
    if (bestCell >= 0) selectCell(bestCell);

    status.textContent = `${trained.grid}×${trained.grid} · ${trained.nNeurons.toLocaleString()} ${
      trained.mode === "spatial" ? "sites" : "neurons"
    } · ${trained.ms.toFixed(0)} ms`;
    chip.className = "chip ok";
    chipText.textContent = "map ready";

    const wall = performance.now() - wallStart;
    console.info(
      `[som] ${trained.mode} · ${trained.nNeurons} units · ${trained.nTokens} tokens · ` +
        `${trained.grid}×${trained.grid} · core ${trained.ms.toFixed(1)} ms · wall ${wall.toFixed(1)} ms`,
    );
  } catch (error) {
    console.error("[som] training failed", error);
    status.textContent = error instanceof Error ? error.message : String(error);
    chip.className = "chip warn";
    chipText.textContent = "error";
  } finally {
    busy = false;
    trainButton.disabled = false;
    modeSelect.disabled = false;
  }
}

trainButton.addEventListener("click", () => {
  void trainMap(modeSelect.value === "spatial" ? "spatial" : "neuron");
});

modeSelect.addEventListener("change", () => {
  void trainMap(modeSelect.value === "spatial" ? "spatial" : "neuron");
});

umatrixToggle.addEventListener("change", () => {
  view.setUmatrix(umatrixToggle.checked);
});

console.info(
  `[som] mock activations: ${activations.layers.length} layers · ` +
    `${activations.tokens.length} tokens · prompt "${activations.prompt}"`,
);

void trainMap("neuron");
