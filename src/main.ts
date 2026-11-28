import "./styles.css";
import { store } from "./store";
import type {
  ActivationSet,
  MatrixMode,
  OverlayMode,
  SomResult,
  ViewMode,
  VolumeLens,
} from "./types";
import { SDPipeline } from "./pipeline";
import { BootPanel, renderConceptChips } from "./ui/boot";
import {
  setGenStatus,
  setGpuBadge,
  setModelBadge,
  setOverlayLabel,
  setPerf,
  setStatus,
  setTimings,
  setTokenCount,
  setWorking,
} from "./ui/status";
import { createVolumeView } from "./viz/volume3d";
import { createMatrixView } from "./viz/matrix";
import { createLayerRail } from "./ui/layerRail";
import { conceptLayerMeans, compositeForExport } from "./viz/overlay";
import { createLayerProfile } from "./viz/profile";
import { trainSom, buildSomRequest } from "./som/somClient";
import { createSomView } from "./viz/somView";
import { renderInspector, renderSomLegend, clearInspector } from "./ui/inspector";
import { renderSiteInspector } from "./ui/siteInspector";
import { createLayerSheet } from "./ui/layerSheet";
import { createHeadSheet } from "./ui/headSheet";
import { createPaintLayer } from "./viz/paint";
import { heatColor } from "./palette";
import { VisionEncoder } from "./pipeline/vision";
import { createVisionPanel } from "./ui/vision";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T | null;
const $input = <T extends HTMLInputElement = HTMLInputElement>(id: string) => $(id) as unknown as T | null;
const $select = <T extends HTMLSelectElement = HTMLSelectElement>(id: string) => $(id) as unknown as T | null;
const $btn = (id: string) => $<HTMLButtonElement>(id);

/** Model directory under the deployed base path (e.g. /NeuronAtlas/models). */
const MODEL_BASE = `${import.meta.env.BASE_URL}models`;

const promptInput = $("promptInput") as HTMLTextAreaElement;
const seedInput = $input("seedInput");
const btnGenerate = $btn("btnGenerate");
const btnRandomSeed = $btn("btnRandomSeed");
const btnSaveImage = $btn("btnSaveImage");
const imageCanvas = $("imageCanvas") as HTMLCanvasElement;
const overlayCanvas = $("overlayCanvas") as HTMLCanvasElement;
const imageStage = $("imageStage");
const overlayToggle = $input("overlayToggle");
const overlayOpacity = $input("overlayOpacity");
const overlayLayer = $select("overlayLayer");
const overlayModeEl = $select("overlayMode");
const btnSitePick = $btn("btnSitePick");
const siteMarker = $("siteMarker");
const profileCanvas = $("profileCanvas") as HTMLCanvasElement | null;
const profileLabel = $("profileLabel");
const volumeLensEl = $select("volumeLens");
const btnRoutes = $btn("btnRoutes");
const btnLayerSheet = $btn("btnLayerSheet");
const btnHeadSheet = $btn("btnHeadSheet");
const matrixModeEl = $("matrixMode");
const matrixTitle = $("matrixTitle");
const inspectorModeEl = $("inspectorMode");
const tokenList = $("tokenList");
const somTarget = $select("somTarget");
const btnTrainSom = $btn("btnTrainSom");
const somUmatrix = $input("somUmatrix");
const somStatus = $("somStatus");
const somEl = $("somCanvas") as HTMLCanvasElement;
const inspectorEl = $("inspector");
const inspectorId = $("inspectorId");
const somLegend = $("somLegend");
const hudToken = $("hudToken");
const hudDot = document.querySelector<HTMLElement>(".hud-dot");
const volumeTitle = $("volumeTitle");
const btnRotate = $btn("btnRotate");
const btnResetView = $btn("btnResetView");
const viewModeEl = $("viewMode");
const btnInfo = $btn("btnInfo");
const btnInfoClose = $btn("btnInfoClose");
const infoEl = $("info");
const lightboxEl = $("lightbox");
const lightboxCanvas = $("lightboxCanvas") as HTMLCanvasElement | null;
const lightboxCaption = $("lightboxCaption");
const matrixCanvas = $("matrixCanvas") as HTMLCanvasElement;
const layerRailEl = $("layerRail");
const paintCanvas = $("paintCanvas") as HTMLCanvasElement;
const compareRow = $("compareRow");
const compareRange = $input("compareRange");
const compareDiffEl = $input("compareDiff");
const compareDivider = $("compareDivider");
const paintHint = $("paintHint");
const volumePaintHint = $("volumePaintHint");
const steerLayerEl = $("steerLayer");
const btnPaint = $btn("btnPaint");
const steerMode = $select("steerMode");
const steerStrength = $input("steerStrength");
const steerBrush = $input("steerBrush");
const steerAllEl = $input("steerAll");
const dataModeEl = $("dataMode");
const btnSteerReset = $btn("btnSteerReset");
const steerStatus = $("steerStatus");

const IS_MOCK = new URLSearchParams(location.search).has("mock");

let pipeline: SDPipeline | null = null;
let generating = false;
let somJob = 0;
let rotate = false;
let lastRenderedSeed: number | null = null;
let baseActivations: ActivationSet | null = null;
let editedActivations: ActivationSet | null = null;
let editLayer = -1;
let displayMode: "original" | "edited" = "original";
let paintOn = false;
let steerBusy = false;
let steerPending = false;
let steerTimer: number | null = null;
let comparePct = 50;
let compareDiff = false;
let overlayMode: OverlayMode = "concept";
let matrixMode: MatrixMode = "layers";
let volumeLens: VolumeLens = "concept";
let routesOn = false;
let sitePickOn = false;
let sitePoint: { x: number; y: number } | null = null;
let inspectorMode: "som" | "site" = "som";

/* ───────────────────────── views ───────────────────────── */

const boot = new BootPanel({
  onLoad: () => void ensureLoaded(),
  onEnter: () => {
    // The caller owns the status line; keep the atlas state visible.
  },
});

const volume = createVolumeView($("volumeCanvas")!, {
  onConceptPick: (concept) => store.selectConcept(concept, false),
  onLayerPick: (layer) => focusLayer(layer),
});
volume.setMode(store.state.viewMode);
volume.setRotation(false);
volume.setLens(volumeLens);
volume.setComparison(null, null);
volume.setRoutes(false);
updateVolumeModeLabel();

const matrix = createMatrixView(matrixCanvas, {
  onPick: (concept, layer) => {
    store.selectConcept(concept, false);
    focusLayer(layer);
  },
});
matrix.setMode(matrixMode);
matrixCanvas.style.height = "92px";

const profile = profileCanvas ? createLayerProfile(profileCanvas) : null;
const layerSheet = createLayerSheet();
const headSheet = createHeadSheet();

const layerRail = createLayerRail(layerRailEl!, (layer) => focusLayer(store.state.selectedLayer === layer ? -1 : layer));

const somView = createSomView(somEl, {
  onHover: (cell) => store.set({ hoveredCell: cell }),
  onPick: (cell) => {
    const now = store.state.selectedCell === cell ? -1 : cell;
    store.set({ selectedCell: now });
    if (inspectorId) inspectorId.textContent = now >= 0 ? `cell ${now}` : "—";
  },
});

const paint = createPaintLayer(paintCanvas, {
  onPaint: () => {
    paintCanvas.style.opacity = "0.95";
  },
  onCommit: () => {
    paintCanvas.style.opacity = "0.28";
    scheduleSteer(160);
  },
});
paintCanvas.style.transition = "opacity 0.18s ease";
paintCanvas.style.opacity = "0.28";
paintCanvas.addEventListener("pointerenter", () => {
  if (paintOn) paintCanvas.style.opacity = "0.85";
});
paintCanvas.addEventListener("pointerleave", () => {
  if (paintOn) paintCanvas.style.opacity = "0.28";
});
paint.setEnabled(false);
paint.setBrush(Number(steerBrush?.value ?? 6) / 100);

const visionEncoder = new VisionEncoder({ baseUrl: MODEL_BASE });
const visionPanel = createVisionPanel({
  encoder: visionEncoder,
  onUsePrompt: (prompt) => {
    promptInput.value = prompt;
    promptInput.dispatchEvent(new Event("input", { bubbles: true }));
    visionPanel.close();
    setGenStatus("concept prompt from image · click Generate", "idle");
    setStatus("image concepts → prompt · press Generate", "ok");
    promptInput.focus();
  },
});
$("btnVision")?.addEventListener("click", () => visionPanel.open());
$("btnBootVision")?.addEventListener("click", () => visionPanel.open());

/* ───────────────────────── helpers ───────────────────────── */

function fmt(n?: number | null): string {
  return n == null ? "—" : `${Math.round(n)} ms`;
}

function totalMs(a: ActivationSet): number | null {
  if (a.timings.total != null) return a.timings.total;
  const sum = (a.timings.textEncoder ?? 0) + (a.timings.unet ?? 0) + (a.timings.vae ?? 0) + (a.timings.probe ?? 0);
  return sum > 0 ? sum : null;
}

function overlayState() {
  return {
    concept: store.state.primary,
    layer: store.state.selectedLayer,
    opacity: Number(overlayOpacity?.value ?? 62) / 100,
    enabled: overlayToggle?.checked ?? true,
    mode: overlayMode,
  };
}

function redrawOverlay(): void {
  renderImages();
}

function drawDiffOverlay(base: ActivationSet, edited: ActivationSet): void {
  const ctx = overlayCanvas.getContext("2d");
  if (!ctx) return;
  const img = ctx.createImageData(512, 512);
  const a = base.image.data;
  const b = edited.image.data;
  const out = img.data;
  for (let i = 0; i < a.length; i += 4) {
    const d = (Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2])) / 3;
    if (d < 0.4) {
      out[i] = 2;
      out[i + 1] = 4;
      out[i + 2] = 8;
      out[i + 3] = 255;
      continue;
    }
    const t = Math.min(1, Math.pow(d / 18, 0.45));
    const [r, g, bl] = heatColor(t);
    out[i] = Math.round(r * 255);
    out[i + 1] = Math.round(g * 255);
    out[i + 2] = Math.round(bl * 255);
    out[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function renderImages(): void {
  const base = baseActivations;
  const ctx = imageCanvas.getContext("2d");
  if (!base || !ctx) {
    ctx?.clearRect(0, 0, 512, 512);
    overlayCanvas.style.display = "none";
    imageStage?.classList.remove("has-image");
    compareRow && (compareRow.hidden = true);
    if (compareDivider) compareDivider.hidden = true;
    if (dataModeEl) dataModeEl.hidden = true;
    if (btnSteerReset) btnSteerReset.disabled = true;
    setOverlayLabel("concept overlay");
    return;
  }

  const state = overlayState();
  const baseComposite = compositeForExport(base, state);
  ctx.clearRect(0, 0, 512, 512);
  ctx.drawImage(baseComposite, 0, 0);
  imageStage?.classList.add("has-image");

  if (editedActivations) {
    if (compareDiff) {
      drawDiffOverlay(base, editedActivations);
      overlayCanvas.style.display = "block";
      overlayCanvas.style.clipPath = "";
      if (compareDivider) compareDivider.hidden = true;
      if (compareRange) compareRange.disabled = true;
    } else {
      const editedComposite = compositeForExport(editedActivations, state);
      const ectx = overlayCanvas.getContext("2d");
      if (ectx) {
        ectx.clearRect(0, 0, 512, 512);
        ectx.drawImage(editedComposite, 0, 0);
      }
      overlayCanvas.style.display = "block";
      overlayCanvas.style.clipPath = `inset(0 0 0 ${100 - comparePct}%)`;
      if (compareDivider) {
        compareDivider.hidden = false;
        compareDivider.style.left = `${100 - comparePct}%`;
      }
      if (compareRange) compareRange.disabled = false;
    }
    if (compareRow) compareRow.hidden = false;
    if (dataModeEl) dataModeEl.hidden = false;
    if (btnSteerReset) btnSteerReset.disabled = false;
  } else {
    overlayCanvas.style.display = "none";
    overlayCanvas.style.clipPath = "";
    if (compareDivider) compareDivider.hidden = true;
    if (compareRow) compareRow.hidden = true;
    if (dataModeEl) dataModeEl.hidden = true;
    if (btnSteerReset) btnSteerReset.disabled = true;
  }

  const t = store.state.activations?.tokens[state.concept];
  const layerText = state.layer < 0 ? "all layers" : `layer ${state.layer}`;
  setOverlayLabel(
    compareDiff && editedActivations
      ? "difference · amplified original vs edited"
      : !store.state.activations
        ? "concept overlay"
        : overlayMode === "dominant"
          ? `dominant token · ${layerText}`
          : overlayMode === "entropy"
            ? `attention entropy · ${layerText}`
            : state.concept < 0
              ? "concept overlay"
              : `${t?.text ?? "concept"} · ${layerText}`,
  );
  if (lightboxEl && !lightboxEl.classList.contains("hidden")) renderLightbox();
}

function renderLightbox(): void {
  const a =
    displayMode === "edited"
      ? (editedActivations ?? baseActivations)
      : (baseActivations ?? editedActivations);
  if (!a || !lightboxCanvas) return;
  const size = 768;
  const ctx = lightboxCanvas.getContext("2d");
  if (!ctx) return;
  const composite = compositeForExport(a, overlayState());
  ctx.clearRect(0, 0, size, size);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(composite, 0, 0, size, size);
  if (lightboxCaption) {
    const s = overlayState();
    const t = a.tokens[s.concept];
    const layerLabel =
      s.layer < 0 ? "all layers" : (a.layers[s.layer]?.info.label ?? `layer ${s.layer}`);
    const suffix = editedActivations ? " · steered" : "";
    const label =
      s.mode === "dominant"
        ? "dominant token"
        : s.mode === "entropy"
          ? "attention entropy"
          : t?.text ?? "—";
    lightboxCaption.textContent = `${label} · ${layerLabel} · ${a.prompt.slice(0, 72)}${suffix}`;
  }
}

function updateVolumeModeLabel(): void {
  if (!volumeTitle) return;
  const visible = store.state.activations ?? baseActivations;
  const token = visible?.tokens[store.state.primary]?.text;
  if (volumeLens === "entropy") {
    volumeTitle.textContent = "cross-attention · entropy";
  } else if (volumeLens === "delta") {
    volumeTitle.textContent = token ? `attention delta · “${token}”` : "attention delta";
  } else {
    volumeTitle.textContent = token
      ? `cross-attention · “${token}”`
      : "cross-attention · layer × space";
  }
}

function refreshInspector(): void {
  if (!inspectorEl) return;
  const s = store.state;
  if (inspectorMode === "site") {
    if (!s.activations || !sitePoint) {
      clearInspector(inspectorEl);
      if (inspectorId) inspectorId.textContent = "—";
      return;
    }
    const x = Math.round(sitePoint.x * 511);
    const y = Math.round(sitePoint.y * 511);
    if (inspectorId) inspectorId.textContent = `site ${x},${y}`;
    renderSiteInspector(inspectorEl, {
      activations: s.activations,
      original: baseActivations,
      site: sitePoint,
      layer: s.selectedLayer,
    });
    return;
  }
  const cell = s.hoveredCell >= 0 ? s.hoveredCell : s.selectedCell;
  if (s.som && s.activations && cell >= 0) {
    renderInspector(inspectorEl, { result: s.som, activations: s.activations, cell });
    if (inspectorId) inspectorId.textContent = `cell ${cell}`;
  } else {
    clearInspector(inspectorEl);
    if (inspectorId) inspectorId.textContent = "—";
  }
}

function refreshProfile(): void {
  if (!profile) return;
  const a = store.state.activations ?? baseActivations;
  const concept = store.state.primary;
  profile.setActivations(baseActivations, editedActivations, concept);
  if (profileLabel) {
    const token = a?.tokens[concept];
    profileLabel.textContent = token ? token.text : "—";
  }
}

function focusLayer(layer: number): void {
  if (layer !== store.state.selectedLayer) {
    if (steerBusy) steerSeq++;
    if (editedActivations || paint.hasPaint() || paintOn) {
      resetSteer(true, true);
      setSteerStatus("layer changed · edit cleared");
    }
    const info = layer >= 0 ? (baseActivations?.layers[layer]?.info ?? null) : null;
    paint.setRes(info?.res ?? 64);
    const token = store.state.activations?.tokens[store.state.primary];
    paint.setColor(token?.color ?? "#6ee7ff");
  }
  store.set({ selectedLayer: layer });
  if (overlayLayer) overlayLayer.value = layer < 0 ? "auto" : String(layer);
  updateSteerUI();
}

function fillOverlayLayers(a: ActivationSet): void {
  if (!overlayLayer) return;
  overlayLayer.innerHTML = "";
  const auto = document.createElement("option");
  auto.value = "auto";
  auto.textContent = "auto · all layers";
  overlayLayer.appendChild(auto);
  a.layers.forEach((l) => {
    const o = document.createElement("option");
    o.value = String(l.info.index);
    o.textContent = `${l.info.label} · ${l.info.res}²`;
    overlayLayer.appendChild(o);
  });
  overlayLayer.value = "auto";
}

/* ───────────────────────── steering ───────────────────────── */

function setSteerStatus(text: string, kind: "" | "busy" | "ok" | "err" = ""): void {
  if (!steerStatus) return;
  steerStatus.textContent = text;
  steerStatus.className = `steer-status${kind ? ` ${kind}` : ""}`;
}

function syncPaintHints(): void {
  if (paintHint) paintHint.hidden = !paintOn;
  if (volumePaintHint) volumePaintHint.hidden = !paintOn;
  imageStage?.classList.toggle("painting", paintOn);
}

function layerInfo(layer = store.state.selectedLayer) {
  return baseActivations && layer >= 0 ? (baseActivations.layers[layer]?.info ?? null) : null;
}

function updateSteerUI(): void {
  const info = layerInfo();
  const canPaint =
    !!pipeline?.canSteer && !!info && !!baseActivations && store.state.primary >= 0 && !generating;
  if (steerLayerEl) steerLayerEl.textContent = info ? `${info.label} · ${info.res}²` : "select a layer";
  if (btnPaint) {
    btnPaint.disabled = !canPaint;
    btnPaint.textContent = paintOn ? "painting" : "paint";
    btnPaint.classList.toggle("active", paintOn);
    btnPaint.setAttribute("aria-pressed", paintOn ? "true" : "false");
    btnPaint.title = !baseActivations
      ? "Generate a render first"
      : !info
        ? "Select a cross-attention layer"
        : !pipeline?.canSteer
          ? "This model build has no steering inputs"
          : store.state.primary < 0
            ? "Select a concept token"
            : "Paint on the 02 / RENDER image with the selected layer";
  }
  if (btnSteerReset) btnSteerReset.disabled = !editedActivations;
  if (dataModeEl) dataModeEl.hidden = !editedActivations;
  const deltaOption = volumeLensEl?.querySelector<HTMLOptionElement>('option[value="delta"]');
  if (deltaOption) deltaOption.disabled = !editedActivations;
  if (volumeLens === "delta" && !editedActivations) {
    volumeLens = "concept";
    if (volumeLensEl) volumeLensEl.value = "concept";
    volume.setLens("concept");
    updateVolumeModeLabel();
  }
  if (paintOn && !canPaint) {
    paintOn = false;
    paint.setEnabled(false);
    paintCanvas.style.opacity = "0.28";
  }
  syncPaintHints();
}

function setDataButtons(): void {
  if (!dataModeEl) return;
  dataModeEl.querySelectorAll<HTMLButtonElement>("[data-data]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.data === displayMode);
  });
}

function resetSteer(clearMask = true, quiet = false): void {
  steerSeq++;
  if (steerTimer != null) {
    window.clearTimeout(steerTimer);
    steerTimer = null;
  }
  editedActivations = null;
  editLayer = -1;
  displayMode = "original";
  paintOn = false;
  paint.setEnabled(false);
  paintCanvas.style.opacity = "0.28";
  volume.setComparison(baseActivations, null);
  compareDiff = false;
  if (compareDiffEl) compareDiffEl.checked = false;
  if (compareRange) compareRange.disabled = false;
  if (clearMask) paint.reset();
  comparePct = 50;
  if (compareRange) compareRange.value = "50";
  if (compareRow) compareRow.hidden = true;
  if (compareDivider) compareDivider.hidden = true;
  if (dataModeEl) dataModeEl.hidden = true;
  if (btnSteerReset) btnSteerReset.disabled = true;
  setDataButtons();
  if (baseActivations) store.set({ activations: baseActivations });
  if (baseActivations) {
    setGenStatus(
      `original render · seed ${baseActivations.seed} · ${baseActivations.tokens.length} concepts`,
      "idle",
    );
    setTimings(baseActivations.timings);
    setPerf(totalMs(baseActivations));
  }
  setSteerStatus(quiet ? "original" : "original · edit cleared");
  updateSteerUI();
  refreshProfile();
  renderImages();
}

function scheduleSteer(delay = 180): void {
  if (steerTimer != null) window.clearTimeout(steerTimer);
  steerTimer = window.setTimeout(() => {
    steerTimer = null;
    void applySteer();
  }, delay);
}

let steerSeq = 0;

async function applySteer(): Promise<void> {
  const p = pipeline;
  if (!p || !baseActivations || generating) return;
  const layer = store.state.selectedLayer;
  const info = layerInfo(layer);
  if (layer < 0 || !info || !p.canSteer || store.state.primary < 0) return;
  if (!paint.hasPaint()) {
    resetSteer();
    return;
  }
  if (steerBusy) {
    steerPending = true;
    return;
  }
  const mask = paint.getMask().slice();
  const strength = Number(steerStrength?.value ?? 60) / 100;
  const mode = (steerMode?.value ?? "boost") as "boost" | "suppress" | "replace";
  const concept = store.state.primary;
  const applyAll = steerAllEl?.checked ?? false;
  const sites = mask.reduce((n, v) => n + (v > 0.01 ? 1 : 0), 0);
  const seq = ++steerSeq;
  steerBusy = true;
  steerPending = false;
  btnGenerate!.disabled = true;
  imageStage?.classList.add("rendering");
  setWorking(true);
  setSteerStatus(`steering · ${info.label}…`, "busy");
  try {
    const result = await p.steer({ layer, mask, concept, mode, strength, applyAll });
    if (seq !== steerSeq) return;
    if (!editedActivations) {
      comparePct = 100;
      if (compareRange) compareRange.value = "100";
    }
    editedActivations = result;
    editLayer = layer;
    displayMode = "edited";
    volume.setComparison(baseActivations, result);
    setDataButtons();
    if (compareRow) compareRow.hidden = false;
    if (btnSteerReset) btnSteerReset.disabled = false;
    store.set({ activations: result });
    setTimings(result.timings);
    setPerf(totalMs(result));
    setSteerStatus(`edited · ${applyAll ? "all layers" : info.label} · ${sites} sites · ${fmt(totalMs(result))}`, "ok");
    setGenStatus("steered render · original preserved for comparison", "idle");
    renderImages();
  } catch (e) {
    console.error(e);
    if (seq !== steerSeq) return;
    setSteerStatus(`steer failed · ${(e as Error).message}`, "err");
    setStatus(`steer failed · ${(e as Error).message}`, "err");
  } finally {
    steerBusy = false;
    setWorking(false);
    imageStage?.classList.remove("rendering");
    btnGenerate!.disabled = !store.state.modelLoaded;
    updateSteerUI();
    if (steerPending) {
      steerPending = false;
      scheduleSteer(60);
    }
  }
}

/* ───────────────────────── model load ───────────────────────── */

async function detectGpu(): Promise<void> {
  try {
    const gpu = (navigator as unknown as {
      gpu?: { requestAdapter(): Promise<{ features: { has(name: string): boolean } } | null> };
    }).gpu;
    if (!gpu) {
      setGpuBadge("wasm", "no WebGPU · WASM");
      return;
    }
    const adapter = await gpu.requestAdapter();
    if (!adapter) {
      setGpuBadge("wasm", "no adapter · WASM");
      return;
    }
    const f16 = adapter.features.has("shader-f16");
    setGpuBadge("webgpu", f16 ? "WebGPU · fp16" : "WebGPU · fp32");
  } catch {
    setGpuBadge("unknown");
  }
}

async function ensureLoaded(): Promise<void> {
  if (!pipeline) {
    pipeline = new SDPipeline({ baseUrl: MODEL_BASE });
  }
  boot.setLoading(true);
  boot.setStatus("downloading and compiling sessions…");
  setModelBadge("LOADING", "busy");
  setWorking(true);
  try {
    await pipeline.load((p) => {
      const row = p.model.replace("textEncoder", "text_encoder").replace("vaeDecoder", "vae");
      if (row === "manifest") {
        boot.setProgress(p.fraction, `manifest · ${Math.round(p.fraction * 100)}%`);
        return;
      }
      if (row === "tokenizer") {
        boot.setStatus(`tokenizer · ${p.cached ? "cached" : "downloading"}`);
        return;
      }
      if (["text_encoder", "unet", "vae"].includes(row)) {
        boot.setRow(
          row,
          p.loaded >= p.total && p.total > 0 ? "done" : "active",
          p.cached ? "cached" : `${(p.loaded / 1048576).toFixed(0)} / ${(p.total / 1048576).toFixed(0)} MB`,
        );
      }
      boot.setProgress(p.fraction, `${row} · ${(p.fraction * 100).toFixed(0)}%`);
    });
    boot.setRow("text_encoder", "done", "ready");
    boot.setRow("unet", "done", "ready");
    boot.setRow("vae", "done", "ready");
    boot.setProgress(1, "network ready · session compiled");
    boot.markReady("ready");
    boot.setLoading(false);
    store.set({ modelLoaded: true, phase: "ready", backend: pipeline.backend });
    setGpuBadge(pipeline.backend);
    setModelBadge("NETWORK READY", "ok");
    setGenStatus("Network ready. Generate an image to probe its attention.", "idle");
    setStatus(`network ready · ${pipeline.backend.toUpperCase()} · SD-Turbo 1-step`, "ok");
    btnGenerate!.disabled = false;
    updateSteerUI();
    setWorking(false);
    setTimeout(() => boot.hide(), 650);
  } catch (e) {
    console.error(e);
    boot.setLoading(false);
    boot.fail(`load failed · ${(e as Error).message}`);
    setModelBadge("LOAD FAILED", "err");
    setStatus(`model load failed · ${(e as Error).message}`, "err");
    setWorking(false);
  }
}

/* ───────────────────────── generate ───────────────────────── */

const STAGE_LABEL: Record<string, string> = {
  tokenize: "tokenizing prompt",
  "text-encoder": "encoding prompt · CLIP",
  unet: "denoising · 1 step",
  probe: "harvesting attention",
  vae: "decoding pixels",
  done: "done",
};

async function generate(): Promise<void> {
  if (generating) return;
  if (steerBusy) {
    setGenStatus("A steering render is in flight — wait for it to finish.", "busy");
    return;
  }
  if (!pipeline || !store.state.modelLoaded) {
    if (IS_MOCK) {
      setGenStatus(
        "Mock mode uses synthetic activations only. Open the normal app (without ?mock=1) and load the network to generate.",
        "err",
      );
    } else {
      setGenStatus("Network not loaded — click Load SD-Turbo in the first-run panel.", "err");
      setStatus("network not loaded · open the loader", "err");
      boot.show();
    }
    return;
  }
  const prompt = promptInput.value.trim();
  if (!prompt) {
    setGenStatus("Enter a prompt.", "err");
    promptInput.focus();
    return;
  }
  const seed = Math.max(0, Math.floor(Number(seedInput?.value ?? 0) || 0));
  generating = true;
  setWorking(true);
  imageStage?.classList.add("rendering");
  btnGenerate!.disabled = true;
  updateSteerUI();
  btnTrainSom!.disabled = true;
  setModelBadge("GENERATING", "busy");
  setGenStatus(`${STAGE_LABEL.tokenize}…`, "busy");
  setStatus(`running · seed ${seed} · ${prompt.slice(0, 90)}`, "busy");
  const t0 = performance.now();
  try {
    const a = await pipeline.generate(prompt, seed, (s) => {
      const label = STAGE_LABEL[s.stage] ?? s.stage;
      setGenStatus(`${label}${s.ms ? ` · ${fmt(s.ms)}` : ""}…`, "busy");
      setStatus(`${label}${s.ms ? ` · ${fmt(s.ms)}` : ""}`, "busy");
    });
    store.setActivations(a);
    baseActivations = a;
    editedActivations = null;
    volume.setComparison(a, null);
    editLayer = -1;
    displayMode = "original";
    paintOn = false;
    steerSeq++;
    paint.setEnabled(false);
    paint.reset();
    paintCanvas.style.opacity = "0.28";
    compareDiff = false;
    if (compareDiffEl) compareDiffEl.checked = false;
    comparePct = 50;
    if (compareRange) compareRange.value = "50";
    if (compareRow) compareRow.hidden = true;
    if (compareDivider) compareDivider.hidden = true;
    if (dataModeEl) dataModeEl.hidden = true;
    if (btnSteerReset) btnSteerReset.disabled = true;
    setDataButtons();
    setSteerStatus("original");
    sitePoint = null;
    if (siteMarker) siteMarker.hidden = true;
    fillOverlayLayers(a);
    paint.setRes(64);
    const firstToken = a.tokens[store.state.primary];
    paint.setColor(firstToken?.color ?? "#6ee7ff");
    updateSteerUI();
    refreshProfile();
    renderImages();
    setTimings(a.timings);
    setPerf(totalMs(a));
    setTokenCount(a.tokens.length);
    lastRenderedSeed = seed;
    const currentSeed = Math.max(0, Math.floor(Number(seedInput?.value ?? 0) || 0));
    const changed = currentSeed !== seed;
    setGenStatus(
      `rendered in ${fmt(totalMs(a) ?? performance.now() - t0)} · seed ${seed} · ${a.tokens.length} concepts × ${a.layers.length} layers` +
        (changed ? " · seed field changed — click Generate again" : ""),
      "idle",
    );
    setStatus(
      `render complete · seed ${seed}${changed ? ` · field now ${currentSeed}, not yet rendered` : ""} · ${a.tokens.length} concepts · ${a.layers.length} probed layers · ${fmt(totalMs(a) ?? 0)}`,
      "ok",
    );
    setModelBadge("NETWORK READY", "ok");
    window.setTimeout(() => void buildSom(store.state.somMode), 220);
  } catch (e) {
    console.error(e);
    const msg = (e as Error).message || String(e);
    setGenStatus(`generation failed · ${msg}`, "err");
    setStatus(`generation failed · ${msg}`, "err");
    setModelBadge("ERROR", "err");
  } finally {
    generating = false;
    setWorking(false);
    imageStage?.classList.remove("rendering");
    btnGenerate!.disabled = !store.state.modelLoaded;
    btnTrainSom!.disabled = !store.state.activations;
  }
}

/* ───────────────────────── SOM ───────────────────────── */

async function buildSom(mode = store.state.somMode): Promise<void> {
  const a = store.state.activations;
  if (!a) return;
  const source = a === editedActivations ? "edited" : "original";
  const job = ++somJob;
  if (somStatus) somStatus.textContent = mode === "neuron" ? "training neurons…" : "training positions…";
  if (btnTrainSom) btnTrainSom.disabled = true;
  try {
    const req = buildSomRequest(a, mode);
    const res: SomResult = await trainSom(req, (p) => {
      if (job !== somJob || !somStatus) return;
      somStatus.textContent = `${p.stage} ${Math.round(p.fraction * 100)}%`;
    });
    if (job !== somJob) return;
    const stop = /^(a|an|the|in|on|of|at|and|or|with|to|for|is|are|by|from)$/i;
    let bestCell = -1;
    let bestScore = -1;
    for (let i = 0; i < res.counts.length; i++) {
      if (res.counts[i] < 2) continue;
      const word = a.tokens[res.dominant[i]]?.text.replace(/[^\p{L}]/gu, "") ?? "";
      if (stop.test(word)) continue;
      const score = res.counts[i] * (0.5 + res.purity[i]);
      if (score > bestScore) {
        bestScore = score;
        bestCell = i;
      }
    }
    if (bestCell < 0) {
      for (let i = 0; i < res.counts.length; i++) {
        if (res.counts[i] > bestScore) {
          bestScore = res.counts[i];
          bestCell = i;
        }
      }
    }
    store.set({ som: res, selectedCell: bestCell, hoveredCell: -1 });
    if (inspectorId) inspectorId.textContent = bestCell >= 0 ? `cell ${bestCell}` : "—";
    if (somStatus) somStatus.textContent = `${res.nNeurons.toLocaleString()} units · ${Math.round(res.ms)} ms · ${source}`;
    somEl.parentElement?.classList.add("has-map");
  } catch (e) {
    console.error(e);
    if (job !== somJob) return;
    if (somStatus) somStatus.textContent = "map failed";
    setStatus(`SOM failed · ${(e as Error).message}`, "err");
  } finally {
    if (job === somJob) btnTrainSom!.disabled = !store.state.activations;
  }
}

/* ───────────────────────── state → views ───────────────────────── */

store.subscribe((s, changed) => {
  if (changed.has("activations")) {
    const a = s.activations;
    volume.setActivations(a);
    matrix.setActivations(a);
    layerRail.setLayers(a?.layers.map((l) => l.info) ?? []);
    layerRail.setActive(s.selectedLayer);
    if (a) {
      imageStage?.classList.add("has-image");
      if (btnSaveImage) btnSaveImage.disabled = false;
      setTokenCount(a.tokens.length);
      const token = a.tokens[s.primary];
      paint.setColor(token?.color ?? "#6ee7ff");
    } else {
      imageStage?.classList.remove("has-image");
      if (btnSaveImage) btnSaveImage.disabled = true;
    }
    somEl.parentElement?.classList.toggle("has-map", !!s.som);
    if (!s.som && inspectorEl) clearInspector(inspectorEl);
    renderImages();
    updateSteerUI();
  }
  if (changed.has("activations") || changed.has("primary") || changed.has("selected")) {
    const a = s.activations;
    if (tokenList) {
      renderConceptChips(tokenList, a?.tokens ?? [], s.selected, s.primary, (i, add) => store.selectConcept(i, add), a?.attentionShare);
    }
    volume.setConcept(s.primary);
    matrix.setPrimary(s.primary);
    if (a && s.primary >= 0) {
      const t = a.tokens[s.primary];
      if (hudToken) hudToken.textContent = `${t.text} · token ${t.index} · ${a.layers.length} layers`;
      if (hudDot) {
        hudDot.style.background = t.color;
        hudDot.style.color = t.color;
      }
      layerRail.setWeights(conceptLayerMeans(a, s.primary));
      paint.setColor(t.color);
    } else {
      if (hudToken) hudToken.textContent = "no concept selected";
      layerRail.setWeights(null);
    }
    updateVolumeModeLabel();
    refreshProfile();
    redrawOverlay();
    updateSteerUI();
    refreshInspector();
    if (changed.has("primary") && paintOn && editedActivations) scheduleSteer(220);
  }
  if (changed.has("selectedLayer")) {
    volume.setLayer(s.selectedLayer);
    matrix.setLayer(s.selectedLayer);
    layerRail.setActive(s.selectedLayer);
    redrawOverlay();
    updateSteerUI();
    refreshInspector();
  }
  if (changed.has("som")) {
    volume.setSom(s.som);
    somView.setResult(s.som, s.activations?.tokens ?? []);
    if (s.som && s.activations) renderSomLegend(somLegend!, s.som, s.activations.tokens);
    else if (somLegend) somLegend.innerHTML = "";
    somEl.parentElement?.classList.toggle("has-map", !!s.som);
    refreshInspector();
  }
  if (changed.has("viewMode")) volume.setMode(s.viewMode);
  if (changed.has("selectedCell") || changed.has("hoveredCell")) {
    somView.setSelected(s.selectedCell);
    somView.setHovered(s.hoveredCell);
    refreshInspector();
  }
});

/* ───────────────────────── events ───────────────────────── */

btnGenerate?.addEventListener("click", () => void generate());
btnRandomSeed?.addEventListener("click", () => {
  if (seedInput) {
    seedInput.value = String(Math.floor(Math.random() * 1_000_000));
    seedInput.dispatchEvent(new Event("input", { bubbles: true }));
  }
});
seedInput?.addEventListener("input", () => {
  if (generating || !store.state.activations || lastRenderedSeed == null) return;
  const v = Math.max(0, Math.floor(Number(seedInput.value) || 0));
  if (v !== lastRenderedSeed) {
    setGenStatus(`Seed ${v} — click Generate to render it (currently showing seed ${lastRenderedSeed}).`, "idle");
  } else {
    setGenStatus(`Seed ${v} matches the image currently on screen.`, "idle");
  }
});
seedInput?.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    seedInput?.blur();
    void generate();
  }
});
promptInput?.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    e.preventDefault();
    void generate();
  }
});
promptInput?.addEventListener("input", () => {
  setTokenCount(promptInput.value.trim().split(/\s+/).filter(Boolean).length);
});

overlayToggle?.addEventListener("change", redrawOverlay);
overlayOpacity?.addEventListener("input", redrawOverlay);
overlayLayer?.addEventListener("change", () => {
  const v = overlayLayer.value === "auto" ? -1 : Number(overlayLayer.value);
  focusLayer(v);
});

btnPaint?.addEventListener("click", () => {
  if (!btnPaint || btnPaint.disabled) return;
  paintOn = !paintOn;
  paint.setEnabled(paintOn);
  if (paintOn) {
    if (overlayToggle) overlayToggle.checked = true;
    const layer = store.state.selectedLayer;
    if (layer >= 0 && overlayLayer) overlayLayer.value = String(layer);
    const token = store.state.activations?.tokens[store.state.primary];
    paint.setColor(token?.color ?? "#6ee7ff");
    paint.setBrush(Number(steerBrush?.value ?? 6) / 100);
    paintCanvas.style.opacity = "0.85";
    setSteerStatus(
      `paint on · draw on 02 / RENDER · ${layerInfo()?.label ?? "select a layer"} · ${steerBrush?.value ?? 6}% brush`,
    );
    renderImages();
    imageStage?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  } else {
    paintCanvas.style.opacity = "0.28";
    setSteerStatus(editedActivations ? "edited · paint off" : "original");
  }
  updateSteerUI();
});

steerBrush?.addEventListener("input", () => {
  paint.setBrush(Number(steerBrush.value) / 100);
  if (paintOn) {
    setSteerStatus(
      `paint on · draw on 02 / RENDER · ${layerInfo()?.label ?? "layer"} · ${steerBrush.value}% brush`,
    );
  }
});

steerStrength?.addEventListener("input", () => {
  if (paintOn && paint.hasPaint()) scheduleSteer(240);
});
steerMode?.addEventListener("change", () => {
  if (paintOn && paint.hasPaint()) scheduleSteer(140);
});
steerAllEl?.addEventListener("change", () => {
  if (paintOn && paint.hasPaint()) scheduleSteer(140);
});

btnSteerReset?.addEventListener("click", () => {
  resetSteer(true);
  setSteerStatus("original · edit cleared");
});

compareRange?.addEventListener("input", () => {
  comparePct = Math.max(0, Math.min(100, Number(compareRange.value)));
  renderImages();
});
compareDiffEl?.addEventListener("change", () => {
  compareDiff = compareDiffEl.checked;
  renderImages();
});

dataModeEl?.addEventListener("click", (e) => {
  const btn = (e.target as HTMLElement).closest<HTMLButtonElement>("[data-data]");
  if (!btn || !editedActivations || !baseActivations) return;
  displayMode = btn.dataset.data === "original" ? "original" : "edited";
  setDataButtons();
  store.set({ activations: displayMode === "edited" ? editedActivations : baseActivations });
  setSteerStatus(displayMode === "edited" ? "viewing edited slices" : "viewing original slices");
});

btnSaveImage?.addEventListener("click", () => {
  const a =
    displayMode === "edited"
      ? (editedActivations ?? baseActivations)
      : (baseActivations ?? editedActivations);
  if (!a) return;
  const canvas = compositeForExport(a, overlayState());
  canvas.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `meesa-neuron-atlas-${a.seed}-${displayMode === "edited" ? "steered" : "original"}-${Date.now()}.png`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }, "image/png");
});

viewModeEl?.addEventListener("click", (e) => {
  const btn = (e.target as HTMLElement).closest<HTMLButtonElement>("[data-mode]");
  if (!btn) return;
  const mode = btn.dataset.mode as ViewMode;
  store.set({ viewMode: mode });
  viewModeEl.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
  if (mode === "cloud" && !store.state.som && store.state.activations) void buildSom(store.state.somMode);
});

overlayModeEl?.addEventListener("change", () => {
  overlayMode = (overlayModeEl.value as OverlayMode) || "concept";
  redrawOverlay();
});

volumeLensEl?.addEventListener("change", () => {
  volumeLens = (volumeLensEl.value as VolumeLens) || "concept";
  volume.setLens(volumeLens);
  updateVolumeModeLabel();
  updateSteerUI();
});

btnRoutes?.addEventListener("click", () => {
  routesOn = !routesOn;
  volume.setRoutes(routesOn);
  btnRoutes.classList.toggle("active", routesOn);
  btnRoutes.setAttribute("aria-pressed", routesOn ? "true" : "false");
});

btnLayerSheet?.addEventListener("click", () => {
  const a = store.state.activations ?? baseActivations;
  if (!a || store.state.primary < 0) {
    setStatus("select a prompt token first", "err");
    return;
  }
  layerSheet.open(a, store.state.primary, store.state.selectedLayer, (layer) => focusLayer(layer));
});

btnHeadSheet?.addEventListener("click", () => {
  const a = store.state.activations ?? baseActivations;
  const layer = store.state.selectedLayer;
  if (!a || store.state.primary < 0) {
    setStatus("select a prompt token first", "err");
    return;
  }
  if (layer < 0) {
    setStatus("select a cross-attention layer first", "err");
    return;
  }
  headSheet.open(a, store.state.primary, layer);
});

matrixModeEl?.addEventListener("click", (e) => {
  const btn = (e.target as HTMLElement).closest<HTMLButtonElement>("[data-matrix]");
  if (!btn) return;
  matrixMode = (btn.dataset.matrix as MatrixMode) || "layers";
  matrix.setMode(matrixMode);
  matrixCanvas.style.height = matrixMode === "coactivation" ? "200px" : "92px";
  matrixModeEl.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
  if (matrixTitle) matrixTitle.textContent = matrixMode === "coactivation" ? "TOKEN × TOKEN" : "TOKEN × LAYER";
  const hint = $("matrixHint");
  if (hint) {
    hint.textContent =
      matrixMode === "coactivation"
        ? "spatial similarity · click a row to isolate"
        : "mean attention · click a cell to focus";
  }
});

function setInspectorButtons(): void {
  inspectorModeEl?.querySelectorAll("button").forEach((b) => {
    const mode = (b as HTMLButtonElement).dataset.inspector;
    b.classList.toggle("active", mode === inspectorMode);
  });
}

inspectorModeEl?.addEventListener("click", (e) => {
  const btn = (e.target as HTMLElement).closest<HTMLButtonElement>("[data-inspector]");
  if (!btn) return;
  inspectorMode = btn.dataset.inspector === "site" ? "site" : "som";
  setInspectorButtons();
  if (inspectorMode === "site" && !sitePoint) {
    sitePickOn = true;
    btnSitePick?.classList.add("active");
    setStatus("click the render to inspect a site", "idle");
  }
  refreshInspector();
});

btnSitePick?.addEventListener("click", () => {
  sitePickOn = !sitePickOn;
  btnSitePick.classList.toggle("active", sitePickOn);
  imageStage?.classList.toggle("site-pick", sitePickOn);
  setStatus(sitePickOn ? "site probe on · click the render" : "site probe off", "idle");
  if (sitePickOn) {
    inspectorMode = "site";
    setInspectorButtons();
    refreshInspector();
  }
});

btnRotate?.addEventListener("click", () => {
  rotate = !rotate;
  volume.setRotation(rotate);
  btnRotate.classList.toggle("active", rotate);
  btnRotate.textContent = rotate ? "orbit" : "paused";
});

btnResetView?.addEventListener("click", () => volume.resetView());

$("volumeCanvas")?.addEventListener("click", () => {
  if (!paintOn) return;
  setSteerStatus("draw on the 02 / RENDER image (left), not the 3D view", "err");
  imageStage?.animate(
    [
      { boxShadow: "0 0 0 2px rgba(110, 231, 255, 0.75)" },
      { boxShadow: "0 0 0 0 rgba(110, 231, 255, 0)" },
    ],
    { duration: 750, easing: "ease-out" },
  );
});

btnTrainSom?.addEventListener("click", () => void buildSom(store.state.somMode));
somTarget?.addEventListener("change", () => {
  const mode = somTarget.value as "neuron" | "spatial";
  store.set({ somMode: mode, som: null, selectedCell: -1, hoveredCell: -1 });
  void buildSom(mode);
});
somUmatrix?.addEventListener("change", () => somView.setUmatrix(somUmatrix.checked));

btnInfo?.addEventListener("click", () => infoEl?.classList.remove("hidden"));
btnInfoClose?.addEventListener("click", () => infoEl?.classList.add("hidden"));
infoEl?.addEventListener("click", (e) => {
  if (e.target === infoEl) infoEl?.classList.add("hidden");
});

imageStage?.addEventListener("click", (e) => {
  if (!baseActivations || imageStage?.classList.contains("rendering") || paintOn) return;
  if (sitePickOn) {
    const rect = imageStage.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) return;
    sitePoint = {
      x: Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
    };
    if (siteMarker) {
      siteMarker.hidden = false;
      siteMarker.style.left = `${sitePoint.x * 100}%`;
      siteMarker.style.top = `${sitePoint.y * 100}%`;
    }
    inspectorMode = "site";
    setInspectorButtons();
    refreshInspector();
    return;
  }
  lightboxEl?.classList.remove("hidden");
  renderLightbox();
});
$("btnLightboxClose")?.addEventListener("click", () => lightboxEl?.classList.add("hidden"));
lightboxEl?.addEventListener("click", (e) => {
  if (e.target === lightboxEl) lightboxEl?.classList.add("hidden");
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    infoEl?.classList.add("hidden");
    lightboxEl?.classList.add("hidden");
  }
});

window.addEventListener("resize", () => {
  volume.resize();
  matrix.resize();
  somView.resize();
  paint.resize();
  profile?.resize();
});

/* ───────────────────────── boot ───────────────────────── */

async function bootApp(): Promise<void> {
  setTokenCount(promptInput.value.trim().split(/\s+/).filter(Boolean).length);
  infoEl?.classList.add("hidden");
  lightboxEl?.classList.add("hidden");
  await detectGpu();
  if (IS_MOCK) {
    const { makeMockActivations } = await import("./dev/mock");
    const a = makeMockActivations();
    store.set({ modelLoaded: true, phase: "ready", backend: "webgpu", loadFraction: 1 });
    store.setActivations(a);
    baseActivations = a;
    volume.setComparison(a, null);
    fillOverlayLayers(a);
    paint.setRes(64);
    paint.setColor(a.tokens[store.state.primary]?.color ?? "#6ee7ff");
    updateSteerUI();
    refreshProfile();
    renderImages();
    setModelBadge("MOCK DATA", "ok");
    setStatus("mock activations · development mode", "ok");
    setGenStatus("Mock mode: attention is synthetic. Load models for real probes.", "idle");
    setTimings(a.timings);
    setPerf(totalMs(a));
    btnGenerate!.disabled = true;
    boot.markReady("mock");
    boot.hide();
    setStatus("mock mode · synthetic activations", "ok");
    setGenStatus("Mock mode: synthetic activations only. Open the normal app to generate.", "idle");
    window.setTimeout(() => void buildSom("neuron"), 300);
    return;
  }
  setStatus("checking backend · prepare the network to begin", "idle");
  setGenStatus("Network not loaded. Prepare the weights to begin.", "idle");
  // Auto-open is the default; the boot card is the first screen.
  boot.setStatus("ready to download · ~2.4 GB · cached after first run");
  updateSteerUI();
}

void bootApp();
