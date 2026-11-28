/** DOM renderer for the SOM cell inspector and concept legend. */
import type { ActivationSet, ConceptToken, SomResult } from "../types";
import { layerColor, tokenColor } from "../palette";

const LAYER_SLOTS = 16;

function make<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  return node;
}

function tokenLabel(
  tokens: ConceptToken[],
  index: number,
): string {
  return tokens[index]?.text ?? `concept ${index}`;
}

function tokenColorFor(tokens: ConceptToken[], index: number): string {
  return tokens[index]?.color ?? tokenColor(index);
}

function blockShares(
  result: SomResult,
  activations: ActivationSet,
  cell: number,
): Record<"down" | "mid" | "up", number> {
  const totals: Record<"down" | "mid" | "up", number> = {
    down: 0,
    mid: 0,
    up: 0,
  };
  const layers = activations.layers;
  for (let li = 0; li < layers.length; li++) {
    const slot = Math.min(li, LAYER_SLOTS - 1);
    const value = result.layerMix[cell * LAYER_SLOTS + slot] || 0;
    const block = layers[li]?.info?.block;
    if (block === "down" || block === "mid" || block === "up") {
      totals[block] += value;
    }
  }
  return totals;
}

function blockSummary(
  result: SomResult,
  activations: ActivationSet,
  cell: number,
): string {
  const totals = blockShares(result, activations, cell);
  const ranked = (["down", "mid", "up"] as const)
    .filter((block) => totals[block] >= 0.12)
    .sort((a, b) => totals[b] - totals[a]);
  if (ranked.length === 0) return "";
  if (ranked.length === 1) return ` across ${ranked[0]} blocks`;
  if (ranked.length === 2) return ` across ${ranked[0]} and ${ranked[1]} blocks`;
  return ` across ${ranked[0]}, ${ranked[1]} and ${ranked[2]} blocks`;
}

function sampleIndices(
  result: SomResult,
  cell: number,
  limit: number,
): number[] {
  const n = result.nNeurons;
  let matches = 0;
  for (let i = 0; i < n; i++) {
    if (result.assignments[i] === cell) matches++;
  }
  if (matches === 0) return [];

  const target = Math.min(limit, matches);
  const stride = matches / target;
  const picks: number[] = [];
  let seen = 0;
  for (let i = 0; i < n && picks.length < target; i++) {
    if (result.assignments[i] !== cell) continue;
    if (seen === Math.floor((picks.length + 0.5) * stride)) picks.push(i);
    seen++;
  }
  // Rounding can skip a target; fill any remainder from the start.
  if (picks.length < target) {
    for (let i = 0; i < n && picks.length < target; i++) {
      if (result.assignments[i] === cell && !picks.includes(i)) picks.push(i);
    }
  }
  return picks;
}

function unitLabel(
  result: SomResult,
  activations: ActivationSet,
  index: number,
): string {
  const layerIndex = result.layerOf[index];
  const unit = result.unitOf[index];
  const info = activations.layers[layerIndex]?.info;
  const label = info?.label ?? `L${layerIndex}`;
  if (result.mode === "spatial") {
    const res = info?.res ?? 0;
    const x = res > 0 ? unit % res : unit;
    const y = res > 0 ? Math.floor(unit / res) : 0;
    return `${label}·p${x},${y}`;
  }
  return `${label}·ch${unit}`;
}

export function renderInspector(
  el: HTMLElement,
  args: { result: SomResult; activations: ActivationSet; cell: number },
): void {
  const { result, activations, cell } = args;
  el.replaceChildren();

  const cells = result.grid * result.grid;
  if (!Number.isFinite(cell) || cell < 0 || cell >= cells) {
    const note = make("p", "empty-note");
    note.textContent = "No cell selected.";
    el.append(note);
    return;
  }

  const grid = result.grid;
  const gx = cell % grid;
  const gy = Math.floor(cell / grid);
  const count = result.counts[cell] || 0;
  const purity = count > 0 ? result.purity[cell] : 0;
  const dominant = result.dominant[cell] || 0;
  const tokens = activations.tokens;
  const unitsWord = result.mode === "spatial" ? "sites" : "neurons";

  const title = make("div", "insp-title");
  const strong = make("strong");
  strong.textContent = `Cell ${gx},${gy}`;
  const idSpan = make("span");
  idSpan.textContent = `#${cell} · ${count} ${unitsWord}`;
  title.append(strong, idSpan);
  el.append(title);

  const sub = make("div", "insp-sub");
  sub.textContent =
    count > 0
      ? `purity ${Math.round(purity * 100)}% · dominant "${tokenLabel(tokens, dominant)}"`
      : "empty cell";
  el.append(sub);

  if (count === 0) {
    const note = make("p", "empty-note");
    note.textContent =
      "No units landed in this cell. Inspect a neighbouring area or retrain the map.";
    el.append(note);
    return;
  }

  // ── top concepts ────────────────────────────────────────────────────────
  const nTokens = result.nTokens;
  const scores: Array<{ index: number; value: number }> = [];
  for (let t = 0; t < nTokens; t++) {
    scores.push({
      index: t,
      value: result.cellConcepts[cell * nTokens + t] || 0,
    });
  }
  scores.sort((a, b) => b.value - a.value);

  const bars = make("div", "bars");
  for (const entry of scores.slice(0, 5)) {
    const row = make("div", "bar-row");
    row.style.setProperty("--tok", tokenColorFor(tokens, entry.index));

    const label = make("span", "lbl");
    label.textContent = tokenLabel(tokens, entry.index);
    label.title = tokenLabel(tokens, entry.index);

    const track = make("span", "track");
    const fill = make("span", "fill");
    fill.style.width = `${Math.max(0, Math.min(1, entry.value)) * 100}%`;
    track.append(fill);

    const value = make("span", "val");
    value.textContent = entry.value.toFixed(2);

    row.append(label, track, value);
    bars.append(row);
  }
  el.append(bars);

  // ── layer mix ───────────────────────────────────────────────────────────
  const mix = make("div", "layer-mix");
  const mixTitle: string[] = [];
  for (let slot = 0; slot < LAYER_SLOTS; slot++) {
    const value = result.layerMix[cell * LAYER_SLOTS + slot] || 0;
    if (value <= 0.001) continue;
    const segment = make("i");
    segment.style.width = `${(value * 100).toFixed(2)}%`;
    segment.style.background = layerColor(slot);
    mix.append(segment);
    mixTitle.push(`${Math.round(value * 100)}% · layer ${slot}`);
  }
  if (mix.childElementCount === 0) {
    const segment = make("i");
    segment.style.width = "100%";
    segment.style.background = "#172033";
    mix.append(segment);
  }
  mix.title = mixTitle.length > 0 ? mixTitle.join(" / ") : "no layer data";
  el.append(mix);

  const layerNote = make("div", "insp-sub");
  const shares = blockShares(result, activations, cell);
  const shareParts: string[] = [];
  for (const block of ["down", "mid", "up"] as const) {
    if (shares[block] >= 0.01) {
      shareParts.push(`${Math.round(shares[block] * 100)}% ${block}`);
    }
  }
  layerNote.textContent =
    shareParts.length > 0 ? `layer mix · ${shareParts.join(" · ")}` : "layer mix";
  el.append(layerNote);

  // ── representative units ────────────────────────────────────────────────
  const sampleHead = make("div", "insp-sub");
  sampleHead.textContent = `sample ${unitsWord}`;
  el.append(sampleHead);

  const list = make("div", "neuron-list");
  for (const index of sampleIndices(result, cell, 8)) {
    const pill = make("span", "neuron-pill");
    pill.textContent = unitLabel(result, activations, index);
    pill.title = `neuron ${index}`;
    list.append(pill);
  }
  el.append(list);

  // ── plain-language description ──────────────────────────────────────────
  const sentence = make("p", "empty-note");
  const dense =
    purity >= 0.55
      ? "Concept-dense region"
      : purity >= 0.35
        ? "Partially mixed region"
        : "Diffuse region";
  sentence.textContent = `${dense} dominated by "${tokenLabel(
    tokens,
    dominant,
  )}"${blockSummary(result, activations, cell)}.`;
  el.append(sentence);
}

export function renderSomLegend(
  el: HTMLElement,
  result: SomResult,
  tokens: ConceptToken[],
): void {
  el.replaceChildren();
  const cells = result.grid * result.grid;
  const counts = new Uint32Array(Math.max(1, result.nTokens));

  for (let cell = 0; cell < cells; cell++) {
    if (result.counts[cell] === 0) continue;
    const dominant = result.dominant[cell];
    if (dominant < counts.length) counts[dominant]++;
  }

  const order: number[] = [];
  for (let i = 0; i < counts.length; i++) {
    if (counts[i] > 0) order.push(i);
  }
  order.sort((a, b) => counts[b] - counts[a]);

  for (const index of order.slice(0, 10)) {
    const chip = make("span", "legend-chip");
    chip.style.setProperty("--tok", tokenColorFor(tokens, index));
    chip.title = `${tokenLabel(tokens, index)} · ${counts[index]} cells`;

    const dot = make("i");
    const text = make("span");
    text.textContent = `${tokenLabel(tokens, index)} ${counts[index]}`;
    chip.append(dot, text);
    el.append(chip);
  }
}

export function clearInspector(el: HTMLElement): void {
  const note = document.createElement("p");
  note.className = "empty-note";
  note.textContent =
    "Hover or click a map cell to inspect its neurons, their top concepts, and where they live in the network.";
  el.replaceChildren(note);
}
