/**
 * Site inspector: what does the prompt attend to at one image location?
 *
 * The caller passes a normalized image point (0..1 on both axes) plus either a
 * probe index or -1 for "all layers". The panel ranks prompt tokens by their
 * attention at that site and shows a per-layer profile of the site's total
 * normalized prompt mass.
 *
 * Data notes
 * ----------
 * - Probe tensors are token-major, so a site sample is a bilinear lookup inside
 *   each concept slice. Bilinear matches the overlay's image-space sampling.
 * - `layer >= 0`: token values are raw attention in that layer. `layer = -1`:
 *   the site is mapped into every layer's own resolution and the raw values are
 *   averaged across layers, as specified for the aggregate view.
 * - Real probes renormalize every spatial site over prompt tokens, so the raw
 *   per-site token mass is ~1 in every layer. A raw "total attention" profile
 *   would therefore be flat. The profile instead sums each token's p99.5-
 *   normalized value at the site (the same normalization the volume, matrix and
 *   overlay use), which preserves the per-layer intensity differences. The
 *   percentile maxima are cached per ActivationSet, so repeated renders only
 *   sample the tensors and never re-sort full slices.
 */

import type { ActivationSet, ConceptToken } from "../types";
import { tokenColor } from "../palette";
import "./siteInspector.css";

export interface SitePoint {
  /** Normalized image coordinate, 0..1 from the left. */
  x: number;
  /** Normalized image coordinate, 0..1 from the top. */
  y: number;
}

export interface SiteInspectorArgs {
  activations: ActivationSet;
  original: ActivationSet | null;
  site: SitePoint;
  /** Probe index, or -1 for all layers. */
  layer: number;
}

const TOP_ROWS = 10;
const SITE_PERCENTILE = 0.995;

/* ── tiny DOM helpers ─────────────────────────────────────────────────────── */

function make<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function clamp01(value: number): number {
  return value < 0 ? 0 : value > 1 ? 1 : value;
}

function tokenText(tokens: ConceptToken[], index: number): string {
  return tokens[index]?.text ?? `concept ${index}`;
}

function tokenHue(tokens: ConceptToken[], index: number): string {
  return tokens[index]?.color ?? tokenColor(index);
}

function formatPercent(share: number): string {
  const pct = share * 100;
  if (!Number.isFinite(pct)) return "0%";
  if (pct >= 10) return `${pct.toFixed(0)}%`;
  if (pct >= 1) return `${pct.toFixed(1)}%`;
  return `${pct.toFixed(2)}%`;
}

function layerLabel(a: ActivationSet, index: number): string {
  return a.layers[index]?.info.label ?? `L${index}`;
}

/* ── tensor sampling ─────────────────────────────────────────────────────── */

/**
 * Bilinear sample of one concept slice. `x`/`y` are normalized image
 * coordinates; pixel centers map to `x * res - 0.5` like the 512px overlay.
 */
function sampleSlice(
  raw: Float32Array,
  offset: number,
  res: number,
  x: number,
  y: number,
): number {
  if (res <= 0 || !Number.isFinite(x) || !Number.isFinite(y)) return 0;
  if (res === 1) return raw[offset] ?? 0;

  const px = clamp01(x) * res - 0.5;
  const py = clamp01(y) * res - 0.5;
  const x0 = Math.max(0, Math.min(res - 1, Math.floor(px)));
  const y0 = Math.max(0, Math.min(res - 1, Math.floor(py)));
  const x1 = Math.min(res - 1, x0 + 1);
  const y1 = Math.min(res - 1, y0 + 1);
  const tx = Math.max(0, Math.min(1, px - x0));
  const ty = Math.max(0, Math.min(1, py - y0));

  const a = raw[offset + y0 * res + x0] ?? 0;
  const b = raw[offset + y0 * res + x1] ?? 0;
  const c = raw[offset + y1 * res + x0] ?? 0;
  const d = raw[offset + y1 * res + x1] ?? 0;
  return (a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty;
}

/** Raw attention of one concept at the site in one probe layer. */
function sampleConcept(
  a: ActivationSet,
  layerIndex: number,
  concept: number,
  site: SitePoint,
): number {
  const probe = a.layers[layerIndex];
  if (!probe) return 0;
  const res = probe.info.res;
  const sites = res * res;
  if (!Number.isFinite(res) || sites <= 0) return 0;
  const offset = concept * sites;
  if (offset + sites > probe.attn.length) return 0;
  return sampleSlice(probe.attn, offset, res, site.x, site.y);
}

/**
 * Per-token attention at the site. With `layer = -1` the site is sampled in
 * every layer's resolution and the raw values are averaged over layers.
 */
function tokenSiteValues(a: ActivationSet, layer: number, site: SitePoint): Float32Array {
  const n = a.tokens.length;
  const out = new Float32Array(n);
  if (n === 0) return out;

  if (layer >= 0) {
    for (let c = 0; c < n; c++) out[c] = sampleConcept(a, layer, c, site);
    return out;
  }

  const layers = a.layers.length;
  if (layers === 0) return out;
  for (let li = 0; li < layers; li++) {
    for (let c = 0; c < n; c++) out[c] += sampleConcept(a, li, c, site);
  }
  const inv = 1 / layers;
  for (let c = 0; c < n; c++) out[c] *= inv;
  return out;
}

/* ── percentile cache + layer profile ────────────────────────────────────── */

const maximaCache = new WeakMap<ActivationSet, Float32Array[]>();

/** p99.5 maximum per concept slice for every layer, cached by activation set. */
function layerMaxima(a: ActivationSet): Float32Array[] {
  const cached = maximaCache.get(a);
  const cacheMatches =
    cached !== undefined &&
    cached.length === a.layers.length &&
    (cached.length === 0 || cached[0].length === a.tokens.length);
  if (cached && cacheMatches) return cached;

  const tokens = a.tokens.length;
  const maxima: Float32Array[] = [];
  for (const probe of a.layers) {
    const res = probe.info.res;
    const sites = Number.isFinite(res) ? res * res : 0;
    const layerMax = new Float32Array(tokens);
    if (sites > 0) {
      for (let c = 0; c < tokens; c++) {
        const offset = c * sites;
        if (offset + sites > probe.attn.length) continue;
        const copy = new Float32Array(sites);
        copy.set(probe.attn.subarray(offset, offset + sites));
        copy.sort();
        const index = Math.min(sites - 1, Math.max(0, Math.floor(sites * SITE_PERCENTILE)));
        layerMax[c] = copy[index] || 1e-6;
      }
    }
    maxima.push(layerMax);
  }
  maximaCache.set(a, maxima);
  return maxima;
}

/**
 * Mean p99.5-normalized prompt attention at the site, per layer. This is the
 * profile shown under the token rows; values are roughly 0..1 before the
 * cross-layer scaling applied at render time.
 */
function siteProfile(
  a: ActivationSet,
  site: SitePoint,
  maxima: Float32Array[],
): Float32Array {
  const out = new Float32Array(a.layers.length);
  const tokens = a.tokens.length;
  if (tokens === 0) return out;

  for (let li = 0; li < a.layers.length; li++) {
    const probe = a.layers[li];
    const res = probe.info.res;
    const sites = res * res;
    if (!Number.isFinite(res) || sites <= 0) continue;
    const maxes = maxima[li];
    let sum = 0;
    for (let c = 0; c < tokens; c++) {
      const offset = c * sites;
      if (offset + sites > probe.attn.length) continue;
      const raw = sampleSlice(probe.attn, offset, res, site.x, site.y);
      const max = maxes?.[c] || 1e-6;
      if (raw > 0) sum += Math.min(1, raw / max);
    }
    out[li] = sum / tokens;
  }
  return out;
}

/* ── rendering ───────────────────────────────────────────────────────────── */

export function renderSiteInspector(el: HTMLElement, args: SiteInspectorArgs): void {
  const { activations } = args;
  const site: SitePoint = {
    x: clamp01(Number.isFinite(args.site?.x) ? args.site.x : 0),
    y: clamp01(Number.isFinite(args.site?.y) ? args.site.y : 0),
  };

  const layerCount = activations.layers.length;
  const requested = Number.isFinite(args.layer) ? Math.trunc(args.layer) : -1;
  const missingLayer = layerCount > 0 && requested >= layerCount && requested >= 0;
  const layer = requested >= 0 && requested < layerCount ? requested : -1;

  // Callers often pass the base set even when it *is* the visible set; in that
  // case a second identical bar series would only add noise.
  const original =
    args.original &&
    args.original !== activations &&
    args.original.layers.length > 0 &&
    args.original.tokens.length > 0
      ? args.original
      : null;

  el.replaceChildren();

  /* header */
  const head = make("div", "site-insp-head");
  const title = make("div", "site-insp-title");
  title.append(
    make("strong", "", `SITE ${site.x.toFixed(2)},${site.y.toFixed(2)}`),
    make("span", "", `· ${layer < 0 ? "all layers" : layerLabel(activations, layer)}`),
  );
  head.append(title);
  el.append(head);

  const sub = make("div", "site-insp-sub");
  sub.textContent =
    layer < 0
      ? `mean of ${layerCount} layers · share of site attention`
      : `layer ${layer + 1}/${layerCount} · share of site attention`;
  el.append(sub);

  if (missingLayer) {
    const warn = make("p", "site-insp-note site-insp-warn");
    warn.textContent = `Layer ${requested} is not probed in this activation set — showing all layers instead.`;
    el.append(warn);
  }

  if (activations.tokens.length === 0) {
    el.append(note("No prompt tokens in this activation set."));
    return;
  }
  if (layerCount === 0) {
    el.append(note("No cross-attention layers are available for this activation set."));
    return;
  }

  /* token rows */
  const values = tokenSiteValues(activations, layer, site);
  let total = 0;
  let maxValue = 0;
  for (let i = 0; i < values.length; i++) {
    const value = values[i];
    if (!Number.isFinite(value) || value <= 0) {
      values[i] = 0;
      continue;
    }
    total += value;
    if (value > maxValue) maxValue = value;
  }

  if (!(total > 1e-9)) {
    el.append(
      note(
        "No prompt attention lands at this site — every token reads zero. Pick a site over an attended region or try another layer.",
      ),
    );
    return;
  }

  const order: number[] = [];
  for (let i = 0; i < values.length; i++) {
    if (values[i] > 0) order.push(i);
  }
  order.sort((a, b) => values[b] - values[a]);
  const visible = order.slice(0, TOP_ROWS);
  const scale = Math.max(1e-9, maxValue);

  const rowsHead = make("div", "site-insp-sub site-insp-rows-head");
  rowsHead.textContent =
    order.length > TOP_ROWS
      ? `tokens · top ${TOP_ROWS} of ${order.length}`
      : `tokens · ${order.length} active`;
  el.append(rowsHead);

  const rows = make("div", "site-insp-rows");
  for (const index of visible) {
    const value = values[index];
    const share = value / total;
    const label = tokenText(activations.tokens, index);

    const row = make("div", "site-insp-row");
    row.style.setProperty("--tok", tokenHue(activations.tokens, index));
    row.title = `${label} · ${formatPercent(share)} of site attention`;

    const dot = make("i", "site-insp-dot");
    dot.setAttribute("aria-hidden", "true");

    const name = make("span", "site-insp-token", label);
    name.title = label;

    const pct = make("span", "site-insp-pct", formatPercent(share));

    const track = make("span", "site-insp-track");
    track.setAttribute("aria-hidden", "true");
    const fill = make("i", "site-insp-fill");
    fill.style.width = `${Math.min(100, (value / scale) * 100).toFixed(2)}%`;
    track.append(fill);

    row.append(dot, name, pct, track);
    rows.append(row);
  }
  el.append(rows);

  /* layer profile */
  const maxima = layerMaxima(activations);
  const profile = siteProfile(activations, site, maxima);
  const originalProfile = original ? siteProfile(original, site, layerMaxima(original)) : null;

  let profileMax = 0;
  for (let i = 0; i < profile.length; i++) {
    if (Number.isFinite(profile[i])) profileMax = Math.max(profileMax, profile[i]);
  }
  if (originalProfile) {
    for (let i = 0; i < originalProfile.length; i++) {
      if (Number.isFinite(originalProfile[i])) {
        profileMax = Math.max(profileMax, originalProfile[i]);
      }
    }
  }

  const section = make("div", "site-insp-profile");
  const profileHead = make("div", "site-insp-sub");
  profileHead.textContent = "layer profile · site mass";
  section.append(profileHead);

  const chart = make("div", "site-insp-chart");
  chart.style.setProperty("--si-cols", String(Math.max(1, layerCount)));

  let hasOriginalBar = false;
  for (let li = 0; li < layerCount; li++) {
    const col = make(
      "div",
      li === layer ? "site-insp-col site-insp-active" : "site-insp-col",
    );
    const pair = make("div", "site-insp-pair");
    const fullLabel = layerLabel(activations, li);

    if (originalProfile && original && li < originalProfile.length && original.layers[li]) {
      const originalValue = Math.max(0, originalProfile[li]);
      const originalBar = make("i", "site-insp-bar site-insp-bar-original");
      originalBar.style.height = `${
        profileMax > 1e-9 ? (originalValue / profileMax) * 100 : 0
      }%`;
      if (originalValue > 0) originalBar.style.minHeight = "1px";
      originalBar.title = `${fullLabel} · original ${originalValue.toFixed(3)}`;
      pair.append(originalBar);
      hasOriginalBar = true;
    }

    const currentValue = Math.max(0, profile[li]);
    const bar = make("i", "site-insp-bar site-insp-bar-current");
    bar.style.height = `${profileMax > 1e-9 ? (currentValue / profileMax) * 100 : 0}%`;
    if (currentValue > 0) bar.style.minHeight = "1px";
    bar.title = `${fullLabel} · ${currentValue.toFixed(3)}`;
    pair.append(bar);

    const colLabel = make("span", "site-insp-col-label", fullLabel);
    colLabel.title = fullLabel;
    col.append(pair, colLabel);
    chart.append(col);
  }
  section.append(chart);

  if (hasOriginalBar) {
    const legend = make("div", "site-insp-legend");
    const currentItem = make("span");
    currentItem.append(
      make("i", "site-insp-legend-current"),
      make("span", "", "edited"),
    );
    const originalItem = make("span");
    originalItem.append(
      make("i", "site-insp-legend-original"),
      make("span", "", "original"),
    );
    legend.append(currentItem, originalItem);
    section.append(legend);
  }

  const foot = make("p", "site-insp-foot");
  foot.textContent =
    "Bars: mean p99.5-normalized token attention at this site per layer, scaled to the strongest layer.";
  section.append(foot);
  el.append(section);
}

function note(text: string): HTMLParagraphElement {
  const node = make("p", "site-insp-note");
  node.textContent = text;
  return node;
}
