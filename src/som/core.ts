/**
 * Pure, environment-free SOM training core.
 *
 * The web worker and the Node benchmark both call `trainSomCore`, so nothing in
 * this module may touch DOM or worker globals. Everything is deterministic for
 * a given request: the PCA seed, weight initialisation, sample shuffling and
 * learning-rate schedule all derive from fixed seeds.
 */
import type { SomRequest, SomResult } from "../types";

export interface SomProgress {
  stage: string;
  fraction: number;
}

const LAYER_SLOTS = 16;
const DEFAULT_GRID = 32;
const DEFAULT_EPOCHS = 12;
const MAX_TRAIN_SAMPLES = 7600;
const SEED = 0x51a7c0de;
const EPS = 1e-9;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle(values: Uint32Array, rnd: () => number): void {
  for (let i = values.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    const tmp = values[i];
    values[i] = values[j];
    values[j] = tmp;
  }
}

function normalize(vec: Float64Array): number {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) sum += vec[i] * vec[i];
  const norm = Math.sqrt(sum);
  if (norm > EPS) {
    for (let i = 0; i < vec.length; i++) vec[i] /= norm;
  }
  return norm;
}

/**
 * PCA via covariance power iteration + deflation. `x` must already be
 * standardized row-major [n * d]. Returns `k` unit eigenvectors and their
 * (raw) eigenvalues; `total` is the original trace so ratios can be derived.
 */
function computePca(
  x: Float32Array,
  n: number,
  d: number,
  k: number,
  rnd: () => number,
): { components: Float32Array; variance: Float64Array; total: number } {
  const cov = new Float64Array(d * d);
  for (let i = 0; i < n; i++) {
    const off = i * d;
    for (let a = 0; a < d; a++) {
      const va = x[off + a];
      if (va === 0) continue;
      const row = a * d;
      for (let b = 0; b < d; b++) cov[row + b] += va * x[off + b];
    }
  }

  let total = 0;
  for (let a = 0; a < d; a++) {
    for (let b = 0; b < d; b++) cov[a * d + b] /= n;
    total += cov[a * d + a];
  }

  const components = new Float32Array(k * d);
  const variance = new Float64Array(k);
  const work = new Float64Array(d);

  for (let comp = 0; comp < k; comp++) {
    const v = new Float64Array(d);
    for (let i = 0; i < d; i++) v[i] = rnd() * 2 - 1;
    normalize(v);

    // Power iteration with re-orthogonalisation against earlier components.
    for (let iter = 0; iter < 96; iter++) {
      for (let a = 0; a < d; a++) {
        let sum = 0;
        const row = a * d;
        for (let b = 0; b < d; b++) sum += cov[row + b] * v[b];
        work[a] = sum;
      }
      for (let prev = 0; prev < comp; prev++) {
        let dot = 0;
        const po = prev * d;
        for (let i = 0; i < d; i++) dot += work[i] * components[po + i];
        if (dot !== 0) {
          for (let i = 0; i < d; i++) work[i] -= dot * components[po + i];
        }
      }
      const norm = normalize(work);
      if (norm <= EPS) break;
      v.set(work);
    }

    let lambda = 0;
    for (let a = 0; a < d; a++) {
      let sum = 0;
      const row = a * d;
      for (let b = 0; b < d; b++) sum += cov[row + b] * v[b];
      lambda += v[a] * sum;
    }
    if (!(lambda > 1e-10)) continue;

    // Stable sign: make the largest-magnitude entry positive.
    let best = 0;
    let bestAbs = 0;
    for (let i = 0; i < d; i++) {
      const abs = Math.abs(v[i]);
      if (abs > bestAbs) {
        bestAbs = abs;
        best = i;
      }
    }
    if (v[best] < 0) for (let i = 0; i < d; i++) v[i] = -v[i];

    variance[comp] = lambda;
    for (let i = 0; i < d; i++) components[comp * d + i] = v[i];

    // Deflate the covariance matrix before finding the next component.
    for (let a = 0; a < d; a++) {
      const va = v[a];
      if (va === 0) continue;
      const row = a * d;
      for (let b = 0; b < d; b++) cov[row + b] -= lambda * va * v[b];
    }
  }

  return { components, variance, total };
}

function clampGrid(value: number): number {
  const grid = Math.floor(Number.isFinite(value) ? value : DEFAULT_GRID);
  return Math.min(96, Math.max(2, grid));
}

function clampEpochs(value: number): number {
  const epochs = Math.floor(Number.isFinite(value) ? value : DEFAULT_EPOCHS);
  return Math.min(200, Math.max(1, epochs));
}

function findBmu(
  row: Float32Array,
  rowOffset: number,
  weights: Float32Array,
  cells: number,
  k: number,
): number {
  let best = Infinity;
  let bmu = 0;
  for (let cell = 0; cell < cells; cell++) {
    const off = cell * k;
    let dist = 0;
    for (let j = 0; j < k; j++) {
      const diff = row[rowOffset + j] - weights[off + j];
      dist += diff * diff;
      // Partial-distance pruning: this cell can no longer win.
      if (dist >= best) break;
    }
    if (dist < best) {
      best = dist;
      bmu = cell;
    }
  }
  return bmu;
}

export function trainSomCore(
  req: SomRequest,
  onProgress?: (p: SomProgress) => void,
): SomResult {
  const started = performance.now();
  const report = (stage: string, fraction: number): void => {
    onProgress?.({ stage, fraction });
  };

  const nTokens = Math.floor(req.nTokens);
  if (!Number.isFinite(nTokens) || nTokens < 1) {
    throw new Error("SOM requires at least one concept token");
  }
  if (nTokens > 255) {
    throw new Error("SOM supports at most 255 concept tokens");
  }
  if (req.mode !== "neuron" && req.mode !== "spatial") {
    throw new Error(`Unknown SOM target mode: ${String(req.mode)}`);
  }
  if (!Array.isArray(req.layers) || req.layers.length === 0) {
    throw new Error("SOM requires at least one layer");
  }

  const mode = req.mode;
  const grid = clampGrid(req.grid ?? DEFAULT_GRID);
  const epochs = clampEpochs(req.epochs ?? DEFAULT_EPOCHS);
  const cells = grid * grid;

  report("prepare", 0);

  // ── gather raw concept vectors, row-major [nNeurons * nTokens] ──────────
  let nNeurons = 0;
  const unitsPerLayer: number[] = [];
  for (let li = 0; li < req.layers.length; li++) {
    const layer = req.layers[li];
    const units = Math.max(
      0,
      Math.floor(mode === "neuron" ? layer.channels : layer.res * layer.res),
    );
    if (units === 0) {
      throw new Error(`SOM layer ${li} has no neurons or sites`);
    }
    const expected = nTokens * units;
    if (!layer.data || layer.data.length < expected) {
      throw new Error(
        `SOM layer ${li} needs ${expected} values (${nTokens} tokens × ${units} units), got ${layer.data?.length ?? 0}`,
      );
    }
    unitsPerLayer.push(units);
    nNeurons += units;
  }
  if (nNeurons === 0) throw new Error("SOM has no neurons to organize");

  const x = new Float32Array(nNeurons * nTokens);
  const layerOf = new Uint8Array(nNeurons);
  const unitOf = new Uint32Array(nNeurons);

  let row = 0;
  for (let li = 0; li < req.layers.length; li++) {
    const layer = req.layers[li];
    const units = unitsPerLayer[li];
    const stride = mode === "neuron" ? layer.channels : layer.res * layer.res;
    const layerIndex = Math.min(li, 255);
    for (let unit = 0; unit < units; unit++) {
      const ro = row * nTokens;
      for (let t = 0; t < nTokens; t++) {
        x[ro + t] = layer.data[t * stride + unit];
      }
      layerOf[row] = layerIndex;
      unitOf[row] = unit;
      row++;
    }
  }
  report("standardize", 0.08);

  // Neuron signatures are directional: a channel that fires weakly for every
  // token should not be separated from one that fires strongly for every token.
  // Centre and L2-normalise each neuron row first, so the map organises
  // *selectivity* rather than raw activation magnitude. Spatial maps are
  // already normalised over tokens, so this is neuron-mode only.
  if (mode === "neuron") {
    for (let i = 0; i < nNeurons; i++) {
      const off = i * nTokens;
      let meanValue = 0;
      for (let t = 0; t < nTokens; t++) meanValue += x[off + t];
      meanValue /= nTokens;
      let energy = 0;
      for (let t = 0; t < nTokens; t++) {
        const centered = x[off + t] - meanValue;
        x[off + t] = centered;
        energy += centered * centered;
      }
      if (energy > 1e-12) {
        const inv = 1 / Math.sqrt(energy);
        for (let t = 0; t < nTokens; t++) x[off + t] *= inv;
      }
    }
  }

  // ── standardize each concept dimension across all neurons ───────────────
  const mean = new Float64Array(nTokens);
  for (let i = 0; i < nNeurons; i++) {
    const off = i * nTokens;
    for (let t = 0; t < nTokens; t++) mean[t] += x[off + t];
  }
  for (let t = 0; t < nTokens; t++) mean[t] /= nNeurons;

  const std = new Float64Array(nTokens);
  for (let i = 0; i < nNeurons; i++) {
    const off = i * nTokens;
    for (let t = 0; t < nTokens; t++) {
      const diff = x[off + t] - mean[t];
      std[t] += diff * diff;
    }
  }
  for (let t = 0; t < nTokens; t++) {
    const variance = std[t] / nNeurons;
    const s = Math.sqrt(variance);
    std[t] = s > 1e-8 ? s : 1;
  }
  for (let i = 0; i < nNeurons; i++) {
    const off = i * nTokens;
    for (let t = 0; t < nTokens; t++) {
      x[off + t] = (x[off + t] - mean[t]) / std[t];
    }
  }

  // ── PCA projection (skipped when there are at most 12 concepts) ─────────
  const rnd = mulberry32(SEED ^ Math.imul(nNeurons, 0x9e3779b1) ^ (nTokens << 16));
  let k = nTokens;
  let projected: Float32Array;
  const pcaVariance: [number, number, number] = [0, 0, 0];

  if (nTokens <= 12) {
    projected = x;
    const share = 1 / nTokens;
    pcaVariance[0] = share;
    pcaVariance[1] = nTokens > 1 ? share : 0;
    pcaVariance[2] = nTokens > 2 ? share : 0;
    report("pca skipped", 0.14);
  } else {
    k = 12;
    report("pca", 0.12);
    const { components, variance, total } = computePca(x, nNeurons, nTokens, k, rnd);
    projected = new Float32Array(nNeurons * k);
    for (let i = 0; i < nNeurons; i++) {
      const xo = i * nTokens;
      const po = i * k;
      for (let comp = 0; comp < k; comp++) {
        const co = comp * nTokens;
        let sum = 0;
        for (let t = 0; t < nTokens; t++) sum += x[xo + t] * components[co + t];
        projected[po + comp] = sum;
      }
    }
    const denom = total > EPS ? total : 1;
    for (let axis = 0; axis < 3; axis++) {
      pcaVariance[axis] = Math.min(1, Math.max(0, (variance[axis] ?? 0) / denom));
    }
  }
  if (k < 1) throw new Error("SOM projection produced no dimensions");

  // ── initialise a grid of random projected rows ──────────────────────────
  const weights = new Float32Array(cells * k);
  for (let cell = 0; cell < cells; cell++) {
    const src = Math.min(nNeurons - 1, Math.floor(rnd() * nNeurons));
    weights.set(projected.subarray(src * k, src * k + k), cell * k);
  }

  // Fixed training subset (at most 4000 samples), reshuffled each epoch.
  const pool = new Uint32Array(nNeurons);
  for (let i = 0; i < nNeurons; i++) pool[i] = i;
  shuffle(pool, rnd);
  const nSamples = Math.min(MAX_TRAIN_SAMPLES, nNeurons);
  const sampleIndices = pool.slice(0, nSamples);

  // ── train ───────────────────────────────────────────────────────────────
  report("train 0/" + epochs, 0.18);
  for (let epoch = 0; epoch < epochs; epoch++) {
    const decay = epochs > 1 ? epoch / (epochs - 1) : 1;
    const lr = 0.55 * Math.pow(0.03 / 0.55, decay);
    const radius = 10 * Math.pow(1.2 / 10, decay);
    const reach = Math.ceil(radius);
    const twoR2 = 2 * radius * radius;

    shuffle(sampleIndices, rnd);

    for (let s = 0; s < nSamples; s++) {
      const sample = sampleIndices[s];
      const po = sample * k;
      const bmu = findBmu(projected, po, weights, cells, k);
      const bx = bmu % grid;
      const by = (bmu / grid) | 0;
      const y0 = Math.max(0, by - reach);
      const y1 = Math.min(grid - 1, by + reach);
      const x0 = Math.max(0, bx - reach);
      const x1 = Math.min(grid - 1, bx + reach);

      for (let yy = y0; yy <= y1; yy++) {
        const dy = yy - by;
        const dy2 = dy * dy;
        for (let xx = x0; xx <= x1; xx++) {
          const dx = xx - bx;
          const d2 = dx * dx + dy2;
          const influence = Math.exp(-d2 / twoR2);
          if (influence < 0.004) continue;
          const rate = lr * influence;
          const wo = (yy * grid + xx) * k;
          for (let j = 0; j < k; j++) {
            weights[wo + j] += rate * (projected[po + j] - weights[wo + j]);
          }
        }
      }
    }

    report(
      `train ${epoch + 1}/${epochs}`,
      0.18 + 0.64 * ((epoch + 1) / epochs),
    );
  }

  // ── assign every neuron and accumulate cell statistics ──────────────────
  report("assign", 0.84);
  const assignments = new Uint32Array(nNeurons);
  const counts = new Uint32Array(cells);
  const hist = new Uint32Array(cells * nTokens);
  const sums = new Float64Array(cells * nTokens);
  const layerCounts = new Uint32Array(cells * LAYER_SLOTS);

  for (let i = 0; i < nNeurons; i++) {
    const po = i * k;
    const bmu = findBmu(projected, po, weights, cells, k);
    assignments[i] = bmu;
    counts[bmu]++;

    const xo = i * nTokens;
    let dom = 0;
    let best = x[xo];
    for (let t = 1; t < nTokens; t++) {
      const value = x[xo + t];
      if (value > best) {
        best = value;
        dom = t;
      }
    }
    const ho = bmu * nTokens;
    hist[ho + dom]++;
    for (let t = 0; t < nTokens; t++) sums[ho + t] += x[xo + t];

    const lo = bmu * LAYER_SLOTS + Math.min(layerOf[i], LAYER_SLOTS - 1);
    layerCounts[lo]++;
  }

  report("stats", 0.92);
  const dominant = new Uint8Array(cells);
  const purity = new Float32Array(cells);
  const cellConcepts = new Float32Array(cells * nTokens);
  const layerMix = new Float32Array(cells * LAYER_SLOTS);

  for (let cell = 0; cell < cells; cell++) {
    const count = counts[cell];
    if (count === 0) continue;
    const off = cell * nTokens;

    let maxMean = -Infinity;
    let minMean = Infinity;
    let meanDom = 0;
    for (let t = 0; t < nTokens; t++) {
      const value = sums[off + t] / count;
      if (value > maxMean) {
        maxMean = value;
        meanDom = t;
      }
      if (value < minMean) minMean = value;
    }

    // Usually the best concept becomes 1 and below-average concepts become 0.
    // Some spatial cells sit entirely below the global mean on every concept;
    // their relative profile is still informative, so stretch from the cell's
    // own minimum instead of flattening every bar to zero.
    const base = maxMean > 1e-8 ? 0 : minMean;
    const span = maxMean - base;
    if (span > 1e-8) {
      for (let t = 0; t < nTokens; t++) {
        const value = (sums[off + t] / count - base) / span;
        cellConcepts[off + t] = value > 0 ? value : 0;
      }
    }
    dominant[cell] = meanDom;
    purity[cell] = hist[off + meanDom] / count;

    const lo = cell * LAYER_SLOTS;
    for (let slot = 0; slot < LAYER_SLOTS; slot++) {
      layerMix[lo + slot] = layerCounts[lo + slot] / count;
    }
  }

  // ── U-matrix: mean weight-space distance to the 8 neighbours ────────────
  const uRaw = new Float32Array(cells);
  let maxDistance = 0;
  for (let y = 0; y < grid; y++) {
    for (let xx = 0; xx < grid; xx++) {
      const cell = y * grid + xx;
      let total = 0;
      let neighbours = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= grid) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = xx + dx;
          if (nx < 0 || nx >= grid) continue;
          const a = cell * k;
          const b = (ny * grid + nx) * k;
          let dist = 0;
          for (let j = 0; j < k; j++) {
            const diff = weights[a + j] - weights[b + j];
            dist += diff * diff;
          }
          total += Math.sqrt(dist);
          neighbours++;
        }
      }
      const value = neighbours > 0 ? total / neighbours : 0;
      uRaw[cell] = value;
      if (value > maxDistance) maxDistance = value;
    }
  }
  const uMatrix = new Float32Array(cells);
  if (maxDistance > EPS) {
    for (let i = 0; i < cells; i++) uMatrix[i] = uRaw[i] / maxDistance;
  }

  // ── 3D projection for the cloud view, padded unit cube ─────────────────
  const positions = new Float32Array(nNeurons * 3);
  for (let axis = 0; axis < 3; axis++) {
    if (axis >= k) {
      for (let i = 0; i < nNeurons; i++) positions[i * 3 + axis] = 0.5;
      continue;
    }
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < nNeurons; i++) {
      const value = projected[i * k + axis];
      if (value < min) min = value;
      if (value > max) max = value;
    }
    const span = max - min;
    for (let i = 0; i < nNeurons; i++) {
      const value = projected[i * k + axis];
      positions[i * 3 + axis] =
        span > EPS ? 0.05 + (0.9 * (value - min)) / span : 0.5;
    }
  }

  report("done", 1);

  return {
    mode,
    grid,
    nNeurons,
    nTokens,
    counts,
    dominant,
    purity,
    uMatrix,
    layerMix,
    cellConcepts,
    assignments,
    layerOf,
    unitOf,
    positions,
    pcaVariance,
    ms: performance.now() - started,
  };
}
