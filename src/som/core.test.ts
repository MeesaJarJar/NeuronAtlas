/**
 * Node benchmark / smoke test for the pure SOM core.
 *
 * Run with:
 *   node --experimental-strip-types src/som/core.test.ts
 *
 * Node's type-stripping loader requires the explicit .ts specifier below, which
 * `tsc --noEmit` does not normally allow without allowImportingTsExtensions.
 */
import type { SomRequest, SomResult } from "../types";
// @ts-ignore -- Node type stripping needs the explicit .ts extension.
import { trainSomCore } from "./core.ts";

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

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(`Assertion failed: ${message}`);
}

function syntheticRequest(
  nTokens: number,
  layerSizes: number[],
  seed: number,
): SomRequest {
  const rnd = mulberry32(seed);
  const layers: SomRequest["layers"] = [];
  let offset = 0;

  for (let li = 0; li < layerSizes.length; li++) {
    const channels = layerSizes[li];
    const data = new Float32Array(nTokens * channels);
    for (let c = 0; c < channels; c++) {
      const global = offset + c;
      const base = (global * 5 + li * 3) % nTokens;
      for (let t = 0; t < nTokens; t++) {
        const distance = Math.min(
          Math.abs(t - base),
          nTokens - Math.abs(t - base),
        );
        const response = Math.exp(-(distance * distance) / 2.2);
        data[t * channels + c] =
          1.4 * response +
          0.28 * Math.sin(li * 1.7 + t * 0.9 + global * 0.013) +
          (rnd() - 0.5) * 0.14;
      }
    }
    offset += channels;
    layers.push({ res: 16, channels, data });
  }

  return {
    mode: "neuron",
    nTokens,
    grid: 32,
    epochs: 12,
    layers,
  };
}

function verify(result: SomResult, expectedNeurons: number): void {
  const cells = result.grid * result.grid;
  assert(result.assignments.length === expectedNeurons, "assignment length");
  assert(result.counts.length === cells, "count length");

  let total = 0;
  let occupied = 0;
  for (let cell = 0; cell < cells; cell++) {
    total += result.counts[cell];
    if (result.counts[cell] > 0) occupied++;
  }
  assert(total === expectedNeurons, `counts sum ${total} != ${expectedNeurons}`);

  for (let i = 0; i < expectedNeurons; i++) {
    const a = result.assignments[i];
    assert(Number.isInteger(a) && a >= 0 && a < cells, `assignment ${i}=${a}`);
  }

  for (let cell = 0; cell < cells; cell++) {
    const purity = result.purity[cell];
    assert(Number.isFinite(purity) && purity >= 0 && purity <= 1, "purity range");
    if (result.counts[cell] > 0) {
      assert(result.dominant[cell] < result.nTokens, "dominant range");
    }
  }

  let uMax = 0;
  for (let cell = 0; cell < cells; cell++) {
    const u = result.uMatrix[cell];
    assert(Number.isFinite(u) && u >= 0 && u <= 1.000001, "uMatrix range");
    if (u > uMax) uMax = u;
  }

  for (let cell = 0; cell < cells; cell++) {
    let sum = 0;
    for (let slot = 0; slot < 16; slot++) sum += result.layerMix[cell * 16 + slot];
    assert(
      sum === 0 || Math.abs(sum - 1) < 1e-4,
      `layer mix sums to ${sum} at cell ${cell}`,
    );
  }

  for (let i = 0; i < result.cellConcepts.length; i++) {
    assert(Number.isFinite(result.cellConcepts[i]), "cellConcepts finite");
  }
  for (let i = 0; i < result.positions.length; i++) {
    assert(Number.isFinite(result.positions[i]), "positions finite");
  }
  for (let axis = 0; axis < 3; axis++) {
    const v = result.pcaVariance[axis];
    assert(Number.isFinite(v) && v >= 0 && v <= 1, "pca variance range");
  }

  let bestPurity = 0;
  let bestCell = -1;
  for (let cell = 0; cell < cells; cell++) {
    if (result.counts[cell] > 0 && result.purity[cell] > bestPurity) {
      bestPurity = result.purity[cell];
      bestCell = cell;
    }
  }

  console.log(
    `  ${result.nNeurons} units · ${result.nTokens} tokens · ` +
      `occupied ${occupied}/${cells} cells · max purity ${bestPurity.toFixed(3)}` +
      `${bestCell >= 0 ? ` (cell ${bestCell})` : ""} · u-max ${uMax.toFixed(3)} · ` +
      `pca [${result.pcaVariance.map((v) => v.toFixed(3)).join(", ")}]`,
  );
}

console.log("SOM core test");
console.log("1) synthetic 2000 × 8 (skip-PCA path)");

const smallRequest = syntheticRequest(8, [500, 500, 500, 500], 12345);
const small = trainSomCore(smallRequest);
verify(small, 2000);
console.log(`  core time ${small.ms.toFixed(1)} ms`);

const smallAgain = trainSomCore(syntheticRequest(8, [500, 500, 500, 500], 12345));
let deterministic = small.assignments.length === smallAgain.assignments.length;
for (let i = 0; deterministic && i < small.assignments.length; i++) {
  if (small.assignments[i] !== smallAgain.assignments[i]) deterministic = false;
}
assert(deterministic, "seeded runs should produce identical assignments");
console.log("  deterministic replay OK");

console.log("2) mock-scale 11520 × 15 (PCA path)");
const bigRequest = syntheticRequest(
  15,
  [1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280],
  777,
);
const wallStart = performance.now();
const big = trainSomCore(bigRequest);
const wall = performance.now() - wallStart;
verify(big, 11520);
console.log(`  core time ${big.ms.toFixed(1)} ms · wall ${wall.toFixed(1)} ms`);
assert(wall < 10_000, `mock-scale training should finish under 10 s (was ${wall.toFixed(0)} ms)`);

console.log("SOM core test passed.");
