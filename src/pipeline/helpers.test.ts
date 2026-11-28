// @ts-nocheck
/**
 * Pure-helper tests (no browser, no models). Run with:
 *
 *   node --experimental-strip-types src/pipeline/helpers.test.ts
 *
 * Covers fp16 decoding (including the Float16Array that ORT 1.23 returns in
 * Chrome 152+) and deterministic seeded latents.
 */
import { fp16BitsToNumber, fp16ToFloat32, isFloat16Array } from "./fp16.ts";
import { latentFromSeed, x0FromLatent } from "./random.ts";

let failures = 0;

function check(name, condition, detail = "") {
  if (condition) {
    console.log(`  PASS ${name}`);
  } else {
    failures++;
    console.error(`  FAIL ${name}${detail ? ` — ${detail}` : ""}`);
  }
}

function close(a, b, tolerance = 0) {
  if (Number.isNaN(a) && Number.isNaN(b)) return true;
  if (a === Infinity || b === Infinity) return a === b;
  if (a === -Infinity || b === -Infinity) return a === b;
  return Math.abs(a - b) <= tolerance;
}

console.log("fp16 decoder");

const known = [
  [0x0000, 0],
  [0x3c00, 1],
  [0xc000, -2],
  [0x3800, 0.5],
  [0x3555, 0.333251953125],
  [0x7bff, 65504],
  [0x0001, 2 ** -24],
  [0x7c00, Infinity],
  [0xfc00, -Infinity],
  [0x7e00, NaN],
];
for (const [bits, expected] of known) {
  const actual = fp16BitsToNumber(bits);
  check(
    `0x${bits.toString(16).padStart(4, "0")} -> ${expected}`,
    close(actual, expected, expected === 0 || !Number.isFinite(expected) ? 0 : Math.abs(expected) * 1e-6),
    `got ${actual}`,
  );
}

const decoded = fp16ToFloat32(new Uint16Array([0x3c00, 0x4000, 0xc000]));
check("array decode [1, 2, -2]", decoded.length === 3 && decoded[0] === 1 && decoded[1] === 2 && decoded[2] === -2);

if (typeof Float16Array !== "undefined") {
  const bits = new Uint16Array(65536);
  for (let i = 0; i < 65536; i++) bits[i] = i;
  const nativeValues = new Float16Array(bits.buffer.slice(0));
  const fromLut = fp16ToFloat32(bits);
  let mismatches = 0;
  for (let i = 0; i < 65536; i++) {
    const expected = nativeValues[i];
    const actual = fromLut[i];
    if (!close(actual, expected, Number.isNaN(expected) ? 0 : Math.abs(expected) * 1e-7)) {
      mismatches++;
      if (mismatches < 4) console.error(`    mismatch 0x${i.toString(16)}: native ${expected}, lut ${actual}`);
    }
  }
  check("all 65536 half values match Float16Array", mismatches === 0, `${mismatches} mismatches`);
  check(
    "isFloat16Array does not confuse Float32Array",
    isFloat16Array(new Float32Array(1)) === false,
  );
} else {
  console.log("  SKIP Float16Array oracle (not available in this Node)");
}

console.log("\nseeded latents");

const shape = [1, 4, 64, 64];
const a = latentFromSeed(1234, 14.6146, shape);
const b = latentFromSeed(1234, 14.6146, shape);
const c = latentFromSeed(1235, 14.6146, shape);
const zeros = latentFromSeed(7, 0, shape);

check("shape length is 1*4*64*64", a.length === 16384, `got ${a.length}`);
check("same seed is deterministic", a.every((value, i) => value === b[i]));
check("different seed differs", a.some((value, i) => value !== c[i]));
check("sigma=0 gives zeros", zeros.every((value) => value === 0));
check("all values finite", a.every((value) => Number.isFinite(value)));

let mean = 0;
let variance = 0;
for (const value of a) mean += value;
mean /= a.length;
for (const value of a) variance += (value - mean) ** 2;
variance /= a.length;
const std = Math.sqrt(variance);
const expectedScale = 14.6146 / Math.sqrt(14.6146 ** 2 + 1);
check("mean is near 0", Math.abs(mean) < 0.02, `mean ${mean}`);
check(
  "std matches sigma/sqrt(sigma^2+1)",
  Math.abs(std - expectedScale) < 0.03,
  `std ${std.toFixed(4)}, expected ${expectedScale.toFixed(4)}`,
);

console.log("\nEuler x0");

const sigma = 14.6146;
const vaeScaling = 0.18215;
const invRaw = 1 / Math.sqrt(sigma * sigma + 1);

// z=1, eps=0 must produce x0 = sigma / vaeScaling (raw-latent formula).
{
  const z = 1; // standard normal; raw sample is z * sigma
  const scaled = new Float32Array([z * sigma * invRaw]);
  const x0 = x0FromLatent(scaled, new Float32Array([0]), sigma, vaeScaling);
  check(
    "z=1, eps=0 -> sigma / vaeScaling",
    Math.abs(x0[0] - sigma / vaeScaling) < 1e-5,
    `got ${x0[0]}, expected ${sigma / vaeScaling}`,
  );
}

// General: x0 = (z * sigma - sigma * eps) / vaeScaling.
{
  const z = [1, -2, 0.5, 0];
  const eps = [0, 1, 0.5, 2];
  const scaled = Float32Array.from(z, (value) => value * sigma * invRaw);
  const x0 = x0FromLatent(scaled, Float32Array.from(eps), sigma, vaeScaling);
  let maxError = 0;
  for (let i = 0; i < z.length; i++) {
    const expected = (z[i] * sigma - sigma * eps[i]) / vaeScaling;
    maxError = Math.max(maxError, Math.abs(x0[i] - expected));
  }
  check("x0 uses raw z*sigma, not the scaled UNet input", maxError < 1e-5, `max error ${maxError}`);
}

// The actual seeded latent must reconstruct to the same x0 as the raw formula.
{
  const scaled = latentFromSeed(99, sigma, [1, 1, 2, 2]);
  const eps = new Float32Array(4);
  const x0 = x0FromLatent(scaled, eps, sigma, vaeScaling);
  let maxError = 0;
  for (let i = 0; i < scaled.length; i++) {
    maxError = Math.max(maxError, Math.abs(x0[i] - (scaled[i] * Math.sqrt(sigma * sigma + 1)) / vaeScaling));
  }
  check("seeded latent x0 matches raw reconstruction", maxError < 1e-5, `max error ${maxError}`);
}

try {
  x0FromLatent(new Float32Array(2), new Float32Array(1), sigma, vaeScaling);
  check("length mismatch throws", false);
} catch {
  check("length mismatch throws", true);
}

console.log(failures === 0 ? "\nRESULT: PASS" : `\nRESULT: FAIL (${failures})`);
if (failures > 0) process.exitCode = 1;
