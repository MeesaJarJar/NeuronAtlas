// @ts-nocheck
/**
 * Pure attention-steering tests (no browser, no ORT, no model). Run with:
 *
 *   node --experimental-strip-types src/pipeline/steer.test.ts
 *
 * Covers the per-site override row math (boost/suppress/replace, sums, mask
 * clamping, zero sums), the zero-mask no-op invariant, and the f32 -> fp16
 * input encoder used for the 32 steering tensors.
 */
import { float32ToFp16Bits, fp16BitsToNumber, fp16ToFloat32 } from "./fp16.ts";
import { mulberry32 } from "./random.ts";
import { buildSteerLayer, buildSteerLayers, resampleMask } from "./steer.ts";

let failures = 0;

function check(name, condition, detail = "") {
  if (condition) console.log(`  PASS ${name}`);
  else {
    failures++;
    console.error(`  FAIL ${name}${detail ? ` — ${detail}` : ""}`);
  }
}

function close(a, b, tolerance = 1e-6) {
  return Math.abs(a - b) <= tolerance;
}

function rowSum(data, offset, length = seqLen) {
  let sum = 0;
  for (let j = 0; j < length; j++) sum += data[offset + j];
  return sum;
}

const seqLen = 77;
const sites = 3;
const target = 1; // sequence position of concept 0
const conceptPositions = [1, 2]; // two real prompt tokens; 0/3/4... are BOS/EOS/pad

// Each row sums to 1: BOS .2, target .1, other concept .15, EOS .1, pad .45.
const baseRows = [
  [0.2, 0.1, 0.15, 0.1, 0.45],
  [0.1, 0.4, 0.2, 0.05, 0.25],
  [0.25, 0.05, 0.05, 0.15, 0.5],
];
const baseData = new Float32Array(sites * seqLen);
baseRows.forEach((row, s) => {
  for (let j = 0; j < row.length; j++) baseData[s * seqLen + j] = row[j];
});
const base = { data: baseData, sites, seqLen };

function build(mode, strength, mask = new Float32Array(sites).fill(1)) {
  return buildSteerLayer(base, {
    mask,
    target,
    conceptPositions,
    mode,
    strength,
  });
}

console.log("steering row math");

// boost ---------------------------------------------------------------
{
  const result = build("boost", 0.5);
  const row = result.override;
  const expectedTarget = (0.1 * 2.5) / (1 + 0.1 * 1.5);
  check(
    "boost increases the target and renormalizes the full row",
    close(row[target], expectedTarget) && close(rowSum(row, 0), 1) && row[target] > 0.1,
    `target ${row[target]}, expected ${expectedTarget}, sum ${rowSum(row, 0)}`,
  );
  check(
    "boost leaves the non-target ratios intact",
    close(row[0] / row[target], 0.2 / (0.1 * 2.5)),
    `ratio ${row[0] / row[target]}`,
  );
  check(
    "boost keeps BOS/EOS/pad mass in the row",
    close(row[0], 0.2 / 1.15) && close(row[3], 0.1 / 1.15) && close(row[4], 0.45 / 1.15),
  );
}

{
  const result = build("boost", 0);
  let maxError = 0;
  for (let j = 0; j < seqLen; j++) maxError = Math.max(maxError, Math.abs(result.override[j] - baseData[j]));
  check("boost strength 0 reproduces the base row", maxError < 1e-6, `max error ${maxError}`);
}

// suppress ------------------------------------------------------------
{
  const result = build("suppress", 0.5);
  const row = result.override;
  const expectedTarget = (0.1 * 0.5) / (1 - 0.1 * 0.5);
  check(
    "suppress lowers the target and renormalizes",
    close(row[target], expectedTarget) && row[target] < 0.1 && close(rowSum(row, 0), 1),
    `target ${row[target]}, expected ${expectedTarget}, sum ${rowSum(row, 0)}`,
  );
  const full = build("suppress", 1);
  check(
    "suppress strength 1 removes the target",
    full.override[target] === 0 && close(rowSum(full.override, 0), 1),
    `target ${full.override[target]}, sum ${rowSum(full.override, 0)}`,
  );
}

// replace ------------------------------------------------------------
{
  const conceptMass = 0.1 + 0.15;
  const full = build("replace", 1);
  const row = full.override;
  check(
    "replace strength 1 puts all concept mass on the target",
    close(row[target], conceptMass) && row[2] === 0 && close(rowSum(row, 0), 1),
    `target ${row[target]}, other concept ${row[2]}, sum ${rowSum(row, 0)}`,
  );
  check(
    "replace preserves the non-concept (BOS/EOS/pad) mass",
    close(row[0], 0.2) && close(row[3], 0.1) && close(row[4], 0.45),
    `${row[0]}, ${row[3]}, ${row[4]}`,
  );

  const half = build("replace", 0.5);
  const expectedTarget = 0.5 * 0.1 + 0.5 * conceptMass;
  check(
    "replace strength 0.5 blends base and replacement",
    close(half.override[target], expectedTarget) &&
      close(half.override[2], 0.5 * 0.15) &&
      close(rowSum(half.override, 0), 1),
    `target ${half.override[target]}, expected ${expectedTarget}, sum ${rowSum(half.override, 0)}`,
  );

  const zero = build("replace", 0);
  let maxError = 0;
  for (let j = 0; j < seqLen; j++) maxError = Math.max(maxError, Math.abs(zero.override[j] - baseData[j]));
  check("replace strength 0 reproduces the base row", maxError < 1e-6, `max error ${maxError}`);
}

// base attention is immutable across edits -------------------------------
{
  const snapshot = baseData.slice();
  const first = build("replace", 1).override;
  const second = build("replace", 1).override;
  let maxBaseDiff = 0;
  for (let i = 0; i < baseData.length; i++) {
    maxBaseDiff = Math.max(maxBaseDiff, Math.abs(baseData[i] - snapshot[i]));
  }
  let maxEditDiff = 0;
  for (let i = 0; i < first.length; i++) maxEditDiff = Math.max(maxEditDiff, Math.abs(first[i] - second[i]));
  check("row math never mutates the base attention", maxBaseDiff === 0, `max diff ${maxBaseDiff}`);
  check("repeated edits from the same base are identical", maxEditDiff === 0, `max diff ${maxEditDiff}`);
}

// per-site independence and mask clamping --------------------------------
{
  const mask = Float32Array.from([-0.5, 0.5, 1.5]);
  const result = build("boost", 0.5, mask);
  check(
    "mask is clamped to 0..1",
    result.mask[0] === 0 && result.mask[1] === 0.5 && result.mask[2] === 1,
    [...result.mask].join(","),
  );
  let zeroSiteSum = 0;
  for (let j = 0; j < seqLen; j++) zeroSiteSum += Math.abs(result.override[j]);
  check("mask 0 site writes an all-zero override row", zeroSiteSum === 0, `abs sum ${zeroSiteSum}`);
  check(
    "masked sites still get normalized rows",
    close(rowSum(result.override, seqLen), 1) && close(rowSum(result.override, 2 * seqLen), 1),
  );

  const nanMask = Float32Array.from([NaN, 0, 0]);
  check("NaN mask becomes 0", build("boost", 0.5, nanMask).mask[0] === 0);
}

// zero-mask invariant ---------------------------------------------------
{
  const zeroMask = new Float32Array(sites);
  const result = build("boost", 1, zeroMask);
  let overrideAbs = 0;
  for (let i = 0; i < result.override.length; i++) overrideAbs += Math.abs(result.override[i]);
  check(
    "zero mask produces zero masks and zero overrides",
    result.mask.every((value) => value === 0) && overrideAbs === 0,
  );

  // Graph formula: new = (1 - mask) * base + mask * override.
  let maxDiff = 0;
  for (let s = 0; s < sites; s++) {
    for (let j = 0; j < seqLen; j++) {
      const blended = (1 - result.mask[s]) * baseData[s * seqLen + j] + result.mask[s] * result.override[s * seqLen + j];
      maxDiff = Math.max(maxDiff, Math.abs(blended - baseData[s * seqLen + j]));
    }
  }
  check("zero mask leaves the base attention logically unchanged", maxDiff === 0, `max diff ${maxDiff}`);
}

// degenerate rows -------------------------------------------------------
{
  const empty = { data: new Float32Array(sites * seqLen), sites, seqLen };
  const result = buildSteerLayer(empty, {
    mask: new Float32Array(sites).fill(1),
    target,
    conceptPositions,
    mode: "boost",
    strength: 0,
  });
  let finite = true;
  for (const value of result.override) if (!Number.isFinite(value)) finite = false;
  check(
    "an all-zero base row falls back to a normalized uniform row",
    finite && close(rowSum(result.override, 0), 1) && close(result.override[0], 1 / seqLen),
    `sum ${rowSum(result.override, 0)}`,
  );
}

// argument validation ---------------------------------------------------
{
  let threw = false;
  try {
    buildSteerLayer(base, {
      mask: new Float32Array(sites - 1),
      target,
      conceptPositions,
      mode: "boost",
      strength: 0.5,
    });
  } catch {
    threw = true;
  }
  check("mask length mismatch throws", threw);

  threw = false;
  try {
    buildSteerLayer(base, {
      mask: new Float32Array(sites),
      target: seqLen,
      conceptPositions,
      mode: "boost",
      strength: 0.5,
    });
  } catch {
    threw = true;
  }
  check("out-of-range target throws", threw);
}

console.log("\nmask resampling");

function rectMask(res, x0, y0, x1, y1) {
  const mask = new Float32Array(res * res);
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) mask[y * res + x] = 1;
  }
  return mask;
}

function sumAll(values) {
  let sum = 0;
  for (const value of values) sum += value;
  return sum;
}

function sumAbs(values) {
  let sum = 0;
  for (const value of values) sum += Math.abs(value);
  return sum;
}

{
  const cases = [
    [64, 32],
    [64, 16],
    [64, 8],
    [16, 64],
  ];
  for (const [sourceRes, targetRes] of cases) {
    const constant = new Float32Array(sourceRes * sourceRes).fill(0.5);
    const out = resampleMask(constant, sourceRes, targetRes);
    let maxDeviation = 0;
    for (const value of out) maxDeviation = Math.max(maxDeviation, Math.abs(value - 0.5));
    check(
      `${sourceRes}->${targetRes} constant 0.5 stays in 0..1 and preserves area`,
      out.length === targetRes * targetRes &&
        maxDeviation < 1e-6 &&
        close(sumAll(out), 0.5 * targetRes * targetRes, 1e-4),
      `length ${out.length}, max dev ${maxDeviation}, sum ${sumAll(out)}`,
    );
  }
}

{
  const source = rectMask(64, 16, 16, 48, 48); // 32x32 = 1024 source mass
  for (const targetRes of [32, 16, 8]) {
    const out = resampleMask(source, 64, targetRes);
    const expected = sumAll(source) * ((targetRes * targetRes) / (64 * 64));
    const nonzero = out.reduce((n, value) => n + (value > 1e-6 ? 1 : 0), 0);
    check(
      `64->${targetRes} preserves rectangle area and coverage`,
      Math.abs(sumAll(out) - expected) / expected < 0.1 &&
        nonzero > 0 &&
        nonzero < out.length,
      `sum ${sumAll(out)}, expected ${expected}, nonzero ${nonzero}/${out.length}`,
    );
  }
}

{
  const source = rectMask(16, 4, 4, 12, 12); // 8x8 = 64 source mass
  const out = resampleMask(source, 16, 64);
  const expected = sumAll(source) * ((64 * 64) / (16 * 16));
  const nonzero = out.reduce((n, value) => n + (value > 1e-6 ? 1 : 0), 0);
  check(
    "16->64 preserves rectangle area and expands coverage",
    Math.abs(sumAll(out) - expected) / expected < 0.1 &&
      nonzero > 64 &&
      nonzero <= out.length,
    `sum ${sumAll(out)}, expected ${expected}, nonzero ${nonzero}`,
  );
  let withinUnit = true;
  for (const value of out) if (value < 0 || value > 1) withinUnit = false;
  check("resampled mask values stay in 0..1", withinUnit);
}

{
  const same = Float32Array.from([0, 0.25, 0.5, 1]);
  check("same-resolution mask is used as-is", resampleMask(same, 2, 2) === same);
  let threw = false;
  try {
    resampleMask(new Float32Array(3), 2, 4);
  } catch {
    threw = true;
  }
  check("wrong mask length throws", threw);
}

console.log("\nall-layers steering plan");

// The real manifest resolution pattern: 5x64, 5x32, 5x16, 1x8 = 16 layers.
const layerRes = [64, 64, 32, 32, 16, 16, 8, 16, 16, 16, 32, 32, 32, 64, 64, 64];
const baseRow = [0.2, 0.1, 0.15, 0.1, 0.45];
const layerBases = layerRes.map((res) => {
  const sites = res * res;
  const data = new Float32Array(sites * seqLen);
  for (let s = 0; s < sites; s++) {
    data.set(baseRow, s * seqLen);
  }
  return { data, sites, seqLen };
});

const planRequest = {
  layer: 6, // res 8, so every other layer exercises resampling
  mask: rectMask(8, 2, 2, 6, 6),
  target,
  conceptPositions,
  mode: "boost",
  strength: 0.6,
};

{
  const plans = buildSteerLayers(layerBases, { ...planRequest, applyAll: true });
  check(
    "applyAll returns one plan per layer, in manifest order",
    plans.length === 16 && plans.every((plan, index) => plan.index === index),
    `${plans.length} plans`,
  );

  let geometryOk = true;
  let everyPlanNonzero = true;
  let rowsOk = true;
  for (let i = 0; i < plans.length; i++) {
    const plan = plans[i];
    const sites = layerRes[i] * layerRes[i];
    if (plan.sites !== sites || plan.mask.length !== sites || plan.override.length !== sites * seqLen) {
      geometryOk = false;
    }
    if (!(sumAbs(plan.mask) > 0) || !(sumAbs(plan.override) > 0)) everyPlanNonzero = false;
    for (let s = 0; s < plan.sites; s++) {
      const offset = s * seqLen;
      if (plan.mask[s] > 0) {
        if (!close(rowSum(plan.override, offset), 1, 1e-5)) rowsOk = false;
      } else {
        for (let j = 0; j < seqLen; j++) {
          if (plan.override[offset + j] !== 0) rowsOk = false;
        }
      }
    }
  }
  check("applyAll plans match each layer's geometry", geometryOk);
  check("applyAll produces a nonzero mask and override for all 16 layers", everyPlanNonzero);
  check("applyAll rows sum to 1 where the mask is nonzero", rowsOk);

  const single = buildSteerLayers(layerBases, planRequest);
  check(
    "default single-layer scope returns exactly one plan for the selected layer",
    single.length === 1 && single[0].index === 6,
    `${single.length} plans`,
  );
  check(
    "single-layer plan matches its all-layers counterpart",
    single[0].mask.length === plans[6].mask.length &&
      single[0].override.length === plans[6].override.length &&
      single[0].mask.every((value, i) => value === plans[6].mask[i]) &&
      single[0].override.every((value, i) => value === plans[6].override[i]),
  );

  const missing = layerBases.slice();
  missing[3] = null;
  let threw = false;
  try {
    buildSteerLayers(missing, { ...planRequest, applyAll: true });
  } catch {
    threw = true;
  }
  check("applyAll with a missing base layer throws", threw);
  const stillSingle = buildSteerLayers(missing, planRequest);
  check("single-layer scope only needs the selected layer's base", stillSingle.length === 1);

  threw = false;
  try {
    buildSteerLayers(layerBases, { ...planRequest, mask: new Float32Array(63) });
  } catch {
    threw = true;
  }
  check("buildSteerLayers rejects a mask that does not match the selected res", threw);
}

console.log("\nfp16 input encoder");

{
  const values = Float32Array.from([
    0,
    -0,
    1,
    -2,
    0.5,
    65504,
    65520,
    Infinity,
    -Infinity,
    NaN,
    2 ** -24,
    2 ** -25,
    3 * 2 ** -25,
  ]);
  const expected = [
    0x0000,
    0x8000,
    0x3c00,
    0xc000,
    0x3800,
    0x7bff,
    0x7c00,
    0x7c00,
    0xfc00,
    0x7e00,
    0x0001,
    0x0000,
    0x0002,
  ];
  const bits = float32ToFp16Bits(values);
  const mismatches = expected.filter((value, i) => bits[i] !== value);
  check(
    "known float32 -> fp16 bit patterns",
    mismatches.length === 0,
    [...bits].map((b) => `0x${b.toString(16)}`).join(","),
  );
}

{
  // Every finite half value must decode and re-encode to the same bits.
  const all = new Uint16Array(65536);
  for (let i = 0; i < 65536; i++) all[i] = i;
  const decoded = fp16ToFloat32(all);
  const encoded = float32ToFp16Bits(decoded);
  let mismatches = 0;
  for (let i = 0; i < 65536; i++) {
    if (Number.isNaN(decoded[i])) continue;
    if (encoded[i] !== i) {
      mismatches++;
      if (mismatches < 4) console.error(`    mismatch 0x${i.toString(16)} -> 0x${encoded[i].toString(16)}`);
    }
  }
  check("all 65536 finite half values round-trip", mismatches === 0, `${mismatches} mismatches`);
}

if (typeof Float16Array !== "undefined") {
  const rnd = mulberry32(20261127);
  const values = new Float32Array(4096);
  for (let i = 0; i < values.length; i++) {
    const sign = rnd() < 0.5 ? -1 : 1;
    const exponent = Math.floor(rnd() * 90) - 45;
    values[i] = sign * rnd() * 2 ** exponent;
  }
  const native = new Float16Array(values);
  const nativeBits = new Uint16Array(native.buffer, native.byteOffset, native.length);
  const ours = float32ToFp16Bits(values);
  let mismatches = 0;
  for (let i = 0; i < values.length; i++) {
    if (ours[i] !== nativeBits[i]) {
      mismatches++;
      if (mismatches < 4) {
        console.error(
          `    mismatch ${values[i]}: ours 0x${ours[i].toString(16)}, native 0x${nativeBits[i].toString(16)}`,
        );
      }
    }
  }
  check("encoder matches native Float16Array", mismatches === 0, `${mismatches} mismatches`);

  // The encoder must also agree with the decoder on zero, the fp16 max, infinities.
  check(
    "encoded fp16 max decodes to 65504",
    fp16BitsToNumber(float32ToFp16Bits(Float32Array.from([65504]))[0]) === 65504,
  );
} else {
  console.log("  SKIP Float16Array oracle (not available in this Node)");
}

console.log(failures === 0 ? "\nRESULT: PASS" : `\nRESULT: FAIL (${failures})`);
if (failures > 0) process.exitCode = 1;
