/**
 * Attention-steering rows for the probed SD-Turbo UNet.
 *
 * The prepared graph replaces each cross-attention probability row with
 *
 *     new = (1 - mask[s]) * softmax[s] + mask[s] * override[s]
 *
 * where `override[s]` is a full distribution over the 77 CLIP positions. One
 * override is broadcast over all heads, so the base rows here are the
 * head-averaged `attn` probe of the un-edited render.
 *
 * Everything in this module is pure (no ORT, no DOM): `sd.ts` encodes the
 * returned f32 buffers as fp16 tensor inputs. Keeping the row math separate
 * makes it testable without a browser or the 1.7 GB model.
 */
import type { SteerMode } from "../types";

/** Base attention for one layer: head-averaged softmax rows [sites*seqLen]. */
export interface SteerAttentionBase {
  data: Float32Array;
  /** res * res spatial sites. */
  sites: number;
  /** CLIP sequence length (77 for SD 2.1 / SD-Turbo). */
  seqLen: number;
}

export interface SteerLayerEdit {
  /** [sites] brush mask in 0..1; values outside the range are clamped. */
  mask: ArrayLike<number>;
  /** Target position in the CLIP sequence (the edited concept token). */
  target: number;
  /** Positions of every real prompt token (BOS/EOS/padding excluded). */
  conceptPositions: readonly number[];
  mode: SteerMode;
  /** Brush intensity, clamped to 0..1. */
  strength: number;
}

export interface SteerLayerBuffers {
  /** [sites] clamped mask. */
  mask: Float32Array;
  /**
   * [sites * seqLen] override rows. Rows with mask 0 are all zeros (the graph
   * ignores them); every other row is non-negative and sums to 1.
   */
  override: Float32Array;
}

/** One edit applied either to `layer` or, with `applyAll`, to every layer. */
export interface SteerPlanRequest {
  /** Layer whose res defines `mask`. */
  layer: number;
  /** True: edit every layer; false/undefined: only `layer`. */
  applyAll?: boolean;
  /** [sourceRes * sourceRes] brush mask in 0..1. */
  mask: ArrayLike<number>;
  /** Target position in the CLIP sequence (the edited concept token). */
  target: number;
  /** Positions of every real prompt token (BOS/EOS/padding excluded). */
  conceptPositions: readonly number[];
  mode: SteerMode;
  /** Brush intensity, clamped to 0..1. */
  strength: number;
}

export interface SteerLayerPlan extends SteerLayerBuffers {
  /** Index into the manifest/base layer array. */
  index: number;
  sites: number;
  seqLen: number;
}

const MODES: readonly SteerMode[] = ["boost", "suppress", "replace"];

/** Clamp to 0..1; NaN and infinities become 0. */
export function clamp01(value: number): number {
  if (!Number.isFinite(value) || value <= 0) return 0;
  return value >= 1 ? 1 : value;
}

/**
 * Bilinear resize of a square spatial brush mask.
 *
 * Uses pixel-center coordinates and clamps at the edges (`align_corners=false`
 * style), so upsampling a 16x16 mask to 64x64 covers the same canvas region
 * without shifting it by half a site. The result is clamped to 0..1.
 */
export function resampleMask(
  mask: ArrayLike<number>,
  sourceRes: number,
  targetRes: number,
): Float32Array {
  if (!Number.isInteger(sourceRes) || sourceRes <= 0) {
    throw new Error(`resampleMask: invalid source res ${sourceRes}`);
  }
  if (!Number.isInteger(targetRes) || targetRes <= 0) {
    throw new Error(`resampleMask: invalid target res ${targetRes}`);
  }
  if (mask.length !== sourceRes * sourceRes) {
    throw new Error(
      `resampleMask: mask has ${mask.length} values, expected ${sourceRes * sourceRes} ` +
        `for res ${sourceRes}`,
    );
  }
  if (sourceRes === targetRes) {
    // Same resolution: use the brush as-is. buildSteerLayer clamps into its
    // own output buffer, so the caller's array is never mutated.
    return mask instanceof Float32Array ? mask : Float32Array.from(mask);
  }

  const out = new Float32Array(targetRes * targetRes);
  const scale = sourceRes / targetRes;
  const last = sourceRes - 1;
  for (let y = 0; y < targetRes; y++) {
    const sy = Math.min(last, Math.max(0, (y + 0.5) * scale - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(last, y0 + 1);
    const wy = sy - y0;
    for (let x = 0; x < targetRes; x++) {
      const sx = Math.min(last, Math.max(0, (x + 0.5) * scale - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(last, x0 + 1);
      const wx = sx - x0;
      const top = mask[y0 * sourceRes + x0] * (1 - wx) + mask[y0 * sourceRes + x1] * wx;
      const bottom =
        mask[y1 * sourceRes + x0] * (1 - wx) + mask[y1 * sourceRes + x1] * wx;
      out[y * targetRes + x] = clamp01(top * (1 - wy) + bottom * wy);
    }
  }
  return out;
}

/**
 * Copy a base attention row into `row`, drop non-finite/negative values, and
 * normalize it to sum 1. fp16 round-off can leave a row at 0.9995; the row
 * math below assumes an exact distribution.
 */
function loadBaseRow(
  base: Float32Array,
  offset: number,
  seqLen: number,
  row: Float32Array,
): void {
  let sum = 0;
  for (let j = 0; j < seqLen; j++) {
    const value = base[offset + j];
    const clean = Number.isFinite(value) && value > 0 ? value : 0;
    row[j] = clean;
    sum += clean;
  }
  if (sum > 0) {
    const inv = 1 / sum;
    for (let j = 0; j < seqLen; j++) row[j] *= inv;
  } else {
    // Degenerate base row: spread the mass uniformly.
    row.fill(1 / seqLen);
  }
}

/** Clamp, drop non-finite values, and normalize `row` to sum 1. */
function normalizeRow(row: Float32Array, seqLen: number): void {
  let sum = 0;
  for (let j = 0; j < seqLen; j++) {
    const value = row[j];
    const clean = Number.isFinite(value) && value > 0 ? value : 0;
    row[j] = clean;
    sum += clean;
  }
  if (sum > 0) {
    const inv = 1 / sum;
    for (let j = 0; j < seqLen; j++) row[j] *= inv;
  } else {
    row.fill(1 / seqLen);
  }
}

/**
 * Build the mask/override buffers for one layer from the base (un-edited)
 * head-averaged attention.
 *
 * Row transforms, applied independently per spatial site:
 *
 * - boost:    row[target] *= 1 + 3*strength; renormalize the full row.
 * - suppress: row[target] *= max(0, 1 - strength); renormalize the full row.
 * - replace:  conceptMass = sum(row at real concept positions); padMass =
 *   1 - conceptMass. The replacement keeps non-concept mass and puts all
 *   concept mass on the target. Then
 *   row = (1 - strength) * row + strength * replacement.
 *
 * Rows whose mask is 0 are written as zeros.
 */
export function buildSteerLayer(
  base: SteerAttentionBase,
  edit: SteerLayerEdit,
): SteerLayerBuffers {
  const { sites, seqLen } = base;
  if (!Number.isInteger(sites) || sites <= 0 || !Number.isInteger(seqLen) || seqLen <= 0) {
    throw new Error(`buildSteerLayer: invalid geometry sites=${sites}, seqLen=${seqLen}`);
  }
  if (base.data.length !== sites * seqLen) {
    throw new Error(
      `buildSteerLayer: base attention has ${base.data.length} values, expected ${sites * seqLen}`,
    );
  }
  if (edit.mask.length !== sites) {
    throw new Error(`buildSteerLayer: mask has ${edit.mask.length} values, expected ${sites}`);
  }
  if (!Number.isInteger(edit.target) || edit.target < 0 || edit.target >= seqLen) {
    throw new Error(
      `buildSteerLayer: target position ${edit.target} is outside the sequence (${seqLen})`,
    );
  }
  if (!MODES.includes(edit.mode)) {
    throw new Error(`buildSteerLayer: unknown mode "${String(edit.mode)}"`);
  }

  const conceptMask = new Uint8Array(seqLen);
  for (const position of edit.conceptPositions) {
    if (!Number.isInteger(position) || position < 0 || position >= seqLen) {
      throw new Error(
        `buildSteerLayer: concept position ${position} is outside the sequence (${seqLen})`,
      );
    }
    conceptMask[position] = 1;
  }

  const strength = clamp01(edit.strength);
  const blend = 1 - strength;
  const mask = new Float32Array(sites);
  const override = new Float32Array(sites * seqLen);
  const row = new Float32Array(seqLen);
  const target = edit.target;

  for (let s = 0; s < sites; s++) {
    const maskValue = clamp01(edit.mask[s]);
    mask[s] = maskValue;
    // The graph multiplies these rows by 0; keep them exactly zero so a
    // zero mask is bit-for-bit a no-op.
    if (maskValue === 0) continue;

    const offset = s * seqLen;
    loadBaseRow(base.data, offset, seqLen, row);

    if (edit.mode === "boost") {
      row[target] *= 1 + 3 * strength;
      normalizeRow(row, seqLen);
    } else if (edit.mode === "suppress") {
      row[target] *= Math.max(0, 1 - strength);
      normalizeRow(row, seqLen);
    } else {
      let conceptMass = 0;
      for (let j = 0; j < seqLen; j++) {
        if (conceptMask[j] === 1) conceptMass += row[j];
      }
      // Both row and replacement sum to 1: the replacement keeps the
      // non-concept (BOS/EOS/pad) mass and hands all concept mass to the
      // target. In-place is safe: only the current element is read.
      for (let j = 0; j < seqLen; j++) {
        const replacement = j === target ? conceptMass : conceptMask[j] === 1 ? 0 : row[j];
        row[j] = blend * row[j] + strength * replacement;
      }
      normalizeRow(row, seqLen);
    }

    override.set(row, offset);
  }

  return { mask, override };
}

function exactRes(sites: number, label: string): number {
  if (!Number.isInteger(sites) || sites <= 0) {
    throw new Error(`buildSteerLayers: ${label} has invalid site count ${sites}`);
  }
  const res = Math.round(Math.sqrt(sites));
  if (res * res !== sites) {
    throw new Error(`buildSteerLayers: ${label} site count ${sites} is not a square`);
  }
  return res;
}

/**
 * Build edited buffers for one layer or for every layer.
 *
 * `edit.mask` is expressed at the selected layer's resolution and bilinearly
 * resampled to each target layer. Every target layer uses its own base
 * attention; layers outside the target set are not returned (the caller feeds
 * zeros for them). `applyAll` therefore returns one plan per manifest layer,
 * while the default returns exactly one plan.
 */
export function buildSteerLayers(
  baseLayers: readonly (SteerAttentionBase | null)[],
  edit: SteerPlanRequest,
): SteerLayerPlan[] {
  if (baseLayers.length === 0) {
    throw new Error("buildSteerLayers: no layers");
  }
  if (!Number.isInteger(edit.layer) || edit.layer < 0 || edit.layer >= baseLayers.length) {
    throw new Error(
      `buildSteerLayers: layer ${edit.layer} is out of range (0..${baseLayers.length - 1})`,
    );
  }
  const source = baseLayers[edit.layer];
  if (!source) {
    throw new Error(`buildSteerLayers: no base attention for source layer ${edit.layer}`);
  }
  const sourceRes = exactRes(source.sites, `layer ${edit.layer}`);
  if (edit.mask.length !== source.sites) {
    throw new Error(
      `buildSteerLayers: mask has ${edit.mask.length} values, expected ${source.sites} ` +
        `(res ${sourceRes}) for layer ${edit.layer}`,
    );
  }

  const indices: number[] = [];
  if (edit.applyAll) {
    for (let index = 0; index < baseLayers.length; index++) indices.push(index);
  } else {
    indices.push(edit.layer);
  }

  const plans: SteerLayerPlan[] = [];
  for (const index of indices) {
    const base = baseLayers[index];
    if (!base) {
      throw new Error(
        `buildSteerLayers: ${edit.applyAll ? "applyAll needs base attention for every layer; " : ""}` +
          `layer ${index} has none`,
      );
    }
    if (base.seqLen !== source.seqLen) {
      throw new Error(
        `buildSteerLayers: layer ${index} sequence length ${base.seqLen} != ` +
          `source layer ${edit.layer} sequence length ${source.seqLen}`,
      );
    }
    const res = exactRes(base.sites, `layer ${index}`);
    const mask = resampleMask(edit.mask, sourceRes, res);
    const buffers = buildSteerLayer(base, {
      mask,
      target: edit.target,
      conceptPositions: edit.conceptPositions,
      mode: edit.mode,
      strength: edit.strength,
    });
    plans.push({
      index,
      sites: base.sites,
      seqLen: base.seqLen,
      mask: buffers.mask,
      override: buffers.override,
    });
  }
  return plans;
}
