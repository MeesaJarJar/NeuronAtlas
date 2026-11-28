/**
 * Turn the probed UNet's cross-attention outputs into per-concept maps and
 * value activations for the visualization.
 *
 * Attention normalization (also documented in README.md):
 * -----------------------------------------------------------------------------
 * The probed graph exposes head-averaged attention after a softmax over all 77
 * key positions (BOS, prompt tokens, EOS, padding). That is the model's true
 * attention distribution. For attribution we keep only the real prompt tokens
 * and renormalize each spatial site so its concept weights sum to 1:
 *
 *     w(c, s) = attn[s, p_c] / sum_{prompt t} attn[s, p_t]
 *
 * This makes maps comparable across sites and prompts even though the special
 * and padding tokens can absorb a large part of the mass. `importance` is
 * computed from the *raw* (pre-renormalization) probabilities instead: the mean
 * attention mass each concept receives over space and depth. Using the
 * renormalized maps there would give every concept exactly 1 / nConcepts.
 *
 * A legacy path computes the same quantities from raw q/k probes when the
 * manifest predates the in-graph attention outputs. It is only used when
 * `layer.attn` is absent.
 */
import type { Tensor } from "onnxruntime-web/webgpu";
import type { ConceptToken, LayerProbe, ManifestLayer, ModelManifest } from "../types";
import { tensorToFloat32 } from "./fp16";

export interface ProbeProgress {
  /** Zero-based layer index. */
  index: number;
  /** Number of layers completed, 1..total. */
  done: number;
  total: number;
  label: string;
  /** Milliseconds since computeProbes() started. */
  ms: number;
}

export type ProbeProgressCallback = (progress: ProbeProgress) => void;

/**
 * Normalize raw per-token attention mass into percentages that sum to 100.
 * This is the token-list readout: it measures the share of prompt-token
 * cross-attention mass, not pixel attribution. Zero/negative/non-finite
 * entries are ignored; an all-zero input returns all zeros.
 */
export function attentionShares(mass: ArrayLike<number>): Float32Array {
  const shares = new Float32Array(mass.length);
  let total = 0;
  for (let i = 0; i < mass.length; i++) {
    const value = Number(mass[i]);
    if (Number.isFinite(value) && value > 0) total += value;
  }
  if (total <= 0) return shares;
  for (let i = 0; i < mass.length; i++) {
    const value = Number(mass[i]);
    if (Number.isFinite(value) && value > 0) shares[i] = (value / total) * 100;
  }
  return shares;
}

const now = (): number =>
  typeof performance !== "undefined" ? performance.now() : Date.now();

function requireTensor(
  qkv: Map<string, Tensor>,
  name: string,
  info: ManifestLayer,
  slot: "attn" | "attnHeads" | "q" | "k" | "v",
): Tensor {
  const tensor = qkv.get(name);
  if (!tensor) {
    throw new Error(
      `Missing probe output "${name}" for layer ${info.index} "${info.label}" (${slot}). ` +
        "The UNet session did not return it. Ensure public/models/manifest.json matches the " +
        "probed model (unet-probed.onnx) and re-run the model preparation if needed.",
    );
  }
  return tensor;
}

function validateDims(
  tensor: Tensor,
  info: ManifestLayer,
  slot: string,
  expected: readonly number[],
): void {
  const dims = tensor.dims;
  let ok = dims.length === expected.length;
  if (ok) {
    for (let i = 0; i < dims.length; i++) {
      if (expected[i] >= 0 && dims[i] !== expected[i]) {
        ok = false;
        break;
      }
    }
  }
  if (!ok) {
    throw new Error(
      `Probe "${slot}" for layer ${info.index} "${info.label}" has shape [${dims.join(", ")}], ` +
        `expected [${expected.map((d) => (d < 0 ? "?" : String(d))).join(", ")}]. ` +
        "manifest.json and unet-probed.onnx disagree.",
    );
  }
}

/** New contract: read in-graph attention + v directly. */
function probeFromAttn(
  info: ManifestLayer,
  qkv: Map<string, Tensor>,
  positions: Int32Array,
  nConcepts: number,
): { probe: LayerProbe; layerSum: Float64Array } {
  const attnName = info.attn;
  if (!attnName) throw new Error(`Layer ${info.index} "${info.label}" has no attn tensor name`);
  const attnTensor = requireTensor(qkv, attnName, info, "attn");
  const vTensor = requireTensor(qkv, info.v, info, "v");

  const sites = info.res * info.res;
  const channels = info.channels;
  if (!Number.isInteger(info.res) || info.res <= 0 || !Number.isInteger(channels) || channels <= 0) {
    throw new Error(`Layer ${info.index} "${info.label}" has invalid res/channels in manifest.json`);
  }

  validateDims(attnTensor, info, "attn", [1, sites, -1]);
  const seqLen = attnTensor.dims[2];
  if (!Number.isInteger(seqLen) || seqLen <= 0) {
    throw new Error(`Layer ${info.index} "${info.label}": invalid attention sequence length ${seqLen}`);
  }
  validateDims(vTensor, info, "v", [1, seqLen, channels]);
  for (let c = 0; c < nConcepts; c++) {
    if (positions[c] < 0 || positions[c] >= seqLen) {
      throw new Error(
        `Concept token position ${positions[c]} is outside the attention sequence (${seqLen}) ` +
          `for layer ${info.index} "${info.label}".`,
      );
    }
  }

  const attn = tensorToFloat32(attnTensor);
  const v = tensorToFloat32(vTensor);
  const attnOut = new Float32Array(nConcepts * sites);
  const vOut = new Float32Array(nConcepts * channels);
  for (let c = 0; c < nConcepts; c++) {
    const src = positions[c] * channels;
    vOut.set(v.subarray(src, src + channels), c * channels);
  }

  const layerSum = new Float64Array(nConcepts);
  const uniform = nConcepts > 0 ? 1 / nConcepts : 0;
  for (let s = 0; s < sites; s++) {
    const row = s * seqLen;
    let denom = 0;
    for (let c = 0; c < nConcepts; c++) {
      const value = attn[row + positions[c]];
      if (value > 0) denom += value;
    }
    if (denom > 0) {
      const inv = 1 / denom;
      for (let c = 0; c < nConcepts; c++) {
        const pos = positions[c];
        const rawValue = attn[row + pos];
        const value = rawValue > 0 ? rawValue : 0;
        attnOut[c * sites + s] = value * inv;
        layerSum[c] += value;
      }
    } else {
      // Degenerate row (all real-token probabilities underflowed to zero).
      for (let c = 0; c < nConcepts; c++) attnOut[c * sites + s] = uniform;
    }
  }

  let headsOut: Float32Array | undefined;
  const headCount = info.headCount ?? info.heads;
  if (info.attnHeads && Number.isInteger(headCount) && headCount > 0) {
    const headsTensor = requireTensor(qkv, info.attnHeads, info, "attnHeads");
    validateDims(headsTensor, info, "attnHeads", [headCount, sites, seqLen]);
    const rawHeads = tensorToFloat32(headsTensor);
    headsOut = new Float32Array(headCount * nConcepts * sites);
    for (let h = 0; h < headCount; h++) {
      const headBase = h * sites * seqLen;
      const outBase = h * nConcepts * sites;
      for (let s = 0; s < sites; s++) {
        const row = headBase + s * seqLen;
        let denom = 0;
        for (let c = 0; c < nConcepts; c++) {
          const value = rawHeads[row + positions[c]];
          if (value > 0) denom += value;
        }
        const inv = denom > 0 ? 1 / denom : 0;
        for (let c = 0; c < nConcepts; c++) {
          const rawValue = rawHeads[row + positions[c]];
          headsOut[outBase + c * sites + s] =
            denom > 0 ? (rawValue > 0 ? rawValue : 0) * inv : uniform;
        }
      }
    }
  }

  return { probe: { info, attn: attnOut, v: vOut, ...(headsOut ? { attnHeads: headsOut } : {}) }, layerSum };
}

/**
 * Legacy contract: raw q/k projection outputs, [1, sites, channels] and
 * [1, 77, channels]. Recomputes head attention in JS.
 */
function probeFromQk(
  info: ManifestLayer,
  qkv: Map<string, Tensor>,
  positions: Int32Array,
  nConcepts: number,
): { probe: LayerProbe; layerSum: Float64Array } {
  if (!info.q || !info.k) {
    throw new Error(
      `Layer ${info.index} "${info.label}" has neither an "attn" output nor legacy "q"/"k" outputs. ` +
        "Re-run the model preparation to generate a probed UNet with attention outputs.",
    );
  }
  const qTensor = requireTensor(qkv, info.q, info, "q");
  const kTensor = requireTensor(qkv, info.k, info, "k");
  const vTensor = requireTensor(qkv, info.v, info, "v");

  const sites = info.res * info.res;
  const channels = info.channels;
  const heads = info.heads;
  if (!Number.isInteger(heads) || heads <= 0 || channels % heads !== 0) {
    throw new Error(
      `Layer ${info.index} "${info.label}": channels ${channels} is not divisible by heads ${heads}.`,
    );
  }
  const headDim = channels / heads;

  validateDims(qTensor, info, "q", [1, sites, channels]);
  validateDims(kTensor, info, "k", [1, -1, channels]);
  const seqLen = kTensor.dims[1];
  validateDims(vTensor, info, "v", [1, seqLen, channels]);
  for (let c = 0; c < nConcepts; c++) {
    if (positions[c] < 0 || positions[c] >= seqLen) {
      throw new Error(
        `Concept token position ${positions[c]} is outside key/value length ${seqLen} ` +
          `for layer ${info.index} "${info.label}".`,
      );
    }
  }

  const q = tensorToFloat32(qTensor);
  const k = tensorToFloat32(kTensor);
  const v = tensorToFloat32(vTensor);
  const attn = new Float32Array(nConcepts * sites);
  const vOut = new Float32Array(nConcepts * channels);
  for (let c = 0; c < nConcepts; c++) {
    const src = positions[c] * channels;
    vOut.set(v.subarray(src, src + channels), c * channels);
  }

  const logits = new Float32Array(seqLen); // reused, never allocated per site
  const kOffsets = new Int32Array(seqLen); // per-head channel offsets, reused
  const invSqrt = 1 / Math.sqrt(headDim);
  const uniform = nConcepts > 0 ? 1 / nConcepts : 0;
  const layerSum = new Float64Array(nConcepts);

  for (let h = 0; h < heads; h++) {
    const headOffset = h * headDim;
    for (let j = 0; j < seqLen; j++) kOffsets[j] = j * channels + headOffset;
    for (let s = 0; s < sites; s++) {
      const qOffset = s * channels + headOffset;
      let maxLogit = -Infinity;
      for (let j = 0; j < seqLen; j++) {
        const kOffset = kOffsets[j];
        let dot = 0;
        for (let d = 0; d < headDim; d++) dot += q[qOffset + d] * k[kOffset + d];
        const logit = dot * invSqrt;
        logits[j] = logit;
        if (logit > maxLogit) maxLogit = logit;
      }

      let total = 0;
      for (let j = 0; j < seqLen; j++) {
        const value = Math.exp(logits[j] - maxLogit);
        logits[j] = value;
        total += value;
      }
      const invTotal = total > 0 ? 1 / total : 0;

      let conceptMass = 0;
      for (let c = 0; c < nConcepts; c++) {
        const p = logits[positions[c]] * invTotal;
        layerSum[c] += p / heads;
        conceptMass += p;
      }
      const invConceptMass = conceptMass > 1e-12 ? 1 / conceptMass : 0;
      for (let c = 0; c < nConcepts; c++) {
        const p = logits[positions[c]] * invTotal;
        const weight =
          invConceptMass > 0 ? p * invConceptMass : uniform;
        attn[c * sites + s] += weight / heads;
      }
    }
  }

  return { probe: { info, attn, v: vOut }, layerSum };
}

/**
 * Compute per-layer concept maps and global importance.
 *
 * @param manifest parsed ModelManifest
 * @param tokenizerIds padded 77-id sequence (used to sanity-check token positions)
 * @param concepts real prompt tokens from tokenizer.ts
 * @param qkv probe tensors keyed by the exact names in the manifest
 * @param onProgress called after every layer
 */
export async function computeProbes(
  manifest: ModelManifest,
  tokenizerIds: number[],
  concepts: ConceptToken[],
  qkv: Map<string, Tensor>,
  onProgress?: ProbeProgressCallback,
): Promise<{
  layers: LayerProbe[];
  importance: Float32Array;
  attentionShare: Float32Array;
  ms: number;
}> {
  const started = now();
  const totalLayers = manifest.layers.length;
  const nConcepts = concepts.length;
  const positions = new Int32Array(nConcepts);
  for (let c = 0; c < nConcepts; c++) {
    const concept = concepts[c];
    if (!Number.isInteger(concept.index) || concept.index < 0 || concept.index >= tokenizerIds.length) {
      throw new Error(
        `Concept "${concept.text}" has out-of-range sequence index ${concept.index} (sequence length ${tokenizerIds.length}).`,
      );
    }
    if (tokenizerIds[concept.index] !== concept.id) {
      throw new Error(
        `Concept "${concept.text}" at index ${concept.index} has id ${concept.id}, but the tokenizer sequence has ${tokenizerIds[concept.index]}.`,
      );
    }
    positions[c] = concept.index;
  }

  const layers: LayerProbe[] = new Array(totalLayers);
  const importanceSum = new Float64Array(nConcepts);

  for (let li = 0; li < totalLayers; li++) {
    const info = manifest.layers[li];
    let result: { probe: LayerProbe; layerSum: Float64Array };
    if (info.attn) {
      result = probeFromAttn(info, qkv, positions, nConcepts);
    } else if (info.q && info.k) {
      result = probeFromQk(info, qkv, positions, nConcepts);
    } else {
      throw new Error(
        `Layer ${info.index} "${info.label}" has no probe outputs in manifest.json. ` +
          'Expected "attn" (preferred) or "q"/"k" (legacy), plus "v".',
      );
    }
    const sites = info.res * info.res;
    for (let c = 0; c < nConcepts; c++) importanceSum[c] += result.layerSum[c] / sites;

    layers[li] = result.probe;
    onProgress?.({
      index: li,
      done: li + 1,
      total: totalLayers,
      label: info.label,
      ms: now() - started,
    });
    // Yield so the page can repaint between layers.
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  }

  const importance = new Float32Array(nConcepts);
  let max = 0;
  for (let c = 0; c < nConcepts; c++) {
    const mean = totalLayers > 0 ? importanceSum[c] / totalLayers : 0;
    importance[c] = mean;
    if (mean > max) max = mean;
  }
  if (max > 0) {
    for (let c = 0; c < nConcepts; c++) {
      importance[c] = Math.min(1, Math.max(0, importance[c] / max));
    }
  }

  const attentionShare = attentionShares(importanceSum);
  return { layers, importance, attentionShare, ms: now() - started };
}
