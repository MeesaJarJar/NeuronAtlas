/**
 * Shared contracts for the whole app.
 *
 * Coordinate conventions
 * ----------------------
 * - Every UNet cross-attention layer stores its head-averaged attention as a
 *   token-major Float32Array: [concept0 * res*res ... conceptN * res*res].
 * - `v` stores the value-projection activation for each concept (prompt token)
 *   and channel: [concept0 * channels ... conceptN * channels].
 * - All tensor values are raw; renderers choose their own normalization.
 */

export interface ManifestLayer {
  index: number;
  key: string;
  label: string;
  block: "down" | "mid" | "up";
  res: number;
  heads: number;
  channels: number;
  /** Optional legacy raw probe. Prefer `attn` when present. */
  q?: string;
  k?: string;
  /** Optional per-head attention output, [heads, res*res, 77] fp16. */
  attnHeads?: string;
  attnHeadsDtype?: "float16" | "float32";
  /** Head count for `attnHeads` (same as `heads`). */
  headCount?: number;
  /** Head-averaged cross-attention output, [1, res*res, 77]. */
  attn?: string;
  attnDtype?: "float16" | "float32";
  /** Value projection output, [1, 77, channels]. */
  v: string;
  vdtype?: "float16" | "float32";
  dtype?: "float16" | "float32";
  /** Steering inputs added by the model preparation (one pair per layer). */
  override?: string;
  mask?: string;
  steerDtype?: "float16" | "float32";
}

export type SteerMode = "boost" | "suppress" | "replace";

/** Painting request sent to the pipeline. `mask` is [res*res], 0..1. */
export interface SteerRequest {
  layer: number;
  mask: Float32Array;
  /** Index into ActivationSet.tokens. */
  concept: number;
  mode: SteerMode;
  /** 0..1 brush intensity. */
  strength: number;
  /** Apply the same spatial edit to all 16 cross-attention layers. */
  applyAll?: boolean;
}

export interface ModelManifest {
  version: number;
  pipeline: {
    width: number;
    height: number;
    latent: number;
    sigma: number;
    timestep: number;
    vaeScaling: number;
    maxSeq: number;
  };
  models: {
    textEncoder: { path: string; bytes: number; input: string; output: string };
    unet: { path: string; bytes: number };
    vaeDecoder: { path: string; bytes: number; input: string; output: string };
    tokenizer: { vocab: string; merges: string };
  };
  layers: ManifestLayer[];
}

/** A real (non-padding) prompt token, excluding BOS/EOS. */
export interface ConceptToken {
  /** Position in the 77-token CLIP sequence. */
  index: number;
  id: number;
  /** Display text, e.g. "snowy" or "window". */
  text: string;
  color: string;
}

export interface LayerProbe {
  info: ManifestLayer;
  /** [nConcepts * res * res], token-major. Head-averaged softmax. */
  attn: Float32Array;
  /** [nConcepts * channels], token-major. Raw value projection. */
  v: Float32Array;
  /**
   * Optional per-head attention, [heads * nConcepts * res * res], head-major
   * then token-major. Present only when the probed graph exposes per-head
   * attention; `info.heads` is the head count.
   */
  attnHeads?: Float32Array;
}

export interface Timings {
  textEncoder?: number;
  unet?: number;
  vae?: number;
  probe?: number;
  total?: number;
}

export interface ActivationSet {
  prompt: string;
  seed: number;
  tokens: ConceptToken[];
  layers: LayerProbe[];
  /** [nConcepts] in 0..1, mean attention over space and depth. */
  importance: Float32Array;
  /**
   * [nConcepts] percent of prompt-token cross-attention mass, summed over
   * every probed layer and spatial site. Values sum to 100 (special/padding
   * positions excluded). Optional for old/mock activation sets.
   */
  attentionShare?: Float32Array;
  /** 512x512 RGBA render. */
  image: ImageData;
  timings: Timings;
}

export type ViewMode = "volume" | "cloud" | "explode";
export type VolumeLens = "concept" | "delta" | "entropy";
export type OverlayMode = "concept" | "dominant" | "entropy";
export type MatrixMode = "layers" | "coactivation";
export type SomTargetMode = "neuron" | "spatial";

export interface SomRequest {
  mode: SomTargetMode;
  nTokens: number;
  /** Grid edge length. Default 32. */
  grid?: number;
  /** Training epochs. Default 30. */
  epochs?: number;
  layers: Array<{
    res: number;
    channels: number;
    /** attn tensor for spatial mode, v tensor for neuron mode. */
    data: Float32Array;
  }>;
}

export interface SomResult {
  mode: SomTargetMode;
  grid: number;
  nNeurons: number;
  nTokens: number;
  /** [grid*grid] assigned neuron count. */
  counts: Uint32Array;
  /** [grid*grid] dominant concept index. */
  dominant: Uint8Array;
  /** [grid*grid] fraction of neurons sharing the dominant concept, 0..1. */
  purity: Float32Array;
  /** [grid*grid] mean distance to neighbours, normalized 0..1. */
  uMatrix: Float32Array;
  /** [grid*grid * layerCount], row-normalized layer membership. */
  layerMix: Float32Array;
  /** [grid*grid * nTokens], mean normalized concept response per cell. */
  cellConcepts: Float32Array;
  /** [nNeurons] BMU cell index. */
  assignments: Uint32Array;
  /** [nNeurons] source layer index. */
  layerOf: Uint8Array;
  /** [nNeurons] channel (neuron mode) or spatial position (spatial mode). */
  unitOf: Uint32Array;
  /** [nNeurons * 3] PCA projection for the cloud view, unit cube. */
  positions: Float32Array;
  /** PCA explained variance for the three axes, 0..1. */
  pcaVariance: [number, number, number];
  /** ms spent training/assigning. */
  ms: number;
}

export interface SomCellInfo {
  cell: number;
  count: number;
  dominant: number;
  purity: number;
  concepts: Array<{ index: number; mean: number }>;
  layers: number[];
  neurons: Array<{ layer: number; unit: number }>;
}

/* ───────────────────────── image → concepts ───────────────────────── */

export interface VisionManifest {
  version: number;
  model: {
    path: string;
    bytes: number;
    input: string;
    output: string;
    size: number;
    mean: number[];
    std: number[];
    dtype: "float16" | "float32";
  };
  concepts: {
    path: string;
    meta: string;
    count: number;
    dim: number;
    dtype: "float16" | "float32";
  };
}

export interface VisionConceptMeta {
  word: string;
  tokens: string[];
  category?: string;
}

export interface VisionConcept extends VisionConceptMeta {
  /** Cosine similarity to the image embedding. */
  score: number;
}

export interface VisionResult {
  concepts: VisionConcept[];
  ms: number;
}

export interface VisionProgress {
  stage: string;
  loaded: number;
  total: number;
  fraction: number;
  cached: boolean;
}
