/**
 * Browser-side CLIP ViT-H/14 vision encoder (ONNX Runtime Web).
 *
 * Image -> CLIP projected image embedding -> cosine match against a concept
 * bank. Everything (paths, tensor names, input size, mean/std, dtypes) comes
 * from `public/models/vision-manifest.json`; nothing about the export is
 * hardcoded here except the standard CLIP preprocessing contract.
 *
 * The ONNX model is ~1.2 GB. Like `SDPipeline`, it is streamed into Cache
 * Storage and the downloaded ArrayBuffer is kept alive for as long as the ORT
 * session exists (sessions use `use_ort_model_bytes_directly`, so ORT does not
 * copy the model bytes).
 *
 * This module deliberately has no top-level ORT import: `load()` dynamically
 * imports `./ort` so the pure preprocessing/concept helpers can be tested in
 * Node without an ORT runtime or a browser.
 */
import type {
  VisionConcept,
  VisionConceptMeta,
  VisionManifest,
  VisionProgress,
  VisionResult,
} from "../types";
import { float32ToFp16Bits, fp16ToFloat32, tensorToFloat32 } from "./fp16";
import type * as Ort from "onnxruntime-web/webgpu";

export type VisionInput = ImageBitmap | HTMLImageElement | Blob;

export interface VisionEncoderOptions {
  /** Base URL of the model directory. Default `/models`. */
  baseUrl?: string;
  /** Cache Storage bucket. Default `meesa-neuron-atlas-vision-v1`. */
  cacheName?: string;
}

/** Minimal RGBA pixel source accepted by `imagePixelsToTensor`. */
export interface ImagePixels {
  data: Uint8ClampedArray | Uint8Array;
  width: number;
  height: number;
}

/** Destination rectangle for a cover draw into a `size x size` canvas. */
export interface CoverPlacement {
  dx: number;
  dy: number;
  dw: number;
  dh: number;
}

/** The subset of a 2D canvas context needed for preprocessing. */
interface DrawContext {
  imageSmoothingEnabled: boolean;
  imageSmoothingQuality: ImageSmoothingQuality;
  drawImage(image: CanvasImageSource, dx: number, dy: number, dw: number, dh: number): void;
  getImageData(sx: number, sy: number, sw: number, sh: number): ImageData;
}

interface ConceptMetaFile {
  count: number;
  dim: number;
  dtype?: "float16" | "float32";
  concepts: VisionConceptMeta[];
}

type OrtModule = typeof import("onnxruntime-web/webgpu");

const DEFAULT_CACHE = "meesa-neuron-atlas-vision-v1";
const DEFAULT_TOP_K = 12;
const DOWNLOAD_REPORT_INTERVAL_MS = 100;

const now = (): number => (typeof performance !== "undefined" ? performance.now() : Date.now());

function joinUrl(base: string, path: string): string {
  if (/^[a-z]+:\/\//i.test(path)) return path;
  return `${base.replace(/\/+$/, "")}/${path.replace(/^\/+/, "")}`;
}

function errorText(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (typeof error === "string") return error;
  if (typeof error === "object" && error !== null && "message" in error) {
    const message = (error as { message?: unknown }).message;
    if (typeof message === "string") return message;
  }
  try {
    return JSON.stringify(error);
  } catch {
    return String(error);
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isDtype(value: unknown): value is "float16" | "float32" {
  return value === "float16" || value === "float32";
}

function requireString(value: unknown, what: string, url: string): string {
  if (typeof value !== "string" || value.length === 0) {
    throw new Error(`Vision manifest at ${url} is missing "${what}".`);
  }
  return value;
}

/* ───────────────────────── pure preprocessing / matching ───────────────────────── */

/**
 * Geometry for resizing the shortest image side to `size` and center-cropping
 * to a `size x size` canvas. Equivalent to CLIP's resize-shortest-side +
 * center-crop, performed in one `drawImage` call.
 */
export function coverPlacement(width: number, height: number, size: number): CoverPlacement {
  if (!isFiniteNumber(width) || width <= 0 || !isFiniteNumber(height) || height <= 0) {
    throw new Error(`coverPlacement needs positive image dimensions (got ${width}x${height}).`);
  }
  if (!isFiniteNumber(size) || size <= 0) {
    throw new Error(`coverPlacement needs a positive target size (got ${size}).`);
  }
  const scale = Math.max(size / width, size / height);
  const dw = width * scale;
  const dh = height * scale;
  return { dx: (size - dw) / 2, dy: (size - dh) / 2, dw, dh };
}

/**
 * RGBA ImageData -> normalized CHW float32, `[1, 3, size, size]` without the
 * batch dimension. Values are `(byte / 255 - mean[c]) / std[c]` using the
 * manifest's CLIP mean/std. Pure so it can be tested without a canvas.
 */
export function imagePixelsToTensor(
  pixels: ImagePixels,
  size: number,
  mean: readonly number[],
  std: readonly number[],
): Float32Array {
  if (!Number.isInteger(size) || size <= 0) {
    throw new Error(`imagePixelsToTensor needs a positive integer size (got ${size}).`);
  }
  if (pixels.width !== size || pixels.height !== size) {
    throw new Error(
      `imagePixelsToTensor expected a ${size}x${size} image, got ${pixels.width}x${pixels.height}.`,
    );
  }
  if (mean.length !== 3 || std.length !== 3) {
    throw new Error(
      `imagePixelsToTensor needs three mean and std values, got ${mean.length} and ${std.length}.`,
    );
  }
  for (let channel = 0; channel < 3; channel++) {
    if (!isFiniteNumber(mean[channel]) || !isFiniteNumber(std[channel]) || std[channel] === 0) {
      throw new Error(
        `imagePixelsToTensor: channel ${channel} has an invalid mean/std ` +
          `(${String(mean[channel])}/${String(std[channel])}). Check vision-manifest.json.`,
      );
    }
  }
  const plane = size * size;
  const needed = plane * 4;
  if (pixels.data.length < needed) {
    throw new Error(
      `imagePixelsToTensor expected ${needed} RGBA bytes, got ${pixels.data.length}.`,
    );
  }

  const out = new Float32Array(plane * 3);
  const data = pixels.data;
  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    out[i] = (data[p] / 255 - mean[0]) / std[0];
    out[plane + i] = (data[p + 1] / 255 - mean[1]) / std[1];
    out[plane * 2 + i] = (data[p + 2] / 255 - mean[2]) / std[2];
  }
  return out;
}

/**
 * L2-normalize `count` rows of `dim` values in place.
 *
 * Rows with a zero or non-finite norm are zeroed instead of producing NaNs;
 * the return value is the number of such rows (a corrupt concept bank logs a
 * warning, and those concepts simply score 0 in `analyze`).
 */
export function normalizeRows(rows: Float32Array, count: number, dim: number): number {
  if (!Number.isInteger(count) || count < 0) {
    throw new Error(`normalizeRows needs a non-negative integer row count (got ${count}).`);
  }
  if (!Number.isInteger(dim) || dim <= 0) {
    throw new Error(`normalizeRows needs a positive integer row width (got ${dim}).`);
  }
  if (rows.length !== count * dim) {
    throw new Error(
      `normalizeRows got ${rows.length} values, expected ${count} rows of ${dim} (${count * dim}).`,
    );
  }
  let zeroRows = 0;
  for (let row = 0; row < count; row++) {
    const base = row * dim;
    let sumSquares = 0;
    for (let i = 0; i < dim; i++) {
      const value = rows[base + i];
      sumSquares += value * value;
    }
    const norm = Math.sqrt(sumSquares);
    if (!Number.isFinite(norm) || norm === 0) {
      rows.fill(0, base, base + dim);
      zeroRows++;
      continue;
    }
    const inv = 1 / norm;
    for (let i = 0; i < dim; i++) rows[base + i] *= inv;
  }
  return zeroRows;
}

/** True cosine similarity; a zero-norm vector scores 0. */
export function cosineSimilarity(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) {
    throw new Error(`cosineSimilarity needs equal lengths (got ${a.length} and ${b.length}).`);
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    dot += x * y;
    normA += x * x;
    normB += y * y;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 && Number.isFinite(denom) ? dot / denom : 0;
}

/**
 * Cosine match a normalized image embedding against a concept bank.
 * `conceptVectors` is `count * dim` row-major; `meta` supplies the words.
 * Returns the top `topK` concepts sorted by cosine (not softmax), ties broken
 * by concept index for deterministic output.
 */
export function topConcepts(
  embedding: ArrayLike<number>,
  conceptVectors: Float32Array,
  meta: readonly VisionConceptMeta[],
  topK: number = DEFAULT_TOP_K,
): VisionConcept[] {
  if (!Number.isInteger(topK) || topK < 0) {
    throw new Error(`topConcepts needs a non-negative integer topK (got ${topK}).`);
  }
  const dim = embedding.length;
  if (dim === 0) throw new Error("topConcepts: the image embedding is empty.");
  if (meta.length === 0) {
    if (conceptVectors.length !== 0) {
      throw new Error(
        `topConcepts: ${conceptVectors.length} concept values but no concept metadata.`,
      );
    }
    return [];
  }
  const expected = meta.length * dim;
  if (conceptVectors.length !== expected) {
    throw new Error(
      `topConcepts: the concept bank has ${conceptVectors.length} values, expected ` +
        `${expected} (${meta.length} concepts x ${dim} dims).`,
    );
  }

  let embeddingNorm = 0;
  for (let i = 0; i < dim; i++) {
    const value = embedding[i];
    embeddingNorm += value * value;
  }
  embeddingNorm = Math.sqrt(embeddingNorm);
  if (!Number.isFinite(embeddingNorm) || embeddingNorm === 0) {
    throw new Error(
      "topConcepts: the image embedding has zero norm. The vision model returned a degenerate " +
        "output (check the ONNX export and the input preprocessing).",
    );
  }

  const scores = new Float64Array(meta.length);
  for (let concept = 0; concept < meta.length; concept++) {
    const base = concept * dim;
    let dot = 0;
    let normSquares = 0;
    for (let i = 0; i < dim; i++) {
      const value = conceptVectors[base + i];
      dot += embedding[i] * value;
      normSquares += value * value;
    }
    const norm = Math.sqrt(normSquares);
    scores[concept] = norm > 0 && Number.isFinite(norm) ? dot / (embeddingNorm * norm) : 0;
  }

  const order = new Array<number>(meta.length);
  for (let i = 0; i < meta.length; i++) order[i] = i;
  order.sort((a, b) => {
    const delta = scores[b] - scores[a];
    return delta !== 0 ? delta : a - b;
  });

  const limit = Math.min(topK, meta.length);
  const out: VisionConcept[] = new Array(limit);
  for (let rank = 0; rank < limit; rank++) {
    const index = order[rank];
    const entry = meta[index];
    out[rank] = {
      word: entry.word,
      tokens: entry.tokens.slice(),
      category: entry.category,
      score: scores[index],
    };
  }
  return out;
}

/* ───────────────────────── manifest / meta validation ───────────────────────── */

function validateManifest(raw: unknown, url: string): VisionManifest {
  if (!isRecord(raw)) throw new Error(`Vision manifest at ${url} is not a JSON object.`);
  if (!isFiniteNumber(raw.version)) {
    throw new Error(`Vision manifest at ${url} is missing a numeric "version".`);
  }
  const model = raw.model;
  if (!isRecord(model)) throw new Error(`Vision manifest at ${url} is missing "model".`);
  requireString(model.path, "model.path", url);
  if (!isFiniteNumber(model.bytes) || model.bytes <= 0) {
    throw new Error(`Vision manifest at ${url} has an invalid "model.bytes".`);
  }
  requireString(model.input, "model.input", url);
  requireString(model.output, "model.output", url);
  const size = model.size;
  if (typeof size !== "number" || !Number.isInteger(size) || size <= 0) {
    throw new Error(`Vision manifest at ${url} has an invalid "model.size".`);
  }
  if (!isDtype(model.dtype)) {
    throw new Error(
      `Vision manifest at ${url} has "model.dtype" ${String(model.dtype)}; expected "float16" or "float32".`,
    );
  }
  for (const key of ["mean", "std"] as const) {
    const values = model[key];
    if (!Array.isArray(values) || values.length !== 3 || !values.every(isFiniteNumber)) {
      throw new Error(
        `Vision manifest at ${url} needs three numeric "model.${key}" values.`,
      );
    }
    if (key === "std" && values.some((value) => value === 0)) {
      throw new Error(`Vision manifest at ${url} has a zero "model.std" value.`);
    }
  }

  const concepts = raw.concepts;
  if (!isRecord(concepts)) throw new Error(`Vision manifest at ${url} is missing "concepts".`);
  requireString(concepts.path, "concepts.path", url);
  requireString(concepts.meta, "concepts.meta", url);
  const count = concepts.count;
  const dim = concepts.dim;
  if (typeof count !== "number" || !Number.isInteger(count) || count <= 0) {
    throw new Error(`Vision manifest at ${url} has an invalid "concepts.count".`);
  }
  if (typeof dim !== "number" || !Number.isInteger(dim) || dim <= 0) {
    throw new Error(`Vision manifest at ${url} has an invalid "concepts.dim".`);
  }
  if (!isDtype(concepts.dtype)) {
    throw new Error(
      `Vision manifest at ${url} has "concepts.dtype" ${String(concepts.dtype)}; ` +
        'expected "float16" or "float32".',
    );
  }
  return raw as unknown as VisionManifest;
}

function parseConceptMeta(buffer: ArrayBuffer, url: string): ConceptMetaFile {
  let raw: unknown;
  try {
    raw = JSON.parse(new TextDecoder("utf-8").decode(buffer));
  } catch (error) {
    throw new Error(
      `Concept metadata at ${url} is not valid JSON (${errorText(error)}). ` +
        'Re-run "npm run prepare:vision".',
    );
  }
  if (!isRecord(raw)) throw new Error(`Concept metadata at ${url} is not a JSON object.`);
  const count = raw.count;
  const dim = raw.dim;
  if (typeof count !== "number" || !Number.isInteger(count) || count <= 0) {
    throw new Error(`Concept metadata at ${url} has an invalid "count".`);
  }
  if (typeof dim !== "number" || !Number.isInteger(dim) || dim <= 0) {
    throw new Error(`Concept metadata at ${url} has an invalid "dim".`);
  }
  if (raw.dtype !== undefined && !isDtype(raw.dtype)) {
    throw new Error(`Concept metadata at ${url} has an invalid "dtype".`);
  }
  if (!Array.isArray(raw.concepts)) {
    throw new Error(`Concept metadata at ${url} is missing its "concepts" array.`);
  }
  if (raw.concepts.length !== count) {
    throw new Error(
      `Concept metadata at ${url} lists ${raw.concepts.length} concepts but count is ${count}. ` +
        'Re-run "npm run prepare:vision".',
    );
  }
  const concepts: VisionConceptMeta[] = raw.concepts.map((value, index) => {
    if (!isRecord(value)) {
      throw new Error(`Concept metadata at ${url}: concepts[${index}] is not an object.`);
    }
    if (typeof value.word !== "string" || value.word.length === 0) {
      throw new Error(`Concept metadata at ${url}: concepts[${index}] has no "word".`);
    }
    if (!Array.isArray(value.tokens) || !value.tokens.every((t) => typeof t === "string")) {
      throw new Error(
        `Concept metadata at ${url}: concepts[${index}] ("${value.word}") needs a string "tokens" array.`,
      );
    }
    if (value.category !== undefined && typeof value.category !== "string") {
      throw new Error(
        `Concept metadata at ${url}: concepts[${index}] ("${value.word}") has a non-string "category".`,
      );
    }
    return {
      word: value.word,
      tokens: value.tokens.slice() as string[],
      category: value.category as string | undefined,
    };
  });
  return {
    count,
    dim,
    dtype: raw.dtype,
    concepts,
  };
}

function conceptBytes(manifest: VisionManifest): number {
  const itemBytes = manifest.concepts.dtype === "float16" ? 2 : 4;
  return manifest.concepts.count * manifest.concepts.dim * itemBytes;
}

function decodeConcepts(
  buffer: ArrayBuffer,
  manifest: VisionManifest,
  meta: ConceptMetaFile,
  url: string,
): Float32Array {
  const { count, dim, dtype } = manifest.concepts;
  const expected = conceptBytes(manifest);
  if (buffer.byteLength !== expected) {
    throw new Error(
      `Concept binary at ${url} has ${buffer.byteLength} bytes, expected ${expected} ` +
        `(${count} x ${dim} ${dtype}). Re-run "npm run prepare:vision".`,
    );
  }
  let values: Float32Array;
  if (dtype === "float16") {
    // Host platforms are little-endian; the contract stores fp16 words that way.
    values = fp16ToFloat32(new Uint16Array(buffer));
  } else {
    values = new Float32Array(buffer);
  }
  if (values.length !== count * dim) {
    throw new Error(
      `Concept binary at ${url} decoded to ${values.length} values, expected ${count * dim}.`,
    );
  }
  if (meta.dtype !== undefined && meta.dtype !== dtype) {
    throw new Error(
      `Concept metadata at ${url} says dtype "${meta.dtype}" but vision-manifest.json says ` +
        `"${dtype}". Re-run "npm run prepare:vision".`,
    );
  }
  const zeroRows = normalizeRows(values, count, dim);
  if (zeroRows > 0) {
    console.warn(
      `[vision] ${zeroRows} concept row(s) have a zero/non-finite norm and were zeroed; ` +
        "those concepts will score 0.",
    );
  }
  return values;
}

/* ───────────────────────── progress / downloads ───────────────────────── */

/**
 * Cumulative download accounting. Per-item `loaded`/`total` are kept in the
 * callback for compatibility with the SD pipeline, while `fraction` is
 * cumulative over the manifest, meta, concept bank and model. Cached assets
 * count as fully loaded immediately, so the bar moves 0 -> 1 monotonically.
 */
class VisionProgressTracker {
  private total = 0;
  private loaded = 0;
  private lastReport = 0;
  private readonly callback: (progress: VisionProgress) => void;

  constructor(callback: (progress: VisionProgress) => void) {
    this.callback = callback;
  }

  addTotal(bytes: number): void {
    if (Number.isFinite(bytes) && bytes > 0) this.total += bytes;
  }

  add(
    stage: string,
    delta: number,
    itemLoaded: number,
    itemTotal: number,
    cached: boolean,
    force = false,
  ): void {
    if (delta > 0) this.loaded += delta;
    this.emit(stage, itemLoaded, itemTotal, cached, force);
  }

  emit(
    stage: string,
    itemLoaded: number,
    itemTotal: number,
    cached: boolean,
    force = false,
  ): void {
    const stamp = Date.now();
    if (!force && itemLoaded < itemTotal && stamp - this.lastReport < DOWNLOAD_REPORT_INTERVAL_MS) {
      return;
    }
    this.lastReport = stamp;
    this.callback({
      stage,
      loaded: itemLoaded,
      total: itemTotal,
      fraction: this.total > 0 ? Math.min(1, Math.max(0, this.loaded / this.total)) : 0,
      cached,
    });
  }

  finish(stage: string): void {
    this.callback({
      stage,
      loaded: this.total,
      total: this.total,
      fraction: 1,
      cached: false,
    });
  }
}

async function readResponse(
  response: Response,
  expectedBytes: number,
  onChunk: (loaded: number, total: number) => void,
): Promise<ArrayBuffer> {
  const contentLength = Number(response.headers.get("content-length")) || 0;
  const total = expectedBytes > 0 ? expectedBytes : contentLength;
  const body = response.body;
  if (!body) {
    const buffer = await response.arrayBuffer();
    onChunk(buffer.byteLength, total || buffer.byteLength);
    return buffer;
  }

  const reader = body.getReader();
  let out = new Uint8Array(total > 0 ? total : 1 << 20);
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (!value || value.byteLength === 0) continue;
    if (loaded + value.byteLength > out.length) {
      let capacity = out.length;
      while (capacity < loaded + value.byteLength) capacity = Math.max(capacity * 2, 1 << 20);
      const grown = new Uint8Array(capacity);
      grown.set(out.subarray(0, loaded));
      out = grown;
    }
    out.set(value, loaded);
    loaded += value.byteLength;
    onChunk(loaded, total || loaded);
  }
  if (loaded === out.length) return out.buffer;
  return out.buffer.slice(0, loaded);
}

/* ───────────────────────── canvas preprocessing ───────────────────────── */

function createDrawContext(size: number): DrawContext {
  if (typeof OffscreenCanvas !== "undefined") {
    try {
      const canvas = new OffscreenCanvas(size, size);
      const context = canvas.getContext("2d", { alpha: false });
      if (context) return context as unknown as DrawContext;
    } catch {
      /* fall back to a DOM canvas below */
    }
  }
  if (typeof document === "undefined") {
    throw new Error(
      "VisionEncoder.analyze needs OffscreenCanvas or a DOM document for image preprocessing.",
    );
  }
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const context = canvas.getContext("2d", { alpha: false, willReadFrequently: true });
  if (!context) throw new Error("Could not create a 2D canvas context.");
  return context as unknown as DrawContext;
}

function drawCover(bitmap: ImageBitmap, size: number): ImagePixels {
  if (!Number.isFinite(bitmap.width) || !Number.isFinite(bitmap.height) ||
      bitmap.width <= 0 || bitmap.height <= 0) {
    throw new Error(`The image has invalid dimensions ${bitmap.width}x${bitmap.height}.`);
  }
  const { dx, dy, dw, dh } = coverPlacement(bitmap.width, bitmap.height, size);
  const context = createDrawContext(size);
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  try {
    context.drawImage(bitmap, dx, dy, dw, dh);
  } catch (error) {
    throw new Error(`Could not draw the image for preprocessing (${errorText(error)}).`);
  }
  let imageData: ImageData;
  try {
    imageData = context.getImageData(0, 0, size, size);
  } catch (error) {
    throw new Error(
      `Could not read the preprocessed image pixels (${errorText(error)}). ` +
        "Cross-origin images must be served with CORS headers so the canvas is not tainted.",
    );
  }
  return { data: imageData.data, width: imageData.width, height: imageData.height };
}

/* ───────────────────────── encoder ───────────────────────── */

export class VisionEncoder {
  private readonly baseUrl: string;
  private readonly cacheName: string;
  private manifest: VisionManifest | null = null;
  private session: Ort.InferenceSession | null = null;
  private conceptVectors: Float32Array | null = null;
  private conceptMeta: VisionConceptMeta[] | null = null;
  /** Kept alive while the session exists (use_ort_model_bytes_directly). */
  private modelBytes: ArrayBuffer | null = null;
  private ortModule: OrtModule | null = null;
  private backendMode: "webgpu" | "wasm" | "unknown" = "unknown";
  private cachePromise: Promise<Cache | null> | null = null;
  private loadPromise: Promise<void> | null = null;

  constructor(opts?: VisionEncoderOptions) {
    this.baseUrl = (opts?.baseUrl ?? "/models").replace(/\/+$/, "") || "";
    this.cacheName = opts?.cacheName ?? DEFAULT_CACHE;
  }

  /** True once the manifest, concept bank and ORT session are all ready. */
  get loaded(): boolean {
    return (
      this.manifest !== null &&
      this.conceptVectors !== null &&
      this.conceptMeta !== null &&
      this.session !== null
    );
  }

  get backend(): "webgpu" | "wasm" | "unknown" {
    return this.backendMode;
  }

  /** True when `analyze()` can run without loading anything else. */
  get canAnalyze(): boolean {
    return this.loaded;
  }

  /**
   * Fetch the manifest, populate Cache Storage and create the CLIP vision
   * session. Safe to call repeatedly; a second call returns the in-flight or
   * already-completed load.
   */
  async load(onProgress?: (progress: VisionProgress) => void): Promise<void> {
    if (this.loaded) return;
    if (this.loadPromise) return this.loadPromise;
    const report = onProgress ?? (() => {});
    this.loadPromise = this.loadInternal(report)
      .catch((error: unknown) => {
        // Do not leave partial sessions/buffers behind; a retry starts clean.
        this.dispose();
        throw error;
      })
      .finally(() => {
        this.loadPromise = null;
      });
    return this.loadPromise;
  }

  private async loadInternal(onProgress: (progress: VisionProgress) => void): Promise<void> {
    onProgress({ stage: "manifest", loaded: 0, total: 0, fraction: 0, cached: false });

    // Dynamic so importing this module for pure helpers never pulls in ORT.
    const ortRuntime = await import("./ort");
    this.ortModule = ortRuntime.ort;

    // Manifest first: if the assets were never prepared, the user should see
    // the prepare:vision hint rather than an unrelated ORT runtime error.
    const { manifest, bytes: manifestBytes } = await this.fetchManifest();
    this.manifest = manifest;
    await ortRuntime.assertOrtRuntime();

    const modelUrl = joinUrl(this.baseUrl, manifest.model.path);
    const conceptsUrl = joinUrl(this.baseUrl, manifest.concepts.path);
    const metaUrl = joinUrl(this.baseUrl, manifest.concepts.meta);
    const binaryBytes = conceptBytes(manifest);
    const metaBytes = await this.contentLength(metaUrl);

    const tracker = new VisionProgressTracker(onProgress);
    tracker.addTotal(manifestBytes);
    tracker.addTotal(binaryBytes);
    tracker.addTotal(metaBytes);
    tracker.addTotal(manifest.model.bytes);
    tracker.add("manifest", manifestBytes, manifestBytes, manifestBytes, false, true);

    this.backendMode = (await ortRuntime.detectWebGPU()) ? "webgpu" : "wasm";
    if (this.backendMode === "webgpu") {
      console.debug("[vision] WebGPU available; creating a WebGPU session");
    } else {
      console.info("[vision] WebGPU unavailable; falling back to WASM (slower for ViT-H/14)");
    }

    // Small assets first: they validate the manifest contract before the
    // 1.2 GB model download starts.
    const metaBuffer = await this.download(metaUrl, "concepts-meta", metaBytes, tracker);
    const meta = parseConceptMeta(metaBuffer, metaUrl);
    if (meta.count !== manifest.concepts.count || meta.dim !== manifest.concepts.dim) {
      throw new Error(
        `Concept metadata at ${metaUrl} has ${meta.count} concepts of dim ${meta.dim}, but ` +
          `vision-manifest.json says ${manifest.concepts.count} of dim ${manifest.concepts.dim}. ` +
          'Re-run "npm run prepare:vision".',
      );
    }

    const conceptsBuffer = await this.download(conceptsUrl, "concepts", binaryBytes, tracker);
    const vectors = decodeConcepts(conceptsBuffer, manifest, meta, conceptsUrl);
    this.conceptMeta = meta.concepts;
    this.conceptVectors = vectors;

    const bytes = await this.download(modelUrl, "model", manifest.model.bytes, tracker);
    this.modelBytes = bytes;
    const session = await this.createSession(bytes);
    this.session = session;
    this.verifySessionIo(session, manifest);
    tracker.finish("ready");

    console.debug(
      `[vision] ready: ${manifest.concepts.count} concepts of dim ${manifest.concepts.dim}, ` +
        `input ${manifest.model.input} ${manifest.model.size}x${manifest.model.size} ` +
        `${manifest.model.dtype}, backend ${this.backendMode}`,
    );
  }

  private async fetchManifest(): Promise<{ manifest: VisionManifest; bytes: number }> {
    const url = joinUrl(this.baseUrl, "vision-manifest.json");
    let response: Response;
    try {
      response = await fetch(url, { cache: "no-cache" });
    } catch (error) {
      throw new Error(
        `Could not fetch the vision manifest from ${url} (${errorText(error)}). ` +
          'Run "npm run prepare:vision" to create the CLIP vision assets.',
      );
    }
    if (!response.ok) {
      if (response.status === 404) {
        throw new Error(
          `Vision manifest not found at ${url}. Run "npm run prepare:vision" (or wait for the ` +
            "asset preparation to finish), then reload the page.",
        );
      }
      throw new Error(`Vision manifest request failed at ${url} (HTTP ${response.status}).`);
    }
    const contentType = response.headers.get("content-type") ?? "";
    if (contentType.includes("text/html")) {
      // Vite's SPA fallback serves index.html for a missing static file.
      throw new Error(
        `Vision manifest at ${url} was not found (the server returned HTML). ` +
          'Run "npm run prepare:vision" to create the CLIP vision assets.',
      );
    }
    let buffer: ArrayBuffer;
    try {
      buffer = await response.arrayBuffer();
    } catch (error) {
      throw new Error(`Could not read the vision manifest from ${url}: ${errorText(error)}`);
    }
    let raw: unknown;
    try {
      raw = JSON.parse(new TextDecoder("utf-8").decode(buffer));
    } catch (error) {
      throw new Error(
        `Vision manifest at ${url} is not valid JSON: ${errorText(error)}. ` +
          'Run "npm run prepare:vision" to create the CLIP vision assets.',
      );
    }
    return { manifest: validateManifest(raw, url), bytes: buffer.byteLength };
  }

  /** Size of a concept metadata asset, from Cache Storage or a HEAD request. */
  private async contentLength(url: string): Promise<number> {
    const cache = await this.getCache();
    if (cache) {
      try {
        const hit = await cache.match(url);
        if (hit) {
          const header = Number(hit.headers.get("content-length"));
          if (header > 0) return header;
          return (await hit.clone().arrayBuffer()).byteLength;
        }
      } catch {
        /* fall through to HEAD */
      }
    }
    try {
      const response = await fetch(url, { method: "HEAD", cache: "no-store" });
      if (response.ok) {
        const length = Number(response.headers.get("content-length"));
        if (length > 0) return length;
      }
    } catch {
      /* the download updates the total when the body arrives */
    }
    return 0;
  }

  private async getCache(): Promise<Cache | null> {
    if (this.cachePromise) return this.cachePromise;
    this.cachePromise = (async () => {
      if (typeof caches === "undefined") return null;
      try {
        return await caches.open(this.cacheName);
      } catch (error) {
        console.warn(
          `[vision] Cache Storage unavailable (${errorText(error)}); downloads will not be cached`,
        );
        return null;
      }
    })();
    return this.cachePromise;
  }

  /**
   * Stream a file with progress and cache it. The response is cloned before
   * the body is read, so the network body lands in JS memory only once while
   * the browser writes the cache copy.
   */
  private async download(
    url: string,
    stage: string,
    expectedBytes: number,
    tracker: VisionProgressTracker,
  ): Promise<ArrayBuffer> {
    const cache = await this.getCache();
    if (cache) {
      try {
        const hit = await cache.match(url);
        if (hit) {
          const buffer = await hit.arrayBuffer();
          if (expectedBytes === 0 || buffer.byteLength === expectedBytes) {
            if (expectedBytes === 0) tracker.addTotal(buffer.byteLength);
            const total = expectedBytes || buffer.byteLength;
            tracker.add(stage, buffer.byteLength, buffer.byteLength, total, true, true);
            return buffer;
          }
          console.warn(
            `[vision] cached ${stage} has ${buffer.byteLength} bytes, expected ${expectedBytes}; ` +
              "downloading again",
          );
          await cache.delete(url);
        }
      } catch (error) {
        console.warn(
          `[vision] cache read failed for ${stage} (${errorText(error)}); downloading`,
        );
      }
    }

    let response: Response;
    try {
      response = await fetch(url);
    } catch (error) {
      throw new Error(
        `Failed to download ${stage} from ${url} (${errorText(error)}). ` +
          'Run "npm run prepare:vision" to create the vision assets.',
      );
    }
    if (!response.ok) {
      throw new Error(
        `Failed to download ${stage} from ${url} (HTTP ${response.status}). ` +
          'Run "npm run prepare:vision" to create the vision assets.',
      );
    }

    const headerLength = Number(response.headers.get("content-length")) || 0;
    const total = expectedBytes > 0 ? expectedBytes : headerLength;
    let countedTotal = total;
    if (expectedBytes === 0 && headerLength > 0) {
      tracker.addTotal(headerLength);
      countedTotal = headerLength;
    }

    const putPromise = cache
      ? cache.put(url, response.clone()).catch((error: unknown) => {
          console.warn(`[vision] could not cache ${stage} (${errorText(error)}); continuing`);
        })
      : Promise.resolve();

    let itemLoaded = 0;
    tracker.emit(stage, 0, total, false, true);
    const onChunk = (loaded: number, totalBytes: number): void => {
      const itemTotal = totalBytes > 0 ? totalBytes : total > 0 ? total : loaded;
      if (itemTotal > countedTotal) {
        tracker.addTotal(itemTotal - countedTotal);
        countedTotal = itemTotal;
      }
      const delta = loaded - itemLoaded;
      itemLoaded = loaded;
      tracker.add(stage, delta, loaded, itemTotal, false);
    };

    let buffer: ArrayBuffer;
    try {
      buffer = await readResponse(response, expectedBytes, onChunk);
    } catch (error) {
      throw new Error(
        `Failed while reading ${stage} (${errorText(error)}). This is usually out of memory: ` +
          "close other tabs and apps, then reload.",
      );
    }
    await putPromise;
    if (expectedBytes > 0 && buffer.byteLength !== expectedBytes) {
      console.warn(
        `[vision] ${stage} downloaded ${buffer.byteLength} bytes, manifest says ${expectedBytes}; ` +
          "continuing",
      );
    }
    return buffer;
  }

  private sessionOptions(provider: "webgpu" | "wasm"): Ort.InferenceSession.SessionOptions {
    return {
      executionProviders: [provider],
      enableMemPattern: false,
      enableCpuMemArena: false,
      extra: {
        session: {
          use_ort_model_bytes_directly: "1",
          use_ort_model_bytes_for_initializers: "1",
          disable_prepacking: "1",
        },
      },
    };
  }

  private async createSession(bytes: ArrayBuffer): Promise<Ort.InferenceSession> {
    const ort = this.ortModule;
    if (!ort) throw new Error("VisionEncoder: ORT is not configured. Call load() first.");
    if (this.backendMode === "webgpu") {
      try {
        return await ort.InferenceSession.create(
          new Uint8Array(bytes),
          this.sessionOptions("webgpu"),
        );
      } catch (error) {
        console.warn(
          `[vision] WebGPU session failed (${errorText(error)}) — falling back to WASM. ` +
            "ViT-H/14 is slow on the CPU backend; close other GPU-heavy tabs and reload to retry WebGPU.",
        );
        this.backendMode = "wasm";
      }
    }
    try {
      return await ort.InferenceSession.create(new Uint8Array(bytes), this.sessionOptions("wasm"));
    } catch (error) {
      throw new Error(
        `Failed to create the CLIP vision session on WASM: ${errorText(error)}. ` +
          "The model is ~1.2 GB and ViT-H/14 needs a lot of memory; close other tabs and apps, " +
          "use a 64-bit Chromium-based browser, then reload. WebGPU is strongly recommended.",
      );
    }
  }

  /** Catch manifest/model disagreements before the first analyze(). */
  private verifySessionIo(session: Ort.InferenceSession, manifest: VisionManifest): void {
    if (session.inputNames.length > 0 && !session.inputNames.includes(manifest.model.input)) {
      throw new Error(
        `The CLIP vision model does not expose input "${manifest.model.input}" ` +
          `(available: ${session.inputNames.join(", ")}). Re-run "npm run prepare:vision".`,
      );
    }
    if (session.outputNames.length > 0 && !session.outputNames.includes(manifest.model.output)) {
      throw new Error(
        `The CLIP vision model does not expose output "${manifest.model.output}" ` +
          `(available: ${session.outputNames.join(", ")}). Re-run "npm run prepare:vision".`,
      );
    }
  }

  private async toBitmap(image: VisionInput): Promise<{ bitmap: ImageBitmap; owned: boolean }> {
    if (typeof ImageBitmap !== "undefined" && image instanceof ImageBitmap) {
      return { bitmap: image, owned: false };
    }
    let source: Blob | HTMLImageElement;
    if (typeof Blob !== "undefined" && image instanceof Blob) {
      source = image;
    } else if (
      typeof HTMLImageElement !== "undefined" &&
      image instanceof HTMLImageElement
    ) {
      if (!image.complete || image.naturalWidth === 0) {
        throw new Error(
          "VisionEncoder.analyze received an HTMLImageElement that has not finished loading.",
        );
      }
      source = image;
    } else {
      throw new Error(
        "VisionEncoder.analyze expects an ImageBitmap, HTMLImageElement, Blob or File.",
      );
    }
    if (typeof createImageBitmap !== "function") {
      throw new Error("createImageBitmap is unavailable in this environment.");
    }
    try {
      // The default decoding already honors EXIF; be explicit for clarity.
      const bitmap = await createImageBitmap(source, { imageOrientation: "from-image" });
      return { bitmap, owned: true };
    } catch (error) {
      throw new Error(
        `Could not decode the image (${errorText(error)}). Pass a Blob/File containing a valid ` +
          "PNG, JPEG, WebP or other browser-supported image.",
      );
    }
  }

  /**
   * Encode one image and match it against the concept bank.
   *
   * `topK` is the number of concepts kept (default 12). Scores are raw cosine
   * similarities in -1..1, not a softmax.
   */
  async analyze(image: VisionInput, topK: number = DEFAULT_TOP_K): Promise<VisionResult> {
    const manifest = this.manifest;
    const session = this.session;
    const vectors = this.conceptVectors;
    const meta = this.conceptMeta;
    const ort = this.ortModule;
    if (!manifest || !session || !vectors || !meta || !ort) {
      throw new Error("VisionEncoder: models are not loaded. Call load() before analyze().");
    }
    if (!Number.isInteger(topK) || topK < 0) {
      throw new Error(`VisionEncoder.analyze needs a non-negative integer topK (got ${topK}).`);
    }

    const started = now();
    const { bitmap, owned } = await this.toBitmap(image);
    let embedding: Float32Array;
    try {
      const size = manifest.model.size;
      const pixels = drawCover(bitmap, size);
      const values = imagePixelsToTensor(
        pixels,
        size,
        manifest.model.mean,
        manifest.model.std,
      );
      const dims = [1, 3, size, size];
      const input =
        manifest.model.dtype === "float16"
          ? new ort.Tensor("float16", float32ToFp16Bits(values), dims)
          : new ort.Tensor("float32", values, dims);

      let output: Ort.InferenceSession.ReturnType;
      try {
        output = await session.run({ [manifest.model.input]: input });
      } catch (error) {
        throw new Error(
          `CLIP vision inference failed: ${errorText(error)}. ` +
            "If this is an out-of-memory or WebGPU device-lost error, close other GPU-heavy tabs and reload.",
        );
      }
      const tensor = output[manifest.model.output];
      if (!tensor) {
        throw new Error(
          `The CLIP vision model did not return "${manifest.model.output}". ` +
            'Re-run "npm run prepare:vision" and check vision-manifest.json.',
        );
      }
      const dim = manifest.concepts.dim;
      const dimsOut = tensor.dims;
      const flat =
        dimsOut.length === 2 && dimsOut[0] === 1 && dimsOut[1] === dim
          ? true
          : dimsOut.length === 1 && dimsOut[0] === dim;
      if (!flat) {
        throw new Error(
          `CLIP vision output "${manifest.model.output}" has shape [${dimsOut.join(", ")}], ` +
            `expected [1, ${dim}] (or [${dim}]). Re-run "npm run prepare:vision".`,
        );
      }
      const raw = tensorToFloat32(tensor);
      if (raw.length !== dim) {
        throw new Error(
          `CLIP vision output "${manifest.model.output}" has ${raw.length} values, expected ${dim}.`,
        );
      }

      // Copy: the ORT output buffer may be reused by the next run. Normalize
      // the image embedding once; concept rows were normalized at load time.
      embedding = new Float32Array(raw);
      let normSquares = 0;
      for (let i = 0; i < embedding.length; i++) {
        const value = embedding[i];
        normSquares += value * value;
      }
      const norm = Math.sqrt(normSquares);
      if (!Number.isFinite(norm) || norm === 0) {
        throw new Error(
          "CLIP vision produced an image embedding with zero norm. The ONNX export or the " +
            "input preprocessing is degenerate; re-run \"npm run prepare:vision\".",
        );
      }
      const inv = 1 / norm;
      for (let i = 0; i < embedding.length; i++) embedding[i] *= inv;
    } finally {
      if (owned) bitmap.close();
    }

    const concepts = topConcepts(embedding, vectors, meta, topK);
    const ms = now() - started;
    console.debug(`[vision] analyze ${ms.toFixed(0)} ms (top ${concepts.length})`);
    return { concepts, ms };
  }

  /** Release the session and all concept/model buffers. Safe to call repeatedly. */
  dispose(): void {
    const session = this.session;
    this.session = null;
    if (session) {
      void session.release().catch((error: unknown) => {
        console.debug(`[vision] session release failed: ${errorText(error)}`);
      });
    }
    this.manifest = null;
    this.conceptVectors = null;
    this.conceptMeta = null;
    // The session is gone; ORT no longer references the model bytes.
    this.modelBytes = null;
    this.ortModule = null;
    this.backendMode = "unknown";
  }
}
