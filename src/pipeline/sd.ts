/**
 * SD-Turbo in the browser: manifest-driven downloads, ORT sessions, and the
 * one-step text-to-image pipeline with cross-attention probes.
 *
 * The full model is ~2.4 GB. Model bytes are streamed into Cache Storage and
 * kept in an ArrayBuffer on this instance while the sessions exist, because
 * ORT is configured with `use_ort_model_bytes_directly` (no internal copy).
 */
import * as ort from "onnxruntime-web/webgpu";
import type {
  ActivationSet,
  ConceptToken,
  LayerProbe,
  ManifestLayer,
  ModelManifest,
  SteerRequest,
  Timings,
} from "../types";
import { float32ToFp16Bits } from "./fp16";
import { assertOrtRuntime, configureOrt, detectWebGPU, errorMessage, tensorToFloat32 } from "./ort";
import { computeProbes } from "./probe";
import { latentFromSeed, x0FromLatent } from "./random";
import { buildSteerLayers, type SteerAttentionBase } from "./steer";
import { ClipTokenizer, contentTokens } from "./tokenizer";

export { latentFromSeed, x0FromLatent };

export interface LoadProgress {
  model: string;
  loaded: number;
  total: number;
  fraction: number;
  cached: boolean;
}

export type Stage = "tokenize" | "text-encoder" | "unet" | "probe" | "vae" | "done";

export interface StageProgress {
  stage: Stage;
  ms?: number;
}

/**
 * Everything a steering edit reuses from the last successful `generate()`.
 * `attention` is a full f32 copy of each un-edited head-averaged `attn`
 * output, [sites * seqLen]. It is never overwritten by `steer()`, so every
 * edit is computed from the same base render.
 */
interface BaseRender {
  prompt: string;
  seed: number;
  ids: number[];
  concepts: ConceptToken[];
  /** CLIP text-encoder output, [1, 77, hidden]. Kept alive for re-runs. */
  encoderHiddenStates: ort.Tensor;
  /** Scaled UNet input for `seed`, [1, 4, 64, 64]. */
  latent: Float32Array;
  latentShape: number[];
  sigma: number;
  attention: Array<SteerAttentionBase | null>;
}

export interface SDPipelineOptions {
  /** Base URL of the model directory. Default `/models`. */
  baseUrl?: string;
  /** Cache Storage bucket. Default `sd-neuron-atlas-models-v1`. */
  cacheName?: string;
}

const DEFAULT_CACHE = "sd-neuron-atlas-models-v1";
const DOWNLOAD_REPORT_INTERVAL_MS = 100;

const now = (): number => (typeof performance !== "undefined" ? performance.now() : Date.now());

const yieldToUi = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

/**
 * Cumulative download accounting. `loaded`/`total` in each callback stay
 * per-item; `fraction` is always loaded-assets / all-assets so the boot bar
 * moves 0 -> 1 exactly once, including cached files (added instantly).
 */
class ProgressTracker {
  private total = 0;
  private loaded = 0;
  private lastReport = 0;
  private readonly callback: (progress: LoadProgress) => void;

  constructor(callback: (progress: LoadProgress) => void) {
    this.callback = callback;
  }

  addTotal(bytes: number): void {
    if (Number.isFinite(bytes) && bytes > 0) this.total += bytes;
  }

  /** Add newly-received bytes for an item and emit an overall fraction. */
  add(
    model: string,
    delta: number,
    itemLoaded: number,
    itemTotal: number,
    cached: boolean,
    force = false,
  ): void {
    if (delta > 0) this.loaded += delta;
    this.emit(model, itemLoaded, itemTotal, cached, force);
  }

  /** Force an intermediate update without changing the cumulative count. */
  emit(
    model: string,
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
      model,
      loaded: itemLoaded,
      total: itemTotal,
      fraction: this.total > 0 ? Math.min(1, Math.max(0, this.loaded / this.total)) : 0,
      cached,
    });
  }
}

function joinUrl(base: string, path: string): string {
  if (/^[a-z]+:\/\//i.test(path)) return path;
  return `${base.replace(/\/+$/, "")}/${path.replace(/^\/+/, "")}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function requireString(value: unknown, what: string, url: string): string {
  if (typeof value !== "string" || value.length === 0) {
    throw new Error(`Model manifest at ${url} is missing "${what}".`);
  }
  return value;
}

/** Parse and sanity-check the manifest, with messages that point at the fix. */
function validateManifest(raw: unknown, url: string): ModelManifest {
  if (!isRecord(raw)) throw new Error(`Model manifest at ${url} is not a JSON object.`);
  const pipeline = raw.pipeline;
  if (!isRecord(pipeline)) throw new Error(`Model manifest at ${url} is missing "pipeline".`);
  for (const key of ["width", "height", "latent", "sigma", "timestep", "vaeScaling", "maxSeq"] as const) {
    if (!isFiniteNumber(pipeline[key])) {
      throw new Error(`Model manifest at ${url} has an invalid pipeline.${key}.`);
    }
  }
  const models = raw.models;
  if (!isRecord(models)) throw new Error(`Model manifest at ${url} is missing "models".`);
  for (const key of ["textEncoder", "unet", "vaeDecoder"] as const) {
    const entry = models[key];
    if (!isRecord(entry)) throw new Error(`Model manifest at ${url} is missing models.${key}.`);
    requireString(entry.path, `models.${key}.path`, url);
    if (!isFiniteNumber(entry.bytes) || entry.bytes <= 0) {
      throw new Error(`Model manifest at ${url} has an invalid models.${key}.bytes.`);
    }
  }
  const textEncoder = models.textEncoder as Record<string, unknown>;
  requireString(textEncoder.input, "models.textEncoder.input", url);
  requireString(textEncoder.output, "models.textEncoder.output", url);
  const vaeDecoder = models.vaeDecoder as Record<string, unknown>;
  requireString(vaeDecoder.input, "models.vaeDecoder.input", url);
  requireString(vaeDecoder.output, "models.vaeDecoder.output", url);
  if (!isRecord(models.tokenizer)) throw new Error(`Model manifest at ${url} is missing models.tokenizer.`);
  requireString(models.tokenizer.vocab, "models.tokenizer.vocab", url);
  requireString(models.tokenizer.merges, "models.tokenizer.merges", url);

  if (!Array.isArray(raw.layers) || raw.layers.length === 0) {
    throw new Error(`Model manifest at ${url} has no probe layers.`);
  }
  raw.layers.forEach((value, index) => {
    if (!isRecord(value)) throw new Error(`Model manifest at ${url}: layers[${index}] is not an object.`);
    const label = typeof value.label === "string" ? value.label : `#${index}`;
    for (const key of ["index", "res", "heads", "channels"] as const) {
      if (!isFiniteNumber(value[key])) {
        throw new Error(`Model manifest at ${url}: layer ${label} has an invalid "${key}".`);
      }
    }
    requireString(value.v, `layers[${index}].v`, url);
    const hasAttn = typeof value.attn === "string" && value.attn.length > 0;
    const hasQk = typeof value.q === "string" && typeof value.k === "string";
    if (!hasAttn && !hasQk) {
      throw new Error(
        `Model manifest at ${url}: layer ${label} has neither "attn" nor legacy "q"/"k" probe tensors.`,
      );
    }
  });

  return raw as unknown as ModelManifest;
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

/** Build RGBA ImageData from a [1,3,H,W] NCHW tensor, x/2+0.5 clamped. */
function imageDataFromNchw(tensor: ort.Tensor, manifest: ModelManifest): ImageData {
  const dims = tensor.dims;
  if (dims.length !== 4 || dims[0] !== 1 || dims[1] !== 3) {
    throw new Error(
      `VAE decoder output has shape [${dims.join(", ")}], expected [1, 3, height, width]. ` +
        `Check models.vaeDecoder.output ("${manifest.models.vaeDecoder.output}").`,
    );
  }
  const height = dims[2];
  const width = dims[3];
  if (!Number.isInteger(height) || !Number.isInteger(width) || height <= 0 || width <= 0) {
    throw new Error(`VAE decoder output has invalid spatial size ${width}x${height}.`);
  }
  if (typeof ImageData === "undefined") {
    throw new Error("ImageData is unavailable in this environment (SDPipeline.generate must run in a browser).");
  }
  const pixels = tensorToFloat32(tensor);
  const plane = width * height;
  if (pixels.length < plane * 3) {
    throw new Error(`VAE decoder output has ${pixels.length} values, expected at least ${plane * 3}.`);
  }
  const rgba = new Uint8ClampedArray(plane * 4);
  for (let i = 0; i < plane; i++) {
    const r = (pixels[i] * 0.5 + 0.5) * 255;
    const g = (pixels[plane + i] * 0.5 + 0.5) * 255;
    const b = (pixels[plane * 2 + i] * 0.5 + 0.5) * 255;
    const o = i * 4;
    rgba[o] = r;
    rgba[o + 1] = g;
    rgba[o + 2] = b;
    rgba[o + 3] = 255;
  }
  return new ImageData(rgba, width, height);
}

/** Exact names to fetch from the UNet. Never requests q/k when attn exists. */
function probeOutputNames(layers: readonly ManifestLayer[]): string[] {
  const names = new Set<string>();
  for (const layer of layers) {
    if (layer.attn) {
      names.add(layer.attn);
    } else {
      // Legacy model only.
      if (layer.q) names.add(layer.q);
      if (layer.k) names.add(layer.k);
    }
    if (layer.attnHeads) names.add(layer.attnHeads);
    names.add(layer.v);
  }
  return Array.from(names);
}

export class SDPipeline {
  private readonly baseUrl: string;
  private readonly cacheName: string;
  private manifest: ModelManifest | null = null;
  private tokenizer: ClipTokenizer | null = null;
  private textEncoderSession: ort.InferenceSession | null = null;
  private unetSession: ort.InferenceSession | null = null;
  private vaeSession: ort.InferenceSession | null = null;
  private readonly modelBytes = new Map<string, ArrayBuffer>();
  private backendMode: "webgpu" | "wasm" = "wasm";
  private cachePromise: Promise<Cache | null> | null = null;
  private loadPromise: Promise<ModelManifest> | null = null;
  /** Base render for steering; set only by a successful generate(). */
  private baseRender: BaseRender | null = null;
  /** Lazily-created all-zero steering tensors, one pair per layer. */
  private zeroSteer: { override: ort.Tensor[]; mask: ort.Tensor[] } | null = null;

  constructor(opts?: SDPipelineOptions) {
    this.baseUrl = (opts?.baseUrl ?? "/models").replace(/\/+$/, "") || "";
    this.cacheName = opts?.cacheName ?? DEFAULT_CACHE;
    configureOrt();
  }

  get backend(): "webgpu" | "wasm" {
    return this.backendMode;
  }

  /**
   * True when the loaded manifest declares `override` and `mask` for every
   * layer and the UNet session exposes those inputs. `steer()` additionally
   * needs a successful base `generate()`; a manifest without `attn` probes can
   * advertise steering but cannot provide the base rows.
   */
  get canSteer(): boolean {
    const manifest = this.manifest;
    if (!manifest || manifest.layers.length === 0) return false;
    const declared = manifest.layers.every(
      (layer) => typeof layer.override === "string" && layer.override.length > 0 &&
        typeof layer.mask === "string" && layer.mask.length > 0,
    );
    if (!declared) return false;
    const unet = this.unetSession;
    // Before/without a session, trust the manifest. When ORT reports input
    // names, also require the steering pair to actually exist in the graph.
    if (!unet || unet.inputNames.length === 0) return true;
    const available = new Set(unet.inputNames);
    return manifest.layers.every(
      (layer) => available.has(layer.override as string) && available.has(layer.mask as string),
    );
  }

  /** Download (or read from Cache Storage), then create the three sessions. */
  async load(onProgress: (progress: LoadProgress) => void): Promise<ModelManifest> {
    if (this.loadPromise) return this.loadPromise;
    this.loadPromise = this.loadInternal(onProgress)
      .catch((error: unknown) => {
        // Do not leave half-created sessions/buffers behind; a retry starts clean.
        this.dispose();
        throw error;
      })
      .finally(() => {
        this.loadPromise = null;
      });
    return this.loadPromise;
  }

  private async loadInternal(onProgress: (progress: LoadProgress) => void): Promise<ModelManifest> {
    if (
      this.manifest &&
      this.tokenizer &&
      this.textEncoderSession &&
      this.unetSession &&
      this.vaeSession
    ) {
      return this.manifest;
    }

    // Immediate 0 for the boot bar; the real total is known after the manifest
    // (and tokenizer HEAD requests) arrive.
    onProgress({ model: "manifest", loaded: 0, total: 0, fraction: 0, cached: false });

    await assertOrtRuntime();
    const { manifest, bytes: manifestBytes } = await this.fetchManifest();
    this.manifest = manifest;

    this.backendMode = (await detectWebGPU()) ? "webgpu" : "wasm";
    if (this.backendMode === "webgpu") {
      console.debug("[sd] WebGPU available; creating WebGPU sessions");
    } else {
      console.info("[sd] WebGPU unavailable; using WASM (slower, the full model may exceed wasm memory)");
    }

    const vocabUrl = joinUrl(this.baseUrl, manifest.models.tokenizer.vocab);
    const mergesUrl = joinUrl(this.baseUrl, manifest.models.tokenizer.merges);
    const [vocabBytes, mergesBytes] = await Promise.all([
      this.contentLength(vocabUrl),
      this.contentLength(mergesUrl),
    ]);

    const tracker = new ProgressTracker(onProgress);
    tracker.addTotal(manifestBytes);
    tracker.addTotal(vocabBytes);
    tracker.addTotal(mergesBytes);
    tracker.addTotal(
      manifest.models.textEncoder.bytes + manifest.models.unet.bytes + manifest.models.vaeDecoder.bytes,
    );
    tracker.emit("manifest", 0, manifestBytes, false, true);
    tracker.add("manifest", manifestBytes, manifestBytes, manifestBytes, false, true);

    this.tokenizer = await this.loadTokenizer(manifest, tracker, vocabBytes, mergesBytes);

    const textEncoderBytes = await this.download(
      joinUrl(this.baseUrl, manifest.models.textEncoder.path),
      "text_encoder",
      manifest.models.textEncoder.bytes,
      tracker,
    );
    this.modelBytes.set("text_encoder", textEncoderBytes);
    this.textEncoderSession = await this.createSession(textEncoderBytes, "text encoder");

    const unetBytes = await this.download(
      joinUrl(this.baseUrl, manifest.models.unet.path),
      "unet",
      manifest.models.unet.bytes,
      tracker,
    );
    this.modelBytes.set("unet", unetBytes);
    this.unetSession = await this.createSession(unetBytes, "UNet");

    const vaeBytes = await this.download(
      joinUrl(this.baseUrl, manifest.models.vaeDecoder.path),
      "vae_decoder",
      manifest.models.vaeDecoder.bytes,
      tracker,
    );
    this.modelBytes.set("vae_decoder", vaeBytes);
    this.vaeSession = await this.createSession(vaeBytes, "VAE decoder");

    console.debug(
      `[sd] ready: ${manifest.layers.length} probe layers, backend ${this.backendMode}, ` +
        `${manifest.models.textEncoder.bytes + manifest.models.unet.bytes + manifest.models.vaeDecoder.bytes} model bytes`,
    );
    return manifest;
  }

  private async fetchManifest(): Promise<{ manifest: ModelManifest; bytes: number }> {
    const url = joinUrl(this.baseUrl, "manifest.json");
    let response: Response;
    try {
      response = await fetch(url, { cache: "no-cache" });
    } catch (error) {
      throw new Error(
        `Could not fetch the model manifest from ${url} (${errorMessage(error)}). ` +
          'Run "npm run prepare:models" to download the model bundle.',
      );
    }
    if (!response.ok) {
      if (response.status === 404) {
        throw new Error(
          `Model manifest not found at ${url}. Run "npm run prepare:models" (or wait for the model ` +
            "download to finish) and reload the page.",
        );
      }
      throw new Error(`Model manifest request failed at ${url} (HTTP ${response.status}).`);
    }
    let buffer: ArrayBuffer;
    try {
      buffer = await response.arrayBuffer();
    } catch (error) {
      throw new Error(`Could not read the model manifest from ${url}: ${errorMessage(error)}`);
    }
    let raw: unknown;
    try {
      raw = JSON.parse(new TextDecoder("utf-8").decode(buffer));
    } catch (error) {
      throw new Error(`Model manifest at ${url} is not valid JSON: ${errorMessage(error)}`);
    }
    return { manifest: validateManifest(raw, url), bytes: buffer.byteLength };
  }

  /** Size of a tokenizer asset, from Cache Storage or a HEAD request. */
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
      /* progress total will be completed when the body arrives */
    }
    return 0;
  }

  private async loadTokenizer(
    manifest: ModelManifest,
    tracker: ProgressTracker,
    vocabBytes: number,
    mergesBytes: number,
  ): Promise<ClipTokenizer> {
    const vocabUrl = joinUrl(this.baseUrl, manifest.models.tokenizer.vocab);
    const mergesUrl = joinUrl(this.baseUrl, manifest.models.tokenizer.merges);
    const vocabBuffer = await this.download(vocabUrl, "tokenizer/vocab", vocabBytes, tracker);
    const mergesBuffer = await this.download(mergesUrl, "tokenizer/merges", mergesBytes, tracker);
    const decoder = new TextDecoder("utf-8");
    const vocab = JSON.parse(decoder.decode(vocabBuffer)) as Record<string, number>;
    return ClipTokenizer.fromJson(vocab, decoder.decode(mergesBuffer));
  }

  private async getCache(): Promise<Cache | null> {
    if (this.cachePromise) return this.cachePromise;
    this.cachePromise = (async () => {
      if (typeof caches === "undefined") return null;
      try {
        return await caches.open(this.cacheName);
      } catch (error) {
        console.warn(`[sd] Cache Storage unavailable (${errorMessage(error)}); downloads will not be cached`);
        return null;
      }
    })();
    return this.cachePromise;
  }

  /**
   * Stream a file with progress and cache it in the background. The response is
   * cloned before the body is read, so the network stream only lands in JS
   * memory once (the cache copy is handled by the browser).
   */
  private async download(
    url: string,
    model: string,
    expectedBytes: number,
    tracker: ProgressTracker,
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
            // Cached files are fully loaded immediately.
            tracker.add(model, buffer.byteLength, buffer.byteLength, total, true, true);
            return buffer;
          }
          console.warn(
            `[sd] cached ${model} has ${buffer.byteLength} bytes, expected ${expectedBytes}; downloading again`,
          );
          await cache.delete(url);
        }
      } catch (error) {
        console.warn(`[sd] cache read failed for ${model} (${errorMessage(error)}); downloading`);
      }
    }

    let response: Response;
    try {
      response = await fetch(url);
    } catch (error) {
      throw new Error(`Failed to download ${model} from ${url} (${errorMessage(error)}).`);
    }
    if (!response.ok) {
      throw new Error(`Failed to download ${model} from ${url} (HTTP ${response.status}).`);
    }

    const headerLength = Number(response.headers.get("content-length")) || 0;
    const total = expectedBytes > 0 ? expectedBytes : headerLength;
    let countedTotal = total; // bytes already included in the tracker total
    if (expectedBytes === 0 && headerLength > 0) {
      tracker.addTotal(headerLength);
      countedTotal = headerLength;
    }

    const putPromise = cache
      ? cache.put(url, response.clone()).catch((error: unknown) => {
          console.warn(`[sd] could not cache ${model} (${errorMessage(error)}); continuing`);
        })
      : Promise.resolve();

    let itemLoaded = 0;
    tracker.emit(model, 0, total, false, true);
    const onChunk = (loaded: number, totalBytes: number): void => {
      const itemTotal = totalBytes > 0 ? totalBytes : total > 0 ? total : loaded;
      // If the server did not advertise a size, let the overall total grow
      // along with the body instead of exceeding it.
      if (itemTotal > countedTotal) {
        tracker.addTotal(itemTotal - countedTotal);
        countedTotal = itemTotal;
      }
      const delta = loaded - itemLoaded;
      itemLoaded = loaded;
      tracker.add(model, delta, loaded, itemTotal, false);
    };

    let buffer: ArrayBuffer;
    try {
      buffer = await readResponse(response, expectedBytes, onChunk);
    } catch (error) {
      throw new Error(
        `Failed while reading ${model} (${errorMessage(error)}). This is usually out of memory: ` +
          "close other tabs and apps, then reload.",
      );
    }
    await putPromise;
    if (expectedBytes > 0 && buffer.byteLength !== expectedBytes) {
      console.warn(
        `[sd] ${model} downloaded ${buffer.byteLength} bytes, manifest says ${expectedBytes}; continuing`,
      );
    }
    return buffer;
  }

  private sessionOptions(provider: "webgpu" | "wasm"): ort.InferenceSession.SessionOptions {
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

  private async createSession(bytes: ArrayBuffer, label: string): Promise<ort.InferenceSession> {
    if (this.backendMode === "webgpu") {
      try {
        return await ort.InferenceSession.create(new Uint8Array(bytes), this.sessionOptions("webgpu"));
      } catch (error) {
        console.warn(
          `[sd] WebGPU session failed for ${label}: ${errorMessage(error)} — falling back to WASM. ` +
            "This is much slower; close other GPU-heavy tabs and reload to retry WebGPU.",
        );
        this.backendMode = "wasm";
      }
    }
    try {
      return await ort.InferenceSession.create(new Uint8Array(bytes), this.sessionOptions("wasm"));
    } catch (error) {
      throw new Error(
        `Failed to create the ${label} session on WASM: ${errorMessage(error)}. ` +
          "The complete model is ~2.4 GB; close other tabs and apps, use a 64-bit Chromium-based " +
          "browser, then reload. WebGPU is strongly recommended.",
      );
    }
  }

  /**
   * All-zero steering tensors, created once per manifest. Feeding them is the
   * steering-graph no-op: `(1 - 0) * softmax + 0 * override == softmax`.
   */
  private getZeroSteer(): { override: ort.Tensor[]; mask: ort.Tensor[] } {
    if (this.zeroSteer) return this.zeroSteer;
    const manifest = this.manifest;
    if (!manifest) throw new Error("SDPipeline: cannot build steering tensors before load().");
    const seqLen = manifest.pipeline.maxSeq;
    const override: ort.Tensor[] = [];
    const mask: ort.Tensor[] = [];
    for (const layer of manifest.layers) {
      const sites = layer.res * layer.res;
      // Uint16Array raw fp16 bits: accepted by both legacy ORT and the
      // Float16Array path in Chrome 152+ / ORT 1.23.
      override.push(new ort.Tensor("float16", new Uint16Array(sites * seqLen), [1, sites, seqLen]));
      mask.push(new ort.Tensor("float16", new Uint16Array(sites), [1, sites, 1]));
    }
    this.zeroSteer = { override, mask };
    return this.zeroSteer;
  }

  /** Feed the 16 zero mask/override pairs that make a base render a no-op. */
  private addZeroSteerFeeds(feeds: Record<string, ort.Tensor>): void {
    const manifest = this.manifest;
    if (!manifest) throw new Error("SDPipeline: cannot build steering inputs before load().");
    const zero = this.getZeroSteer();
    manifest.layers.forEach((layer, index) => {
      if (!layer.override || !layer.mask) {
        throw new Error(
          `Layer ${layer.index} "${layer.label}" has no steering input names in manifest.json.`,
        );
      }
      feeds[layer.override] = zero.override[index];
      feeds[layer.mask] = zero.mask[index];
    });
  }

  /**
   * Feed one edited layer plus zero rows for every other layer. Rows are built
   * only from `base`, never from the previous edit's output.
   */
  private addEditSteerFeeds(
    feeds: Record<string, ort.Tensor>,
    base: BaseRender,
    edit: SteerRequest,
    target: number,
    conceptPositions: readonly number[],
  ): void {
    const manifest = this.manifest;
    const baseLayer = base.attention[edit.layer];
    if (!manifest || !baseLayer) {
      throw new Error(
        `SDPipeline.steer: no base attention for layer ${edit.layer}. ` +
          "The manifest needs an attn probe for every steered layer.",
      );
    }
    const zero = this.getZeroSteer();
    const plans = buildSteerLayers(base.attention, {
      layer: edit.layer,
      applyAll: edit.applyAll === true,
      mask: edit.mask,
      target,
      conceptPositions,
      mode: edit.mode,
      strength: edit.strength,
    });
    const byLayer = new Map(plans.map((plan) => [plan.index, plan]));

    manifest.layers.forEach((layer, index) => {
      if (!layer.override || !layer.mask) {
        throw new Error(
          `Layer ${layer.index} "${layer.label}" has no steering input names in manifest.json.`,
        );
      }
      const plan = byLayer.get(index);
      if (plan) {
        feeds[layer.override] = new ort.Tensor("float16", float32ToFp16Bits(plan.override), [
          1,
          plan.sites,
          plan.seqLen,
        ]);
        feeds[layer.mask] = new ort.Tensor("float16", float32ToFp16Bits(plan.mask), [
          1,
          plan.sites,
          1,
        ]);
      } else {
        feeds[layer.override] = zero.override[index];
        feeds[layer.mask] = zero.mask[index];
      }
    });
  }

  /**
   * Full f32 copies of the un-edited head-averaged attention rows. Taken
   * directly from the `attn` tensors so probe extraction cannot influence
   * them. Missing `attn` outputs (legacy manifests) produce null entries.
   */
  private captureBaseAttention(
    manifest: ModelManifest,
    unetResult: ort.InferenceSession.ReturnType,
  ): Array<SteerAttentionBase | null> {
    return manifest.layers.map((layer) => {
      if (!layer.attn) return null;
      const tensor = unetResult[layer.attn];
      if (!tensor) return null;
      const sites = layer.res * layer.res;
      const seqLen = manifest.pipeline.maxSeq;
      const dims = tensor.dims;
      if (dims.length !== 3 || dims[0] !== 1 || dims[1] !== sites || dims[2] !== seqLen) {
        throw new Error(
          `Attention probe for layer ${layer.index} "${layer.label}" has shape ` +
            `[${dims.join(", ")}], expected [1, ${sites}, ${seqLen}]. ` +
            "manifest.json and unet-probed.onnx disagree.",
        );
      }
      const values = tensorToFloat32(tensor);
      if (values.length !== sites * seqLen) {
        throw new Error(
          `Attention probe for layer ${layer.index} "${layer.label}" has ${values.length} values, ` +
            `expected ${sites * seqLen}.`,
        );
      }
      // Full copy: ORT owns the output buffer and may return a view.
      return { data: new Float32Array(values), sites, seqLen };
    });
  }

  /**
   * One SD-Turbo step: tokenize -> CLIP text encoder -> UNet -> probes -> VAE.
   * Yields between stages so the UI can repaint.
   */
  async generate(
    prompt: string,
    seed: number,
    onStage?: (stage: StageProgress) => void,
  ): Promise<ActivationSet> {
    const manifest = this.manifest;
    const tokenizer = this.tokenizer;
    const textEncoder = this.textEncoderSession;
    const unet = this.unetSession;
    const vae = this.vaeSession;
    if (!manifest || !tokenizer || !textEncoder || !unet || !vae) {
      throw new Error("SDPipeline: models are not loaded. Call load() before generate().");
    }
    // A failed generate() must not leave the previous prompt's base behind.
    this.baseRender = null;

    const started = now();
    onStage?.({ stage: "tokenize" });
    const tokenizeStart = now();
    const { ids, tokens } = tokenizer.encode(prompt, manifest.pipeline.maxSeq);
    const concepts: ConceptToken[] = contentTokens(ids, tokens);
    const tokenizeMs = now() - tokenizeStart;
    console.debug(`[sd] tokenize ${tokenizeMs.toFixed(0)} ms (${concepts.length} concepts)`);
    onStage?.({ stage: "tokenize", ms: tokenizeMs });
    await yieldToUi();

    // Text encoder. Keep its output alive until the UNet run has finished.
    onStage?.({ stage: "text-encoder" });
    await yieldToUi();
    const textEncoderStart = now();
    const inputIds = new ort.Tensor("int32", Int32Array.from(ids), [1, ids.length]);
    const textResult = await textEncoder.run({
      [manifest.models.textEncoder.input]: inputIds,
    });
    const hiddenValue = textResult[manifest.models.textEncoder.output];
    if (!hiddenValue) {
      throw new Error(
        `The text encoder did not return "${manifest.models.textEncoder.output}". ` +
          "Check models.textEncoder.output in public/models/manifest.json.",
      );
    }
    const hidden = tensorToFloat32(hiddenValue);
    const hiddenShape = hiddenValue.dims.slice();
    // Copy: the UNet input must not alias a GPU-backed output buffer.
    const encoderHiddenStates = new ort.Tensor("float32", new Float32Array(hidden), hiddenShape);
    const textEncoderMs = now() - textEncoderStart;
    console.debug(`[sd] text encoder ${textEncoderMs.toFixed(0)} ms`);
    onStage?.({ stage: "text-encoder", ms: textEncoderMs });
    await yieldToUi();

    // One-step UNet.
    onStage?.({ stage: "unet" });
    await yieldToUi();
    const unetStart = now();
    const latentSize = manifest.pipeline.latent;
    const latentShape = [1, 4, latentSize, latentSize];
    const latent = latentFromSeed(seed, manifest.pipeline.sigma, latentShape);
    const sigma = manifest.pipeline.sigma;
    const sample = new ort.Tensor("float32", latent, latentShape);
    const timestep = new ort.Tensor(
      "int64",
      new BigInt64Array([BigInt(manifest.pipeline.timestep)]),
      [1],
    );
    const probeNames = probeOutputNames(manifest.layers);
    if (unet.outputNames.length > 0) {
      const available = new Set(unet.outputNames);
      if (!available.has("out_sample")) {
        throw new Error(
          'The loaded UNet does not expose "out_sample". Ensure public/models/unet-probed.onnx is ' +
            "the probed SD-Turbo UNet described by manifest.json.",
        );
      }
      for (const layer of manifest.layers) {
        const names = layer.attn
          ? [layer.attn, layer.v]
          : [layer.q, layer.k, layer.v].filter((name): name is string => typeof name === "string");
        if (layer.attnHeads) names.push(layer.attnHeads);
        for (const name of names) {
          if (!available.has(name)) {
            throw new Error(
              `Probe output "${name}" for layer ${layer.index} "${layer.label}" is not exposed by the UNet ` +
                "session. public/models/manifest.json and unet-probed.onnx disagree; re-run the model preparation.",
            );
          }
        }
      }
    }
    const feeds: Record<string, ort.Tensor> = {
      sample,
      timestep,
      encoder_hidden_states: encoderHiddenStates,
    };
    // The steering graph always takes 32 inputs. Zero masks/overrides keep the
    // base render identical to the un-steered model.
    if (this.canSteer) this.addZeroSteerFeeds(feeds);
    let unetResult: ort.InferenceSession.ReturnType;
    try {
      unetResult = await unet.run(feeds, ["out_sample", ...probeNames]);
    } catch (error) {
      throw new Error(
        `UNet inference failed: ${errorMessage(error)}. ` +
          "If this is an out-of-memory or WebGPU device-lost error, close other GPU-heavy tabs and reload.",
      );
    }
    const epsTensor = unetResult["out_sample"];
    if (!epsTensor) {
      throw new Error(
        'The UNet did not return "out_sample". Check that unet-probed.onnx is the probed SD-Turbo UNet.',
      );
    }
    const eps = tensorToFloat32(epsTensor);
    if (eps.length !== latent.length) {
      throw new Error(`UNet produced ${eps.length} values, expected ${latent.length} for the latent.`);
    }
    // `latent` is the scaled UNet input; x0 must use the raw z*sigma sample.
    const x0 = x0FromLatent(latent, eps, sigma, manifest.pipeline.vaeScaling);
    const unetMs = now() - unetStart;
    console.debug(`[sd] unet ${unetMs.toFixed(0)} ms`);
    onStage?.({ stage: "unet", ms: unetMs });
    await yieldToUi();

    // Snapshot the un-edited attention before probe extraction touches it.
    // These rows are the immutable source for every future steer() call.
    const baseAttention = this.captureBaseAttention(manifest, unetResult);

    // Probe extraction. q/k tensors are only requested for legacy manifests.
    onStage?.({ stage: "probe" });
    await yieldToUi();
    const probeStart = now();
    const qkv = new Map<string, ort.Tensor>();
    for (const name of probeNames) {
      const value = unetResult[name] as ort.Tensor | undefined;
      if (value) qkv.set(name, value);
    }
    const probes = await computeProbes(manifest, ids, concepts, qkv);
    const probeMs = now() - probeStart;
    console.debug(`[sd] probes ${probeMs.toFixed(0)} ms (${manifest.layers.length} layers)`);
    onStage?.({ stage: "probe", ms: probeMs });
    await yieldToUi();

    // VAE decode.
    onStage?.({ stage: "vae" });
    await yieldToUi();
    const vaeStart = now();
    const latentSample = new ort.Tensor("float32", x0, latentShape);
    let vaeResult: ort.InferenceSession.ReturnType;
    try {
      vaeResult = await vae.run({ [manifest.models.vaeDecoder.input]: latentSample });
    } catch (error) {
      throw new Error(`VAE decoder inference failed: ${errorMessage(error)}.`);
    }
    const imageValue = vaeResult[manifest.models.vaeDecoder.output];
    if (!imageValue) {
      throw new Error(
        `The VAE decoder did not return "${manifest.models.vaeDecoder.output}". ` +
          "Check models.vaeDecoder.output in public/models/manifest.json.",
      );
    }
    const image = imageDataFromNchw(imageValue, manifest);
    const vaeMs = now() - vaeStart;
    console.debug(`[sd] vae ${vaeMs.toFixed(0)} ms`);
    onStage?.({ stage: "vae", ms: vaeMs });

    const total = now() - started;
    const timings: Timings = {
      textEncoder: textEncoderMs,
      unet: unetMs,
      probe: probeMs,
      vae: vaeMs,
      total,
    };
    console.debug(
      `[sd] done in ${total.toFixed(0)} ms (text ${textEncoderMs.toFixed(0)}, unet ${unetMs.toFixed(0)}, ` +
        `probe ${probeMs.toFixed(0)}, vae ${vaeMs.toFixed(0)})`,
    );
    onStage?.({ stage: "done", ms: total });

    const layers: LayerProbe[] = probes.layers;
    // Keep the base render for steer(). `steer()` never writes this object.
    this.baseRender = {
      prompt,
      seed,
      ids: ids.slice(),
      concepts: concepts.slice(),
      encoderHiddenStates,
      latent,
      latentShape,
      sigma,
      attention: baseAttention,
    };
    return {
      prompt,
      seed,
      tokens: concepts,
      layers,
      importance: probes.importance,
      attentionShare: probes.attentionShare,
      image,
      timings,
    };
  }

  /**
   * Re-render the last base prompt/seed with one layer's attention overridden.
   *
   * Reuses the base text-encoder output and latent (no tokenize/text-encoder
   * run). All 32 steering tensors are fed: the selected layer gets the edited
   * mask/override, every other layer gets zeros. Rows are always built from
   * the base attention stored by generate(), so repeated edits never compound.
   */
  async steer(
    edit: SteerRequest,
    onStage?: (stage: StageProgress) => void,
  ): Promise<ActivationSet> {
    const manifest = this.manifest;
    const unet = this.unetSession;
    const vae = this.vaeSession;
    if (!manifest || !unet || !vae) {
      throw new Error("SDPipeline: models are not loaded. Call load() before steer().");
    }
    if (!this.canSteer) {
      throw new Error(
        "SDPipeline.steer: the loaded model has no attention-steering inputs. " +
          "manifest.layers needs override+mask names for every layer, and unet-probed.onnx must expose them. " +
          "Re-run the model preparation.",
      );
    }
    const base = this.baseRender;
    if (!base) {
      throw new Error(
        "SDPipeline.steer: no base render is available. Call generate() successfully first; " +
          "steering always reuses the last base prompt, seed, text embeddings and attention.",
      );
    }

    const layerIndex = edit.layer;
    if (!Number.isInteger(layerIndex) || layerIndex < 0 || layerIndex >= manifest.layers.length) {
      throw new Error(
        `SDPipeline.steer: layer ${edit.layer} is out of range (0..${manifest.layers.length - 1}).`,
      );
    }
    const layer = manifest.layers[layerIndex];
    const baseLayer = base.attention[layerIndex];
    if (!baseLayer) {
      throw new Error(
        `SDPipeline.steer: no base attention for layer ${layer.index} "${layer.label}". ` +
          'The manifest needs an "attn" probe for every steered layer.',
      );
    }
    if (edit.applyAll) {
      for (let index = 0; index < manifest.layers.length; index++) {
        if (base.attention[index]) continue;
        const missing = manifest.layers[index];
        throw new Error(
          `SDPipeline.steer: applyAll needs base attention for every layer, but layer ` +
            `${missing.index} "${missing.label}" has no attn probe.`,
        );
      }
    }
    if (edit.mask.length !== baseLayer.sites) {
      throw new Error(
        `SDPipeline.steer: mask for layer ${layer.index} "${layer.label}" has ${edit.mask.length} ` +
          `values, expected ${baseLayer.sites} (res ${layer.res}).`,
      );
    }
    const concept = base.concepts[edit.concept];
    if (!concept) {
      throw new Error(
        `SDPipeline.steer: concept ${edit.concept} is out of range ` +
          `(0..${Math.max(0, base.concepts.length - 1)}).`,
      );
    }
    if (
      edit.mode !== "boost" &&
      edit.mode !== "suppress" &&
      edit.mode !== "replace"
    ) {
      throw new Error(`SDPipeline.steer: unknown mode "${String(edit.mode)}".`);
    }
    const target = concept.index;
    if (!Number.isInteger(target) || target < 0 || target >= baseLayer.seqLen) {
      throw new Error(
        `SDPipeline.steer: concept "${concept.text}" position ${target} is outside the ` +
          `attention sequence (${baseLayer.seqLen}).`,
      );
    }
    const conceptPositions = base.concepts.map((token) => token.index);

    const started = now();

    // UNet with cached text embeddings + latent, and the 32 steering inputs.
    onStage?.({ stage: "unet" });
    await yieldToUi();
    const unetStart = now();
    const sample = new ort.Tensor("float32", base.latent, base.latentShape);
    const timestep = new ort.Tensor(
      "int64",
      new BigInt64Array([BigInt(manifest.pipeline.timestep)]),
      [1],
    );
    const probeNames = probeOutputNames(manifest.layers);
    const feeds: Record<string, ort.Tensor> = {
      sample,
      timestep,
      encoder_hidden_states: base.encoderHiddenStates,
    };
    this.addEditSteerFeeds(feeds, base, edit, target, conceptPositions);
    let unetResult: ort.InferenceSession.ReturnType;
    try {
      unetResult = await unet.run(feeds, ["out_sample", ...probeNames]);
    } catch (error) {
      throw new Error(
        `UNet inference failed while steering: ${errorMessage(error)}. ` +
          "If this is an out-of-memory or WebGPU device-lost error, close other GPU-heavy tabs and reload.",
      );
    }
    const epsTensor = unetResult["out_sample"];
    if (!epsTensor) {
      throw new Error(
        'The UNet did not return "out_sample". Check that unet-probed.onnx is the probed SD-Turbo UNet.',
      );
    }
    const eps = tensorToFloat32(epsTensor);
    if (eps.length !== base.latent.length) {
      throw new Error(
        `UNet produced ${eps.length} values, expected ${base.latent.length} for the latent.`,
      );
    }
    const x0 = x0FromLatent(base.latent, eps, base.sigma, manifest.pipeline.vaeScaling);
    const unetMs = now() - unetStart;
    console.debug(`[sd] steer unet ${unetMs.toFixed(0)} ms (layer ${layer.label})`);
    onStage?.({ stage: "unet", ms: unetMs });
    await yieldToUi();

    // Probe extraction from the edited attention. Base rows are untouched.
    onStage?.({ stage: "probe" });
    await yieldToUi();
    const probeStart = now();
    const qkv = new Map<string, ort.Tensor>();
    for (const name of probeNames) {
      const value = unetResult[name] as ort.Tensor | undefined;
      if (value) qkv.set(name, value);
    }
    const probes = await computeProbes(manifest, base.ids, base.concepts, qkv);
    const probeMs = now() - probeStart;
    console.debug(`[sd] steer probes ${probeMs.toFixed(0)} ms (${manifest.layers.length} layers)`);
    onStage?.({ stage: "probe", ms: probeMs });
    await yieldToUi();

    // VAE decode.
    onStage?.({ stage: "vae" });
    await yieldToUi();
    const vaeStart = now();
    const latentSample = new ort.Tensor("float32", x0, base.latentShape);
    let vaeResult: ort.InferenceSession.ReturnType;
    try {
      vaeResult = await vae.run({ [manifest.models.vaeDecoder.input]: latentSample });
    } catch (error) {
      throw new Error(`VAE decoder inference failed: ${errorMessage(error)}.`);
    }
    const imageValue = vaeResult[manifest.models.vaeDecoder.output];
    if (!imageValue) {
      throw new Error(
        `The VAE decoder did not return "${manifest.models.vaeDecoder.output}". ` +
          "Check models.vaeDecoder.output in public/models/manifest.json.",
      );
    }
    const image = imageDataFromNchw(imageValue, manifest);
    const vaeMs = now() - vaeStart;
    console.debug(`[sd] steer vae ${vaeMs.toFixed(0)} ms`);
    onStage?.({ stage: "vae", ms: vaeMs });

    const total = now() - started;
    // No text encoder on the steering path; `textEncoder` is omitted.
    const timings: Timings = {
      unet: unetMs,
      probe: probeMs,
      vae: vaeMs,
      total,
    };
    console.debug(
      `[sd] steer done in ${total.toFixed(0)} ms (unet ${unetMs.toFixed(0)}, ` +
        `probe ${probeMs.toFixed(0)}, vae ${vaeMs.toFixed(0)})`,
    );
    onStage?.({ stage: "done", ms: total });

    return {
      prompt: base.prompt,
      seed: base.seed,
      tokens: base.concepts,
      layers: probes.layers,
      importance: probes.importance,
      attentionShare: probes.attentionShare,
      image,
      timings,
    };
  }

  /** Release sessions and the model byte buffers. Safe to call repeatedly. */
  dispose(): void {
    for (const session of [this.textEncoderSession, this.unetSession, this.vaeSession]) {
      if (session) {
        void session.release().catch((error: unknown) => {
          console.debug(`[sd] session release failed: ${errorMessage(error)}`);
        });
      }
    }
    this.textEncoderSession = null;
    this.unetSession = null;
    this.vaeSession = null;
    this.tokenizer = null;
    this.manifest = null;
    this.baseRender = null;
    this.zeroSteer = null;
    // Sessions are gone; ORT no longer needs the directly-referenced model bytes.
    this.modelBytes.clear();
  }
}
