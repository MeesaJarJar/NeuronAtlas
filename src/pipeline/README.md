# `src/pipeline` — browser inference

SD-Turbo (SD 2.1, one step) in the browser with ONNX Runtime Web. Everything is
driven by `public/models/manifest.json`; no tensor names or layer geometry are
hardcoded.

## API

```ts
import { SDPipeline } from "./pipeline";

const sd = new SDPipeline(); // { baseUrl: "/models", cacheName: "..." }
const manifest = await sd.load((p) => {
  // p.model: current asset ("manifest", "tokenizer/vocab", "text_encoder", "unet", ...)
  // p.loaded / p.total: bytes of the current asset
  // p.fraction: cumulative progress over ALL assets, 0..1
  // p.cached: true when the whole current asset came from Cache Storage
});

const result = await sd.generate("a cinematic photo of a snowy cabin", 1234, (stage) => {
  // stage.stage: "tokenize" | "text-encoder" | "unet" | "probe" | "vae" | "done"
  // stage.ms: present when a stage completes ("tokenize", "done" included)
});
// result: ActivationSet { prompt, seed, tokens, layers, importance, image, timings }

// Attention steering, from the base render above. `mask` is [res*res] in 0..1.
if (sd.canSteer) {
  const edited = await sd.steer(
    { layer: 6, mask, concept: 2, mode: "boost", strength: 0.6 },
    (stage) => {
      // "unet" | "probe" | "vae" | "done" (no tokenize/text-encoder)
    },
  );
  // edited: same prompt/seed/tokens, edited image and probes.

  // Same painted region, all 16 cross-attention layers in one UNet run:
  await sd.steer({ layer: 6, mask, concept: 2, mode: "boost", strength: 0.6, applyAll: true });
}
```

Other exports: `ClipTokenizer`, `contentTokens`, `computeProbes` (used internally),
`latentFromSeed`, `x0FromLatent`, `fp16ToFloat32`, `float32ToFp16Bits`,
`buildSteerLayer`, `detectWebGPU`, `configureOrt`.

### Sampler

`latentFromSeed()` returns the **scaled UNet input** `z * sigma / sqrt(sigma^2 + 1)`.
The Euler x0 step uses the raw sample `z * sigma`, so `generate()` calls
`x0FromLatent(latent, eps, sigma, vaeScaling)`, which reconstructs it:

```
raw = latentScaled * sqrt(sigma^2 + 1)   // == z * sigma
x0  = (raw - sigma * eps) / 0.18215
```

For z=1, eps=0 and sigma=14.6146 this gives `x0 = sigma / 0.18215`.

### Loading and progress

- Assets are fetched with streaming progress and written to Cache Storage
  (`caches.open(cacheName)`). The response is cloned for `cache.put` in the
  background while the original body is read once into an `ArrayBuffer`.
- `progress.fraction` is cumulative across the manifest, tokenizer files, text
  encoder, UNet and VAE. Cached files count as fully loaded immediately, so the
  boot bar advances monotonically 0 → 1.
- Downloaded `ArrayBuffer`s stay on the instance while sessions exist because
  ORT sessions are created with `use_ort_model_bytes_directly` (no copy).
  `dispose()` releases sessions and buffers.

### Backend

`detectWebGPU()` requests an adapter. Sessions are first created with
`executionProviders: ["webgpu"]`; on any failure the pipeline logs an actionable
message, switches `backend` to `"wasm"`, and retries the failing session with
WASM. Session options use `enableMemPattern: false`, `enableCpuMemArena: false`,
and:

```ts
extra: {
  session: {
    use_ort_model_bytes_directly: "1",
    use_ort_model_bytes_for_initializers: "1",
    disable_prepacking: "1",
  },
}
```

`preferredOutputLocation` is deliberately **not** set, so WebGPU outputs stay
CPU-readable.

### ORT 1.23 / browser notes

- The WebGPU bundle needs the asyncify WASM runtime. `configureOrt()` sets
  `ort.env.wasm.wasmPaths = { wasm: "/ort/ort-wasm-simd-threaded.asyncify.wasm" }`.
  `load()` HEADs that file and throws a message pointing at
  `npm run setup:ort` if it is missing (otherwise Vite returns index.html and ORT
  fails with `expected magic word 00 61 73 6d, found 3c 21 64 6f`).
- ORT 1.23 in Chrome 152 returns fp16 tensors as **`Float16Array`** (already
  numeric). `tensorToFloat32` also handles `Float32Array` and legacy
  `Uint16Array` raw half bits (64K lookup table).
- Small `Uint8Array` views of the model buffers are created per session; the
  underlying buffers are retained by the pipeline.

## Attention normalization

The probed UNet emits, per layer, `attn` = head-averaged cross-attention after a
softmax over **all 77 key positions** (BOS, prompt, EOS, padding), shape
`[1, res*res, 77]`, plus `v` = value projection `[1, 77, channels]`.

For attribution the pipeline keeps only real prompt tokens and renormalizes each
spatial site so its concept weights sum to 1:

```
w(c, s) = attn[s, p_c] / Σ_{prompt tokens t} attn[s, p_t]
```

This is the explored attribution: padding/BOS/EOS can absorb much of the true
softmax mass, and dropping them without renormalizing would make maps depend on
prompt length and padding. `LayerProbe.attn` stores these weights token-major as
`[nConcepts * res * res]`; `LayerProbe.v` stores raw value rows token-major as
`[nConcepts * channels]`.

`importance` is computed from the **raw** (pre-renormalization) probabilities —
the mean attention mass each concept receives over space and depth, then divided
by the maximum. Using the site-renormalized maps would give every concept
exactly `1 / nConcepts`.

### Legacy manifests

If `manifest.layers[i].attn` is absent but legacy `q`/`k` outputs are present,
`computeProbes` falls back to computing q·k/√headDim, a 77-way softmax, and the
same real-token renormalization in JS. New manifests do not request q/k outputs.

## Attention steering

The prepared UNet adds one input pair per layer:

```
attn_override_<layer index>  float16  [1, S, 77]
attn_mask_<layer index>      float16  [1, S, 1]
```

`manifest.layers[i]` names them in `override`/`mask` (`steerDtype: "float16"`).
The graph computes, per head,

```
new = (1 - mask[s]) * softmax[s] + mask[s] * override[s]
```

and the existing `attn` probe is the head mean of `new`. One override row is
broadcast across all heads, so the base rows used for edits are the same
head-averaged `attn` values the visualization sees.

### Base-attention invariant

`generate()` stores a base context on the pipeline: prompt, seed, ids, concepts,
the text-encoder output tensor, the seeded latent, and a full f32 copy of every
un-edited `attn` row (`[S * 77]` per layer, ~8.3 MB total). The copy is taken
directly from the `attn` output before probe extraction.

`steer()`:

- reuses that base prompt/seed, `encoder_hidden_states` and latent, so the text
  encoder is **not** run again (`timings.textEncoder` is omitted);
- feeds all 32 steering tensors — the selected layer gets the edited pair, the
  other 15 pairs are zeros;
- runs UNet → probes → VAE and returns an edited `ActivationSet`;
- **never writes the base context**. Repeated edits are always computed from the
  same base attention, not from the previous edited result.

`generate()` clears the base when it starts and stores a new one only after a
successful render. A failed generate therefore leaves no stale base. `steer()`
throws if `canSteer` is false or no base exists. `canSteer` is true when the
manifest declares `override` + `mask` for every layer and the UNet session
exposes those inputs (steering also needs `attn` probes for the base rows).

### Scope: one layer or all layers

`SteerRequest.applyAll` selects the target set:

- `false`/omitted (default): only `edit.layer` is edited; the other 15 pairs stay
  zero.
- `true`: the same painted region is applied to **all 16** layers in one UNet
  run. `edit.mask` is still expressed at the selected layer's resolution;
  `resampleMask()` bilinearly resizes it to each target layer's `res * res`
  (pixel-center coordinates, edge-clamped, clamped to 0..1). Each target layer
  builds its override from that layer's own base attention and the same target
  token position, concept set, mode and strength. Layers are still fed one mask
  and one override each; no layer is left out of the 32-input feed.

The returned `ActivationSet` contains the edited probes for every layer, so the
UI can keep visualizing the selected layer while the image reflects all-layer
steering. The base attention/image are unchanged. `applyAll` requires base
attention for every layer and throws if a layer has no `attn` probe.

All-layer row math touches ~2.07M values (26,944 sites × 77) versus at most
315k for a 64×64 single layer, and materializes ~4.1 MB of fp16 overrides. That
is small compared with the UNet, but it is the main extra CPU cost of the mode.

### Override row math

For each spatial site `s`, let `row = baseFull[layer][s * 77 + j]`, `p` be the
edited concept's sequence position (`tokens[concept].index`), and
`strength` be clamped to 0..1. Base rows are normalized to sum 1 first.

- **boost**: `row[p] *= 1 + 3 * strength`; renormalize the full row.
- **suppress**: `row[p] *= max(0, 1 - strength)`; renormalize the full row.
- **replace**: `conceptMass = sum(row at every real prompt-token position)`,
  `padMass = 1 - conceptMass`. The replacement keeps the non-concept
  (BOS/EOS/padding) entries, zeros every real concept position, and sets the
  target to `1 - padMass` (all concept mass on the target). Then
  `row = (1 - strength) * row + strength * replacement` (both sum to 1).

Rows are clamped to non-negative values and renormalized (a zero sum falls back
to a uniform row). For sites with `mask == 0` the override row is written as
zeros; the graph ignores it, so an all-zero mask feed is exactly the base
attention. `steer()` also clamps mask values to 0..1 and rejects a mask whose
length is not `res * res`.

Inputs are encoded with `float32ToFp16Bits()`, which returns raw half bits in a
`Uint16Array`. ORT accepts that layout both on legacy builds (expects raw bits)
and on Chrome 152+/ORT 1.23 (reinterprets the `Uint16Array` as `Float16Array`).

## CLIP vision encoder (image → concepts)

`VisionEncoder` runs a projected OpenCLIP ViT-H/14 image encoder in the browser
and matches the resulting 1024-d embedding against the concept bank used by the
atlas.

```ts
import { VisionEncoder } from "./vision";

const vision = new VisionEncoder(); // { baseUrl: "/models", cacheName: "..." }
await vision.load((p) => {
  // p.stage: "manifest" | "concepts-meta" | "concepts" | "model" | "ready"
  // p.loaded / p.total: bytes of the current asset
  // p.fraction: cumulative progress over all assets, 0..1
  // p.cached: true when the whole current asset came from Cache Storage
});
const { concepts, ms } = await vision.analyze(file, 12);
// concepts: [{ word, tokens, category?, score }] — cosine in -1..1, sorted.
vision.dispose();
```

All paths, tensor names, the input size and CLIP mean/std come from
`public/models/vision-manifest.json`. If it is missing, `load()` throws an error
telling you to run `npm run prepare:vision`. The model contract is
`pixel_values [1, 3, 224, 224]` → `image_embeds [1, 1024]`; `concepts.bin` is
`count × dim` row-major (fp16 or fp32) and `concepts.json` supplies
`{count, dim, dtype, concepts: [{word, tokens, category?}]}`. Row lengths are
checked against both files and each concept row is L2-normalized defensively
(zero/non-finite rows become zeros instead of NaNs).

Downloads are streamed with cumulative progress and cached under
`meesa-neuron-atlas-vision-v1` (model, concepts binary and concepts metadata;
the manifest itself is `no-cache`). Cache hits count as loaded immediately. The
downloaded model `ArrayBuffer` stays referenced while the session exists because
sessions use `use_ort_model_bytes_directly`.

### Preprocessing

- Inputs may be `Blob`/`File`, `ImageBitmap`, or `HTMLImageElement`. Bitmaps are
  created with `imageOrientation: "from-image"` (EXIF respected) and closed by
  the encoder only when it created them.
- The shortest side is scaled to 224 and the image is center-cropped 224×224
  with one cover `drawImage` on an `OffscreenCanvas` (DOM canvas fallback).
  Pixels are read back as RGBA, converted to RGB CHW, and normalized as
  `(byte / 255 - mean[c]) / std[c]` using the manifest values. The canvas uses
  the default sRGB color space, with no extra color management.
- `pixel_values` is `[1, 3, 224, 224]`. `float16` models get raw half bits from
  `float32ToFp16Bits()` in a `Uint16Array`; `float32` models get a
  `Float32Array`. `image_embeds` is read through `tensorToFloat32()` (handles
  `Float16Array`, raw `Uint16Array` halves and `Float32Array`), copied, and
  L2-normalized.
- Scores are dot products of unit vectors (cosine), not softmax. The top `topK`
  concepts are sorted descending with concept-index tie-breaking.

### Backend

`load()` detects WebGPU and creates the session with it; any failure logs an
actionable message and retries on WASM. ViT-H/14 is a poor fit for the CPU
backend (memory and speed), so WebGPU is strongly recommended. Session options
match the SD pipeline: `enableMemPattern: false`, `enableCpuMemArena: false`,
and `use_ort_model_bytes_directly: "1"` (plus direct initializer bytes and no
prepacking). `preferredOutputLocation` is not set, keeping `image_embeds`
CPU-readable.

## Tests

```bash
node --experimental-strip-types src/pipeline/tokenizer.test.ts
node --experimental-strip-types src/pipeline/helpers.test.ts
node --experimental-strip-types src/pipeline/probe.test.ts
node --experimental-strip-types src/pipeline/steer.test.ts
node --experimental-strip-types src/pipeline/vision.test.ts
npx tsc --noEmit
```

`tokenizer.test.ts` checks all 7 prompts in `tests/tokenizer-reference.json`
against exact 77-id sequences and uses `public/models/tokenizer/` when present,
otherwise the schmuell/sd-turbo-ort-web repo on Hugging Face.
`helpers.test.ts` covers all 65,536 fp16 values and seeded-latent determinism.
`probe.test.ts` covers the attention-probe renormalization.
`steer.test.ts` covers boost/suppress/replace row math, mask clamping, the
zero-mask no-op, mask resampling (64→32/16/8 and 16→64), single-layer vs
all-layer plans, and the f32→fp16 encoder (including a native `Float16Array`
oracle where available).
`vision.test.ts` covers the cover-crop geometry, RGBA→normalized CHW
preprocessing (including a 224×224 solid image), fp16 round trips for
`pixel_values`, defensive concept normalization, cosine/topK ordering and ties,
and the pure validation errors. It needs no ORT session or model.

Reference quirk: a standalone `!` token is mapped to id 0 (the pad slot, which is
`!` in CLIP's vocab), matching `tests/tokenizer-reference.json`. Canonical CLIP
would use `!</w>` (256); the override only affects that exact piece.
