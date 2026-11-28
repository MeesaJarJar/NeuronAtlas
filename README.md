# Meesa Neuron Atlas

**A single-page, fully local SD-Turbo WebGPU instrument for looking inside a diffusion UNet.**

**Live:** [meesajarjar.com/NeuronAtlas](https://meesajarjar.com/NeuronAtlas/) · **Source:** [github.com/MeesaJarJar/NeuronAtlas](https://github.com/MeesaJarJar/NeuronAtlas)

[![CI](https://github.com/MeesaJarJar/NeuronAtlas/actions/workflows/ci.yml/badge.svg)](https://github.com/MeesaJarJar/NeuronAtlas/actions/workflows/ci.yml)

Type a prompt. SD-Turbo renders a 512² image in one denoising step. At the same time, the
cross-attention tensors of all 16 attention blocks are streamed back to the browser, turned into
concept-grounding maps, and arranged as a 3D activation volume. A self-organizing map groups the
prompt-conditioned neurons into functional areas.

Everything runs on your GPU through ONNX Runtime Web. No prompt, image, or activation leaves the
machine.

| the instrument | the functional atlas |
|---|---|
| ![SD-Turbo render and activation volume](docs/atlas.jpeg) | ![26×26 SOM of prompt-conditioned neurons](docs/som.jpeg) |

---

## Quick start

```bash
npm install
npm run prepare:models   # one-time: ~2.4 GB download + ONNX probe patch (Python 3.10+)
npm run prepare:heads    # optional per-head probes: patches a 1.65 GB copy + manifest copy
npm run prepare:vision   # optional image→concepts: ~3.8 GB source download, 1.2 GB ONNX export
npm run dev              # http://127.0.0.1:5173
```

`prepare:heads` writes `scripts/.cache/unet-probed-heads.onnx` and
`scripts/.cache/manifest-heads.json`; see `docs/heads-contract.md` for installing them into
`public/models/`.

The prep scripts need `onnx`, `onnxruntime`, `numpy`; `transformers` and `Pillow` are optional
(they only regenerate the reference image); the vision export needs `open_clip_torch` and `timm`:

```bash
pip install onnx onnxruntime numpy pillow transformers open_clip_torch timm
```

`prepare:models` downloads the fp16 SD-Turbo ONNX bundle from
[`schmuell/sd-turbo-ort-web`](https://huggingface.co/schmuell/sd-turbo-ort-web), adds 32 probe
outputs to the UNet graph (head-averaged attention + value projections for the 16 cross-attention
layers), verifies that the
image output is unchanged, and writes the result to `public/models/`. It is idempotent and
resumable.

The browser caches the weights with the Cache API, so subsequent visits skip the download.

**Requirements:** Chrome/Edge 121+ with WebGPU and `shader-f16` (a discrete GPU is recommended).
Without WebGPU the app falls back to the WASM backend — correct, but very slow. 8 GB+ of RAM is
advised because ORT keeps the fp16 model bytes resident.

**License:** SD-Turbo is released under the Stability AI Non-Commercial Research Community
License. This project is a research/visualization PoC, not a commercial product.

---

## What is visualized

### 1. The probe
The UNet is a standard SD-Turbo / SD 2.1 export. The preparation script inserts a mean over the
head axis after each cross-attention softmax and appends the resulting `[1, S, 77]` tensor plus the
existing `to_v` projection to `graph.output`. No weights are modified, no computation is rewired,
and the denoised image is bit-identical (verified with ONNX Runtime CPU: cosine 1.0, max abs diff 0).
The graph is unfused, and `batch × heads` is folded into one axis, so the mean is taken over axis 0.

### 2. Concept attention (the 3D volume)
For each layer, prompt token, and head:

```
A = softmax(Q · Kᵀ / √d_head)      # over all 77 CLIP positions
```

Heads are averaged. The probability mass is then renormalized over the *real* prompt tokens
(BOS/EOS/padding removed), so each spatial site distributes its attention across concepts. This is
an attribution lens, not the model's raw probability mass. The token chips show each token's share of
this prompt-token attention over all 16 layers and spatial sites; the shares sum to 100% within the
prompt and are not pixel attribution.

The 16 maps are stacked along Z. Plane size follows the feature resolution, producing the
characteristic 64² → 8² → 64² hourglass. **EXPLODE** lays the same 16 maps out as an 8 × 2 labelled
contact sheet at equal display size, so every layer can be compared side by side; **CLOUD** switches
to the SOM neuron cloud. The slider/select can isolate a layer; the image overlay shows the same
field on top of the render. See [docs/visualizations.md](docs/visualizations.md) for the planned
layer-profile, concept-route, and attention-delta modes.

### 3. Functional atlas (SOM)
Each neuron `(layer, channel)` has a signature over the prompt tokens taken from its value
projection. Signatures are centred and L2-normalised per neuron (selectivity, not magnitude), then
standardised, PCA-reduced (≤12D), and trained on a 26×26 self-organizing map. The cell color is the
dominant concept; brightness is hit density; the U-matrix exposes boundaries between functional
regions. Click a cell to see its top concepts, its layer composition, and sample neurons.

The **positions** target swaps the neuron signatures for spatial sites `(layer, h, w)` and clusters
them by their concept-attention profile — useful for seeing where in the image a concept is bound.

It is an atlas of **prompt-conditioned function**, not a literal volumetric map of weights.

### 4. Steering the attention
Select a layer in the rail (for example `U3.2 · 64²`), enable **paint**, and brush a region on the
**02 / RENDER image on the left** — not on the 3D activation volume, which is read-only. Choose
**boost**, **suppress**, or **replace** for the active concept. **All layers** is enabled by default:
the painted mask is scaled to every cross-attention layer's resolution and applied there, which
produces a much stronger image change. Uncheck it for a single-layer edit at the selected layer.
On stroke release the UNet is re-run; the image, slices, and matrix update automatically. The
**diff** toggle shows an amplified absolute difference, so even subtle edits are visible. A
before/after wipe compares the original render with the steered one, and an `original / edited`
toggle switches the 3D slices and token × layer matrix between the two states.

The UNet is patched once with a `mask` + `override` input per cross-attention block. With all masks
at zero the graph is bit-identical to the unsteered model. This edits the layer's **softmax attention
probabilities**, not its raw `Wq/Wk/Wv` projection matrices; the rest of the network stays frozen.

### 5. Image → concept tokens
Use the **image icon** next to Generate — or **Analyze an image** on the first-run card — to upload an image. The app runs the **paired OpenCLIP
ViT-H/14 image tower**, L2-normalizes its 1024-d embedding, and compares it against a precomputed
concept lexicon embedded by the same CLIP text encoder (including its text projection). The top
concepts are shown with cosine scores and their CLIP BPE tokens; **Use as prompt** turns them into a
prompt for the atlas.

The image tower is a separate **1.2 GB fp16** on-demand download, cached locally, and does not need
the SD-Turbo network to be loaded. The first analysis also compiles WebGPU pipelines; subsequent
images are ~0.2–0.4 s. This is embedding retrieval against a fixed, expandable lexicon — not a
free-form caption. Everything stays local.

---

## Architecture

```
src/
  main.ts               integration + UI wiring
  store.ts              tiny observable app state
  types.ts              activation / manifest / SOM contracts
  pipeline/
    tokenizer.ts        CLIP BPE (validated against transformers)
    sd.ts               ORT sessions, download cache, 1-step sampler
    probe.ts            attention + V → head-averaged concept maps
    vision.ts           CLIP ViT-H/14 image tower + concept retrieval
  viz/
    volume3d.ts         three.js layer-stack volume + neuron cloud
    volumeLens.ts       concept/delta/entropy slice helpers
    profile.ts          16-layer token profile
    matrix.ts           token × layer / co-activation heatmap
    overlay.ts          concept / dominant-token / entropy overlays
    somView.ts          26×26 SOM canvas
  som/
    core.ts             seeded SOM + PCA (pure, testable)
    som.worker.ts       off-main-thread training
    somClient.ts        worker facade + request builder
  ui/
    boot.ts             first-run download overlay
    layerRail.ts        layer selector
    inspector.ts        SOM cell inspector
    siteInspector.ts    site -> token distribution inspector
    layerSheet.ts       4×4 layer contact sheet
    headSheet.ts        per-head contact sheet
    status.ts           header/footer chrome
    vision.ts           image → concept tokens modal
```

Model assets under `public/models/`:

```
text_encoder.onnx       CLIP ViT-H/14 text tower (650 MB)
unet-probed.onnx        canonical 33-output steerable SD-Turbo UNet (1.65 GB)
unet-probed-heads.onnx  same weights + 16 per-head attention outputs (1.65 GB)
vae_decoder.onnx        VAE (95 MB)
clip_vision.onnx        paired CLIP ViT-H/14 image tower (1.2 GB, on demand)
concepts.bin/.json      precomputed concept embeddings + BPE tokens (~2.5 MB)
vision-manifest.json    vision preprocessing + asset contract
```

## Performance (reference)

Measured on an RTX 4070 / Chrome 152, 512×512, one step:

| stage | first run | steady state |
|---|---|---|
| CLIP text encoder | ~0.1 s | ~0.1 s |
| UNet (fp16, WebGPU) | 0.8–1.5 s | **~0.7 s** |
| probe extraction | ~0.2 s | ~0.2 s |
| VAE decoder | ~0.4–0.5 s | ~0.4 s |
| 26×26 SOM (12,480 neurons) | ~1.1–1.7 s | ~1.1–1.7 s |
| steer pass (UNet + probes + VAE) | 1.2–1.6 s warm | **~1.2 s** |
| image tower (ViT-H/14, 224²) | ~0.2–1 s first | **~0.3 s** |

The first UNet evaluation after a reload compiles WebGPU pipelines and is noticeably slower. Warm
steer strokes are ~1.2 s; a cold first steer can be slower while the browser warms up. Weights are
cached with the Cache API; session compilation still happens each page load.

## Controls

- **⌘/Ctrl + Enter** — generate
- **Click a concept chip** — isolate that token everywhere (Shift-click to multi-select)
- **Click a layer chip** — emphasize one depth plane and pin the image overlay to it
- **Click a matrix cell** — jump to that token × layer pair; switch the matrix to **co-activation**
  for a token × token spatial-similarity matrix
- **slices / explode / cloud** — stacked layer volume, 8 × 2 labelled layer contact sheet, or PCA neuron cloud
- **lens concept / delta / entropy** — per-layer attention, edited−original attention (after a steer),
  or per-site attention entropy
- **routes** — connect the selected token's attention centroid through all 16 layers
- **sheet / heads** — 4 × 4 layer contact sheet, or per-head contact sheet for the selected layer
- **overlay concept / dominant / entropy** — color the render by one token, by the winning token at
  each site, or by attention entropy; **probe site** switches the inspector to a clicked location
- **03B layer profile** — selected token's mean attention at each layer, original vs edited
- **Select a layer → paint** — brush a region on the render, then boost / suppress / replace the
  active concept's attention. **All layers** is on by default; uncheck it for a single-layer edit.
- **original ↔ edited** — wipe the image between the original and steered renders; **diff** shows an
  amplified difference; toggle the 3D slices and matrix between the two probe sets; **reset** clears
  the edit.
- **Build map** — retrain the SOM (neuron signatures or spatial sites) from the currently displayed
  probe set
- **Image icon** (or **Analyze an image** on the first-run card) — upload an image and retrieve its
  top concept words + CLIP BPE tokens; optionally use them as a prompt
- **method ?** — assumptions and caveats

## Deployment

The runtime is entirely static: the browser loads the ONNX files and runs them with WebGPU/WASM.
No Node process, PHP, or server-side inference is required. Build locally and upload the contents
of `dist/`:

```bash
npm run build                      # domain root
npm run build -- --base=/NeuronAtlas/   # subfolder deployment
```

`public/models/` holds ~3.6 GB of ONNX files and is gitignored. `npm run build` copies it into
`dist/` (~3.6 GB); upload that directory over SFTP/rsync rather than cPanel File Manager. The
manifest paths are relative, and `main.ts`/`ort.ts` derive their URLs from `import.meta.env.BASE_URL`,
so the same build works at a domain root or a subfolder.

`public/.htaccess` is copied to `dist/` and sets the ONNX/WASM MIME types, disables gzip for the
multi-GB weights, and caches them. HTTPS is required for WebGPU and the Cache API. For many users,
serve `dist/models/` from object storage/CDN; the manifest paths are relative, so a base URL change is
enough. The vision tower and `vision-manifest.json` are only fetched when the image modal is used;
the SD models are unchanged.

`npm run dev` automatically copies the ORT WebGPU WASM binary into `public/ort/` first; run
`npm run setup:ort` once if you serve the files manually. `vite.stable.config.ts` is a no-HMR
variant used for stable screenshots/preview (`npx vite --config vite.stable.config.ts --port 5200`).

## Notes & limits

- 1-step SD-Turbo only. Multi-step Euler scheduling is intentionally out of scope.
- The default maps are head-averaged. The optional per-head model exposes 16 extra outputs
  (26.5 MiB total per UNet run) and lights up the **heads** contact sheet for the selected layer.
- Attention is correlational. It shows where concepts are routed, not why the model chose them.
- Steering changes the selected layer's **cross-attention probabilities** at painted sites. It does
  not rewrite `Wq/Wk/Wv` or retrain weights; the rest of the network is frozen. The before/after
  images use the same seed and text embeddings. This is attention steering, not inpainting: it can
  shift texture and layout, but it does not guarantee that a new object appears.
- Image → concepts retrieves the closest entries from a fixed concept lexicon; it is not a caption.
  The image tower is the paired OpenCLIP ViT-H/14 visual encoder for the SD 2.1 text tower.
- The probe tensors are fp16: about 5.8 MB per generation (16 head-averaged attention maps + 16
  value projections), plus the derived per-concept maps.

## License

The application code is released under the MIT License (see `LICENSE`). That license does not
cover the model weights. SD-Turbo is distributed under the Stability AI Non-Commercial Research
Community License; OpenCLIP and the ViT-H/14 checkpoint have their own terms. See `NOTICE.md` and
the upstream model cards before using the weights.
