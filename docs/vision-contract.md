# Vision / concept-embedding contract

Browser assets for the image-to-concepts panel: a paired OpenCLIP ViT-H/14
image tower and a precomputed concept lexicon in the same 1024-d CLIP space.

## Model

| field | value |
| --- | --- |
| checkpoint | `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` |
| open_clip | `ViT-H-14` / `laion2B-s32B-b79K` |
| exported module | `model.visual` (the full image tower, including `visual.proj`) |
| input | `pixel_values` `[1, 3, 224, 224]` `float16` |
| output | `image_embeds` `[1, 1024]` `float16` |
| opset | 17 |
| weights | fp16, embedded in one `.onnx` file (no external data) |
| batch | fixed 1 |
| file | `public/models/clip_vision.onnx`, 1,264,527,763 bytes (1264.5 MB) |
| sha256 | `2b7c040679389446221dea3dc86180f8107c024f5afa9c7b3911799519f46cd7` |
| graph | 1357 nodes, 402 initializers |
| exporter | PyTorch 2.11.0+cu128 legacy TorchScript ONNX exporter |
| simplification | onnxsim fixed-shape fold |

`open_clip` 3.3's `CLIP.encode_image` is exactly `self.visual(image)`.
`VisionTransformer.forward` pools the class token, applies `ln_post`, then
`pooled @ visual.proj` (`[1280, 1024]`).  The exported graph therefore ends at
the same projected 1024-d features as `model.encode_text`, not at the raw
1280-d ViT width.  This was checked directly: for the same input,
`model.visual(x)` and `model.encode_image(x)` are identical.

## Preprocessing (exact)

The values below are read from the actual `create_model_and_transforms`
pipeline, not copied from a config:

1. Convert to RGB.
2. Resize the shorter side to 224 with bicubic interpolation and antialias (`torchvision.transforms.v2.Resize(224, interpolation=BICUBIC, antialias=True)`).
3. Center-crop to 224x224.
4. Scale to `[0, 1]` (`ToTensor`), then normalize per channel:

```text
mean = [0.48145466, 0.4578275, 0.40821073]
std  = [0.26862954, 0.26130258, 0.27577711]
```

5. Layout is NCHW `[1, 3, 224, 224]`, dtype float16.  Do **not** flip to BGR
   and do **not** use ImageNet's 0.485/0.456/0.406 statistics; CLIP uses the
   values above.

## Concept lexicon

- 1347 unique display phrases: 997 ImageNet-1k class names + 350 curated scene/architecture/nature/interior terms.
- ImageNet source: `pytorch/hub` `imagenet_classes.txt` (1000 entries;
  3 duplicate display names removed).
- Curated additions cover the SD cabin domain (cabin, log cabin, snowy
  cabin, pine forest, snow, winter, chimney, porch, window, warm light,
  wooden, mountain, lake) plus scenes, weather, lighting, materials,
  styles, people, animals, food, transport, interiors, objects and
  activities.  A phrase is kept only once; curated duplicates of ImageNet
  names are dropped (16 removed).
- Category counts: `activity` 12, `animal` 19, `architecture` 38, `food` 12, `imagenet` 997, `interior` 27, `lighting` 18, `material` 27, `nature` 66, `object` 14, `people` 12, `scene` 67, `style` 18, `transport` 10, `weather` 10.

Templates (each concept is encoded three times):

```text
a photo of {}
a picture of {}
{}
```

Each template embedding is L2-normalized, the three normalized vectors are
averaged, and the average is L2-normalized again.  The rows are stored as
little-endian float16, row-major `[N, 1024]`:

```text
public/models/concepts.bin   1347 x 1024 float16 = 2,758,656 bytes (2.8 MB)
row i       = concepts.concepts[i]
row stride  = 1024 * 2 bytes = 2048 bytes
byte order  = little-endian
```

Stored fp16 row norms: min 0.999772, max 1.000240, mean 0.999999.
They are normalized in fp32 before the fp16 cast; consumers may normalize
again for exact unit length.

`concepts.json` contains `count`, `dim`, `dtype`, and one object per row:

```json
{ "word": "snowy cabin", "tokens": ["snowy</w>", "cabin</w>"], "category": "scene" }
```

`tokens` are the CLIP BPE pieces for the display phrase, with BOS/EOS
removed.  `</w>` marks a word-final piece and is intentional.

## Verification

ONNX Runtime CPU (`CPUExecutionProvider`) compared with PyTorch on the same
preprocessed image.  Both vectors are L2-normalized before the cosine, so the
number is invariant to the unnormalized output scale (the graph emits the
projected feature, not a unit vector).

| image | what | ONNX vs torch fp32 | ONNX vs torch fp16 | max abs | rel L2 |
| --- | --- | ---: | ---: | ---: | ---: |
| `docs/reference.png` | covered porch / cabin interior (repository reference) | 0.999998357 | 0.999997965 | 0.01109 | 0.001828 |
| `scripts/.cache/validation/snowy_cabin.jpg` | snowy log cabin in a pine forest | 0.999994224 | 0.999998453 | 0.01134 | 0.003403 |
| `scripts/.cache/validation/dog.jpg` | golden retriever puppy | 0.999998080 | 0.999999318 | 0.00576 | 0.001960 |

All fp32 cosines are above the required 0.999.  The example images are
`docs/reference.png` plus two Wikimedia Commons photos downloaded into
`scripts/.cache/validation/` (the cache is not shipped).

### In-browser WebGPU check (recorded on this machine)

The same `clip_vision.onnx` was loaded with `onnxruntime-web` 1.23.0 in
Chromium (`executionProviders: ['webgpu']`) on the RTX 4070.  The adapter
is NVIDIA Lovelace; this browser reported `shader-f16 = false`, but the
fp16 graph still ran (ORT WebGPU converts/emulates as needed).

| measurement | value |
| --- | ---: |
| model fetch (localhost) | 1,264,527,763 bytes in 1.52 s |
| session create | 1.34 s |
| first inference | 0.74 s |
| output | `[1, 1024]` `Float16Array` |
| cosine vs ONNX CPU | 0.998208 |
| top-8 | porch, patio, rustic style, cabin porch, cottagecore, front porch, rustic, stone |

The app's canvas path (`coverPlacement` + one `drawImage` with
`imageSmoothingQuality = "high"`, then `(byte/255 - mean)/std`) was also
run end-to-end through the same session: top-8 porch, patio, cottagecore,
rustic, cabin porch, rustic style, front porch, stone; cosine 0.947 vs the
torchvision-preprocessed vector (different resampler), 130 ms warm run.
Top-1 is still `porch`, so the canvas preprocessing is compatible with the
concept bank.  The canvas run used the app's exact session options
(`use_ort_model_bytes_directly`, `use_ort_model_bytes_for_initializers`,
`disable_prepacking`) and raw fp16 bits in a `Uint16Array` (the app's
`float32ToFp16Bits` path); session 1.77 s, first inference 0.67 s, and
the output was a `Float16Array`.

The exact-input browser path is ~0.998 rather than the CPU's 0.99999, but the top-1
and the set of top concepts are unchanged; this is acceptable for the
concept UI.  The 0.999 requirement above is the ONNX CPU vs PyTorch
contract.  Browsers that expose `shader-f16` should be closer to the CPU
number; ORT WebGPU still runs this graph when the feature is absent.

### Top concepts: `docs/reference.png`

_covered porch / cabin interior (repository reference) — sd-neuron-atlas docs/reference.png_

| rank | concept | category | cosine | tokens |
| ---: | --- | --- | ---: | --- |
| 1 | porch | architecture | 0.2799 | `porch</w>` |
| 2 | patio | imagenet | 0.2735 | `patio</w>` |
| 3 | cabin porch | scene | 0.2505 | `cabin</w> porch</w>` |
| 4 | rustic style | style | 0.2488 | `rustic</w> style</w>` |
| 5 | cottagecore | style | 0.2422 | `cott ag ec ore</w>` |
| 6 | front porch | architecture | 0.2353 | `front</w> porch</w>` |
| 7 | rustic | style | 0.2294 | `rustic</w>` |
| 8 | stone | material | 0.2129 | `stone</w>` |

### Top concepts: `scripts/.cache/validation/snowy_cabin.jpg`

_snowy log cabin in a pine forest — Wikimedia Commons, Snowy cabin in the woods (Unsplash)_

| rank | concept | category | cosine | tokens |
| ---: | --- | --- | ---: | --- |
| 1 | snowy cabin | scene | 0.3398 | `snowy</w> cabin</w>` |
| 2 | winter | nature | 0.3257 | `winter</w>` |
| 3 | cozy cabin | scene | 0.3209 | `cozy</w> cabin</w>` |
| 4 | mountain cabin | scene | 0.3120 | `mountain</w> cabin</w>` |
| 5 | snowy landscape | scene | 0.3087 | `snowy</w> landscape</w>` |
| 6 | rustic cabin | scene | 0.3029 | `rustic</w> cabin</w>` |
| 7 | wooden cabin | scene | 0.3026 | `wooden</w> cabin</w>` |
| 8 | cold weather | weather | 0.3015 | `cold</w> weather</w>` |

### Top concepts: `scripts/.cache/validation/dog.jpg`

_golden retriever puppy — Wikimedia Commons, Callie the golden retriever puppy_

| rank | concept | category | cosine | tokens |
| ---: | --- | --- | ---: | --- |
| 1 | golden retriever | imagenet | 0.3424 | `golden</w> retriever</w>` |
| 2 | puppy | animal | 0.3200 | `puppy</w>` |
| 3 | dog | animal | 0.3153 | `dog</w>` |
| 4 | teddy | imagenet | 0.2781 | `teddy</w>` |
| 5 | timber | material | 0.2707 | `timber</w>` |
| 6 | muzzle | imagenet | 0.2602 | `mu zzle</w>` |
| 7 | wooden | material | 0.2552 | `wooden</w>` |
| 8 | bear | animal | 0.2545 | `bear</w>` |

The porch image's top-1 is `porch` (it is a covered porch), the snowy
cabin image is led by `snowy cabin`, `winter`, `cozy cabin` and other
cabin/snow concepts, and the dog image's top-1 is `golden retriever`
followed by `puppy` and `dog`.  This is the quality bar for the lexicon.

## Files

| file | bytes | purpose |
| --- | ---: | --- |
| `public/models/clip_vision.onnx` | 1,264,527,763 | fp16 image tower |
| `public/models/concepts.bin` | 2,758,656 | fp16 concept matrix |
| `public/models/concepts.json` | 156,833 | words, BPE pieces, categories |
| `public/models/vision-manifest.json` | 504 | browser manifest |

`public/models/manifest.json` (the SD pipeline manifest) and the SD model
files are untouched by this process.

## Browser contract

Load the model and run one fixed-shape inference:

```js
import * as ort from 'onnxruntime-web/webgpu';

const session = await ort.InferenceSession.create('models/clip_vision.onnx', {
  executionProviders: ['webgpu'],
  graphOptimizationLevel: 'all',
});

// pixels: Float16Array of length 3*224*224, NCHW, already normalized
const input = new ort.Tensor('float16', pixels, [1, 3, 224, 224]);
const out = await session.run({ pixel_values: input });
const imageEmbeds = out.image_embeds.data; // Float16Array(1024)
```

Preprocess in the browser with the same recipe: RGB, resize shorter side to
224 (bicubic, antialias if available), center crop 224, divide by 255,
subtract the mean, divide by the std, write NCHW float16.  Canvas bicubic
resampling is close but not bit-identical to torchvision's antialiased
bicubic; for image-to-concepts suggestions the resulting cosine shift is
small.  If exact parity matters, resize with an antialiased bicubic
implementation (or a small WASM/WebGL helper) instead of `drawImage`.

Normalize the 1024-d image embedding in fp32, then score every concept row:

```js
const meta = await fetch('models/concepts.json').then(r => r.json());
const buf = await fetch('models/concepts.bin').then(r => r.arrayBuffer());
const rows = new Float16Array(buf); // count * 1024
const norm = Math.hypot(...imageEmbeds); // or a loop in fp32
const scores = [];
for (let i = 0; i < meta.count; i++) {
  let dot = 0;
  for (let j = 0; j < 1024; j++) dot += imageEmbeds[j] * rows[i * 1024 + j];
  scores.push([i, dot / norm]);
}
scores.sort((a, b) => b[1] - a[1]);
const top = scores.slice(0, 8).map(([i, s]) => ({ ...meta.concepts[i], score: s }));
```

The concept rows are already unit length in fp32, but the browser should
normalize the image embedding; the row norm is ~1.0 (see above).  The app can
show `word`, `tokens`, `category` and the cosine.  If the runtime does not
provide `Float16Array`, read the buffer as `Uint16Array` and convert each
IEEE-754 half to a JS number before the dot product.

Memory: the ONNX file is ~1.26 GB and WebGPU keeps the fp16 weights on the
GPU.  The fixed `[1,3,224,224]` input allows ORT WebGPU graph capture; the
graph has no dynamic axes.  `concepts.bin` is only ~2.6 MB.

## Reproduce

```text
python scripts/prepare_vision.py
python scripts/prepare_vision.py --force   # rebuild everything
```

The script skips valid outputs, keeps the 3.9 GB checkpoint in the Hugging
Face cache, and never copies the checkpoint into `public/models`.  A full
rebuild peaks at roughly 12 GB RAM (checkpoint + fp32 model + fp16 ONNX +
onnxsim); the script refuses to start below 8 GB free unless
`--allow-low-memory` is passed.

`onnxsim` is used when installed to fold the fixed-shape shape arithmetic
(`Shape`/`Gather`/`Mod`/`Slice`) out of the exported graph.  Without it the
model is still correct but carries those extra nodes, which are less
WebGPU-friendly.  Install with `python -m pip install onnxsim` if rebuilding.

_Generated by `scripts/prepare_vision.py`; ORT 1.27.0, CPU session load 2.2s._
