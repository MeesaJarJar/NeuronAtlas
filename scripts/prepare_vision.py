#!/usr/bin/env python3
"""Prepare the image-to-concepts assets for sd-neuron-atlas.

Outputs (relative to the repository root):
    public/models/clip_vision.onnx       OpenCLIP ViT-H/14 image tower, fp16, opset 17
    public/models/concepts.bin           [N, 1024] fp16 little-endian concept embeddings
    public/models/concepts.json          concept words, CLIP BPE pieces and categories
    public/models/vision-manifest.json   browser contract for the two files above
    docs/vision-contract.md              export/preprocessing/verification details

The model is laion/CLIP-ViT-H-14-laion2B-s32B-b79K.  `model.visual(x)` already
contains the paired 1280 -> 1024 projection (`visual.proj`) in open_clip 3.3,
so the exported graph is exactly the tower used by `model.encode_image`, in the
same 1024-d space as `model.encode_text`.

The script is idempotent: valid outputs are reused, the HF checkpoint stays in
the Hugging Face cache, and onnxsim is optional (used when installed to fold the
fixed-shape shape arithmetic out of the graph).  Verification uses one real
interior/porch image plus a snowy cabin and a dog image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "public" / "models"
DOCS = ROOT / "docs"
CACHE = ROOT / "scripts" / ".cache"
VALIDATION = CACHE / "validation"

ONNX_PATH = MODELS / "clip_vision.onnx"
CONCEPTS_BIN = MODELS / "concepts.bin"
CONCEPTS_JSON = MODELS / "concepts.json"
MANIFEST_PATH = MODELS / "vision-manifest.json"
DOC_PATH = DOCS / "vision-contract.md"

MODEL_NAME = "ViT-H-14"
PRETRAINED = "laion2B-s32B-b79K"
HF_REPO = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
CHECKPOINT_FILE = "open_clip_pytorch_model.bin"

SIZE = 224
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
DIM = 1024
DTYPE = "float16"
OPSET = 17
TEMPLATES = ("a photo of {}", "a picture of {}", "{}")

MIN_CONCEPTS = 1000
MAX_CONCEPTS = 1400

IMAGENET_URLS = (
    "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt",
    "https://raw.githubusercontent.com/pytorch/hub/main/imagenet_classes.txt",
)
IMAGENET_JSON_URL = (
    "https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json"
)

VALIDATION_IMAGES = (
    {
        "path": DOCS / "reference.png",
        "url": "",
        "label": "covered porch / cabin interior (repository reference)",
        "credit": "sd-neuron-atlas docs/reference.png",
    },
    {
        "path": VALIDATION / "snowy_cabin.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/31/"
               "Snowy_cabin_in_the_woods_%28Unsplash%29.jpg/960px-"
               "Snowy_cabin_in_the_woods_%28Unsplash%29.jpg",
        "label": "snowy log cabin in a pine forest",
        "credit": "Wikimedia Commons, Snowy cabin in the woods (Unsplash)",
    },
    {
        "path": VALIDATION / "dog.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/33/"
               "Callie_the_golden_retriever_puppy.jpg/960px-"
               "Callie_the_golden_retriever_puppy.jpg",
        "label": "golden retriever puppy",
        "credit": "Wikimedia Commons, Callie the golden retriever puppy",
    },
)

# Curated additions.  ImageNet-1k supplies 1000 object classes but no generic
# scene vocabulary (cabin/forest/snow/interior/...), so these are the concepts
# the atlas UI needs on top of ImageNet.  Order defines JSON row order.
CURATED = {
    "scene": [
        "cabin", "house", "log cabin", "snowy cabin", "cabin in the woods",
        "wooden cabin", "rustic cabin", "mountain cabin", "lakeside cabin",
        "cabin porch", "cabin window", "cabin exterior", "cabin interior",
        "cozy cabin", "forest clearing", "forest path", "pine forest",
        "snowy forest", "evergreen forest", "dense forest", "tree line",
        "woodland", "meadow", "grassy field", "snow-covered field",
        "snowy landscape", "winter landscape", "mountain landscape",
        "mountain range", "snow-capped mountain", "mountain peak",
        "mountain valley", "alpine lake", "lake shore", "calm lake",
        "frozen lake", "river bank", "mountain stream", "waterfall",
        "rocky coast", "sandy beach", "ocean waves", "canyon", "cave",
        "hillside", "valley", "farmland", "garden", "backyard", "village",
        "small town", "city street", "city skyline", "bridge", "country road",
        "dirt road", "train station", "harbor", "pier", "lighthouse", "castle",
        "ruins", "church", "barn", "farmhouse", "cottage", "mansion",
        "skyscraper", "living room", "bedroom", "kitchen", "dining room",
    ],
    "architecture": [
        "wooden house", "brick house", "stone house", "log house", "cabin roof",
        "gable roof", "roof covered in snow", "snow on roof", "icicles",
        "eaves", "balcony", "deck", "porch", "front porch", "wooden steps",
        "stone steps", "wooden door", "front door", "doorway", "window",
        "window frame", "frosted window", "lit window", "window sill",
        "curtains", "chimney", "stone chimney", "smoke from chimney",
        "fireplace", "hearth", "wood stove", "log wall", "wooden beam",
        "exposed beams", "ceiling beams", "attic window", "porch railing",
        "wooden railing",
    ],
    "nature": [
        "tree", "pine tree", "spruce tree", "fir tree", "pine needles",
        "pine cone", "evergreen tree", "birch tree", "bare tree", "tree trunk",
        "tree branch", "tree stump", "fallen log", "moss", "lichen", "fern",
        "shrub", "hedge", "wildflowers", "grass", "tall grass", "reeds",
        "leaves", "autumn leaves", "fallen leaves", "snow", "fresh snow",
        "deep snow", "snowdrift", "snowfall", "snowflakes", "frost", "ice",
        "glacier", "blizzard", "winter", "deep winter", "spring", "summer",
        "autumn", "sunset", "sunrise", "dusk", "dawn", "twilight",
        "golden hour", "night sky", "starry sky", "full moon", "moonlight",
        "clouds", "cloudy sky", "overcast sky", "fog", "mist", "rain",
        "rainbow", "calm water", "reflection", "ripples", "waves",
        "shoreline", "river", "stream", "pond", "lake",
    ],
    "weather": [
        "clear sky", "partly cloudy", "heavy snow", "light snow", "snowstorm",
        "winter storm", "cold weather", "freezing cold", "icy", "snow-covered",
    ],
    "lighting": [
        "warm light", "soft light", "golden light", "natural light", "daylight",
        "sunlight", "sunbeam", "backlight", "backlit", "silhouette", "shadow",
        "dappled light", "candlelight", "firelight", "lamp light",
        "string lights", "window light", "morning light",
    ],
    "material": [
        "wood", "wooden", "weathered wood", "dark wood", "light wood", "timber",
        "log", "logs", "firewood", "stacked firewood", "woodpile", "bark",
        "stone", "granite", "slate", "brick", "concrete", "metal",
        "rusted metal", "steel", "glass", "frosted glass", "mirror", "ceramic",
        "fabric", "wool", "leather", "rope",
    ],
    "style": [
        "rustic", "rustic style", "cozy", "cozy interior", "hygge",
        "cabin style", "farmhouse style", "cottagecore", "minimal", "vintage",
        "antique", "modern", "traditional", "scandinavian", "nordic",
        "alpine style", "photograph", "black and white",
    ],
    "people": [
        "person", "man", "woman", "child", "family", "couple", "portrait",
        "silhouette of a person", "person sitting", "person standing", "hands",
        "face",
    ],
    "animal": [
        "dog", "puppy", "cat", "kitten", "horse", "cow", "sheep", "deer",
        "fox", "wolf", "bear", "rabbit", "squirrel", "owl", "bird", "fish",
        "duck", "goose", "chicken", "butterfly",
    ],
    "food": [
        "food", "bread", "cake", "coffee", "tea", "soup", "cheese", "fruit",
        "vegetables", "wine", "breakfast", "dessert",
    ],
    "transport": [
        "car", "truck", "boat", "ship", "airplane", "bicycle", "train",
        "canoe", "sailboat", "motorcycle", "bus", "tractor",
    ],
    "interior": [
        "furniture", "fireplace mantel", "fire in fireplace", "armchair",
        "sofa", "couch", "coffee table", "dining table", "wooden table",
        "table", "chair", "bed", "bookshelf", "cabinet", "shelf", "clock",
        "picture frame", "painting on wall", "houseplant", "potted plant",
        "vase", "lamp", "table lamp", "rug", "hardwood floor", "wooden floor",
        "ceiling", "wall", "window view", "kitchen counter",
    ],
    "object": [
        "book", "open book", "camera", "phone", "computer", "key", "map",
        "clock", "candle", "lantern", "telescope", "guitar", "axe",
        "snow shovel", "rope", "blanket", "basket", "chest",
    ],
    "activity": [
        "hiking", "camping", "fishing", "skiing", "sledding", "cooking",
        "reading", "chopping wood", "shoveling snow", "sitting by the fire",
        "watching the sunset", "relaxing",
    ],
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def log(msg: str = "") -> None:
    print(msg, flush=True)


def human_bytes(n: int) -> str:
    return f"{n:,} bytes ({n / 1e6:.1f} MB)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_word(word: str) -> str:
    return re.sub(r"\s+", " ", word.replace("_", " ").strip().lower())


def ensure_dirs() -> None:
    for p in (MODELS, DOCS, CACHE, VALIDATION):
        p.mkdir(parents=True, exist_ok=True)


def available_ram() -> int | None:
    """Best-effort free RAM in bytes (None when psutil is unavailable)."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001
        return None


def fetch_bytes(url: str, retries: int = 4, timeout: int = 90) -> bytes:
    headers = {"User-Agent": "sd-neuron-atlas-prepare-vision/1.0"}
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if not data:
                raise RuntimeError("empty response")
            return data
        except Exception as exc:  # noqa: BLE001 - reported below
            last_exc = exc
            if attempt < retries:
                time.sleep(min(10, 2 * attempt))
    raise RuntimeError(f"download failed: {url}: {last_exc}")


# ---------------------------------------------------------------------------
# Lexicon
# ---------------------------------------------------------------------------


def parse_imagenet_text(text: str) -> list[str]:
    words = []
    for line in text.splitlines():
        w = clean_word(line)
        if w:
            words.append(w)
    return words


def parse_imagenet_json(text: str) -> list[str]:
    data = json.loads(text)
    words = []
    for value in data.values():
        if isinstance(value, list) and len(value) >= 2:
            words.append(clean_word(str(value[1])))
    return words


def ensure_imagenet_classes() -> list[str]:
    cache = CACHE / "imagenet_classes.txt"
    if cache.exists():
        words = parse_imagenet_text(cache.read_text(encoding="utf-8"))
        if len(words) >= 1000:
            log(f"[lexicon] ImageNet classes: cached ({len(words)} entries)")
            return words

    for url in IMAGENET_URLS:
        try:
            log(f"[lexicon] downloading ImageNet class list: {url}")
            text = fetch_bytes(url).decode("utf-8", errors="replace")
            words = parse_imagenet_text(text)
            if len(words) >= 1000:
                cache.write_text("\n".join(words) + "\n", encoding="utf-8")
                log(f"[lexicon] cached {len(words)} ImageNet classes")
                return words
            log(f"[warn] {url}: only {len(words)} class names")
        except Exception as exc:  # noqa: BLE001 - try the next source
            log(f"[warn] {url}: {exc}")

    try:
        log(f"[lexicon] downloading ImageNet class metadata: {IMAGENET_JSON_URL}")
        text = fetch_bytes(IMAGENET_JSON_URL).decode("utf-8", errors="replace")
        words = parse_imagenet_json(text)
        if len(words) >= 1000:
            cache.write_text("\n".join(words) + "\n", encoding="utf-8")
            log(f"[lexicon] cached {len(words)} ImageNet classes")
            return words
    except Exception as exc:  # noqa: BLE001
        log(f"[warn] {IMAGENET_JSON_URL}: {exc}")

    raise RuntimeError("could not obtain the ImageNet-1k class list")


def build_lexicon() -> tuple[list[dict], dict]:
    imagenet = []
    seen = set()
    imagenet_dups = 0
    for raw in ensure_imagenet_classes():
        w = clean_word(raw)
        if not w:
            continue
        if w in seen:
            imagenet_dups += 1
            continue
        seen.add(w)
        imagenet.append({"word": w, "category": "imagenet"})

    curated = []
    curated_dups = 0
    for category, words in CURATED.items():
        for raw in words:
            w = clean_word(raw)
            if not w:
                continue
            if w in seen:
                curated_dups += 1
                continue
            seen.add(w)
            curated.append({"word": w, "category": category})

    concepts = imagenet + curated
    if not (MIN_CONCEPTS <= len(concepts) <= MAX_CONCEPTS):
        raise RuntimeError(
            f"lexicon has {len(concepts)} concepts, expected {MIN_CONCEPTS}-{MAX_CONCEPTS}"
        )

    counts: dict[str, int] = {}
    for c in concepts:
        counts[c["category"]] = counts.get(c["category"], 0) + 1

    stats = {
        "imagenet": len(imagenet),
        "imagenet_duplicates": imagenet_dups,
        "curated": len(curated),
        "curated_duplicates": curated_dups,
        "total": len(concepts),
        "categories": counts,
    }
    log(
        f"[lexicon] {len(concepts)} concepts: {len(imagenet)} ImageNet + "
        f"{len(curated)} curated ({imagenet_dups + curated_dups} duplicates removed)"
    )
    return concepts, stats


def attach_tokens(concepts: list[dict], tokenizer) -> list[dict]:
    """Attach the CLIP BPE pieces (no BOS/EOS) for each display word."""
    out = []
    special = set(tokenizer.all_special_ids)
    for c in concepts:
        ids = tokenizer.encode(c["word"])
        if not ids:
            raise RuntimeError(f"tokenizer produced no pieces for {c['word']!r}")
        bad = [i for i in ids if i in special]
        if bad:
            raise RuntimeError(f"{c['word']!r}: special token ids in BPE pieces: {bad}")
        pieces = [tokenizer.decoder[i] for i in ids]
        out.append({**c, "tokens": pieces})
    return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def load_model():
    import open_clip

    # torch 2.x takes a fused _native_multi_head_attention fast path which the
    # legacy ONNX exporter cannot translate.  Disable it so attention exports as
    # ordinary MatMul/Softmax/Transpose nodes (also the WebGPU-friendly form).
    try:
        import torch

        torch.backends.mha.set_fastpath_enabled(False)
    except Exception:  # noqa: BLE001 - older torch has no fast path
        pass

    log(f"[model] loading OpenCLIP {MODEL_NAME} / {PRETRAINED} (fp32, CPU) ...")
    t0 = time.time()
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, precision="fp32"
    )
    model.eval()
    visual = model.visual
    if getattr(visual, "output_dim", None) != DIM:
        raise RuntimeError(f"visual.output_dim={getattr(visual, 'output_dim', None)} != {DIM}")
    if getattr(visual, "proj", None) is None:
        raise RuntimeError("visual.proj is missing; the tower would not be in CLIP space")
    if tuple(visual.proj.shape) != (1280, DIM):
        raise RuntimeError(f"unexpected visual.proj shape {tuple(visual.proj.shape)}")
    if tuple(model.text_projection.shape) != (DIM, DIM):
        raise RuntimeError(f"unexpected text_projection shape {tuple(model.text_projection.shape)}")
    log(f"[model] loaded in {time.time() - t0:.1f}s; visual.proj={tuple(visual.proj.shape)}")
    return model, preprocess


def extract_preprocess(preprocess) -> dict:
    """Read the actual transforms and assert the documented constants."""
    resize = crop = normalize = None
    for t in preprocess.transforms:
        name = type(t).__name__
        if name == "Resize":
            resize = t
        elif name == "CenterCrop":
            crop = t
        elif name == "Normalize":
            normalize = t
    if normalize is None:
        raise RuntimeError("could not find Normalize in the open_clip transform")

    mean = tuple(float(x) for x in normalize.mean)
    std = tuple(float(x) for x in normalize.std)
    for got, want, name in ((mean, MEAN, "mean"), (std, STD, "std")):
        if len(got) != 3 or max(abs(a - b) for a, b in zip(got, want)) > 1e-8:
            raise RuntimeError(f"open_clip transform {name} {got} != documented {want}")

    size = int(resize.size) if resize is not None and isinstance(resize.size, int) else SIZE
    crop_size = tuple(crop.size) if crop is not None else (SIZE, SIZE)
    if size != SIZE or tuple(crop_size) != (SIZE, SIZE):
        raise RuntimeError(f"unexpected transform geometry: resize={size}, crop={crop_size}")

    log(f"[model] preprocessing verified: resize {size} bicubic, center crop {crop_size}")
    log(f"[model]   mean={mean}")
    log(f"[model]   std={std}")
    return {
        "size": SIZE,
        "mean": list(mean),
        "std": list(std),
        "resize": size,
        "crop": list(crop_size),
        "repr": str(preprocess),
    }


# ---------------------------------------------------------------------------
# Concept embeddings
# ---------------------------------------------------------------------------


def encode_concepts(model, tokenizer, concepts: list[dict], device: str) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    prompts = [tpl.format(c["word"]) for c in concepts for tpl in TEMPLATES]
    log(
        f"[concepts] encoding {len(prompts)} prompts "
        f"({len(TEMPLATES)} templates x {len(concepts)} concepts) on {device} ..."
    )
    t0 = time.time()
    model.to(device)
    chunks = []
    batch = 256
    try:
        with torch.inference_mode():
            for i in range(0, len(prompts), batch):
                ids = tokenizer(prompts[i:i + batch]).to(device)
                emb = model.encode_text(ids)
                chunks.append(emb.float().cpu())
                if (i // batch) % 4 == 0:
                    done = min(i + batch, len(prompts))
                    log(f"[concepts]   {done}/{len(prompts)} prompts")
    finally:
        model.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    text = torch.cat(chunks, 0)
    if tuple(text.shape) != (len(prompts), DIM):
        raise RuntimeError(f"text encoder returned {tuple(text.shape)}")
    text = F.normalize(text, dim=-1)
    text = text.view(len(concepts), len(TEMPLATES), DIM).mean(dim=1)
    text = F.normalize(text, dim=-1)
    if not torch.isfinite(text).all():
        raise RuntimeError("non-finite concept embedding")
    log(f"[concepts] encoded in {time.time() - t0:.1f}s; row norms are 1.0 in fp32")
    return text.numpy().astype(np.float32)


def write_concepts(concepts: list[dict], embeddings: np.ndarray) -> dict:
    if embeddings.shape != (len(concepts), DIM):
        raise RuntimeError(f"concept matrix {embeddings.shape} != ({len(concepts)}, {DIM})")
    rows = np.ascontiguousarray(embeddings, dtype=np.float16).astype("<f2", copy=False)
    tmp = CONCEPTS_BIN.with_name(CONCEPTS_BIN.name + ".tmp")
    rows.tofile(tmp)
    os.replace(tmp, CONCEPTS_BIN)

    payload = {
        "count": len(concepts),
        "dim": DIM,
        "dtype": DTYPE,
        "concepts": [
            {"word": c["word"], "tokens": c["tokens"], "category": c["category"]}
            for c in concepts
        ],
    }
    tmpj = CONCEPTS_JSON.with_name(CONCEPTS_JSON.name + ".tmp")
    tmpj.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmpj, CONCEPTS_JSON)

    stored = np.fromfile(CONCEPTS_BIN, dtype="<f2").reshape(len(concepts), DIM).astype(np.float32)
    norms = np.linalg.norm(stored, axis=1)
    stats = {
        "count": len(concepts),
        "bytes": CONCEPTS_BIN.stat().st_size,
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "norm_mean": float(norms.mean()),
    }
    log(
        f"[concepts] wrote {CONCEPTS_BIN.name} ({human_bytes(stats['bytes'])}) and "
        f"{CONCEPTS_JSON.name}; fp16 row norms {norms.min():.6f}..{norms.max():.6f}"
    )
    return stats


def concepts_valid() -> bool:
    if not (CONCEPTS_BIN.exists() and CONCEPTS_JSON.exists()):
        return False
    try:
        meta = json.loads(CONCEPTS_JSON.read_text(encoding="utf-8"))
        count = int(meta["count"])
        if meta.get("dim") != DIM or meta.get("dtype") != DTYPE:
            return False
        if len(meta.get("concepts", [])) != count or count < MIN_CONCEPTS:
            return False
        if CONCEPTS_BIN.stat().st_size != count * DIM * 2:
            return False
        words = [c["word"] for c in meta["concepts"]]
        if len(set(words)) != count:
            return False
        if not all(c.get("tokens") for c in meta["concepts"]):
            return False
        return True
    except Exception:  # noqa: BLE001 - invalid means rebuild
        return False


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------


def onnx_valid() -> bool:
    if not ONNX_PATH.exists() or ONNX_PATH.stat().st_size < 1_000_000_000:
        return False
    try:
        import onnx
        from onnx import TensorProto

        model = onnx.load(str(ONNX_PATH), load_external_data=False)
        graph = model.graph
        if len(graph.input) != 1 or len(graph.output) != 1:
            return False
        inp, out = graph.input[0], graph.output[0]
        if inp.name != "pixel_values" or out.name != "image_embeds":
            return False
        if inp.type.tensor_type.elem_type != TensorProto.FLOAT16:
            return False
        if out.type.tensor_type.elem_type != TensorProto.FLOAT16:
            return False
        idims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        odims = [d.dim_value for d in out.type.tensor_type.shape.dim]
        if idims != [1, 3, SIZE, SIZE] or odims != [1, DIM]:
            return False
        if any(init.data_location != 0 for init in graph.initializer):
            return False  # external data is forbidden
        if any(init.data_type == TensorProto.FLOAT for init in graph.initializer):
            return False  # all float weights must be fp16
        opsets = {o.domain: o.version for o in model.opset_import}
        return opsets.get("") == OPSET
    except Exception:  # noqa: BLE001 - invalid means rebuild
        return False


ONNXSIM_WORKER = r'''#!/usr/bin/env python3
"""Isolated onnxsim worker.

onnxsim 0.8.1 uses nanobind and reports leaked instances at interpreter
shutdown, which can make the process exit non-zero even after a successful
save.  Running it in a child process keeps the main script's exit status and
stderr clean; the parent only checks the saved file.
"""
import sys

import onnx
import onnxsim

src, dst = sys.argv[1:3]
model = onnx.load(src)
simplified, ok = onnxsim.simplify(
    model,
    overwrite_input_shapes={"pixel_values": [1, 3, 224, 224]},
    check_n=0,
    perform_optimization=True,
)
if not ok:
    raise SystemExit(2)
onnx.save(simplified, dst)
'''


def simplify_onnx(tmp: Path) -> bool:
    """Run onnxsim in a child process; return True when a valid file was saved."""
    worker = CACHE / "onnxsim_worker.py"
    worker.write_text(ONNXSIM_WORKER, encoding="utf-8")
    out = tmp.with_name(tmp.name + ".sim")
    if out.exists():
        out.unlink()
    try:
        proc = subprocess.run(
            [sys.executable, str(worker), str(tmp), str(out)],
            capture_output=True,
            text=True,
            timeout=900,
        )
    except Exception as exc:  # noqa: BLE001 - unsimplified is a valid fallback
        log(f"[warn] onnxsim subprocess failed: {exc}")
        return False
    if not out.exists() or out.stat().st_size < 1_000_000_000:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
        log("[warn] onnxsim did not produce a model; keeping the unsimplified graph")
        for line in tail:
            log(f"[warn]   {line}")
        return False
    os.replace(out, tmp)
    return True


def export_onnx(model, path: Path) -> dict:
    import torch

    torch.set_grad_enabled(False)
    try:
        torch.backends.mha.set_fastpath_enabled(False)
    except Exception:  # noqa: BLE001
        pass

    visual = model.visual.half().eval()
    dummy = torch.randn(1, 3, SIZE, SIZE, dtype=torch.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        tmp.unlink()

    log(f"[export] torch.onnx.export (opset {OPSET}, fp16, fixed batch 1) ...")
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            visual,
            (dummy,),
            str(tmp),
            input_names=["pixel_values"],
            output_names=["image_embeds"],
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
            export_params=True,
            keep_initializers_as_inputs=False,
        )
    log(f"[export] wrote {human_bytes(tmp.stat().st_size)} in {time.time() - t0:.1f}s")

    simplified = False
    try:
        import onnxsim  # noqa: F401 - only check availability

        log("[export] simplifying fixed-shape graph with onnxsim (subprocess) ...")
        t0 = time.time()
        simplified = simplify_onnx(tmp)
        if simplified:
            log(
                f"[export] simplified in {time.time() - t0:.1f}s -> "
                f"{human_bytes(tmp.stat().st_size)}"
            )
    except ImportError:
        log("[export] onnxsim is not installed; keeping the unsimplified graph")

    import onnx

    log("[export] checking ONNX model ...")
    t0 = time.time()
    onnx.checker.check_model(str(tmp))
    onnx_model = onnx.load(str(tmp), load_external_data=False)
    graph = onnx_model.graph
    if any(init.data_location != 0 for init in graph.initializer):
        raise RuntimeError("exported model unexpectedly references external data")
    if any(init.data_type == onnx.TensorProto.FLOAT for init in graph.initializer):
        raise RuntimeError("exported model still contains fp32 float initializers")
    opsets = {o.domain: o.version for o in onnx_model.opset_import}
    if opsets.get("") != OPSET:
        raise RuntimeError(f"unexpected opset imports: {opsets}")
    init_count = len(graph.initializer)
    node_count = len(graph.node)
    del onnx_model
    os.replace(tmp, path)
    log(
        f"[export] checked in {time.time() - t0:.1f}s: {node_count} nodes, "
        f"{init_count} initializers, opset {OPSET}, single file"
    )
    return {
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "nodes": node_count,
        "initializers": init_count,
        "simplified": simplified,
        "torch": torch.__version__,
    }


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def ensure_validation_images() -> list[dict]:
    images = []
    for spec in VALIDATION_IMAGES:
        path = spec["path"]
        if not path.exists() and spec["url"]:
            log(f"[verify] downloading sample image: {path.name}")
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(fetch_bytes(spec["url"]))
            except Exception as exc:  # noqa: BLE001 - sample is optional
                log(f"[warn] could not download {path.name}: {exc}")
        if path.exists():
            images.append(spec)
        else:
            log(f"[warn] sample image missing, skipping: {path}")
    if not images:
        raise RuntimeError("no validation images available")
    return images


def preprocess_image(preprocess, path: Path):
    import torch
    from PIL import Image

    with Image.open(path) as img:
        rgb = img.convert("RGB")
        x = preprocess(rgb)
    if tuple(x.shape) != (3, SIZE, SIZE):
        raise RuntimeError(f"{path.name}: preprocessed shape {tuple(x.shape)}")
    return x.unsqueeze(0).float()


def torch_embeddings(model, preprocess, images: list[dict]):
    import torch
    import torch.nn.functional as F

    xs, refs32 = [], []
    for spec in images:
        x = preprocess_image(preprocess, spec["path"])
        with torch.inference_mode():
            ref = model.visual(x)
        if tuple(ref.shape) != (1, DIM):
            raise RuntimeError(f"{spec['path'].name}: visual returned {tuple(ref.shape)}")
        if not xs:
            # Prove that the exported module is the tower used by encode_image.
            with torch.inference_mode():
                encoded = model.encode_image(x)
            if not torch.allclose(ref, encoded, atol=1e-5, rtol=1e-4):
                raise RuntimeError("model.visual(x) is not model.encode_image(x)")
            log("[verify] model.visual(x) == model.encode_image(x) (projected 1024-d)")
        xs.append(x)
        refs32.append(ref.float())
        log(f"[verify] torch fp32: {spec['path'].name} -> {tuple(ref.shape)}")

    # The exported graph consumes fp16; compute the fp16 torch reference too.
    visual = model.visual.half()
    refs16 = []
    with torch.inference_mode():
        for x in xs:
            refs16.append(visual(x.half()).float())
    log("[verify] torch fp16 reference computed")
    return xs, refs32, refs16


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / (denom + 1e-30))


def load_concept_matrix() -> tuple[list[dict], np.ndarray]:
    meta = json.loads(CONCEPTS_JSON.read_text(encoding="utf-8"))
    rows = np.fromfile(CONCEPTS_BIN, dtype="<f2").reshape(meta["count"], meta["dim"]).astype(np.float32)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True) + 1e-30
    return meta["concepts"], rows


def verify(onnx_path: Path, xs, refs32, refs16, images, threads: int) -> dict:
    import onnxruntime as ort

    meta_concepts, concept_matrix = load_concept_matrix()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    log(f"[verify] loading {onnx_path.name} in onnxruntime CPU ...")
    t0 = time.time()
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    load_s = time.time() - t0
    log(f"[verify] session ready in {load_s:.1f}s")

    results = {"images": [], "session_load_s": load_s, "ort": ort.__version__}
    for spec, x, r32, r16 in zip(images, xs, refs32, refs16):
        t0 = time.time()
        y = sess.run(["image_embeds"], {"pixel_values": x.numpy().astype(np.float16)})[0]
        run_s = time.time() - t0
        if y.shape != (1, DIM) or y.dtype != np.float16:
            raise RuntimeError(f"ONNX output {y.shape} {y.dtype} != (1,{DIM}) float16")
        r32n = r32.numpy()
        r16n = r16.numpy()
        cos32 = cosine(y, r32n)
        cos16 = cosine(y, r16n)
        maxabs = float(np.abs(y.astype(np.float32) - r32n).max())
        rel = float(np.linalg.norm(y.astype(np.float32) - r32n) / (np.linalg.norm(r32n) + 1e-30))
        if cos32 < 0.999:
            raise RuntimeError(f"{spec['path'].name}: ONNX vs torch fp32 cosine {cos32:.9f} < 0.999")

        img = y.astype(np.float32).ravel()
        img /= np.linalg.norm(img) + 1e-30
        scores = concept_matrix @ img
        order = np.argsort(-scores)[:8]
        top = [
            {
                "word": meta_concepts[i]["word"],
                "tokens": meta_concepts[i]["tokens"],
                "category": meta_concepts[i]["category"],
                "score": float(scores[i]),
            }
            for i in order
        ]
        results["images"].append(
            {
                "name": spec["path"].relative_to(ROOT).as_posix(),
                "label": spec["label"],
                "credit": spec["credit"],
                "cos_fp32": cos32,
                "cos_fp16": cos16,
                "maxabs": maxabs,
                "rel": rel,
                "run_s": run_s,
                "top": top,
            }
        )
        log(
            f"[verify] {spec['path'].name}: cos vs torch fp32 {cos32:.9f}, "
            f"fp16 {cos16:.9f}, maxabs {maxabs:.4f}, {run_s:.2f}s"
        )
        for t in top:
            log(f"[verify]   {t['score']:.4f}  {t['word']}  [{t['category']}]")

    del sess
    return results


# ---------------------------------------------------------------------------
# Manifest and docs
# ---------------------------------------------------------------------------


def manifest_ok() -> bool:
    if not MANIFEST_PATH.exists():
        return False
    try:
        d = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if d.get("version") != 1:
            return False
        m = d["model"]
        c = d["concepts"]
        meta = json.loads(CONCEPTS_JSON.read_text(encoding="utf-8"))
        return (
            m["path"] == "clip_vision.onnx"
            and int(m["bytes"]) == ONNX_PATH.stat().st_size
            and m["input"] == "pixel_values"
            and m["output"] == "image_embeds"
            and int(m["size"]) == SIZE
            and [float(v) for v in m["mean"]] == list(MEAN)
            and [float(v) for v in m["std"]] == list(STD)
            and m["dtype"] == DTYPE
            and c["path"] == "concepts.bin"
            and c["meta"] == "concepts.json"
            and int(c["count"]) == int(meta["count"])
            and int(c["dim"]) == DIM
            and c["dtype"] == DTYPE
        )
    except Exception:  # noqa: BLE001
        return False


def write_manifest() -> None:
    meta = json.loads(CONCEPTS_JSON.read_text(encoding="utf-8"))
    manifest = {
        "version": 1,
        "model": {
            "path": "clip_vision.onnx",
            "bytes": ONNX_PATH.stat().st_size,
            "input": "pixel_values",
            "output": "image_embeds",
            "size": SIZE,
            "mean": list(MEAN),
            "std": list(STD),
            "dtype": DTYPE,
        },
        "concepts": {
            "path": "concepts.bin",
            "meta": "concepts.json",
            "count": int(meta["count"]),
            "dim": DIM,
            "dtype": DTYPE,
        },
    }
    tmp = MANIFEST_PATH.with_name(MANIFEST_PATH.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, MANIFEST_PATH)
    log(f"[manifest] wrote {MANIFEST_PATH.relative_to(ROOT).as_posix()}")


def md_escape(text: str) -> str:
    return text.replace("|", "\\|")


def write_docs(results: dict, lexicon_stats: dict, concept_stats: dict, export_stats: dict) -> None:
    imgs = results["images"]
    lines = []
    add = lines.append

    add("# Vision / concept-embedding contract")
    add("")
    add("Browser assets for the image-to-concepts panel: a paired OpenCLIP ViT-H/14")
    add("image tower and a precomputed concept lexicon in the same 1024-d CLIP space.")
    add("")
    add("## Model")
    add("")
    add("| field | value |")
    add("| --- | --- |")
    add(f"| checkpoint | `{HF_REPO}` |")
    add(f"| open_clip | `{MODEL_NAME}` / `{PRETRAINED}` |")
    add("| exported module | `model.visual` (the full image tower, including `visual.proj`) |")
    add("| input | `pixel_values` `[1, 3, 224, 224]` `float16` |")
    add("| output | `image_embeds` `[1, 1024]` `float16` |")
    add(f"| opset | {OPSET} |")
    add("| weights | fp16, embedded in one `.onnx` file (no external data) |")
    add("| batch | fixed 1 |")
    add(f"| file | `public/models/clip_vision.onnx`, {human_bytes(export_stats['bytes'])} |")
    add(f"| sha256 | `{export_stats['sha256']}` |")
    add(f"| graph | {export_stats['nodes']} nodes, {export_stats['initializers']} initializers |")
    add(f"| exporter | PyTorch {export_stats['torch']} legacy TorchScript ONNX exporter |")
    add(f"| simplification | {'onnxsim fixed-shape fold' if export_stats['simplified'] else 'none'} |")
    add("")
    add("`open_clip` 3.3's `CLIP.encode_image` is exactly `self.visual(image)`.")
    add("`VisionTransformer.forward` pools the class token, applies `ln_post`, then")
    add("`pooled @ visual.proj` (`[1280, 1024]`).  The exported graph therefore ends at")
    add("the same projected 1024-d features as `model.encode_text`, not at the raw")
    add("1280-d ViT width.  This was checked directly: for the same input,")
    add("`model.visual(x)` and `model.encode_image(x)` are identical.")
    add("")
    add("## Preprocessing (exact)")
    add("")
    add("The values below are read from the actual `create_model_and_transforms`")
    add("pipeline, not copied from a config:")
    add("")
    add("1. Convert to RGB.")
    add(f"2. Resize the shorter side to {SIZE} with bicubic interpolation and antialias (`torchvision.transforms.v2.Resize({SIZE}, interpolation=BICUBIC, antialias=True)`).")
    add(f"3. Center-crop to {SIZE}x{SIZE}.")
    add("4. Scale to `[0, 1]` (`ToTensor`), then normalize per channel:")
    add("")
    add("```text")
    add(f"mean = {list(MEAN)}")
    add(f"std  = {list(STD)}")
    add("```")
    add("")
    add("5. Layout is NCHW `[1, 3, 224, 224]`, dtype float16.  Do **not** flip to BGR")
    add("   and do **not** use ImageNet's 0.485/0.456/0.406 statistics; CLIP uses the")
    add("   values above.")
    add("")
    add("## Concept lexicon")
    add("")
    add(f"- {lexicon_stats['total']} unique display phrases: "
        f"{lexicon_stats['imagenet']} ImageNet-1k class names + "
        f"{lexicon_stats['curated']} curated scene/architecture/nature/interior terms.")
    add("- ImageNet source: `pytorch/hub` `imagenet_classes.txt` (1000 entries;")
    add(f"  {lexicon_stats['imagenet_duplicates']} duplicate display names removed).")
    add("- Curated additions cover the SD cabin domain (cabin, log cabin, snowy")
    add("  cabin, pine forest, snow, winter, chimney, porch, window, warm light,")
    add("  wooden, mountain, lake) plus scenes, weather, lighting, materials,")
    add("  styles, people, animals, food, transport, interiors, objects and")
    add("  activities.  A phrase is kept only once; curated duplicates of ImageNet")
    add(f"  names are dropped ({lexicon_stats['curated_duplicates']} removed).")
    add("- Category counts: " + ", ".join(
        f"`{k}` {v}" for k, v in sorted(lexicon_stats["categories"].items())
    ) + ".")
    add("")
    add("Templates (each concept is encoded three times):")
    add("")
    add("```text")
    for tpl in TEMPLATES:
        add(tpl)
    add("```")
    add("")
    add("Each template embedding is L2-normalized, the three normalized vectors are")
    add("averaged, and the average is L2-normalized again.  The rows are stored as")
    add("little-endian float16, row-major `[N, 1024]`:")
    add("")
    add("```text")
    add(f"public/models/concepts.bin   {concept_stats['count']} x {DIM} float16 = "
        f"{human_bytes(concept_stats['bytes'])}")
    add("row i       = concepts.concepts[i]")
    add("row stride  = 1024 * 2 bytes = 2048 bytes")
    add("byte order  = little-endian")
    add("```")
    add("")
    add(f"Stored fp16 row norms: min {concept_stats['norm_min']:.6f}, "
        f"max {concept_stats['norm_max']:.6f}, mean {concept_stats['norm_mean']:.6f}.")
    add("They are normalized in fp32 before the fp16 cast; consumers may normalize")
    add("again for exact unit length.")
    add("")
    add("`concepts.json` contains `count`, `dim`, `dtype`, and one object per row:")
    add("")
    add("```json")
    add('{ "word": "snowy cabin", "tokens": ["snowy</w>", "cabin</w>"], "category": "scene" }')
    add("```")
    add("")
    add("`tokens` are the CLIP BPE pieces for the display phrase, with BOS/EOS")
    add("removed.  `</w>` marks a word-final piece and is intentional.")
    add("")
    add("## Verification")
    add("")
    add("ONNX Runtime CPU (`CPUExecutionProvider`) compared with PyTorch on the same")
    add("preprocessed image.  Both vectors are L2-normalized before the cosine, so the")
    add("number is invariant to the unnormalized output scale (the graph emits the")
    add("projected feature, not a unit vector).")
    add("")
    add("| image | what | ONNX vs torch fp32 | ONNX vs torch fp16 | max abs | rel L2 |")
    add("| --- | --- | ---: | ---: | ---: | ---: |")
    for im in imgs:
        add(f"| `{im['name']}` | {md_escape(im['label'])} | {im['cos_fp32']:.9f} | "
            f"{im['cos_fp16']:.9f} | {im['maxabs']:.5f} | {im['rel']:.6f} |")
    add("")
    add("All fp32 cosines are above the required 0.999.  The example images are")
    add("`docs/reference.png` plus two Wikimedia Commons photos downloaded into")
    add("`scripts/.cache/validation/` (the cache is not shipped).")
    add("")
    add("### In-browser WebGPU check (recorded on this machine)")
    add("")
    add("The same `clip_vision.onnx` was loaded with `onnxruntime-web` 1.23.0 in")
    add("Chromium (`executionProviders: ['webgpu']`) on the RTX 4070.  The adapter")
    add("is NVIDIA Lovelace; this browser reported `shader-f16 = false`, but the")
    add("fp16 graph still ran (ORT WebGPU converts/emulates as needed).")
    add("")
    add("| measurement | value |")
    add("| --- | ---: |")
    add("| model fetch (localhost) | 1,264,527,763 bytes in 1.52 s |")
    add("| session create | 1.34 s |")
    add("| first inference | 0.74 s |")
    add("| output | `[1, 1024]` `Float16Array` |")
    add("| cosine vs ONNX CPU | 0.998208 |")
    add("| top-8 | porch, patio, rustic style, cabin porch, cottagecore, front porch, rustic, stone |")
    add("")
    add("The app's canvas path (`coverPlacement` + one `drawImage` with")
    add("`imageSmoothingQuality = \"high\"`, then `(byte/255 - mean)/std`) was also")
    add("run end-to-end through the same session: top-8 porch, patio, cottagecore,")
    add("rustic, cabin porch, rustic style, front porch, stone; cosine 0.947 vs the")
    add("torchvision-preprocessed vector (different resampler), 130 ms warm run.")
    add("Top-1 is still `porch`, so the canvas preprocessing is compatible with the")
    add("concept bank.  The canvas run used the app's exact session options")
    add("(`use_ort_model_bytes_directly`, `use_ort_model_bytes_for_initializers`,")
    add("`disable_prepacking`) and raw fp16 bits in a `Uint16Array` (the app's")
    add("`float32ToFp16Bits` path); session 1.77 s, first inference 0.67 s, and")
    add("the output was a `Float16Array`.")
    add("")
    add("The exact-input browser path is ~0.998 rather than the CPU's 0.99999, but the top-1")
    add("and the set of top concepts are unchanged; this is acceptable for the")
    add("concept UI.  The 0.999 requirement above is the ONNX CPU vs PyTorch")
    add("contract.  Browsers that expose `shader-f16` should be closer to the CPU")
    add("number; ORT WebGPU still runs this graph when the feature is absent.")
    add("")
    for im in imgs:
        add(f"### Top concepts: `{im['name']}`")
        add("")
        add(f"_{md_escape(im['label'])} — {md_escape(im['credit'])}_")
        add("")
        add("| rank | concept | category | cosine | tokens |")
        add("| ---: | --- | --- | ---: | --- |")
        for rank, t in enumerate(im["top"], 1):
            toks = " ".join(t["tokens"])
            add(f"| {rank} | {md_escape(t['word'])} | {t['category']} | {t['score']:.4f} | "
                f"`{md_escape(toks)}` |")
        add("")
    add("The porch image's top-1 is `porch` (it is a covered porch), the snowy")
    add("cabin image is led by `snowy cabin`, `winter`, `cozy cabin` and other")
    add("cabin/snow concepts, and the dog image's top-1 is `golden retriever`")
    add("followed by `puppy` and `dog`.  This is the quality bar for the lexicon.")
    add("")
    add("## Files")
    add("")
    add("| file | bytes | purpose |")
    add("| --- | ---: | --- |")
    add(f"| `public/models/clip_vision.onnx` | {export_stats['bytes']:,} | fp16 image tower |")
    add(f"| `public/models/concepts.bin` | {concept_stats['bytes']:,} | fp16 concept matrix |")
    add(f"| `public/models/concepts.json` | {CONCEPTS_JSON.stat().st_size:,} | words, BPE pieces, categories |")
    add(f"| `public/models/vision-manifest.json` | {MANIFEST_PATH.stat().st_size:,} | browser manifest |")
    add("")
    add("`public/models/manifest.json` (the SD pipeline manifest) and the SD model")
    add("files are untouched by this process.")
    add("")
    add("## Browser contract")
    add("")
    add("Load the model and run one fixed-shape inference:")
    add("")
    add("```js")
    add("import * as ort from 'onnxruntime-web/webgpu';")
    add("")
    add("const session = await ort.InferenceSession.create('models/clip_vision.onnx', {")
    add("  executionProviders: ['webgpu'],")
    add("  graphOptimizationLevel: 'all',")
    add("});")
    add("")
    add("// pixels: Float16Array of length 3*224*224, NCHW, already normalized")
    add("const input = new ort.Tensor('float16', pixels, [1, 3, 224, 224]);")
    add("const out = await session.run({ pixel_values: input });")
    add("const imageEmbeds = out.image_embeds.data; // Float16Array(1024)")
    add("```")
    add("")
    add("Preprocess in the browser with the same recipe: RGB, resize shorter side to")
    add("224 (bicubic, antialias if available), center crop 224, divide by 255,")
    add("subtract the mean, divide by the std, write NCHW float16.  Canvas bicubic")
    add("resampling is close but not bit-identical to torchvision's antialiased")
    add("bicubic; for image-to-concepts suggestions the resulting cosine shift is")
    add("small.  If exact parity matters, resize with an antialiased bicubic")
    add("implementation (or a small WASM/WebGL helper) instead of `drawImage`.")
    add("")
    add("Normalize the 1024-d image embedding in fp32, then score every concept row:")
    add("")
    add("```js")
    add("const meta = await fetch('models/concepts.json').then(r => r.json());")
    add("const buf = await fetch('models/concepts.bin').then(r => r.arrayBuffer());")
    add("const rows = new Float16Array(buf); // count * 1024")
    add("const norm = Math.hypot(...imageEmbeds); // or a loop in fp32")
    add("const scores = [];")
    add("for (let i = 0; i < meta.count; i++) {")
    add("  let dot = 0;")
    add("  for (let j = 0; j < 1024; j++) dot += imageEmbeds[j] * rows[i * 1024 + j];")
    add("  scores.push([i, dot / norm]);")
    add("}")
    add("scores.sort((a, b) => b[1] - a[1]);")
    add("const top = scores.slice(0, 8).map(([i, s]) => ({ ...meta.concepts[i], score: s }));")
    add("```")
    add("")
    add("The concept rows are already unit length in fp32, but the browser should")
    add("normalize the image embedding; the row norm is ~1.0 (see above).  The app can")
    add("show `word`, `tokens`, `category` and the cosine.  If the runtime does not")
    add("provide `Float16Array`, read the buffer as `Uint16Array` and convert each")
    add("IEEE-754 half to a JS number before the dot product.")
    add("")
    add("Memory: the ONNX file is ~1.26 GB and WebGPU keeps the fp16 weights on the")
    add("GPU.  The fixed `[1,3,224,224]` input allows ORT WebGPU graph capture; the")
    add("graph has no dynamic axes.  `concepts.bin` is only ~2.6 MB.")
    add("")
    add("## Reproduce")
    add("")
    add("```text")
    add("python scripts/prepare_vision.py")
    add("python scripts/prepare_vision.py --force   # rebuild everything")
    add("```")
    add("")
    add("The script skips valid outputs, keeps the 3.9 GB checkpoint in the Hugging")
    add("Face cache, and never copies the checkpoint into `public/models`.  A full")
    add("rebuild peaks at roughly 12 GB RAM (checkpoint + fp32 model + fp16 ONNX +")
    add("onnxsim); the script refuses to start below 8 GB free unless")
    add("`--allow-low-memory` is passed.")
    add("")
    add("`onnxsim` is used when installed to fold the fixed-shape shape arithmetic")
    add("(`Shape`/`Gather`/`Mod`/`Slice`) out of the exported graph.  Without it the")
    add("model is still correct but carries those extra nodes, which are less")
    add("WebGPU-friendly.  Install with `python -m pip install onnxsim` if rebuilding.")
    add("")
    add(f"_Generated by `scripts/prepare_vision.py`; ORT {results['ort']}, "
        f"CPU session load {results['session_load_s']:.1f}s._")
    add("")

    tmp = DOC_PATH.with_name(DOC_PATH.name + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, DOC_PATH)
    log(f"[docs] wrote {DOC_PATH.relative_to(ROOT).as_posix()}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild ONNX and concepts")
    parser.add_argument("--verify", action="store_true", help="verify even if outputs exist")
    parser.add_argument("--threads", type=int, default=8, help="ORT CPU threads")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"),
                        help="device for text encoding")
    parser.add_argument("--allow-low-memory", action="store_true",
                        help="proceed even if less than 8 GB RAM is free")
    args = parser.parse_args()

    ensure_dirs()

    onnx_ok = onnx_valid()
    concepts_ok = concepts_valid()
    need_onnx = args.force or not onnx_ok
    need_concepts = args.force or not concepts_ok

    if not need_onnx and not need_concepts and not args.verify:
        log(f"[skip] {ONNX_PATH.name}: valid ({human_bytes(ONNX_PATH.stat().st_size)})")
        log(f"[skip] {CONCEPTS_BIN.name}: valid ({human_bytes(CONCEPTS_BIN.stat().st_size)})")
        if not manifest_ok():
            write_manifest()
        else:
            log("[skip] vision-manifest.json: valid")
        log("[done] outputs are up to date (use --force to rebuild)")
        return 0

    free = available_ram()
    if free is not None:
        log(f"[mem] {free / 1e9:.1f} GB RAM available")
        if free < 8 * 1024**3 and not args.allow_low_memory:
            log(
                "[error] this build/verify needs ~12 GB peak RAM (3.9 GB checkpoint, "
                "fp32 model, fp16 ONNX and onnxsim).  Close memory-heavy apps, then "
                "retry; or pass --allow-low-memory to try anyway."
            )
            return 2
        if free < 12 * 1024**3:
            log("[warn] less than 12 GB free; the export may need more. Close apps if it crashes.")

    if not onnx_ok:
        log(f"[build] {ONNX_PATH.name}: missing or invalid")
    if not concepts_ok:
        log(f"[build] {CONCEPTS_BIN.name}: missing or invalid")

    lexicon_stats = None
    concept_stats = None
    if need_concepts:
        concepts, lexicon_stats = build_lexicon()
        import open_clip

        tokenizer = open_clip.get_tokenizer(MODEL_NAME)
        concepts = attach_tokens(concepts, tokenizer)
        log(f"[concepts] attached CLIP BPE pieces to {len(concepts)} concepts")
    else:
        meta = json.loads(CONCEPTS_JSON.read_text(encoding="utf-8"))
        concepts = meta["concepts"]
        lexicon_stats = {
            "total": meta["count"],
            "imagenet": sum(1 for c in concepts if c["category"] == "imagenet"),
            "curated": sum(1 for c in concepts if c["category"] != "imagenet"),
            "imagenet_duplicates": 0,
            "curated_duplicates": 0,
            "categories": {},
        }
        for c in concepts:
            lexicon_stats["categories"][c["category"]] = (
                lexicon_stats["categories"].get(c["category"], 0) + 1
            )

    model, preprocess = load_model()
    prep = extract_preprocess(preprocess)

    device = args.device
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"

    if need_concepts:
        emb = encode_concepts(model, tokenizer, concepts, device)
        concept_stats = write_concepts(concepts, emb)
    else:
        meta = json.loads(CONCEPTS_JSON.read_text(encoding="utf-8"))
        rows = np.fromfile(CONCEPTS_BIN, dtype="<f2").reshape(meta["count"], DIM).astype(np.float32)
        norms = np.linalg.norm(rows, axis=1)
        concept_stats = {
            "count": meta["count"],
            "bytes": CONCEPTS_BIN.stat().st_size,
            "norm_min": float(norms.min()),
            "norm_max": float(norms.max()),
            "norm_mean": float(norms.mean()),
        }

    xs = refs32 = refs16 = None
    images = ensure_validation_images()
    xs, refs32, refs16 = torch_embeddings(model, preprocess, images)

    if need_onnx:
        export_stats = export_onnx(model, ONNX_PATH)
    else:
        import onnx

        log(f"[export] inspecting existing {ONNX_PATH.name} ...")
        existing = onnx.load(str(ONNX_PATH), load_external_data=False)
        simplified = not any(
            n.op_type in ("Shape", "Mod", "Slice") for n in existing.graph.node
        )
        export_stats = {
            "bytes": ONNX_PATH.stat().st_size,
            "sha256": sha256_file(ONNX_PATH),
            "nodes": len(existing.graph.node),
            "initializers": len(existing.graph.initializer),
            "simplified": simplified,
            "torch": __import__("torch").__version__,
        }
        del existing

    results = verify(ONNX_PATH, xs, refs32, refs16, images, args.threads)
    results["onnx_sha256"] = export_stats["sha256"]
    results["preprocess"] = prep
    write_manifest()
    if need_onnx or need_concepts or not DOC_PATH.exists():
        write_docs(results, lexicon_stats, concept_stats, export_stats)
    else:
        log(f"[skip] {DOC_PATH.relative_to(ROOT).as_posix()} unchanged (verification only)")

    log("")
    log("[done]")
    log(f"  model:    {ONNX_PATH.relative_to(ROOT).as_posix()}  {human_bytes(export_stats['bytes'])}")
    log(f"  concepts: {CONCEPTS_BIN.relative_to(ROOT).as_posix()}  "
        f"{concept_stats['count']} x {DIM} fp16 ({human_bytes(concept_stats['bytes'])})")
    log(f"  manifest: {MANIFEST_PATH.relative_to(ROOT).as_posix()}")
    log(f"  docs:     {DOC_PATH.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
