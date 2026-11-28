#!/usr/bin/env python3
"""Download, patch and verify the SD-Turbo ONNX bundle for sd-neuron-atlas.

Outputs (all relative to the repository root):
    public/models/text_encoder.onnx
    public/models/unet-probed.onnx
    public/models/vae_decoder.onnx
    public/models/tokenizer/{vocab.json,merges.txt,tokenizer_config.json,special_tokens_map.json}
    public/models/manifest.json
    docs/probe-contract.md
    docs/reference.png                      (optional, if transformers/Pillow available)

The original 1.73 GB UNet is downloaded to public/models/unet.onnx, patched into
public/models/unet-probed.onnx, used as the numeric baseline, and then deleted so
the repository only keeps the probed model.

The patch exposes 32 tensors: head-averaged cross-attention (16 x [1,S,77],
computed by ReduceMean over the folded batch/head axis of each attn2 Softmax)
and the 16 value tensors.  q and k are not exposed.

It also adds 32 steering inputs (16 override + 16 mask pairs, float16) and an
in-graph blend per cross-attention layer:

    new = (1 - mask) * softmax + mask * override

The blend feeds both the value path and the attn probe, so the exposed mean is
the edited attention.  With zero masks the blend is the exact identity.

The script is idempotent: downloads are skipped when the byte size matches,
partial downloads resume with HTTP Range requests, and the patch is skipped when
a valid probed model is already present.  An attn/v-only probed model is upgraded
in place (no re-download).  Re-running without the original UNet uses a cached
baseline output for the equivalence check.

Only the standard library, onnx and numpy are required for the core work.
transformers + Pillow are optional and only used for docs/reference.png.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "public" / "models"
TOKENIZER = MODELS / "tokenizer"
DOCS = ROOT / "docs"
CACHE = ROOT / "scripts" / ".cache"

BASE_URL = "https://huggingface.co/schmuell/sd-turbo-ort-web/resolve/main/"

# (remote path, local path relative to public/models, exact byte size)
FILES = [
    ("text_encoder/model.onnx", "text_encoder.onnx", 681_393_168),
    ("unet/model.onnx", "unet.onnx", 1_733_430_199),
    ("vae_decoder/model.onnx", "vae_decoder.onnx", 99_094_314),
    ("tokenizer/vocab.json", "tokenizer/vocab.json", 1_059_962),
    ("tokenizer/merges.txt", "tokenizer/merges.txt", 524_619),
    ("tokenizer/tokenizer_config.json", "tokenizer/tokenizer_config.json", 855),
    ("tokenizer/special_tokens_map.json", "tokenizer/special_tokens_map.json", 574),
]

PIPELINE = {
    "width": 512,
    "height": 512,
    "latent": 64,
    "sigma": 14.6146,
    "timestep": 999,
    "vaeScaling": 0.18215,
    "maxSeq": 77,
}

# Execution order of the 16 cross-attention layers in the SD-Turbo UNet.
# (block kind, block index, attention index, human label, spatial resolution)
LAYER_ORDER = [
    ("down", 0, 0, "D0.0", 64),
    ("down", 0, 1, "D0.1", 64),
    ("down", 1, 0, "D1.0", 32),
    ("down", 1, 1, "D1.1", 32),
    ("down", 2, 0, "D2.0", 16),
    ("down", 2, 1, "D2.1", 16),
    ("mid", 0, 0, "M0.0", 8),
    ("up", 1, 0, "U1.0", 16),
    ("up", 1, 1, "U1.1", 16),
    ("up", 1, 2, "U1.2", 16),
    ("up", 2, 0, "U2.0", 32),
    ("up", 2, 1, "U2.1", 32),
    ("up", 2, 2, "U2.2", 32),
    ("up", 3, 0, "U3.0", 64),
    ("up", 3, 1, "U3.1", 64),
    ("up", 3, 2, "U3.2", 64),
]

BLOCK_NAME = {"down": "down_blocks", "mid": "mid_block", "up": "up_blocks"}

# Steering inputs.  The browser supplies both tensors for every layer on every
# UNet run; masks are zero by default, which makes the blend an exact identity.
STEER_OVERRIDE = "attn_override_{:02d}"
STEER_MASK = "attn_mask_{:02d}"

# The blend uses broadcast Mul against a constant ones tensor instead of
# Expand/Tile: broadcast Mul is the most universally available fp16 op in the
# onnxruntime-web WebGPU execution provider (no CPU fallback inside the UNet).
STEER_BLEND_OPS = ["Mul", "Mul", "Sub", "Mul", "Mul", "Add"]

PROBE_RE = re.compile(
    r"(?:^|/)(?P<kind>down_blocks|mid_block|up_blocks)"
    r"(?:\.(?P<bidx>\d+))?"
    r"/attentions\.(?P<aidx>\d+)"
    r"/transformer_blocks\.(?P<tidx>\d+)"
    r"/attn2/to_(?P<slot>[qkv])/MatMul$"
)

DTYPE_NAMES = {
    TensorProto.FLOAT: "float32",
    TensorProto.FLOAT16: "float16",
    TensorProto.DOUBLE: "float64",
    TensorProto.BFLOAT16: "bfloat16",
    TensorProto.INT64: "int64",
    TensorProto.INT32: "int32",
    TensorProto.UINT8: "uint8",
}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def human_bytes(n: int) -> str:
    return f"{n:,} bytes ({n / 1e6:.1f} MB)"


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1000.0
    return f"{n:.1f} GB"


def log(msg: str = "") -> None:
    print(msg, flush=True)


def ensure_dirs() -> None:
    for p in (MODELS, TOKENIZER, DOCS, CACHE):
        p.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def _request(url: str, offset: int = 0) -> urllib.request.Request:
    headers = {"User-Agent": "sd-neuron-atlas-prepare/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return urllib.request.Request(url, headers=headers)


def download_file(remote: str, dest: Path, expected: int, retries: int = 12) -> None:
    """Download with resume, retries and stdout progress. Skips correct files."""
    label = dest.relative_to(MODELS).as_posix()
    if dest.exists():
        have = dest.stat().st_size
        if have == expected:
            log(f"[skip] {label}: already complete ({human_bytes(have)})")
            return
        log(f"[stale] {label}: {human_bytes(have)} != expected {human_bytes(expected)}; removing")
        dest.unlink()

    part = dest.with_name(dest.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset > expected:
        log(f"[stale] {label}: partial is larger than expected; restarting")
        part.unlink()
        offset = 0
    if offset:
        log(f"[resume] {label}: {human_bytes(offset)} already on disk")

    url = BASE_URL + remote
    attempt = 0
    session_bytes = 0
    session_start = time.time()
    last_report = 0.0
    while offset < expected:
        try:
            req = _request(url, offset)
            with urllib.request.urlopen(req, timeout=90) as resp:
                status = resp.status
                if offset and status == 206:
                    cr = resp.headers.get("Content-Range", "")
                    m = re.match(r"bytes (\d+)-", cr)
                    if not m or int(m.group(1)) != offset:
                        log(f"[warn] {label}: unexpected Content-Range {cr!r}; restarting")
                        offset = 0
                        mode = "wb"
                    else:
                        mode = "ab"
                elif offset and status == 200:
                    log(f"[warn] {label}: server ignored Range; restarting")
                    offset = 0
                    mode = "wb"
                else:
                    mode = "ab" if offset else "wb"

                with open(part, mode) as fh:
                    while True:
                        chunk = resp.read(4 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        offset += len(chunk)
                        session_bytes += len(chunk)
                        now = time.time()
                        if now - last_report >= 0.5 or offset >= expected:
                            elapsed = max(now - session_start, 1e-6)
                            speed = session_bytes / elapsed / 1e6
                            pct = 100.0 * offset / expected
                            sys.stdout.write(
                                f"\r  {label}: {offset / 1e6:8.1f}/{expected / 1e6:.1f} MB "
                                f"({pct:5.1f}%) {speed:6.1f} MB/s   "
                            )
                            sys.stdout.flush()
                            last_report = now
            if offset < expected:
                attempt += 1
                log(f"\n[warn] {label}: connection ended early at {human_bytes(offset)}")
                if attempt > retries:
                    raise RuntimeError(f"download failed for {label} after {retries} retries")
                time.sleep(min(30, 2 * attempt))
            else:
                attempt = 0
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            attempt += 1
            log(f"\n[warn] {label}: {type(exc).__name__}: {exc}")
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 404):
                raise
            if attempt > retries:
                raise RuntimeError(f"download failed for {label} after {retries} retries") from exc
            time.sleep(min(30, 2 * attempt))

    if not part.exists() or part.stat().st_size != expected:
        size = part.stat().st_size if part.exists() else 0
        raise RuntimeError(f"{label}: downloaded {size} bytes, expected {expected}")

    log(f"\r  {label}: complete ({human_bytes(expected)})")
    os.replace(part, dest)


def download_all(include_unet: bool = True) -> None:
    for remote, local, expected in FILES:
        if local == "unet.onnx" and not include_unet:
            continue
        download_file(remote, MODELS / local, expected)


# ---------------------------------------------------------------------------
# Graph inspection helpers
# ---------------------------------------------------------------------------


def parse_probe_name(name: str):
    m = PROBE_RE.search(name)
    if not m:
        return None
    kind = {"down_blocks": "down", "mid_block": "mid", "up_blocks": "up"}[m.group("kind")]
    bidx = int(m.group("bidx") or 0)
    return kind, bidx, int(m.group("aidx")), int(m.group("tidx")), m.group("slot")


def tensor_type_map(graph) -> dict:
    out = {}
    for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
        if vi.name:
            out[vi.name] = vi.type
    return out


def dims_from_type(t) -> list:
    dims = []
    if not t.HasField("tensor_type") or not t.tensor_type.HasField("shape"):
        return dims
    for d in t.tensor_type.shape.dim:
        if d.HasField("dim_value"):
            dims.append(int(d.dim_value))
        elif d.HasField("dim_param"):
            dims.append(d.dim_param)
        else:
            dims.append(None)
    return dims


def elem_type_from_type(t) -> int:
    if t.HasField("tensor_type"):
        return int(t.tensor_type.elem_type)
    return 0


def make_value_info(name: str, elem_type: int, dims: list):
    vi = onnx.ValueInfoProto()
    vi.name = name
    tt = vi.type.tensor_type
    tt.elem_type = elem_type
    for d in dims:
        dim = tt.shape.dim.add()
        if isinstance(d, int):
            dim.dim_value = d
        elif isinstance(d, str):
            dim.dim_param = d
        # None -> unknown dimension
    return vi


def layer_key(kind: str, bidx: int, aidx: int, tidx: int) -> str:
    if kind == "mid":
        return f"mid_block.attentions.{aidx}.transformer_blocks.{tidx}"
    return f"{BLOCK_NAME[kind]}.{bidx}.attentions.{aidx}.transformer_blocks.{tidx}"


def collect_probe_nodes(graph) -> dict:
    """key -> {kind,bidx,aidx,tidx, q/k/v node}"""
    probes = {}
    for node in graph.node:
        parsed = parse_probe_name(node.name)
        if not parsed:
            continue
        kind, bidx, aidx, tidx, slot = parsed
        key = layer_key(kind, bidx, aidx, tidx)
        entry = probes.setdefault(
            key,
            {"kind": kind, "bidx": bidx, "aidx": aidx, "tidx": tidx, "nodes": {}},
        )
        entry["nodes"][slot] = node
    return probes


def consumer_map(graph) -> dict:
    consumers = {}
    for node in graph.node:
        for inp in node.input:
            consumers.setdefault(inp, []).append(node)
    return consumers


def constant_values(graph) -> dict:
    """Map tensor name -> numpy array for Constant nodes."""
    values = {}
    for node in graph.node:
        if node.op_type != "Constant":
            continue
        for a in node.attribute:
            if a.name == "value":
                values[node.output[0]] = onnx.numpy_helper.to_array(a.t)
    return values


def resolve_constant(name: str, inits: dict, consts: dict):
    if name in inits:
        return onnx.numpy_helper.to_array(inits[name])
    return consts.get(name)


def infer_heads_from_reshape(graph, q_name, channels, inits, consts):
    """The q output is reshaped to [batch, seq, heads, head_dim].

    In this export the shape is a Concat of two dynamic dims, one scalar
    constant (num_heads) and one dynamic dim (channels / num_heads).
    """
    consumers = consumer_map(graph)
    node_by_output = {o: n for n in graph.node for o in n.output}
    candidates = []
    for node in consumers.get(q_name, []):
        if node.op_type != "Reshape":
            continue
        shape_name = node.input[1]
        producer = node_by_output.get(shape_name)
        if producer is not None and producer.op_type == "Concat":
            names = list(producer.input)
        else:
            names = [shape_name]
        for name in names:
            v = resolve_constant(name, inits, consts)
            if v is None or v.size != 1:
                continue
            iv = int(v.reshape(-1)[0])
            if 1 < iv < channels and channels % iv == 0:
                candidates.append(iv)
    return sorted(set(candidates))


def infer_heads_from_scale(graph, q_name, channels, inits, consts):
    """Find the scalar attention scale 1/sqrt(head_dim) applied after q@k.T."""
    node_by_output = {o: n for n in graph.node for o in n.output}
    prefix = q_name.split("/attn2/")[0] + "/attn2/" if "/attn2/" in q_name else ""
    found = []
    for node in graph.node:
        if not node.name.startswith(prefix) or node.op_type != "Mul":
            continue
        producer = node_by_output.get(node.input[0])
        if producer is None or producer.op_type != "MatMul":
            continue
        v = resolve_constant(node.input[1], inits, consts)
        if v is None or v.size != 1:
            continue
        scale = float(v.reshape(-1)[0])
        if not 0.0 < scale < 1.0:
            continue
        # scale = 1 / sqrt(head_dim)  =>  head_dim = 1 / scale^2
        head_dim_f = 1.0 / (scale * scale)
        head_dim = round(head_dim_f)
        if head_dim <= 0 or channels % head_dim != 0:
            continue
        if abs(head_dim_f - head_dim) < 1e-3:
            found.append(channels // head_dim)
    return sorted(set(found))


def infer_heads(graph, q_name, channels, inits, consts):
    from_reshape = infer_heads_from_reshape(graph, q_name, channels, inits, consts)
    from_scale = infer_heads_from_scale(graph, q_name, channels, inits, consts)
    if from_scale and from_reshape and from_scale != from_reshape:
        raise RuntimeError(
            f"{q_name}: head count mismatch reshape={from_reshape} scale={from_scale}"
        )
    if from_scale:
        return from_scale[0], "attention scale"
    if len(from_reshape) == 1:
        return from_reshape[0], "q reshape constant"
    # Last resort for this architecture: every head is 64 wide.
    if channels % 64 == 0:
        return channels // 64, "channels/64 fallback"
    raise RuntimeError(f"{q_name}: could not infer num_heads (reshape={from_reshape})")


def initializer_map(graph) -> dict:
    return {init.name: init for init in graph.initializer}


def infer_elem_type(graph, node, types, inits) -> int:
    """Element type of a MatMul output, from value_info or its weight."""
    if node.output:
        t = types.get(node.output[0])
        if t is not None and elem_type_from_type(t):
            return elem_type_from_type(t)
    for inp in reversed(node.input):
        init = inits.get(inp)
        if init is not None:
            return int(init.data_type)
    return TensorProto.FLOAT16


def infer_channels(graph, node, types, inits):
    if node.output:
        t = types.get(node.output[0])
        if t is not None:
            dims = dims_from_type(t)
            if dims and isinstance(dims[-1], int) and dims[-1] > 0:
                return dims[-1]
    # MatMul output channels: [..., in] x [in, out] -> out
    for inp in reversed(node.input):
        init = inits.get(inp)
        if init is not None and len(init.dims) == 2:
            return int(init.dims[-1])
    return None


def build_probe_metadata(model) -> list:
    """Return ordered metadata for all 16 layers / 32 exposed probes (attn + v).

    The q/k MatMul nodes are still located because they carry the head layout,
    channel count and dtype information needed by the manifest, but q and k are
    deliberately *not* exposed as graph outputs.
    """
    graph = model.graph
    types = tensor_type_map(graph)
    inits = initializer_map(graph)
    consts = constant_values(graph)
    probes = collect_probe_nodes(graph)
    node_outputs = {o for n in graph.node for o in n.output}

    entries = []
    for kind, bidx, aidx, label, res in LAYER_ORDER:
        candidates = [
            (k, v)
            for k, v in probes.items()
            if v["kind"] == kind and v["bidx"] == bidx and v["aidx"] == aidx
        ]
        candidates.sort(key=lambda kv: kv[1]["tidx"])
        if len(candidates) != 1:
            raise RuntimeError(
                f"expected exactly one transformer block for {label}, found {len(candidates)}: "
                f"{[k for k, _ in candidates]}"
            )
        key, data = candidates[0]
        nodes = data["nodes"]
        missing = [s for s in ("q", "k", "v") if s not in nodes]
        if missing:
            raise RuntimeError(f"{label}: missing probes {missing}")

        qnode = nodes["q"]
        q_name = qnode.output[0]
        k_name = nodes["k"].output[0]
        v_name = nodes["v"].output[0]
        prefix = qnode.name.rsplit("/to_q/", 1)[0]  # .../attn2
        softmax_name = prefix + "/Softmax_output_0"
        attn_name = prefix + "/SoftmaxMean_output_0"
        if softmax_name not in node_outputs:
            raise RuntimeError(f"{label}: Softmax tensor {softmax_name!r} not found")

        channels = infer_channels(graph, qnode, types, inits)

        # Cross-check k/v channel counts when available.
        k_channels = infer_channels(graph, nodes["k"], types, inits)
        v_channels = infer_channels(graph, nodes["v"], types, inits)
        if channels is None:
            channels = k_channels or v_channels
        if channels is None:
            raise RuntimeError(f"{label}: could not determine channels")
        if k_channels not in (None, channels) or v_channels not in (None, channels):
            raise RuntimeError(
                f"{label}: inconsistent channels q={channels} k={k_channels} v={v_channels}"
            )

        heads, heads_source = infer_heads(graph, q_name, channels, inits, consts)
        if channels % heads != 0:
            raise RuntimeError(f"{label}: channels {channels} not divisible by heads {heads}")
        head_dim = channels // heads

        v_elem = infer_elem_type(graph, nodes["v"], types, inits)
        if attn_name in types and elem_type_from_type(types[attn_name]):
            attn_elem = elem_type_from_type(types[attn_name])
        elif softmax_name in types and elem_type_from_type(types[softmax_name]):
            attn_elem = elem_type_from_type(types[softmax_name])
        else:
            # The Softmax chain preserves the q/k/v fp16 type in this export.
            attn_elem = v_elem

        entries.append(
            {
                "index": len(entries),
                "key": key,
                "label": label,
                "block": kind,
                "res": res,
                "heads": heads,
                "channels": channels,
                "q": q_name,
                "k": k_name,
                "attn": attn_name,
                "attn_dtype": DTYPE_NAMES.get(attn_elem, str(attn_elem)),
                "v": v_name,
                "v_dtype": DTYPE_NAMES.get(v_elem, str(v_elem)),
                "override": STEER_OVERRIDE.format(len(entries)),
                "mask": STEER_MASK.format(len(entries)),
                "steer_dtype": DTYPE_NAMES.get(attn_elem, str(attn_elem)),
                "_attn_elem": attn_elem,
                "_v_elem": v_elem,
                "_softmax": softmax_name,
                "_prefix": prefix,
                "_head_dim": head_dim,
                "_heads_source": heads_source,
                "_steer_prefix": prefix + "/Steer",
                "_new_attn": prefix + "/Steer/Add_output_0",
            }
        )

    if len(entries) != 16:
        raise RuntimeError(f"expected 16 cross-attention layers, found {len(entries)}")
    for e in entries:
        p = e["_steer_prefix"]
        e["_steer_tensors"] = {
            "ones_h": p + "/ones_h",
            "one": p + "/one",
            "mask_h": p + "/MaskMul_output_0",
            "override_h": p + "/OverrideMul_output_0",
            "inv": p + "/Inv_output_0",
            "keep": p + "/Keep_output_0",
            "paint": p + "/Paint_output_0",
            "new_attn": e["_new_attn"],
        }
        e["_steer_nodes"] = {
            "mask_mul": p + "/MaskMul",
            "override_mul": p + "/OverrideMul",
            "sub": p + "/Inv",
            "keep_mul": p + "/Keep",
            "paint_mul": p + "/Paint",
            "add": p + "/Add",
        }
    return entries


def steer_shapes(entry) -> tuple:
    s = entry["res"] * entry["res"]
    return (1, s, PIPELINE["maxSeq"]), (1, s, 1)


def locate_value_edge(graph, entry):
    """Return (node, input_index) whose input is the softmax used by the value path.

    In this export that is ``.../attn2/Cast_6`` (softmax -> fp16 -> MatMul_1).
    The function also accepts a MatMul that consumes the softmax directly and
    rejects any reshape/transpose in between: the steering blend must sit at the
    exact tensor/layout the value MatMul used before.
    """
    node_by_output = {o: n for n in graph.node for o in n.output}
    mm_name = entry["_prefix"] + "/MatMul_1"
    mm = next((n for n in graph.node if n.name == mm_name), None)
    if mm is None:
        raise RuntimeError(f"{entry['label']}: value MatMul {mm_name!r} not found")
    producer = node_by_output.get(mm.input[0])
    if producer is not None and producer.op_type == "Cast":
        src = producer.input[0]
        if src not in (entry["_softmax"], entry["_new_attn"]):
            raise RuntimeError(
                f"{entry['label']}: value Cast consumes {src!r}, expected the Softmax "
                f"or the steering blend"
            )
        to = None
        for a in producer.attribute:
            if a.name == "to":
                to = int(a.i)
        if to != entry["_attn_elem"]:
            raise RuntimeError(
                f"{entry['label']}: value Cast target {to} != softmax dtype "
                f"{entry['_attn_elem']}"
            )
        return producer, 0
    if mm.input[0] == entry["_softmax"]:
        return mm, 0
    raise RuntimeError(
        f"{entry['label']}: value MatMul consumes {mm.input[0]!r}, not the Softmax; "
        "the blend insertion point must be reviewed"
    )


def locate_probe_node(graph, entry):
    node = next((n for n in graph.node if entry["attn"] in n.output), None)
    if node is None or node.op_type != "ReduceMean":
        raise RuntimeError(f"{entry['label']}: attn probe ReduceMean not found")
    if node.input[0] not in (entry["_softmax"], entry["_new_attn"]):
        raise RuntimeError(
            f"{entry['label']}: attn probe consumes {node.input[0]!r}, expected Softmax "
            "or the steering blend"
        )
    return node


def ensure_initializer(graph, name: str, array: np.ndarray) -> int:
    existing = initializer_map(graph).get(name)
    if existing is not None:
        got = onnx.numpy_helper.to_array(existing)
        if got.dtype != array.dtype or got.shape != array.shape:
            raise RuntimeError(
                f"initializer {name!r} already exists with {got.dtype}{got.shape}"
            )
        return 0
    graph.initializer.append(onnx.numpy_helper.from_array(array, name))
    return 1


def ensure_steer_input(graph, name: str, elem: int, dims: tuple) -> int:
    for vi in graph.input:
        if vi.name == name:
            if elem_type_from_type(vi.type) != elem:
                raise RuntimeError(f"input {name!r} has dtype {elem_type_from_type(vi.type)}")
            got = dims_from_type(vi.type)
            if got != list(dims):
                raise RuntimeError(f"input {name!r} has shape {got}, expected {list(dims)}")
            return 0
    graph.input.append(make_value_info(name, elem, list(dims)))
    return 1


def make_steer_nodes(entry) -> list:
    """The six-node fp16 blend, using broadcast Mul instead of Expand/Tile.

    ``maskH = mask * ones[H,1,1]`` and ``overrideH = override * ones[H,1,1]``
    broadcast over heads.  Broadcast Mul is supported by the onnxruntime-web
    WebGPU EP for fp16, so the whole blend stays on the GPU.
    """
    t = entry["_steer_tensors"]
    n = entry["_steer_nodes"]
    return [
        helper.make_node("Mul", [entry["mask"], t["ones_h"]], [t["mask_h"]], name=n["mask_mul"]),
        helper.make_node(
            "Mul", [entry["override"], t["ones_h"]], [t["override_h"]], name=n["override_mul"]
        ),
        helper.make_node("Sub", [t["one"], t["mask_h"]], [t["inv"]], name=n["sub"]),
        helper.make_node("Mul", [entry["_softmax"], t["inv"]], [t["keep"]], name=n["keep_mul"]),
        helper.make_node("Mul", [t["override_h"], t["mask_h"]], [t["paint"]], name=n["paint_mul"]),
        helper.make_node("Add", [t["keep"], t["paint"]], [t["new_attn"]], name=n["add"]),
    ]


def steer_node_names(entry) -> set:
    return (
        set(entry["_steer_nodes"].values())
        | {entry["_steer_nodes"]["mask_mul"], entry["_steer_nodes"]["override_mul"]}
    )


def validate_steering(graph, entries) -> dict:
    """Check the full steering contract; raises on any deviation."""
    types = tensor_type_map(graph)
    node_by_output = {o: n for n in graph.node for o in n.output}
    node_names = {n.name for n in graph.node}
    inputs = {vi.name: vi for vi in graph.input}
    inits = initializer_map(graph)
    stats = {"blend_nodes": 0, "steer_inputs": [], "expand_nodes": 0}
    expand_like = sum(1 for n in graph.node if n.op_type in ("Expand", "Tile"))

    for e in entries:
        p = e["_steer_prefix"]
        t = e["_steer_tensors"]
        n = e["_steer_nodes"]
        shape, mask_shape = steer_shapes(e)
        for name, dims, what in (
            (e["override"], shape, "override"),
            (e["mask"], mask_shape, "mask"),
        ):
            vi = inputs.get(name)
            if vi is None:
                raise RuntimeError(f"{e['label']}: steering {what} input {name!r} missing")
            if elem_type_from_type(vi.type) != e["_attn_elem"]:
                raise RuntimeError(f"{e['label']}: {what} input dtype mismatch")
            if dims_from_type(vi.type) != list(dims):
                raise RuntimeError(
                    f"{e['label']}: {what} input shape {dims_from_type(vi.type)} != {list(dims)}"
                )
            stats["steer_inputs"].append(
                {
                    "index": e["index"],
                    "label": e["label"],
                    "slot": what,
                    "name": name,
                    "shape": list(dims),
                    "dtype": e["steer_dtype"],
                }
            )

        ones_h = inits.get(t["ones_h"])
        one = inits.get(t["one"])
        if ones_h is None or one is None:
            raise RuntimeError(f"{e['label']}: steering constants missing")
        ones_h = onnx.numpy_helper.to_array(ones_h)
        one = onnx.numpy_helper.to_array(one)
        want = np.float16 if e["_attn_elem"] == TensorProto.FLOAT16 else np.float32
        if ones_h.dtype != want or ones_h.shape != (e["heads"], 1, 1):
            raise RuntimeError(f"{e['label']}: ones_h {ones_h.dtype}{ones_h.shape} is wrong")
        if one.dtype != want or one.shape != (1, 1, 1):
            raise RuntimeError(f"{e['label']}: one {one.dtype}{one.shape} is wrong")
        if float(ones_h.min()) != 1.0 or float(ones_h.max()) != 1.0:
            raise RuntimeError(f"{e['label']}: ones_h is not all ones")

        expected_ops = dict(zip([n[k] for k in ("mask_mul", "override_mul", "sub",
                                               "keep_mul", "paint_mul", "add")],
                                STEER_BLEND_OPS))
        for name, op in expected_ops.items():
            node = next((x for x in graph.node if x.name == name), None)
            if node is None:
                raise RuntimeError(f"{e['label']}: blend node {name!r} missing")
            if node.op_type != op:
                raise RuntimeError(f"{e['label']}: {name!r} is {node.op_type}, expected {op}")
            stats["blend_nodes"] += 1

        add = node_by_output.get(t["new_attn"])
        if add is None or add.name != n["add"]:
            raise RuntimeError(f"{e['label']}: blend output {t['new_attn']!r} is not produced")

        cast, _ = locate_value_edge(graph, e)
        if cast.input[0] != t["new_attn"]:
            raise RuntimeError(f"{e['label']}: value path does not consume the steering blend")
        probe = locate_probe_node(graph, e)
        if probe.input[0] != t["new_attn"]:
            raise RuntimeError(f"{e['label']}: attn probe does not consume the steering blend")

    stats["expand_nodes"] = expand_like
    if stats["blend_nodes"] != len(entries) * len(STEER_BLEND_OPS):
        raise RuntimeError("unexpected steering blend node count")
    log(
        f"[check] steering: {len(entries)} layers, {stats['blend_nodes']} blend nodes "
        f"({'+'.join(STEER_BLEND_OPS)}), no Expand/Tile added"
    )
    return stats


def patch_unet(src: Path, dst: Path) -> list:
    """Expose head-averaged attention (16) and value (16) outputs, plus steering.

    The attention Softmax in this export is ``[batch * heads, S, 77]`` (batch
    and heads are folded into axis 0).  With the pipeline's batch of 1,
    ``ReduceMean(axes=[0], keepdims=1)`` is exactly the head average and yields
    ``[1, S, 77]``.  Using the originally proposed ``axes=[1]`` would average
    over spatial tokens instead of heads.

    Steering inserts, per layer, a six-node fp16 blend after the Softmax::

        maskH     = Mul(mask, ones[H,1,1])        # broadcast over heads
        overrideH = Mul(override, ones[H,1,1])    # broadcast over heads
        inv       = Sub(ones[1,1,1], maskH)
        keep      = Mul(softmax, inv)
        paint     = Mul(overrideH, maskH)
        new_attn  = Add(keep, paint)              # [H,S,77]

    Both the value-path Cast and the attn ReduceMean are re-pointed at
    ``new_attn``.  The blend is the exact identity for an all-zero mask
    (``softmax*1 + override*0``), so existing outputs are bit-identical.

    Idempotent: existing steering inputs/nodes are detected and reused; only the
    missing pieces are added.  Works on an attn/v-only probed model in place.
    """
    log(f"[patch] loading {src.name} ({human_size(src.stat().st_size)}) ...")
    t0 = time.time()
    model = onnx.load(str(src))
    log(f"[patch] loaded in {time.time() - t0:.1f}s")

    entries = build_probe_metadata(model)
    graph = model.graph

    # Drop q/k outputs if this is an older 48-probe build.
    drop = {e["q"] for e in entries} | {e["k"] for e in entries}
    kept = [o for o in graph.output if o.name not in drop]
    removed = len(graph.output) - len(kept)
    if removed:
        del graph.output[:]
        graph.output.extend(kept)

    existing_outputs = {o.name for o in graph.output}
    node_by_output = {o: n for n in graph.node for o in n.output}
    node_names = {n.name for n in graph.node}
    added_nodes = 0
    added_outputs = 0
    added_inputs = 0
    added_inits = 0
    reused = 0

    for e in entries:
        if e["attn"] not in node_by_output:
            graph.node.append(
                helper.make_node(
                    "ReduceMean",
                    [e["_softmax"]],
                    [e["attn"]],
                    name=e["_prefix"] + "/SoftmaxMean",
                    axes=[0],
                    keepdims=1,
                )
            )
            node_by_output[e["attn"]] = graph.node[-1]
            node_names.add(e["_prefix"] + "/SoftmaxMean")
            added_nodes += 1

        if e["attn"] not in existing_outputs:
            graph.output.append(
                make_value_info(
                    e["attn"],
                    e["_attn_elem"],
                    [1, e["res"] * e["res"], PIPELINE["maxSeq"]],
                )
            )
            existing_outputs.add(e["attn"])
            added_outputs += 1

        if e["v"] not in existing_outputs:
            types = tensor_type_map(graph)
            t = types.get(e["v"])
            dims = dims_from_type(t) if t is not None else []
            if len(dims) == 3 and isinstance(dims[-1], int) and dims[-1] > 0:
                vi = make_value_info(e["v"], e["_v_elem"], dims)
            else:
                vi = make_value_info(
                    e["v"], e["_v_elem"], ["batch", PIPELINE["maxSeq"], e["channels"]]
                )
            graph.output.append(vi)
            existing_outputs.add(e["v"])
            added_outputs += 1

    # Steering insertion/upgrade.
    for e in entries:
        t = e["_steer_tensors"]
        n = e["_steer_nodes"]
        shape, mask_shape = steer_shapes(e)
        added_inputs += ensure_steer_input(graph, e["override"], e["_attn_elem"], shape)
        added_inputs += ensure_steer_input(graph, e["mask"], e["_attn_elem"], mask_shape)

        cast, _ = locate_value_edge(graph, e)
        probe = locate_probe_node(graph, e)
        steer_dtype = np.float16 if e["_attn_elem"] == TensorProto.FLOAT16 else np.float32
        blend_exists = t["new_attn"] in node_by_output
        if blend_exists:
            add = node_by_output[t["new_attn"]]
            if add.op_type != "Add" or add.name != n["add"]:
                raise RuntimeError(
                    f"{e['label']}: {t['new_attn']!r} already produced by "
                    f"{add.op_type} {add.name!r}"
                )
            missing = [name for name in steer_node_names(e) if name not in node_names]
            if missing:
                raise RuntimeError(f"{e['label']}: partial steering nodes, missing {missing}")
            reused += 1
        else:
            stray = [name for name in steer_node_names(e) if name in node_names]
            if stray:
                raise RuntimeError(f"{e['label']}: stray steering nodes {stray}")
            added_inits += ensure_initializer(
                graph, t["ones_h"], np.ones((e["heads"], 1, 1), dtype=steer_dtype)
            )
            added_inits += ensure_initializer(
                graph, t["one"], np.ones((1, 1, 1), dtype=steer_dtype)
            )
            idx = next(i for i, node in enumerate(graph.node) if node is cast)
            for node in make_steer_nodes(e):
                graph.node.insert(idx, node)
                idx += 1
                node_names.add(node.name)
                node_by_output[node.output[0]] = node
            added_nodes += len(STEER_BLEND_OPS)

        if cast.input[0] != t["new_attn"]:
            cast.input[0] = t["new_attn"]
        if probe.input[0] != t["new_attn"]:
            probe.input[0] = t["new_attn"]

    for vi in graph.output:
        if not vi.type.tensor_type.elem_type:
            raise RuntimeError(f"graph output {vi.name!r} has no element type")

    log(
        f"[patch] removed {removed} q/k outputs; added {added_nodes} nodes, "
        f"{added_outputs} outputs, {added_inputs} steering inputs, "
        f"{added_inits} initializers; reused {reused} existing blends; saving ..."
    )
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    t0 = time.time()
    onnx.save(model, str(tmp))
    os.replace(tmp, dst)
    log(f"[patch] saved {dst.name} ({human_size(dst.stat().st_size)}) in {time.time() - t0:.1f}s")
    return entries


def validate_probed_model(path: Path) -> list:
    """Validate the attn+v contract; raises if the model needs (re)patching."""
    log(f"[check] loading {path.name} ({human_size(path.stat().st_size)}) ...")
    model = onnx.load(str(path))
    entries = build_probe_metadata(model)
    graph = model.graph
    outputs = {o.name: o for o in graph.output}
    node_outputs = {o for n in graph.node for o in n.output}

    missing = []
    for e in entries:
        for slot in ("attn", "v"):
            if e[slot] not in outputs:
                missing.append(e[slot])
        if e["attn"] not in node_outputs:
            missing.append("node:" + e["attn"])
    if missing:
        raise RuntimeError(f"{path.name}: missing {len(missing)} attn/v probes")
    leftovers = [e["q"] for e in entries if e["q"] in outputs] + [
        e["k"] for e in entries if e["k"] in outputs
    ]
    if leftovers:
        raise RuntimeError(f"{path.name}: {len(leftovers)} obsolete q/k outputs still exposed")
    if "out_sample" not in outputs:
        raise RuntimeError(f"{path.name}: out_sample output missing")

    for e in entries:
        t = outputs[e["attn"]].type.tensor_type
        dims = dims_from_type(outputs[e["attn"]].type)
        if t.elem_type != e["_attn_elem"]:
            raise RuntimeError(f"{e['label']}: attn dtype mismatch in graph output")
        if dims != [1, e["res"] * e["res"], PIPELINE["maxSeq"]]:
            raise RuntimeError(f"{e['label']}: attn shape {dims} does not match contract")
    stats = validate_steering(graph, entries)
    log(
        f"[check] valid attn+v contract: 16 attn + 16 v probes, q/k not exposed, "
        f"{len(stats['steer_inputs'])} steering inputs"
    )
    return entries


# ---------------------------------------------------------------------------
# onnxruntime verification
# ---------------------------------------------------------------------------


_ORT_ALL_BROKEN = False


def make_session(path: Path, threads: int, prefer_all: bool = True):
    """Create a CPU session, falling back to BASIC if ORT's ALL optimizer crashes.

    The upstream model is already pre-optimized and contains
    ``SimplifiedLayerNormFusion`` nodes.  onnxruntime 1.27's ALL pass tries to
    fuse them a second time and fails with a missing-constant error, so BASIC is
    the highest usable level for this bundle.
    """
    import onnxruntime as ort

    global _ORT_ALL_BROKEN
    levels = [ort.GraphOptimizationLevel.ORT_ENABLE_BASIC]
    if prefer_all and not _ORT_ALL_BROKEN:
        levels.insert(0, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)

    last_exc = None
    for level in levels:
        so = ort.SessionOptions()
        so.graph_optimization_level = level
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        # 4 = FATAL: suppress ORT's multi-line native dump for the known ALL-pass
        # failure; the Python exception is caught and reported below instead.
        so.log_severity_level = 4
        t0 = time.time()
        try:
            sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        except Exception as exc:
            last_exc = exc
            if level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL:
                _ORT_ALL_BROKEN = True
                log(
                    f"[warn] {path.name}: ORT_ENABLE_ALL failed ({str(exc)[:180]}); "
                    "falling back to ORT_ENABLE_BASIC"
                )
                continue
            raise
        level_name = {
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL: "all",
            ort.GraphOptimizationLevel.ORT_ENABLE_BASIC: "basic",
        }.get(level, str(level))
        return sess, time.time() - t0, level_name
    raise last_exc


def session_inputs(sess) -> dict:
    return {i.name: i for i in sess.get_inputs()}


def run_unet(
    sess,
    sample: np.ndarray,
    timestep: np.ndarray,
    ehs: np.ndarray,
    output_names=None,
    steer: dict | None = None,
):
    inputs = session_inputs(sess)
    steer = steer or {}
    unknown = sorted(set(steer) - set(inputs))
    if unknown:
        raise RuntimeError(f"steering tensors not in the session inputs: {unknown}")
    feed = {}
    for name, value in (
        ("sample", sample),
        ("timestep", timestep),
        ("encoder_hidden_states", ehs),
    ):
        if name in inputs:
            feed[name] = value
    # Every steering input must be supplied on every run.  Unspecified masks
    # and overrides default to zeros (the exact-identity blend).
    for name, meta in inputs.items():
        if not (name.startswith("attn_override_") or name.startswith("attn_mask_")):
            continue
        if name in steer:
            value = steer[name]
            want_dtype = np.float16 if meta.type == "tensor(float16)" else np.float32
            if value.dtype != want_dtype:
                raise RuntimeError(f"{name}: feed dtype {value.dtype} != {want_dtype}")
            if list(value.shape) != list(meta.shape):
                raise RuntimeError(f"{name}: feed shape {list(value.shape)} != {meta.shape}")
            feed[name] = value
        else:
            shape = [d if isinstance(d, int) else 1 for d in meta.shape]
            dtype = np.float16 if meta.type == "tensor(float16)" else np.float32
            feed[name] = np.zeros(shape, dtype=dtype)
    missing = [n for n in ("sample", "timestep", "encoder_hidden_states") if n not in feed]
    if missing:
        raise RuntimeError(f"UNet is missing expected inputs {missing}; has {list(inputs)}")
    names = output_names or [sess.get_outputs()[0].name]
    t0 = time.time()
    result = sess.run(names, feed)
    return result, time.time() - t0


ATTN_CHECK_WORKER = r'''#!/usr/bin/env python3
"""Fresh-process worker: expose raw softmax means + q/k for the verification.

Run as a subprocess so the 1.73 GB model load does not fight the parent's
onnxruntime session for address space.
"""
import json
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper


def value_info(name, elem, dims):
    vi = onnx.ValueInfoProto()
    vi.name = name
    tt = vi.type.tensor_type
    tt.elem_type = elem
    for d in dims:
        dim = tt.shape.dim.add()
        dim.dim_value = int(d)
    return vi


def main():
    probed, inputs_path, result_path, meta_json, threads = sys.argv[1:6]
    entries = json.loads(meta_json)
    tmp = probed + ".attn-check.tmp"
    model = onnx.load(probed)
    g = model.graph
    existing = {o.name for o in g.output}
    node_outputs = {o for n in g.node for o in n.output}
    raw_names = []
    for e in entries:
        raw_node = e["prefix"] + "/SoftmaxMeanRaw"
        raw_out = raw_node + "_output_0"
        raw_names.append(raw_out)
        if raw_out not in node_outputs:
            g.node.append(
                helper.make_node(
                    "ReduceMean", [e["softmax"]], [raw_out], name=raw_node,
                    axes=[0], keepdims=1,
                )
            )
            node_outputs.add(raw_out)
        if raw_out not in existing:
            g.output.append(value_info(raw_out, e["elem"], [1, e["res"] ** 2, 77]))
            existing.add(raw_out)

    first = entries[0]
    seq = first["res"] ** 2
    for name, dims in (
        (first["q"], [1, seq, first["channels"]]),
        (first["k"], [1, 77, first["channels"]]),
        (first["softmax"], [first["heads"], seq, 77]),
    ):
        if name not in existing:
            g.output.append(value_info(name, first["elem"], dims))
            existing.add(name)

    onnx.save(model, tmp)
    del model

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    so.log_severity_level = 4
    sess = ort.InferenceSession(tmp, so, providers=["CPUExecutionProvider"])

    with np.load(inputs_path) as z:
        feed = {
            "sample": z["sample"],
            "timestep": z["timestep"],
            "encoder_hidden_states": z["encoder_hidden_states"],
        }
    for meta in sess.get_inputs():
        if meta.name.startswith("attn_override_") or meta.name.startswith("attn_mask_"):
            dtype = np.float16 if meta.type == "tensor(float16)" else np.float32
            feed[meta.name] = np.zeros(meta.shape, dtype=dtype)

    names = [first["q"], first["k"], first["softmax"]] + raw_names
    try:
        vals = sess.run(names, feed)
        payload = {"q": vals[0], "k": vals[1], "softmax": vals[2]}
        for i, raw in enumerate(vals[3:]):
            payload[f"raw_{i:02d}"] = raw
        np.savez_compressed(result_path, **payload)
    finally:
        import os
        try:
            os.unlink(tmp)
        except OSError:
            pass


if __name__ == "__main__":
    main()
'''


def capture_attn_crosscheck(
    probed_path: Path,
    entries: list,
    sample: np.ndarray,
    timestep: np.ndarray,
    ehs: np.ndarray,
    latent_size: int,
    threads: int,
) -> dict:
    """Run the fresh-process raw-softmax/q/k probe and return its tensors."""
    script = CACHE / "attn_check_worker.py"
    script.write_text(ATTN_CHECK_WORKER, encoding="utf-8")
    inputs_path = CACHE / "attn-check-inputs.npz"
    result_path = CACHE / "attn-check-result.npz"
    np.savez_compressed(
        inputs_path, sample=sample, timestep=timestep, encoder_hidden_states=ehs
    )
    if result_path.exists():
        result_path.unlink()

    meta = []
    for e in entries:
        meta.append(
            {
                "label": e["label"],
                "prefix": e["_prefix"],
                "attn": e["attn"],
                "softmax": e["_softmax"],
                "q": e["q"],
                "k": e["k"],
                "heads": e["heads"],
                "channels": e["channels"],
                "res": max(1, e["res"] * latent_size // PIPELINE["latent"]),
                "elem": e["_attn_elem"],
            }
        )
    log(
        f"[verify] cross-checking {entries[0]['label']} q/k plus 16 raw softmax "
        f"means (fresh process) ..."
    )
    subprocess.run(
        [
            sys.executable,
            str(script),
            str(probed_path),
            str(inputs_path),
            str(result_path),
            json.dumps(meta, separators=(",", ":")),
            str(threads),
        ],
        check=True,
        cwd=str(ROOT),
    )
    with np.load(result_path) as z:
        return {
            "q": z["q"],
            "k": z["k"],
            "softmax": z["softmax"],
            "raw_means": [z[f"raw_{i:02d}"] for i in range(len(entries))],
        }


def compare_attn_crosscheck(
    captured: dict, entries: list, patched_zero: dict
) -> dict:
    entry = entries[0]
    q = captured["q"].astype(np.float32)
    k = captured["k"].astype(np.float32)
    softmax = captured["softmax"]
    raw_means = captured["raw_means"]
    b, s, c = q.shape
    h = entry["heads"]
    d = c // h
    if h * d != c:
        raise RuntimeError(f"head layout mismatch: {c} channels, {h} heads")

    # The export folds batch and heads into one axis: q/k are [B*H, S, D].
    # The mask Add is identically zero (ConstantOfShape(0) * 0), so the
    # NumPy softmax below is the same computation.
    qh = q.reshape(b, s, h, d).transpose(0, 2, 1, 3)
    kh = k.reshape(b, PIPELINE["maxSeq"], h, d).transpose(0, 2, 1, 3)
    logits = (qh @ kh.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(d))
    logits -= logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)
    numpy_attn = probs.mean(axis=1)  # [B, S, 77]

    ref = patched_zero[entry["attn"]].astype(np.float32)
    a = numpy_attn.ravel().astype(np.float64)
    r = ref.ravel().astype(np.float64)
    cos = float(np.dot(a, r) / (np.linalg.norm(a) * np.linalg.norm(r) + 1e-30))
    maxabs = float(np.abs(numpy_attn - ref).max())

    softmax_mean = softmax.astype(np.float32).mean(axis=0, keepdims=True)
    reduce_maxabs = float(np.abs(softmax_mean - ref).max())

    raw_diffs = {}
    for e, raw in zip(entries, raw_means):
        steered = patched_zero[e["attn"]]
        raw_diffs[e["label"]] = float(
            np.abs(raw.astype(np.float32) - steered.astype(np.float32)).max()
        )
    raw_maxabs = max(raw_diffs.values())
    log(
        f"[verify] {entry['label']} q/k NumPy vs attn: cosine {cos:.9f}, "
        f"max abs {maxabs:.3e}; Softmax mean vs attn: max abs {reduce_maxabs:.3e}"
    )
    log(f"[verify] zero-mask attn vs raw Softmax mean (all 16): max abs {raw_maxabs:.3e}")
    return {
        "label": entry["label"],
        "cos": cos,
        "maxabs": maxabs,
        "softmax_mean_maxabs": reduce_maxabs,
        "raw_mean_maxabs": raw_maxabs,
        "raw_mean_diffs": raw_diffs,
        "softmax_shape": list(softmax.shape),
        "q_shape": list(q.shape),
        "k_shape": list(k.shape),
        "mask_zero": True,
    }


def steer_feed_zeros(entries) -> dict:
    feed = {}
    for e in entries:
        shape, mask_shape = steer_shapes(e)
        feed[e["override"]] = np.zeros(shape, dtype=np.float16)
        feed[e["mask"]] = np.zeros(mask_shape, dtype=np.float16)
    return feed


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def verify_active_steer(entries, sess, sample, timestep, ehs, patched, latent_size):
    """Mask one 8x8 block of layer 0 and prove the override reaches the output."""
    e = entries[0]
    res = max(1, e["res"] * latent_size // PIPELINE["latent"])
    s = res * res
    base = patched[e["attn"]][0].astype(np.float32)  # [S, 77], zero-mask mean
    token_pos = 1
    override = base.copy()
    override[:, token_pos] *= 3.0
    override /= override.sum(axis=1, keepdims=True)
    override16 = override.astype(np.float16)[None]
    if not np.isfinite(override16).all():
        raise RuntimeError("active-mask override contains non-finite values")

    mask = np.zeros((1, s, 1), dtype=np.float16)
    block = 8
    y0 = x0 = 4
    if res < y0 + block:
        y0 = x0 = 0
    for y in range(y0, y0 + block):
        for x in range(x0, x0 + block):
            mask[0, y * res + x, 0] = 1.0
    masked = mask[0, :, 0].astype(bool)

    feed = steer_feed_zeros(entries)
    feed[e["override"]] = override16
    feed[e["mask"]] = mask
    probe_names = [x["attn"] for x in entries]
    vals, elapsed = run_unet(
        sess, sample, timestep, ehs, ["out_sample"] + probe_names, steer=feed
    )
    active = dict(zip(["out_sample"] + probe_names, vals))

    act_attn = active[e["attn"]][0].astype(np.float32)
    zero_attn = patched[e["attn"]][0].astype(np.float32)
    ov = override16.astype(np.float32)[0]
    cos = _cosine(act_attn[masked], ov[masked])
    maxdiff = float(np.abs(act_attn[masked] - ov[masked]).max())
    row_sums = act_attn[masked].sum(axis=-1)
    if (~masked).any():
        unmasked_diff = float(np.abs(act_attn[~masked] - zero_attn[~masked]).max())
    else:
        unmasked_diff = 0.0
    override_row_sums = override16.astype(np.float32)[0].sum(axis=-1)

    out_zero = patched["out_sample"].astype(np.float32)
    out_active = active["out_sample"].astype(np.float32)
    d_eps = np.abs(out_active - out_zero)
    eps_max = float(d_eps.max())
    eps_mean = float(d_eps.mean())
    eps_changed = float((d_eps > 0).mean())

    log(
        f"[verify] active mask: layer {e['label']}, {int(masked.sum())} sites, "
        f"token {token_pos}; attn vs override cosine {cos:.9f}, max abs {maxdiff:.3e}"
    )
    log(
        f"[verify] active mask: masked row sums [{row_sums.min():.6f}, {row_sums.max():.6f}], "
        f"unmasked max abs diff {unmasked_diff:.3e}, "
        f"override row sums [{override_row_sums.min():.6f}, {override_row_sums.max():.6f}]"
    )
    log(
        f"[verify] active mask: out_sample delta max {eps_max:.3e}, mean {eps_mean:.3e}, "
        f"changed {eps_changed * 100:.1f}% ({elapsed:.2f}s)"
    )

    pixel = None
    try:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.intra_op_num_threads = 8
        so.log_severity_level = 3
        vae = ort.InferenceSession(
            str(MODELS / "vae_decoder.onnx"), so, providers=["CPUExecutionProvider"]
        )
        vae_in = {i.name for i in vae.get_inputs()}
        vae_name = "latent_sample" if "latent_sample" in vae_in else list(vae_in)[0]

        def decode(eps):
            # The UNet input is x_t / sqrt(sigma^2 + 1), so invert that scaling
            # before the x0 update and the VAE's 0.18215 latent scaling.
            x_t = sample * math.sqrt(PIPELINE["sigma"] ** 2 + 1.0)
            x0 = x_t - PIPELINE["sigma"] * eps
            latent = (x0 / PIPELINE["vaeScaling"]).astype(np.float32)
            img = vae.run(None, {vae_name: latent})[0]
            if img.ndim == 4:
                img = img[0]
            return np.transpose(img, (1, 2, 0)).astype(np.float32)

        img_zero = decode(out_zero)
        img_active = decode(out_active)
        dpx = np.abs(img_active - img_zero)
        pixel = {
            "max": float(dpx.max()),
            "mean": float(dpx.mean()),
            "changed": float((dpx > 1.0 / 255.0).mean()),
            "shape": list(img_zero.shape),
        }
        log(
            f"[verify] active mask: decoded pixel delta max {pixel['max']:.4f}, "
            f"mean {pixel['mean']:.4f} (0..2 range), "
            f"{pixel['changed'] * 100:.1f}% pixels > 1/255"
        )
    except Exception as exc:
        log(f"[warn] pixel delta skipped: {type(exc).__name__}: {exc}")

    return {
        "layer": e["label"],
        "index": e["index"],
        "res": res,
        "block": block,
        "y0": y0,
        "x0": x0,
        "token_pos": token_pos,
        "sites": int(masked.sum()),
        "attn_cos": cos,
        "attn_maxabs": maxdiff,
        "row_sum_min": float(row_sums.min()),
        "row_sum_max": float(row_sums.max()),
        "override_row_sum_min": float(override_row_sums.min()),
        "override_row_sum_max": float(override_row_sums.max()),
        "unmasked_maxabs": unmasked_diff,
        "eps_max": eps_max,
        "eps_mean": eps_mean,
        "eps_changed": eps_changed,
        "pixel": pixel,
        "elapsed": elapsed,
    }


def capture_pre_steer_baseline(path: Path, threads: int, latent_size: int) -> None:
    """Cache out_sample + 16 attn means of an attn/v-probed model before patching.

    This makes the in-place upgrade prove the zero-mask identity against the
    actual pre-steering model.  The cache also makes later re-runs reproducible.
    """
    steer_cache = CACHE / "unet-steer-baseline.npz"
    baseline_cache = CACHE / "unet-baseline.npz"

    if baseline_cache.exists():
        with np.load(baseline_cache) as z:
            if int(z["latent_size"][0]) != latent_size:
                raise RuntimeError("cached baseline latent size mismatch")
            sample = z["sample"]
            timestep = z["timestep"]
            ehs = z["encoder_hidden_states"]
    else:
        rng = np.random.default_rng(0)
        sample = rng.standard_normal((1, 4, latent_size, latent_size), dtype=np.float32)
        ehs = rng.standard_normal((1, PIPELINE["maxSeq"], 1024), dtype=np.float32)
        timestep = np.array([PIPELINE["timestep"]], dtype=np.int64)

    if steer_cache.exists():
        try:
            with np.load(steer_cache) as z:
                if (
                    int(z["latent_size"][0]) == latent_size
                    and np.array_equal(z["sample"], sample)
                    and np.array_equal(z["encoder_hidden_states"], ehs)
                    and np.array_equal(z["timestep"], timestep)
                ):
                    log(f"[verify] reusing pre-steering baseline {steer_cache.name}")
                    return
        except Exception:
            pass

    log(f"[verify] capturing pre-steering baseline from {path.name} ...")
    model = onnx.load(str(path))
    entries = build_probe_metadata(model)
    del model

    sess, _, _ = make_session(path, threads)
    attn_names = [e["attn"] for e in entries]
    vals, elapsed = run_unet(sess, sample, timestep, ehs, ["out_sample"] + attn_names)
    out_sample = vals[0]
    payload = {
        "sample": sample,
        "timestep": timestep,
        "encoder_hidden_states": ehs,
        "out_sample": out_sample,
        "attn_names": np.array(attn_names),
        "latent_size": np.array([latent_size], dtype=np.int64),
    }
    for e, attn in zip(entries, vals[1:]):
        payload[f"attn_{e['index']:02d}"] = attn
    np.savez_compressed(steer_cache, **payload)
    log(
        f"[verify] captured baseline in {elapsed:.2f}s -> {steer_cache.name} "
        f"(out_sample {tuple(out_sample.shape)}, 16 attn means)"
    )


def verify(entries, original_path: Path, probed_path: Path, threads: int, latent_size: int):
    import onnxruntime as ort  # noqa: F401  (fail early if unavailable)

    cache_path = CACHE / "unet-baseline.npz"
    baseline = None
    baseline_source = None
    original_time = None
    load_original = None
    original_opt = None

    # Pick inputs first.  If the original model is gone, reuse the exact cached
    # baseline inputs so a re-run reproduces the original comparison.
    if original_path.exists():
        rng = np.random.default_rng(0)
        sample = rng.standard_normal((1, 4, latent_size, latent_size), dtype=np.float32)
        ehs = rng.standard_normal((1, PIPELINE["maxSeq"], 1024), dtype=np.float32)
        timestep = np.array([PIPELINE["timestep"]], dtype=np.int64)
    elif cache_path.exists():
        with np.load(cache_path) as z:
            cached_size = int(z["latent_size"][0]) if "latent_size" in z else latent_size
            if cached_size != latent_size:
                raise RuntimeError(
                    f"cached baseline is {cached_size}x{cached_size}, "
                    f"requested {latent_size}x{latent_size}"
                )
            sample = z["sample"]
            timestep = z["timestep"]
            ehs = z["encoder_hidden_states"]
            baseline = z["out_sample"]
        baseline_source = "cached baseline from original model"
        log("[verify] original model absent; using cached baseline output")
    else:
        rng = np.random.default_rng(0)
        sample = rng.standard_normal((1, 4, latent_size, latent_size), dtype=np.float32)
        ehs = rng.standard_normal((1, PIPELINE["maxSeq"], 1024), dtype=np.float32)
        timestep = np.array([PIPELINE["timestep"]], dtype=np.int64)
        log("[warn] no original model and no cached baseline; skipping equivalence check")

    log(f"[verify] creating patched session (latent {latent_size}x{latent_size}) ...")
    captured = capture_attn_crosscheck(
        probed_path, entries, sample, timestep, ehs, latent_size, threads
    )
    probed_sess, probed_load, probed_opt = make_session(probed_path, threads)
    sess_inputs = session_inputs(probed_sess)
    probe_names = []
    for e in entries:
        probe_names.extend([e["attn"], e["v"]])
    probe_names = list(dict.fromkeys(probe_names))
    log(f"[verify] running patched UNet zero-mask ({len(probe_names) + 1} outputs) ...")
    patched_vals, patched_time = run_unet(
        probed_sess, sample, timestep, ehs, ["out_sample"] + probe_names
    )
    patched = dict(zip(["out_sample"] + probe_names, patched_vals))
    out_sample = patched["out_sample"]

    # The browser always feeds all 32 steering tensors; verify the exact names,
    # dtypes and shapes from the live session.
    steer_stats = []
    for e in entries:
        shape, mask_shape = steer_shapes(e)
        for slot, name, dims in (
            ("override", e["override"], shape),
            ("mask", e["mask"], mask_shape),
        ):
            meta = sess_inputs.get(name)
            if meta is None:
                raise RuntimeError(f"{e['label']}: missing session input {name!r}")
            got_dims = [d if isinstance(d, int) else str(d) for d in meta.shape]
            if got_dims != list(dims):
                raise RuntimeError(f"{name}: session shape {got_dims} != {list(dims)}")
            want = "tensor(float16)" if e["steer_dtype"] == "float16" else "tensor(float32)"
            if meta.type != want:
                raise RuntimeError(f"{name}: session dtype {meta.type} != {want}")
            steer_stats.append(
                {
                    "index": e["index"],
                    "label": e["label"],
                    "slot": slot,
                    "name": name,
                    "shape": list(dims),
                    "dtype": e["steer_dtype"],
                    "session_type": meta.type,
                }
            )

    failures = []
    row_err_min = None
    row_err_max = None
    row_err_absmax = 0.0
    probe_stats = []
    for e in entries:
        res_at_size = max(1, e["res"] * latent_size // PIPELINE["latent"])
        attn = patched[e["attn"]]
        expected_shape = (1, res_at_size * res_at_size, PIPELINE["maxSeq"])
        if tuple(attn.shape) != expected_shape:
            failures.append(f"{e['label']} attn: shape {tuple(attn.shape)} != {expected_shape}")
        if str(attn.dtype) != e["attn_dtype"]:
            failures.append(
                f"{e['label']} attn: dtype {attn.dtype} != {e['attn_dtype']}"
            )
        if not np.isfinite(attn).all():
            failures.append(f"{e['label']} attn: non-finite values")
        err = attn.astype(np.float32).sum(axis=-1) - 1.0
        row_err_min = float(err.min()) if row_err_min is None else min(row_err_min, float(err.min()))
        row_err_max = float(err.max()) if row_err_max is None else max(row_err_max, float(err.max()))
        row_err_absmax = max(row_err_absmax, float(np.abs(err).max()))
        probe_stats.append(
            {
                "index": e["index"],
                "label": e["label"],
                "slot": "attn",
                "name": e["attn"],
                "shape": list(attn.shape),
                "dtype": str(attn.dtype),
                "bytes": int(attn.nbytes),
            }
        )

        v = patched[e["v"]]
        expected_v = (1, PIPELINE["maxSeq"], e["channels"])
        if tuple(v.shape) != expected_v:
            failures.append(f"{e['label']} v: shape {tuple(v.shape)} != {expected_v}")
        if str(v.dtype) != e["v_dtype"]:
            failures.append(f"{e['label']} v: dtype {v.dtype} != {e['v_dtype']}")
        if not np.isfinite(v).all():
            failures.append(f"{e['label']} v: non-finite values")
        probe_stats.append(
            {
                "index": e["index"],
                "label": e["label"],
                "slot": "v",
                "name": e["v"],
                "shape": list(v.shape),
                "dtype": str(v.dtype),
                "bytes": int(v.nbytes),
            }
        )

    if row_err_absmax > 1e-2:
        failures.append(f"attention row sums deviate too much: max abs {row_err_absmax}")
    probe_bytes = int(sum(patched[n].nbytes for n in probe_names))

    if tuple(out_sample.shape) != (1, 4, latent_size, latent_size):
        failures.append(f"out_sample shape {tuple(out_sample.shape)}")
    if not np.isfinite(out_sample).all():
        failures.append("out_sample contains non-finite values")

    log(
        f"[verify] patched run: {patched_time:.2f}s, out_sample {tuple(out_sample.shape)} "
        f"{out_sample.dtype}; 32 probes = {probe_bytes:,} bytes"
    )
    log(
        f"[verify] attn row-sum error: min {row_err_min:.3e}, max {row_err_max:.3e}, "
        f"max abs {row_err_absmax:.3e}"
    )
    log(
        f"[verify] 32 steering inputs present: 16 override + 16 mask, "
        f"dtype {entries[0]['steer_dtype']}"
    )

    # Zero-mask identity against the pre-steering model, when its cached outputs
    # are available (captured automatically during an in-place upgrade).
    pre_steer = None
    steer_cache = CACHE / "unet-steer-baseline.npz"
    if steer_cache.exists():
        try:
            with np.load(steer_cache) as z:
                cache_ok = (
                    int(z["latent_size"][0]) == latent_size
                    and np.array_equal(z["sample"], sample)
                    and np.array_equal(z["encoder_hidden_states"], ehs)
                    and np.array_equal(z["timestep"], timestep)
                )
                if cache_ok:
                    cached_out = z["out_sample"]
                    out_max = float(
                        np.abs(out_sample.astype(np.float32) - cached_out.astype(np.float32)).max()
                    )
                    per_layer = {}
                    for e in entries:
                        key = f"attn_{e['index']:02d}"
                        if key not in z:
                            cache_ok = False
                            break
                        cached = z[key]
                        if tuple(cached.shape) != tuple(patched[e["attn"]].shape):
                            cache_ok = False
                            break
                        per_layer[e["label"]] = float(
                            np.abs(
                                patched[e["attn"]].astype(np.float32)
                                - cached.astype(np.float32)
                            ).max()
                        )
                    if cache_ok:
                        pre_steer = {
                            "out_sample_maxabs": out_max,
                            "attn_maxabs": max(per_layer.values()),
                            "attn_per_layer": per_layer,
                        }
                        log(
                            f"[verify] zero-mask vs pre-steering model: out_sample max abs "
                            f"{out_max:.3e}, attn max abs {pre_steer['attn_maxabs']:.3e}"
                        )
                        if out_max > 1e-6:
                            failures.append(
                                f"zero-mask out_sample differs from pre-steering: {out_max}"
                            )
                        if pre_steer["attn_maxabs"] > 0.0:
                            failures.append(
                                "zero-mask attn differs from pre-steering mean: "
                                f"{pre_steer['attn_maxabs']}"
                            )
        except Exception as exc:
            log(f"[warn] pre-steering baseline comparison skipped: {type(exc).__name__}: {exc}")

    # Active-mask steering test (layer 0, 8x8 block, token position 1).
    active = verify_active_steer(
        entries, probed_sess, sample, timestep, ehs, patched, latent_size
    )
    if active["attn_cos"] < 0.9999:
        failures.append(f"active-mask attn cosine too low: {active['attn_cos']}")
    if active["attn_maxabs"] > 2e-3:
        failures.append(f"active-mask attn max abs too high: {active['attn_maxabs']}")
    if active["unmasked_maxabs"] > 0.0:
        failures.append(
            f"active-mask unmasked sites changed: {active['unmasked_maxabs']}"
        )
    if abs(active["row_sum_min"] - 1.0) > 2e-3 or abs(active["row_sum_max"] - 1.0) > 2e-3:
        failures.append(
            f"active-mask rows do not sum to 1: "
            f"[{active['row_sum_min']}, {active['row_sum_max']}]"
        )
    if active["eps_max"] <= 0.0:
        failures.append("active mask did not change out_sample")

    # Original / cached baseline run.
    if original_path.exists():
        log("[verify] creating original session for baseline ...")
        orig_sess, load_original, original_opt = make_session(original_path, threads)
        log("[verify] running original UNet ...")
        vals, original_time = run_unet(orig_sess, sample, timestep, ehs, ["out_sample"])
        baseline = vals[0]
        baseline_source = "original model, same process"
        np.savez_compressed(
            cache_path,
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=ehs,
            out_sample=baseline,
            latent_size=np.array([latent_size], dtype=np.int64),
        )
        log(f"[verify] original run: {original_time:.2f}s")
        del orig_sess

    similarity = None
    max_abs = None
    mean_abs = None
    if baseline is not None:
        similarity = _cosine(out_sample, baseline)
        diff = np.abs(out_sample.astype(np.float64) - baseline.astype(np.float64))
        max_abs = float(diff.max())
        mean_abs = float(diff.mean())
        log(
            f"[verify] out_sample cosine {similarity:.10f}, "
            f"max abs diff {max_abs:.3e}, mean abs diff {mean_abs:.3e}"
        )
        if similarity < 0.9999:
            failures.append(f"out_sample cosine similarity too low: {similarity}")

    # Free the UNet session before building the q/k comparison.
    del probed_sess
    import gc

    gc.collect()

    crosscheck = compare_attn_crosscheck(captured, entries, patched)
    if crosscheck["cos"] < 0.9999:
        failures.append(f"attention cross-check cosine too low: {crosscheck['cos']}")
    if crosscheck["maxabs"] > 1e-3:
        failures.append(f"attention cross-check max abs too high: {crosscheck['maxabs']}")
    if crosscheck["softmax_mean_maxabs"] > 1e-3:
        failures.append(
            f"ReduceMean vs Softmax mean too high: {crosscheck['softmax_mean_maxabs']}"
        )
    if crosscheck["raw_mean_maxabs"] > 0.0:
        failures.append(
            f"zero-mask attn != raw Softmax mean: {crosscheck['raw_mean_maxabs']}"
        )

    if failures:
        raise RuntimeError("verification failed:\n  " + "\n  ".join(failures))

    return {
        "latent_size": latent_size,
        "sample": sample,
        "timestep": timestep,
        "encoder_hidden_states": ehs,
        "patched": patched,
        "probe_stats": probe_stats,
        "probe_bytes": probe_bytes,
        "steer_stats": steer_stats,
        "pre_steer": pre_steer,
        "active": active,
        "attn_row_err_min": row_err_min,
        "attn_row_err_max": row_err_max,
        "attn_row_err_absmax": row_err_absmax,
        "crosscheck": crosscheck,
        "patched_time": patched_time,
        "probed_load_time": probed_load,
        "probed_opt_level": probed_opt,
        "original_time": original_time,
        "original_load_time": load_original,
        "original_opt_level": original_opt,
        "similarity": similarity,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "baseline_source": baseline_source,
        "out_sample_shape": list(out_sample.shape),
        "out_sample_dtype": str(out_sample.dtype),
        "ort_all_broken": _ORT_ALL_BROKEN,
    }


# ---------------------------------------------------------------------------
# Manifest and docs
# ---------------------------------------------------------------------------


def write_manifest(entries, verified: dict) -> Path:
    layers = []
    for e in entries:
        layers.append(
            {
                "index": e["index"],
                "key": e["key"],
                "label": e["label"],
                "block": e["block"],
                "res": e["res"],
                "heads": e["heads"],
                "channels": e["channels"],
                "attn": e["attn"],
                "attnDtype": e["attn_dtype"],
                "v": e["v"],
                "vdtype": e["v_dtype"],
                "override": e["override"],
                "mask": e["mask"],
                "steerDtype": e["steer_dtype"],
            }
        )

    def size(rel: str) -> int:
        return (MODELS / rel).stat().st_size

    manifest = {
        "version": 1,
        "pipeline": PIPELINE,
        "models": {
            "textEncoder": {
                "path": "text_encoder.onnx",
                "bytes": size("text_encoder.onnx"),
                "input": "input_ids",
                "output": "last_hidden_state",
            },
            "unet": {
                "path": "unet-probed.onnx",
                "bytes": size("unet-probed.onnx"),
            },
            "vaeDecoder": {
                "path": "vae_decoder.onnx",
                "bytes": size("vae_decoder.onnx"),
                "input": "latent_sample",
                "output": "sample",
            },
            "tokenizer": {
                "vocab": "tokenizer/vocab.json",
                "merges": "tokenizer/merges.txt",
            },
        },
        "layers": layers,
    }
    path = MODELS / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"[manifest] wrote {path}")
    return path


def _fmt(x):
    if x is None:
        return "n/a"
    return f"{x:.6g}"


def write_docs(entries, verified: dict, manifest_path: Path, reference_note: str) -> None:
    doc = DOCS / "probe-contract.md"
    lines = []
    add = lines.append
    total_bytes = verified["probe_bytes"]
    attn_bytes = sum(s["bytes"] for s in verified["probe_stats"] if s["slot"] == "attn")
    v_bytes = sum(s["bytes"] for s in verified["probe_stats"] if s["slot"] == "v")
    cross = verified["crosscheck"]
    add("# SD-Turbo UNet probe contract")
    add("")
    add("Generated by `scripts/prepare_models.py`. This file describes the exact tensor")
    add("contract exposed by `public/models/unet-probed.onnx`; `public/models/manifest.json`")
    add("is the machine-readable version consumed by the web app.")
    add("")
    add("## Source")
    add("")
    add("- Weights: `schmuell/sd-turbo-ort-web` on Hugging Face (`resolve/main/`).")
    add("- Original UNet: `unet/model.onnx` (1,733,430,199 bytes), fp16 internals.")
    add("- The cross-attention in this export is **not** fused: there are no")
    add("  `com.microsoft.MultiHeadAttention` nodes. Each layer is an explicit")
    add("  MatMul -> Reshape -> q@k.T -> scale -> Softmax -> @v chain in fp16.")
    add("  `num_heads` is read from the scalar reshape constant and cross-checked")
    add("  against the `1/sqrt(head_dim)` scale (0.125 => head_dim 64).")
    add("- Patch: for each of the 16 cross-attention blocks, insert a `ReduceMean`")
    add("  node on `.../attn2/Softmax_output_0` and expose the 16 results plus the")
    add("  existing 16 `to_v` tensors. q and k are **not** graph outputs.")
    add("- Steering patch: each block also gets an fp16 blend between its Softmax and")
    add("  both consumers (the value-path `Cast` and the probe `ReduceMean`), plus two")
    add("  graph inputs. Broadcasting uses `Mul` against a constant `[H,1,1]` ones")
    add("  tensor, **not** `Expand`/`Tile`, so the blend stays inside the ORT WebGPU")
    add("  execution provider. See [In-graph attention steering](#in-graph-attention-steering).")
    add("")
    add("### Important layout note")
    add("")
    add("In this export the Softmax tensor is `[batch*heads, S, 77]`")
    add("(at batch 1: `[heads, S, 77]`), not `[batch, heads, S, 77]`: batch and")
    add("heads are folded into axis 0. With the pipeline's fixed batch of 1,")
    add("`ReduceMean(axes=[0], keepdims=1)` is exactly the head average and yields")
    add("`[1, S, 77]`. The originally proposed `axes=[1]` would average over")
    add("spatial tokens instead of heads and is wrong for this graph. If batch > 1")
    add("is ever needed, insert a Reshape to `[B, H, S, 77]` and reduce axis 1.")
    add("")
    add("The steering blend operates in the same `[heads, S, 77]` layout. The mask")
    add("and override inputs are `[1, S, 1]` / `[1, S, 77]` and are broadcast over")
    add("heads with `Mul` against a constant `[H, 1, 1]` ones tensor.")
    add("")
    add("- Weights are untouched. The steering patch adds six nodes and two tiny")
    add("  fp16 initializers per layer, 32 graph inputs, and re-points the value")
    add("  `Cast` and the probe `ReduceMean` at the blend output. The Softmax, q/k/v")
    add("  MatMuls and all other attention math are unchanged.")
    add("")
    add("## Pipeline constants")
    add("")
    add("| key | value |")
    add("|---|---|")
    for k, v in PIPELINE.items():
        add(f"| `{k}` | {v} |")
    add("")
    add("## UNet interface")
    add("")
    add("| tensor | direction | dtype | shape |")
    add("|---|---|---|---|")
    add("| `sample` | input | float32 | `[batch, 4, 64, 64]` (free H/W) |")
    add("| `timestep` | input | int64 | `[1]` |")
    add("| `encoder_hidden_states` | input | float32 | `[batch, 77, 1024]` |")
    add("| `attn_override_00` … `attn_override_15` | input | float16 | `[1, res*res, 77]` (one per layer) |")
    add("| `attn_mask_00` … `attn_mask_15` | input | float16 | `[1, res*res, 1]` (one per layer) |")
    add("| `out_sample` | output | float32 | `[batch, 4, 64, 64]` |")
    add("")
    add("`out_sample` is the epsilon prediction of the SD-Turbo UNet. All 32 steering")
    add("inputs must be supplied on every UNet run; feed zeros for layers that are not")
    add("being steered (zero masks are the exact identity).")
    add("")
    add("## Cross-attention probe layers")
    add("")
    add("Execution order (index 0 is applied to the highest-resolution down block;")
    add("`res` is the spatial resolution of the queries).")
    add("")
    add("| # | label | block | res | heads | channels | head_dim | attn dtype | v dtype |")
    add("|---|---|---|---|---|---|---|---|---|")
    for e in entries:
        head_dim = e["channels"] // e["heads"] if e["heads"] else 0
        add(
            f"| {e['index']} | `{e['label']}` | {e['block']} | {e['res']} | {e['heads']} | "
            f"{e['channels']} | {head_dim} | {e['attn_dtype']} | {e['v_dtype']} |"
        )
    add("")
    add("### Exact probe output names")
    add("")
    add("The names below are the producer node outputs verbatim. They are also the")
    add("names returned by onnxruntime and the values of `attn`/`v` in the manifest.")
    add("")
    add("| # | label | attn tensor | v tensor |")
    add("|---|---|---|---|")
    for e in entries:
        add(f"| {e['index']} | `{e['label']}` | `{e['attn']}` | `{e['v']}` |")
    add("")
    add("Probe shapes (at the 64x64 latent):")
    add("")
    add("- `attn`: `[1, res*res, 77]` — head-averaged **edited** attention")
    add("  (`new_attn`), rows sum to 1.")
    add("- `v`: `[1, 77, channels]` — value vectors, one per text token.")
    add("- dtype: `float16` for both (the graph is fp16 internally; `out_sample` is")
    add("  cast to float32). The attention Softmax is fp16 in this export, so the")
    add("  ReduceMean output is fp16, not float32.")
    add("")
    add("## In-graph attention steering")
    add("")
    add("Each of the 16 layers has a pair of graph inputs. The override is the full")
    add("77-token attention row to paint with; the mask marks the spatial sites where")
    add("the softmax is replaced (0 = keep the model's attention, 1 = use the")
    add("override).")
    add("")
    add("| # | label | heads | S = res*res | override input | mask input | dtype | shapes |")
    add("|---|---|---|---|---|---|---|---|")
    for e in entries:
        s = e["res"] * e["res"]
        add(
            f"| {e['index']} | `{e['label']}` | {e['heads']} | {s} | `{e['override']}` | "
            f"`{e['mask']}` | {e['steer_dtype']} | `[1,{s},77]`, `[1,{s},1]` |"
        )
    add("")
    add("The blend is inserted after `.../attn2/Softmax_output_0` and its output")
    add("`.../attn2/Steer/Add_output_0` feeds both the value-path `Cast` and the")
    add("existing `ReduceMean` probe. The probe output name is unchanged, so `attn`")
    add("is now the head mean of the **edited** attention.")
    add("")
    add("```text")
    add("maskH     = Mul(mask, ones[H,1,1])        # broadcast over heads")
    add("overrideH = Mul(override, ones[H,1,1])    # broadcast over heads")
    add("inv       = Sub(ones[1,1,1], maskH)")
    add("keep      = Mul(softmax, inv)")
    add("paint     = Mul(overrideH, maskH)")
    add("new_attn  = Add(keep, paint)              # [H,S,77] fp16")
    add("```")
    add("")
    add("All steering tensors, constants and nodes use the Softmax dtype (`float16`).")
    add("The two broadcast expansions use `Mul` against an fp16 `[H,1,1]` ones")
    add("initializer, not `Expand` or `Tile`.")
    add("")
    add("### WebGPU execution check")
    add("")
    add("The exact blend subgraph was executed in headless Edge (Chromium) on an")
    add("NVIDIA RTX 4070 with `onnxruntime-web` 1.23.0:")
    add("")
    add("- ORT reported `All nodes placed on [WebGpuExecutionProvider]. Number of")
    add("  nodes: 7` for the six blend nodes plus `ReduceMean`; no CPU assignment")
    add("  or fallback warning was emitted.")
    add("- ORT generated fp16 WGSL shaders for `Mul`, `Sub`, `Add` and `ReduceMean`")
    add("  (including the broadcast-index path for the `[H,1,1]` ones multiply).")
    add("- Zero-mask blend output was bit-identical to the fp16 Softmax input; the")
    add("  post-blend head mean matched the expected value to within 1.8e-6 (about")
    add("  one fp16 ulp).")
    add("")
    add("This test uses a reduced `[5,6,77]` blend graph, but the new ops and dtypes")
    add("are identical to the ones inserted into the UNet; the rest of the UNet was")
    add("already executing on WebGPU.")
    add("")
    add("### Zero-mask identity guarantee")
    add("")
    add("With `mask = 0` and `override = 0` every layer computes")
    add("`new_attn = softmax * 1 + override * 0`, which is bit-identical to the")
    add("un-steered Softmax. `out_sample` and every `attn` probe therefore equal the")
    add("pre-steering model exactly. The browser should allocate zero-filled masks and")
    add("overrides and send all 32 tensors on every run.")
    add("")
    add("### Browser-side formula")
    add("")
    add("For each layer and spatial site `s`:")
    add("")
    add("```text")
    add("new[s, t] = (1 - mask[s]) * softmax[s, t] + mask[s] * override[s, t]")
    add("attn[s, t] = mean_over_heads(new[s, t])")
    add("```")
    add("")
    add("`mask` is painted as a `res x res` grid and flattened row-major to")
    add("`[1, res*res, 1]`. `override` is a normalized 77-token row, so masked sites")
    add("keep their attention row sum at 1. The returned `attn` probe is already the")
    add("post-blend head mean; the browser does not need to re-apply the blend to it.")
    add("")
    add("Masks are expected to be in `[0, 1]` and overrides finite. A non-finite")
    add("override would break the zero-mask identity (`0 * Inf`/`NaN` is not 0), so")
    add("the UI should clamp painted values and always send finite rows.")
    add("")
    add("## Verification")
    add("")
    add(f"- Latent size used: `{verified['latent_size']}x{verified['latent_size']}`")
    add(f"- Patched UNet forward: **{verified['patched_time']:.2f} s**")
    if verified["original_time"] is not None:
        add(f"- Original UNet forward: **{verified['original_time']:.2f} s**")
    add(f"- Patched session load: {verified['probed_load_time']:.2f} s")
    add(
        "- onnxruntime graph optimization level: "
        f"`{verified['probed_opt_level']}`"
        + (
            " (ORT 1.27's `all` optimizer crashes on the graph's pre-fused "
            "`SimplifiedLayerNormFusion` nodes, so `basic` is the highest usable level)"
            if verified.get("ort_all_broken")
            else ""
        )
    )
    add(f"- `out_sample` shape: `{verified['out_sample_shape']}`, dtype `{verified['out_sample_dtype']}`")
    add("- Probe outputs: 16/16 attn + 16/16 v present, finite, expected dtype and shapes")
    add(
        f"- Attention row-sum error (sum over the 77 tokens, minus 1): "
        f"min **{_fmt(verified['attn_row_err_min'])}**, "
        f"max **{_fmt(verified['attn_row_err_max'])}**, "
        f"max abs **{_fmt(verified['attn_row_err_absmax'])}**"
    )
    steer_stats = verified.get("steer_stats") or []
    if steer_stats:
        add(
            f"- Steering inputs: **{len(steer_stats)}/32** present in the live session "
            f"(16 override + 16 mask), dtype "
            f"`{steer_stats[0]['dtype']}`, expected shapes"
        )
    if verified["similarity"] is not None:
        add(f"- Baseline: {verified['baseline_source']}")
        add(f"- `out_sample` cosine similarity vs original: **{verified['similarity']:.10f}**")
        add(f"- `out_sample` max abs difference: **{verified['max_abs_diff']:.3e}**")
        add(f"- `out_sample` mean abs difference: {verified['mean_abs_diff']:.3e}")
    else:
        add("- Equivalence check vs original: SKIPPED (no original model or cached baseline)")
    pre = verified.get("pre_steer")
    if pre:
        add("")
        add("### Zero-mask identity vs pre-steering model")
        add("")
        add("Same deterministic inputs, all masks and overrides zero:")
        add("")
        add(f"- `out_sample` max abs difference: **{pre['out_sample_maxabs']:.3e}** "
            f"(cosine 1.0)")
        add(f"- `attn` max abs difference over all 16 layers: **{pre['attn_maxabs']:.3e}**")
        worst = max(pre["attn_per_layer"], key=pre["attn_per_layer"].get)
        add(f"- worst layer: `{worst}` ({pre['attn_per_layer'][worst]:.3e})")
    cross = verified["crosscheck"]
    if cross.get("raw_mean_maxabs") is not None:
        add(f"- Zero-mask `attn` vs raw `ReduceMean(Softmax)` in a temporary unsteered "
            f"model: max abs **{cross['raw_mean_maxabs']:.3e}** (all 16 layers)")
    active = verified.get("active")
    if active:
        add("")
        add("### Active-mask steering test")
        add("")
        add(f"- Layer `{active['layer']}` (index {active['index']}), "
            f"{active['block']}x{active['block']} mask block at "
            f"({active['y0']},{active['x0']}), {active['sites']} sites")
        add(f"- Override: full base row with token position {active['token_pos']} "
            f"multiplied by 3, renormalized over 77")
        add(f"- Masked `attn` vs override mean: cosine **{active['attn_cos']:.9f}**, "
            f"max abs **{active['attn_maxabs']:.3e}**")
        add(f"- Masked row sums: min **{active['row_sum_min']:.6f}**, "
            f"max **{active['row_sum_max']:.6f}**; override row sums "
            f"[{active['override_row_sum_min']:.6f}, {active['override_row_sum_max']:.6f}]")
        add(f"- Unmasked sites vs zero-mask run: max abs **{active['unmasked_maxabs']:.3e}**")
        add(f"- `out_sample` delta: max **{active['eps_max']:.3e}**, "
            f"mean **{active['eps_mean']:.3e}**, "
            f"{active['eps_changed'] * 100:.1f}% of values changed")
        if active.get("pixel"):
            px = active["pixel"]
            add(f"- VAE-decoded image delta (`x_t = sample*sqrt(sigma^2+1)`, "
                f"`x0 = x_t - sigma*eps`): max **{px['max']:.4f}**, "
                f"mean **{px['mean']:.4f}** on a 0..2 scale; "
                f"{px['changed'] * 100:.1f}% of pixels moved by more than 1/255")
    add("")
    add("### Head-axis cross-check")
    add("")
    add(f"- Layer: `{cross['label']}`")
    add(f"- q shape `{cross['q_shape']}`, k shape `{cross['k_shape']}`, "
        f"Softmax shape `{cross['softmax_shape']}` (batch and heads folded)")
    add("- The attention mask Add is identically zero (`ConstantOfShape(0) * 0`), so")
    add("  the NumPy softmax uses the same logits.")
    add(f"- NumPy attention from q/k vs exposed attn: cosine **{cross['cos']:.9f}**, "
        f"max abs **{cross['maxabs']:.3e}**")
    add(f"- Exposed attn vs `ReduceMean(Softmax, axis=0)`: max abs "
        f"**{cross['softmax_mean_maxabs']:.3e}**")
    add("")
    add("### Probe payload")
    add("")
    add(f"- attn: {attn_bytes:,} bytes ({attn_bytes / (1024 * 1024):.2f} MiB)")
    add(f"- v: {v_bytes:,} bytes ({v_bytes / (1024 * 1024):.2f} MiB)")
    add(f"- **Total 32 probe outputs: {total_bytes:,} bytes "
        f"({total_bytes / (1024 * 1024):.2f} MiB)**")
    add("- q and k are not transferred. The browser no longer computes softmax.")
    steer_items = 2 if steer_stats and steer_stats[0]["dtype"] == "float16" else 4
    steer_bytes = sum(
        e["res"] * e["res"] * (PIPELINE["maxSeq"] * steer_items + steer_items)
        for e in entries
    )
    add(
        f"- Steering inputs per run: 32 tensors, {steer_bytes:,} bytes "
        f"({steer_bytes / (1024 * 1024):.2f} MiB); the masks are only "
        f"{sum(e['res'] ** 2 for e in entries) * steer_items:,} bytes, the rest is "
        "override rows."
    )
    add("")
    add("Deterministic inputs: `np.random.default_rng(0)`, `sample ~ N(0,1)` of shape")
    add(f"`[1, 4, {verified['latent_size']}, {verified['latent_size']}]`, `timestep = 999`,")
    add("`encoder_hidden_states ~ N(0,1)` of shape `[1, 77, 1024]` (all float32).")
    add("")
    add("## Browser attribution formula")
    add("")
    add("`attn` is the post-steering head mean, `[1, S, 77]` with `S = res*res`; every")
    add("row sums to 1 over the")
    add("77 CLIP positions. For a concept token at sequence position `p` and a")
    add("spatial site `s`:")
    add("")
    add("```text")
    add("w(c,s) = attn[s*77 + p] / sum_{real t} attn[s*77 + t]")
    add("```")
    add("")
    add("`real t` ranges over the actual prompt positions (BOS through EOS); padding")
    add("positions (token id 0, `!`) are excluded from the denominator. This")
    add("renormalizes the map after dropping padding. `p` is the position in the")
    add("77-token sequence, not the concept index.")
    add("")
    add("For a `res x res` grid, reshape `attn[0]` to `(res, res, 77)` and select")
    add("the concept position on the last axis.")
    add("")
    add("## Tokenizer")
    add("")
    add("- Vocab: `tokenizer/vocab.json`, merges: `tokenizer/merges.txt` (CLIP BPE).")
    add("- Special tokens used by the app: **BOS = 49406**, **EOS = 49407**,")
    add("  **pad = 0** (the pad token is `!` in this vocab).")
    add("- Sequence length is always 77: `[BOS] + tokens[:75] + [EOS]`, then pad with 0.")
    add("- For SD-Turbo use no classifier-free guidance (guidance scale 0); the UNet")
    add("  receives a single batch of 77 token embeddings from the text encoder.")
    add("")
    add("## Text encoder / VAE")
    add("")
    add("| model | input | output | notes |")
    add("|---|---|---|---|")
    add("| `text_encoder.onnx` | `input_ids` int32 `[1,77]` | `last_hidden_state` float32 `[1,77,1024]` | CLIP ViT-H text tower |")
    add("| `vae_decoder.onnx` | `latent_sample` float32 `[1,4,64,64]` | `sample` float32 `[1,3,512,512]` | input is `x0 / 0.18215`; output roughly `[-1,1]` |")
    add("")
    add("## Reference image")
    add("")
    add(reference_note)
    add("")
    (DOCS / "probe-contract.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"[docs] wrote {doc}")


# ---------------------------------------------------------------------------
# Optional end-to-end reference render
# ---------------------------------------------------------------------------


def _write_png(path: Path, rgb: np.ndarray) -> None:
    """Minimal PNG writer (fallback when Pillow is unavailable)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def render_reference(probed_path: Path, threads: int) -> str:
    """Run the full 1-step SD-Turbo pipeline and write docs/reference.png."""
    try:
        import transformers
        from transformers import CLIPTokenizer
    except Exception as exc:  # pragma: no cover
        return f"Skipped: transformers unavailable ({exc})."

    prompt = "a cozy cabin in snowy woods, cinematic"
    try:
        tokenizer = CLIPTokenizer(
            vocab_file=str(TOKENIZER / "vocab.json"),
            merges_file=str(TOKENIZER / "merges.txt"),
            model_max_length=PIPELINE["maxSeq"],
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        ids = ids[: PIPELINE["maxSeq"] - 2]
        input_ids = np.array(
            [[49406] + ids + [49407] + [0] * (PIPELINE["maxSeq"] - 2 - len(ids))],
            dtype=np.int32,
        )
        log(f"[reference] {len(ids)} prompt tokens")
    except Exception as exc:
        return f"Skipped: tokenizer failed ({type(exc).__name__}: {exc})."

    try:
        from onnxruntime import GraphOptimizationLevel, InferenceSession, SessionOptions

        def sess(path, threads):
            so = SessionOptions()
            so.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_BASIC
            so.intra_op_num_threads = threads
            so.log_severity_level = 3
            return InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

        log("[reference] text encoder ...")
        te = sess(MODELS / "text_encoder.onnx", threads)
        te_names = {i.name for i in te.get_inputs()}
        if "input_ids" not in te_names:
            return f"Skipped: text encoder inputs are {sorted(te_names)}."
        t0 = time.time()
        ehs = te.run(None, {"input_ids": input_ids})[0]
        log(f"[reference] text encoder done in {time.time() - t0:.1f}s, shape {ehs.shape}")

        sigma = PIPELINE["sigma"]
        rng = np.random.default_rng(0)
        x_t = rng.standard_normal((1, 4, 64, 64), dtype=np.float32) * sigma
        model_input = x_t / math.sqrt(sigma * sigma + 1.0)
        timestep = np.array([PIPELINE["timestep"]], dtype=np.int64)

        log("[reference] UNet ...")
        unet = sess(probed_path, threads)
        feed = {
            "sample": model_input,
            "timestep": timestep,
            "encoder_hidden_states": ehs.astype(np.float32),
        }
        for meta in unet.get_inputs():
            if meta.name.startswith("attn_override_") or meta.name.startswith("attn_mask_"):
                dtype = np.float16 if meta.type == "tensor(float16)" else np.float32
                feed[meta.name] = np.zeros(meta.shape, dtype=dtype)
        required = {i.name for i in unet.get_inputs()}
        missing = sorted(required - set(feed))
        if missing:
            return f"Skipped: reference UNet has unexpected inputs {missing}."
        t0 = time.time()
        eps = unet.run(["out_sample"], feed)[0]
        log(f"[reference] UNet done in {time.time() - t0:.1f}s")
        x0 = x_t - sigma * eps
        latent = (x0 / PIPELINE["vaeScaling"]).astype(np.float32)

        log("[reference] VAE decode ...")
        vae = sess(MODELS / "vae_decoder.onnx", threads)
        vae_in = {i.name for i in vae.get_inputs()}
        name = "latent_sample" if "latent_sample" in vae_in else list(vae_in)[0]
        t0 = time.time()
        image = vae.run(None, {name: latent})[0]
        log(f"[reference] VAE done in {time.time() - t0:.1f}s, shape {image.shape}")

        img = np.asarray(image)
        if img.ndim == 4:
            img = img[0]
        img = np.transpose(img, (1, 2, 0))
        img = np.clip((img + 1.0) * 127.5, 0, 255).round().astype(np.uint8)

        out = DOCS / "reference.png"
        try:
            from PIL import Image

            Image.fromarray(img).save(out)
            writer = "Pillow"
        except Exception:
            _write_png(out, img)
            writer = "stdlib"
        log(f"[reference] wrote {out} ({writer})")
        return (
            f"Rendered with seed 0 and prompt *\"{prompt}\"*: `x_t = randn * {sigma}`, "
            f"UNet input `x_t / sqrt(sigma^2+1)`, `x0 = x_t - sigma * eps`, "
            f"VAE input `x0 / 0.18215`. Saved as `docs/reference.png`."
        )
    except Exception as exc:
        import traceback

        traceback.print_exc()
        return f"Skipped: reference render failed ({type(exc).__name__}: {exc})."


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def inspect() -> None:
    """Print graph details needed to audit the probe contract."""
    import onnxruntime as ort

    for name in ("text_encoder.onnx", "vae_decoder.onnx", "unet.onnx", "unet-probed.onnx"):
        path = MODELS / name
        if not path.exists():
            log(f"{name}: absent")
            continue
        if name.startswith("unet"):
            model = onnx.load(str(path))
            g = model.graph
            log(f"\n== {name} ==")
            log("inputs:")
            for i in g.input:
                log(f"  {i.name} {dims_from_type(i.type)} elem={elem_type_from_type(i.type)}")
            log("outputs:")
            for o in g.output[:3]:
                log(f"  {o.name} {dims_from_type(o.type)} elem={elem_type_from_type(o.type)}")
            log(f"  ... {len(g.output)} total outputs")
            log(f"value_info: {len(g.value_info)}, nodes: {len(g.node)}, initializers: {len(g.initializer)}")
            mhas = [n for n in g.node if n.op_type == "MultiHeadAttention"]
            log(f"MultiHeadAttention nodes: {len(mhas)}")
            for n in mhas[:3]:
                log(f"  name={n.name} inputs={list(n.input)[:4]} attrs="
                    f"{[(a.name, a.i if a.type == 2 else a.f) for a in n.attribute]}")
            probes = collect_probe_nodes(g)
            log(f"probe layers: {len(probes)}, nodes: {sum(len(v['nodes']) for v in probes.values())}")
            for k in list(probes)[:2]:
                v = probes[k]
                for slot, node in v["nodes"].items():
                    log(f"  {k} {slot}: node={node.name} out={node.output[0]}")
            types = tensor_type_map(g)
            for e in build_probe_metadata(model):
                log(
                    f"  {e['label']}: res={e['res']} heads={e['heads']} "
                    f"(head_dim={e['_head_dim']}, via {e['_heads_source']}) "
                    f"channels={e['channels']} attn={e['attn_dtype']} v={e['v_dtype']} "
                    f"steer={e['steer_dtype']} override={e['override']} mask={e['mask']} "
                    f"attn_name={e['attn']}"
                )
        else:
            try:
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
                so.log_severity_level = 3
                s = ort.InferenceSession(
                    str(path), so, providers=["CPUExecutionProvider"]
                )
                log(f"\n== {name} ==")
                for i in s.get_inputs():
                    log(f"  in  {i.name} {i.shape} {i.type}")
                for o in s.get_outputs():
                    log(f"  out {o.name} {o.shape} {o.type}")
            except Exception as exc:
                log(f"{name}: ORT failed to load: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--force-patch", action="store_true")
    ap.add_argument("--skip-reference", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--latent-size", type=int, default=64)
    args = ap.parse_args()

    ensure_dirs()
    threads = args.threads or min(16, os.cpu_count() or 4)

    original = MODELS / "unet.onnx"
    probed = MODELS / "unet-probed.onnx"

    if args.download_only:
        download_all(include_unet=True)
        log("[done] downloads complete")
        return 0

    # The original 1.73 GB UNet is only needed when the probed model must be
    # (re)built.  A normal re-run with a valid unet-probed.onnx must not fetch it.
    need_original = args.force_patch or not probed.exists()
    download_all(include_unet=need_original)

    if args.inspect:
        inspect()
        return 0

    entries = None
    if probed.exists() and not args.force_patch:
        try:
            entries = validate_probed_model(probed)
            log("[patch] existing unet-probed.onnx already has the full attn/v/steering contract; skipping patch")
        except Exception as exc:
            log(f"[warn] existing unet-probed.onnx is not the full contract ({exc})")
            log("[patch] upgrading the existing probed model in place (no re-download)")
            try:
                capture_pre_steer_baseline(probed, threads, args.latent_size)
            except Exception as cap_exc:
                log(
                    f"[warn] could not capture pre-steering baseline "
                    f"({type(cap_exc).__name__}: {cap_exc}); continuing"
                )
            try:
                entries = patch_unet(probed, probed)
            except Exception as upgrade_exc:
                log(f"[warn] in-place upgrade failed ({upgrade_exc}); rebuilding from original")
                entries = None

    if entries is None:
        if not original.exists():
            log("[download] original UNet is required to rebuild unet-probed.onnx")
            download_file("unet/model.onnx", original, 1_733_430_199)
        entries = patch_unet(original, probed)

    # Derived metadata sanity checks against the expected table.
    expected = {
        label: (res, heads, channels)
        for (kind, bidx, aidx, label, res), heads, channels in zip(
            LAYER_ORDER,
            [5, 5, 10, 10, 20, 20, 20, 20, 20, 20, 10, 10, 10, 5, 5, 5],
            [320, 320, 640, 640, 1280, 1280, 1280, 1280, 1280, 1280, 640, 640, 640, 320, 320, 320],
        )
    }
    deviations = []
    for e in entries:
        want = expected[e["label"]]
        got = (e["res"], e["heads"], e["channels"])
        if want != got:
            deviations.append(f"{e['label']}: expected {want}, graph says {got}")
    if deviations:
        log("[warn] layer table deviations:")
        for d in deviations:
            log(f"   {d}")
    else:
        log("[check] all 16 layers match the expected res/heads/channels table")

    verified = verify(entries, original, probed, threads, args.latent_size)

    reference_note = "Skipped (--skip-reference)."
    if not args.skip_reference:
        reference_note = render_reference(probed, threads)
        log(f"[reference] {reference_note}")

    manifest_path = write_manifest(entries, verified)
    write_docs(entries, verified, manifest_path, reference_note)

    # Keep only the probed UNet.
    if original.exists():
        original.unlink()
        log(f"[cleanup] deleted {original} (original 1.73 GB UNet)")

    log("")
    log("=== final assets ===")
    for remote, local, expected_bytes in FILES:
        path = MODELS / local
        if local == "unet.onnx":
            log(f"  {local:40s} {'(removed)':>13s}        ok")
            continue
        status = "ok" if path.exists() and path.stat().st_size == expected_bytes else "MISMATCH"
        size = path.stat().st_size if path.exists() else 0
        log(f"  {local:40s} {size:>13,} bytes  {status}")
    p = MODELS / "unet-probed.onnx"
    log(f"  {'unet-probed.onnx':40s} {p.stat().st_size:>13,} bytes  ok")
    log(f"  {'manifest.json':40s} {(MODELS / 'manifest.json').stat().st_size:>13,} bytes  ok")
    log("")
    log(f"manifest: {manifest_path}")
    log(
        f"probes: 16 attn + 16 v = {verified['probe_bytes']:,} bytes "
        f"({verified['probe_bytes'] / (1024 * 1024):.2f} MiB); q/k not exposed"
    )
    log(
        f"steering: {len(verified['steer_stats'])}/32 inputs present, "
        f"dtype {verified['steer_stats'][0]['dtype']}, blend = "
        f"{'+'.join(STEER_BLEND_OPS)} (broadcast Mul, no Expand/Tile)"
    )
    if verified.get("pre_steer"):
        pre_l = verified["pre_steer"]
        log(
            f"zero-mask identity: out_sample max|diff| {pre_l['out_sample_maxabs']:.3e}, "
            f"attn max|diff| {pre_l['attn_maxabs']:.3e}"
        )
    if verified.get("active"):
        act = verified["active"]
        log(
            f"active mask {act['layer']}: attn cos {act['attn_cos']:.9f} "
            f"max|diff| {act['attn_maxabs']:.3e}, rows "
            f"[{act['row_sum_min']:.6f}, {act['row_sum_max']:.6f}], "
            f"out_sample delta max {act['eps_max']:.3e} mean {act['eps_mean']:.3e}"
        )
        if act.get("pixel"):
            log(
                f"active mask pixels: max {act['pixel']['max']:.4f} "
                f"mean {act['pixel']['mean']:.4f}"
            )
    log(
        f"attn row-sum error: min {verified['attn_row_err_min']:.3e}  "
        f"max {verified['attn_row_err_max']:.3e}  "
        f"max abs {verified['attn_row_err_absmax']:.3e}"
    )
    log(
        f"attn cross-check {verified['crosscheck']['label']}: "
        f"cos {verified['crosscheck']['cos']:.9f}  "
        f"max abs {verified['crosscheck']['maxabs']:.3e}  "
        f"ReduceMean-vs-Softmax {verified['crosscheck']['softmax_mean_maxabs']:.3e}"
    )
    if verified["similarity"] is not None:
        log(
            f"similarity: {verified['similarity']:.10f}  max|diff|={verified['max_abs_diff']:.3e}  "
            f"latent={verified['latent_size']}x{verified['latent_size']}"
        )
    if deviations:
        log("deviations: " + "; ".join(deviations))
    else:
        log("deviations: none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
