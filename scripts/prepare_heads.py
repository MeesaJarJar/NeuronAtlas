#!/usr/bin/env python3
"""Build the OPTIONAL per-head attention probe model for sd-neuron-atlas.

The working public model is never modified.  This script copies
``public/models/unet-probed.onnx`` to ``scripts/.cache/unet-probed-heads.onnx``
and appends one fp16 graph output per cross-attention layer:

    attn_heads_00 ... attn_heads_15   [heads, sites, 77]

Each output is the post-steering, pre-head-average attention tensor
(``.../attn2/Steer/Add_output_0``), i.e. the exact tensor the existing
``attn`` ReduceMean consumes.  Because an ONNX graph output's name *is* its
tensor name, a no-op ``Identity`` node per layer renames the tensor to the
stable ``attn_heads_XX`` name.  No weights, nodes or math are changed.

It also writes ``scripts/.cache/manifest-heads.json``: a copy of
``public/models/manifest.json`` with ``attnHeads`` / ``headCount`` added to
every layer, plus a ``headProbe`` block describing the optional artifact.

The script is idempotent: when the copy already has the 16 expected outputs
(and the original 33 outputs / 35 inputs intact) the patch is skipped; an
incomplete or stale copy is rebuilt from the public model.  The manifest is
only rewritten when its content changes.

Usage:
    python scripts/prepare_heads.py [--force] [--threads N] [--no-inference]

Verification: onnx.checker, ONNX shape inference (on a weights-stripped
in-memory clone with batch pinned to 1), an onnxruntime CPU session, and one
full UNet forward pass with random inputs and zero steering tensors.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import prepare_models as pm  # noqa: E402  (shared metadata/ORT helpers)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PUBLIC_MODEL = ROOT / "public" / "models" / "unet-probed.onnx"
PUBLIC_MANIFEST = ROOT / "public" / "models" / "manifest.json"
CACHE = SCRIPTS / ".cache"
HEADS_MODEL = CACHE / "unet-probed-heads.onnx"
HEADS_MANIFEST = CACHE / "manifest-heads.json"
DOC = ROOT / "docs" / "heads-contract.md"

BASE_OUTPUTS = 33
BASE_INPUTS = 35
NUM_LAYERS = 16
MAX_SEQ = pm.PIPELINE["maxSeq"]

HEAD_OUT = "attn_heads_{:02d}"
HEAD_NODE_SUFFIX = "/Heads/Identity"
BASE_INPUT_NAMES = ["sample", "timestep", "encoder_hidden_states"]

DTYPE_TO_ELEM = {name: elem for elem, name in pm.DTYPE_NAMES.items()}

# Shape inference only needs tensor metadata, not weight payloads.  Dropping
# large payloads from the in-memory clone keeps peak RAM near 1 GB instead of
# ~4 GB.  Small tensors (shape constants, scalars, norms) are kept because a
# few of them drive Reshape/Concat shape inference.
STRIP_LIMIT = 256 * 1024


class HeadsError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(8 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def mib(n: int) -> str:
    return f"{n / (1024 * 1024):.2f} MiB"


def human_bytes(n: int) -> str:
    return f"{n:,} bytes ({mib(n)})"


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def dump_json(data: dict) -> str:
    return json.dumps(data, indent=2) + "\n"


def tensor_names(graph) -> set:
    names = {vi.name for vi in graph.input}
    names |= {vi.name for vi in graph.output}
    names |= {init.name for init in graph.initializer}
    for node in graph.node:
        names |= {n for n in node.output if n}
    return names


def elem_for_dtype(dtype: str) -> int:
    if dtype not in DTYPE_TO_ELEM:
        raise HeadsError(f"unsupported probe dtype {dtype!r}")
    return DTYPE_TO_ELEM[dtype]


# ---------------------------------------------------------------------------
# Manifest-derived layer plan (works without loading the ONNX model)
# ---------------------------------------------------------------------------


def layer_rows() -> list:
    """Per-layer contract derived from the public manifest."""
    manifest = load_json(PUBLIC_MANIFEST)
    layers = manifest.get("layers")
    if not isinstance(layers, list) or len(layers) != NUM_LAYERS:
        raise HeadsError(
            f"{PUBLIC_MANIFEST} must contain {NUM_LAYERS} layers, "
            f"found {len(layers) if isinstance(layers, list) else 'none'}"
        )
    rows = []
    for i, layer in enumerate(layers):
        if int(layer["index"]) != i:
            raise HeadsError(f"manifest layer {i} has index {layer['index']}")
        heads = int(layer["heads"])
        res = int(layer["res"])
        if heads <= 0 or res <= 0:
            raise HeadsError(f"layer {i}: bad heads/res {heads}/{res}")
        attn = layer["attn"]
        suffix = "/SoftmaxMean_output_0"
        if not attn.endswith(suffix):
            raise HeadsError(f"layer {i}: unexpected attn name {attn!r}")
        prefix = attn[: -len(suffix)]
        rows.append(
            {
                "index": i,
                "label": layer["label"],
                "block": layer["block"],
                "res": res,
                "heads": heads,
                "attn": attn,
                "v": layer["v"],
                "override": layer["override"],
                "mask": layer["mask"],
                "attn_dtype": layer["attnDtype"],
                "source": prefix + "/Steer/Add_output_0",
                "out": HEAD_OUT.format(i),
                "shape": [heads, res * res, MAX_SEQ],
                "payload_bytes": 2 * heads * res * res * MAX_SEQ,
            }
        )
    totals = sum(r["payload_bytes"] for r in rows)
    if len({r["out"] for r in rows}) != NUM_LAYERS:
        raise HeadsError("duplicate attn_heads output names")
    if len({r["source"] for r in rows}) != NUM_LAYERS:
        raise HeadsError("duplicate head source tensor names")
    return rows


def expected_input_names(rows) -> list:
    names = list(BASE_INPUT_NAMES)
    for row in rows:
        names.extend([row["override"], row["mask"]])
    return names


def expected_output_names(rows) -> list:
    names = ["out_sample"]
    names.extend(row["v"] for row in rows)
    names.extend(row["attn"] for row in rows)
    names.extend(row["out"] for row in rows)
    return names


# ---------------------------------------------------------------------------
# Patch
# ---------------------------------------------------------------------------


def save_model(model, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        pm.log(f"[patch] saving {dst.name} ...")
        t0 = time.time()
        onnx.save(model, str(tmp), save_as_external_data=False)
        os.replace(tmp, dst)
        pm.log(
            f"[patch] saved {dst.name} ({human_bytes(dst.stat().st_size)}) "
            f"in {time.time() - t0:.1f}s"
        )
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def patch_model(rows) -> None:
    """Copy the public model and append the 16 Identity + output probes."""
    src_size = PUBLIC_MODEL.stat().st_size
    free = shutil.disk_usage(CACHE).free
    need = src_size * 2 + (256 << 20)
    if free < need:
        raise HeadsError(
            f"not enough disk space: need ~{human_bytes(need)}, free {human_bytes(free)}"
        )
    pm.log(
        f"[patch] source {PUBLIC_MODEL.name} ({human_bytes(src_size)}), "
        f"free space {human_bytes(free)}"
    )

    t0 = time.time()
    model = onnx.load(str(PUBLIC_MODEL), load_external_data=False)
    pm.log(f"[patch] loaded source in {time.time() - t0:.1f}s")
    graph = model.graph

    for init in graph.initializer:
        if init.data_location == TensorProto.EXTERNAL:
            raise HeadsError("source model uses external initializer data; aborting")
    if len(graph.input) != BASE_INPUTS:
        raise HeadsError(f"source has {len(graph.input)} inputs, expected {BASE_INPUTS}")
    if len(graph.output) != BASE_OUTPUTS:
        raise HeadsError(f"source has {len(graph.output)} outputs, expected {BASE_OUTPUTS}")

    in_names = [vi.name for vi in graph.input]
    out_names = [vi.name for vi in graph.output]
    expected_in = expected_input_names(rows)
    expected_out = expected_output_names(rows)[:BASE_OUTPUTS]
    if in_names != expected_in:
        raise HeadsError("source input names/order do not match public/models/manifest.json")
    if out_names != expected_out:
        raise HeadsError("source output names/order do not match public/models/manifest.json")

    entries = pm.build_probe_metadata(model)
    if len(entries) != NUM_LAYERS:
        raise HeadsError(f"expected {NUM_LAYERS} attention layers, found {len(entries)}")
    by_index = {e["index"]: e for e in entries}
    node_outputs = {o: n for n in graph.node for o in n.output}
    node_names = {n.name for n in graph.node}
    existing = tensor_names(graph)

    for row in rows:
        e = by_index[row["index"]]
        for key, want in (
            ("label", row["label"]),
            ("res", row["res"]),
            ("heads", row["heads"]),
            ("attn", row["attn"]),
            ("v", row["v"]),
            ("override", row["override"]),
            ("mask", row["mask"]),
        ):
            if e[key] != want:
                raise HeadsError(
                    f"layer {row['index']}: manifest {key}={want!r} != graph {e[key]!r}"
                )

        source = e["_new_attn"]
        producer = node_outputs.get(source)
        if producer is None:
            # Only reachable on a pre-steering model; the public model always
            # has the blend.  The softmax is still the pre-average tensor.
            source = e["_softmax"]
            producer = node_outputs.get(source)
            if producer is None:
                raise HeadsError(f"{row['label']}: no attention tensor found")
            pm.log(
                f"[warn] {row['label']}: steering blend missing; "
                "exposing the raw Softmax instead"
            )
        if producer.op_type == "Softmax":
            probe_op = "Softmax"
        elif producer.op_type == "Add":
            probe_op = "Add"
        else:
            raise HeadsError(
                f"{row['label']}: head source {source!r} is produced by "
                f"{producer.op_type}, expected Softmax or the steering Add"
            )

        # The head mean must consume exactly this tensor, otherwise the
        # per-head maps and `attn` would describe different tensors.
        probe = pm.locate_probe_node(graph, e)
        if probe.input[0] != source:
            raise HeadsError(
                f"{row['label']}: attn ReduceMean consumes {probe.input[0]!r}, "
                f"head probe would use {source!r}"
            )

        out_name = row["out"]
        node_name = e["_prefix"] + HEAD_NODE_SUFFIX
        if out_name in existing:
            raise HeadsError(f"tensor name {out_name!r} already exists in the source graph")
        if node_name in node_names:
            raise HeadsError(f"node name {node_name!r} already exists in the source graph")

        graph.node.append(
            helper.make_node("Identity", [source], [out_name], name=node_name)
        )
        graph.output.append(
            pm.make_value_info(out_name, e["_attn_elem"], row["shape"])
        )
        node_names.add(node_name)
        existing.add(out_name)
        pm.log(
            f"[patch] {row['label']:>5} idx {row['index']:02d}: "
            f"{source} -> {out_name} {row['shape']} "
            f"{pm.DTYPE_NAMES.get(e['_attn_elem'], e['_attn_elem'])} "
            f"(producer {probe_op})"
        )

    if len(graph.output) != BASE_OUTPUTS + NUM_LAYERS:
        raise HeadsError(f"patched graph has {len(graph.output)} outputs, expected 49")
    if len(graph.input) != BASE_INPUTS:
        raise HeadsError(f"patched graph has {len(graph.input)} inputs, expected 35")

    save_model(model, HEADS_MODEL)
    del model
    gc.collect()


# ---------------------------------------------------------------------------
# Graph contract checks
# ---------------------------------------------------------------------------


def inspect_model(path: Path, rows) -> tuple:
    """Load a model and verify the full 33+16 output / 35 input contract."""
    pm.log(f"[check] loading {path.name} ({human_bytes(path.stat().st_size)}) ...")
    t0 = time.time()
    model = onnx.load(str(path), load_external_data=False)
    pm.log(f"[check] loaded in {time.time() - t0:.1f}s")
    graph = model.graph
    problems = []

    in_names = [vi.name for vi in graph.input]
    out_names = [vi.name for vi in graph.output]
    expected_in = expected_input_names(rows)
    expected_out = expected_output_names(rows)

    if in_names != expected_in:
        problems.append(
            f"input names/order mismatch: got {len(in_names)} names, expected {len(expected_in)}"
        )
    if out_names != expected_out:
        problems.append(
            f"output names/order mismatch: got {len(out_names)} names, expected {len(expected_out)}"
        )
    if len(graph.input) != BASE_INPUTS:
        problems.append(f"{len(graph.input)} inputs, expected {BASE_INPUTS}")
    if len(graph.output) != BASE_OUTPUTS + NUM_LAYERS:
        problems.append(f"{len(graph.output)} outputs, expected {BASE_OUTPUTS + NUM_LAYERS}")

    node_outputs = {o: n for n in graph.node for o in n.output}
    out_map = {o.name: o for o in graph.output}

    for row in rows:
        name = row["out"]
        vi = out_map.get(name)
        if vi is None:
            problems.append(f"{name}: missing graph output")
            continue
        dims = pm.dims_from_type(vi.type)
        elem = pm.elem_type_from_type(vi.type)
        if dims != row["shape"]:
            problems.append(f"{name}: declared shape {dims} != {row['shape']}")
        if elem != elem_for_dtype(row["attn_dtype"]):
            problems.append(
                f"{name}: declared elem {elem} != {elem_for_dtype(row['attn_dtype'])}"
            )
        producer = node_outputs.get(name)
        if producer is None:
            problems.append(f"{name}: no producer node")
            continue
        if producer.op_type != "Identity":
            problems.append(f"{name}: producer is {producer.op_type}, expected Identity")
        expected_node = row["attn"][: -len("/SoftmaxMean_output_0")] + HEAD_NODE_SUFFIX
        if producer.name != expected_node:
            problems.append(
                f"{name}: Identity node name {producer.name!r} != {expected_node!r}"
            )
        if list(producer.input) != [row["source"]]:
            problems.append(
                f"{name}: Identity input {list(producer.input)} != [{row['source']!r}]"
            )
        src_producer = node_outputs.get(row["source"])
        if src_producer is None:
            problems.append(f"{name}: head source {row['source']!r} is not produced")
        if row["attn"] not in node_outputs:
            problems.append(f"{row['label']}: attn mean tensor is not produced")
        else:
            mean_node = node_outputs[row["attn"]]
            if mean_node.op_type != "ReduceMean" or mean_node.input[0] != row["source"]:
                problems.append(
                    f"{row['label']}: attn mean does not ReduceMean the head source"
                )

    # Existing `attn` means keep their static 3-D shapes.
    for row in rows:
        vi = out_map.get(row["attn"])
        want = [1, row["res"] * row["res"], MAX_SEQ]
        dims = pm.dims_from_type(vi.type) if vi is not None else None
        if dims != want:
            problems.append(f"{row['attn']}: attn shape {dims} != {want}")

    # Basic dtype sanity on the three original inputs.
    in_map = {vi.name: vi for vi in graph.input}
    for name, elem in (
        ("sample", TensorProto.FLOAT),
        ("timestep", TensorProto.INT64),
        ("encoder_hidden_states", TensorProto.FLOAT),
    ):
        vi = in_map.get(name)
        if vi is None:
            problems.append(f"missing base input {name!r}")
            continue
        if pm.elem_type_from_type(vi.type) != elem:
            problems.append(f"{name}: unexpected elem type")
    # `timestep` is declared with a symbolic `steps` dim in this export; the
    # app feeds [1] at runtime (checked through ORT below).

    if problems:
        for p in problems:
            pm.log(f"[fail] {p}")
    else:
        pm.log(
            f"[check] contract OK: {len(graph.input)} inputs, {len(graph.output)} outputs "
            f"({BASE_OUTPUTS} preserved + {NUM_LAYERS} head probes)"
        )

    return model, problems


# ---------------------------------------------------------------------------
# ONNX shape inference (weights stripped, batch pinned to 1)
# ---------------------------------------------------------------------------


def _pin_dims(vi, values) -> None:
    dims = vi.type.tensor_type.shape.dim
    if len(dims) != len(values):
        raise HeadsError(f"{vi.name}: {len(dims)} dims, cannot pin {len(values)} values")
    for dim, value in zip(dims, values):
        dim.ClearField("dim_param")
        dim.dim_value = int(value)


def _strip_tensor(t) -> int:
    if len(t.raw_data) > STRIP_LIMIT or t.ByteSize() > STRIP_LIMIT:
        t.raw_data = b""
        for field in (
            "float_data",
            "int32_data",
            "int64_data",
            "double_data",
            "uint64_data",
        ):
            del getattr(t, field)[:]
        return 1
    return 0


def shape_inference_check(model, rows) -> dict:
    """Independent shape inference on an in-memory, weight-stripped clone.

    The clone is never saved.  Batch/height/width are pinned to the app's
    fixed 1x4x64x64 so every attention tensor gets a concrete shape.
    """
    pm.log("[shape] running ONNX shape inference on a weights-stripped clone ...")
    t0 = time.time()
    graph = model.graph
    for vi in graph.input:
        if vi.name == "sample":
            _pin_dims(vi, (1, 4, 64, 64))
        elif vi.name == "encoder_hidden_states":
            _pin_dims(vi, (1, MAX_SEQ, 1024))
        elif vi.name == "timestep":
            _pin_dims(vi, (1,))

    stripped = sum(_strip_tensor(init) for init in graph.initializer)
    for node in graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name == "value":
                stripped += _strip_tensor(attr.t)

    inferred = onnx.shape_inference.infer_shapes(
        model, check_type=False, strict_mode=False, data_prop=False
    )
    types = pm.tensor_type_map(inferred.graph)
    problems = []
    report = {}
    for row in rows:
        entry = {}
        for slot, name in (
            ("source", row["source"]),
            ("mean", row["attn"]),
            ("output", row["out"]),
        ):
            t = types.get(name)
            dims = pm.dims_from_type(t) if t is not None else None
            elem = pm.elem_type_from_type(t) if t is not None else 0
            entry[slot] = {"dims": dims, "elem": elem}
            if t is None:
                problems.append(f"{name}: shape inference produced no type")
                continue
            if slot == "mean":
                want = [1, row["res"] * row["res"], MAX_SEQ]
            else:
                want = row["shape"]
            if dims != want:
                problems.append(f"{name}: inferred {dims} != {want}")
            if elem != elem_for_dtype(row["attn_dtype"]):
                problems.append(
                    f"{name}: inferred elem {elem} != {elem_for_dtype(row['attn_dtype'])}"
                )
        report[row["out"]] = entry

    if problems:
        raise HeadsError("shape inference failed:\n  " + "\n  ".join(problems))
    pm.log(
        f"[shape] OK in {time.time() - t0:.2f}s: 16 sources inferred as "
        f"[heads, sites, 77] fp16; means [1, sites, 77]; {stripped} large "
        "weight tensors stripped from the in-memory clone"
    )
    del inferred
    return report


# ---------------------------------------------------------------------------
# onnxruntime verification
# ---------------------------------------------------------------------------


def ort_check(path: Path, rows, threads: int, run_inference: bool) -> dict:
    import onnxruntime as ort

    sess, load_s, opt_level = pm.make_session(path, threads)
    pm.log(
        f"[ort] session created in {load_s:.1f}s "
        f"(optimization {opt_level}, {len(sess.get_inputs())} inputs, "
        f"{len(sess.get_outputs())} outputs)"
    )

    expected_in = expected_input_names(rows)
    expected_out = expected_output_names(rows)
    got_in = [i.name for i in sess.get_inputs()]
    got_out = [o.name for o in sess.get_outputs()]
    if got_in != expected_in:
        raise HeadsError(f"ORT input names/order mismatch: {len(got_in)} != 35")
    if got_out != expected_out:
        raise HeadsError(f"ORT output names/order mismatch: {len(got_out)} != 49")

    out_meta = {o.name: o for o in sess.get_outputs()}
    for row in rows:
        meta = out_meta[row["out"]]
        dims = [d if isinstance(d, int) else d for d in meta.shape]
        if dims != row["shape"]:
            raise HeadsError(f"{row['out']}: ORT shape {dims} != {row['shape']}")
        if meta.type != "tensor(float16)":
            raise HeadsError(f"{row['out']}: ORT type {meta.type} != tensor(float16)")

    in_meta = {i.name: i for i in sess.get_inputs()}
    for row in rows:
        for slot, dims in (
            ("override", [1, row["res"] * row["res"], MAX_SEQ]),
            ("mask", [1, row["res"] * row["res"], 1]),
        ):
            meta = in_meta[row[slot]]
            if list(meta.shape) != dims:
                raise HeadsError(f"{row[slot]}: ORT shape {meta.shape} != {dims}")
            if meta.type != "tensor(float16)":
                raise HeadsError(f"{row[slot]}: ORT type {meta.type} != tensor(float16)")

    result = {
        "load_s": load_s,
        "opt_level": opt_level,
        "outputs": len(got_out),
        "inputs": len(got_in),
        "forward_s": None,
        "mean_maxabs": None,
        "row_err_absmax": None,
        "payload_bytes": None,
        "out_shape": None,
        "heads_checked": 0,
        "canonical_out_maxabs": None,
        "canonical_attn_maxabs": None,
        "canonical_forward_s": None,
    }
    if not run_inference:
        del sess
        gc.collect()
        pm.log("[ort] session output metadata OK (full forward skipped: --no-inference)")
        return result

    rng = np.random.default_rng(0)
    sample = rng.standard_normal((1, 4, 64, 64), dtype=np.float32)
    ehs = rng.standard_normal((1, MAX_SEQ, 1024), dtype=np.float32)
    timestep = np.array([pm.PIPELINE["timestep"]], dtype=np.int64)

    head_names = [r["out"] for r in rows]
    mean_names = [r["attn"] for r in rows]
    fetch = ["out_sample"] + head_names + mean_names
    pm.log(f"[ort] full forward with random inputs, {len(fetch)} requested outputs ...")
    vals, elapsed = pm.run_unet(sess, sample, timestep, ehs, fetch)
    got = dict(zip(fetch, vals))
    out = got["out_sample"]
    if tuple(out.shape) != (1, 4, 64, 64):
        raise HeadsError(f"out_sample shape {tuple(out.shape)} != (1,4,64,64)")
    if out.dtype != np.float32:
        raise HeadsError(f"out_sample dtype {out.dtype} != float32")

    mean_maxabs = 0.0
    row_err_absmax = 0.0
    payload = 0
    for row in rows:
        head = got[row["out"]]
        mean = got[row["attn"]]
        if tuple(head.shape) != tuple(row["shape"]):
            raise HeadsError(
                f"{row['out']}: runtime shape {tuple(head.shape)} != {row['shape']}"
            )
        if head.dtype != np.float16:
            raise HeadsError(f"{row['out']}: runtime dtype {head.dtype} != float16")
        if mean.dtype != np.float16:
            raise HeadsError(f"{row['attn']}: runtime dtype {mean.dtype} != float16")
        if not np.isfinite(head).all():
            raise HeadsError(f"{row['out']}: non-finite values")
        if not np.isfinite(mean).all():
            raise HeadsError(f"{row['attn']}: non-finite values")

        # The per-head rows must be normalized ...
        err = head.astype(np.float32).sum(axis=-1) - 1.0
        row_err_absmax = max(row_err_absmax, float(np.abs(err).max()))
        # ... and their head mean must be exactly the existing attn probe.
        head_mean = head.astype(np.float32).mean(axis=0, keepdims=True)
        diff = float(np.abs(head_mean - mean.astype(np.float32)).max())
        mean_maxabs = max(mean_maxabs, diff)
        payload += int(head.nbytes)
        result["heads_checked"] += 1

    if row_err_absmax > 2e-3:
        raise HeadsError(f"per-head attention rows are not normalized: {row_err_absmax}")
    if mean_maxabs > 2e-3:
        raise HeadsError(f"mean(heads) != attn: max abs {mean_maxabs}")

    result.update(
        {
            "forward_s": elapsed,
            "mean_maxabs": mean_maxabs,
            "row_err_absmax": row_err_absmax,
            "payload_bytes": payload,
            "out_shape": list(out.shape),
            "canonical_out_maxabs": None,
            "canonical_attn_maxabs": None,
            "canonical_forward_s": None,
        }
    )
    pm.log(
        f"[ort] forward {elapsed:.2f}s; out_sample {tuple(out.shape)} float32; "
        f"16 head probes {mib(payload)}; mean(heads) vs attn max abs "
        f"{mean_maxabs:.3e}; row-sum max abs err {row_err_absmax:.3e}"
    )

    # Cross-model equivalence: the Identity probes must not change any existing
    # output.  Run the canonical model sequentially (after freeing this
    # session) with the same inputs and compare out_sample + all 16 attn means.
    del sess
    gc.collect()
    pm.log("[ort] cross-checking existing outputs against the canonical model ...")
    canonical, _canonical_load_s, _ = pm.make_session(PUBLIC_MODEL, threads)
    base_vals, canonical_s = pm.run_unet(
        canonical, sample, timestep, ehs, ["out_sample"] + mean_names
    )
    base = dict(zip(["out_sample"] + mean_names, base_vals))
    out_maxabs = float(
        np.abs(
            got["out_sample"].astype(np.float32)
            - base["out_sample"].astype(np.float32)
        ).max()
    )
    attn_maxabs = max(
        float(np.abs(got[n].astype(np.float32) - base[n].astype(np.float32)).max())
        for n in mean_names
    )
    del canonical
    gc.collect()
    if out_maxabs > 1e-6 or attn_maxabs > 1e-6:
        raise HeadsError(
            "existing outputs changed vs canonical model: "
            f"out_sample {out_maxabs}, attn {attn_maxabs}"
        )
    result.update(
        {
            "canonical_out_maxabs": out_maxabs,
            "canonical_attn_maxabs": attn_maxabs,
            "canonical_forward_s": canonical_s,
        }
    )
    pm.log(
        f"[ort] canonical {canonical_s:.2f}s: out_sample max abs {out_maxabs:.3e}, "
        f"attn max abs {attn_maxabs:.3e} (33 preserved outputs identical)"
    )
    return result


# ---------------------------------------------------------------------------
# Manifest copy + docs
# ---------------------------------------------------------------------------


def write_manifest(rows, model_info: dict) -> Path:
    public = load_json(PUBLIC_MANIFEST)
    layers = public.get("layers")
    if not isinstance(layers, list) or len(layers) != NUM_LAYERS:
        raise HeadsError("public manifest changed: expected 16 layers")

    for layer, row in zip(layers, rows):
        if int(layer["index"]) != row["index"]:
            raise HeadsError("public manifest layer order changed")
        layer["attnHeads"] = row["out"]
        layer["headCount"] = row["heads"]
        layer["attnHeadsShape"] = row["shape"]
        layer["attnHeadsDtype"] = row["attn_dtype"]

    public["headProbe"] = {
        "description": (
            "Optional per-head cross-attention outputs; see docs/heads-contract.md. "
            "Not used by public/models/manifest.json."
        ),
        "baseModel": "public/models/unet-probed.onnx",
        "path": "scripts/.cache/unet-probed-heads.onnx",
        "bytes": model_info["bytes"],
        "sha256": model_info["sha256"],
        "outputs": [row["out"] for row in rows],
        "layout": "[batch*heads, sites, 77]",
        "batch": 1,
        "steered": True,
    }

    text = dump_json(public)
    if HEADS_MANIFEST.exists() and HEADS_MANIFEST.read_text(encoding="utf-8") == text:
        pm.log(f"[manifest] {HEADS_MANIFEST.name} already up to date")
        return HEADS_MANIFEST
    HEADS_MANIFEST.write_text(text, encoding="utf-8")
    pm.log(
        f"[manifest] wrote {HEADS_MANIFEST.relative_to(ROOT)} "
        f"({human_bytes(HEADS_MANIFEST.stat().st_size)})"
    )
    return HEADS_MANIFEST


def write_docs(rows, model_info: dict, verify: dict, manifest_path: Path) -> None:
    lines = []
    add = lines.append

    total_payload = sum(r["payload_bytes"] for r in rows)
    add("# Optional per-head attention probe contract")
    add("")
    add("Generated by `scripts/prepare_heads.py`. This describes an **optional**")
    add("side artifact. This script does not modify `public/models/**`,")
    add("`src/**`, `index.html`, `package.json` or `public/models/manifest.json`;")
    add("wiring the artifact into the app is a separate step (see below).")
    add("")
    add("## Artifacts")
    add("")
    add("| artifact | path | bytes | sha256 |")
    add("|---|---|---|---|")
    add(
        f"| Canonical UNet | `public/models/unet-probed.onnx` | "
        f"{model_info['src_bytes']:,} | `{model_info['src_sha256']}` |"
    )
    add(
        f"| Heads UNet | `scripts/.cache/unet-probed-heads.onnx` | "
        f"{model_info['bytes']:,} | `{model_info['sha256']}` |"
    )
    add(
        f"| Heads manifest | `scripts/.cache/manifest-heads.json` | "
        f"{model_info['manifest_bytes']:,} | - |"
    )
    add("")
    add(
        f"The copy is {model_info['delta_bytes']:,} bytes larger than the canonical "
        f"model (+{model_info['delta_bytes'] / 1024:.1f} KiB): 16 `Identity` nodes, "
        "16 output declarations, and protobuf overhead. No weight bytes change."
    )
    add("")
    add("Both models expose the same **35 inputs** and the same first **33 outputs**")
    add("in the same order. The heads model appends 16 outputs (49 total).")
    add("")
    add("## Patch method")
    add("")
    add("The graph is patched in place on a copy; weights are never re-exported or")
    add("re-downloaded:")
    add("")
    add("1. Load `public/models/unet-probed.onnx` (fp16 internals, single file, no")
    add("   external data).")
    add("2. For each of the 16 cross-attention blocks, locate the tensor consumed by")
    add("   the existing `attn` probe, i.e. `ReduceMean(axes=[0], keepdims=1)`.")
    add("   That is the post-steering blend output")
    add("   `.../attn2/Steer/Add_output_0`; with zero masks it equals")
    add("   `.../attn2/Softmax_output_0` bit-for-bit.")
    add("3. Append a no-op `Identity` node")
    add("   `.../attn2/Heads/Identity` that copies that tensor to the stable name")
    add("   `attn_heads_XX`.")
    add("4. Append one graph output per layer with")
    add("   `elem_type = FLOAT16` and shape `[heads, S, 77]`, where")
    add("   `S = res*res`.")
    add("5. Save to `scripts/.cache/unet-probed-heads.onnx` via a `.tmp` file and")
    add("   `os.replace`.")
    add("")
    add("`Identity` is required because an ONNX graph output's name *is* the")
    add("producer tensor's name; there is no rename-only output construct. The node")
    add("is a zero-cost fp16 copy (often optimized away by onnxruntime) and does not")
    add("alter the value, the value path, the steering blend, or the existing")
    add("`ReduceMean` probes.")
    add("")
    add("The script is idempotent: if the copy already contains the 16 expected")
    add("outputs plus the intact 33-output / 35-input contract, patching is skipped.")
    add("A stale or partial copy is rebuilt from the public model.")
    add("")
    add("## Output layout")
    add("")
    add("This export folds batch and heads into one axis. With the pipeline's fixed")
    add("batch of 1 the per-head output is:")
    add("")
    add("```text")
    add("attn_heads_XX : float16 [heads, sites, 77]")
    add("attn          : float16 [1, sites, 77]      # existing head mean")
    add("```")
    add("")
    add("Axis 0 is `batch * heads`; at batch 1 it is exactly the head axis. The")
    add("existing `attn` output is `ReduceMean(attn_heads_XX, axes=[0])`. For")
    add("batch > 1, reshape the output to `[batch, heads, sites, 77]` first.")
    add("")
    add("The values are **post-steering**: when a mask/override edits a site, both")
    add("`attn_heads_XX` and `attn` show the edited attention. With zero masks they")
    add("are the model's unmodified softmax.")
    add("")
    add("## Exact outputs")
    add("")
    add("| # | label | res | heads | output | shape | dtype | source tensor | payload |")
    add("|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        add(
            f"| {row['index']} | `{row['label']}` | {row['res']} | {row['heads']} | "
            f"`{row['out']}` | `{row['shape']}` | {row['attn_dtype']} | "
            f"`{row['source']}` | {mib(row['payload_bytes'])} |"
        )
    add("")
    add(
        f"Total per-head payload: **{total_payload:,} bytes "
        f"({mib(total_payload)})** per full UNet run if all 16 are fetched."
    )
    add("")
    add("## Heads manifest copy")
    add("")
    add("`scripts/.cache/manifest-heads.json` is a copy of")
    add("`public/models/manifest.json` with these per-layer fields set:")
    add("")
    add("- `attnHeads`: the new output name (`attn_heads_00` ... `attn_heads_15`).")
    add("- `headCount`: the layer's head count (5, 10 or 20).")
    add("- `attnHeadsShape`: `[heads, sites, 77]`.")
    add("- `attnHeadsDtype`: `float16`.")
    add("")
    add("It also carries a top-level `headProbe` block with the copy's path, byte")
    add("size, sha256, the 16 output names and the folded layout note. The")
    add("`models.unet` entry is copied verbatim from")
    add("`public/models/manifest.json`; this script does not rewrite model paths.")
    add("")
    add("## Enabling it in the app later")
    add("")
    add("To use the artifact in the browser:")
    add("")
    add("1. Copy `scripts/.cache/unet-probed-heads.onnx` into the served model")
    add("   directory as `public/models/unet-probed-heads.onnx` (1.65 GiB), unless")
    add("   that file is already served there.")
    add("2. Copy the per-layer `attnHeads`/`headCount` fields (or the whole")
    add("   `manifest-heads.json`) into the manifest the app loads, and point the")
    add("   UNet entry at the heads file.")
    add("3. Fetch only the head outputs you need. onnxruntime-web computes all")
    add("   outputs unless you pass an explicit fetch list:")
    add("")
    add("```js")
    add("const layer = manifest.layers[i];")
    add("const fetches = [\"out_sample\", layer.attnHeads];")
    add("const results = await session.run(feeds, fetches);")
    add("const map = results[layer.attnHeads]; // [heads, sites, 77] fp16")
    add("// For a res x res grid and head h, site s = y*res + x:")
    add("// value(head h, y, x, token t) = map.data[(h * sites + s) * 77 + t]")
    add("```")
    add("")
    add("4. Read only `out_sample`/`attn`/head outputs you display. Requesting all 16")
    add("   adds ~27 MiB of GPU readback per UNet step (see payload table).")
    add("")
    add("Do not overwrite the canonical `public/models/unet-probed.onnx` unless you")
    add("also update every consumer that assumes the 33-output contract.")
    add("")
    add("## Verification")
    add("")
    add("Performed by `scripts/prepare_heads.py` on the copy:")
    add("")
    add(f"- `onnx.checker.check_model`: **passed** in {verify['checker_s']:.1f}s.")
    add(
        "- ONNX shape inference (weights stripped, batch pinned to 1): all 16 "
        "sources infer as `[heads, sites, 77]` fp16; the 16 means as "
        "`[1, sites, 77]`."
    )
    add(
        f"- onnxruntime CPU session: created in **{verify['ort_load_s']:.1f}s**, "
        f"optimization `{verify['ort_opt']}`; {verify['ort_inputs']} inputs and "
        f"{verify['ort_outputs']} outputs with the expected names, dtypes and shapes."
    )
    if verify["forward_s"] is not None:
        add(
            f"- Full UNet forward (random inputs, zero steering): "
            f"**{verify['forward_s']:.2f}s**; `out_sample` "
            f"`{verify['out_shape']}` float32."
        )
        add(
            f"- Per-head rows sum to 1: max abs error "
            f"**{verify['row_err_absmax']:.3e}**."
        )
        add(
            f"- `mean(attn_heads_XX, axis=0)` vs existing `attn`: max abs "
            f"**{verify['mean_maxabs']:.3e}** across all 16 layers."
        )
        add(
            f"- All 16 head outputs finite, fp16, expected shapes "
            f"({mib(verify['payload_bytes'])} total)."
        )
        add(
            f"- Cross-model equivalence with identical random inputs: the 33 "
            f"preserved outputs are unchanged. `out_sample` max abs "
            f"**{verify['canonical_out_maxabs']:.3e}**, all 16 `attn` means max abs "
            f"**{verify['canonical_attn_maxabs']:.3e}** (canonical forward "
            f"{verify['canonical_forward_s']:.2f}s)."
        )
    else:
        add("- Full forward skipped (`--no-inference`); session metadata checked only.")
    add("")
    add("## Risks and limitations")
    add("")
    add("- **Batch > 1 is ambiguous.** The head axis is folded with batch. The")
    add("  declared shapes assume batch 1, matching the app and the existing")
    add("  `attn` contract. Reshape to `[batch, heads, sites, 77]` before indexing")
    add("  if batch is ever increased.")
    add("- **Memory / transfer cost.** All 16 heads are ~27 MiB fp16 per UNet step.")
    add("  Fetching them all in the browser costs GPU readback time; request only")
    add("  the layers being visualized.")
    add("- **49 outputs instead of 33.** Code that assumes the canonical output")
    add("  count or fetches every output will transfer more data. Names of the")
    add("  original 33 outputs are unchanged and in the same order.")
    add("- **Serving is a separate step.** The cache copy lives outside the Vite")
    add("  public root. It must be copied into `public/models/` (~1.65 GiB) and")
    add("  referenced by the served manifest before the browser can fetch it.")
    add("- **CPU verification only.** WebGPU execution was not tested for this")
    add("  copy. `Identity` is a trivial fp16 op and is normally folded away by")
    add("  onnxruntime-web, but confirm on the target browser before shipping.")
    add("- **Steering coupling.** The probes are post-blend. Reads during an active")
    add("  steering mask show edited attention, identical to `attn` at the mean")
    add("  level.")
    add("- **Disk during patch.** Saving needs roughly twice the model size free")
    add("  (~3.5 GiB) for the temporary file; the script checks free space first.")
    add("")
    add("## Reproduction")
    add("")
    add("```bash")
    add("python scripts/prepare_heads.py              # patch if needed + verify")
    add("python scripts/prepare_heads.py --force      # rebuild the copy")
    add("python scripts/prepare_heads.py --no-inference")
    add("```")
    add("")
    add("The script exits non-zero on any contract or verification failure.")
    add("")
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pm.log(f"[docs] wrote {DOC.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="rebuild the heads copy")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument(
        "--no-inference", action="store_true", help="skip the full UNet forward"
    )
    args = ap.parse_args()
    threads = args.threads or min(16, os.cpu_count() or 4)

    if not PUBLIC_MODEL.exists():
        raise HeadsError(f"missing {PUBLIC_MODEL}")
    if not PUBLIC_MANIFEST.exists():
        raise HeadsError(f"missing {PUBLIC_MANIFEST}")
    CACHE.mkdir(parents=True, exist_ok=True)
    DOC.parent.mkdir(parents=True, exist_ok=True)

    rows = layer_rows()
    pm.log(
        f"[plan] {len(rows)} layers, heads "
        f"{sorted({r['heads'] for r in rows})}, total head payload "
        f"{mib(sum(r['payload_bytes'] for r in rows))}"
    )

    patched = False
    if HEADS_MODEL.exists() and not args.force:
        model, problems = inspect_model(HEADS_MODEL, rows)
        if problems:
            pm.log(
                f"[patch] existing copy is stale/incomplete ({len(problems)} problems); "
                "rebuilding from the public model"
            )
            del model
            gc.collect()
            patch_model(rows)
            patched = True
        else:
            pm.log(f"[patch] {HEADS_MODEL.name} already has the 16 head outputs; skipping")
    else:
        patch_model(rows)
        patched = True

    model, problems = inspect_model(HEADS_MODEL, rows)
    if problems:
        raise HeadsError(
            f"{HEADS_MODEL.name} failed the graph contract ({len(problems)} problems)"
        )

    shape_inference_check(model, rows)
    del model
    gc.collect()

    pm.log("[check] running onnx.checker.check_model ...")
    t0 = time.time()
    onnx.checker.check_model(str(HEADS_MODEL))
    checker_s = time.time() - t0
    pm.log(f"[check] onnx.checker passed in {checker_s:.1f}s")

    ort = ort_check(HEADS_MODEL, rows, threads, run_inference=not args.no_inference)

    src_bytes = PUBLIC_MODEL.stat().st_size
    dst_bytes = HEADS_MODEL.stat().st_size
    model_info = {
        "src_bytes": src_bytes,
        "src_sha256": sha256_file(PUBLIC_MODEL),
        "bytes": dst_bytes,
        "sha256": sha256_file(HEADS_MODEL),
        "delta_bytes": dst_bytes - src_bytes,
    }
    manifest_path = write_manifest(rows, model_info)
    model_info["manifest_bytes"] = manifest_path.stat().st_size

    verify = {
        "checker_s": checker_s,
        "ort_load_s": ort["load_s"],
        "ort_opt": ort["opt_level"],
        "ort_inputs": ort["inputs"],
        "ort_outputs": ort["outputs"],
        "forward_s": ort["forward_s"],
        "mean_maxabs": ort["mean_maxabs"],
        "row_err_absmax": ort["row_err_absmax"],
        "payload_bytes": ort["payload_bytes"],
        "out_shape": ort["out_shape"],
        "canonical_out_maxabs": ort["canonical_out_maxabs"],
        "canonical_attn_maxabs": ort["canonical_attn_maxabs"],
        "canonical_forward_s": ort["canonical_forward_s"],
    }
    write_docs(rows, model_info, verify, manifest_path)

    pm.log("")
    pm.log("[done] heads model: " + str(HEADS_MODEL.relative_to(ROOT)))
    pm.log(f"[done] bytes: {dst_bytes:,} (source {src_bytes:,}, +{dst_bytes - src_bytes:,})")
    pm.log(f"[done] sha256: {model_info['sha256']}")
    pm.log(f"[done] manifest: {manifest_path.relative_to(ROOT)}")
    pm.log(f"[done] docs: {DOC.relative_to(ROOT)}")
    pm.log(f"[done] patch {'applied' if patched else 'skipped'}; verification passed")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except HeadsError as exc:
        pm.log(f"[error] {exc}")
        sys.exit(1)
