# Copyright (c) 2026, Minghua Shen.

"""Execute the public fa4 entry points."""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch

from specs import ROOT, shapes

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import flash_atk as common_inputs  # noqa: E402


def case_dir(spec):
    base = Path(os.environ.get("FLASH_ATTN_RUN_DIR", ROOT / "runs" / "manual"))
    return base / "cases" / spec["api"] / f"{spec['id']:04d}"


def save_tensor(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    tmp.replace(path)


def prepare(spec):
    return common_inputs.prepare_inputs(spec, shapes)


def _cu(lengths):
    return torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device="npu")


def execute(context):
    spec = context["spec"]
    if spec.get("backward") and any(
        0 in (spec.get(key) or []) for key in ("q_lengths", "k_lengths", "seqused_q", "seqused_k")
    ):
        raise ValueError("Empty sequences are forward-only. Regenerate the manifest.")

    import torch_npu  # noqa: F401
    import flash_attn_npu_4 as ops

    if spec["api"] == "combine":
        return common_inputs.execute_combine(context, ops.flash_attn_combine, 4)
    npu = common_inputs.npu
    q, k, v = [common_inputs.operand(context[name], spec) for name in ("q", "k", "v")]
    common = dict(
        softmax_scale=spec["softmax_scale"],
        causal=spec["causal"],
        window_size=tuple(spec["window"]),
        softcap=spec["softcap"],
        qv=common_inputs.operand(context["qv"], spec) if "qv" in context else None,
        learnable_sink=npu(context.get("learnable_sink")),
        deterministic=spec["deterministic"],
        num_splits=spec["num_splits"],
        return_lse=spec["return_aux"],
        pack_gqa=spec.get("pack_gqa"),
    )
    if "disable_scheduler_metadata" in spec:
        common["disable_scheduler_metadata"] = spec["disable_scheduler_metadata"]
    if spec["dtype"] == "fp8":
        scales = ops.BlockScales if spec.get("block_scales") else ops.TensorwiseScales
        common["scales"] = scales(
            *(npu(context.get(name + "_descale")) for name in ("q", "k", "v"))
        )
    if spec.get("flex"):
        from flex_features import options

        if spec["api"] == "fixed":
            common.update(options(context, q, k))
    metadata = None
    if spec["api"] == "fixed":
        result = ops.flash_attn_func(q, k, v, **common)
    else:
        cu_q = _cu(spec["q_lengths"]) if q.ndim == 3 else None
        cu_k = _cu(spec["k_lengths"]) if k.ndim == 3 else None
        if spec.get("flex"):
            common.update(options(context, q, k, cu_q, cu_k))
        used_q = npu(spec.get("seqused_q"))
        used_k = npu(
            spec.get("seqused_k")
            if spec.get("seqused_k") is not None
            else spec["k_lengths"]
            if spec["paged"]
            else None
        )
        if spec["api"] == "scheduler":
            metadata = ops.get_scheduler_metadata(
                spec["max_q"],
                spec["max_k"],
                spec["heads"],
                spec["kv_heads"],
                spec["dim"],
                spec["num_splits"],
                headdim_v=v.size(-1),
                seqused_q=used_q,
                seqused_k=used_k,
                causal=spec["causal"],
                window_size_left=spec["window"][0],
                window_size_right=spec["window"][1],
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                **({"qkv_dtype": q.dtype} if ops.is_ascend950() else {}),
            )
            if not torch.is_tensor(metadata) or metadata.numel() == 0:
                raise RuntimeError("scheduler metadata is empty")
        result = ops.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=spec["max_q"],
            max_seqlen_k=spec["max_k"],
            page_table=npu(context.get("block_table")),
            seqused_q=used_q,
            seqused_k=used_k,
            scheduler_metadata=metadata,
            **common,
        )
    out = result[0] if spec["return_aux"] else result
    actual = {"out": out.detach().cpu()}
    if spec["return_aux"]:
        actual["lse"] = result[1].detach().cpu()
    if spec.get("backward"):
        actual.update(
            common_inputs.gradients(
                context, out, q, k, v, result[1] if spec["return_aux"] else None
            )
        )
    torch.npu.synchronize()
    if spec["api"] == "scheduler":
        actual["metadata_ok"] = torch.tensor(1.0)
    return actual


def run_npu(spec):
    folder = case_dir(spec)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("error.json", "actual.pt", "references.pt", "result.json", "npu.json", "cpu.json"):
        (folder / name).unlink(missing_ok=True)
    write_json(folder / "spec.json", spec)
    context = prepare(spec)
    save_tensor(folder / "inputs.pt", context)
    started = time.monotonic()
    try:
        actual = execute(context)
        save_tensor(folder / "actual.pt", actual)
        write_json(folder / "npu.json", dict(duration_s=time.monotonic() - started))
        return actual
    except Exception:
        save_tensor(folder / "inputs.pt", context)
        write_json(
            folder / "error.json", dict(stage="npu_forward", traceback=traceback.format_exc())
        )
        raise
