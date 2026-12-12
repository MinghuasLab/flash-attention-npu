# Copyright (c) 2026, Minghua Shen.

"""Execute the public fa4 entry points."""

from __future__ import annotations

import itertools
import json
import os
import time
import traceback
from pathlib import Path

import torch

from specs import ROOT, shapes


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
    rng = torch.Generator().manual_seed(spec["seed"])
    if spec["api"] == "combine":
        partial_shape, lse_shape = shapes(spec)
        return dict(
            spec=spec,
            out_partial=torch.randn(partial_shape, generator=rng),
            lse_partial=torch.randn(lse_shape, generator=rng),
        )
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[spec["dtype"]]
    q, k, v = [torch.randn(shape, generator=rng).to(dtype) for shape in shapes(spec)]
    return dict(spec=spec, q=q, k=k, v=v)


def _cu(lengths):
    return torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device="npu")


def execute(context):
    spec = context["spec"]
    if spec.get("backward"):
        raise ValueError("The FA4 ATK runner is forward-only. Regenerate the manifest.")

    import torch_npu  # noqa: F401
    import flash_attn_npu_4 as ops

    if spec["api"] == "combine":
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[spec["dtype"]]
        out, lse = ops.flash_attn_combine(
            context["out_partial"].to("npu"), context["lse_partial"].to("npu"), out_dtype=dtype
        )
        torch.npu.synchronize()
        return {"out": out.detach().cpu(), "lse": lse.detach().cpu()}
    q, k, v = [x.to("npu") for x in (context["q"], context["k"], context["v"])]
    common = dict(
        softmax_scale=spec["softmax_scale"],
        causal=spec["causal"],
        window_size=tuple(spec["window"]),
        softcap=spec["softcap"],
    )
    metadata = None
    if spec["api"] == "fixed":
        out, lse = ops.flash_attn_func(q, k, v, return_lse=True, **common)
    else:
        cu_q, cu_k = _cu(spec["q_lengths"]), _cu(spec["k_lengths"])
        if spec["api"] == "scheduler":
            metadata = ops.get_scheduler_metadata(
                spec["max_q"],
                spec["max_k"],
                spec["heads"],
                spec["kv_heads"],
                spec["dim"],
                0,
                causal=spec["causal"],
                window_size_left=spec["window"][0],
                window_size_right=spec["window"][1],
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
            )
            if not torch.is_tensor(metadata) or metadata.numel() == 0:
                raise RuntimeError("scheduler metadata is empty")
        out, lse = ops.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=spec["max_q"],
            max_seqlen_k=spec["max_k"],
            return_lse=True,
            scheduler_metadata=metadata,
            **common,
        )
    torch.npu.synchronize()
    actual = {"out": out.detach().cpu(), "lse": lse.detach().cpu()}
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
        return actual["out"]
    except Exception:
        save_tensor(folder / "inputs.pt", context)
        write_json(
            folder / "error.json", dict(stage="npu_forward", traceback=traceback.format_exc())
        )
        raise
