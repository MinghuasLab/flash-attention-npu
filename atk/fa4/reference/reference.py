# Copyright (c) 2026, Minghua Shen.

"""fa4 golden: attention reuses fa3, combine uses the documented logsumexp merge."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


def _fa3_reference():
    path = Path(__file__).resolve().parents[2] / "fa3" / "reference" / "reference.py"
    spec = importlib.util.spec_from_file_location("fa3_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_FA3 = _fa3_reference()
dual_metrics = _FA3.dual_metrics


def _combine_reference(context, low_precision):
    spec = context["spec"]
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[spec["dtype"]]
    work = torch.float32 if low_precision else torch.float64
    partial = context["out_partial"].to(work)
    lse = context["lse_partial"].to(work)
    merged = torch.logsumexp(lse, dim=0)
    weight = torch.exp(lse - merged.unsqueeze(0))
    while weight.ndim < partial.ndim:
        weight = weight.unsqueeze(-1)
    out = (weight * partial).sum(dim=0)
    return {"out": out.to(dtype), "lse": merged.float()}


def compute_reference(context, low_precision=False):
    spec = context["spec"]
    if spec["api"] == "combine":
        return _combine_reference(context, low_precision)
    mapped = "varlen" if spec["api"] == "scheduler" else spec["api"]
    context = dict(context, spec=dict(spec, api=mapped), alibi=context.get("alibi"))
    result = _FA3.compute_reference(context, low_precision)
    if spec["api"] == "scheduler":
        result["metadata_ok"] = torch.tensor(1.0)
    return result
