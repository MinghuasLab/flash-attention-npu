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


def compute_reference(context, low_precision=False):
    spec = context["spec"]
    mapped = "varlen" if spec["api"] == "scheduler" else spec["api"]
    context = dict(context, spec=dict(spec, api=mapped, version=4), alibi=context.get("alibi"))
    result = _FA3.compute_reference(context, low_precision)
    if spec["api"] == "scheduler":
        result["metadata_ok"] = torch.tensor(1.0)
    return result
