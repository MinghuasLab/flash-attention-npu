# Copyright (c) 2026, Minghua Shen.

"""fa2 golden: unpack packed tensors, then use the fa3 attention reference."""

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

_ATTENTION = {
    "qkvpacked": "fixed",
    "kvpacked": "fixed",
    "fixed": "fixed",
    "varlen_qkvpacked": "varlen",
    "varlen_kvpacked": "varlen",
    "varlen": "varlen",
    "kvcache": "kvcache",
    "scheduler": "kvcache",
}


def compute_reference(context, low_precision=False):
    spec = context["spec"]
    mapped = dict(spec, api=_ATTENTION[spec["api"]])
    if spec["api"] == "scheduler":
        mapped["metadata"] = True
    context = dict(context, spec=mapped, alibi=context.get("alibi"))
    result = _FA3.compute_reference(context, low_precision)
    if spec["api"] == "scheduler":
        result["metadata_ok"] = torch.tensor(1.0)
    return result
