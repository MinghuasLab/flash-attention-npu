# Copyright (c) 2026, Minghua Shen.

"""Use the FA3 attention reference for FA2."""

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

_ATTENTION = {
    "fixed": "fixed",
    "varlen": "varlen",
    "kvcache": "kvcache",
    "scheduler": "kvcache",
}


def compute_reference(context, low_precision=False):
    spec = context["spec"]
    mapped = dict(spec, version=2, api=_ATTENTION[spec["api"]])
    if spec["api"] == "scheduler":
        mapped["metadata"] = True
    context = dict(context, spec=mapped, alibi=context.get("alibi"))
    result = _FA3.compute_reference(context, low_precision)
    if spec["api"] == "scheduler":
        result["metadata_ok"] = torch.tensor(1.0)
    return result
