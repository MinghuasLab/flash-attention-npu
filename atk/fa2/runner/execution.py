# Copyright (c) 2026, Minghua Shen.

"""Execute the public fa2 entry points."""

from __future__ import annotations

import importlib.util
import itertools
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch

from specs import ROOT, VARLEN, shapes

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import flash_atk as common_inputs  # noqa: E402


def _dropout_tools():
    path = Path(__file__).resolve().parents[2] / "fa3" / "reference" / "dropout_mask.py"
    spec = importlib.util.spec_from_file_location("fa2_dropout_mask", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def _cu(lengths, device):
    return torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device=device)


def execute(context):
    import torch_npu  # noqa: F401
    import flash_attn_npu as ops

    spec = context["spec"]
    npu = common_inputs.npu
    q, k, v = [common_inputs.operand(context[name], spec) for name in ("q", "k", "v")]
    slopes = npu(context.get("alibi"))
    # Request the signed mask for dropout backward, including the fast eager
    # path that otherwise returns no Python-accessible RNG state.
    aux = spec["return_aux"] or (spec["backward"] and spec["dropout_p"] > 0)
    common = dict(
        dropout_p=spec["dropout_p"],
        softmax_scale=spec["softmax_scale"],
        causal=spec["causal"],
        window_size=tuple(spec["window"]),
        softcap=spec["softcap"],
        return_attn_probs=aux,
        alibi_slopes=slopes,
        deterministic=spec["deterministic"],
    )
    api = spec["api"]

    def invoke():
        if api == "qkvpacked":
            return ops.flash_attn_qkvpacked_func(torch.stack((q, k, v), dim=2), **common)
        if api == "kvpacked":
            return ops.flash_attn_kvpacked_func(q, torch.stack((k, v), dim=2), **common)
        if api == "fixed":
            return ops.flash_attn_func(q, k, v, **common)
        if api == "varlen_qkvpacked":
            cu = _cu(spec["q_lengths"], "npu")
            return ops.flash_attn_varlen_qkvpacked_func(
                torch.stack((q, k, v), dim=1), cu, spec["max_q"], **common
            )
        if api == "varlen_kvpacked":
            return ops.flash_attn_varlen_kvpacked_func(
                q,
                torch.stack((k, v), dim=1),
                _cu(spec["q_lengths"], "npu"),
                _cu(spec["k_lengths"], "npu"),
                spec["max_q"],
                spec["max_k"],
                **common,
            )
        if api == "varlen":
            return ops.flash_attn_varlen_func(
                q,
                k,
                v,
                _cu(spec["q_lengths"], "npu"),
                _cu(spec["k_lengths"], "npu"),
                spec["max_q"],
                spec["max_k"],
                block_table=npu(context.get("block_table")),
                **common,
            )
        lengths = npu(spec["old_lengths"] if spec["append"] else spec["k_lengths"])
        metadata = None
        if api == "scheduler":
            metadata = ops.get_scheduler_metadata(
                spec["batch"],
                spec["sq"],
                spec["capacity"],
                spec["heads"],
                spec["kv_heads"],
                spec["dim"],
                lengths,
                qkv_dtype=q.dtype,
                page_size=spec["page_size"] if spec["paged"] else None,
                causal=spec["causal"],
                window_size=tuple(spec["window"]),
                softcap=spec["softcap"],
                num_splits=spec["num_splits"],
                softmax_scale=spec["softmax_scale"],
                alibi_slopes_batch_stride=spec["heads"]
                if slopes is not None and slopes.ndim == 2
                else 0,
            )
            if not torch.is_tensor(metadata) or metadata.numel() == 0:
                raise RuntimeError("scheduler metadata is empty")
        table = context["block_table"]
        return ops.flash_attn_with_kvcache(
            q,
            k,
            v,
            k=npu(context.get("k_new")),
            v=npu(context.get("v_new")),
            cache_seqlens={"tensor": lengths, "int": int(lengths[0]), "none": None}[
                spec["cache_kind"]
            ],
            alibi_slopes=slopes,
            num_splits=spec["num_splits"],
            return_softmax_lse=aux,
            block_table=None if table is None else table.to("npu"),
            softmax_scale=spec["softmax_scale"],
            causal=spec["causal"],
            window_size=tuple(spec["window"]),
            softcap=spec["softcap"],
            scheduler_metadata=metadata,
        )

    torch.npu.manual_seed(spec["seed"])
    if spec["dropout_p"]:
        tools = _dropout_tools()
        with tools.capture_forward_rng("varlen" if api in VARLEN else "fixed") as states:
            result = invoke()
        if not states:
            raise RuntimeError("Forward did not return dropout RNG metadata")
        seed, offset = [int(value) for value in states[0].tolist()]
        context["drop_mask"] = tools.regenerate_mask(spec, seed, offset)
        if aux:
            tools.validate_signed_mask(spec, context["drop_mask"], result[2])
    else:
        result = invoke()
    out = result[0] if aux else result
    actual = {"out": out.detach().cpu()}
    if spec["return_aux"]:
        actual["lse"] = result[1].detach().cpu()
    if spec["backward"]:
        actual.update(common_inputs.gradients(context, out, q, k, v))
    torch.npu.synchronize()
    if api in ("kvcache", "scheduler"):
        actual["k_cache"] = k.detach().cpu()
        actual["v_cache"] = v.detach().cpu()
    if api == "scheduler":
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
        save_tensor(folder / "inputs.pt", context)
        save_tensor(folder / "actual.pt", actual)
        write_json(folder / "npu.json", dict(duration_s=time.monotonic() - started))
        return actual
    except Exception:
        save_tensor(folder / "inputs.pt", context)
        write_json(
            folder / "error.json", dict(stage="npu_forward", traceback=traceback.format_exc())
        )
        raise
