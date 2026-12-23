# Copyright (c) 2026, Minghua Shen.

"""Prepare exact inputs and execute the public fa3 entry points."""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

import torch

from specs import ROOT, has_empty_sequence, shapes
from reference import effective_k_lengths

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


def execute(context):
    s = context["spec"]
    if s["backward"] and has_empty_sequence(s):
        raise ValueError("Backward requires nonempty Q and KV sequences. Regenerate the manifest.")

    import torch_npu  # noqa: F401
    from flash_attn_npu_3 import (
        flash_attn_combine,
        flash_attn_func,
        flash_attn_varlen_func,
        flash_attn_with_kvcache,
        get_scheduler_metadata,
    )

    if s["api"] == "combine":
        return common_inputs.execute_combine(context, flash_attn_combine, 3)
    npu = common_inputs.npu
    q, k, v = [common_inputs.operand(context[name], s) for name in ("q", "k", "v")]
    kwargs = dict(
        softmax_scale=s["softmax_scale"],
        causal=s["causal"],
        window_size=tuple(s["window"]),
        softcap=s["softcap"],
        pack_gqa=s.get("pack_gqa"),
        num_splits=s["num_splits"],
        qv=common_inputs.operand(context["qv"], s) if "qv" in context else None,
        **{
            key: npu(context[key])
            for key in ("q_descale", "k_descale", "v_descale")
            if key in context
        },
    )
    custom = nullcontext()
    if s["api"] == "fixed":
        kwargs.update(deterministic=s["deterministic"], return_attn_probs=s["return_aux"])

        def call(**extra):
            if s.get("qkvpacked"):
                from flash_attn_npu_3.flash_attn_npu_interface import flash_attn_qkvpacked_func

                packed = (
                    torch.stack((q, k, v), dim=2)
                    if s["heads"] == s["kv_heads"]
                    else torch.cat((q, k, v), dim=2)
                )
                args = {
                    k: v for k, v in kwargs.items() if k not in ("num_splits", "pack_gqa", "qv")
                }
                return flash_attn_qkvpacked_func(packed, num_heads_q=s["heads"], **args)
            return flash_attn_func(q, k, v, **(kwargs | extra))
    elif s["api"] == "varlen":
        cuq = torch.tensor(
            [0, *itertools.accumulate(s["q_lengths"])], dtype=torch.int32, device="npu"
        )
        cuk = torch.tensor(
            [0, *itertools.accumulate(s["k_lengths"])], dtype=torch.int32, device="npu"
        )
        kwargs.update(deterministic=s["deterministic"], return_attn_probs=s["return_aux"])
        kwargs.update(
            {
                name: None
                if s.get(name) is None
                else torch.tensor(s[name], dtype=torch.int32, device="npu")
                for name in ("seqused_q", "seqused_k")
            }
        )

        for key in ("attn_mask", "attn_mask_packed_keep"):
            if key in context:
                kwargs[key] = npu(context[key])

        def call(**extra):
            return flash_attn_varlen_func(
                q, k, v, cuq, cuk, s["max_q"], s["max_k"], **(kwargs | extra)
            )
    else:
        if s.get("custom_mask"):
            from flash_attn_npu_3.custom_mask import fa3_custom_mask

            custom = fa3_custom_mask(
                npu(context.get("attn_mask", context.get("attn_mask_packed_keep")))
            )
        lengths = s["old_lengths"] if s["append"] else effective_k_lengths(s)
        context["resolved_cache_lengths"] = list(lengths)
        gpu_lengths = torch.tensor(lengths, dtype=torch.int32, device="npu")
        cache_lengths = {"none": None, "int": lengths[0], "tensor": gpu_lengths}[s["cache_kind"]]
        metadata = None
        cuq = cuk_new = None
        if s["layout"] == "TND":
            cuq = npu([0, *itertools.accumulate(s["q_lengths"])])
            if q.ndim == 4:
                q = q.flatten(0, 1)
                if kwargs["qv"] is not None:
                    kwargs["qv"] = kwargs["qv"].flatten(0, 1)
            if s["append"]:
                cuk_new = (
                    torch.arange(s["batch"] + 1, dtype=torch.int32, device="npu") * s["new_length"]
                )
        if s["metadata"]:
            metadata = get_scheduler_metadata(
                s["batch"],
                s["sq"],
                s["capacity"],
                s["heads"],
                s["kv_heads"],
                s["dim"],
                gpu_lengths,
                qkv_dtype=q.dtype,
                headdim_v=v.size(-1),
                cu_seqlens_q=cuq,
                cu_seqlens_k_new=cuk_new,
                max_seqlen_k_new=s["new_length"],
                page_size=s["page_size"] if s["paged"] else None,
                causal=s["causal"],
                window_size=tuple(s["window"]),
                has_softcap=s["softcap"] > 0,
                num_splits=s["num_splits"],
            )

        kwargs.update(
            k=npu(context.get("k_new")),
            v=npu(context.get("v_new")),
            rotary_cos=None,
            rotary_sin=None,
            rotary_interleaved=True,
            cache_seqlens=cache_lengths,
            cache_batch_idx=None,
            cache_leftpad=None,
            page_table=npu(context["block_table"]),
            num_splits=s["num_splits"],
            scheduler_metadata=metadata,
            return_softmax_lse=s["return_aux"],
        )
        if cuq is not None:
            kwargs.update(cu_seqlens_q=cuq, max_seqlen_q=s["sq"], cu_seqlens_k_new=cuk_new)

        def call(**extra):
            return flash_attn_with_kvcache(q, k, v, **(kwargs | extra))

    torch.npu.manual_seed(s["seed"])
    with torch.enable_grad():
        with custom:
            result = call()
        out = result[0] if s["return_aux"] else result
        if s["api"] == "kvcache" and s["layout"] == "TND" and context["q"].ndim == 4:
            out = out.reshape(*context["q"].shape[:-1], v.size(-1))
        actual = {"out": out.detach().cpu()}
        if s["return_aux"]:
            lse = result[1].detach().cpu()
            if s["api"] == "kvcache" and s["layout"] == "TND" and context["q"].ndim == 4:
                lse = lse.reshape(s["heads"], s["batch"], s["sq"]).permute(1, 0, 2).contiguous()
            actual["lse"] = lse
        context["_partial_actual"] = actual
        if s["backward"]:
            context["_failure_phase"] = "backward"
            actual.update(common_inputs.gradients(context, out, q, k, v))
        if s["api"] == "kvcache":
            actual["k_cache"], actual["v_cache"] = k.cpu(), v.cpu()
    torch.npu.synchronize()
    context.pop("_partial_actual", None)
    context.pop("_failure_phase", None)
    return actual


def run_npu(spec):
    folder = case_dir(spec)
    folder.mkdir(parents=True, exist_ok=True)
    # Reproduction/recovery may intentionally reuse this case directory.
    # Old verdicts must not leak into a new execution of the same frozen case.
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
        partial = context.pop("_partial_actual", None)
        if partial is not None:
            save_tensor(folder / "actual.pt", partial)
        save_tensor(folder / "inputs.pt", context)
        write_json(
            folder / "error.json",
            dict(
                stage="npu_" + context.get("_failure_phase", "forward"),
                traceback=traceback.format_exc(),
            ),
        )
        raise
