# Copyright (c) 2026, Minghua Shen.

"""Prepare exact inputs and execute the public fa3 entry points."""

from __future__ import annotations

import itertools
import json
import os
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

import torch

from specs import ROOT, has_empty_sequence, shapes
from reference import effective_k_lengths
from dropout_mask import capture_forward_rng, decode_signed_mask, regenerate_mask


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


def _prepare_combine(spec):
    rng = torch.Generator().manual_seed(spec["seed"])
    partial_shape, lse_shape = shapes(spec)
    out_partial = torch.randn(partial_shape, generator=rng)
    lse_partial = torch.randn(lse_shape, generator=rng)
    return dict(spec=spec, out_partial=out_partial, lse_partial=lse_partial)


def prepare(spec):
    if spec["api"] == "combine":
        return _prepare_combine(spec)
    if spec["api"] == "scheduler":
        context = prepare(dict(spec, api="kvcache", metadata=True))
        context["spec"] = spec
        return context
    rng = torch.Generator().manual_seed(spec["seed"])
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[spec["dtype"]]

    def tensor(shape):
        dist = spec["distribution"]
        if dist == "zeros":
            x = torch.zeros(shape)
        elif dist.startswith("uniform"):
            bound = 1 if dist == "uniform1" else 5
            x = (torch.rand(shape, generator=rng) * 2 - 1) * bound
        else:
            x = torch.randn(shape, generator=rng) * (0.1 if dist == "normal01" else 1.0)
        return x.to(dtype)

    q, k, v = [tensor(shape) for shape in shapes(spec)]
    context = dict(spec=spec, q=q, k=k, v=v, alibi=None, block_table=None)
    if spec["alibi"] != "none":
        shape = (spec["heads"],) if spec["alibi"] == "head" else (spec["batch"], spec["heads"])
        context["alibi"] = torch.rand(shape, generator=rng)
    if spec["paged"]:
        count = spec["batch"] * spec["pages_per_batch"]
        indices = torch.randperm(count, generator=rng) if spec["shuffled"] else torch.arange(count)
        context["block_table"] = indices.int().reshape(spec["batch"], spec["pages_per_batch"])
    if spec["append"]:
        shape = (spec["batch"], spec["new_length"], spec["kv_heads"], spec["dim"])
        context["k_new"], context["v_new"] = tensor(shape), tensor(shape)
    if spec["backward"]:
        context["dout"] = torch.randn(q.shape, generator=rng).to(dtype)
    return context


def _execute_combine(context):
    import torch_npu  # noqa: F401
    from flash_attn_npu_3 import flash_attn_combine

    spec = context["spec"]
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[spec["dtype"]]
    out, lse = flash_attn_combine(
        context["out_partial"].to("npu"), context["lse_partial"].to("npu"), out_dtype=dtype
    )
    torch.npu.synchronize()
    return {"out": out.detach().cpu(), "lse": lse.detach().cpu()}


def execute(context):
    s = context["spec"]
    if s["backward"] and has_empty_sequence(s):
        raise ValueError("Backward requires nonempty Q and KV sequences. Regenerate the manifest.")

    import torch_npu  # noqa: F401
    from flash_attn_npu_3 import (
        flash_attn_func,
        flash_attn_varlen_func,
        flash_attn_with_kvcache,
        get_scheduler_metadata,
    )

    if s["api"] == "combine":
        return _execute_combine(context)
    scheduler = s["api"] == "scheduler"
    if scheduler:
        s = dict(s, api="kvcache", metadata=True)
        context["spec"] = s

    def npu(x):
        return None if x is None else x.to("npu")

    def operand(x):
        if s["layout"] == "BNSD":
            return x.transpose(1, 2).contiguous().to("npu").transpose(1, 2)
        return x.to("npu").requires_grad_(s["backward"])

    q, k, v = [operand(context[name]) for name in ("q", "k", "v")]
    kwargs = dict(
        softmax_scale=s["softmax_scale"],
        causal=s["causal"],
        window_size=tuple(s["window"]),
        softcap=s["softcap"],
        pack_gqa=s.get("pack_gqa"),
    )
    if s["api"] == "fixed":
        kwargs.update(deterministic=s["deterministic"], return_attn_probs=s["return_aux"])

        def call(**extra):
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

        def call(**extra):
            return flash_attn_varlen_func(
                q, k, v, cuq, cuk, s["max_q"], s["max_k"], **(kwargs | extra)
            )
    else:
        lengths = s["old_lengths"] if s["append"] else effective_k_lengths(s)
        context["resolved_cache_lengths"] = list(lengths)
        gpu_lengths = torch.tensor(lengths, dtype=torch.int32, device="npu")
        cache_lengths = {"none": None, "int": lengths[0], "tensor": gpu_lengths}[s["cache_kind"]]
        metadata = None
        cuq = cuk_new = None
        if s["layout"] == "TND":
            cuq = torch.arange(s["batch"] + 1, dtype=torch.int32, device="npu") * s["sq"]
            q = q.flatten(0, 1)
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
    before = torch.npu.get_rng_state() if s["dropout_p"] else None
    with torch.enable_grad():
        with capture_forward_rng(s["api"]) if s["dropout_p"] else nullcontext([]) as rng_states:
            result = call()
        out = result[0] if s["return_aux"] else result
        if s["api"] == "kvcache" and s["layout"] == "TND":
            out = out.reshape_as(context["q"])
        actual = {"out": out.detach().cpu()}
        if s["return_aux"]:
            lse = result[1].detach().cpu()
            if s["api"] == "kvcache" and s["layout"] == "TND":
                lse = lse.reshape(s["heads"], s["batch"], s["sq"]).permute(1, 0, 2).contiguous()
            actual["lse"] = lse
        if s["dropout_p"]:
            if s["return_aux"]:
                mask = result[2]
            else:
                after = torch.npu.get_rng_state()
                torch.npu.set_rng_state(before)
                with torch.no_grad():
                    mask = call(return_attn_probs=True)[2]
                torch.npu.set_rng_state(after)
            if not rng_states:
                raise RuntimeError("Forward did not return dropout RNG metadata")
            seed, offset = [int(value) for value in rng_states[0].tolist()]
            returned = mask.detach().cpu()
            keep = decode_signed_mask(returned)
            raw_mask = regenerate_mask(s, seed, offset)
            nonzero = returned != 0
            if not torch.equal(keep[nonzero], raw_mask[nonzero]):
                raise RuntimeError(
                    "Returned nonzero dropout signs disagree with the target RNG mask"
                )
            context["drop_mask"] = raw_mask
            context["dropout_rng_state"] = dict(seed=seed, offset=offset)
            context["dropout_mask_diagnostics"] = dict(
                returned_nonzero_count=int(nonzero.sum()),
                kept_zero_count=int(((returned == 0) & keep & raw_mask).sum()),
                returned_nonzero_sign_mismatches=0,
            )
        context["_partial_actual"] = actual
        if s["backward"]:
            context["_failure_phase"] = "backward"
            grads = torch.autograd.grad(out, (q, k, v), context["dout"].to("npu"))
            actual.update(
                {name: x.detach().cpu().float() for name, x in zip(("dq", "dk", "dv"), grads)}
            )
        if s["api"] == "kvcache":
            actual["k_cache"], actual["v_cache"] = k.cpu(), v.cpu()
        if scheduler:
            if metadata is None or not torch.is_tensor(metadata) or metadata.numel() == 0:
                raise RuntimeError("scheduler metadata is empty")
            actual["metadata_ok"] = torch.tensor(1.0)
            context["spec"] = dict(s, api="scheduler")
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
        return actual["out"]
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
