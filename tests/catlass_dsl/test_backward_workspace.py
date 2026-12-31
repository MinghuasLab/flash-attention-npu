# Copyright (c) 2026, Minghua Shen.

"""Bounded FP32 workspace for long fixed-layout attention."""

import catlass.tla as tla
import pytest
import torch

from flash_attn_npu_4.catlass_dsl import interface, runtime, compute_block_sparsity
from . import examples
from .test_utils import check_attention, make_inputs

pytestmark = pytest.mark.npu


@pytest.mark.parametrize("length", [16768, 20736, 37120])
def test_workspace_policy(length):
    config = dict(cu_q=None, cu_k=None, KH=32, Sq=length, Sk=length)
    group = interface._backward_kv_group(config)
    assert group == 8
    for change in (
        dict(Sq=8192),
        dict(Sk=8192),
        dict(Sk=length - 1),
        dict(cu_k=object()),
        dict(KH=13),
        dict(KH=4),
    ):
        options = dict(config, **change)
        assert interface._backward_kv_group(options) == options["KH"]


@pytest.mark.skipif(
    not (
        hasattr(tla.arch, "atomic_add")
        and hasattr(tla.arch, "sub_exp")
        and all(hasattr(tla, name) for name in ("scatter", "pack", "RegPart"))
    ),
    reason="requires CATLASS SIMT atomics, ExpSub and vector scatter",
)
def test_dense_single_group_workspace(device, monkeypatch):
    # Switch descriptor layouts with the same dtype and callbacks. Check that
    # the cached kernels bind the correct layout and reuse the full buffers.
    bindings = []
    original = runtime._launch

    def record(executor, args, **kwargs):
        if len(args) > 27 and isinstance(args[-2], tuple):
            bindings.append((len(args[-2]), args[7].numel(), args[8].numel()))
        return original(executor, args, **kwargs)

    monkeypatch.setattr(runtime, "_launch", record)
    expected = []
    for length, fields in ((512, 3), (1024, 5), (512, 3)):
        cpu, inputs, *_ = make_inputs(device, torch.bfloat16, heads=4, kh=2, sq=length, sk=length)
        out, lse = interface.flash_attn_func(*inputs, return_lse=True)
        check_attention(cpu, inputs, out, lse)
        expected.append((fields, inputs[1].numel(), inputs[2].numel()))
    assert bindings == expected


@pytest.mark.parametrize("layout", ["BNSD", "BSND"])
@pytest.mark.parametrize("sparse", [False, True])
def test_grouped_backward(device, layout, sparse, monkeypatch):
    # Exercise the real kernel on a small reference with multiple batches,
    # GQA, non-aligned query length and the last partial KV tile.
    cpu, inputs, _, _, _ = make_inputs(device, torch.bfloat16, heads=8, kh=4, sq=199, sk=224)
    native = [t.transpose(1, 2).contiguous() for t in inputs] if layout == "BNSD" else inputs
    mask = examples.mask("causal") if sparse else None
    blocks = (
        compute_block_sparsity(128, 128, 2, 8, 199, 224, mask, None, device) if sparse else None
    )
    monkeypatch.setattr(interface, "_backward_kv_group", lambda config: 2)
    bindings = []
    launches = []
    original = runtime._launch

    def record(executor, args, **kwargs):
        if len(args) > 27 and isinstance(args[-2], tuple) and len(args[-2]) == 5:
            bindings.append((args[7].numel(), args[8].numel()))
        return original(executor, args, **kwargs)

    group_executor = runtime._kv_group_executor

    def observe_groups(executor, heads, group):
        def observe(*bound, **kwargs):
            launches.append((id(bound[7]), id(bound[8]), kwargs["stream"]))
            return executor(*bound, **kwargs)

        return group_executor(observe, heads, group)

    monkeypatch.setattr(runtime, "_kv_group_executor", observe_groups)
    monkeypatch.setattr(runtime, "_launch", record)
    out, lse = interface._flash(
        *native,
        layout=layout,
        softmax_scale=None,
        causal=False,
        window_size=(None, None),
        softcap=0.0,
        score_mod=None,
        score_mod_bwd=None,
        mask_mod=mask,
        block_sparse_tensors=blocks,
        block_sparse_tensors_bwd=None,
        aux_tensors=None,
        aux_scalars=None,
        return_lse=True,
    )
    check_attention(
        cpu,
        inputs,
        out.transpose(1, 2) if layout == "BNSD" else out,
        lse,
        mask_mod=mask,
        loss="both",
    )
    assert len(launches) == 2 and launches[0] == launches[1]
    assert bindings == [(inputs[1].numel() // 2, inputs[2].numel() // 2)]
