# Copyright (c) 2026, Minghua Shen.

"""Contract tests for graph owners that launch the two directions separately."""

import catlass.tla as tla
import pytest
import torch

from flash_attn_npu_4.catlass_dsl import (
    compute_block_sparsity,
    flash_attn_backward,
    flash_attn_forward,
)
from flash_attn_npu_4.catlass_dsl.block_sparsity import transpose_block_sparsity
from . import examples
from .test_utils import DTYPES, check, make_inputs, oracle

pytestmark = pytest.mark.npu


def _offset(t):
    # A contiguous tensor with a deliberately misaligned start address.
    view = t.new_empty(t.numel() + 1)[1:].view(t.shape)
    view.copy_(t.detach())
    return view


@pytest.mark.parametrize("layout", ["BSND", "BNSD"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("loss", ["out", "lse", "both"])
def test_separate_launches(device, layout, dtype, loss):
    cpu, inputs, *_ = make_inputs(device, dtype, sq=17, sk=23)

    def reorder(t):
        return t.transpose(1, 2) if layout == "BNSD" else t

    tensors = [_offset(reorder(t)).requires_grad_() for t in inputs]
    opts = dict(layout=layout, softmax_scale=0.125)
    out, lse = flash_attn_forward(*tensors, **opts)
    assert not out.requires_grad and not lse.requires_grad
    assert lse.shape == (2, 4, 17) and lse.dtype == torch.float32
    expected, logs = oracle(cpu, scale=0.125)
    check(out, reorder(expected))
    check(lse, logs)
    g = torch.randn_like(expected) * 0.2 if loss != "lse" else torch.zeros_like(expected)
    gl = torch.randn_like(logs) * 0.2 if loss != "out" else torch.zeros_like(logs)
    got = flash_attn_backward(
        *tensors,
        _offset(out),
        _offset(lse),
        None if loss == "lse" else _offset(reorder(g).to(device)),
        dlse=None if loss == "out" else _offset(gl.to(device)),
        **opts,
    )
    wanted = torch.autograd.grad((expected, logs), cpu, (g, gl))
    for actual, gold in zip(got, wanted):
        assert not actual.requires_grad
        check(actual, reorder(gold))
    if loss == "lse":
        assert not got[2].count_nonzero()


@tla.jit
def _score(s, b, h, q, k, info, aux, scalars):
    return s * aux[0][h] * scalars[0]


@tla.jit
def _vjp(g, s, b, h, q, k, info, aux, scalars):
    return g * aux[0][h] * scalars[0]


def test_rebind_captures_and_score_vjp(device):
    cpu, inputs, *_ = make_inputs(device, torch.bfloat16, sq=37, sk=49)
    weights = torch.ones(4, device=device)
    for value, scalar in [(0.5, 0.75), (1.25, 1.5)]:
        weights.fill_(value)
        opts = dict(score_mod=_score, aux_tensors=[weights], aux_scalars=(scalar,))
        out, lse = flash_attn_forward(*inputs, **opts)
        g = torch.randn_like(cpu[0]) * 0.2
        grads = flash_attn_backward(*inputs, out, lse, g.to(device), score_mod_bwd=_vjp, **opts)
        expected, logs = oracle(cpu, score_mod=lambda s, b, h, q, k: s * value * scalar)
        wanted = torch.autograd.grad(expected, cpu, g)
        for actual, gold in zip((out, lse, *grads), (expected, logs, *wanted)):
            check(actual, gold)


@pytest.mark.parametrize("transpose", [False, True])
def test_full_and_partial_sparse_lists(device, transpose):
    cpu, inputs, *_ = make_inputs(device, torch.float16, sq=256, sk=256, kh=4)
    mask = examples.mask("causal")
    blocks = compute_block_sparsity(128, 128, 2, 4, 256, 256, mask, None, device)
    assert blocks.mask_block_cnt.any() and blocks.full_block_cnt.any()
    backward = (
        transpose_block_sparsity(blocks, batch_size=2, num_heads=4, seqlen_q=256, seqlen_k=256)
        if transpose
        else None
    )
    opts = dict(mask_mod=mask, block_sparse_tensors=blocks)
    out, lse = flash_attn_forward(*inputs, **opts)
    dout = torch.randn_like(cpu[0]) * 0.2
    grads = flash_attn_backward(
        *inputs, out, lse, dout.to(device), block_sparse_tensors_bwd=backward, **opts
    )
    expected, logs = oracle(cpu, mask_mod=mask)
    wanted = torch.autograd.grad(expected, cpu, dout)
    for actual, gold in zip((out, lse, *grads), (expected, logs, *wanted)):
        check(actual, gold)


def test_validation_and_optional_lse(device):
    _, inputs, *_ = make_inputs(device, torch.float16, sq=9, sk=13)
    assert flash_attn_forward(*inputs, return_lse=False)[1] is None
    out, lse = flash_attn_forward(*inputs)
    with pytest.raises(ValueError, match="layout"):
        flash_attn_forward(*inputs, layout="TND")
    with pytest.raises(ValueError, match="rank-4"):
        flash_attn_forward(*(t.flatten(0, 1) for t in inputs))
    with pytest.raises(ValueError, match="score_mod_bwd"):
        flash_attn_backward(*inputs, out, lse, out, score_mod=_score)
    for name, args, kwargs in (
        ("out", (out[..., :32], lse, out), {}),
        ("lse", (out, lse.half(), out), {}),
        ("dout", (out, lse, out.float()), {}),
        ("dlse", (out, lse, None), {"dlse": lse.transpose(1, 2)}),
    ):
        with pytest.raises(ValueError, match=name):
            flash_attn_backward(*inputs, *args, **kwargs)


def test_cross_stream_strided_inputs(device):
    cpu, inputs, *_ = make_inputs(device, torch.float16, sq=19, sk=27)
    # Producer and consumer share no current stream. Exercise a non-contiguous
    # input layout and broadcast output cotangent without retaining a context.
    caller = torch.npu.current_stream(device)
    producer = torch.npu.Stream(device=device)
    consumer = torch.npu.Stream(device=device)
    producer.wait_stream(caller)
    with torch.npu.stream(producer):
        bnsd = [x.transpose(1, 2) for x in inputs]
        out, lse = flash_attn_forward(*bnsd, layout="BNSD")
    consumer.wait_stream(producer)
    with torch.npu.stream(consumer):
        dout = torch.full((), 0.125, device=device, dtype=out.dtype).expand_as(out)
        grads = flash_attn_backward(*bnsd, out, lse, dout, layout="BNSD")
    caller.wait_stream(consumer)
    expected, _ = oracle(cpu)
    wanted = torch.autograd.grad(expected, cpu, torch.full_like(expected, 0.125))
    for actual, gold in zip(grads, wanted):
        check(actual.transpose(1, 2), gold)
