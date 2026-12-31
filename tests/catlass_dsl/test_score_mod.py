# Copyright (c) 2026, Minghua Shen.

"""Fixed-layout score callbacks and their explicit device VJPs."""

import catlass.tla as tla
import pytest
import torch
from .score_mod_definitions import get_score_pair, make_score_aux
from .test_utils import DTYPES, check_attention, make_inputs, run

from flash_attn_npu_4.catlass_dsl import flash_attn_func
from flash_attn_npu_4.catlass_dsl.mods import Mod

pytestmark = pytest.mark.npu


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "name", ("identity", "causal", "alibi", "squared", "batch_bias", "dual_buffer")
)
def test_score_mod_forward_backward(device, dtype, name):
    score, backward = get_score_pair(name)
    run(device, dtype, score=score, bwd=backward, aux=make_score_aux(name))


@pytest.mark.parametrize("sk", [256, 257])
def test_simt_alibi_full_and_partial_tiles(device, sk):
    score, backward = get_score_pair("alibi")
    cpu, inputs, *_ = make_inputs(device, torch.bfloat16, sq=256, sk=sk)
    out, lse = flash_attn_func(
        *inputs, score_mod=score.simt, score_mod_bwd=backward.simt, return_lse=True
    )
    check_attention(cpu, inputs, out, lse, score_mod=score)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "name",
    ("rel_bias_clamped", "sliding_window", "block_diagonal", "stress_multi_buffer"),
)
def test_score_boundaries(device, dtype, name):
    score, backward = get_score_pair(name)
    run(
        device,
        dtype,
        score=score,
        bwd=backward,
        aux=make_score_aux(name, length=641),
        sq=641,
        sk=577,
    )


@tla.jit
def _constant_score(s, b, h, q, k, info, aux, scalars):
    return tla.Float32(2.0)


@tla.jit
def _constant_bwd(g, s, b, h, q, k, info, aux, scalars):
    return tla.Float32(0.0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_constant_score_zero_qk_gradients(device, dtype):
    forward = Mod(_constant_score, torch_ref=lambda s, b, h, q, k, info, aux, scalars: 2.0)
    run(device, dtype, score=forward, bwd=Mod(_constant_bwd))


def test_squared_score_with_one_key_has_zero_output_score_gradient(device):
    score, backward = get_score_pair("squared")
    generator = torch.Generator().manual_seed(42)

    def make_input(length, scale, requires_grad=True):
        tensor = torch.randn((1, length, 1, 128), generator=generator) * scale
        return tensor.to(device=device, dtype=torch.float16).requires_grad_(requires_grad)

    q = make_input(16, 24)
    k = make_input(1, 3000)
    v = make_input(1, 200)
    dout = make_input(16, 1, requires_grad=False)
    output, _ = flash_attn_func(q, k, v, score_mod=score.simt, score_mod_bwd=backward.simt)
    dq, dk, dv = torch.autograd.grad(output, (q, k, v), dout)

    assert torch.count_nonzero(dq).item() == 0
    assert torch.count_nonzero(dk).item() == 0
    torch.testing.assert_close(dv.cpu(), dout.cpu().float().sum(dim=1, keepdim=True).half())
