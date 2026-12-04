# Copyright (c) 2026, Minghua Shen.
"""Numerical and bitwise regression tests for deterministic A5 column schedules."""

from functools import partial
from itertools import accumulate

import pytest
import torch

from tests.fa_small_op_golden import golden_tnd_bwd_from_fwd


column_cases = pytest.mark.parametrize(
    "layout,lengths,hq,hkv,dim,causal,dtype,kv_lengths",
    [
        pytest.param(layout, lengths, hq, hkv, dim, causal, dtype, None, id=f"{layout}-{name}")
        for name, layouts, lengths, hq, hkv, dim, causal, dtype in [
            ("head-dense", ("bsnd", "tnd"), (512,) * 7, 16, 16, 128, False, torch.bfloat16),
            ("head-causal", ("bsnd", "tnd"), (512,) * 7, 16, 16, 128, True, torch.bfloat16),
            ("gqa-fold", ("bsnd", "tnd"), (256,) * 2, 32, 16, 128, True, torch.bfloat16),
            ("gqa-columns", ("bsnd", "tnd-max-kv"), (1024,) * 7, 2, 1, 128, False, torch.bfloat16),
            ("balanced", ("bsnd",), (256,), 2, 1, 128, True, torch.bfloat16),
            ("balanced", ("tnd",), (1024, 512), 4, 4, 128, False, torch.bfloat16),
            ("ragged", ("tnd",), (1024, 512), 4, 4, 256, True, torch.bfloat16),
            ("padded", ("tnd",), (1024,) * 7, 1, 1, 128, False, torch.bfloat16),
            ("short-pair", ("tnd",), (512,), 32, 8, 128, False, torch.bfloat16),
            ("short-pair-1024", ("tnd",), (1024,), 32, 8, 128, False, torch.bfloat16),
            ("short-pair-causal", ("tnd",), (512,), 32, 8, 128, True, torch.bfloat16),
            ("wide-swizzle", ("bsnd", "tnd"), (4096,), 1, 1, 256, False, torch.bfloat16),
            ("wide-fp16", ("bsnd", "tnd"), (4096,), 1, 1, 256, False, torch.float16),
            ("batch-512", ("tnd",), (2, 3) * 256, 2, 2, 128, True, torch.bfloat16),
            ("three-token-head", ("tnd",), (3,) * 129, 4, 4, 128, True, torch.bfloat16),
            ("ragged-head", ("tnd",), (129, 143) * 65, 2, 2, 128, False, torch.bfloat16),
            ("mla", ("tnd",), (128, 256), 4, 2, (192, 128), True, torch.float16),
            ("mla-batch-129", ("tnd",), (256,) * 129, 4, 2, (192, 128), True, torch.float16),
            ("mla-single-batch", ("tnd",), (256,), 16, 8, (192, 128), True, torch.bfloat16),
            ("mla-columns", ("tnd",), (256,) * 4, 16, 8, (192, 128), True, torch.float16),
            ("small-fp16", ("tnd",), (512,), 4, 4, 128, False, torch.float16),
        ]
        for layout in layouts
    ]
    + [
        pytest.param(
            "tnd", (3,) * 129, 2, 2, 128, False, torch.bfloat16, (129,) * 129, id="tnd-short-cross"
        )
    ],
)


def check_det_column_gradients(backend, layout, lengths, hq, hkv, dim, causal, dtype, kv_lengths):
    gen = torch.Generator().manual_seed(42)
    cu = list(accumulate(lengths, initial=0))
    kv_lengths = lengths if kv_lengths is None else kv_lengths
    cu_k = list(accumulate(kv_lengths, initial=0))
    qk_dim, v_dim = dim if isinstance(dim, tuple) else (dim, dim)
    scale = qk_dim**-0.5

    def inputs(tokens, heads, width):
        return (torch.rand((tokens, heads, width), generator=gen) * 2 - 1).to(dtype)

    q, k = inputs(cu[-1], hq, qk_dim), inputs(cu_k[-1], hkv, qk_dim)
    v, dout = inputs(cu_k[-1], hkv, v_dim), inputs(cu[-1], hq, v_dim)
    out, lse = backend.torch_ref_fwd_tnd(q, k, v, cu, cu_k, scale, causal, -1, -1)
    expected = golden_tnd_bwd_from_fwd(
        q,
        k,
        v,
        dout,
        out,
        lse,
        hq,
        hkv,
        lengths,
        kv_lengths,
        scale,
        0.0,
        0.0,
        causal,
        -1,
        -1,
        gtype=torch.float64,
    )
    tensors = [x.npu() for x in (q, k, v, dout, out)]
    if layout != "bsnd":
        # A conservative KV bound selects the packed GQA column planner.
        max_kv = max(kv_lengths) + (128 if layout == "tnd-max-kv" else 0)
        offsets = torch.tensor(cu, dtype=torch.int32, device="npu")
        run = partial(
            backend.run_bwd_varlen,
            *tensors,
            lse.npu(),
            offsets,
            torch.tensor(cu_k, dtype=torch.int32, device="npu"),
            max(lengths),
            max_kv,
            scale,
            causal,
            True,
            -1,
            -1,
        )
    else:
        batch = len(lengths)
        dense = [x.unflatten(0, (batch, lengths[0])) for x in tensors]
        dense_lse = lse.unflatten(1, (batch, lengths[0])).transpose(0, 1).contiguous().npu()
        run = partial(backend.run_bwd_bsnd, *dense, dense_lse, scale, causal, True, -1, -1)

    baseline = run()
    for name, grad, ref in zip(("dQ", "dK", "dV"), baseline, expected):
        actual = grad.cpu().reshape_as(ref)
        torch.testing.assert_close(actual, ref, rtol=1e-2, atol=1e-2)
        assert (actual.float() - ref.float()).norm() <= 0.01 * ref.float().norm(), name

    for i in range(100):
        for name, grad, first in zip(("dQ", "dK", "dV"), run(), baseline):
            assert torch.equal(grad.view(torch.int16), first.view(torch.int16)), (
                f"{name}, repeat {i + 1}"
            )
