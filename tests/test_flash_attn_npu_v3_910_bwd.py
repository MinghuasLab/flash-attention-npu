# Copyright (c) 2026, Minghua Shen.

"""Gradient coverage for the ordinary Ascend 910 FA3 backward dispatch."""

import pytest
import torch
import torch_npu

from flash_attn_npu_3 import flash_attn_func

pytestmark = pytest.mark.skipif(
    not torch_npu.npu.is_available() or "Ascend910" not in torch_npu.npu.get_device_name(),
    reason="Ascend 910 FA3 backward only",
)


@pytest.mark.parametrize("head_dim", [64, 128, 192, 256])
@pytest.mark.parametrize("causal", [False, True])
def test_fa3_standard_backward_gradients(head_dim, causal):
    generator = torch.Generator().manual_seed(521)
    sq, sk = (544, 289) if causal else (96, 117)
    q = torch.randn(1, sq, 4, head_dim, generator=generator, dtype=torch.float16)
    k = torch.randn(1, sk, 2, head_dim, generator=generator, dtype=torch.float16)
    v = torch.randn(k.shape, generator=generator, dtype=torch.float16)
    dout = torch.randn(q.shape, generator=generator, dtype=torch.float16)
    scale = head_dim**-0.5

    q_ref, k_ref, v_ref = (x.double().transpose(1, 2).requires_grad_() for x in (q, k, v))
    mask = None
    if causal:
        mask = torch.arange(sk)[None, :] <= torch.arange(sq)[:, None] + sk - sq
    reference = torch.nn.functional.scaled_dot_product_attention(
        q_ref,
        k_ref.repeat_interleave(2, dim=1),
        v_ref.repeat_interleave(2, dim=1),
        attn_mask=mask,
        scale=scale,
    )
    expected = torch.autograd.grad(reference, (q_ref, k_ref, v_ref), dout.double().transpose(1, 2))

    q_npu, k_npu, v_npu = (x.npu().requires_grad_() for x in (q, k, v))
    actual = flash_attn_func(q_npu, k_npu, v_npu, softmax_scale=scale, causal=causal)
    gradients = torch.autograd.grad(actual, (q_npu, k_npu, v_npu), dout.npu())
    for gradient, golden in zip(gradients, expected, strict=True):
        value = gradient.cpu().double().transpose(1, 2)
        torch.testing.assert_close(value, golden, rtol=0.02, atol=0.02)
        assert (value - golden).norm() <= 0.02 * golden.norm()


@pytest.mark.parametrize("pad_q,pad_k", [(False, True), (True, False), (True, True)])
@pytest.mark.parametrize(
    "dim,dtype", [(14, torch.float16), (65, torch.bfloat16), (128, torch.float16)]
)
@pytest.mark.parametrize("empty_prefix", [False, True])
def test_fa3_seqused_padding_boundary(pad_q, pad_k, dim, dtype, empty_prefix):
    """Padding across a tile boundary must preserve valid TND gradients."""
    # Import the 910-only extension after pytest applies the device skip.
    from flash_attn_npu_3.flash_attn_npu_interface import _flash_attn_backward

    rng = torch.Generator().manual_seed(271)
    nq, nk = 103, 194
    q, k, v, do = [
        torch.rand(n, 2, dim, generator=rng).mul(2).sub(1).to(dtype) for n in (nq, nk, nk, nq)
    ]
    scores = (q.float().transpose(0, 1) @ k.float().permute(1, 2, 0)) * dim**-0.5
    out = (scores.softmax(-1) @ v.float().transpose(0, 1)).transpose(0, 1).to(dtype)
    lse = scores.logsumexp(-1)

    def ints(*values):
        return torch.tensor(values, device="npu", dtype=torch.int32)

    def run(size=None):
        sq = size if size and pad_q else nq
        sk = size if size and pad_k else nk

        prefix = int(empty_prefix and size is not None)

        def pack(x, length):
            return (
                torch.nn.functional.pad(x, (0, 0, 0, 0, prefix, length - len(x))).contiguous().npu()
            )

        def offsets(length):
            return ints(0, 1, 1 + length) if prefix else ints(0, length)

        def used(n, padded):
            if not padded or size is None:
                return None
            return ints(0, n) if prefix else ints(n)

        inputs = pack(q, sq), pack(k, sk), pack(v, sk)
        grads = [torch.empty_like(x) for x in inputs]
        _flash_attn_backward(
            pack(do, sq),
            *inputs,
            pack(out, sq),
            torch.nn.functional.pad(lse, (prefix, sq - nq)).npu(),
            offsets(sq),
            offsets(sk),
            used(nq, pad_q),
            used(nk, pad_k),
            sq,
            sk,
            *grads,
            softmax_scale=dim**-0.5,
        )
        return [
            g[prefix : prefix + n].float().cpu() for g, n in zip(grads, (nq, nk, nk), strict=True)
        ]

    compact = run()
    for size in (512, 513):
        for expected, actual in zip(compact, run(size), strict=True):
            assert expected.norm() > 0
            assert (actual - expected).norm() < 1e-4 * expected.norm()


def test_fa3_deterministic_kv_tail_unaligned_headdim():
    """Issue 701: Sk=513 / D=147 DTM grads must stay bitwise-identical."""
    generator = torch.Generator().manual_seed(798693450)
    q = (torch.rand(4, 64, 16, 147, generator=generator) * 2 - 1).half()
    k = (torch.rand(4, 513, 1, 147, generator=generator) * 2 - 1).half()
    v = (torch.rand(4, 513, 1, 147, generator=generator) * 2 - 1).half()
    dout = torch.randn(q.shape, generator=generator).half().npu()
    q, k, v = (x.npu().requires_grad_() for x in (q, k, v))

    def grads():
        out = flash_attn_func(
            q,
            k,
            v,
            causal=False,
            window_size=(730, -1),
            softcap=48.44363020675343,
            pack_gqa=False,
            deterministic=True,
        )
        return [g.detach().cpu() for g in torch.autograd.grad(out, (q, k, v), dout)]

    first = grads()
    for _ in range(7):
        current = grads()
        for actual, expected in zip(current, first, strict=True):
            assert torch.equal(actual, expected)
