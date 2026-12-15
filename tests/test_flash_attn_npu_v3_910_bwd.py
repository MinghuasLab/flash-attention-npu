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
