# Copyright (c) 2026, Minghua Shen.

"""Exercise the shared FA2 autograd entry and the packed gradient storage."""

import pytest
import torch
import torch_npu

if not torch_npu.npu.is_available() or "Ascend910" not in torch_npu.npu.get_device_name():
    pytest.skip("FA2 requires Ascend 910", allow_module_level=True)

import flash_attn_npu as fa2  # noqa: E402


# Create a differentiable NPU input from a view into a larger allocation.
def inputs(shape, dtype):
    # A contiguous view can still have nonzero storage_offset.
    storage = torch.randn((2, *shape), device="npu", dtype=dtype)
    return storage[1].requires_grad_()


# Compare the NPU result and CPU reference in float32.
def compare(actual, expected):
    torch.testing.assert_close(actual.float().cpu(), expected.float().cpu(), rtol=0.035, atol=0.015)


# Verify outputs and input gradients for all six FA2 APIs in eager and AOT modes.
@pytest.mark.parametrize("varlen", [False, True], ids=["fixed", "varlen"])
@pytest.mark.parametrize("packing", ["separate", "qkv", "kv"])
@pytest.mark.parametrize("backend", [None, "aot_eager"], ids=["eager", "aot"])
def test_fa2_cpp_autograd_matches_reference(varlen, packing, backend):
    dtype = torch.bfloat16 if packing == "kv" else torch.float16
    q_heads, kv_heads = (4, 2) if packing == "kv" else (2, 2)
    head_dim = 65 if packing == "qkv" else 96
    shape = (37,) if varlen else (2, 24)
    q, k, v = [inputs((*shape, heads, head_dim), dtype) for heads in (q_heads, kv_heads, kv_heads)]
    if varlen:
        cu = torch.tensor([0, 13, 37], device="npu", dtype=torch.int32)
        args = (cu, cu, 24, 24)
    else:
        args = ()
    kwargs = dict(causal=True, softcap=8.0, window_size=(3, 0), deterministic=True)

    prefix = "flash_attn_varlen" if varlen else "flash_attn"
    if packing == "qkv":
        qkv = torch.stack((q, k, v), dim=-3).detach().requires_grad_()
        args = (cu, 24) if varlen else ()
        attention = getattr(fa2, prefix + "_qkvpacked_func")
        leaves = (qkv,)
    elif packing == "kv":
        kv = torch.stack((k, v), dim=-3).detach().requires_grad_()
        attention = getattr(fa2, prefix + "_kvpacked_func")
        leaves = (q, kv)
    else:
        attention = getattr(fa2, prefix + "_func")
        leaves = (q, k, v)

    # Bind the call options so AOT compilation receives only the tensor operands.
    def forward(*operands):
        return attention(*operands, *args, **kwargs)

    dispatch = torch.compile(forward, backend=backend, fullgraph=True) if backend else forward
    out = dispatch(*leaves)
    expected_node = "CompiledFunctionBackward" if backend else "Fa2Attention"
    assert expected_node in out.grad_fn.name()
    dout = inputs(tuple(out.shape), dtype).detach()
    grads = torch.autograd.grad(out, leaves, dout)

    # Use Q/K/V with independent CPU gradients so packed outputs and gradients
    # are checked against the math, including the different storage offsets.
    ref_inputs = [t.detach().cpu().float().requires_grad_() for t in (q, k, v)]

    # Compute masked attention with softcap and expand KV heads for grouped-query attention.
    def reference(qq, kk, vv):
        kk = kk.repeat_interleave(q_heads // kv_heads, dim=-2)
        vv = vv.repeat_interleave(q_heads // kv_heads, dim=-2)
        pos = torch.arange(qq.shape[-3])
        distance = pos[:, None] - pos[None, :]
        logits = torch.einsum("...qhd,...khd->...hqk", qq, kk) * head_dim**-0.5
        logits = (logits / 8.0).tanh() * 8.0
        weights = logits.masked_fill((distance < 0) | (distance > 3), -torch.inf).softmax(dim=-1)
        return torch.einsum("...hqk,...khd->...qhd", weights, vv)

    if varlen:
        begin, end = (0, 13), (13, 37)
        expected = torch.cat([reference(*(t[i:j] for t in ref_inputs)) for i, j in zip(begin, end)])
    else:
        expected = reference(*ref_inputs)
    expected_grads = torch.autograd.grad(expected, ref_inputs, dout.cpu().float())
    compare(out, expected)
    if packing == "qkv":
        compare(grads[0], torch.stack(expected_grads, dim=-3))
    elif packing == "kv":
        compare(grads[0], expected_grads[0])
        compare(grads[1], torch.stack(expected_grads[1:], dim=-3))
    else:
        for actual, reference_ in zip(grads, expected_grads):
            compare(actual, reference_)
