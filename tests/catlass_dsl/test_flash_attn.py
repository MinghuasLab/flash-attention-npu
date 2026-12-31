# Copyright (c) 2026, Minghua Shen.

"""Fixed attention, LSE losses, empty inputs and strided views."""

import catlass.tla as tla
import pytest
import torch
from . import examples
from .test_utils import DTYPES, check, check_attention, make_inputs, oracle

from flash_attn_npu_4.catlass_dsl import flash_attn_func, flash_attn_varlen_func, runtime
from flash_attn_npu_4.catlass_dsl.block_sparsity import BlockSparseTensorsTorch

pytestmark = pytest.mark.npu
ENTRIES = (flash_attn_func, flash_attn_varlen_func)


@pytest.mark.skipif(
    not (hasattr(tla.arch, "atomic_add") and hasattr(tla.arch, "sub_exp")),
    reason="requires CATLASS SIMT atomics and ExpSub",
)
@pytest.mark.parametrize("heads,loss,expected", [(2, "out", 4), (4, "out", 6), (2, "both", 7)])
def test_bf16_dense_backward_waves(device, monkeypatch, heads, loss, expected):
    # Eight and sixteen uniform tiles on seven cores need two and three waves.
    # With dLSE, the original backward schedule still uses all seven cores.
    cpu, inputs, *_ = make_inputs(device, torch.bfloat16, sq=256, sk=256, heads=heads, kh=heads)
    monkeypatch.setattr(runtime, "_cores", lambda device: 7)
    plans = []
    original = runtime._make_attention_plan

    def record(*args, **kwargs):
        plan = original(*args, **kwargs)
        plans.append((plan.backward, plan.block_num))
        return plan

    monkeypatch.setattr(runtime, "_make_attention_plan", record)
    out, lse = flash_attn_func(*inputs, return_lse=True)
    check_attention(cpu, inputs, out, lse, loss=loss)
    assert plans == [(False, 7), (True, expected)]


@pytest.mark.skipif(
    not (hasattr(tla.arch, "atomic_add") and hasattr(tla.arch, "sub_exp")),
    reason="requires CATLASS SIMT atomics and ExpSub",
)
def test_bf16_concentrated_multiblock(device):
    # Multiple workers start at different KV blocks. Most rows have a
    # distinct peak, and both signs occur in every pair of feature lanes.
    generator = torch.Generator().manual_seed(394)
    q, k, v, dout = [
        torch.randn((1, 1024, 2, 128), dtype=torch.bfloat16, generator=generator) * scale
        for scale in (6, 6, 1, 1)
    ]
    cpu = [t.requires_grad_() for t in (q, k, v)]
    inputs = [t.detach().to(device).requires_grad_() for t in cpu]
    out, lse = flash_attn_func(*inputs, return_lse=True)
    expected, el = oracle(cpu)
    grads = torch.autograd.grad(out, inputs, dout.to(device))
    wanted = torch.autograd.grad(expected, cpu, dout)
    for actual, gold in zip((out, lse, *grads), (expected, el, *wanted)):
        check(actual, gold)


@pytest.mark.skipif(
    not (hasattr(tla.arch, "atomic_add") and hasattr(tla.arch, "sub_exp")),
    reason="requires CATLASS SIMT atomics and ExpSub",
)
@pytest.mark.parametrize("mode", ["dense", "sparse", "masked", "indexed", "mixed"])
def test_bf16_concentrated_attention_gradients(device, mode):
    """A BF16 output rounded to one still has a nonzero softmax derivative (#638)."""
    q, k, v, dout = [torch.zeros((1, 256, 1, 128), dtype=torch.bfloat16) for _ in range(4)]
    q[..., 0] = 32
    peak = 197 if mode in ("masked", "indexed") else 0
    k[:, peak, :, 0] = 4.25
    v[:, peak, :, 0] = 1
    dout[..., 0] = 1
    options, reference = {}, {}
    if mode == "mixed":
        # Alternate two peaks in different KV tiles and leave some rows uniform.
        q[:, ::2, :, 0] = -32
        q[:, 1::4, :, 0] = 0
        k[:, -1, :, 0] = -4.25
        v[:, -1, :, 0] = -1
    elif mode in ("masked", "indexed"):
        # Only the second query block sees the peak. The first must stay zero.
        mask = examples.mask("block_diagonal")
        reference["mask_mod"] = mask
        options["mask_mod"] = mask.simt if mode == "indexed" else mask
    elif mode == "sparse":
        # Block-causal, with the dominant key visited last in the second block.
        counts = torch.tensor([[[1, 2]]], dtype=torch.int32, device=device)
        indices = torch.tensor([[[[0, 0], [1, 0]]]], dtype=torch.int32, device=device)
        options["block_sparse_tensors"] = BlockSparseTensorsTorch(
            torch.zeros_like(counts), torch.zeros_like(indices), counts, indices
        )
        reference["mask_mod"] = lambda b, h, i, j, info, aux, scalars: i // 128 >= j // 128
    cpu = [t.requires_grad_() for t in (q, k, v)]
    inputs = [t.detach().to(device).requires_grad_() for t in cpu]
    out, lse = flash_attn_func(*inputs, **options)
    expected, el = oracle(cpu, **reference)
    grads = torch.autograd.grad(out, inputs, dout.to(device))
    wanted = torch.autograd.grad(expected, cpu, dout)
    assert out[0, -1, 0, 0].item() == 1.0
    if mode == "dense":
        assert grads[1][0, 0, 0, 0].item() == 1.109375
    # The mixed check's absolute floor is larger than this individual dQ.
    torch.testing.assert_close(grads[0][..., 0].cpu(), wanted[0][..., 0], atol=0, rtol=2**-6)
    for actual, gold in zip((out, lse, *grads), (expected, el, *wanted)):
        check(actual, gold)


@pytest.mark.skipif(
    not (hasattr(tla.arch, "atomic_add") and hasattr(tla.arch, "sub_exp")),
    reason="requires CATLASS SIMT atomics and ExpSub",
)
@pytest.mark.parametrize(
    "length,kh,peaks",
    [
        (127, 2, (83,)),
        (193, 1, (17, 192)),
        (321, 1, (143, 313)),
        (512, 2, (3, 511)),
        (1024, 1, (132, 905)),
    ],
)
def test_bf16_mixed_peak_gradients(device, length, kh, peaks):
    # Each 64-row group contains a uniform row. Exercise both tile orders,
    # partial groups and shared KV heads, including peaks outside block zero.
    q = torch.zeros((1, length, 2, 128), dtype=torch.bfloat16)
    k = torch.zeros((1, length, kh, 128), dtype=q.dtype)
    v, dout = torch.zeros_like(k), torch.zeros_like(q)
    for index, key in enumerate(peaks):
        sign = 1 if index == 0 else -1
        q[:, index :: len(peaks), :, 0] = sign * 32
        k[:, key, :, 0] = sign * 4.25
        v[:, key, :, 0] = sign
    q[:, 63::64] = 0
    dout[..., 0] = 1
    cpu = [t.requires_grad_() for t in (q, k, v)]
    inputs = [t.detach().to(device).requires_grad_() for t in cpu]
    out, lse = flash_attn_func(*inputs, return_lse=True)
    expected, el = oracle(cpu)
    grads = torch.autograd.grad(out, inputs, dout.to(device))
    wanted = torch.autograd.grad(expected, cpu, dout)
    for actual, gold in zip((out, lse, *grads), (expected, el, *wanted)):
        check(actual, gold)
    # The absolute tolerance alone would also accept a missing peak update.
    torch.testing.assert_close(grads[0][..., 0].cpu(), wanted[0][..., 0], atol=0, rtol=2**-6)
    torch.testing.assert_close(
        grads[1][:, list(peaks), :, 0].cpu(), wanted[1][:, list(peaks), :, 0], atol=0, rtol=2**-6
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "sq,sk,kh,options",
    [
        (128, 128, 4, {}),
        (129, 143, 4, {"causal": True}),
        (17, 23, 1, {}),
        (256, 128, 2, {"window_size": (19, 31)}),
        (23, 17, 2, {"softcap": -2.0}),
        (128, 129, 2, {"softcap": 2.0, "causal": True}),
        (17, 23, 2, {"softmax_scale": 0.0}),
        (17, 23, 2, {"softmax_scale": -0.125}),
    ],
)
def test_flash_attn_output(device, dtype, sq, sk, kh, options):
    cpu, inputs, _, _, _ = make_inputs(device, dtype, sq=sq, sk=sk, kh=kh)
    out, lse = flash_attn_func(*inputs, **options, return_lse=True)
    reference = {"scale": options.get("softmax_scale")}
    if options.get("causal"):
        reference["mask_mod"] = lambda b, h, q, k, info, aux, scalars: k <= q + info[1] - info[0]
    if "window_size" in options:
        left, right = options["window_size"]
        reference["mask_mod"] = lambda b, h, q, k, info, aux, scalars: (
            (k >= q + info[1] - info[0] - left) & (k <= q + info[1] - info[0] + right)
        )
    if "softcap" in options:
        cap = options["softcap"]
        reference["score_mod"] = lambda s, b, h, q, k: cap * torch.tanh(s / cap)
    check_attention(cpu, inputs, out, lse, **reference)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("loss", ["out", "lse", "both"])
def test_flash_attn_lse_grad(device, entry, loss):
    cpu, inputs, _, _, _ = make_inputs(device, torch.float16)
    out, lse = entry(*inputs, return_lse=True)
    check_attention(cpu, inputs, out, lse, loss=loss)


@pytest.mark.npu
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("sq,sk,batch", [(0, 7, 2), (7, 0, 2), (0, 0, 2), (7, 7, 0)])
def test_npu_empty_inputs(device, packed, sq, sk, batch):
    shapes = [(batch * s, 2, 128) if packed else (batch, s, 2, 128) for s in (sq, sk, sk)]
    inputs = [
        torch.zeros(s, dtype=torch.float16, device=device, requires_grad=True) for s in shapes
    ]
    cq = torch.arange(batch + 1, dtype=torch.int32, device=device) * sq if packed else None
    ck = torch.arange(batch + 1, dtype=torch.int32, device=device) * sk if packed else None
    out, lse = flash_attn_varlen_func(*inputs, cu_seqlens_q=cq, cu_seqlens_k=ck, return_lse=True)
    assert not out.count_nonzero() and torch.isneginf(lse).all()
    for grad in torch.autograd.grad(
        (out, lse), inputs, (torch.ones_like(out), torch.ones_like(lse))
    ):
        assert not grad.count_nonzero()


@pytest.mark.npu
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("kind", ["transpose", "slice", "expand", "offset"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_npu_noncontiguous_gradients(device, packed, kind, dtype):
    shape = (9, 2, 128) if packed else (2, 7, 2, 128)
    size = 9 * 2 * 128 if packed else 2 * 7 * 2 * 128
    generator = torch.Generator().manual_seed(903)
    cpu = [
        (torch.randn(size + 1, generator=generator) * 0.2).to(dtype).requires_grad_()
        for _ in range(3)
    ]
    inputs = [t.detach().to(device).requires_grad_() for t in cpu]

    def view(t):
        if kind == "transpose":
            return (
                t[:-1].view(2, 9, 128).transpose(0, 1)
                if packed
                else t[:-1].view(2, 2, 7, 128).transpose(1, 2)
            )
        if kind == "slice":
            return t[:-1].view(shape)[::2] if packed else t[:-1].view(shape)[:, ::2]
        if kind == "expand":
            return t[:128].view((1,) * (len(shape) - 1) + (128,)).expand(shape)
        return t[1:].view(shape)

    qkv, refs = [view(t) for t in inputs], [view(t) for t in cpu]
    total = qkv[0].shape[0]
    cu = torch.tensor([0, total // 2, total], dtype=torch.int32) if packed else None
    kwargs = dict(cu_seqlens_q=cu.to(device), cu_seqlens_k=cu.to(device)) if packed else {}
    entry = flash_attn_varlen_func if packed else flash_attn_func
    out, lse = entry(*qkv, **kwargs, return_lse=True)
    wanted, el = oracle(refs, cu_q=cu, cu_k=cu)
    grads = torch.autograd.grad((out, lse), inputs, (torch.ones_like(out), torch.ones_like(lse)))
    expected = torch.autograd.grad(
        (wanted, el), cpu, (torch.ones_like(wanted), torch.ones_like(el))
    )
    for a, b in zip((out, lse, *grads), (wanted, el, *expected)):
        check(a, b)


@pytest.mark.npu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("window", [(-1, -1), (-2, -3), (-1, 3), (3, -1), (None, -1)])
def test_npu_negative_windows(device, dtype, window):
    cpu, inputs, _, _, _ = make_inputs(device, dtype, kh=4)
    left, right = window
    if left is not None and right is not None and left < 0 and right < 0:
        left = right = None

    def mask(b, h, q, k, i, a, c):
        center = q + i[1] - i[0]
        return ((center - k <= left) if left is not None else True) & (
            (k - center <= right) if right is not None else True
        )

    out, lse = flash_attn_func(*inputs, window_size=window, return_lse=True)
    wanted, el = oracle(cpu, mask_mod=mask)
    grads = torch.autograd.grad((out, lse), inputs, (torch.ones_like(out), torch.ones_like(lse)))
    expected = torch.autograd.grad(
        (wanted, el), cpu, (torch.ones_like(wanted), torch.ones_like(el))
    )
    for a, b in zip((out, lse, *grads), (wanted, el, *expected)):
        check(a, b)


@pytest.mark.npu
@pytest.mark.parametrize("entry", ENTRIES)
def test_npu_lse_tangent_rebinding_and_unused(device, entry):
    cpu, inputs, _, _, _ = make_inputs(device, torch.float16, kh=4)
    gradients = []
    for requested in (False, True):
        out, _ = entry(*inputs, return_lse=requested)
        gradients.append(torch.autograd.grad(out, inputs, torch.ones_like(out)))
    assert all(torch.equal(a, b) for a, b in zip(*gradients))
    cached = None
    for weight in (0.1, 0.7):
        out, lse = entry(*inputs, return_lse=True)
        tangent = torch.full_like(lse, weight)
        actual = torch.autograd.grad(lse, inputs, tangent)
        _, el = oracle(cpu)
        expected = torch.autograd.grad(el, cpu, torch.full_like(el, weight))
        for a, b in zip(actual, expected):
            check(a, b)
        if cached is not None:
            assert set(runtime.compile_cache) == cached
        cached = set(runtime.compile_cache)
    _, lse = entry(*inputs, return_lse=False)
    for grad in torch.autograd.grad(lse, inputs, torch.ones_like(lse)):
        assert not grad.count_nonzero()
