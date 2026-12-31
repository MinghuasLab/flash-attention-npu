# Copyright (c) 2026, Minghua Shen.

"""Fixed attention, LSE losses, empty inputs and strided views."""

import pytest
import torch
from .test_utils import DTYPES, check, check_attention, make_inputs, oracle

from flash_attn_npu_4.catlass_dsl import flash_attn_func, flash_attn_varlen_func, runtime

pytestmark = pytest.mark.npu
ENTRIES = (flash_attn_func, flash_attn_varlen_func)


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


def _ref_attention_f64(q, k, v, *, causal=False, cu_q=None, cu_k=None, score_fn=None, mask_fn=None):
    """Independent FP64 reference supporting unequal Dqk/Dv and BSND/TND layouts."""
    scale = q.shape[-1] ** -0.5
    q_packed = q.ndim == 3
    k_packed = k.ndim == 3
    q_bounds = cu_q.tolist() if q_packed else None
    k_bounds = cu_k.tolist() if k_packed else None
    batch = len(q_bounds) - 1 if q_packed else q.shape[0]
    hq = q.shape[1] if q_packed else q.shape[2]
    hkv = k.shape[1] if k_packed else k.shape[2]
    dv = v.shape[-1]
    head_map = torch.arange(hq) // (hq // hkv)
    outs, lses = [], []
    for b in range(batch):
        q_seq = q[q_bounds[b] : q_bounds[b + 1]] if q_packed else q[b]
        k_seq = k[k_bounds[b] : k_bounds[b + 1]] if k_packed else k[b]
        v_seq = v[k_bounds[b] : k_bounds[b + 1]] if k_packed else v[b]
        sq, sk = q_seq.shape[0], k_seq.shape[0]
        if sq == 0:
            outs.append(torch.empty((0, hq, dv), dtype=torch.float64))
            lses.append(torch.empty((hq, 0), dtype=torch.float64))
            continue
        if sk == 0:
            outs.append(torch.zeros((sq, hq, dv), dtype=torch.float64))
            lses.append(torch.full((hq, sq), -torch.inf, dtype=torch.float64))
            continue
        qh = q_seq.transpose(0, 1).double()
        kh = k_seq.transpose(0, 1).index_select(0, head_map).double()
        vh = v_seq.transpose(0, 1).index_select(0, head_map).double()
        scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale
        qi = torch.arange(sq)[:, None]
        ki = torch.arange(sk)[None, :]
        if score_fn is not None:
            scores = score_fn(scores, b, hq, qi, ki)
        visible = None
        if mask_fn is not None:
            visible = mask_fn(b, hq, qi, ki, sq, sk)
        elif causal:
            visible = (ki <= qi + sk - sq).unsqueeze(0).expand(hq, -1, -1)
        if visible is not None:
            scores = scores.masked_fill(~visible, float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        if visible is not None:
            probs = torch.where(visible.any(dim=-1, keepdim=True), probs, torch.zeros_like(probs))
        outs.append(torch.matmul(probs, vh).transpose(0, 1))
        lses.append(lse)
    if q_packed:
        return torch.cat(outs, dim=0), torch.cat(lses, dim=1)
    return torch.stack(outs, dim=0), torch.stack(lses, dim=0)


@pytest.mark.parametrize("dqk", (64, 128, 192, 256))
@pytest.mark.parametrize("dv", (64, 128, 192, 256))
def test_fp16_bf16_extended_dims_all_16(device, dqk, dv):
    dtype = torch.float16 if (dqk + dv) % 128 == 0 else torch.bfloat16
    causal = dqk != dv
    sq, sk = (137, 149) if (dqk == 256 or dv == 256) else (256, 256)
    gen = torch.Generator().manual_seed(dqk * 1000 + dv)
    q = (torch.randn(2, sq, 4, dqk, generator=gen) * 0.25).to(dtype)
    k = (torch.randn(2, sk, 2, dqk, generator=gen) * 0.25).to(dtype)
    v = (torch.randn(2, sk, 2, dv, generator=gen) * 0.25).to(dtype)
    out, lse = flash_attn_func(
        q.to(device), k.to(device), v.to(device), causal=causal, return_lse=True
    )
    assert out.shape == (2, sq, 4, dv) and out.dtype == dtype
    expected_out, expected_lse = _ref_attention_f64(q, k, v, causal=causal)
    check(out, expected_out)
    check(lse, expected_lse)


@pytest.mark.parametrize("dqk,dv,dtype", [(192, 128, torch.bfloat16), (256, 192, torch.float16)])
@pytest.mark.parametrize("q_packed,k_packed", [(True, True), (True, False), (False, True)])
def test_fp16_bf16_extended_dims_varlen_and_empty(device, dqk, dv, dtype, q_packed, k_packed):
    gen = torch.Generator().manual_seed(dqk * 31 + dv)
    q_lens = (131, 0, 73)
    k_lens = (145, 19, 0)
    cu_q = torch.tensor([0, 131, 131, 204], dtype=torch.int32) if q_packed else None
    cu_k = torch.tensor([0, 145, 164, 164], dtype=torch.int32) if k_packed else None
    q_shape = (sum(q_lens), 4, dqk) if q_packed else (3, 135, 4, dqk)
    k_shape = (sum(k_lens), 2, dqk) if k_packed else (3, 145, 2, dqk)
    v_shape = k_shape[:-1] + (dv,)
    q = (torch.randn(q_shape, generator=gen) * 0.25).to(dtype)
    k = (torch.randn(k_shape, generator=gen) * 0.25).to(dtype)
    v = (torch.randn(v_shape, generator=gen) * 0.25).to(dtype)
    out, lse = flash_attn_varlen_func(
        q.to(device),
        k.to(device),
        v.to(device),
        cu_seqlens_q=None if cu_q is None else cu_q.to(device),
        cu_seqlens_k=None if cu_k is None else cu_k.to(device),
        max_seqlen_q=max(q_lens) if q_packed else None,
        max_seqlen_k=max(k_lens) if k_packed else None,
        causal=True,
        return_lse=True,
    )
    expected_out, expected_lse = _ref_attention_f64(q, k, v, causal=True, cu_q=cu_q, cu_k=cu_k)
    check(out, expected_out)
    check(lse, expected_lse)


@pytest.mark.parametrize("dqk,dv", [(256, 256), (192, 128)])
def test_fp16_bf16_extended_dims_simt_callbacks_and_sparse(device, dqk, dv):
    from catlass import tla
    from flash_attn_npu_4.catlass_dsl import compute_block_sparsity, simt

    @simt
    @tla.jit
    def doc_mask(b, h, q_idx, kv_idx, info, aux, scalars):
        return (aux[0][q_idx] == aux[0][kv_idx]) & (kv_idx <= q_idx) & (q_idx < scalars[0])

    @simt
    @tla.jit
    def bias_score(s, b, h, q_idx, kv_idx, info, aux, scalars):
        return s * scalars[1] + aux[1][h]

    gen = torch.Generator().manual_seed(950 + dqk + dv)
    sq = sk = 256
    q = (torch.randn(1, sq, 4, dqk, generator=gen) * 0.25).to(torch.bfloat16)
    k = (torch.randn(1, sk, 2, dqk, generator=gen) * 0.25).to(torch.bfloat16)
    v = (torch.randn(1, sk, 2, dv, generator=gen) * 0.25).to(torch.bfloat16)
    # Second query block [128..255] is fully masked (q_idx < 128) to exercise EMPTY events.
    doc_id = (torch.arange(sq) // 64).int()
    head_bias = torch.tensor([0.1, -0.05, 0.2, -0.1], dtype=torch.float32)
    aux_dev = [doc_id.to(device), head_bias.to(device)]
    scalars = (128, 0.75)

    blocks = compute_block_sparsity(
        128, 128, 1, 4, sq, sk, doc_mask, aux_dev, device, aux_scalars=scalars
    )
    out, lse = flash_attn_func(
        q.to(device),
        k.to(device),
        v.to(device),
        score_mod=bias_score,
        mask_mod=doc_mask,
        aux_tensors=aux_dev,
        aux_scalars=scalars,
        block_sparse_tensors=blocks,
        return_lse=True,
    )
    expected_out, expected_lse = _ref_attention_f64(
        q,
        k,
        v,
        score_fn=lambda s, b, hq, qi, ki: s * 0.75 + head_bias.double().view(hq, 1, 1),
        mask_fn=lambda b, hq, qi, ki, _sq, _sk: (
            ((doc_id[qi] == doc_id[ki]) & (ki <= qi) & (qi < 128)).unsqueeze(0).expand(hq, -1, -1)
        ),
    )
    check(out, expected_out)
    check(lse, expected_lse)


def test_fp16_bf16_extended_dims_torch_compile(device):
    def fn(q, k, v):
        return flash_attn_func(q, k, v, causal=True, return_lse=True)

    compiled = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=True)
    gen = torch.Generator().manual_seed(2026)
    for dqk, dv, dtype in ((192, 128, torch.bfloat16), (128, 256, torch.float16)):
        q = (torch.randn(2, 133, 4, dqk, generator=gen) * 0.25).to(dtype)
        k = (torch.randn(2, 141, 2, dqk, generator=gen) * 0.25).to(dtype)
        v = (torch.randn(2, 141, 2, dv, generator=gen) * 0.25).to(dtype)
        out, lse = compiled(q.to(device), k.to(device), v.to(device))
        expected_out, expected_lse = _ref_attention_f64(q, k, v, causal=True)
        check(out, expected_out)
        check(lse, expected_lse)
