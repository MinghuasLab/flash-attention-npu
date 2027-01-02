# Copyright (c) 2026, Minghua Shen.

"""Unit and accuracy tests for dedicated BF16/FP16 and MXFP8 FlashDecode kernels."""

import pytest
import torch

from flash_attn_npu_4.catlass_dsl import flash_attn_func, interface
from flash_attn_npu_4.catlass_dsl.runtime import _decode_num_splits

from .mxfp8_reference import make_case, reference as mxfp8_reference, to_device


def _run_fp_ref(q, k, v, *, scale, causal=False, window_size=None, layout="BSND"):
    if layout == "BSND":
        qb, kb, vb = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    else:
        qb, kb, vb = q, k, v
    qb, kb, vb = qb.cpu().float(), kb.cpu().float(), vb.cpu().float()
    b, hq, sq, _ = qb.shape
    _, hkv, sk, _ = kb.shape
    g = hq // hkv
    kb = kb.repeat_interleave(g, dim=1)
    vb = vb.repeat_interleave(g, dim=1)
    scores = torch.matmul(qb, kb.transpose(-1, -2)) * scale
    q_idx = torch.arange(sq)[:, None]
    k_idx = torch.arange(sk)[None, :]
    center = q_idx + sk - sq
    if window_size is not None:
        left, right = window_size
        keep = torch.ones((sq, sk), dtype=torch.bool)
        if left is not None:
            keep &= (center - k_idx) <= left
        if right is not None:
            keep &= (k_idx - center) <= right
        scores = scores.masked_fill(~keep, float("-inf"))
    elif causal:
        scores = scores.masked_fill(k_idx > center, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vb)
    if layout == "BSND":
        out = out.transpose(1, 2).contiguous()
    return out, lse


def test_decode_num_splits_policy():
    assert _decode_num_splits(1, 1, 1, 4, 28) == 1
    assert _decode_num_splits(1, 2, 1, 64, 28) > 1
    assert _decode_num_splits(32, 8, 1, 8, 28) == 1
    s = _decode_num_splits(32, 4, 1, 128, 28)
    assert 1 <= s <= 16


@pytest.mark.npu
@pytest.mark.parametrize(
    "dtype,layout,B,Sq,Sk,Hq,Hkv,Dqk,Dv,causal,window_size",
    [
        (torch.bfloat16, "BSND", 2, 1, 512, 16, 2, 128, 128, False, None),
        (torch.bfloat16, "BNSD", 2, 1, 2048, 8, 1, 128, 128, False, None),  # triggers Split-KV
        (torch.float16, "BSND", 2, 1, 1024, 16, 4, 128, 128, True, None),
        (torch.bfloat16, "BSND", 2, 4, 300, 8, 2, 128, 128, True, None),  # non-multiple Sk + Sq>1
        (torch.bfloat16, "BSND", 2, 4, 512, 8, 2, 128, 128, False, (64, 0)),
        (torch.bfloat16, "BSND", 2, 1, 512, 16, 4, 192, 128, False, None),
        (torch.float16, "BSND", 2, 1, 512, 8, 4, 64, 64, False, None),
        (torch.bfloat16, "BSND", 2, 1, 1024, 16, 2, 256, 256, False, None),
    ],
)
def test_decode_fp16_bf16_accuracy(
    device, dtype, layout, B, Sq, Sk, Hq, Hkv, Dqk, Dv, causal, window_size
):
    if layout == "BSND":
        q = (torch.randn(B, Sq, Hq, Dqk, dtype=dtype, device=device) * 0.25)
        k = (torch.randn(B, Sk, Hkv, Dqk, dtype=dtype, device=device) * 0.25)
        v = (torch.randn(B, Sk, Hkv, Dv, dtype=dtype, device=device) * 0.25)
    else:
        q = (torch.randn(B, Hq, Sq, Dqk, dtype=dtype, device=device) * 0.25)
        k = (torch.randn(B, Hkv, Sk, Dqk, dtype=dtype, device=device) * 0.25)
        v = (torch.randn(B, Hkv, Sk, Dv, dtype=dtype, device=device) * 0.25)

    scale = Dqk**-0.5
    if layout == "BNSD":
        out, lse = interface._flash(
            q,
            k,
            v,
            layout="BNSD",
            softmax_scale=scale,
            causal=causal,
            window_size=window_size if window_size is not None else (None, None),
            softcap=0.0,
            score_mod=None,
            score_mod_bwd=None,
            mask_mod=None,
            aux_tensors=None,
            aux_scalars=None,
            block_sparse_tensors=None,
            block_sparse_tensors_bwd=None,
            return_lse=True,
        )
    else:
        kwargs = dict(softmax_scale=scale, causal=causal, return_lse=True)
        if window_size is not None:
            kwargs["window_size"] = window_size
        out, lse = flash_attn_func(q, k, v, **kwargs)
    torch.npu.synchronize()

    ref_out, ref_lse = _run_fp_ref(
        q, k, v, scale=scale, causal=causal, window_size=window_size, layout=layout
    )
    o_err = (out.cpu().float() - ref_out).abs().max().item()
    lse_err = (lse.cpu().float() - ref_lse).abs().max().item()
    o_tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    assert o_err < o_tol, f"Output max err {o_err} >= {o_tol}"
    assert lse_err < 2e-3, f"LSE max err {lse_err} >= 2e-3"


@pytest.mark.npu
@pytest.mark.parametrize(
    "dtype,layout,B,Sq,Sk,Hq,Hkv,Dqk,Dv,causal,window_size,return_lse",
    [
        (torch.bfloat16, "BSND", 32, 1, 2048, 64, 4, 128, 128, False, None, True),
        (torch.float16, "BSND", 32, 1, 2048, 64, 4, 128, 128, False, None, False),
        (torch.bfloat16, "BNSD", 32, 1, 1024, 32, 4, 128, 128, False, None, True),
        (torch.bfloat16, "BSND", 32, 1, 1024, 16, 4, 256, 256, False, None, True),
        (torch.float16, "BSND", 32, 1, 1024, 16, 2, 256, 256, False, None, False),
        (torch.bfloat16, "BSND", 32, 1, 1024, 32, 4, 192, 128, False, None, True),
        (torch.float16, "BSND", 32, 1, 1024, 32, 4, 64, 64, False, None, True),
        (torch.bfloat16, "BSND", 32, 4, 1024, 16, 4, 128, 128, True, None, True),
        (torch.bfloat16, "BSND", 32, 4, 1024, 16, 4, 128, 128, False, (256, 0), True),
    ],
)
def test_decode_streamk_accuracy(
    device, dtype, layout, B, Sq, Sk, Hq, Hkv, Dqk, Dv, causal, window_size, return_lse
):
    """Exercise single-launch Stream-K FlashDecode and in-kernel boundary combine (B * Hkv >= 28)."""
    if layout == "BSND":
        q = torch.randn(B, Sq, Hq, Dqk, dtype=dtype, device=device) * 0.25
        k = torch.randn(B, Sk, Hkv, Dqk, dtype=dtype, device=device) * 0.25
        v = torch.randn(B, Sk, Hkv, Dv, dtype=dtype, device=device) * 0.25
    else:
        q = torch.randn(B, Hq, Sq, Dqk, dtype=dtype, device=device) * 0.25
        k = torch.randn(B, Hkv, Sk, Dqk, dtype=dtype, device=device) * 0.25
        v = torch.randn(B, Hkv, Sk, Dv, dtype=dtype, device=device) * 0.25

    scale = Dqk**-0.5
    if layout == "BNSD":
        out, lse = interface._flash(
            q,
            k,
            v,
            layout="BNSD",
            softmax_scale=scale,
            causal=causal,
            window_size=window_size if window_size is not None else (None, None),
            softcap=0.0,
            score_mod=None,
            score_mod_bwd=None,
            mask_mod=None,
            aux_tensors=None,
            aux_scalars=None,
            block_sparse_tensors=None,
            block_sparse_tensors_bwd=None,
            return_lse=return_lse,
        )
    else:
        kwargs = dict(softmax_scale=scale, causal=causal, return_lse=return_lse)
        if window_size is not None:
            kwargs["window_size"] = window_size
        out, lse = flash_attn_func(q, k, v, **kwargs)
    torch.npu.synchronize()

    ref_out, ref_lse = _run_fp_ref(
        q, k, v, scale=scale, causal=causal, window_size=window_size, layout=layout
    )
    o_err = (out.cpu().float() - ref_out).abs().max().item()
    o_tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    assert o_err < o_tol, f"Stream-K output max err {o_err} >= {o_tol}"
    if return_lse:
        lse_err = (lse.cpu().float() - ref_lse).abs().max().item()
        assert lse_err < 2e-3, f"Stream-K LSE max err {lse_err} >= 2e-3"
    else:
        assert lse is None


@pytest.mark.npu
@pytest.mark.parametrize(
    "layout,B,Sq,Sk,Hq,Hkv,Dqk,Dv,causal,window_size",
    [
        ("BSND", 2, 1, 512, 16, 1, 128, 128, False, None),
        ("BNSD", 2, 1, 2048, 8, 1, 128, 128, False, None),  # triggers Split-KV + BNSD
        ("BSND", 2, 1, 2048, 16, 2, 128, 128, True, None),
        ("BSND", 2, 4, 1024, 8, 2, 128, 128, True, None),  # multi-query causal
        ("BSND", 2, 4, 512, 8, 2, 128, 128, False, (64, 0)),  # sliding window
        ("BSND", 2, 1, 512, 16, 4, 192, 128, False, None),  # asymmetric dim
        ("BSND", 2, 1, 2048, 16, 2, 256, 256, False, None),  # 256/256 + Split-KV
        ("BSND", 2, 1, 512, 8, 4, 64, 64, False, None),  # 64/64
    ],
)
def test_decode_mxfp8_accuracy(
    mxfp8_device, layout, B, Sq, Sk, Hq, Hkv, Dqk, Dv, causal, window_size
):
    case = make_case(
        q_lengths=(Sq,) * B,
        k_lengths=(Sk,) * B,
        q_heads=Hq,
        kv_heads=Hkv,
        qk_dim=Dqk,
        v_dim=Dv,
        layout=layout,
    )
    if window_size is not None:
        left, right = window_size
        mask_fn = lambda b, h, q_i, k_i, info, aux, sc: (
            (True if left is None else (q_i + info[1] - info[0] - k_i <= left))
            & (True if right is None else (k_i - (q_i + info[1] - info[0]) <= right))
        )
    elif causal:
        mask_fn = lambda b, h, q_i, k_i, info, aux, sc: k_i <= q_i + info[1] - info[0]
    else:
        mask_fn = None

    ref_out, ref_lse = mxfp8_reference(case, mask_mod=mask_fn)
    qkv_dev, kwargs_dev = to_device(case, mxfp8_device)
    if layout == "BNSD":
        out, lse = interface._flash(
            *qkv_dev,
            scales=kwargs_dev["scales"],
            layout="BNSD",
            softmax_scale=kwargs_dev.get("softmax_scale"),
            causal=causal,
            window_size=window_size if window_size is not None else (None, None),
            softcap=0.0,
            score_mod=None,
            score_mod_bwd=None,
            mask_mod=None,
            aux_tensors=None,
            aux_scalars=None,
            block_sparse_tensors=None,
            block_sparse_tensors_bwd=None,
            return_lse=True,
        )
    else:
        call_kwargs = dict(
            scales=kwargs_dev["scales"],
            causal=causal,
            softmax_scale=kwargs_dev.get("softmax_scale"),
            return_lse=True,
        )
        if window_size is not None:
            call_kwargs["window_size"] = window_size
        out, lse = flash_attn_func(*qkv_dev, **call_kwargs)
    torch.npu.synchronize()

    o_err = (out.cpu().float() - ref_out.float()).abs().max().item()
    lse_err = (lse.cpu().float() - ref_lse.float()).abs().max().item()
    assert o_err < 2e-2, f"MXFP8 Decode output max err {o_err} >= 2e-2"
    assert lse_err < 1e-4, f"MXFP8 Decode LSE max err {lse_err} >= 1e-4"
