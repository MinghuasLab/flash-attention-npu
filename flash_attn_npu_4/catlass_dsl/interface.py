# Copyright (c) 2026, Minghua Shen.

"""Autograd and private launch interfaces. No Torch math is used to compute attention."""

from __future__ import annotations

import math
import operator
import struct
from typing import Callable, NamedTuple, Optional, Tuple

import torch
from torch.autograd.function import once_differentiable

from .. import BlockScales, TensorwiseScales
from .block_sparsity import (
    BlockSparseTensorsTorch,
    normalize_block_sparse_tensors,
    sparse_tensor_versions,
    validate_sparse_versions,
    _FLOAT32_MAX,
    _check_aux_dtype,
    _check_aux_scalars,
    _check_cumulative,
    _check_maximum_lengths,
)
from .utils import require_mxfp8_runtime, require_mxfp8_scales


_SUPPORTED_HEAD_DIMS = (64, 128, 192, 256)
_MXFP8_HEAD_DIMS = _SUPPORTED_HEAD_DIMS


def _validate_head_dims(q, k, v):
    """Validate Q/K/V head dimensions shared by FP16/BF16 and MXFP8 paths."""
    if k.ndim != v.ndim or k.shape[:-1] != v.shape[:-1]:
        raise ValueError("k/v shapes must match except for the head dimension")
    if q.shape[-1] != k.shape[-1] or any(
        t.shape[-1] not in _SUPPORTED_HEAD_DIMS for t in (q, k, v)
    ):
        raise ValueError(
            "Q/K head dimensions must match and Q/K/V dimensions must be one of 64, 128, 192, 256"
        )


def _mxfp8_qk_scale_shape(tensor, head_dim):
    """Return the group32 Q/K scale shape for the input's logical layout."""
    # MXFP8 stores two adjacent group32 exponents in the final dimension.
    return tensor.shape[:-1] + (head_dim // 64, 2)


class SchedulerMetadataTensorsTorch(NamedTuple):
    """Signature-compatible metadata declaration; NPU scheduling is not implemented."""

    num_m_blocks_ptr: Optional[torch.Tensor]
    num_splits_dynamic_ptr: Optional[torch.Tensor]
    virtual_batch_idx_ptr: Optional[torch.Tensor]
    num_nheads_in_l2_ptr: Optional[torch.Tensor]
    tile_count_semaphore: Optional[torch.Tensor]
    cu_total_m_blocks: Optional[torch.Tensor] = None
    cu_total_splits_m_blocks: Optional[torch.Tensor] = None
    blocks_to_batch_idx: Optional[torch.Tensor] = None


def _resolve_mxfp8_scales(q, k, v, scales, *, layout="BSND", canonical=False):
    """Validate MX metadata without reading scale bytes or packed boundaries."""
    if scales is None:
        return None
    if any(t is None for t in scales):
        raise ValueError("MXFP8 requires all three tensors in scales.q, scales.k and scales.v")
    if any(not isinstance(t, torch.Tensor) for t in (*scales, q, k, v)):
        raise TypeError("MXFP8 q/k/v and dequant scales must be tensors")
    if any(t.requires_grad for t in (q, k, v, *scales)):
        raise NotImplementedError(
            "MXFP8 supports inference forward only; inputs must not require gradients"
        )
    if any(t.dtype != torch.float8_e4m3fn for t in (q, k, v)):
        raise ValueError("MXFP8 q/k/v must all have dtype torch.float8_e4m3fn")
    if k.device != q.device or v.device != q.device:
        raise ValueError("MXFP8 q/k/v must be on the same device")
    if layout not in ("BSND", "BNSD") or any(t.ndim not in (3, 4) for t in (q, k, v)):
        raise ValueError("MXFP8 inputs require BSND, BNSD or packed TND layout")
    # K and V use the same sequence/head layout.  Q may have a different
    # sequence length and head count for causal attention and GQA.
    _validate_head_dims(q, k, v)
    for t in scales:
        if t.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise ValueError("MXFP8 dequant scales must be uint8 or float8_e8m0fnu")
        if t.device != q.device or any(s < 0 for s in t.stride()):
            raise ValueError("MXFP8 dequant scales must be on q.device with nonnegative strides")
        if t.numel() >= 2**31:
            raise ValueError("MXFP8 scale tensors exceed the int32 device offset range")
    qs, ks, vs = scales
    if qs.shape != _mxfp8_qk_scale_shape(q, q.shape[-1]) or ks.shape != _mxfp8_qk_scale_shape(k, k.shape[-1]):
        raise ValueError("MXFP8 Q/K scale shapes must use one E8M0 pair per 64 channels")
    if k.ndim == 3:
        # Each sequence starts a new group. Extra capacity is permitted; the
        # caller guarantees enough entries for sum(ceil(segment_length / 64)).
        if (
            vs.ndim != 4
            or vs.shape[1:] != (k.shape[1], v.shape[-1], 2)
            or vs.shape[0] < (k.shape[0] + 63) // 64
        ):
            raise ValueError(
                "packed MXFP8 V scales require [capacity, Hkv, Dv, 2] with sufficient capacity"
            )
    else:
        heads, length = (k.shape[2], k.shape[1]) if layout == "BSND" else (k.shape[1], k.shape[2])
        shape = (
            (k.shape[0], (length + 63) // 64, heads, v.shape[-1], 2)
            if layout == "BSND"
            else (k.shape[0], heads, (length + 63) // 64, v.shape[-1], 2)
        )
        if vs.shape != shape:
            raise ValueError(
                "MXFP8 V scale shape must group the KV sequence dimension into pairs of 32"
            )
    if not canonical:
        return tuple(scales)
    result = []
    for scale in scales:
        # Byte views avoid requiring E8M0 copy kernels, while preserving the
        # caller's encoded values rather than numerically converting them.
        scale = scale.view(torch.uint8).contiguous()
        if scale.numel() and scale.data_ptr() % 16:
            scale = scale.clone(memory_format=torch.contiguous_format)
        result.append(scale)
    return tuple(result)


def _validate(
    q,
    k,
    v,
    aux_tensors,
    aux_scalars,
    scale,
    cu_q,
    cu_k,
    max_q,
    max_k,
    *,
    layout="BNSD",
    mxfp8_scales=None,
):
    # Internal callers (including torch_npu_flex) use BNSD; public inputs are BSND.
    if not isinstance(layout, str) or layout not in ("BSND", "BNSD"):
        raise ValueError('layout must be "BSND" or "BNSD"')
    if any(not isinstance(t, torch.Tensor) for t in (q, k, v)):
        raise TypeError("q/k/v must be tensors")
    if q.device.type != "npu":
        raise ValueError("attention requires an NPU")
    if mxfp8_scales is not None:
        _resolve_mxfp8_scales(q, k, v, mxfp8_scales, layout=layout)
    elif q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("q/k/v must be float16 or bfloat16")
    if any(
        t.ndim not in (3, 4) or t.device != q.device or t.dtype != q.dtype or not t.is_contiguous()
        for t in (q, k, v)
    ):
        raise ValueError("q/k/v must be contiguous BSND, BNSD or TND with matching dtype/device")
    _validate_head_dims(q, k, v)

    def side(t, cu, maximum):
        if t.ndim == 4:
            heads, length = (
                (t.shape[2], t.shape[1]) if layout == "BSND" else (t.shape[1], t.shape[2])
            )
            if cu is not None:
                raise ValueError("cumulative lengths are only valid for packed TND")
            if maximum is not None and maximum != length:
                raise ValueError("fixed-layout maximum lengths must equal tensor lengths")
            return t.shape[0], heads, length
        if cu is None or maximum is None:
            raise ValueError("each packed TND side needs cumulative lengths and a maximum length")
        if type(maximum) is not int or maximum < 0 or (maximum == 0 and t.shape[0] != 0):
            raise ValueError(
                "packed maximum sequence lengths must be positive integers, or zero for empty inputs"
            )
        if not isinstance(cu, torch.Tensor):
            raise ValueError("cumulative lengths must be tensors")
        batches = cu.numel() - 1
        _check_cumulative(cu, batches, maximum, t.device, total=t.shape[0])
        return batches, t.shape[1], maximum

    B, H, Sq = side(q, cu_q, max_q)
    BK, KH, Sk = side(k, cu_k, max_k)
    if BK != B:
        raise ValueError("q/k batch dimensions must match")
    if B < 0 or min(H, KH) < 1 or H % KH:
        raise ValueError(
            "nonnegative batch size, positive heads and Hq divisible by Hkv are required"
        )
    _check_maximum_lengths(Sq, Sk)
    out_numel = (q.numel() // q.shape[-1]) * v.shape[-1] if q.shape[-1] else 0
    if max(q.numel(), k.numel(), v.numel(), out_numel, B * H * ((Sq + 127) // 128)) >= 2**31:
        raise ValueError("v1 uses int32 device offsets; inputs exceed the supported range")
    for t in aux_tensors:
        if (
            not isinstance(t, torch.Tensor)
            or t.device != q.device
            or any(x < 0 for x in t.stride())
            or t.requires_grad
        ):
            raise ValueError(
                "aux_tensors must be non-differentiable tensors with nonnegative strides on q.device"
            )
        _check_aux_dtype(t)
    _check_aux_scalars(aux_scalars)
    value = q.shape[-1] ** -0.5 if scale is None else float(scale)
    if not math.isfinite(value) or abs(value) > _FLOAT32_MAX:
        raise ValueError("scale must be finite and within the float32 range")
    return dict(
        B=B,
        H=H,
        KH=KH,
        Sq=Sq,
        Sk=Sk,
        layout=layout,
        scale=value,
        cu_q=cu_q,
        cu_k=cu_k,
        block_sparse_tensors=None,
        block_sparse_tensors_bwd=None,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        mxfp8_scales=mxfp8_scales,
    )


def _lse_shape(q, config):
    if q.ndim == 3:
        return q.shape[1], q.shape[0]
    return (q.shape[0], q.shape[2], q.shape[1]) if config.get("layout") == "BSND" else q.shape[:-1]


def _forward(q, k, v, config, *, out=None, lse=None):
    """Allocate and launch once, shared by eager autograd and graph operators."""
    from .runtime import launch_attention

    if out is None:
        output_dtype = torch.bfloat16 if config.get("mxfp8_scales") is not None else q.dtype
        output_shape = q.shape[:-1] + (v.shape[-1],)
        out = torch.empty(output_shape, dtype=output_dtype, device=q.device)
    if lse is None:
        lse = torch.empty(_lse_shape(q, config), dtype=torch.float32, device=q.device)
    if q.numel() == 0 or k.numel() == 0:
        out.zero_()
        lse.fill_(-torch.inf)
    else:
        launch_attention(q, k, v, out, lse, config)
    return out, lse


def _attention_forward(ctx, q, k, v, config, *aux):
    output, lse = _forward(q, k, v, config)
    ctx.config = config
    ctx.aux_count = len(aux)
    boundaries = tuple(t for t in (config["cu_q"], config["cu_k"]) if t is not None)
    ctx.save_for_backward(q, k, v, output, lse, *aux, *boundaries)
    ctx.set_materialize_grads(False)
    return output, lse


def _backward_kv_group(config):
    """Use complete KV heads so a group owns all GQA reductions for its outputs."""
    heads = config["KH"]
    # Smaller dense workloads lose throughput to the extra launch waves.
    if (
        config["cu_q"] is None
        and config["cu_k"] is None
        and config["Sq"] >= 16384
        and config["Sk"] >= 16384
        and config["Sk"] % 32 == 0
        and heads > 8
        and heads % 8 == 0
    ):
        return 8
    return heads


def _backward(q, k, v, out, lse, config, dout, dlse, *, dq=None, dk=None, dv=None):
    from .runtime import launch_attention

    if config.get("mxfp8_scales") is not None:
        raise NotImplementedError("MXFP8 supports inference forward only")
    if q.shape[-1] != 128 or v.shape[-1] != 128:
        raise NotImplementedError("FP16/BF16 backward currently supports head_dim=128 only")
    if not config.get("return_lse", False):
        dlse = None
    if q.numel() == 0 or k.numel() == 0 or (dout is None and dlse is None):
        return tuple(
            torch.zeros_like(t) if grad is None else grad.zero_()
            for t, grad in ((q, dq), (k, dk), (v, dv))
        )
    if dout is None:
        dout = torch.zeros_like(out)
    validate_sparse_versions(config.get("sparse_versions", ()))
    # Autograd routinely supplies broadcast/strided gradients. Materializing
    # dO changes layout only, not the attention computation.
    dout = dout.contiguous()
    if dq is None:
        dq = torch.empty_like(q)
    if dk is None:
        dk = torch.empty_like(k)
    if dv is None:
        dv = torch.empty_like(v)
    group = _backward_kv_group(config)
    # Grouped launches reuse one head-major pair on the current stream.
    acc_shape = k.shape if group == config["KH"] else (config["B"], group, config["Sk"], 128)
    dk_acc = torch.empty(acc_shape, device=k.device, dtype=torch.float32)
    dv_acc = torch.empty_like(dk_acc)
    launch_attention(
        q,
        k,
        v,
        out,
        lse,
        config,
        dout=dout,
        dlse=None if dlse is None else dlse.contiguous(),
        dq=dq,
        dk_acc=dk_acc,
        dv_acc=dv_acc,
        dk=dk,
        dv=dv,
    )
    return dq, dk, dv


def _attention_backward(ctx, dout, dlse):
    q, k, v, out, lse, *_ = ctx.saved_tensors
    return (*_backward(q, k, v, out, lse, ctx.config, dout, dlse), None, *((None,) * ctx.aux_count))


class FlashAttnFunc(torch.autograd.Function):
    """Autograd entry for fixed-length attention."""

    @staticmethod
    def forward(ctx, q, k, v, config, *aux):
        return _attention_forward(ctx, q, k, v, config, *aux)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout, dlse):
        return _attention_backward(ctx, dout, dlse)


class FlashAttnVarlenFunc(torch.autograd.Function):
    """Autograd entry for independently fixed or packed Q/KV."""

    @staticmethod
    def forward(ctx, q, k, v, config, *aux):
        return _attention_forward(ctx, q, k, v, config, *aux)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout, dlse):
        return _attention_backward(ctx, dout, dlse)


def _unsupported(**options):
    for name, (value, default) in options.items():
        if value is not default and (isinstance(value, torch.Tensor) or value != default):
            raise NotImplementedError(f"{name} is not supported; use its default {default!r}")


def _canonical_input(t):
    """Normalize storage before apply(), so copies remain in the autograd graph."""
    if not isinstance(t, torch.Tensor):
        raise TypeError("q/k/v must be tensors")
    if t.ndim not in (3, 4):
        raise ValueError("q/k/v must have BSND or packed TND shape")
    if not t.is_contiguous():
        return t.contiguous()
    if t.numel() and t.data_ptr() % 16:
        return t.clone(memory_format=torch.contiguous_format)
    return t


def _maximum_length(t, hint, *, layout="BSND"):
    # Ignore tensor hints without synchronizing the device.
    if isinstance(hint, torch.Tensor):
        hint = None
    length = t.shape[0] if t.ndim == 3 else t.shape[1 if layout == "BSND" else 2]
    if hint is not None:
        if type(hint) is not int or hint < 0:
            raise ValueError("max_seqlen must be a nonnegative integer, tensor hint or None")
        _check_maximum_lengths(hint, hint)
        if t.ndim == 4 and hint < length:
            raise ValueError("max_seqlen must cover the fixed sequence length")
    # Fixed strides depend on the actual extent, never the scheduler hint.
    return length if t.ndim == 4 or hint is None else hint


def _validate_gather_bwd_kwargs(gather_kv_indices, gather_bwd_recompute_p, gather_bwd_token_chunk):
    if gather_kv_indices is None:
        if gather_bwd_recompute_p or gather_bwd_token_chunk is not None:
            raise ValueError(
                "gather_bwd_recompute_p / gather_bwd_token_chunk require gather_kv_indices"
            )
        return None
    if gather_bwd_token_chunk is not None:
        if isinstance(gather_bwd_token_chunk, bool):
            raise ValueError("gather_bwd_token_chunk must be a positive int or None")
        try:
            gather_bwd_token_chunk = operator.index(gather_bwd_token_chunk)
        except TypeError:
            raise ValueError("gather_bwd_token_chunk must be a positive int or None") from None
        if gather_bwd_token_chunk <= 0:
            raise ValueError("gather_bwd_token_chunk must be a positive int or None")
    return gather_bwd_token_chunk


def _prepare_config(
    q,
    k,
    v,
    *,
    softmax_scale,
    causal,
    window_size,
    softcap,
    score_mod,
    score_mod_bwd,
    mask_mod,
    aux_tensors,
    aux_scalars,
    block_sparse_tensors,
    block_sparse_tensors_bwd,
    return_lse,
    cu_q=None,
    cu_k=None,
    max_q=None,
    max_k=None,
    score_mod_simd=None,
    score_mod_bwd_simd=None,
    mask_mod_simd=None,
    layout="BSND",
    training=False,
    scales=None,
    cute_window=False,
):
    if scales is not None:
        require_mxfp8_runtime()
    mxfp8_scales = _resolve_mxfp8_scales(q, k, v, scales, layout=layout, canonical=True)
    aux, scalars = tuple(aux_tensors or ()), tuple(aux_scalars or ())
    if not isinstance(window_size, (tuple, list)) or len(window_size) != 2:
        raise ValueError("window_size must contain (left, right)")
    if any(
        x is not None and (type(x) is not int or not -(2**31) <= x < 2**31) for x in window_size
    ):
        raise ValueError("window bounds must be None or signed int32")
    left, right = window_size
    if cute_window:
        # CuTe treats only -1 as unbounded, independently on each side.
        left = None if left == -1 else left
        right = None if right == -1 else right
    elif left is not None and right is not None and left < 0 and right < 0:
        left = right = None
    cap = float(softcap)
    if not math.isfinite(cap) or abs(cap) > _FLOAT32_MAX:
        raise ValueError("softcap must be a finite float32 value")
    if cap != 0 and struct.unpack("f", struct.pack("f", cap))[0] == 0:
        raise ValueError("softcap must remain nonzero when converted to float32")
    if cap != 0 and any(
        x is not None for x in (score_mod, score_mod_bwd, score_mod_simd, score_mod_bwd_simd)
    ):
        raise ValueError("softcap and score_mod/score_mod_bwd cannot be used together")
    score = grad = mask = None
    if (
        cap != 0
        or causal
        or left is not None
        or right is not None
        or score_mod is not None
        or score_mod_bwd is not None
        or mask_mod is not None
        or score_mod_simd is not None
        or score_mod_bwd_simd is not None
        or mask_mod_simd is not None
    ):
        from . import builtin
        from .callbacks import prepare_mod
        from .mods import callback_mode

        score = prepare_mod(score_mod, "score", bool(scalars), score_mod_simd)
        grad = prepare_mod(score_mod_bwd, "score_bwd", bool(scalars), score_mod_bwd_simd)
        if cap != 0:
            score, grad = builtin.softcap_value(cap)
        if score is None and grad is not None:
            raise ValueError("score_mod_bwd requires score_mod")
        if training and score is not None and grad is None:
            raise ValueError("score_mod_bwd is required for training with a custom score_mod")
        mask = prepare_mod(mask_mod, "mask", bool(scalars), mask_mod_simd)
        if mask is None:
            if causal:
                right = 0
            if left is not None or right is not None:
                mask = builtin.local_window(left, right)
        callback_mode(score, mask, grad if training else None)
    if training and mxfp8_scales is None and (q.shape[-1] != 128 or v.shape[-1] != 128):
        raise NotImplementedError("FP16/BF16 backward currently supports head_dim=128 only")
    config = _validate(
        q,
        k,
        v,
        aux,
        scalars,
        softmax_scale,
        cu_q,
        cu_k,
        max_q,
        max_k,
        layout=layout,
        mxfp8_scales=mxfp8_scales,
    )
    config.update(score_mod=score, score_mod_bwd=grad, mask_mod=mask, return_lse=return_lse)
    if block_sparse_tensors is None and block_sparse_tensors_bwd is None:
        config["sparse_versions"] = ()
        return config
    if q.numel() == 0 or k.numel() == 0:
        blocks = [None, None]
    else:
        with torch.npu.device(q.device):
            blocks = [
                normalize_block_sparse_tensors(
                    s,
                    batch_size=config["B"],
                    num_heads=config["H"],
                    seqlen_q=config["Sq"],
                    seqlen_k=config["Sk"],
                    device=q.device,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_k,
                    backward=backward,
                )
                for s, backward in ((block_sparse_tensors, False), (block_sparse_tensors_bwd, True))
            ]
    config.update(
        block_sparse_tensors=blocks[0],
        block_sparse_tensors_bwd=blocks[1],
        sparse_versions=sparse_tensor_versions(
            block_sparse_tensors, block_sparse_tensors_bwd, *blocks
        ),
    )
    return config


def _flash(q, k, v, *, input_requires_grad=None, autograd_func=None, **options):
    if torch.compiler.is_compiling():
        from .utils import ensure_backend

        ensure_backend()
        from .graph import attention

        return attention(q, k, v, input_requires_grad=input_requires_grad, **options)
    training = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))
    config = _prepare_config(q, k, v, training=training, **options)
    aux = config["aux_tensors"]
    cu_q, cu_k = config["cu_q"], config["cu_k"]
    if autograd_func is None:
        autograd_func = (
            FlashAttnVarlenFunc if cu_q is not None or cu_k is not None else FlashAttnFunc
        )
    if not training or config["mxfp8_scales"] is not None:
        out, lse = _forward(q, k, v, config)
    else:
        out, lse = autograd_func.apply(q, k, v, config, *aux)
    if input_requires_grad is None:
        input_requires_grad = any(t.requires_grad for t in (q, k, v))
    return out, lse if (options["return_lse"] or input_requires_grad) else None


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[Optional[int], Optional[int]] = (None, None),
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    deterministic: bool = False,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    aux_scalars: Optional[tuple] = None,
    block_sparse_tensors: Optional[BlockSparseTensorsTorch] = None,
    block_sparse_tensors_bwd: Optional[BlockSparseTensorsTorch] = None,
    return_lse: bool = False,
    gather_bwd_recompute_p: bool = False,
    gather_bwd_token_chunk: Optional[int] = None,
    config: None = None,
    scales: TensorwiseScales | BlockScales | None = None,
):
    """Compute fixed-length BSND attention with optional MXFP8 scales.

    With ``scales=None``, Q/K/V use the FP16/BF16 path. Both FP16/BF16 forward
    and MXFP8 forward support head dimensions 64, 128, 192, and 256 with Q/K
    sharing ``Dqk`` and V independently selecting ``Dv`` (FP16/BF16 backward
    currently supports ``Dqk = Dv = 128`` only). For inference-only MXFP8, pass
    prequantized E4M3FN Q/K/V and
    ``scales=BlockScales(q=..., k=..., v=...)`` containing E8M0 tensors
    (uint8 or float8_e8m0fnu) on the same Ascend 950 device. Q/K scale shapes
    end in ``(ceil(Dqk / 64), 2)``. V scales have shape
    ``(B, ceil(Sk/64), Hkv, Dv, 2)`` for BSND or ``(capacity, Hkv, Dv, 2)``
    for TND. Capacity covers the sum of ``ceil(segment_length / 64)`` with
    groups restarted per segment. MXFP8 inputs and scales must not require
    gradients. Output has final dimension ``Dv`` (matching ``q`` dtype for
    FP16/BF16, BF16 for MXFP8) and optional LSE is FP32. All supported
    dimensions use native CATLASS kernels.

    Parameters
    ----------
    q : torch.Tensor
        Queries of shape ``(B, Sq, Hq, Dqk)`` in BSND layout, where ``Dqk`` is
        64, 128, 192, or 256.
    k : torch.Tensor
        Keys of shape ``(B, Sk, Hkv, Dqk)`` in BSND layout, with the same dtype
        and device as ``q``.
    v : torch.Tensor
        Values of shape ``(B, Sk, Hkv, Dv)`` with the same dtype and device as
        ``k``. ``Dv`` is independently selected from 64, 128, 192, and 256.
    qv : None, optional
        Reserved MLA argument; only ``None`` is supported.
    gather_kv_indices : None, optional
        Reserved gather argument; only ``None`` is supported.
    softmax_scale : float or None, optional
        Finite scale within the FP32 range, applied to QK before score
        modification. Defaults to ``1 / sqrt(Dqk)``. Zero and negative
        scales are allowed.
    causal : bool, optional
        Apply bottom-right causal masking: ``kv_idx <= q_idx + Sk - Sq``.
        Sets the right window bound to zero. Ignored with ``mask_mod``.
    window_size : tuple of (int or None, int or None), optional
        Inclusive left/right bounds around ``center = q_idx + Sk - Sq``:
        ``center - left <= kv_idx <= center + right``. ``None`` leaves
        that side unbounded. Two negative bounds together mean unbounded;
        a single negative bound retains its signed boundary semantics.
        Bounds must fit signed int32. Ignored with ``mask_mod``.
    learnable_sink : None, optional
        Reserved sink argument; only ``None`` is supported.
    softcap : float, optional
        Zero disables softcapping. A nonzero value applies
        ``softcap * tanh(scaled_score / softcap)`` with a built-in VJP.
        Positive and negative finite values within the FP32 range are
        supported, provided they remain nonzero after FP32 conversion.
        Cannot be combined with ``score_mod`` or ``score_mod_bwd``.
    num_splits : int, optional
        Reserved SplitKV scheduling argument; only ``1`` is supported.
    pack_gqa : None, optional
        Reserved scheduling argument; only ``None`` is supported.
        GQA/MQA remain supported through the input head counts.
    deterministic : bool, optional
        Reserved deterministic-backward argument; only ``False`` is supported.
    score_mod : callable or None, optional
        ``@tla.jit`` callback transforming the scaled score, with signature
        ``(s, b, h, q_idx, kv_idx, seqlen_info, aux_tensors[, aux_scalars])``.
        ``None`` leaves scores unchanged. Scores are modified before masking.
    score_mod_bwd : callable or None, optional
        Explicit ``@tla.jit`` score VJP with signature
        ``(g, s, b, h, q_idx, kv_idx, seqlen_info, aux_tensors[, aux_scalars])``.
        Return the gradient with respect to the original scaled score ``s``
        for upstream gradient ``g``. Required when autograd is enabled and
        any Q/K/V requires gradients with a custom ``score_mod``.
    mask_mod : callable or None, optional
        ``@tla.jit`` visibility predicate with signature
        ``(b, h, q_idx, kv_idx, seqlen_info, aux_tensors[, aux_scalars])``.
        ``True`` means visible. Overrides ``causal`` and ``window_size``.
    aux_tensors : list of torch.Tensor or None, optional
        Read-only callback inputs on ``q.device``, with nonnegative strides
        and no gradients. Supported dtypes are bool, int32, int64, uint32,
        float16, bfloat16, and float32.
    aux_scalars : tuple of bool, int, or float or None, optional
        Callback inputs: Python booleans, signed int32-range integers, or
        finite FP32-range floats. Nonempty inputs require callbacks to
        accept the final ``aux_scalars`` argument.
    block_sparse_tensors : BlockSparseTensorsTorch or None, optional
        Forward metadata organized by query block, with logical block size
        128 by 128. Full blocks skip the mask callback, partial blocks
        evaluate it, and omitted blocks are skipped. ``None`` uses dense
        traversal or a supported built-in window schedule.
    block_sparse_tensors_bwd : BlockSparseTensorsTorch or None, optional
        Backward metadata organized by KV block, as returned by
        :func:`transpose_block_sparsity`. When omitted, backward reuses the
        forward graph. Supplied forward/backward lists must be consistent.
    return_lse : bool, optional
        Request LSE even when no input requires gradients, and enable its
        upstream gradient in backward. When ``False``, LSE may still be
        returned for gradient-requiring inputs, but its gradient is ignored.
    gather_bwd_recompute_p : bool, optional
        Reserved gather-backward argument; only ``False`` is supported.
    gather_bwd_token_chunk : int or None, optional
        Reserved gather-backward chunk size; only ``None`` is supported.
        Invalid gather combinations are validated before capability checks.

    config : None, optional
        Reserved tuning configuration; only ``None`` is supported.
    scales : TensorwiseScales or BlockScales or None, optional
        None selects FP16/BF16; BlockScales selects prequantized MXFP8.
        TensorwiseScales requires the top-level AscendC path; Flex rejects it.

    Returns
    -------
    out : torch.Tensor
        Attention output with Q's leading dimensions, device, and layout. Its
        final dimension is ``Dv`` for MXFP8. Dtype matches ``q`` for FP16/BF16
        and is BF16 for MXFP8.
    lse : torch.Tensor or None
        Contiguous FP32 natural-log log-sum-exp of shape ``(B, Hq, Sq)``.
        Returned when ``return_lse`` is true or any original Q/K/V input
        has ``requires_grad=True``, including inside ``torch.no_grad()``;
        otherwise ``None``. Autograd controls its ``requires_grad`` flag.
        Its gradient contributes only when ``return_lse=True``.

    Raises
    ------
    ValueError
        Inputs, dimensions, auxiliary data, sparse metadata, or gather
        combinations are invalid; score options conflict; or a custom
        training score has no VJP.
    TypeError
        Sparse metadata has an unsupported container type, or a removed
        extension parameter is passed.
    UnsupportedModError
        A callback is not a supported native TLA callable, has an
        incompatible signature, or callbacks have no common execution mode.
    NotImplementedError
        A reserved argument differs from its supported default, or sparse
        metadata requests unsupported block sizes or scheduling features.

    See Also
    --------
    flash_attn_varlen_func : Attention with independently fixed or packed Q/KV.
    compute_block_sparsity : Build explicit sparse block lists from a mask.

    Notes
    -----
    Non-contiguous or unaligned inputs are copied before entering the custom
    autograd function, preserving gradients to the original views. Contiguous
    inputs with 16-byte-aligned storage are reused. Empty batches and empty
    Q/KV sequences are supported; global empty inputs bypass the kernel.

    Callbacks receive a query-head index and segment-local sequence indices.
    ``seqlen_info`` is a :class:`SeqlenInfoQK`; fixed-side offsets are zero.
    Use ``@simt`` or ``@simd`` outside ``@tla.jit`` to mark the execution mode;
    an unmarked ``@tla.jit`` callback defaults to SIMT. Callbacks must share
    an available mode. Custom masks need explicit block metadata to skip
    blocks. Keep callback closures unchanged and rebuild sparse lists when
    their mask dependencies change.

    Only first-order Q/K/V gradients are supported; auxiliary inputs are
    non-differentiable. With ``return_lse=True``, out-only, LSE-only, and joint
    losses are supported; an LSE-only loss gives zero dV. Empty KV and fully
    masked rows with finite inputs produce zero output, ``-inf`` LSE, and
    zero row gradients. Nonfinite values follow kernel IEEE semantics.

    Examples
    --------
    Compute causal attention with grouped query heads on an NPU:

    >>> import torch
    >>> import torch_npu
    >>> from flash_attn_npu_4.catlass_dsl import flash_attn_func
    >>> q = torch.randn(2, 256, 4, 128, device="npu", dtype=torch.float16)
    >>> k = torch.randn(2, 256, 2, 128, device="npu", dtype=torch.float16)
    >>> out, lse = flash_attn_func(q, k, torch.randn_like(k), causal=True, return_lse=True)
    >>> tuple(out.shape), tuple(lse.shape)
    ((2, 256, 4, 128), (2, 4, 256))
    """
    if config is not None:
        raise NotImplementedError("Ascend 950 FA4 supports only config=None; tuning is reserved")
    if scales is not None:
        require_mxfp8_scales(scales)
    return _flash_attn_fixed(
        q,
        k,
        v,
        qv=qv,
        gather_kv_indices=gather_kv_indices,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        learnable_sink=learnable_sink,
        softcap=softcap,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        deterministic=deterministic,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        block_sparse_tensors=block_sparse_tensors,
        block_sparse_tensors_bwd=block_sparse_tensors_bwd,
        return_lse=return_lse,
        gather_bwd_recompute_p=gather_bwd_recompute_p,
        gather_bwd_token_chunk=gather_bwd_token_chunk,
        scales=scales,
    )


def _flash_attn_fixed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[Optional[int], Optional[int]] = (None, None),
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    deterministic: bool = False,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    aux_scalars: Optional[tuple] = None,
    block_sparse_tensors: Optional[BlockSparseTensorsTorch] = None,
    block_sparse_tensors_bwd: Optional[BlockSparseTensorsTorch] = None,
    return_lse: bool = False,
    gather_bwd_recompute_p: bool = False,
    gather_bwd_token_chunk: Optional[int] = None,
    *,
    scales: TensorwiseScales | BlockScales | None = None,
):
    # Low-overhead inference fast-path for standard BSND FP16/BF16 Decode (1 <= Sq <= 16).
    if (
        scales is None
        and qv is None
        and gather_kv_indices is None
        and learnable_sink is None
        and score_mod is None
        and score_mod_bwd is None
        and mask_mod is None
        and aux_tensors is None
        and aux_scalars is None
        and block_sparse_tensors is None
        and block_sparse_tensors_bwd is None
        and pack_gqa is None
        and gather_bwd_token_chunk is None
        and type(num_splits) is int
        and num_splits == 1
        and type(deterministic) is bool
        and not deterministic
        and type(gather_bwd_recompute_p) is bool
        and not gather_bwd_recompute_p
        and type(softcap) in (int, float)
        and softcap == 0.0
        and type(window_size) is tuple
        and window_size == (None, None)
        and type(causal) is bool
        and (softmax_scale is None or type(softmax_scale) in (int, float))
        and type(q) is torch.Tensor
        and type(k) is torch.Tensor
        and type(v) is torch.Tensor
        and q.ndim == 4
        and k.ndim == 4
        and v.ndim == 4
        and not (q.requires_grad or k.requires_grad or v.requires_grad)
        and not torch.compiler.is_compiling()
    ):
        B, Sq, H, Dqk = q.shape
        Bk, Sk, KH, Dk = k.shape
        Bv, Sv, KHv, Dv = v.shape
        if (
            1 <= Sq <= 16
            and B > 0
            and Sk > 0
            and B == Bk == Bv
            and Sk == Sv
            and KH == KHv
            and H >= 1
            and KH >= 1
            and (H % KH) == 0
            and Dqk == Dk
            and Dqk in _SUPPORTED_HEAD_DIMS
            and Dv in _SUPPORTED_HEAD_DIMS
            and q.device.type == "npu"
            and k.device == q.device
            and v.device == q.device
            and q.dtype in (torch.float16, torch.bfloat16)
            and k.dtype == q.dtype
            and v.dtype == q.dtype
            and q.is_contiguous()
            and k.is_contiguous()
            and v.is_contiguous()
            and ((q.data_ptr() | k.data_ptr() | v.data_ptr()) & 15) == 0
            and max(q.numel(), k.numel(), v.numel(), B * Sq * H * Dv) < 2**31
        ):
            scale_val = Dqk**-0.5 if softmax_scale is None else float(softmax_scale)
            if math.isfinite(scale_val) and abs(scale_val) <= _FLOAT32_MAX:
                from .runtime import launch_decode_fast

                fast_res = launch_decode_fast(
                    q, k, v, B, H, KH, Sq, Sk, scale_val, causal, return_lse
                )
                if fast_res is not None:
                    return fast_res

    gather_bwd_token_chunk = _validate_gather_bwd_kwargs(
        gather_kv_indices, gather_bwd_recompute_p, gather_bwd_token_chunk
    )
    _unsupported(
        qv=(qv, None),
        gather_kv_indices=(gather_kv_indices, None),
        learnable_sink=(learnable_sink, None),
        num_splits=(num_splits, 1),
        pack_gqa=(pack_gqa, None),
        deterministic=(deterministic, False),
        gather_bwd_recompute_p=(gather_bwd_recompute_p, False),
        gather_bwd_token_chunk=(gather_bwd_token_chunk, None),
    )
    if any((not isinstance(t, torch.Tensor) or t.ndim != 4 for t in (q, k, v))):
        raise ValueError("flash_attn_func requires BSND; use flash_attn_varlen_func for TND")
    if scales is not None:
        _resolve_mxfp8_scales(q, k, v, scales)
    input_requires_grad = any(t.requires_grad for t in (q, k, v))
    if not torch.compiler.is_compiling():
        q, k, v = (_canonical_input(t) for t in (q, k, v))
    return _flash(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        block_sparse_tensors=block_sparse_tensors,
        block_sparse_tensors_bwd=block_sparse_tensors_bwd,
        return_lse=return_lse,
        layout="BSND",
        input_requires_grad=input_requires_grad,
        autograd_func=FlashAttnFunc,
        **({"scales": scales} if scales is not None else {}),
    )


def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    min_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[Optional[int], Optional[int]] = (None, None),
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    deterministic: bool = False,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    block_sparse_tensors: Optional[BlockSparseTensorsTorch] = None,
    aux_tensors: Optional[list] = None,
    aux_scalars: Optional[tuple] = None,
    return_lse: bool = False,
    scheduler_metadata: Optional[SchedulerMetadataTensorsTorch] = None,
    seqlen_k_per_split: Optional[int] = None,
    disable_scheduler_metadata: bool = False,
    gather_bwd_recompute_p: bool = False,
    gather_bwd_token_chunk: Optional[int] = None,
    config: None = None,
    scales: TensorwiseScales | BlockScales | None = None,
):
    """Compute attention on independently fixed BSND or packed TND inputs.

    With ``scales=None``, Q/K/V use the FP16/BF16 path. For inference-only
    MXFP8, pass prequantized E4M3FN Q/K/V and
    ``scales=BlockScales(q=..., k=..., v=...)`` containing E8M0 tensors
    (uint8 or float8_e8m0fnu) on the same Ascend 950 device. Q and K use the
    same head dimension, while V may use a different one. Supported head
    dimensions are 64, 128, 192, and 256. Q/K scale shapes end in
    ``(ceil(Dqk / 64), 2)``. V scales have shape
    ``(B, ceil(Sk/64), Hkv, Dv, 2)`` for BSND or ``(capacity, Hkv, Dv, 2)``
    for TND. Capacity covers the sum of ``ceil(segment_length / 64)`` with
    groups restarted per segment. Inputs and scales must not require
    gradients. Output is BF16 with final dimension ``Dv`` and optional LSE is
    FP32. All supported dimensions use the native CATLASS MXFP8 kernel.

    Parameters
    ----------
    q : torch.Tensor
        Queries of shape ``(Tq, Hq, Dqk)`` for packed TND or
        ``(B, Sq, Hq, Dqk)`` for fixed BSND.
    k : torch.Tensor
        Keys of shape ``(Tk, Hkv, Dqk)`` for packed TND or
        ``(B, Sk, Hkv, Dqk)`` for fixed BSND. Dtype and device must match ``q``.
    v : torch.Tensor
        Values with shape ``(Tk, Hkv, Dv)`` or ``(B, Sk, Hkv, Dv)`` and the
        same dtype and device as ``k``. ``Dv`` may differ from ``Dqk``.
    qv : None, optional
        Reserved MLA argument; only ``None`` is supported.
    cu_seqlens_q : torch.Tensor or None, optional
        Required for packed Q: contiguous int32 cumulative token offsets of
        shape ``(B + 1,)`` on ``q.device``. Must be ``None`` for fixed Q.
    cu_seqlens_k : torch.Tensor or None, optional
        Required for packed KV, with the same contract as ``cu_seqlens_q``.
        Must be ``None`` for fixed KV.
    max_seqlen_q : int, torch.Tensor, or None, optional
        Upper bound on packed query segment lengths. ``None`` uses total
        query tokens for packed Q or the actual sequence length for fixed Q.
        Tensor hints are ignored without reading their values. An integer
        must cover all actual lengths; fixed-layout
        addressing always uses the tensor shape. Zero is allowed for empty Q.
    max_seqlen_k : int, torch.Tensor, or None, optional
        Upper bound on packed KV segment lengths, with the same hint rules
        as ``max_seqlen_q``. ``None`` uses total KV tokens for packed KV or
        the actual length for fixed KV. Zero is allowed for empty KV.
    min_seqlen_k : None, optional
        Reserved minimum-KV-length argument; only ``None`` is supported.
    seqused_q : None, optional
        Reserved used-query-length argument; only ``None`` is supported.
    seqused_k : None, optional
        Reserved used-KV-length argument; only ``None`` is supported.
    gather_kv_indices : None, optional
        Reserved gather argument; only ``None`` is supported.
    page_table : None, optional
        Reserved paged-KV argument; only ``None`` is supported.
    softmax_scale : float or None, optional
        Finite scale within the FP32 range, applied to QK before score
        modification. Defaults to ``1 / sqrt(Dqk)``; zero and negative
        scales are allowed.
    causal : bool, optional
        Apply bottom-right causal masking using each segment's actual lengths:
        ``kv_idx <= q_idx + seqlen_k - seqlen_q``. Sets the right window
        bound to zero. Ignored with ``mask_mod``.
    window_size : tuple of (int or None, int or None), optional
        Inclusive left/right bounds around the bottom-right aligned query
        position, using actual segment lengths. ``None`` leaves that side
        unbounded. Two negative bounds together mean unbounded; a single
        negative bound retains its signed boundary semantics. Bounds must
        fit signed int32. Ignored with ``mask_mod``.
    learnable_sink : None, optional
        Reserved sink argument; only ``None`` is supported.
    softcap : float, optional
        Zero disables softcapping. A nonzero value applies
        ``softcap * tanh(scaled_score / softcap)`` with a built-in VJP.
        Positive and negative finite values within the FP32 range are
        supported, provided they remain nonzero after FP32 conversion.
        Cannot be combined with ``score_mod`` or ``score_mod_bwd``.
    num_splits : int, optional
        Reserved SplitKV scheduling argument; only ``1`` is supported.
    pack_gqa : None, optional
        Reserved scheduling argument; only ``None`` is supported.
        GQA/MQA remain supported through the input head counts.
    deterministic : bool, optional
        Reserved deterministic-backward argument; only ``False`` is supported.
    score_mod : callable or None, optional
        ``@tla.jit`` scaled-score callback with signature
        ``(s, b, h, q_idx, kv_idx, seqlen_info, aux_tensors[, aux_scalars])``.
        ``None`` leaves scores unchanged. Scores are modified before masking.
    score_mod_bwd : callable or None, optional
        Explicit ``@tla.jit`` VJP with signature
        ``(g, s, b, h, q_idx, kv_idx, seqlen_info, aux_tensors[, aux_scalars])``.
        Returns the gradient with respect to the original scaled score ``s``
        for upstream gradient ``g``. Required when autograd is enabled and
        any Q/K/V requires gradients with a custom ``score_mod``.
    mask_mod : callable or None, optional
        ``@tla.jit`` visibility predicate with signature
        ``(b, h, q_idx, kv_idx, seqlen_info, aux_tensors[, aux_scalars])``.
        ``True`` means visible. Overrides ``causal`` and ``window_size``.
    block_sparse_tensors : BlockSparseTensorsTorch or None, optional
        Query-major metadata with logical block size 128 by 128. Full blocks
        skip the mask callback, partial blocks evaluate it, and omitted
        blocks are skipped. Backward uses the forward sparse graph; this
        entry does not accept a separate backward sparse-list argument.
    aux_tensors : list of torch.Tensor or None, optional
        Read-only callback inputs on ``q.device``, with nonnegative strides
        and no gradients. Supported dtypes are bool, int32, int64, uint32,
        float16, bfloat16, and float32.
    aux_scalars : tuple of bool, int, or float or None, optional
        Python booleans, signed int32-range integers, or finite FP32-range
        floats. Nonempty inputs require callbacks to accept ``aux_scalars``.
    return_lse : bool, optional
        Request LSE even when no input requires gradients, and enable its
        upstream gradient in backward. When ``False``, LSE may still be
        returned for gradient-requiring inputs, but its gradient is ignored.
    scheduler_metadata : None, optional
        Reserved scheduling metadata; only ``None`` is supported.
    seqlen_k_per_split : None, optional
        Reserved per-split sequence length; only ``None`` is supported.
    disable_scheduler_metadata : bool, optional
        Reserved scheduling argument; only ``False`` is supported.
    gather_bwd_recompute_p : bool, optional
        Reserved gather-backward argument; only ``False`` is supported.
    gather_bwd_token_chunk : int or None, optional
        Reserved gather-backward chunk size; only ``None`` is supported.
        Invalid gather combinations are validated before capability checks.

    config : None, optional
        Reserved tuning configuration; only ``None`` is supported.
    scales : TensorwiseScales or BlockScales or None, optional
        None selects FP16/BF16; BlockScales selects prequantized MXFP8.
        TensorwiseScales requires the top-level AscendC path; Flex rejects it.

    Returns
    -------
    out : torch.Tensor
        Output with Q's leading dimensions, device, and layout. Its final
        dimension is ``Dv`` for MXFP8. Dtype matches ``q`` for FP16/BF16 and is
        BF16 for MXFP8.
    lse : torch.Tensor or None
        Contiguous FP32 natural-log log-sum-exp: ``(Hq, Tq)`` for packed Q
        or ``(B, Hq, Sq)`` for fixed Q. Returned when ``return_lse`` is true
        or any original Q/K/V input has ``requires_grad=True``, including
        inside ``torch.no_grad()``; otherwise ``None``. Autograd controls its
        ``requires_grad`` flag. Its gradient contributes only when
        ``return_lse=True``.

    Raises
    ------
    ValueError
        Input layouts, dimensions, length metadata, auxiliary inputs, sparse
        metadata, or gather combinations are invalid; score options conflict;
        or a custom training score has no VJP.
    TypeError
        An attention input is not a tensor, sparse metadata has an unsupported
        container type, or a removed extension parameter is passed.
    UnsupportedModError
        A callback is not a supported native TLA callable, has an
        incompatible signature, or callbacks have no common execution mode.
    NotImplementedError
        Reserved options differ from their supported defaults, or sparse
        metadata requests unsupported features.

    See Also
    --------
    flash_attn_func : Fixed-length attention with the same score/mask semantics.
    compute_block_sparsity : Construct fixed or packed sparse metadata.

    Notes
    -----
    Cumulative offsets must start at zero, be nondecreasing, end at the
    corresponding total token count, and describe segments no longer than
    an explicit integer maximum. NPU calls do not read these values back to
    validate them; the caller must maintain these invariants. Zero-length
    segments, empty batches, and empty Q/KV inputs are supported. Global
    empty inputs bypass the kernel.

    Callbacks receive a query-head index and segment-local sequence indices.
    ``seqlen_info`` is a :class:`SeqlenInfoQK` with actual segment lengths and
    packed token offsets; fixed-side offsets are zero. Use ``@simt`` or
    ``@simd`` outside ``@tla.jit`` to mark the execution mode; unmarked JIT
    callbacks default to SIMT. Callbacks must share an available mode. Custom
    masks need explicit block metadata to skip blocks. Keep callback closures
    unchanged and rebuild sparse lists when their mask dependencies change.

    Non-contiguous or unaligned inputs are copied before entering the custom
    autograd function, preserving gradients to the original views. Contiguous
    inputs with 16-byte-aligned storage are reused. Only first-order Q/K/V
    gradients are supported; auxiliary inputs are non-differentiable. With
    ``return_lse=True``, out-only, LSE-only, and joint losses are supported;
    an LSE-only loss gives zero dV. Empty KV and fully masked rows with finite
    inputs produce zero output, ``-inf`` LSE, and zero row gradients.
    Nonfinite values follow kernel IEEE semantics.

    Examples
    --------
    Pack two query and KV sequences with different lengths:

    >>> import torch
    >>> import torch_npu
    >>> from flash_attn_npu_4.catlass_dsl import flash_attn_varlen_func
    >>> cu_q = torch.tensor([0, 16, 40], device="npu", dtype=torch.int32)
    >>> cu_k = torch.tensor([0, 20, 52], device="npu", dtype=torch.int32)
    >>> q = torch.randn(40, 4, 128, device="npu", dtype=torch.float16)
    >>> k = torch.randn(52, 2, 128, device="npu", dtype=torch.float16)
    >>> out, lse = flash_attn_varlen_func(
    ...     q, k, torch.randn_like(k), cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
    ...     max_seqlen_q=24, max_seqlen_k=32, causal=True, return_lse=True)
    >>> tuple(out.shape), tuple(lse.shape)
    ((40, 4, 128), (4, 40))
    """
    if config is not None:
        raise NotImplementedError("Ascend 950 FA4 supports only config=None; tuning is reserved")
    if scales is not None:
        require_mxfp8_scales(scales)
    return _flash_attn_varlen(
        q,
        k,
        v,
        qv=qv,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        min_seqlen_k=min_seqlen_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        gather_kv_indices=gather_kv_indices,
        page_table=page_table,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        learnable_sink=learnable_sink,
        softcap=softcap,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        deterministic=deterministic,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        block_sparse_tensors=block_sparse_tensors,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        return_lse=return_lse,
        scheduler_metadata=scheduler_metadata,
        seqlen_k_per_split=seqlen_k_per_split,
        disable_scheduler_metadata=disable_scheduler_metadata,
        gather_bwd_recompute_p=gather_bwd_recompute_p,
        gather_bwd_token_chunk=gather_bwd_token_chunk,
        scales=scales,
    )


def _flash_attn_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    min_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[Optional[int], Optional[int]] = (None, None),
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    deterministic: bool = False,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    block_sparse_tensors: Optional[BlockSparseTensorsTorch] = None,
    aux_tensors: Optional[list] = None,
    aux_scalars: Optional[tuple] = None,
    return_lse: bool = False,
    scheduler_metadata: Optional[SchedulerMetadataTensorsTorch] = None,
    seqlen_k_per_split: Optional[int] = None,
    disable_scheduler_metadata: bool = False,
    gather_bwd_recompute_p: bool = False,
    gather_bwd_token_chunk: Optional[int] = None,
    *,
    scales: TensorwiseScales | BlockScales | None = None,
):
    gather_bwd_token_chunk = _validate_gather_bwd_kwargs(
        gather_kv_indices, gather_bwd_recompute_p, gather_bwd_token_chunk
    )
    _unsupported(
        qv=(qv, None),
        min_seqlen_k=(min_seqlen_k, None),
        seqused_q=(seqused_q, None),
        seqused_k=(seqused_k, None),
        gather_kv_indices=(gather_kv_indices, None),
        page_table=(page_table, None),
        learnable_sink=(learnable_sink, None),
        num_splits=(num_splits, 1),
        pack_gqa=(pack_gqa, None),
        deterministic=(deterministic, False),
        scheduler_metadata=(scheduler_metadata, None),
        seqlen_k_per_split=(seqlen_k_per_split, None),
        disable_scheduler_metadata=(disable_scheduler_metadata, False),
        gather_bwd_recompute_p=(gather_bwd_recompute_p, False),
        gather_bwd_token_chunk=(gather_bwd_token_chunk, None),
    )
    if scales is not None:
        _resolve_mxfp8_scales(q, k, v, scales)
    input_requires_grad = any(isinstance(t, torch.Tensor) and t.requires_grad for t in (q, k, v))
    if not torch.compiler.is_compiling():
        q, k, v = (_canonical_input(t) for t in (q, k, v))
        max_seqlen_q = _maximum_length(q, max_seqlen_q)
        max_seqlen_k = _maximum_length(k, max_seqlen_k)
    return _flash(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        block_sparse_tensors=block_sparse_tensors,
        block_sparse_tensors_bwd=None,
        return_lse=return_lse,
        layout="BSND",
        input_requires_grad=input_requires_grad,
        autograd_func=FlashAttnVarlenFunc,
        cu_q=cu_seqlens_q,
        cu_k=cu_seqlens_k,
        max_q=max_seqlen_q,
        max_k=max_seqlen_k,
        **({"scales": scales} if scales is not None else {}),
    )


def _launch_inputs(q, k, v, *, cu_q, cu_k, max_q, max_k, **options):
    # Inductor passes BSND views of BNSD storage. Keep the input layout even
    # with preallocated outputs, so a destination never forces Q/K/V copies.
    if (
        not isinstance(q, torch.Tensor)
        or not isinstance(k, torch.Tensor)
        or not isinstance(v, torch.Tensor)
    ):
        raise TypeError("q/k/v must be tensors")
    transposed = False
    if q.ndim == k.ndim == v.ndim == 4 and (
        not q.is_contiguous() or (q.shape[1] == 1 and not k.is_contiguous())
    ):
        # A single query token is contiguous in both layouts.
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        transposed = qt.is_contiguous() and (q.shape[1] != 1 or kt.is_contiguous())
        if transposed:
            q, k, v = qt, kt, vt
    if transposed:
        scales = options.get("scales")
        if isinstance(scales, BlockScales) and all(
            isinstance(t, torch.Tensor) and t.ndim == 5 for t in scales
        ):
            options["scales"] = BlockScales(*(t.transpose(1, 2) for t in scales))
    q, k, v = _canonical_input(q), _canonical_input(k), _canonical_input(v)
    layout = "BNSD" if transposed else "BSND"
    if q.ndim == 3 or max_q is not None:
        max_q = _maximum_length(q, max_q, layout=layout)
    if k.ndim == 3 or max_k is not None:
        max_k = _maximum_length(k, max_k, layout=layout)
    config = _prepare_config(
        q,
        k,
        v,
        cu_q=cu_q,
        cu_k=cu_k,
        max_q=max_q,
        max_k=max_k,
        layout=layout,
        cute_window=True,
        **options,
    )
    return q, k, v, config


def _launch_tensor(t, name, shape, dtype, device, *, transpose=False, writable=False):
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if transpose and t.ndim == 4:
        t = t.transpose(1, 2)
    if t.shape != shape or t.dtype != dtype or t.device != device:
        raise ValueError(
            f"{name} must have shape {tuple(shape)}, dtype {dtype} and device {device}"
        )
    if writable:
        # Never silently replace a caller's buffer with a contiguous copy.
        if not t.is_contiguous() or (t.numel() and t.data_ptr() % 16):
            raise ValueError(f"{name} must be contiguous in the launch layout and 16-byte aligned")
        return t
    if t.ndim == 2:  # Packed LSE is [H, total_q].
        return _canonical_input(t.unsqueeze(0)).squeeze(0)
    return _canonical_input(t)


def _check_launch_outputs(outputs, inputs):
    # Only contiguous views reach this point. Disjoint slices of one compiler
    # allocation are valid, but a write must not clobber another live tensor.
    ranges = []
    for index, t in enumerate((*inputs, *outputs)):
        if t is not None and t.numel():
            start = t.data_ptr()
            end = start + t.nbytes
            if index >= len(inputs) and any(start < hi and lo < end for lo, hi in ranges):
                raise ValueError(
                    "attention output buffers must not overlap inputs or other outputs"
                )
            ranges.append((start, end))


@torch.no_grad()
def _flash_attn_fwd(
    q: Optional[torch.Tensor],
    k: Optional[torch.Tensor],
    v: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    min_seqlen_k: Optional[int] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    softcap: Optional[float] = None,
    window_size_left: Optional[int] = None,
    window_size_right: Optional[int] = None,
    learnable_sink: Optional[torch.Tensor] = None,
    tile_mn: Optional[Tuple[int, int]] = None,
    mma_pv_is_rs: Optional[bool] = None,
    intra_wg_overlap: Optional[bool] = None,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    _arch: Optional[int] = None,
    score_mod: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    block_sparse_tensors: Optional[BlockSparseTensorsTorch] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    aux_tensors: Optional[list[torch.Tensor]] = None,
    aux_scalars: Optional[tuple] = None,
    scales: TensorwiseScales | BlockScales | None = None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    scheduler_metadata: Optional[SchedulerMetadataTensorsTorch] = None,
    seqlen_k_per_split: Optional[int] = None,
    disable_scheduler_metadata: bool = False,
    gather_bwd_recompute_p: bool = False,
    *,
    config: None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, None, None, None]:
    """CuTe-compatible private launch. Return O, natural-log LSE and three unused MLA slots."""
    _unsupported(
        qv=(qv, None),
        seqused_q=(seqused_q, None),
        seqused_k=(seqused_k, None),
        min_seqlen_k=(min_seqlen_k, None),
        page_table=(page_table, None),
        learnable_sink=(learnable_sink, None),
        tile_mn=(tile_mn, None),
        mma_pv_is_rs=(mma_pv_is_rs, None),
        intra_wg_overlap=(intra_wg_overlap, None),
        num_splits=(num_splits, 1),
        pack_gqa=(pack_gqa, None),
        _arch=(_arch, None),
        gather_kv_indices=(gather_kv_indices, None),
        scheduler_metadata=(scheduler_metadata, None),
        seqlen_k_per_split=(seqlen_k_per_split, None),
        disable_scheduler_metadata=(disable_scheduler_metadata, False),
        gather_bwd_recompute_p=(gather_bwd_recompute_p, False),
        config=(config, None),
    )
    needs_lse = (
        return_lse
        or lse is not None
        or any(isinstance(t, torch.Tensor) and t.requires_grad for t in (q, k, v))
    )
    q, k, v, params = _launch_inputs(
        q,
        k,
        v,
        cu_q=cu_seqlens_q,
        cu_k=cu_seqlens_k,
        max_q=max_seqlen_q,
        max_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=(window_size_left, window_size_right),
        softcap=0.0 if softcap is None else softcap,
        score_mod=score_mod,
        score_mod_bwd=None,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        block_sparse_tensors=block_sparse_tensors,
        block_sparse_tensors_bwd=None,
        return_lse=needs_lse,
        scales=scales,
    )
    transposed = params["layout"] == "BNSD"
    output = None
    if out is not None:
        dtype = torch.bfloat16 if scales is not None else q.dtype
        out_shape = q.shape[:-1] + (v.shape[-1],)
        output = _launch_tensor(
            out, "out", out_shape, dtype, q.device, transpose=transposed, writable=True
        )
    if lse is not None:
        lse = _launch_tensor(
            lse, "lse", _lse_shape(q, params), torch.float32, q.device, writable=True
        )
    if out is not None or lse is not None:
        _check_launch_outputs((output, lse), (q, k, v))
    output, logs = _forward(q, k, v, params, out=output, lse=lse)
    if out is None:
        out = output.transpose(1, 2) if transposed else output
    return out, logs if needs_lse else None, None, None, None


@torch.no_grad()
def _flash_attn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: Optional[torch.Tensor],
    lse: torch.Tensor,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    softcap: Optional[float] = 0.0,
    window_size_left: Optional[int] = None,
    window_size_right: Optional[int] = None,
    m_block_size: int = 64,
    n_block_size: int = 128,
    num_threads: int = 256,
    pack_gqa: bool = False,
    num_stages_Q: int = 2,
    num_stages_dO: int = 2,
    SdP_swapAB: bool = False,
    dKV_swapAB: bool = False,
    dQ_swapAB: bool = False,
    AtomLayoutMSdP: int = 2,
    AtomLayoutNdKV: int = 2,
    AtomLayoutMdQ: int = 2,
    V_in_regs: bool = False,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    deterministic: bool = False,
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensors: Optional[list[torch.Tensor]] = None,
    aux_scalars: Optional[tuple] = None,
    block_sparse_tensors: Optional[BlockSparseTensorsTorch] = None,
    dlse: Optional[torch.Tensor] = None,
    learnable_sink: Optional[torch.Tensor] = None,
    *,
    config: None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch the backward directly, with KV-major sparse lists and optional destinations."""
    _unsupported(
        seqused_q=(seqused_q, None),
        seqused_k=(seqused_k, None),
        deterministic=(deterministic, False),
        learnable_sink=(learnable_sink, None),
        config=(config, None),
        V_in_regs=(V_in_regs, False),
    )
    # As in CuTe, legacy CUDA tiling and pipeline hints do not select the kernel.
    destinations = (dq, dk, dv)
    q, k, v, params = _launch_inputs(
        q,
        k,
        v,
        cu_q=cu_seqlens_q,
        cu_k=cu_seqlens_k,
        max_q=max_seqlen_q,
        max_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=(window_size_left, window_size_right),
        softcap=0.0 if softcap is None else softcap,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        block_sparse_tensors=None,
        block_sparse_tensors_bwd=block_sparse_tensors,
        return_lse=True,
        training=True,
    )
    transposed = params["layout"] == "BNSD"
    out = _launch_tensor(out, "out", q.shape, q.dtype, q.device, transpose=transposed)
    lse = _launch_tensor(lse, "lse", _lse_shape(q, params), torch.float32, q.device)
    if dout is not None:
        dout = _launch_tensor(dout, "dout", q.shape, q.dtype, q.device, transpose=transposed)
    if dlse is not None:
        dlse = _launch_tensor(dlse, "dlse", lse.shape, torch.float32, q.device)
    if dq is not None or dk is not None or dv is not None:
        dq, dk, dv = (
            _launch_tensor(
                t, name, ref.shape, ref.dtype, ref.device, transpose=transposed, writable=True
            )
            if t is not None
            else None
            for t, name, ref in zip(destinations, ("dq", "dk", "dv"), (q, k, v))
        )
        _check_launch_outputs((dq, dk, dv), (q, k, v, out, lse, dout, dlse))
    grads = _backward(q, k, v, out, lse, params, dout, dlse, dq=dq, dk=dk, dv=dv)
    if transposed:
        return tuple(
            dst if dst is not None else grad.transpose(1, 2)
            for grad, dst in zip(grads, destinations)
        )
    return grads
