# Copyright (c) 2026, Minghua Shen.

"""Public attention interface.

The specialized paths launch CATLASS kernels. Extended MXFP8 dimensions use a
Torch/NPU compatibility implementation until matching CATLASS kernels exist.
"""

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


_MXFP8_HEAD_DIMS = (64, 128, 192, 256)


def _mxfp8_qk_scale_shape(tensor, head_dim):
    """Return the group32 Q/K scale shape for the input's logical layout."""
    # MXFP8 stores two adjacent group32 exponents in the final dimension.
    return tensor.shape[:-1] + (head_dim // 64, 2)


def _mxfp8_decode_e8m0(scale):
    """Decode E8M0 bytes to FP32 scale values on the input device."""
    raw = scale.view(torch.uint8).to(torch.float32)
    return torch.pow(torch.tensor(2.0, device=scale.device), raw - 127.0)


def _mxfp8_dequant_qk(tensor, scale):
    groups = tensor.shape[-1] // 32
    factors = _mxfp8_decode_e8m0(scale).reshape(*tensor.shape[:-1], groups)
    factors = factors.repeat_interleave(32, dim=-1)
    return tensor.float() * factors


def _mxfp8_dequant_v_fixed(tensor, scale, layout):
    """Decode V scales for one fixed BSND/BNSD batch."""
    if layout == "BSND":
        # [B, ceil(S/64), H, D, 2] -> [B, S, H, D]
        groups = _mxfp8_decode_e8m0(scale)
        groups = groups.permute(0, 1, 4, 2, 3)
        groups = groups.reshape(tensor.shape[0], -1, tensor.shape[2], tensor.shape[3])
        factors = groups.repeat_interleave(32, dim=1)[:, : tensor.shape[1]]
    else:
        # [B, H, ceil(S/64), D, 2] -> [B, H, S, D]
        groups = _mxfp8_decode_e8m0(scale)
        groups = groups.permute(0, 1, 2, 4, 3)
        groups = groups.reshape(tensor.shape[0], tensor.shape[1], -1, tensor.shape[3])
        factors = groups.repeat_interleave(32, dim=2)[:, :, : tensor.shape[2]]
    return tensor.float() * factors


def _mxfp8_dequant_v_packed(tensor, scale, cu_k):
    """Decode packed V scales, restarting the 32-row groups per sequence."""
    result = torch.empty(tensor.shape, dtype=torch.float32, device=tensor.device)
    boundaries = cu_k.detach().cpu().tolist()
    scale_offset = 0
    for start, end in zip(boundaries, boundaries[1:]):
        length = end - start
        count = (length + 63) // 64
        values = tensor[start:end].float()
        if scale_offset + count > scale.shape[0]:
            raise ValueError(
                "packed MXFP8 V scales do not have enough capacity for all sequence segments"
            )
        groups = _mxfp8_decode_e8m0(scale[scale_offset : scale_offset + count])
        # The final scale axis stores two adjacent 32-row groups.  Expand
        # those group exponents into one factor row per token before applying
        # them to the packed [T, H, D] values.
        groups = groups.permute(0, 3, 1, 2).reshape(count * 2, tensor.shape[1], tensor.shape[2])
        groups = groups.repeat_interleave(32, dim=0)
        result[start:end] = values * groups[:length]
        scale_offset += count
    return result


def _mxfp8_fallback_mask(mask, sq, sk, device):
    """Materialize the built-in mask subset used by the compatibility path."""
    if mask is None:
        return None
    from .mods import builtin_info

    info = builtin_info(mask)
    if info is None:
        raise NotImplementedError(
            "MXFP8 compatibility dimensions currently support built-in masks only"
        )
    kind, value = info[0], info[1]
    q = torch.arange(sq, device=device, dtype=torch.int32)[:, None]
    k = torch.arange(sk, device=device, dtype=torch.int32)[None, :]
    if kind == "all":
        return None
    if kind in ("causal", "causal_bottom_right"):
        shift = sk - sq if kind == "causal_bottom_right" else 0
        return k <= q + shift
    if kind == "local_window":
        left, right = value
        center = q + sk - sq
        result = torch.ones((sq, sk), dtype=torch.bool, device=device)
        if left is not None:
            result &= center - k <= left
        if right is not None:
            result &= k - center <= right
        return result
    if kind == "window":
        return (q >= k) & (q - k < value)
    raise NotImplementedError(
        f"MXFP8 compatibility path does not materialize built-in mask {kind!r}"
    )


def _mxfp8_fallback_attention(q, k, v, config):
    """Functional MXFP8 fallback for dimensions outside the 128 fast path.

    The 128x128 CATLASS kernel remains the performance path. This path decodes
    MXFP8 to FP32, computes the requested built-in mask attention, and writes
    BF16 output. It is intentionally conservative and rejects custom score or
    mask callbacks because their device callback cannot be evaluated by Torch.
    """
    if config.get("score_mod") is not None or config.get("aux_tensors") or config.get("aux_scalars"):
        raise NotImplementedError(
            "MXFP8 compatibility path supports built-in masks without score/aux callbacks"
        )
    if config.get("block_sparse_tensors") is not None:
        raise NotImplementedError(
            "MXFP8 compatibility path does not yet materialize block-sparse metadata"
        )

    layout = config.get("layout", "BSND")
    scales = config["mxfp8_scales"]
    qf = _mxfp8_dequant_qk(q, scales[0])
    kf = _mxfp8_dequant_qk(k, scales[1])
    if k.ndim == 4:
        vf = _mxfp8_dequant_v_fixed(v, scales[2], layout)
    else:
        if config.get("cu_k") is None:
            raise ValueError("packed MXFP8 V requires cu_seqlens_k")
        vf = _mxfp8_dequant_v_packed(v, scales[2], config["cu_k"])

    v_dim = v.shape[-1]
    scale = float(config["scale"])
    q_heads, kv_heads = config["H"], config["KH"]
    if q_heads % kv_heads:
        raise ValueError("Hq must be divisible by Hkv")
    head_map = torch.arange(q_heads, device=q.device) // (q_heads // kv_heads)

    def one_sequence(q_seq, k_seq, v_seq, b):
        # Sequence-major slices are [S, H, D].
        if q_seq.shape[0] == 0:
            return (
                torch.empty((0, q_heads, v_dim), dtype=torch.bfloat16, device=q.device),
                torch.empty((q_heads, 0), dtype=torch.float32, device=q.device),
            )
        if k_seq.shape[0] == 0:
            return (
                torch.zeros((q_seq.shape[0], q_heads, v_dim), dtype=torch.bfloat16, device=q.device),
                torch.full(
                    (q_heads, q_seq.shape[0]),
                    -torch.inf,
                    dtype=torch.float32,
                    device=q.device,
                ),
            )
        qh = q_seq.transpose(0, 1).float()
        kh = k_seq.transpose(0, 1).index_select(0, head_map).float()
        vh = v_seq.transpose(0, 1).index_select(0, head_map).float()
        scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale
        mask = _mxfp8_fallback_mask(config.get("mask_mod"), q_seq.shape[0], k_seq.shape[0], q.device)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        if mask is not None:
            # Rows outside a bottom-right causal window can be fully masked.
            # Torch softmax returns NaNs for an all -inf row, while the FA
            # contract defines that row as zero output with -inf LSE.
            visible = mask.any(dim=-1).unsqueeze(0).unsqueeze(-1)
            probs = torch.where(visible, probs, torch.zeros_like(probs))
        output = torch.matmul(probs, vh).transpose(0, 1).to(torch.bfloat16)
        return output, lse

    # Q and KV can independently use fixed BSND/BNSD or packed TND storage.
    # Normalize each fixed side to sequence-major slices, then restore Q's
    # original layout for the returned output.
    q_packed = q.ndim == 3
    k_packed = k.ndim == 3
    cu_q = config.get("cu_q")
    cu_k = config.get("cu_k")
    q_bounds = cu_q.detach().cpu().tolist() if q_packed and cu_q is not None else None
    k_bounds = cu_k.detach().cpu().tolist() if k_packed and cu_k is not None else None
    if q_packed and q_bounds is None:
        raise ValueError("packed MXFP8 Q requires cu_seqlens_q")
    if k_packed and k_bounds is None:
        raise ValueError("packed MXFP8 K/V requires cu_seqlens_k")

    def fixed_sequence(tensor, batch):
        return tensor[batch] if layout == "BSND" else tensor[batch].transpose(0, 1)

    outputs, lses = [], []
    for batch in range(config["B"]):
        if q_packed:
            q0, q1 = q_bounds[batch], q_bounds[batch + 1]
            q_seq = qf[q0:q1]
        else:
            q_seq = fixed_sequence(qf, batch)
        if k_packed:
            k0, k1 = k_bounds[batch], k_bounds[batch + 1]
            k_seq, v_seq = kf[k0:k1], vf[k0:k1]
        else:
            k_seq, v_seq = fixed_sequence(kf, batch), fixed_sequence(vf, batch)
        qo, lo = one_sequence(q_seq, k_seq, v_seq, batch)
        if not q_packed and layout == "BNSD":
            qo = qo.transpose(0, 1).contiguous()
        outputs.append(qo)
        lses.append(lo)
    if q_packed:
        output = torch.cat(outputs, dim=0) if outputs else torch.empty_like(q, dtype=torch.bfloat16)
        lse = (
            torch.cat(lses, dim=1)
            if lses
            else torch.empty((q_heads, 0), dtype=torch.float32, device=q.device)
        )
    else:
        output = torch.stack(outputs) if outputs else torch.empty_like(q, dtype=torch.bfloat16)
        lse = (
            torch.stack(lses)
            if lses
            else torch.empty((0, q_heads, config["Sq"]), dtype=torch.float32, device=q.device)
        )
    return output, lse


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
    if k.ndim != v.ndim or k.shape[:-1] != v.shape[:-1]:
        raise ValueError("MXFP8 K/V shapes must match except for the head dimension")
    if q.shape[-1] != k.shape[-1] or any(t.shape[-1] not in _MXFP8_HEAD_DIMS for t in (q, k, v)):
        raise ValueError(
            "MXFP8 Q/K head dimensions must match and Q/K/V dimensions must be one of 64, 128, 192, 256"
        )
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
    if mxfp8_scales is None:
        if k.shape != v.shape or any(t.shape[-1] != 128 for t in (q, k, v)):
            raise ValueError("k/v shapes must match and all head dimensions must be 128")
    else:
        if q.shape[-1] != k.shape[-1]:
            raise ValueError("MXFP8 Q/K head dimensions must match")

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
    if max(q.numel(), k.numel(), B * H * ((Sq + 127) // 128)) >= 2**31:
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


def _forward(q, k, v, config):
    """Allocate and launch once, shared by eager autograd and graph operators."""
    from .runtime import launch_attention

    output_dtype = torch.bfloat16 if config.get("mxfp8_scales") is not None else q.dtype
    output_shape = q.shape[:-1] + (v.shape[-1],)
    output = torch.empty(output_shape, dtype=output_dtype, device=q.device)
    if q.ndim == 4:
        lse_shape = (
            (q.shape[0], q.shape[2], q.shape[1]) if config.get("layout") == "BSND" else q.shape[:-1]
        )
    else:
        lse_shape = (q.shape[1], q.shape[0])
    # LSE is head-major in both the kernel and the public API.
    lse = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
    if q.numel() == 0 or k.numel() == 0:
        output.zero_()
        lse.fill_(-torch.inf)
    else:
        # CATLASS currently has a specialized D=128 MXFP8 kernel.  Keep that
        # path unchanged and use a functional decode/attention path for the
        # additional head dimensions and unequal QK/V dimensions in the first
        # implementation.
        if config.get("mxfp8_scales") is not None and (
            q.shape[-1] != 128 or v.shape[-1] != 128
        ):
            output, lse = _mxfp8_fallback_attention(q, k, v, config)
        else:
            launch_attention(q, k, v, output, lse, config)
    return output, lse


def _attention_forward(ctx, q, k, v, config, *aux):
    output, lse = _forward(q, k, v, config)
    ctx.config = config
    ctx.aux_count = len(aux)
    boundaries = tuple(t for t in (config["cu_q"], config["cu_k"]) if t is not None)
    ctx.save_for_backward(q, k, v, output, lse, *aux, *boundaries)
    ctx.set_materialize_grads(False)
    return output, lse


def _backward(q, k, v, out, lse, config, dout, dlse):
    from .runtime import launch_attention

    if config.get("mxfp8_scales") is not None:
        raise NotImplementedError("MXFP8 supports inference forward only")
    if not config.get("return_lse", False):
        dlse = None
    if q.numel() == 0 or k.numel() == 0 or (dout is None and dlse is None):
        return tuple(torch.zeros_like(t) for t in (q, k, v))
    if dout is None:
        dout = torch.zeros_like(out)
    validate_sparse_versions(config.get("sparse_versions", ()))
    # Autograd routinely supplies broadcast/strided gradients. Materializing
    # dO changes layout only, not the attention computation.
    dout = dout.contiguous()
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    dk_acc, dv_acc = (
        torch.empty_like(k, dtype=torch.float32),
        torch.empty_like(v, dtype=torch.float32),
    )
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
):
    from . import builtin
    from .callbacks import prepare_mod
    from .mods import callback_mode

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
    if left is not None and right is not None and left < 0 and right < 0:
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
        score_mod=score,
        score_mod_bwd=grad,
        mask_mod=mask,
        block_sparse_tensors=blocks[0],
        block_sparse_tensors_bwd=blocks[1],
        sparse_versions=sparse_tensor_versions(
            block_sparse_tensors, block_sparse_tensors_bwd, *blocks
        ),
        return_lse=return_lse,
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
    if config["mxfp8_scales"] is not None:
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
    FP32. D=128 with Dv=128 uses the CATLASS MXFP8 kernel. Other supported
    dimensions currently use a functional compatibility path with built-in
    masks.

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
    FP32. D=128 with Dv=128 uses the CATLASS MXFP8 kernel. Other supported
    dimensions currently use a functional compatibility path with built-in
    masks.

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
