# Copyright (c) 2026, Minghua Shen.

"""Shared custom-mask checks. Device-specific limits are enforced by the native tree hosts."""

import torch


def _check_options(label, causal, window_size, k_new, v_new):
    if causal or window_size[0] >= 0 or window_size[1] >= 0:
        raise RuntimeError(
            f"{label} is the final effective mask and cannot be combined with causal or window_size"
        )
    if k_new is not None or v_new is not None:
        raise RuntimeError(f"{label} does not support append-KV")


def _check_tensor(q, mask, label, dtype):
    if mask.dim() != 2:
        shape = (
            "[total_q, max_seqlen_k]" if dtype == torch.int8 else "[total_q, ceil(max_seqlen_k/8)]"
        )
        raise RuntimeError(f"{label} must be 2-dimensional {shape}; got {mask.dim()}")
    if mask.dtype != dtype:
        raise RuntimeError(f"{label} must have dtype {dtype}; got {mask.dtype}")
    if not mask.is_contiguous():
        raise RuntimeError(f"{label} must be contiguous")
    if mask.device.type != "npu" or mask.device != q.device:
        raise RuntimeError(
            f"{label} must be a contiguous {dtype} NPU tensor on the same device as q; "
            f"got {mask.device} vs q on {q.device}"
        )


def validate_cache(
    attn_mask,
    attn_mask_packed_keep,
    cu_seqlens_q,
    causal=False,
    window_size=(-1, -1),
    k=None,
    v=None,
):
    if attn_mask is None and attn_mask_packed_keep is None:
        return
    name = "attn_mask" if attn_mask is not None else "attn_mask_packed_keep"
    label = f"flash_attn_npu_3: {name}"
    if cu_seqlens_q is None:
        raise RuntimeError(
            f"{label} on flash_attn_with_kvcache is only supported "
            "with the TND layout (cu_seqlens_q required); BSND/BNSD have no custom mask"
        )
    _check_options(label, causal, window_size, k, v)


def validate_forward(
    q,
    attn_mask,
    attn_mask_packed_keep,
    is_varlen_q,
    layout,
    causal,
    window_size_left,
    window_size_right,
    k_new,
    v_new,
):
    if attn_mask is None and attn_mask_packed_keep is None:
        return None, None
    name = "attn_mask" if attn_mask is not None else "attn_mask_packed_keep"
    label = f"flash_attn_npu_3: {name}"
    if not is_varlen_q:
        raise RuntimeError(
            f"{label} is only supported with the TND (varlen packed) "
            f"layout (cu_seqlens_q required); got layout={layout}"
        )
    _check_options(label, causal, (window_size_left, window_size_right), k_new, v_new)
    if attn_mask is not None:
        _check_tensor(q, attn_mask, "flash_attn_npu_3: attn_mask", torch.int8)
    if attn_mask_packed_keep is not None:
        _check_tensor(
            q, attn_mask_packed_keep, "flash_attn_npu_3: attn_mask_packed_keep", torch.uint8
        )
    return attn_mask, attn_mask_packed_keep


# Keep the existing interface imports. Only the 950 forward passes offsets instead of a flag.
validate_cache_910 = validate_cache_950 = validate_cache
validate_forward_910 = validate_forward


def validate_forward_950(
    q,
    attn_mask,
    attn_mask_packed_keep,
    cu_seqlens_q,
    layout,
    causal,
    window_size_left,
    window_size_right,
    k_new,
    v_new,
):
    validate_forward(
        q,
        attn_mask,
        attn_mask_packed_keep,
        cu_seqlens_q is not None,
        layout,
        causal,
        window_size_left,
        window_size_right,
        k_new,
        v_new,
    )
