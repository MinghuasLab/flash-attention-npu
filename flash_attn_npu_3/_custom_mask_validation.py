# Copyright (c) 2026, Minghua Shen.

"""Checks for explicit masks and KV-cache contexts, before native dispatch."""

import torch


def _check_window(label, causal, window_size):
    if causal or window_size[0] >= 0 or window_size[1] >= 0:
        raise RuntimeError(
            f"{label} is the final effective mask and cannot be combined with causal or window_size"
        )


def _check_forward_options(label, is_varlen_q, layout, causal, left, right, k_new, v_new):
    if not is_varlen_q:
        raise RuntimeError(
            f"{label} is only supported with the TND (varlen packed) "
            f"layout (cu_seqlens_q required); got layout={layout}"
        )
    _check_window(label, causal, (left, right))
    if k_new is not None or v_new is not None:
        raise RuntimeError(f"{label} does not support append-KV (k_new/v_new)")


def _check_tensor(q, mask, label, dtype, *, detailed=False):
    if mask.dim() != 2:
        shape = ""
        if detailed:
            shape = (
                " [total_q, max_seqlen_k]"
                if dtype == torch.int8
                else " [total_q, ceil(max_seqlen_k/8)]"
            )
        raise RuntimeError(f"{label} must be 2-dimensional{shape}; got {mask.dim()}")
    if mask.dtype != dtype:
        raise RuntimeError(f"{label} must have dtype {dtype}; got {mask.dtype}")
    if not mask.is_contiguous():
        raise RuntimeError(f"{label} must be contiguous")
    if mask.device.type != "npu" or mask.device != q.device:
        description = f"a contiguous {dtype} NPU tensor" if detailed else "an NPU tensor"
        raise RuntimeError(
            f"{label} must be {description} on the same device as q; got {mask.device} vs q on {q.device}"
        )


def _check_cache_layout(label, cu_seqlens_q):
    if cu_seqlens_q is None:
        raise RuntimeError(
            f"{label} on flash_attn_with_kvcache is only supported "
            "with the TND layout (cu_seqlens_q required); BSND/BNSD have no custom mask"
        )


def validate_forward_910(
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
    _check_forward_options(
        f"flash_attn_npu_3: {name}",
        is_varlen_q,
        layout,
        causal,
        window_size_left,
        window_size_right,
        k_new,
        v_new,
    )
    if attn_mask is not None:
        _check_tensor(q, attn_mask, "flash_attn_npu_3: attn_mask", torch.int8, detailed=True)
        attn_mask = attn_mask.contiguous()
    if attn_mask_packed_keep is not None:
        _check_tensor(
            q,
            attn_mask_packed_keep,
            "flash_attn_npu_3: attn_mask_packed_keep",
            torch.uint8,
            detailed=True,
        )
        attn_mask_packed_keep = attn_mask_packed_keep.contiguous()
    return attn_mask, attn_mask_packed_keep


def validate_cache_910(attn_mask, attn_mask_packed_keep, cu_seqlens_q):
    if attn_mask is not None or attn_mask_packed_keep is not None:
        name = "attn_mask" if attn_mask is not None else "attn_mask_packed_keep"
        _check_cache_layout(f"flash_attn_npu_3: {name}", cu_seqlens_q)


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
    name = "attn_mask" if attn_mask is not None else "attn_mask_packed_keep"
    label = f"flash_attn_npu_3_950: {name}"
    _check_forward_options(
        label,
        cu_seqlens_q is not None,
        layout,
        causal,
        window_size_left,
        window_size_right,
        k_new,
        v_new,
    )
    if attn_mask is not None:
        _check_tensor(q, attn_mask, label, torch.int8)
    else:
        _check_tensor(q, attn_mask_packed_keep, label, torch.uint8)
    if q.dtype == torch.float8_e4m3fn:
        raise RuntimeError("flash_attn_npu_3_950: custom mask does not support FP8 inputs yet")
    if q.shape[-1] == 512:
        raise RuntimeError("flash_attn_npu_3_950: custom mask does not support head_dim=512 yet")


def validate_cache_950(attn_mask, attn_mask_packed_keep, cu_seqlens_q, causal, window_size, k, v):
    if attn_mask is None and attn_mask_packed_keep is None:
        return
    _check_cache_layout("flash_attn_npu_3_950: fa3_custom_mask", cu_seqlens_q)
    name = "attn_mask" if attn_mask is not None else "attn_mask_packed_keep"
    _check_window(f"flash_attn_npu_3_950: {name}", causal, window_size)
    if k is not None or v is not None:
        raise RuntimeError("flash_attn_npu_3_950: custom mask does not support append-KV (k/v)")
