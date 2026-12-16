# Copyright (c) 2026, Minghua Shen.

"""Checks for explicit masks and KV-cache contexts, before native dispatch."""

import torch


def validate_forward_910(
    q, attn_mask, attn_mask_packed_keep, is_varlen_q, layout, causal,
    window_size_left, window_size_right, k_new, v_new,
):
    if attn_mask is not None:
        if not is_varlen_q:
            raise RuntimeError(
                "flash_attn_npu_3: attn_mask is only supported with the TND (varlen packed) "
                f"layout (cu_seqlens_q required); got layout={layout}"
            )
        if causal or window_size_left >= 0 or window_size_right >= 0:
            raise RuntimeError(
                "flash_attn_npu_3: attn_mask is the final effective mask and cannot be "
                "combined with causal or window_size"
            )
        if k_new is not None or v_new is not None:
            raise RuntimeError(
                "flash_attn_npu_3: attn_mask does not support append-KV (k_new/v_new)"
            )
        if attn_mask.dim() != 2:
            raise RuntimeError(
                f"flash_attn_npu_3: attn_mask must be 2-dimensional [total_q, max_seqlen_k]; got {attn_mask.dim()}"
            )
        if attn_mask.dtype != torch.int8:
            raise RuntimeError(
                f"flash_attn_npu_3: attn_mask must have dtype torch.int8; got {attn_mask.dtype}"
            )
        if not attn_mask.is_contiguous():
            raise RuntimeError("flash_attn_npu_3: attn_mask must be contiguous")
        if attn_mask.device.type != "npu" or attn_mask.device != q.device:
            raise RuntimeError(
                "flash_attn_npu_3: attn_mask must be a contiguous torch.int8 NPU tensor on the "
                f"same device as q; got {attn_mask.device} vs q on {q.device}"
            )
        attn_mask = attn_mask.contiguous()

    if attn_mask_packed_keep is not None:
        if not is_varlen_q:
            raise RuntimeError(
                "flash_attn_npu_3: attn_mask_packed_keep is only supported with the TND (varlen packed) "
                f"layout (cu_seqlens_q required); got layout={layout}"
            )
        if causal or window_size_left >= 0 or window_size_right >= 0:
            raise RuntimeError(
                "flash_attn_npu_3: attn_mask_packed_keep is the final effective mask and cannot be "
                "combined with causal or window_size"
            )
        if k_new is not None or v_new is not None:
            raise RuntimeError(
                "flash_attn_npu_3: attn_mask_packed_keep does not support append-KV (k_new/v_new)"
            )
        if attn_mask_packed_keep.dim() != 2:
            raise RuntimeError(
                "flash_attn_npu_3: attn_mask_packed_keep must be 2-dimensional [total_q, ceil(max_seqlen_k/8)]; "
                f"got {attn_mask_packed_keep.dim()}"
            )
        if attn_mask_packed_keep.dtype != torch.uint8:
            raise RuntimeError(
                "flash_attn_npu_3: attn_mask_packed_keep must have dtype torch.uint8; "
                f"got {attn_mask_packed_keep.dtype}"
            )
        if not attn_mask_packed_keep.is_contiguous():
            raise RuntimeError("flash_attn_npu_3: attn_mask_packed_keep must be contiguous")
        if attn_mask_packed_keep.device.type != "npu" or attn_mask_packed_keep.device != q.device:
            raise RuntimeError(
                "flash_attn_npu_3: attn_mask_packed_keep must be a contiguous torch.uint8 NPU tensor on the "
                f"same device as q; got {attn_mask_packed_keep.device} vs q on {q.device}"
            )
        attn_mask_packed_keep = attn_mask_packed_keep.contiguous()
    return attn_mask, attn_mask_packed_keep


def validate_cache_910(attn_mask, attn_mask_packed_keep, cu_seqlens_q):
    if attn_mask is not None and cu_seqlens_q is None:
        raise RuntimeError(
            "flash_attn_npu_3: attn_mask on flash_attn_with_kvcache is only supported "
            "with the TND layout (cu_seqlens_q required); BSND/BNSD have no custom mask"
        )
    if attn_mask_packed_keep is not None and cu_seqlens_q is None:
        raise RuntimeError(
            "flash_attn_npu_3: attn_mask_packed_keep on flash_attn_with_kvcache is only supported "
            "with the TND layout (cu_seqlens_q required); BSND/BNSD have no custom mask"
        )


def validate_forward_950(
    q, attn_mask, attn_mask_packed_keep, cu_seqlens_q, layout, causal,
    window_size_left, window_size_right, k_new, v_new,
):
    name = "attn_mask" if attn_mask is not None else "attn_mask_packed_keep"
    mask = attn_mask if attn_mask is not None else attn_mask_packed_keep
    if cu_seqlens_q is None:
        raise RuntimeError(
            f"flash_attn_npu_3_950: {name} is only supported with the TND "
            f"(varlen packed) layout (cu_seqlens_q required); got layout={layout}"
        )
    if causal or window_size_left >= 0 or window_size_right >= 0:
        raise RuntimeError(
            f"flash_attn_npu_3_950: {name} is the final effective mask and cannot be "
            "combined with causal or window_size"
        )
    if k_new is not None or v_new is not None:
        raise RuntimeError(
            f"flash_attn_npu_3_950: {name} does not support append-KV (k_new/v_new)"
        )
    if mask.dim() != 2:
        raise RuntimeError(
            f"flash_attn_npu_3_950: {name} must be 2-dimensional; got {mask.dim()}"
        )
    expected_dtype = torch.int8 if attn_mask is not None else torch.uint8
    if mask.dtype != expected_dtype:
        raise RuntimeError(
            f"flash_attn_npu_3_950: {name} must have dtype {expected_dtype}; got {mask.dtype}"
        )
    if not mask.is_contiguous():
        raise RuntimeError(f"flash_attn_npu_3_950: {name} must be contiguous")
    if mask.device.type != "npu" or mask.device != q.device:
        raise RuntimeError(
            f"flash_attn_npu_3_950: {name} must be an NPU tensor on the same device as q; "
            f"got {mask.device} vs q on {q.device}"
        )
    if q.dtype == torch.float8_e4m3fn:
        raise RuntimeError("flash_attn_npu_3_950: custom mask does not support FP8 inputs yet")
    if q.shape[-1] == 512:
        raise RuntimeError(
            "flash_attn_npu_3_950: custom mask does not support head_dim=512 yet"
        )


def validate_cache_950(attn_mask, attn_mask_packed_keep, cu_seqlens_q, causal, window_size, k, v):
    if (attn_mask is not None or attn_mask_packed_keep is not None) and cu_seqlens_q is None:
        raise RuntimeError(
            "flash_attn_npu_3_950: fa3_custom_mask on flash_attn_with_kvcache is only supported "
            "with the TND layout (cu_seqlens_q required); BSND/BNSD have no custom mask"
        )
    if attn_mask is not None and (causal or window_size[0] >= 0 or window_size[1] >= 0):
        raise RuntimeError(
            "flash_attn_npu_3_950: attn_mask is the final effective mask and cannot be "
            "combined with causal or window_size"
        )
    if attn_mask_packed_keep is not None and (causal or window_size[0] >= 0 or window_size[1] >= 0):
        raise RuntimeError(
            "flash_attn_npu_3_950: attn_mask_packed_keep is the final effective mask and cannot be "
            "combined with causal or window_size"
        )
    if (attn_mask is not None or attn_mask_packed_keep is not None) and (
        k is not None or v is not None
    ):
        raise RuntimeError("flash_attn_npu_3_950: custom mask does not support append-KV (k/v)")
