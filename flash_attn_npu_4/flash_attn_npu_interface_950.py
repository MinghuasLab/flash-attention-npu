# Copyright (c) 2023, Tri Dao.
# Modified by Minghua Shen, 2026.

import threading
from typing import Any, Callable, NamedTuple, Optional, Tuple

import torch

from .catlass_dsl import utils as _catlass_utils

from _flash_attn_npu_950 import (
    can_run_eager_backward,
    prepare_prefix,
    try_cross_backward,
    try_dense_backward,
)

# isort: off
import flash_attn_npu_4_950
# isort: on


if torch.__version__ >= "2.4.0":
    _torch_custom_op_wrapper = torch.library.custom_op
    _torch_register_fake_wrapper = torch.library.register_fake
else:

    def _noop_custom_op_wrapper(name, fn=None, /, *, mutates_args, device_types=None, schema=None):
        def wrap(func):
            return func

        if fn is None:
            return wrap
        return fn

    def _noop_register_fake_wrapper(op, fn=None, /, *, lib=None, _stacklevel=1):
        def wrap(func):
            return func

        if fn is None:
            return wrap
        return fn

    _torch_custom_op_wrapper = _noop_custom_op_wrapper
    _torch_register_fake_wrapper = _noop_register_fake_wrapper


_LAYOUT_TND = 0
_LAYOUT_BSND = 1
_LAYOUT_BNSD = 2
_HAS_DENSE_BWD = hasattr(flash_attn_npu_4_950, "_bwd_dense")
_HAS_ALLOCATING_BWD = hasattr(flash_attn_npu_4_950, "_bwd_allocating")


def _backward_head_dims(qk_dim, v_dim):
    """Round asymmetric backward inputs up to an implemented head-dim bucket."""
    if not 0 < v_dim < qk_dim <= 512:
        return qk_dim, v_dim
    qk_bucket = ((qk_dim + 63) // 64) * 64
    v_bucket = 128 if qk_bucket == 192 and v_dim <= 128 else qk_bucket
    return qk_bucket, v_bucket


def _maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def _full_contiguous(x):
    """Linear GM operands (backward tensors and descales) need full contiguity;
    ``_maybe_contiguous`` only guarantees stride(-1) == 1, which
    permuted last-dim-minor views also satisfy."""
    return x.contiguous() if x is not None and not x.is_contiguous() else x


def _window_to_npu(window_size: Optional[int]) -> int:
    return -1 if window_size is None else int(window_size)


def _transposed_bnsd_view(t):
    """``t.transpose(1, 2)`` if ``t`` is packed BNSD storage seen as a BSND view, else ``None``."""
    if t is None or t.dim() != 4:
        return None
    _, n1, _, n3 = t.shape
    if t.stride(3) == 1 and t.stride(1) == n3 and t.stride(2) == n1 * n3:
        return t.transpose(1, 2)
    return None


def _detect_layout(q, k, v, page_table, cu_seqlens_k):
    """Return ``(layout, q, k, v, out_transposed)``: the layout code shared with the C++
    host, the operands to hand the kernel, and whether ``out`` must be transposed back to
    match the shape of the query the caller passed in.

    Only a stride match selects BNSD; otherwise rank-4 operands are read as BSND. Paged and
    cu-packed (TND) Q/K/V are never BNSD.
    """
    if k is not None and v is not None and v.dim() != k.dim():
        raise RuntimeError(
            "flash_attn_npu_3_950: key and value must have the same rank for layout detection"
        )

    if q.dim() != 4 or k.dim() != 4 or page_table is not None or cu_seqlens_k is not None:
        return _LAYOUT_BSND, q, k, v, False

    q_bnsd = _transposed_bnsd_view(q)
    k_bnsd = _transposed_bnsd_view(k)
    v_bnsd = _transposed_bnsd_view(v)
    # A singleton sequence/head axis has identical BSND and BNSD storage.
    # Let a non-degenerate FP8 operand anchor layout detection for MQA and Q=1.
    if q.dtype == torch.float8_e4m3fn and any(x is not None for x in (q_bnsd, k_bnsd, v_bnsd)):
        if q_bnsd is None and q.is_contiguous() and (q.shape[1] == 1 or q.shape[2] == 1):
            q_bnsd = q.transpose(1, 2)
        if k_bnsd is None and k.is_contiguous() and (k.shape[1] == 1 or k.shape[2] == 1):
            k_bnsd = k.transpose(1, 2)
        if v_bnsd is None and v.is_contiguous() and (v.shape[1] == 1 or v.shape[2] == 1):
            v_bnsd = v.transpose(1, 2)
    if q_bnsd is not None and k_bnsd is not None and v_bnsd is not None:
        return _LAYOUT_BNSD, q_bnsd, k_bnsd, v_bnsd, True

    return _LAYOUT_BSND, q, k, v, False


# Ascend950 FA4 metadata contains only serialized FAInferStaticTilingData. Keep
# this in sync with fa_metadata::MetadataBytes(false) in
# csrc/ascend950/flash_attn_npu_4/fa_metadata_args.h.  Unlike the FA3
# metadata, its size does not depend on the input sequence lengths or mask.
_SCHEDULER_METADATA_TILING_BYTES = 5976


def _paged_kv_inner_layout(x):
    """Return the packed inner layout of a logical [page, token, head, dim] cache."""
    if x is None or x.dim() != 4:
        return None
    page_size, num_heads, head_dim = x.shape[1:]
    if x.stride(1) == num_heads * head_dim and x.stride(2) == head_dim and x.stride(3) == 1:
        return "BBND"
    if x.stride(1) == head_dim and x.stride(2) == page_size * head_dim and x.stride(3) == 1:
        return "BNBD"
    return None


def _prepare_forward_qkv(q, k, v, page_table, *, append_kv):
    """Apply the same forward stride policy as FA4 and FIA.

    Dense operands use fixed packed kernel strides and are materialized. Paged
    K/V remain zero-copy when both caches have the same packed BBND or BNBD
    inner layout; dimension 0 may still be strided. Other paged views fall
    back to packed BBND storage. FP8 caches always use packed BBND storage.

    Append-KV is the exception: replacing a cache with a temporary contiguous
    copy would lose the API's in-place cache update, so an unsupported cache
    view is rejected instead of copied.
    """
    q = q.contiguous()
    # The FP8 kernel still uses packed page addressing.
    if page_table is None or q.dtype == torch.float8_e4m3fn:
        if append_kv and (not k.is_contiguous() or not v.is_contiguous()):
            raise RuntimeError(
                "FA3 append-KV requires contiguous dense K/V caches because the caches are updated in place"
            )
        return q, k.contiguous(), v.contiguous()

    key_layout = _paged_kv_inner_layout(k)
    value_layout = _paged_kv_inner_layout(v)
    if key_layout is not None and key_layout == value_layout:
        return q, k, v
    if append_kv:
        raise RuntimeError(
            "FA3 append-KV requires paged K/V caches with the same packed BBND or BNBD inner layout"
        )
    return q, k.contiguous(), v.contiguous()


@_torch_custom_op_wrapper(
    "flash_attn_npu_4_950::_get_scheduler_metadata",
    mutates_args=(),
    device_types="npu",
)
def _get_scheduler_metadata_op(
    batch_size: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_heads_q: int,
    num_heads_kv: int,
    headdim: int,
    headdim_v: int,
    cache_seqlens: Optional[torch.Tensor],
    cu_seqlens_q: Optional[torch.Tensor],
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    num_splits: int,
    pack_gqa: Optional[bool],
    sm_margin: int,
    seqused_q: Optional[torch.Tensor] = None,
    quant_mode: int = 0,
    cu_seqlens_k: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # Keep the raw pybind call behind a torch.library op.  Calling a pybind
    # function directly from a torch.compile graph is treated as an opaque
    # Python/C++ builtin and causes a Dynamo graph break.
    return flash_attn_npu_4_950.get_scheduler_metadata(
        batch_size,
        max_seqlen_q,
        max_seqlen_k,
        num_heads_q,
        num_heads_kv,
        headdim,
        headdim_v,
        cache_seqlens,
        cu_seqlens_q,
        causal,
        window_size_left,
        window_size_right,
        num_splits,
        pack_gqa,
        sm_margin,
        seqused_q,
        quant_mode,
        cu_seqlens_k=cu_seqlens_k,
    )


@_torch_register_fake_wrapper("flash_attn_npu_4_950::_get_scheduler_metadata")
def _get_scheduler_metadata_fake(
    batch_size: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_heads_q: int,
    num_heads_kv: int,
    headdim: int,
    headdim_v: int,
    cache_seqlens: Optional[torch.Tensor],
    cu_seqlens_q: Optional[torch.Tensor],
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    num_splits: int,
    pack_gqa: Optional[bool],
    sm_margin: int,
    seqused_q: Optional[torch.Tensor] = None,
    quant_mode: int = 0,
    cu_seqlens_k: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # The metadata is an opaque byte buffer during tracing.  Ascend950 FA4
    # serializes one fixed-size FAInferStaticTilingData object, so returning
    # a static shape lets Dynamo keep the custom op in the graph.
    kv_lengths = cache_seqlens if cache_seqlens is not None else cu_seqlens_k
    if kv_lengths is None:
        raise ValueError("cache_seqlens or cu_seqlens_k is required")
    return torch.empty(
        (_SCHEDULER_METADATA_TILING_BYTES,),
        dtype=torch.uint8,
        device=kv_lengths.device,
    )


def get_scheduler_metadata(
    max_seqlen_q,
    max_seqlen_k,
    nheads,
    nheads_kv,
    headdim,
    num_splits,
    headdim_v=None,
    pack_gqa=None,
    causal=False,
    window_size_left=None,
    window_size_right=None,
    seqlen_k_new=0,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    leftpad_k: Optional[torch.Tensor] = None,
    seqlen_k_per_split: Optional[int] = None,
    _arch: Optional[int] = None,
    qkv_dtype: Optional[torch.dtype] = None,
):
    """Precompute Ascend 950 FA4 metadata using the Tri Dao FA4 signature.

    Ascend FA4 does not support KV updates, padded BSND Q lengths, left padding, or
    fixed split lengths. Those Tri Dao parameters remain as compatibility
    placeholders and must retain their default unsupported values.
    """
    if seqlen_k_new != 0:
        raise ValueError("Ascend 950 FA4 does not support seqlen_k_new")
    if cu_seqlens_k_new is not None:
        raise ValueError("Ascend 950 FA4 does not support cu_seqlens_k_new")
    if leftpad_k is not None:
        raise ValueError("Ascend 950 FA4 does not support leftpad_k")
    if seqlen_k_per_split is not None:
        raise ValueError("Ascend 950 FA4 does not support seqlen_k_per_split")
    if _arch is not None:
        raise ValueError("Ascend 950 FA4 does not accept _arch")
    if cu_seqlens_q is not None:
        cu_seqlens_q = _maybe_contiguous(cu_seqlens_q)
    if seqused_q is not None:
        seqused_q = _maybe_contiguous(seqused_q)
    if seqused_k is not None:
        batch_size = seqused_k.numel()
    elif cu_seqlens_k is not None:
        batch_size = cu_seqlens_k.numel() - 1
    else:
        raise ValueError("seqused_k or cu_seqlens_k is required")
    if cu_seqlens_q is not None and cu_seqlens_q.numel() != batch_size + 1:
        raise ValueError("cu_seqlens_q batch size does not match seqused_k")
    if seqused_q is not None and seqused_q.numel() != batch_size:
        raise ValueError("seqused_q batch size does not match seqused_k")
    if headdim_v is None:
        headdim_v = headdim
    if window_size_left is None:
        window_size_left = -1
    if window_size_right is None:
        window_size_right = -1
    if pack_gqa is not None and pack_gqa:
        raise ValueError("Ascend 950 FA4 does not support pack_gqa=True")
    return _get_scheduler_metadata_op(
        batch_size,
        max_seqlen_q,
        max_seqlen_k,
        nheads,
        nheads_kv,
        headdim,
        headdim_v,
        seqused_k,
        cu_seqlens_q,
        causal,
        window_size_left,
        window_size_right,
        num_splits,
        pack_gqa,
        0,
        seqused_q,
        int(qkv_dtype == torch.float8_e4m3fn),
        cu_seqlens_k=cu_seqlens_k,
    )


@_torch_custom_op_wrapper(
    "flash_attn_npu_4_C::_flash_attn_forward", mutates_args=(), device_types="npu"
)
def _flash_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    out_: Optional[torch.Tensor] = None,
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
    window_size_left: int = -1,
    window_size_right: int = -1,
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 0,
    pack_gqa: Optional[bool] = None,
    return_lse: bool = False,
    scheduler_metadata: Optional[torch.Tensor] = None,
    layout: int = _LAYOUT_BSND,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    build_scheduler_metadata: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if qv is not None:
        raise NotImplementedError("Ascend950 FA4 forward does not support qv")
    q, k, v = _prepare_forward_qkv(q, k, v, page_table, append_kv=False)
    cu_seqlens_q, cu_seqlens_k = (_maybe_contiguous(x) for x in (cu_seqlens_q, cu_seqlens_k))
    seqused_q, seqused_k = (_maybe_contiguous(x) for x in (seqused_q, seqused_k))
    page_table = _maybe_contiguous(page_table)
    learnable_sink = _full_contiguous(learnable_sink)
    q_descale, k_descale, v_descale = (
        _full_contiguous(x) for x in (q_descale, k_descale, v_descale)
    )

    out_t, softmax_lse = flash_attn_npu_4_950.fwd(
        q,
        k,
        v,
        qv,
        out_,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        min_seqlen_k,
        page_table,
        gather_kv_indices,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        num_splits,
        pack_gqa,
        learnable_sink,
        return_lse,
        scheduler_metadata,
        layout,
        q_descale,
        k_descale,
        v_descale,
        build_scheduler_metadata=build_scheduler_metadata,
    )

    return out_t, softmax_lse


def _flash_attn_backward_op_impl(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    seqused_q: Optional[torch.Tensor],
    seqused_k: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    softmax_scale: Optional[float],
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    deterministic: bool,
    sink: Optional[torch.Tensor] = None,
    dsink: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # Same storage detection as forward; retain logical BSND shapes for host/output.
    if cu_seqlens_q is not None:
        layout = _LAYOUT_TND
    else:
        layout = _detect_layout(q, k, v, None, cu_seqlens_k)[0]

    dout, q, k, v, out = [x.contiguous() if x.stride(-1) != 1 else x for x in (dout, q, k, v, out)]
    softmax_lse = softmax_lse.contiguous()
    sink = _full_contiguous(sink)
    _dq, _dk, _dv, softmax_d = flash_attn_npu_4_950.bwd(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        dq,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        deterministic,
        0,  # sm_margin
        layout,
        sink=sink,
        dsink=dsink,
    )
    return softmax_d


_flash_attn_backward_op = _torch_custom_op_wrapper(
    "flash_attn_npu_4_950_C::_flash_attn_backward_op",
    mutates_args=("dq", "dk", "dv"),
    device_types="npu",
)(_flash_attn_backward_op_impl)


@_torch_custom_op_wrapper(
    "flash_attn_npu_4_950_C::_flash_attn_backward_with_dsink_op",
    mutates_args=("dq", "dk", "dv", "dsink"),
    device_types="npu",
)
def _flash_attn_backward_with_dsink_op(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    seqused_q: Optional[torch.Tensor],
    seqused_k: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    softmax_scale: Optional[float],
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    deterministic: bool,
    sink: torch.Tensor,
    dsink: torch.Tensor,
) -> torch.Tensor:
    return _flash_attn_backward_op_impl(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        dq,
        dk,
        dv,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        deterministic,
        sink,
        dsink,
    )


@_torch_register_fake_wrapper("flash_attn_npu_4_950_C::_flash_attn_backward_with_dsink_op")
@_torch_register_fake_wrapper("flash_attn_npu_4_950_C::_flash_attn_backward_op")
def _flash_attn_backward_op_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    seqused_q: Optional[torch.Tensor],
    seqused_k: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    softmax_scale: Optional[float],
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    deterministic: bool,
    sink: Optional[torch.Tensor] = None,
    dsink: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return softmax_d metadata for the Ascend 950 backward op."""
    del (
        dout,
        k,
        v,
        out,
        softmax_lse,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        dq,
        dk,
        dv,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        deterministic,
        sink,
        dsink,
    )
    is_varlen_q = cu_seqlens_q is not None
    if is_varlen_q:
        return torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32, device=q.device)
    batch_size = q.shape[0]
    nheads = q.shape[2]
    seqlen_q = q.shape[1]
    return torch.empty((batch_size, nheads, seqlen_q), dtype=torch.float32, device=q.device)


_tnd_uploads = threading.local()


def _upload_slot():
    upload = getattr(_tnd_uploads, "slot", None)
    if upload is None:
        upload = _tnd_uploads.slot = flash_attn_npu_4_950._FagTndUpload()
    return upload


def _flash_attn_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    softcap: float = 0.0,
    window_size_left: Optional[int] = None,
    window_size_right: Optional[int] = None,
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
    dlse: Optional[torch.Tensor] = None,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    aux_scalars: Optional[tuple] = None,
    block_sparse_tensors: Optional[Any] = None,
    qv: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    learnable_sink: Optional[torch.Tensor] = None,
    pack_gqa: bool = False,
    dsink: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del dlse

    assert score_mod is None, "flash_attn_npu_v4 950 bwd does not support score_mod"
    assert score_mod_bwd is None, "flash_attn_npu_v4 950 bwd does not support score_mod_bwd"
    assert mask_mod is None, "flash_attn_npu_v4 950 bwd does not support mask_mod"
    assert aux_tensors is None, "flash_attn_npu_v4 950 bwd does not support aux_tensors"
    assert aux_scalars is None, "flash_attn_npu_v4 950 bwd does not support aux_scalars"
    assert block_sparse_tensors is None, (
        "flash_attn_npu_v4 950 bwd does not support block_sparse_tensors"
    )
    assert not pack_gqa, "flash_attn_npu_v4 950 bwd does not support pack_gqa=True"
    assert qv is None, "flash_attn_npu_v4 950 bwd does not support qv"
    assert page_table is None, "flash_attn_npu_v4 950 bwd does not support page_table"
    assert gather_kv_indices is None, "flash_attn_npu_v4 950 bwd does not support gather_kv_indices"

    # Keep logical BSND/TND shapes, including views backed by BNSD storage.
    # Layout detection and strided input addressing are handled by the backend.
    seqused_q_c = _full_contiguous(seqused_q) if seqused_q is not None else None
    seqused_k_c = _full_contiguous(seqused_k) if seqused_k is not None else None

    if dq is None and dk is None and dv is None and learnable_sink is None and dsink is None:
        native = _try_eager_bwd_allocating(
            q,
            k,
            v,
            out,
            dout,
            lse,
            softmax_scale,
            causal,
            softcap,
            window_size_left,
            window_size_right,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q_c,
            seqused_k_c,
            max_seqlen_q,
            max_seqlen_k,
            deterministic,
        )
        if native is not None:
            return native

    if dq is None:
        dq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if dk is None:
        dk = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    if dv is None:
        dv = torch.empty(v.shape, dtype=v.dtype, device=v.device)

    qk_head_dim, v_head_dim = q.shape[-1], v.shape[-1]
    qk_bucket, v_bucket = _backward_head_dims(qk_head_dim, v_head_dim)
    if (qk_bucket, v_bucket) == (192, 128) and deterministic and cu_seqlens_q is None:
        raise ValueError("flash_attn_npu_v4 950 MLA backward with deterministic=True requires TND")
    pad_heads = (qk_bucket, v_bucket) != (qk_head_dim, v_head_dim)
    if pad_heads:
        if softmax_scale is None:
            softmax_scale = qk_head_dim ** (-0.5)
        q_kernel, k_kernel = [
            torch.nn.functional.pad(x, (0, qk_bucket - qk_head_dim))
            if qk_bucket != qk_head_dim
            else x
            for x in (q, k)
        ]
        v_kernel, out_kernel, dout_kernel = [
            torch.nn.functional.pad(x, (0, v_bucket - v_head_dim)) if v_bucket != v_head_dim else x
            for x in (v, out, dout)
        ]
        dq_kernel = torch.empty(q_kernel.shape, dtype=q.dtype, device=q.device)
        dk_kernel = torch.empty(k_kernel.shape, dtype=k.dtype, device=k.device)
        dv_kernel = torch.empty(v_kernel.shape, dtype=v.dtype, device=v.device)
    else:
        q_kernel, k_kernel, v_kernel, out_kernel, dout_kernel = q, k, v, out, dout
        dq_kernel, dk_kernel, dv_kernel = dq, dk, dv

    if dsink is not None:
        if learnable_sink is None:
            raise ValueError("mha_bwd: dsink requires sink")
        _flash_attn_backward_with_dsink_op(
            dout_kernel,
            q_kernel,
            k_kernel,
            v_kernel,
            out_kernel,
            lse,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q_c,
            seqused_k_c,
            max_seqlen_q,
            max_seqlen_k,
            dq_kernel,
            dk_kernel,
            dv_kernel,
            softmax_scale,
            causal,
            _window_to_npu(window_size_left),
            _window_to_npu(window_size_right),
            softcap,
            deterministic,
            learnable_sink,
            dsink,
        )
    else:
        _flash_attn_backward_op(
            dout_kernel,
            q_kernel,
            k_kernel,
            v_kernel,
            out_kernel,
            lse,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q_c,
            seqused_k_c,
            max_seqlen_q,
            max_seqlen_k,
            dq_kernel,
            dk_kernel,
            dv_kernel,
            softmax_scale,
            causal,
            _window_to_npu(window_size_left),
            _window_to_npu(window_size_right),
            softcap,
            deterministic,
            learnable_sink,
            None,
        )
    if pad_heads:
        dq.copy_(dq_kernel[..., :qk_head_dim])
        dk.copy_(dk_kernel[..., :qk_head_dim])
        dv.copy_(dv_kernel[..., :v_head_dim])

    return dq, dk, dv


def _try_eager_bwd_allocating(
    q,
    k,
    v,
    out,
    dout,
    lse,
    softmax_scale,
    causal,
    softcap,
    window_size_left,
    window_size_right,
    cu_seqlens_q,
    cu_seqlens_k,
    seqused_q,
    seqused_k,
    max_seqlen_q,
    max_seqlen_k,
    deterministic,
):
    if not _HAS_ALLOCATING_BWD or not can_run_eager_backward(
        q, k, v, out, dout, lse, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k
    ):
        return None

    qk_head_dim, v_head_dim = q.shape[-1], v.shape[-1]
    qk_bucket, v_bucket = _backward_head_dims(qk_head_dim, v_head_dim)
    if (qk_bucket, v_bucket) == (192, 128) and deterministic and cu_seqlens_q is None:
        raise ValueError("flash_attn_npu_v4 950 MLA backward with deterministic=True requires TND")
    pad_heads = (qk_bucket, v_bucket) != (qk_head_dim, v_head_dim)
    if pad_heads:
        if softmax_scale is None:
            softmax_scale = qk_head_dim ** (-0.5)
        q_kernel, k_kernel = [
            torch.nn.functional.pad(x, (0, qk_bucket - qk_head_dim))
            if qk_bucket != qk_head_dim
            else x
            for x in (q, k)
        ]
        v_kernel, out_kernel, dout_kernel = [
            torch.nn.functional.pad(x, (0, v_bucket - v_head_dim)) if v_bucket != v_head_dim else x
            for x in (v, out, dout)
        ]
    else:
        q_kernel, k_kernel, v_kernel, out_kernel, dout_kernel = q, k, v, out, dout

    if cu_seqlens_q is not None:
        layout = _LAYOUT_TND
    else:
        layout = _detect_layout(q_kernel, k_kernel, v_kernel, None, cu_seqlens_k)[0]
    dout_kernel, q_kernel, k_kernel, v_kernel, out_kernel = [
        x.contiguous() if x.stride(-1) != 1 else x
        for x in (dout_kernel, q_kernel, k_kernel, v_kernel, out_kernel)
    ]
    lse = lse.contiguous()
    grads = flash_attn_npu_4_950._bwd_allocating(
        dout_kernel,
        q_kernel,
        k_kernel,
        v_kernel,
        out_kernel,
        lse,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        _window_to_npu(window_size_left),
        _window_to_npu(window_size_right),
        softcap,
        deterministic,
        layout,
        _upload_slot(),
    )
    if grads is None:
        return None
    dq, dk, dv = grads
    if pad_heads:
        dq = dq[..., :qk_head_dim].contiguous()
        dk = dk[..., :qk_head_dim].contiguous()
        dv = dv[..., :v_head_dim].contiguous()
    return dq, dk, dv


_flash_attn_bwd = _flash_attn_backward


class FlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        qv=None,
        gather_kv_indices=None,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        learnable_sink=None,
        softcap=0.0,
        num_splits=0,
        pack_gqa=None,
        deterministic=False,
        score_mod=None,
        score_mod_bwd=None,
        mask_mod=None,
        aux_tensors=None,
        aux_scalars=None,
        block_sparse_tensors=None,
        block_sparse_tensors_bwd=None,
        return_lse=False,
        q_descale=None,
        k_descale=None,
        v_descale=None,
    ):
        assert k.stride(-1) == 1, "k must have contiguous last dimension"
        assert v.stride(-1) == 1, "v must have contiguous last dimension"

        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)

        # The fixed-length interface leaves scheduler metadata unset so the C++
        # host tiler selects the schedule. Building metadata on every forward
        # (as the Ascend910 dense path does) costs an extra AI CPU launch, so
        # metadata stays opt-in through the varlen interface.
        batch_size = q.shape[0]
        seqlen_k = k.shape[1]

        layout, q, k, v, out_transposed = _detect_layout(q, k, v, None, None)

        seqused_k = torch.full(
            (batch_size,),
            seqlen_k,
            dtype=torch.int32,
            device=q.device,
        )

        out, softmax_lse = _flash_attn_forward(
            q,
            k,
            v,
            qv,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            seqused_k,
            gather_kv_indices,
            None,
            softmax_scale,
            causal,
            _window_to_npu(window_size[0]),
            _window_to_npu(window_size[1]),
            learnable_sink,
            softcap,
            num_splits,
            pack_gqa,
            True,
            None,  # scheduler_metadata: host tiling instead of a metadata launch
            layout,
            q_descale,
            k_descale,
            v_descale,
        )

        ctx.save_for_backward(q, k, v, out, softmax_lse, learnable_sink)
        ctx.layout = layout
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.return_lse = return_lse
        ctx.pack_gqa = pack_gqa
        ctx.qv = qv
        ctx.gather_kv_indices = gather_kv_indices
        ctx.score_mod = score_mod
        ctx.score_mod_bwd = score_mod_bwd
        ctx.mask_mod = mask_mod
        ctx.block_sparse_tensors = block_sparse_tensors
        ctx.aux_tensors = aux_tensors
        ctx.aux_scalars = aux_scalars
        ctx.dense_eager = (
            layout == _LAYOUT_BSND
            and _HAS_DENSE_BWD
            and not causal
            and not deterministic
            and not softcap
            and window_size[0] in (-1, None)
            and window_size[1] in (-1, None)
            and not pack_gqa
            and qv is None
            and gather_kv_indices is None
            and learnable_sink is None
            and mask_mod is None
            and score_mod is None
            and score_mod_bwd is None
            and aux_tensors is None
            and aux_scalars is None
            and block_sparse_tensors is None
            and q.shape[-1] == k.shape[-1] == v.shape[-1]
            and (
                (q.shape[-1] in (128, 256) and q.shape[1] >= 256)
                or (q.shape[-1] == 512 and q.shape[1] >= 1024)
            )
            and q.dtype in (torch.float16, torch.bfloat16)
        )
        ctx.dense_ready = False
        ctx.dense_tail = (None,) * (len(ctx.needs_input_grad) - 3) if ctx.dense_eager else ()
        ctx.dense_thread = 0
        ctx.dense_upload = None
        ctx.dense_replay = getattr(flash_attn_npu_4_950, "_bwd_dense_replay", None)
        ctx.set_materialize_grads(False)

        if return_lse:
            return out, softmax_lse
        return out

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, learnable_sink = ctx.saved_tensors
        # Forward stores packed BNSD operands; restore the caller BSND views so
        # backward layout detection and gradient shapes match the inputs.
        if ctx.layout == _LAYOUT_BNSD:
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        dlse = args[0] if ctx.return_lse and len(args) > 0 else None
        if learnable_sink is not None and dlse is not None:
            if not torch.is_tensor(dlse) or float(dlse.detach().abs().sum()) != 0.0:
                raise NotImplementedError(
                    "Ascend950 FA4 backward with learnable_sink does not support LSE gradients"
                )
        if dout is None:
            dout = torch.zeros_like(out)
        if learnable_sink is None:
            grads = try_dense_backward(
                ctx,
                flash_attn_npu_4_950,
                dout,
                q,
                k,
                v,
                out,
                softmax_lse,
                _upload_slot,
                ctx.dense_tail,
            )
            if grads is not None:
                return grads
        win_l, win_r = ctx.window_size
        if win_l is not None and win_l < 0:
            win_l = None
        if win_r is not None and win_r < 0:
            win_r = None

        dsink = (
            torch.empty(
                learnable_sink.shape,
                dtype=learnable_sink.dtype,
                device=learnable_sink.device,
            )
            if learnable_sink is not None and ctx.needs_input_grad[8]
            else None
        )
        dq, dk, dv = _flash_attn_backward(
            q,
            k,
            v,
            out,
            dout,
            softmax_lse,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            softcap=ctx.softcap,
            window_size_left=win_l,
            window_size_right=win_r,
            cu_seqlens_q=None,
            cu_seqlens_k=None,
            seqused_q=None,
            seqused_k=None,
            max_seqlen_q=None,
            max_seqlen_k=None,
            deterministic=ctx.deterministic,
            pack_gqa=bool(ctx.pack_gqa) if ctx.pack_gqa is not None else False,
            score_mod=ctx.score_mod,
            score_mod_bwd=ctx.score_mod_bwd,
            mask_mod=ctx.mask_mod,
            aux_tensors=ctx.aux_tensors,
            aux_scalars=ctx.aux_scalars,
            block_sparse_tensors=ctx.block_sparse_tensors,
            qv=ctx.qv,
            page_table=None,
            gather_kv_indices=ctx.gather_kv_indices,
            learnable_sink=learnable_sink,
            dsink=dsink,
        )
        gradients = (
            dq,
            dk,
            dv,
            None,  # qv
            None,  # gather_kv_indices
            None,  # softmax_scale
            None,  # causal
            None,  # window_size
            dsink,  # learnable_sink
            None,  # softcap
            None,  # num_splits
            None,  # pack_gqa
            None,  # deterministic
            None,  # score_mod
            None,  # score_mod_bwd
            None,  # mask_mod
            None,  # aux_tensors
            None,  # aux_scalars
            None,  # block_sparse_tensors
            None,  # block_sparse_tensors_bwd
            None,  # return_lse
            None,  # q_descale
            None,  # k_descale
            None,  # v_descale
        )
        return gradients[: len(ctx.needs_input_grad)]


class FlashAttnVarlenFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        qv=None,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        min_seqlen_k=None,
        seqused_q=None,
        seqused_k=None,
        gather_kv_indices=None,
        page_table=None,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        learnable_sink=None,
        softcap=0.0,
        num_splits=0,
        pack_gqa=None,
        deterministic=False,
        score_mod=None,
        score_mod_bwd=None,
        mask_mod=None,
        block_sparse_tensors=None,
        aux_tensors=None,
        aux_scalars=None,
        return_lse=False,
        scheduler_metadata=None,
        disable_scheduler_metadata=False,
        q_descale=None,
        k_descale=None,
        v_descale=None,
    ):
        assert k.stride(-1) == 1, "k must have contiguous last dimension"
        assert v.stride(-1) == 1, "v must have contiguous last dimension"
        # BNSD is not a varlen layout, so this path only picks TND or BSND.
        layout = _LAYOUT_TND if cu_seqlens_q is not None else _LAYOUT_BSND

        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)

        if seqused_k is not None and isinstance(seqused_k, int):
            batch_size = cu_seqlens_q.numel() - 1 if cu_seqlens_q is not None else q.shape[0]
            seqused_k = torch.full((batch_size,), seqused_k, dtype=torch.int32, device=k.device)
        seqused_q = _maybe_contiguous(seqused_q)
        seqused_k = _maybe_contiguous(seqused_k)

        ctx.prefix_copy = None
        ctx.cross_ready = False
        ctx.cross_tail = (None,) * (len(ctx.needs_input_grad) - 3)
        ctx.cross_thread = 0
        ctx.cross_upload = None
        ctx.cross_cq = None
        ctx.cross_ck = None
        ctx.cross_replay = getattr(flash_attn_npu_4_950, "_bwd_cross_replay", None)
        if (
            hasattr(flash_attn_npu_4_950, "_fag_fits_core_budget")
            and hasattr(flash_attn_npu_4_950, "_bwd_cross")
            and page_table is None
            and not pack_gqa
            and qv is None
            and gather_kv_indices is None
            and learnable_sink is None
            and mask_mod is None
            and score_mod is None
            and score_mod_bwd is None
            and aux_tensors is None
            and aux_scalars is None
            and block_sparse_tensors is None
        ):
            ctx.prefix_copy = prepare_prefix(
                flash_attn_npu_4_950,
                ctx,
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                seqused_q,
                seqused_k,
                max_seqlen_q,
                max_seqlen_k,
                causal,
                window_size,
                softcap,
                deterministic,
            )

        build_scheduler_metadata = (
            scheduler_metadata is None
            and not disable_scheduler_metadata
            and (seqused_k is not None or cu_seqlens_k is not None)
        )
        # The forward launch normalizes the SWA window against max_seqlen_k. A
        # declared bound can be looser than the actual lengths (paged KV: the
        # page capacity), so when the caller does not pin it, use the actual
        # max KV length for both the metadata and the forward launch. Otherwise
        # a finite window that covers the real lengths but not the capacity
        # fails to collapse and produces the wrong mask.
        fwd_max_seqlen_k = max_seqlen_k
        if build_scheduler_metadata and max_seqlen_k is None:
            kv_seqlens = seqused_k
            if kv_seqlens is None:
                kv_seqlens = cu_seqlens_k[1:] - cu_seqlens_k[:-1]
            fwd_max_seqlen_k = int(kv_seqlens.max().item())

        out, softmax_lse = _flash_attn_forward(
            q,
            k,
            v,
            qv,
            None,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            fwd_max_seqlen_k,
            min_seqlen_k,
            seqused_q,
            seqused_k,
            gather_kv_indices,
            page_table,
            softmax_scale,
            causal,
            _window_to_npu(window_size[0]),
            _window_to_npu(window_size[1]),
            learnable_sink,
            softcap,
            num_splits,
            pack_gqa,
            True,
            scheduler_metadata,
            layout,
            q_descale,
            k_descale,
            v_descale,
            build_scheduler_metadata,
        )

        ctx.save_for_backward(
            q,
            k,
            v,
            out,
            softmax_lse,
            cu_seqlens_q,
            cu_seqlens_k,
            _full_contiguous(seqused_q),
            _full_contiguous(seqused_k),
            learnable_sink,
        )
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.return_lse = return_lse
        ctx.pack_gqa = pack_gqa
        ctx.qv = qv
        ctx.page_table = page_table
        ctx.gather_kv_indices = gather_kv_indices
        ctx.score_mod = score_mod
        ctx.score_mod_bwd = score_mod_bwd
        ctx.mask_mod = mask_mod
        ctx.block_sparse_tensors = block_sparse_tensors
        ctx.aux_tensors = aux_tensors
        ctx.aux_scalars = aux_scalars
        ctx.set_materialize_grads(False)

        return (out, softmax_lse) if return_lse else out

    @staticmethod
    def backward(ctx, dout, *args):
        (
            q,
            k,
            v,
            out,
            softmax_lse,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            learnable_sink,
        ) = ctx.saved_tensors
        dlse = args[0] if ctx.return_lse and len(args) > 0 else None
        if learnable_sink is not None and dlse is not None:
            if not torch.is_tensor(dlse) or float(dlse.detach().abs().sum()) != 0.0:
                raise NotImplementedError(
                    "Ascend950 FA4 varlen backward with learnable_sink does not support LSE gradients"
                )
        if dout is None:
            dout = torch.zeros_like(out)
        # Unpack saved_tensors first to retain autograd's in-place mutation checks.
        if ctx.prefix_copy is not None and learnable_sink is None:
            cq = ctx.cross_cq if ctx.cross_ready else None
            ck = ctx.cross_ck if ctx.cross_ready else None
            grads = try_cross_backward(
                ctx,
                flash_attn_npu_4_950,
                dout,
                q,
                k,
                v,
                out,
                softmax_lse,
                cq,
                ck,
                ctx.cross_upload if ctx.cross_ready else _upload_slot(),
                ctx.cross_tail,
                True,
            )
            if grads is not None:
                return grads
        win_l, win_r = ctx.window_size
        if win_l is not None and win_l < 0:
            win_l = None
        if win_r is not None and win_r < 0:
            win_r = None

        dsink = (
            torch.empty(
                learnable_sink.shape,
                dtype=learnable_sink.dtype,
                device=learnable_sink.device,
            )
            if learnable_sink is not None and ctx.needs_input_grad[16]
            else None
        )
        dq, dk, dv = _flash_attn_backward(
            q,
            k,
            v,
            out,
            dout,
            softmax_lse,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            softcap=ctx.softcap,
            window_size_left=win_l,
            window_size_right=win_r,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            max_seqlen_q=ctx.max_seqlen_q,
            max_seqlen_k=ctx.max_seqlen_k,
            deterministic=ctx.deterministic,
            pack_gqa=bool(ctx.pack_gqa) if ctx.pack_gqa is not None else False,
            score_mod=ctx.score_mod,
            score_mod_bwd=ctx.score_mod_bwd,
            mask_mod=ctx.mask_mod,
            aux_tensors=ctx.aux_tensors,
            aux_scalars=ctx.aux_scalars,
            block_sparse_tensors=ctx.block_sparse_tensors,
            qv=ctx.qv,
            page_table=ctx.page_table,
            gather_kv_indices=ctx.gather_kv_indices,
            learnable_sink=learnable_sink,
            dsink=dsink,
        )
        gradients = (
            dq,
            dk,
            dv,
            None,  # qv
            None,  # cu_seqlens_q
            None,  # cu_seqlens_k
            None,  # max_seqlen_q
            None,  # max_seqlen_k
            None,  # min_seqlen_k
            None,  # seqused_q
            None,  # seqused_k
            None,  # gather_kv_indices
            None,  # page_table
            None,  # softmax_scale
            None,  # causal
            None,  # window_size
            dsink,  # learnable_sink
            None,  # softcap
            None,  # num_splits
            None,  # pack_gqa
            None,  # deterministic
            None,  # score_mod
            None,  # score_mod_bwd
            None,  # mask_mod
            None,  # block_sparse_tensors
            None,  # aux_tensors
            None,  # aux_scalars
            None,  # return_lse
            None,  # scheduler_metadata
            None,  # disable_scheduler_metadata
            None,  # q_descale
            None,  # k_descale
            None,  # v_descale
        )
        return gradients[: len(ctx.needs_input_grad)]


class TensorwiseScales(NamedTuple):
    """Native AscendC FP32 descales of shape (batch, KV heads) for E4M3FN Q/K/V.

    A missing member means scale 1. Forward inference only, head_dim=128; rejects
    Flex score/mask callbacks, sparse metadata or auxiliary inputs.
    """

    q: Optional[torch.Tensor] = None
    k: Optional[torch.Tensor] = None
    v: Optional[torch.Tensor] = None


class BlockScales(NamedTuple):
    """MXFP8 E8M0 group32 scales in Ascend BSND/TND packing.

    q/k: E4M3FN Q/K, scaled in 32-channel blocks.
    v: E4M3FN V, scaled in 32-key blocks; required on Ascend 950.
    All scales use uint8 or float8_e8m0fnu; CUDA interleave_sf is unsupported.
    Forward inference only, head_dim=128; output BF16, optional LSE FP32.
    See catlass_dsl/README.md for scale shapes and encoding.
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor | None = None


def _require_tensorwise_scales(q, k, v, scales, cu_seqlens_q=None):
    _catlass_utils.require_fp8_inputs(q, k, v)
    if q.dim() == 3:
        if cu_seqlens_q is None:
            raise ValueError("packed tensorwise Q requires cu_seqlens_q")
        batch = cu_seqlens_q.numel() - 1
    else:
        batch = q.shape[0]
    for scale in scales:
        if scale is None:
            continue
        if not isinstance(scale, torch.Tensor):
            raise TypeError("TensorwiseScales members must be tensors or None")
        if scale.dtype != torch.float32 or scale.device != q.device:
            raise ValueError("TensorwiseScales must be FP32 on the query device")
        if scale.shape != (batch, k.shape[-2]):
            raise ValueError("TensorwiseScales must have shape [batch, num_kv_heads]")
        if scale.requires_grad:
            raise NotImplementedError("Ascend950 V4 FP8 supports inference forward only")


def flash_attn_func(
    q,
    k,
    v,
    qv=None,
    gather_kv_indices=None,
    softmax_scale=None,
    causal: bool = False,
    window_size=(-1, -1),
    learnable_sink=None,
    softcap=0.0,
    num_splits=0,
    pack_gqa=None,
    deterministic: bool = False,
    score_mod=None,
    score_mod_bwd=None,
    mask_mod=None,
    aux_tensors=None,
    aux_scalars=None,
    block_sparse_tensors=None,
    block_sparse_tensors_bwd=None,
    return_lse: bool = False,
    gather_bwd_recompute_p: bool = False,
    gather_bwd_token_chunk: Optional[int] = None,
    config: None = None,
    scales: TensorwiseScales | BlockScales | None = None,
):
    """Attention with optional learnable_sink and FP8 dequantization scales.

    ``learnable_sink`` is an optional 1D ``(num_heads,)`` float32/bfloat16/float16
    per-head logit added to the softmax denominator (supported in forward and
    backward for FP16/BF16 QKV).
    TensorwiseScales uses native AscendC FP32 descales and rejects Flex features.
    BlockScales uses MXFP8 group32 DSL attention. None keeps existing dispatch.
    ``config`` is reserved; only ``None`` is supported.
    ``gather_bwd_recompute_p`` / ``gather_bwd_token_chunk`` are not supported on NPU.
    """
    if gather_bwd_recompute_p or gather_bwd_token_chunk is not None:
        raise NotImplementedError("Ascend 950 FA4 does not support gather_bwd_* options")
    if config is not None:
        raise NotImplementedError("Ascend 950 FA4 supports only config=None; tuning is reserved")
    if scales is not None and not isinstance(scales, TensorwiseScales):
        _catlass_utils.require_fp8_inputs(q, k, v)
        _catlass_utils.require_mxfp8_scales(scales)
    if isinstance(scales, BlockScales) or _catlass_utils.has_flex(
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        block_sparse_tensors=block_sparse_tensors,
        block_sparse_tensors_bwd=block_sparse_tensors_bwd,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
    ):
        if isinstance(scales, TensorwiseScales):
            raise NotImplementedError("FA4 Flex attention does not support TensorwiseScales")
        return _catlass_utils.attention(
            q,
            k,
            v,
            varlen=False,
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
            scales=scales,
        )
    if isinstance(scales, TensorwiseScales):
        _require_tensorwise_scales(q, k, v, scales)
    # Empty aux containers are equivalent to omitted auxiliary inputs.
    aux_tensors = aux_scalars = None
    if q.dtype == torch.float8_e4m3fn:
        if qv is not None:
            raise NotImplementedError("Ascend950 V4 FP8 supports q/k/v inputs only")
        if any(t is not None and t.requires_grad for t in (q, k, v)):
            raise NotImplementedError("Ascend950 V4 FP8 supports inference forward only")
    return FlashAttnFunc.apply(
        q,
        k,
        v,
        qv,
        gather_kv_indices,
        softmax_scale,
        causal,
        window_size,
        learnable_sink,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        score_mod,
        score_mod_bwd,
        mask_mod,
        aux_tensors,
        aux_scalars,
        block_sparse_tensors,
        block_sparse_tensors_bwd,
        return_lse,
        *((scales.q, scales.k, scales.v) if isinstance(scales, TensorwiseScales) else ()),
    )


@_torch_custom_op_wrapper(
    "flash_attn_npu_4_950::_flash_attn_combine",
    mutates_args=("out",),
    device_types="npu",
)
def _flash_attn_combine_op(
    out_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    out: torch.Tensor,
    out_dtype: Optional[torch.dtype],
    cu_seqlens: Optional[torch.Tensor],
    seqused: Optional[torch.Tensor],
    virtual_batch_idx: Optional[torch.Tensor],
    return_lse: bool,
) -> torch.Tensor:
    result = flash_attn_npu_4_950.fwd_combine(
        out_partial,
        lse_partial,
        out,
        out_dtype,
        cu_seqlens,
        seqused,
        virtual_batch_idx,
        return_lse,
    )
    return result[1] if return_lse else torch.empty(0, dtype=torch.float32, device=result[0].device)


@_torch_register_fake_wrapper("flash_attn_npu_4_950::_flash_attn_combine")
def _flash_attn_combine_fake(
    out_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    out: torch.Tensor,
    out_dtype: Optional[torch.dtype],
    cu_seqlens: Optional[torch.Tensor],
    seqused: Optional[torch.Tensor],
    virtual_batch_idx: Optional[torch.Tensor],
    return_lse: bool,
) -> torch.Tensor:
    is_dense = out_partial.dim() == 5
    if not return_lse:
        return torch.empty(0, dtype=torch.float32, device=out.device)
    lse_shape = (
        (out_partial.shape[1], out_partial.shape[2], out_partial.shape[3])
        if is_dense
        else (out_partial.shape[1], out_partial.shape[2])
    )
    return torch.empty(lse_shape, dtype=torch.float32, device=out.device)


def flash_attn_combine(
    out_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    seqused: Optional[torch.Tensor] = None,
    virtual_batch_idx: Optional[torch.Tensor] = None,
    return_lse: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Merge split-KV partial attention outputs (FA4, Ascend 950 backend).

    ``cu_seqlens``/``seqused`` are accepted and validated for API parity but do
    not currently limit the processed rows.
    """
    if out is None:
        output_dtype = out_dtype or out_partial.dtype
        out_shape = (
            out_partial.shape[1:4] + (out_partial.shape[4],)
            if out_partial.dim() == 5
            else out_partial.shape[1:2] + out_partial.shape[2:4]
        )
        out = torch.empty(out_shape, dtype=output_dtype, device=out_partial.device)
    lse = _flash_attn_combine_op(
        out_partial,
        lse_partial,
        out,
        out_dtype,
        cu_seqlens,
        seqused,
        virtual_batch_idx,
        return_lse,
    )
    return out, lse if return_lse else None


@_torch_register_fake_wrapper("flash_attn_npu_4_C::_flash_attn_forward")
def _flash_attn_forward_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    out_: Optional[torch.Tensor] = None,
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
    window_size_left: int = -1,
    window_size_right: int = -1,
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 0,
    pack_gqa: Optional[bool] = None,
    return_lse: bool = False,
    scheduler_metadata: Optional[torch.Tensor] = None,
    layout: int = _LAYOUT_BSND,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    build_scheduler_metadata: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Metadata-only fake for V4 A3 forward returning (out, softmax_lse)."""
    is_varlen_q = cu_seqlens_q is not None
    head_size_v = v.shape[-1]
    out_dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype

    if is_varlen_q:
        total_q = q.shape[0]
        num_heads = q.shape[1]
        out = torch.empty((total_q, num_heads, head_size_v), dtype=out_dtype, device=q.device)
        if return_lse:
            softmax_lse = torch.empty((num_heads, total_q), dtype=torch.float32, device=q.device)
        else:
            softmax_lse = torch.empty((0,), dtype=torch.float32, device=q.device)
    elif layout == _LAYOUT_BNSD:
        batch_size, num_heads, seqlen_q = q.shape[0], q.shape[1], q.shape[2]
        out = torch.empty(
            (batch_size, seqlen_q, num_heads, head_size_v),
            dtype=out_dtype,
            device=q.device,
        )
        if return_lse:
            softmax_lse = torch.empty(
                (batch_size, num_heads, seqlen_q),
                dtype=torch.float32,
                device=q.device,
            )
        else:
            softmax_lse = torch.empty((0,), dtype=torch.float32, device=q.device)
    else:
        batch_size = q.shape[0]
        seqlen_q = q.shape[1]
        num_heads = q.shape[2]
        out = torch.empty(
            (batch_size, seqlen_q, num_heads, head_size_v),
            dtype=out_dtype,
            device=q.device,
        )
        if return_lse:
            softmax_lse = torch.empty(
                (batch_size, num_heads, seqlen_q),
                dtype=torch.float32,
                device=q.device,
            )
        else:
            softmax_lse = torch.empty((0,), dtype=torch.float32, device=q.device)

    return out, softmax_lse


def flash_attn_varlen_func(
    q,
    k,
    v,
    qv=None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    min_seqlen_k: Optional[int] = None,
    seqused_q=None,
    seqused_k=None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale=None,
    causal: bool = False,
    window_size=(-1, -1),
    learnable_sink: Optional[torch.Tensor] = None,
    softcap=0.0,
    num_splits=0,
    pack_gqa=None,
    deterministic: bool = False,
    score_mod=None,
    score_mod_bwd=None,
    mask_mod=None,
    block_sparse_tensors=None,
    aux_tensors=None,
    aux_scalars=None,
    return_lse: bool = False,
    scheduler_metadata: Optional[torch.Tensor] = None,
    disable_scheduler_metadata: bool = False,
    config: None = None,
    scales: TensorwiseScales | BlockScales | None = None,
):
    """Attention with optional learnable_sink and FP8 dequantization scales.

    ``learnable_sink`` is an optional 1D ``(num_heads,)`` float32/bfloat16/float16
    per-head logit added to the softmax denominator (supported in forward and
    backward for FP16/BF16 QKV).
    TensorwiseScales uses native AscendC FP32 descales and rejects Flex features.
    BlockScales uses MXFP8 group32 DSL attention. None keeps existing dispatch.
    ``config`` is reserved; only ``None`` is supported.
    """
    if config is not None:
        raise NotImplementedError("Ascend 950 FA4 supports only config=None; tuning is reserved")
    if scales is not None and not isinstance(scales, TensorwiseScales):
        _catlass_utils.require_fp8_inputs(q, k, v)
        _catlass_utils.require_mxfp8_scales(scales)
    if isinstance(scales, BlockScales) or _catlass_utils.has_flex(
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        block_sparse_tensors=block_sparse_tensors,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
    ):
        if isinstance(scales, TensorwiseScales):
            raise NotImplementedError("FA4 Flex attention does not support TensorwiseScales")
        return _catlass_utils.attention(
            q,
            k,
            v,
            varlen=True,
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
            disable_scheduler_metadata=disable_scheduler_metadata,
            scales=scales,
        )
    if isinstance(scales, TensorwiseScales):
        _require_tensorwise_scales(q, k, v, scales, cu_seqlens_q)
    # Empty aux containers are equivalent to omitted auxiliary inputs.
    aux_tensors = aux_scalars = None
    if q.dtype == torch.float8_e4m3fn:
        if qv is not None:
            raise NotImplementedError("Ascend950 V4 FP8 supports q/k/v inputs only")
        if any(t is not None and t.requires_grad for t in (q, k, v)):
            raise NotImplementedError("Ascend950 V4 FP8 supports inference forward only")
    return FlashAttnVarlenFunc.apply(
        q,
        k,
        v,
        qv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        min_seqlen_k,
        seqused_q,
        seqused_k,
        gather_kv_indices,
        page_table,
        softmax_scale,
        causal,
        window_size,
        learnable_sink,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        score_mod,
        score_mod_bwd,
        mask_mod,
        block_sparse_tensors,
        aux_tensors,
        aux_scalars,
        return_lse,
        scheduler_metadata,
        disable_scheduler_metadata,
        *((scales.q, scales.k, scales.v) if isinstance(scales, TensorwiseScales) else ()),
    )
