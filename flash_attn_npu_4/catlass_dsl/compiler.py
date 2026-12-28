# Copyright (c) 2026, Minghua Shen.

"""Stateless launch adapters for compilers that own the attention backward graph."""

from __future__ import annotations

import torch

from .interface import _backward, _canonical_input, _forward, _prepare_config


def _fixed_inputs(q, k, v, *, backward, **options):
    if any(not isinstance(t, torch.Tensor) or t.ndim != 4 for t in (q, k, v)):
        raise ValueError("compiler attention requires rank-4 BSND or BNSD q/k/v tensors")
    q, k, v = (_canonical_input(t) for t in (q, k, v))
    config = _prepare_config(
        q, k, v, causal=False, window_size=(None, None), softcap=0.0, training=backward, **options
    )
    return q, k, v, config


def _checked_tensor(tensor, name, shape, dtype, device):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if tensor.shape != shape or tensor.dtype != dtype or tensor.device != device:
        raise ValueError(
            f"{name} must have shape {tuple(shape)}, dtype {dtype} and device {device}"
        )
    return _canonical_input(tensor)


@torch.no_grad()
def flash_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    layout: str = "BSND",
    softmax_scale: float | None = None,
    score_mod=None,
    mask_mod=None,
    aux_tensors=None,
    aux_scalars=None,
    block_sparse_tensors=None,
    return_lse: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Launch fixed-length attention without creating an autograd context.

    Q/K/V are FP16 or BF16 with D=128, in BSND or BNSD layout. The output
    matches Q. The second result is FP32 natural-log LSE in [B, Hq, Sq]
    order, or None when return_lse=False. Keep the inputs, captures, sparse
    metadata and both results for flash_attn_backward. Callers own ordering
    between streams. Both launches use the current stream on Q's device.
    """
    q, k, v, config = _fixed_inputs(
        q,
        k,
        v,
        backward=False,
        layout=layout,
        softmax_scale=softmax_scale,
        score_mod=score_mod,
        score_mod_bwd=None,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        block_sparse_tensors=block_sparse_tensors,
        block_sparse_tensors_bwd=None,
        return_lse=return_lse,
    )
    out, lse = _forward(q, k, v, config)
    return out, lse if return_lse else None


@torch.no_grad()
def flash_attn_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor | None = None,
    *,
    dlse: torch.Tensor | None = None,
    layout: str = "BSND",
    softmax_scale: float | None = None,
    score_mod=None,
    score_mod_bwd=None,
    mask_mod=None,
    aux_tensors=None,
    aux_scalars=None,
    block_sparse_tensors=None,
    block_sparse_tensors_bwd=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return dQ/dK/dV for a saved flash_attn_forward call, without autograd.

    Supply the same inputs, layout, scale, callbacks and captures. A custom
    score_mod requires its explicit score_mod_bwd. Missing output or LSE
    tangents are zero. dO matches O and dLSE matches the FP32 natural-log
    LSE. The forward sparse lists suffice unless separate backward lists
    are supplied. Inputs may be strided or have an unaligned storage offset.
    """
    q, k, v, config = _fixed_inputs(
        q,
        k,
        v,
        backward=True,
        layout=layout,
        softmax_scale=softmax_scale,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        block_sparse_tensors=block_sparse_tensors,
        block_sparse_tensors_bwd=block_sparse_tensors_bwd,
        return_lse=True,
    )
    lse_shape = (config["B"], config["H"], config["Sq"])
    out = _checked_tensor(out, "out", q.shape, q.dtype, q.device)
    lse = _checked_tensor(lse, "lse", lse_shape, torch.float32, q.device)
    if dout is not None:
        dout = _checked_tensor(dout, "dout", q.shape, q.dtype, q.device)
    if dlse is not None:
        dlse = _checked_tensor(dlse, "dlse", lse_shape, torch.float32, q.device)
    return _backward(q, k, v, out, lse, config, dout, dlse)
