# Copyright (c) 2026, Minghua Shen.

"""Ascend 950 device callbacks. The CPU oracle has no CATLASS dependency."""

from catlass import tla
from flash_attn_npu_4.catlass_dsl import compute_block_sparsity, simt
from flash_attn_npu_4.catlass_dsl.block_sparsity import transpose_block_sparsity


@simt
@tla.jit
def _mask(batch, head, q, k, info, aux, scalars):
    return (k <= q) & (k >= q - 128)


@simt
@tla.jit
def _score(score, batch, head, q, k, info, aux, scalars):
    return score * scalars[0] + aux[0][info[3] + k]


@simt
@tla.jit
def _backward(grad, score, batch, head, q, k, info, aux, scalars):
    return grad * scalars[0]


def options(context, q, k, cuq=None, cuk=None):
    spec = context["spec"]
    opts = dict(
        score_mod=_score,
        mask_mod=_mask,
        aux_tensors=[x.to(q.device) for x in context["aux_tensors"]],
        aux_scalars=tuple(context["aux_scalars"]),
    )
    if spec["backward"]:
        opts["score_mod_bwd"] = _backward
    if spec.get("sparse"):
        sq, sk = q.size(-3), k.size(-3)
        b, h = spec["batch"], spec["heads"]
        packed = dict(cu_seqlens_q=cuq, cu_seqlens_k=cuk)
        blocks = compute_block_sparsity(128, 128, b, h, sq, sk, _mask, None, q.device, **packed)
        opts["block_sparse_tensors"] = blocks
        if spec["backward"] and spec["api"] == "fixed":
            opts["block_sparse_tensors_bwd"] = transpose_block_sparsity(
                blocks, batch_size=b, num_heads=h, seqlen_q=sq, seqlen_k=sk
            )
    return opts
