# Copyright (c) 2026, Minghua Shen.

"""Contract-based CPU golden; analytic backward with FP32 low-model matmuls.

The manual backward follows the structure of the supplied fa_small_op_golden:
dP=dO@V.T, softmax Jacobian, dQ/dK, and grouped dK/dV reduction. The ideal
reference stays FP64; the low model rounds P/dS to input dtype but accumulates
matrix products and GQA reductions in FP32. No operator code is imported.
"""

from __future__ import annotations
import torch


def effective_k_lengths(s):
    if s["api"] == "kvcache" and not s["append"] and s["cache_kind"] == "none":
        # fwd_kvcache's documented-by-code default fills the physical S axis.
        # Paged S is page_size; it is not the page-table row's total capacity.
        return [s["page_size"] if s["paged"] else s["capacity"]] * s["batch"]
    return list(s["k_lengths"])


def _attention_parts(q, k, v, s, slopes, drop_mask, low):
    nq, h, d = q.shape
    nk, hk, _ = k.shape
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[s["dtype"]] if low else torch.float64
    q, k, v = [x.to(dtype).transpose(0, 1) for x in (q, k, v)]
    if nq == 0 or nk == 0:
        z = (q.sum() + k.sum() + v.sum()) * 0
        out = torch.zeros((nq, h, d), dtype=dtype) + z
        p = torch.zeros((h, nq, nk), dtype=dtype)
        return out, torch.full((h, nq), float("inf"), dtype=torch.float32), p, p
    scale = torch.tensor(d**-0.5 if s["softmax_scale"] is None else s["softmax_scale"], dtype=dtype)
    group = h // hk
    qr = q.reshape(hk, group, nq, d)
    kr = k.unsqueeze(1).transpose(-2, -1)
    raw = (qr @ (kr * scale) if low else (qr * scale) @ kr).reshape(h, nq, nk)
    score = torch.tanh(raw / s["softcap"]) * s["softcap"] if s["softcap"] else raw
    row = torch.arange(nq)[:, None]
    col = torch.arange(nk)[None, :]
    if slopes is not None:
        distance = (row + nk - nq - col).abs().to(dtype)
        score = score - slopes.to(dtype)[:, None, None] * distance[None]
    # Match the 910 backend's NormalizeAttentionWindow using the declared bound,
    # not each sequence's effective length (seqused can be shorter).
    bound = s.get("capacity", nk) if s.get("api") == "kvcache" else s.get("max_k", nk)
    left, right = s["window"]
    if bound > 0:
        left = -1 if left >= bound else left
        right = -1 if right >= bound else right
    if s["causal"]:
        right = 0
    if (left >= 0 or right >= 0) and not (left < 0 and right == 0):
        left = bound if left < 0 else left
        right = bound if right < 0 else right
    center = row + nk - nq
    valid = torch.ones((nq, nk), dtype=torch.bool)
    if left >= 0:
        valid &= col >= center - left
    if right >= 0:
        valid &= col <= center + right
    empty = ~valid.any(-1)
    masked = score.masked_fill(~valid[None], float("-inf"))
    safe = masked.masked_fill(empty[None, :, None], 0)
    p = safe.softmax(-1).masked_fill(empty[None, :, None], 0).to(dtype)
    lse = (
        torch.logsumexp(safe if not low else safe.float(), -1)
        .float()
        .masked_fill(empty[None], float("inf"))
    )
    pd = p if drop_mask is None else p * drop_mask.to(dtype) / (1 - s["dropout_p"])
    out = (pd.reshape(hk, group, nq, nk) @ v.unsqueeze(1)).reshape(h, nq, d).transpose(0, 1)
    return out, lse, p, raw


def attention(q, k, v, spec, slopes=None, drop_mask=None, low_precision=False):
    return _attention_parts(q, k, v, spec, slopes, drop_mask, low_precision)[:2]


def _backward(q, k, v, dout, p, raw, s, drop_mask, low, out=None):
    nq, h, d = q.shape
    nk, hk, _ = k.shape
    g = h // hk
    if not nq or not nk:
        return tuple(torch.zeros_like(x) for x in (q, k, v))
    accum = torch.float32 if low else torch.float64
    input_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[s["dtype"]]
    qh, kh, vh, dh = [x.to(accum).transpose(0, 1) for x in (q, k, v, dout)]
    prob = p.to(input_dtype).to(accum) if low else p.to(accum)
    dp = (dh.reshape(hk, g, nq, d) @ vh.unsqueeze(1).transpose(-2, -1)).reshape(h, nq, nk)
    if drop_mask is None:
        pd = prob
        dp_drop = dp
    else:
        mask = drop_mask.to(accum)
        pd = prob * mask / (1 - s["dropout_p"])
        if low:
            pd = pd.to(input_dtype).to(accum)
        dp_drop = dp * mask / (1 - s["dropout_p"])
    dv = (pd.reshape(hk, g, nq, nk).transpose(-2, -1) @ dh.reshape(hk, g, nq, d)).sum(1)
    # The kernel rescale term reads the quantized saved output, not exact P·dP.
    if low and out is not None:
        delta = (dh * out.to(input_dtype).to(accum).transpose(0, 1)).sum(-1, keepdim=True)
    else:
        delta = (dp_drop * prob).sum(-1, keepdim=True)
    ds = prob * (dp_drop - delta)
    if s["softcap"]:
        ds = ds * (1 - torch.tanh(raw.to(accum) / s["softcap"]).square())
    scale = d**-0.5 if s["softmax_scale"] is None else s["softmax_scale"]
    ds = ds * scale
    if low:
        ds = ds.to(input_dtype).to(accum)
    ds = ds.reshape(hk, g, nq, nk)
    dq = (ds @ kh.unsqueeze(1)).reshape(h, nq, d)
    dk = (ds.transpose(-2, -1) @ qh.reshape(hk, g, nq, d)).sum(1)
    return tuple(x.transpose(0, 1) for x in (dq, dk, dv))


def gather(cache, table, batch, length, page_size):
    if length == 0:
        return cache.new_empty((0, cache.shape[-2], cache.shape[-1]))
    blocks = (length + page_size - 1) // page_size
    return cache[table[batch, :blocks].long()].reshape(-1, *cache.shape[-2:])[:length]


def expected_cache(context):
    s = context["spec"]
    k, v = (context[name].clone() for name in ("k", "v"))
    if s["append"]:
        for b, old in enumerate(s["old_lengths"]):
            for cache, new in ((k, context["k_new"]), (v, context["v_new"])):
                if s["paged"]:
                    for t in range(s["new_length"]):
                        page, offset = divmod(old + t, s["page_size"])
                        cache[context["block_table"][b, page], offset] = new[b, t]
                else:
                    cache[b, old : old + s["new_length"]] = new[b]
    return k, v


def _combine_reference(context, low_precision):
    spec = context["spec"]
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[spec["dtype"]]
    work = torch.float32 if low_precision else torch.float64
    partial = context["out_partial"].to(work)
    lse = context["lse_partial"].to(work)
    merged = torch.logsumexp(lse, dim=0)
    weight = torch.exp(lse - merged.unsqueeze(0))
    while weight.ndim < partial.ndim:
        weight = weight.unsqueeze(-1)
    out = (weight * partial).sum(dim=0)
    return {"out": out.to(dtype), "lse": merged.float()}


def compute_reference(context, low_precision=False):
    s = context["spec"]
    if s["api"] == "combine":
        return _combine_reference(context, low_precision)
    if s["api"] == "scheduler":
        result = compute_reference(
            dict(context, spec=dict(s, api="kvcache", metadata=True)), low_precision
        )
        result["metadata_ok"] = torch.tensor(1.0)
        return result
    out_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[s["dtype"]]
    if s["dropout_p"] and "drop_mask" not in context:
        raise ValueError("Dropout golden requires the mask returned by the target call")
    k, v = expected_cache(context) if s["api"] == "kvcache" else (context["k"], context["v"])
    leaves = [context["q"].double(), k.double(), v.double()]
    gradients = [torch.zeros_like(x) for x in leaves] if s["backward"] else None
    outputs = []
    lses = []
    qi = ki = 0
    for b, (allocated_q, allocated_k) in enumerate(zip(s["q_lengths"], effective_k_lengths(s))):
        nq = allocated_q if s.get("seqused_q") is None else s["seqused_q"][b]
        nk = allocated_k if s.get("seqused_k") is None else s["seqused_k"][b]
        if s["api"] == "varlen":
            qb = leaves[0][qi : qi + nq]
            if s["paged"]:
                kb, vb = [
                    gather(x, context["block_table"], b, nk, s["page_size"]) for x in leaves[1:]
                ]
            else:
                kb, vb = [x[ki : ki + nk] for x in leaves[1:]]
        else:
            qb = leaves[0][b]
            if s["paged"]:
                kb, vb = [
                    gather(x, context["block_table"], b, nk, s["page_size"]) for x in leaves[1:]
                ]
            else:
                kb, vb = [x[b, :nk] for x in leaves[1:]]
        slopes = context["alibi"]
        if slopes is not None and slopes.ndim == 2:
            slopes = slopes[b]
        mask = context.get("drop_mask")
        if mask is not None:
            mask = mask[b, :, :nq, :nk]
        out, lse, p, raw = _attention_parts(qb, kb, vb, s, slopes, mask, low_precision)
        if s["api"] == "varlen" and nq < allocated_q:
            out = torch.cat((out, out.new_zeros((allocated_q - nq, *out.shape[1:]))))
            lse = torch.cat(
                (lse, lse.new_full((lse.shape[0], allocated_q - nq), float("inf"))), dim=1
            )
        outputs.append(out)
        lses.append(lse)
        if s["backward"]:
            # The kernel rescale reads the fp32-accumulated forward output after its
            # storage-dtype round; model that from the exact output, not the
            # low-arithmetic recomputation.
            if low_precision:
                out_delta, _, p, raw = _attention_parts(qb, kb, vb, s, slopes, mask, False)
            else:
                out_delta = out
            do = context["dout"][qi : qi + nq] if s["api"] == "varlen" else context["dout"][b]
            dq, dk, dv = _backward(qb, kb, vb, do, p, raw, s, mask, low_precision, out_delta[:nq])
            if s["api"] == "varlen":
                gradients[0][qi : qi + nq] = dq
                gradients[1][ki : ki + nk] = dk
                gradients[2][ki : ki + nk] = dv
            else:
                gradients[0][b] = dq
                gradients[1][b, :nk] = dk
                gradients[2][b, :nk] = dv
        qi += allocated_q
        ki += allocated_k
    out = torch.cat(outputs) if s["api"] == "varlen" else torch.stack(outputs)
    result = {"out": out.to(out_dtype)}
    if s["return_aux"]:
        result["lse"] = torch.cat(lses, dim=1) if s["api"] == "varlen" else torch.stack(lses)
    if gradients is not None:
        result.update({n: x.to(out_dtype) for n, x in zip(("dq", "dk", "dv"), gradients)})
    if s["api"] == "kvcache":
        result.update(k_cache=k, v_cache=v)
    return result


def dual_metrics(actual, ref, low, *, softcap=0.0, exact=False, backward=False):
    """Dual-reference tolerance; backward alone uses a 5e-5 absolute floor."""
    if actual.shape != ref.shape or low.shape != ref.shape:
        return dict(
            passed=False, reason=f"shape mismatch: {actual.shape}, {ref.shape}, {low.shape}"
        )
    if any(torch.isnan(x).any() for x in (actual, ref, low)):
        return dict(passed=False, reason="NaN in actual/reference")
    inf = torch.isinf(ref)
    if not torch.equal(torch.isinf(actual), inf) or not torch.equal(torch.isinf(low), inf):
        return dict(passed=False, reason="infinity positions differ")
    if inf.any() and (
        not torch.equal(actual[inf], ref[inf]) or not torch.equal(low[inf], ref[inf])
    ):
        return dict(passed=False, reason="infinity signs differ")
    if exact:
        return dict(
            passed=torch.equal(actual, ref),
            exact=True,
            reason=None if torch.equal(actual, ref) else "cache contents differ",
        )
    finite = ~inf
    if not finite.any():
        return dict(passed=True, max_error=0.0, tolerance=0.0)
    actual, ref, low = actual[finite], ref[finite], low[finite]
    diff = (actual.float() - ref.float()).abs()
    error = diff.max().item()
    low_error = (low.float() - ref.float()).abs().max().item()
    ulp = (ref + 0.3 - 0.3 - ref).abs().max().item()
    tolerance = max((3.0 if softcap else 2.0) * low_error + 2.0 * ulp, 5e-5 if backward else 1e-5)
    # Per-element floor of one representable step of the stored output dtype:
    # the cast of an exact midpoint may legitimately pick either neighbour.
    if ref.dtype in (torch.float16, torch.bfloat16):
        mantissa = 10 if ref.dtype == torch.float16 else 7
        _, exponent = torch.frexp(ref.abs().float())
        step = torch.exp2(exponent.float() - (1 + mantissa))
        passed = bool((diff <= torch.maximum(torch.full_like(diff, tolerance), step)).all().item())
    else:
        passed = error <= tolerance
    return dict(
        passed=passed,
        max_error=error,
        tolerance=tolerance,
        low_reference_error=low_error,
        worst_finite_index=int(diff.argmax()),
    )
