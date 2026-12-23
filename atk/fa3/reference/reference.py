# Copyright (c) 2026, Minghua Shen.

"""Independent FP64 Golden and storage-aware online Benchmark for FA2/3/4."""

from __future__ import annotations
import os
import torch

DTYPES = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "fp8": torch.bfloat16,
}


def effective_k_lengths(s):
    if s["api"] == "kvcache" and not s["append"] and s["cache_kind"] == "none":
        # fwd_kvcache's documented-by-code default fills the physical S axis.
        # Paged S is page_size; it is not the page-table row's total capacity.
        return [s["page_size"] if s["paged"] else s["capacity"]] * s["batch"]
    return list(s["k_lengths"])


def _group_mm(a, b, cube=False):
    """[Hq,M,K] @ [Hkv,K,N] without materializing repeated KV heads."""
    h, rows, depth = a.shape
    left = a.reshape(b.size(0), h // b.size(0) * rows, depth)
    if cube:
        # One FP32 rounding per 16 products, including the old accumulator.
        acc = 0.0
        for x, y in zip(left.split(16, -1), b.split(16, -2)):
            acc = (acc + x.double() @ y.double()).float()
    else:
        acc = left @ b
    return acc.reshape(h, rows, b.size(-1))


def _block_sum(x):
    width = x.size(-1)
    if width > 64 and width not in (256, 512):
        return sum(_block_sum(tile) for tile in x.split(64, -1))
    if width & (width - 1):
        x = torch.nn.functional.pad(x, (0, (1 << width.bit_length()) - width))
    while x.size(-1) > 1:
        x = x[..., ::2] + x[..., 1::2]
    return x


def _vector(op, device, *args):
    # Opt-in standalone vector operations for overflow-boundary diagnostics.
    # Never call the fused operator or read its outputs in the reference.
    if device:
        import torch_npu  # noqa: F401

        return op(*(x.to(device) for x in args)).cpu()
    return op(*args)


def _round_weights(x, s):
    if s["dtype"] == "fp8":
        if s.get("block_scales"):
            width = x.size(-1)
            groups = torch.nn.functional.pad(x, (0, -width % 32)).unflatten(-1, (-1, 32))
            peak = groups.abs().amax(-1, keepdim=True)
            exp = (peak.double() / 448).log2().ceil().clamp(-127, 127).int()
            factor = torch.ldexp(torch.ones_like(peak), exp)
            rounded = (groups / factor).to(torch.float8_e4m3fn).float() * factor
            return rounded.flatten(-2)[..., :width]
        return (x * 256).to(torch.float8_e4m3fn).float() / 256
    return x.to(DTYPES[s["dtype"]]).float()


def _online(score, value, s, drop_mask, sink, device):
    width = 128 if s.get("block_scales") or s.get("flex") else 256 if s["dtype"] == "fp8" else 512
    splits = s.get("num_splits", 1)
    if splits <= 1 or score.size(-1) <= width or sink is not None:
        return _online_segment(score, value, s, drop_mask, sink, device, width)

    # Explicit split-KV partitions complete tiles. The internal merge uses
    # exp(partial_lse - merged_lse), independently of the public Combine API.
    blocks = (score.size(-1) + width - 1) // width
    chunk = ((blocks + splits - 1) // splits) * width
    parts = []
    stats = []
    for start in range(0, score.size(-1), chunk):
        span = slice(start, start + chunk)
        mask = drop_mask[..., span] if drop_mask is not None else None
        part, lse = _online_segment(score[..., span], value[:, span], s, mask, None, device, width)
        parts.append(part)
        stats.append(lse.masked_fill(score[..., span].isneginf().all(-1), -torch.inf))
    lses = torch.stack(stats)
    maximum = lses.amax(0)
    empty = maximum.isneginf()
    weights = _vector(torch.exp, device, lses - maximum.masked_fill(empty, 0))
    merged = maximum + _vector(torch.log, device, weights.sum(0))
    weight = _vector(torch.exp, device, lses - merged.masked_fill(empty, 0))
    out = (weight.transpose(1, 2).unsqueeze(-1) * torch.stack(parts)).sum(0)
    return out, merged.masked_fill(empty, _empty_lse(s))


def _online_segment(score, value, s, drop_mask, sink, device, width):
    """Online Softmax. Round only the unnormalized PV operand to storage precision."""
    maximum = total = numerator = None
    freeze = s.get("version") == 4 and sink is None and s["dtype"] != "fp8" and not s.get("flex")
    exact_max = s.get("arch", 910) == 910 and s.get("dim", 0) > 256 and s.get("max_k", 0) > width
    threshold = 4.0 if freeze and not exact_max else 0.0
    for start in range(0, score.size(-1), width):
        span = slice(start, start + width)
        tile = score[..., span]
        current = tile.amax(-1, keepdim=True)
        if maximum is not None:
            current = torch.maximum(maximum, current - threshold)
        empty = current.isneginf()
        weight = _vector(torch.exp, device, tile - current.masked_fill(empty, 0))
        subtotal = _block_sum(weight)
        pv = _round_weights(weight, s)
        if drop_mask is not None:
            pv = pv * drop_mask[..., span]
        partial = _group_mm(pv, value[:, span], cube=True)
        if maximum is None:
            total, numerator = subtotal, partial
        else:
            alpha = _vector(torch.exp, device, (maximum - current).masked_fill(empty, 0))
            total, numerator = total * alpha + subtotal, numerator * alpha + partial
        maximum = current
    if sink is not None:
        updated = torch.maximum(maximum, sink)
        alpha = torch.exp(maximum - updated)
        total = total * alpha + torch.exp(sink - updated)
        numerator, maximum = numerator * alpha, updated
    empty = total == 0
    out = _vector(torch.div, device, numerator, total.masked_fill(empty, 1))
    if drop_mask is not None:
        out *= (1 - torch.tensor(s["dropout_p"], dtype=torch.float32)).reciprocal()
    lse = (_vector(torch.log, device, total) + maximum).masked_fill(empty, _empty_lse(s))
    return out.transpose(0, 1), lse.squeeze(-1)


def _empty_lse(s):
    return -torch.inf if s.get("flex") or s.get("block_scales") else torch.inf


def _attention_parts(q, k, v, s, slopes, drop_mask, low, *, keep=None, sink=None, flex=None):
    nq, h, d = q.shape
    nk = k.size(0)
    work = torch.float32 if low else torch.float64
    q, k, v = [x.to(work).transpose(0, 1) for x in (q, k, v)]
    if sink is not None:
        sink = sink.to(work).reshape(h, 1, 1)
    if nq == 0 or nk == 0:
        p = torch.zeros((h, nq, nk), dtype=work)
        lse = torch.full((h, nq), _empty_lse(s), dtype=work)
        if sink is not None:
            lse = sink[..., 0].expand(h, nq)
        return torch.zeros((nq, h, v.size(-1)), dtype=work), lse, p, p
    scale = torch.tensor(d**-0.5 if s["softmax_scale"] is None else s["softmax_scale"], dtype=work)
    device = (
        os.getenv("FA_ATK_VECTOR_DEVICE", s.get("vector_device"))
        if low and s.get("arch", 910) == 910
        else None
    )
    dot = _group_mm(q, k.transpose(-2, -1), cube=low)
    raw = dot * scale
    cap = s["softcap"]
    if cap and low and s.get("arch", 910) == 910:
        x = _vector(torch.exp, device, (dot * (2 * scale / cap)).clamp_max(17.6))
        score = _vector(torch.div, device, x - 1, x + 1) * cap
    else:
        score = torch.tanh(raw / cap) * cap if cap else raw
    row = torch.arange(nq)[:, None]
    col = torch.arange(nk)[None, :]
    center = row + nk - nq
    if slopes is not None:
        score = score - slopes.to(work)[:, None, None] * (center - col).abs()
    left, right = s["window"]
    if s["causal"]:
        right = 0
    valid = torch.ones((nq, nk), dtype=torch.bool)
    if left is not None and left >= 0:
        valid &= col >= center - left
    if right is not None and right >= 0:
        valid &= col <= center + right
    if flex is not None:
        score, valid = flex(score, valid, row, col)
    masked = score.masked_fill(~valid, -torch.inf)
    if keep is not None:
        # FA3 tree masks use a finite negative sentinel. A completely blocked
        # row averages the live values, unlike an empty bottom-right window.
        masked = masked.masked_fill(~keep, -torch.inf)
        masked = masked.masked_fill(~keep.any(-1, keepdim=True), torch.finfo(torch.float32).min)
    if low:
        out, lse = _online(masked, v, s, drop_mask, sink, device)
        if not s.get("backward") or flex is not None:
            return out, lse, None, raw
        # The backward epilogue recomputes unnormalized logits, subtracts
        # the stored forward LSE, then rounds P only for the dV matmul.
        if cap and s.get("arch", 910) == 910:
            cap32 = torch.tensor(cap, dtype=work)
            x = _vector(torch.exp, device, -2 * (dot * (scale / cap32)).clamp_min(-8.8))
            capped = _vector(torch.div, device, torch.full_like(x, 2 * cap), x + 1) - cap32
            bscore = capped
            if slopes is not None:
                bscore = bscore - slopes.to(work)[:, None, None] * (center - col).abs()
            masked = bscore.masked_fill(~valid, -torch.inf)
            raw = capped
        p = _vector(torch.exp, device, masked - lse[..., None])
        return out, lse, p, raw
    logits = masked if sink is None else torch.cat((masked, sink.expand(h, nq, 1)), dim=-1)
    empty = logits.isneginf().all(-1, keepdim=True)
    safe = logits.masked_fill(empty, 0)
    p = safe.softmax(-1).masked_fill(empty, 0)[..., :nk]
    lse = torch.logsumexp(safe, -1).masked_fill(empty.squeeze(-1), _empty_lse(s))
    pd = p if drop_mask is None else p * drop_mask / (1 - s["dropout_p"])
    out = _group_mm(pd, v).transpose(0, 1)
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
    input_dtype = DTYPES[s["dtype"]]
    qh, kh, vh, dh = [x.to(accum).transpose(0, 1) for x in (q, k, v, dout)]
    prob = p.to(accum)
    dp = _group_mm(dh, vh.transpose(-2, -1), cube=low)
    if drop_mask is None:
        pd = prob
        dp_drop = dp
    else:
        mask = drop_mask.to(accum)
        inv_keep = (1 - torch.tensor(s["dropout_p"], dtype=accum)).reciprocal()
        pd = prob * mask * inv_keep
        dp_drop = dp * mask * inv_keep
    if low:
        pd = pd.to(input_dtype).to(accum)
    dv = (pd.reshape(hk, g, nq, nk).transpose(-2, -1) @ dh.reshape(hk, g, nq, v.size(-1))).sum(1)
    # For a complete key tile the general epilogue reduces FP32 P*dP.
    # MLA and multi-tile rows use dO times the saved, rounded output.
    full_row = nk <= 128 and d == v.size(-1)
    if low and s.get("version") == 2 and s["api"] == "varlen":
        # FA2's optimized TND kernel only reduces complete dropout rows <=16.
        left, right = s["window"]
        local = 0 <= left < s["max_k"] or (not s["causal"] and 0 < right < s["max_q"])
        dropout = s["dropout_p"] > 0
        general = local or (dropout and (s["softcap"] > 0 or s.get("alibi", "none") != "none"))
        general |= (s["causal"] or right == 0) and s["q_lengths"] != s["k_lengths"]
        padded = (d + 63) // 64 * 64
        if not general and (padded == 128 or s["deterministic"] or dropout):
            full_row = dropout and nk <= 16
    if low and full_row:
        delta = _block_sum(dp_drop * prob)
    elif low and out is not None:
        delta = (dh * out.to(input_dtype).to(accum).transpose(0, 1)).sum(-1, keepdim=True)
    else:
        delta = (dp_drop * prob).sum(-1, keepdim=True)
    ds = prob * (dp_drop - delta)
    scale = d**-0.5 if s["softmax_scale"] is None else s["softmax_scale"]
    if s["softcap"]:
        cap = s["softcap"]
        if low and s.get("arch", 910) == 910:
            ds = ds * (cap - raw.square() * (1.0 / cap))
            scale = scale / cap
        else:
            ds = ds * (1 - torch.tanh(raw.to(accum) / cap).square())
    if low:
        ds = ds.masked_fill((prob != 0).sum(-1, keepdim=True) <= 1, 0)
        ds = ds.to(input_dtype).to(accum)
    ds = ds * scale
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
    dtype = DTYPES[spec["dtype"]]
    work = torch.float32 if low_precision else torch.float64
    partial = context["out_partial"].to(work)
    lse = context["lse_partial"].to(work)
    if not low_precision:
        merged = torch.logsumexp(lse, dim=0)
        weight = torch.exp(lse - merged)
        weight = weight.masked_fill(~weight.isfinite(), 0)
        out = (weight.unsqueeze(-1) * partial).sum(0)
    else:
        # The combine kernel sums exp(lse-max) * partial before normalization.
        device = os.getenv("FA_ATK_VECTOR_DEVICE") if spec.get("arch", 910) == 910 else None
        maximum = lse.amax(0)
        weight = _vector(torch.exp, device, lse - maximum)
        weight = weight.masked_fill(~maximum.isfinite(), 0)
        total = weight.sum(0)
        merged = torch.where(
            maximum.isfinite(), maximum + _vector(torch.log, device, total), maximum
        )
        acc = torch.zeros_like(partial[0])
        correction = torch.zeros_like(acc)
        for part, w in zip(partial, weight):
            term = part * w.unsqueeze(-1)
            ordinary = (term.isfinite() & acc.isfinite()).all(-1, keepdim=True)
            delta = term - torch.where(ordinary, correction, 0)
            updated = acc + delta
            correction = torch.where(ordinary, (updated - acc) - delta, 0)
            acc = updated
        out = _vector(torch.div, device, acc - correction, total.clamp_min(1).unsqueeze(-1))
    result = {"out": _store(out, dtype, low_precision)}
    if spec.get("return_lse", True):
        result["lse"] = merged
    return result


def _store(value, dtype, low):
    stored = value.to(dtype)
    if low:
        return stored
    # Preserve the FP64 error baseline wherever the output is representable.
    return torch.where(stored.isinf(), stored.double(), value)


def _decode_fp8(context, b, q, k, v, qi, ki):
    s = context["spec"]
    if not s.get("block_scales"):
        result = []
        for key, x in zip(("q_descale", "k_descale", "v_descale"), (q, k, v)):
            scale = context.get(key)
            if scale is not None:
                heads = scale[b].repeat_interleave(x.size(1) // scale.size(1))
                x = x * heads[None, :, None]
            result.append(x)
        return result

    def decode(scale):
        bits = scale.contiguous().view(torch.uint8)
        if (bits == 255).any():
            raise ValueError("Reserved E8M0 scale")
        return torch.ldexp(torch.ones_like(bits, dtype=torch.float64), bits.int() - 127)

    def channels(x, key, offset):
        scale = context[key]
        scale = scale[offset : offset + len(x)] if scale.ndim == 4 else scale[b, : len(x)]
        return x * decode(scale).flatten(-2).repeat_interleave(32, dim=-1)

    # V groups restart at each KV sequence, even when K and V are TND.
    scale = context["v_descale"]
    start = sum((n + 63) // 64 for n in s["k_lengths"][:b]) if scale.ndim == 4 else 0
    scale = scale if scale.ndim == 4 else scale[b]
    blocks = decode(scale[start : start + (len(v) + 63) // 64])
    values = blocks.permute(0, 3, 1, 2).flatten(0, 1).repeat_interleave(32, dim=0)
    return channels(q, "q_descale", qi), channels(k, "k_descale", ki), v * values[: len(v)]


def _custom_keep(context, offset, nq, nk):
    if "attn_mask" in context:
        return context["attn_mask"][offset : offset + nq, :nk] == 0
    if "attn_mask_packed_keep" in context:
        packed = context["attn_mask_packed_keep"][offset : offset + nq]
        bits = (packed[..., None] >> torch.arange(8, dtype=torch.uint8)) & 1
        return bits.flatten(-2)[:, :nk].bool()
    return None


def _flex(context, batch, qi, ki):
    """Evaluate a torch score/mask pair independently of the native callbacks."""

    def modify(score, visible, row, col):
        h, nq, nk = score.shape
        info = (nq, nk, qi, ki)
        aux = context.get("aux_tensors", ())
        scalars = context.get("aux_scalars", ())
        score_fn = context.get("score_mod_ref")
        mask_fn = context.get("mask_mod_ref")
        if score_fn is None and mask_fn is None and context["spec"].get("flex"):
            # Independent pointwise evaluation also checks that omitted and
            # fully visible blocks from compute_block_sparsity are correct.
            score = score * scalars[0] + aux[0][ki + col]
            visible = (col <= row) & (col >= row - 128)
        elif score_fn is not None or mask_fn is not None:
            scores, masks = [], []
            for head in range(h):
                args = (batch, head, row, col, info, aux, scalars)
                scores.append(score[head] if score_fn is None else score_fn(score[head], *args))
                masks.append(visible if mask_fn is None else mask_fn(*args).expand(nq, nk))
            score, visible = torch.stack(scores), torch.stack(masks)
        if "block_sparse_tensors" in context:
            # Explicit sparse metadata can also be supplied without a mask callback.
            sparse = context["block_sparse_tensors"]
            allowed = torch.zeros_like(score, dtype=torch.bool)
            for kind in ("mask", "full"):
                count = sparse.get(kind + "_block_cnt")
                if count is None:
                    continue
                indices = sparse[kind + "_block_idx"]
                for head in range(h):
                    for r in range((nq + 127) // 128):
                        if count.ndim == 3:
                            key = (batch % count.size(0), head % count.size(1), r)
                            blocks = indices[key][: int(count[key])]
                        else:
                            row_id = int(sparse["cu_total_m_blocks"][batch]) + r
                            start = int(sparse["cu_block_idx_offsets"][batch]) + r * (
                                (nk + 127) // 128
                            )
                            blocks = indices[head, start : start + int(count[head, row_id])]
                        rows = slice(r * 128, (r + 1) * 128)
                        for block in blocks.tolist():
                            cols = slice(block * 128, (block + 1) * 128)
                            allowed[head, rows, cols] = (
                                True
                                if kind == "full"
                                else visible.expand_as(score)[head, rows, cols]
                            )
            visible = allowed
        return score, visible

    return modify


def compute_reference(context, low_precision=False):
    s = context["spec"]
    if s["api"] == "combine":
        return _combine_reference(context, low_precision)
    out_dtype = DTYPES[s["dtype"]]
    if s["dropout_p"] and "drop_mask" not in context:
        raise ValueError("Dropout golden requires the mask returned by the target call")
    k, v = expected_cache(context) if s["api"] == "kvcache" else (context["k"], context["v"])
    leaves = [context["q"].double(), k.double(), v.double()]
    gradients = [torch.zeros_like(x) for x in leaves] if s["backward"] else None
    q_packed = leaves[0].ndim == 3
    kv_packed = k.ndim == 3
    flex = s.get("flex") or any(
        name in context for name in ("score_mod_ref", "mask_mod_ref", "block_sparse_tensors")
    )
    if flex and s["backward"]:
        leaves = [x.requires_grad_() for x in leaves]
    outputs = []
    lses = []
    qi = ki = 0
    for b, (allocated_q, allocated_k) in enumerate(zip(s["q_lengths"], effective_k_lengths(s))):
        nq = allocated_q if s.get("seqused_q") is None else s["seqused_q"][b]
        nk = allocated_k if s.get("seqused_k") is None else s["seqused_k"][b]
        qb = leaves[0][qi : qi + nq] if q_packed else leaves[0][b, :nq]
        if s["paged"]:
            kb, vb = [gather(x, context["block_table"], b, nk, s["page_size"]) for x in leaves[1:]]
        elif kv_packed:
            kb, vb = [x[ki : ki + nk] for x in leaves[1:]]
        else:
            kb, vb = [x[b, :nk] for x in leaves[1:]]
        slopes = context.get("alibi")
        if slopes is not None and slopes.ndim == 2:
            slopes = slopes[b]
        mask = context.get("drop_mask")
        if mask is not None:
            mask = mask[b, :, :nq, :nk]
        if s["dtype"] == "fp8":
            qb, kb, vb = _decode_fp8(context, b, qb, kb, vb, qi, ki)
        if context.get("qv") is not None:
            qv = context["qv"][qi : qi + nq] if q_packed else context["qv"][b, :nq]
            qb, kb = torch.cat((qb, qv.double()), -1), torch.cat((kb, vb), -1)
        opts = dict(sink=context.get("learnable_sink"), keep=_custom_keep(context, qi, nq, nk))
        if flex:
            opts["flex"] = _flex(context, b, qi if q_packed else 0, ki if kv_packed else 0)
        out, lse, p, raw = _attention_parts(qb, kb, vb, s, slopes, mask, low_precision, **opts)
        if nq < allocated_q:
            out = torch.cat((out, out.new_zeros((allocated_q - nq, *out.shape[1:]))))
            lse = torch.cat(
                (lse, lse.new_full((lse.shape[0], allocated_q - nq), float("inf"))), dim=1
            )
        outputs.append(out)
        lses.append(lse)
        if s["backward"] and not flex:
            do = context["dout"][qi : qi + nq] if q_packed else context["dout"][b, :nq]
            dq, dk, dv = _backward(qb, kb, vb, do, p, raw, s, mask, low_precision, out[:nq])
            q_index = slice(qi, qi + nq) if q_packed else (b, slice(nq))
            k_index = slice(ki, ki + nk) if kv_packed else (b, slice(nk))
            gradients[0][q_index] = dq
            gradients[1][k_index] = dk
            gradients[2][k_index] = dv
        qi += allocated_q
        ki += allocated_k
    out = torch.cat(outputs) if q_packed else torch.stack(outputs)
    result = {"out": _store(out, out_dtype, low_precision)}
    if s["return_aux"]:
        result["lse"] = torch.cat(lses, dim=1) if q_packed else torch.stack(lses)
    if gradients is not None and flex:
        # Differentiate the independent PyTorch reference, never the native VJP.
        loss = (out * context["dout"]).sum()
        if "dlse" in context:
            lse = result["lse"]
            loss = loss + (lse.masked_fill(~lse.isfinite(), 0) * context["dlse"]).sum()
        loss = loss + sum(x.sum() * 0 for x in leaves)
        gradients = torch.autograd.grad(loss, leaves)
        result = {name: x.detach() for name, x in result.items()}
    if gradients is not None:
        result.update(
            {n: _store(x, out_dtype, low_precision) for n, x in zip(("dq", "dk", "dv"), gradients)}
        )
    if s["api"] == "kvcache":
        result.update(k_cache=k, v_cache=v)
    return result
