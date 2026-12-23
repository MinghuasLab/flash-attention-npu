# Copyright (c) 2026, Minghua Shen.

"""Input generation and device adapters common to the three ATK runners."""

import torch


def _dtype(name):
    return {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
        "fp8": torch.float8_e4m3fn,
    }[name]


def prepare_inputs(s, shapes):
    rng = torch.Generator().manual_seed(s["seed"])

    def tensor(shape):
        dist = s.get("distribution", "normal")
        if dist == "zeros":
            x = torch.zeros(shape)
        elif dist in ("uniform1", "uniform5"):
            x = (torch.rand(shape, generator=rng) * 2 - 1) * int(dist[-1])
        else:
            x = torch.randn(shape, generator=rng) * (0.1 if dist == "normal01" else 1.0)
        return x.to(_dtype(s["dtype"]))

    if s["api"] == "combine":
        pshape, lshape = shapes(s)
        dtype = _dtype(s.get("partial_dtype", "fp32"))
        partial = torch.randn(pshape, generator=rng).to(dtype)
        lse = torch.randn(lshape, generator=rng)
        if s.get("empty_split_row"):
            lse.flatten(1)[:, 0] = -torch.inf
        return dict(spec=s, out_partial=partial, lse_partial=lse)

    q, k, v = [tensor(shape) for shape in shapes(s)]
    context = dict(spec=s, q=q, k=k, v=v, alibi=None, block_table=None)
    b, h, hk = s["batch"], s["heads"], s["kv_heads"]
    if s.get("alibi", "none") != "none":
        shape = (h,) if s["alibi"] == "head" else (b, h)
        context["alibi"] = torch.rand(shape, generator=rng)
    if s.get("qv"):
        context["qv"] = tensor((*q.shape[:-1], v.size(-1)))
    if s.get("learnable_sink"):
        context["learnable_sink"] = torch.randn(h, generator=rng).bfloat16()
    if s["paged"]:
        count = b * s["pages_per_batch"]
        idx = torch.randperm(count, generator=rng) if s["shuffled"] else torch.arange(count)
        context["block_table"] = idx.int().reshape(b, s["pages_per_batch"])
    if s["append"]:
        for name, x in (("k_new", k), ("v_new", v)):
            context[name] = tensor((b, s["new_length"], hk, x.size(-1)))
    if s.get("backward"):
        context["dout"] = torch.randn((*q.shape[:-1], v.size(-1)), generator=rng).to(q.dtype)
    if s.get("flex"):
        context["aux_tensors"] = [torch.linspace(-0.1, 0.1, k.size(-3))]
        context["aux_scalars"] = (0.5,)
        if s.get("dlse"):
            shape = (h, q.size(0)) if q.ndim == 3 else (b, h, q.size(1))
            context["dlse"] = torch.randn(shape, generator=rng)
    if s.get("custom_mask"):
        blocked = torch.rand(sum(s["q_lengths"]), s["max_k"], generator=rng) < 0.3
        if s["custom_mask"] == "packed":
            keep = torch.nn.functional.pad(~blocked, (0, -s["max_k"] % 8))
            bits = keep.unflatten(-1, (-1, 8)) << torch.arange(8)
            context["attn_mask_packed_keep"] = bits.sum(-1).byte()
        else:
            context["attn_mask"] = blocked.to(torch.int8)
    if s["dtype"] == "fp8":
        for name, x in (("q", q), ("k", k), ("v", v)):
            if s.get("block_scales"):
                if name == "v":
                    lengths = s["k_lengths"]
                    prefix = (
                        (sum((n + 63) // 64 for n in lengths),)
                        if k.ndim == 3
                        else (b, (k.size(1) + 63) // 64)
                    )
                    shape = (*prefix, hk, x.size(-1), 2)
                else:
                    shape = (*x.shape[:-1], x.size(-1) // 64, 2)
                context[name + "_descale"] = torch.randint(
                    126, 129, shape, generator=rng, dtype=torch.uint8
                )
            elif name not in s.get("omit_descales", []):
                context[name + "_descale"] = torch.rand(b, hk, generator=rng) + 0.5
    return context


def npu(x):
    if x is None:
        return None
    return x.to("npu") if torch.is_tensor(x) else torch.tensor(x, dtype=torch.int32, device="npu")


def operand(x, spec):
    if spec["layout"] == "BNSD":
        # contiguous() can preserve BSND strides on singleton axes. Materialize
        # canonical BNSD strides before exposing the logical BSND view.
        result = x.transpose(1, 2).to("npu", memory_format=torch.contiguous_format).transpose(1, 2)
    elif spec.get("page_layout") == "BNBD" and x.ndim == 4:
        result = x.transpose(1, 2).contiguous().to("npu").transpose(1, 2)
    elif spec.get("strided"):
        result = torch.stack([x, x], dim=-2).to("npu")[..., 0, :]
    else:
        result = npu(x)
    return result.requires_grad_(spec.get("backward", False))


def execute_combine(context, op, version):
    s = context["spec"]
    partial = npu(context["out_partial"])
    dtype = _dtype(s["dtype"])
    kwargs = dict(out_dtype=dtype)
    if s.get("preallocate"):
        kwargs["out"] = torch.empty(partial.shape[1:], dtype=dtype, device="npu")
    if version == 4:
        kwargs.update(
            return_lse=s.get("return_lse", True),
            virtual_batch_idx=npu(s.get("virtual_batch_idx")),
            cu_seqlens=npu(s.get("cu_seqlens")),
            seqused=npu(s.get("seqused")),
        )
    out, lse = op(partial, npu(context["lse_partial"]), **kwargs)
    if "out" in kwargs and out.data_ptr() != kwargs["out"].data_ptr():
        raise RuntimeError("Combine did not write the supplied output buffer")
    result = {"out": out.detach().cpu()}
    if lse is not None:
        result["lse"] = lse.detach().cpu()
    return result


def gradients(context, out, q, k, v, lse=None):
    outputs, upstream = [out], [npu(context["dout"])]
    if "dlse" in context:
        outputs.append(lse)
        upstream.append(npu(context["dlse"]))
    grads = torch.autograd.grad(outputs, (q, k, v), upstream)
    return {name: x.detach().cpu() for name, x in zip(("dq", "dk", "dv"), grads)}
