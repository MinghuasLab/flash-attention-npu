# Copyright (c) 2026, Minghua Shen.
"""Shared Ascend 950 FA3/FA4 backward helpers.

This is a top-level module, not a new operator package. FA3 and FA4 both import
it for eager native-backward gates, packed sequence-prefix snapshots, and
autograd replay. Cases that fail the gates fall back to the existing custom-op
path.
"""

import threading

import torch
from torch.utils import _python_dispatch


def _plain_eager(t):
    capturing = getattr(torch.npu, "is_current_stream_capturing", None)
    return (
        capturing is not None
        and t.device.index == torch.npu.current_device()
        and not capturing()
        and not getattr(_python_dispatch, "is_in_torch_dispatch_mode", lambda: True)()
        and torch.overrides._get_current_function_mode() is None
        and not torch._C._are_functorch_transforms_active()
        and not torch._C._dispatch_tls_is_dispatch_key_included(torch._C.DispatchKey.Functionalize)
    )


def can_run_eager_backward(*tensors):
    required = [t for t in tensors if t is not None]
    return (
        required
        and all(type(t) is torch.Tensor for t in required)
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch.jit.is_tracing()
        and not torch.jit.is_scripting()
        and _plain_eager(required[0])
    )


def _eager_gate(dout):
    return (
        type(dout) is torch.Tensor
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and _plain_eager(dout)
    )


def _autograd_gate(dout, ready=False):
    del ready
    return _eager_gate(dout)


def _replay_gate(dout):
    return _eager_gate(dout)


class _PrefixCopy:
    def __init__(self, cu_q, cu_k):
        host = torch.empty((2, cu_q.numel()), dtype=torch.int32, device="cpu", pin_memory=True)
        self.q, self.k = host.unbind()
        self.q.copy_(cu_q, non_blocking=True)
        self.k.copy_(cu_k, non_blocking=True)
        self.ready = torch.npu.Event()
        self.ready.record()

    def lengths(self):
        ready = self.ready
        if ready is not None:
            ready.synchronize()
            self.ready = None
        return self.q, self.k


def prepare_prefix(
    backend,
    ctx,
    q,
    k,
    v,
    cu_q,
    cu_k,
    used_q,
    used_k,
    max_q,
    max_k,
    causal,
    window,
    softcap,
    deterministic,
    upload_factory=None,
):
    if (
        torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or torch.jit.is_scripting()
        or not any(ctx.needs_input_grad[:3])
        or causal
        or deterministic
        or softcap
        or window is None
        or tuple(window) != (-1, -1)
        or used_q is not None
        or used_k is not None
        or not isinstance(max_q, int)
        or not isinstance(max_k, int)
        or max_k <= 0
        or max_q < max(1024, 2 * max_k)
        or not all(type(t) is torch.Tensor for t in (q, k, v, cu_q, cu_k))
        or q.device.type != "npu"
        or q.dtype not in (torch.float16, torch.bfloat16)
        or not (q.ndim == k.ndim == v.ndim == 3)
        or not (q.shape[-1] == k.shape[-1] == v.shape[-1] in (128, 256, 512))
        or cu_q.ndim != 1
        or cu_q.numel() not in (2, 3)
        or cu_k.shape != cu_q.shape
        or not (cu_q.dtype == cu_k.dtype == torch.int32)
        or not (cu_q.device == cu_k.device == q.device)
        or not cu_q.is_contiguous()
        or not cu_k.is_contiguous()
        or not _plain_eager(q)
        or not backend._fag_fits_core_budget(cu_q.numel() - 1, k.shape[1], k.shape[0], True)
    ):
        return None
    return upload_factory() if upload_factory is not None else _PrefixCopy(cu_q, cu_k)


def try_dense_backward(ctx, backend, dout, q, k, v, out, lse, slot, tail):
    if not getattr(ctx, "dense_eager", False):
        return None
    ready = getattr(ctx, "dense_ready", False)
    replay = getattr(ctx, "dense_replay", None)
    if (
        ready
        and replay is not None
        and ctx.dense_thread == threading.get_ident()
        and _replay_gate(dout)
    ):
        grads = replay(dout, q, k, v, out, lse, ctx.softmax_scale, ctx.dense_upload)
        if grads is not None:
            return grads + tail
    if not _autograd_gate(dout, ready):
        return None
    upload = slot()
    grads = backend._bwd_dense(dout, q, k, v, out, lse, ctx.softmax_scale, upload)
    if grads is None:
        return None
    ctx.dense_ready, ctx.dense_upload, ctx.dense_thread = True, upload, threading.get_ident()
    return grads + tail


def try_cross_backward(
    ctx, backend, dout, q, k, v, out, lse, cq, ck, upload, tail, check_thread=False
):
    if ctx.prefix_copy is None or getattr(ctx, "sm_margin", 0) != 0:
        return None
    ready = getattr(ctx, "cross_ready", False)
    replay = getattr(ctx, "cross_replay", None) or getattr(backend, "_bwd_cross_replay", None)
    ctx.cross_replay = replay
    thread_ok = not check_thread or ctx.cross_thread == threading.get_ident()
    if ready and replay is not None and thread_ok and _replay_gate(dout):
        prefix_q = getattr(ctx, "cross_cq", None)
        prefix_k = getattr(ctx, "cross_ck", None)
        if prefix_q is not None and prefix_k is not None:
            grads = replay(
                dout,
                q,
                k,
                v,
                out,
                lse,
                prefix_q,
                prefix_k,
                ctx.max_seqlen_q,
                ctx.max_seqlen_k,
                ctx.softmax_scale,
                upload,
            )
            if grads is not None:
                return grads + tail
    if not _autograd_gate(dout, ready):
        return None
    if cq is None or ck is None:
        cq, ck = ctx.prefix_copy.lengths()
        ctx.cross_cq, ctx.cross_ck = cq, ck
    grads = backend._bwd_cross(
        dout,
        q,
        k,
        v,
        out,
        lse,
        cq,
        ck,
        ctx.max_seqlen_q,
        ctx.max_seqlen_k,
        ctx.softmax_scale,
        upload,
    )
    if grads is None:
        return None
    ctx.cross_ready = True
    if getattr(ctx, "cross_cq", None) is None or getattr(ctx, "cross_ck", None) is None:
        ctx.cross_cq = cq.detach().to(device="cpu", dtype=torch.int32).contiguous()
        ctx.cross_ck = ck.detach().to(device="cpu", dtype=torch.int32).contiguous()
    if check_thread:
        ctx.cross_upload, ctx.cross_thread = upload, threading.get_ident()
    return grads + tail
