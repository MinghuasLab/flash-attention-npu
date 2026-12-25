# Copyright (c) 2026, Minghua Shen.
"""Forward-owned packed sequence metadata for Ascend 950 FA3/FA4 backward."""

import torch
from torch.utils import _python_dispatch


def _can_snapshot(q):
    # Do not capture a one-time host value in a replayable graph.
    capturing = getattr(torch.npu, "is_current_stream_capturing", None)
    return (
        capturing is not None
        and q.device.index == torch.npu.current_device()
        and not capturing()
        and not getattr(_python_dispatch, "is_in_torch_dispatch_mode", lambda: True)()
        and torch.overrides._get_current_function_mode() is None
        and not torch._C._are_functorch_transforms_active()
        and not torch._C._dispatch_tls_is_dispatch_key_included(torch._C.DispatchKey.Functionalize)
    )


def can_run_cross_backward(q, k, v, out, dout, lse, cq, ck):
    """Check the tensors actually unpacked by autograd, including saved-tensor hooks."""
    return (
        type(q) is torch.Tensor
        and type(k) is torch.Tensor
        and type(v) is torch.Tensor
        and type(out) is torch.Tensor
        and type(dout) is torch.Tensor
        and type(lse) is torch.Tensor
        and type(cq) is torch.Tensor
        and type(ck) is torch.Tensor
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch.jit.is_tracing()
        and not torch.jit.is_scripting()
        and _can_snapshot(q)
    )


class _PrefixCopy:
    def __init__(self, cu_q, cu_k):
        # Both copies precede the forward kernel on its stream. Retain only
        # private host storage, never a device pointer or a cross-call cache.
        host = torch.empty((2, cu_q.numel()), dtype=torch.int32, device="cpu", pin_memory=True)
        self.q, self.k = host.unbind()
        self.q.copy_(cu_q, non_blocking=True)
        self.k.copy_(cu_k, non_blocking=True)
        self.ready = torch.npu.Event()
        self.ready.record()

    def lengths(self):
        # A retained graph may run backward repeatedly or from different threads.
        ready = self.ready
        if ready is not None:
            ready.synchronize()
            self.ready = None
        return self.q, self.k


def prepare_prefix(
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
    """Keep sequence metadata private to a single cross-attention graph."""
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
        or (cu_q.numel() - 1) * k.shape[1] * ((max_k + 127) // 128) > 16
        or not _can_snapshot(q)
    ):
        return None
    # V3 can retain the prefix from its first native backward read. This
    # avoids a second pair of copies and an event on every training forward.
    # V4 overlaps the copies with forward and waits only for that event.
    return upload_factory() if upload_factory is not None else _PrefixCopy(cu_q, cu_k)
