# Copyright (c) 2026, Minghua Shen.

"""Prepared TLA launches with fresh Tensor bindings on a warm cache.

Compiled functions use dynamic tensor descriptors. Only host scalars and static
specialization choices are reused. Tensor descriptors are rebound on every launch.
Cross-stream records protect allocations after asynchronous launches without
delaying reuse of buffers allocated on the launch stream.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache, wraps
from typing import NamedTuple

import torch

from .cache_utils import get_jit_cache

compile_cache = get_jit_cache("attention")


def _on_tensor_device(fn):
    @wraps(fn)
    def guarded(first, *args, **kwargs):
        with torch.npu.device(first.device):
            return fn(first, *args, **kwargs)

    return guarded


def _tla():
    from .utils import get_tla

    return get_tla()


def _extent(t):
    return max(1, 1 + sum((n - 1) * step for n, step in zip(t.shape, t.stride())))


class _TensorBinding:
    """CATLASS launch-provider protocol for flat and row-major GM descriptors.

    The compiler-produced ABI chooses pointer versus memref fields. It needs
    only these providers at launch, not another frontend/DLPack tensor. Keep
    the source alive through submission; record_stream covers device use.
    """

    __slots__ = ("source", "address", "rows", "columns", "row_stride")

    def __init__(self, source, shape):
        self.source = source
        self.address = source.data_ptr()  # Includes the Torch storage offset.
        self.rows = shape[0]
        self.columns = shape[1] if len(shape) == 2 else 1
        self.row_stride = self.columns

    def __c_pointers__(self):
        return (self.address,)

    def build_memref_launch_fields(self):
        # CATLASS schema-v4 canonical fields: allocated/aligned ptr, offset,
        # four physical sizes, four strides, and two logical origin sizes.
        return (
            self.address,
            self.address,
            0,
            self.rows,
            self.columns,
            1,
            1,
            self.row_stride,
            1,
            1,
            1,
            self.rows,
            self.columns,
        )


@lru_cache(maxsize=1)
def _prepared_tensor_binding():
    from .utils import catlass_version

    release, _ = catlass_version()
    return release in ((2, 2), (2, 3))


def _tensor(t, shape=None, *, logical=False, fp8=False):
    """Bind current geometry; dtype/FP8 interpretation belongs to the compiled ABI."""
    t = _buffer(t)
    pointer = logical or shape == "pointer"
    shape = (1,) if pointer else shape or (t.numel(),)
    if _prepared_tensor_binding():
        return _TensorBinding(t, shape)
    # Older CATLASS releases expose a different descriptor-provider protocol.
    # Let that backend construct its native binding; compilation still uses
    # the same dynamic layouts and the process-local specialization cache.
    tla = _tla()
    raw = t.detach()
    if fp8:
        raw = raw.view(torch.uint8)
    elif t.dtype == torch.uint32:
        raw = raw.view(torch.int32)
    tensor = tla.from_dlpack(raw, origin_shape=shape, layout_tag=tla.arch.RowMajor)
    return tensor if pointer else tensor.mark_layout_dynamic()


@lru_cache(maxsize=64)
def _sentinel(device, dtype=torch.int32):
    # Never read or written: shared storage for absent/empty ABI arguments.
    return torch.empty((1,), dtype=dtype, device=device)


def _buffer(t):
    """Provide a positive-size ABI sentinel for a logically empty tensor."""
    return _sentinel(t.device, t.dtype) if t.numel() == 0 else t


def _sample(value, shape=None, *, logical=False):
    if isinstance(value, torch.Tensor):
        from catlass.tla.runtime import make_fake_tensor

        tla = _tla()
        dtype = {
            torch.bool: tla.Bool,
            torch.int32: tla.Int32,
            torch.int64: tla.Int64,
            torch.uint32: tla.Int32,
            torch.uint8: tla.UInt8,
            torch.float16: tla.Float16,
            torch.bfloat16: tla.BFloat16,
            torch.float32: tla.Float32,
            torch.float8_e4m3fn: tla.Float8E4M3FN,
        }[value.dtype]
        # SIMT captures one pointer, not a dynamic memref descriptor. Aux
        # handles are linear pointer ABIs; logical bounds and strides are
        # explicit scalars. Their nominal extent never determines addressing.
        pointer = logical or shape == "pointer"
        shape = (1,) if pointer else shape or (max(1, value.numel()),)
        stride = (shape[1], 1) if len(shape) == 2 else (1,)
        sample = make_fake_tensor(
            dtype,
            shape,
            stride,
            origin_shape=shape,
            coord=(0,) * len(shape),
            layout_tag=tla.arch.RowMajor,
        )
        return sample if pointer else sample.mark_layout_dynamic()
    if isinstance(value, tuple):
        items = tuple(_sample(item, logical=logical) for item in value)
        return type(value)(*items) if hasattr(type(value), "_fields") else items
    return value


def _aux_specs(tensors):
    # Shapes and nonzero strides are runtime values. The descriptor retains
    # rank, unsigned interpretation and the offset arithmetic width.
    return tuple(
        (
            (None,) * t.ndim,
            tuple(0 if s == 0 else 1 if s == 1 else None for s in t.stride()),
            t.dtype == torch.uint32,
            _extent(t) < 2**31 and all(0 <= n < 2**31 for n in (*t.shape, *t.stride())),
        )
        for t in tensors
    )


def _aux_key(tensors):
    return tuple((str(t.dtype), spec) for t, spec in zip(tensors, _aux_specs(tensors)))


def _aux(tensors, scalars):
    if not tensors and not scalars:
        return (), ()
    tla = _tla()
    ts = tuple(_buffer(t) for t in tensors)
    ss = tuple(
        tla.Bool(s) if type(s) is bool else tla.Int32(s) if type(s) is int else tla.Float32(s)
        for s in scalars
    )
    # Internal metadata follows user scalars; bound callbacks strip it before
    # calling user code. No public callback signature changes.
    for tensor, spec in zip(tensors, _aux_specs(tensors)):
        integer = tla.Int32 if spec[3] else tla.Int64
        ss += tuple(integer(x) for x in (*tensor.shape, *tensor.stride()))
    return ts, ss


def _index_shapes(sparse, first=10, second=12):
    if sparse is None:
        return {first: (1, 1), second: (1, 1)}
    return {
        first: (max(1, sparse.mask_block_cnt.numel()), max(1, sparse.mask_block_idx.shape[-1])),
        second: (max(1, sparse.full_block_cnt.numel()), max(1, sparse.full_block_idx.shape[-1])),
    }


def _compile_kernel(kernel, args, tensor_shapes=None):
    tla = _tla()
    shapes = tensor_shapes or {}
    samples = tuple(
        _sample(arg, shapes.get(i), logical=i in (6, 15) and isinstance(arg, tuple))
        for i, arg in enumerate(args)
    )
    return tla.compile(kernel, *samples, options="--npu-arch 3510")


def _compile(key, kernel, args, tensor_shapes=None):
    return compile_cache.get_or_compile(key, lambda: _compile_kernel(kernel, args, tensor_shapes))


def _same_stream_eraser():
    """Use the native allocator's allocation-stream check, never guess ownership."""
    import torch_npu

    # A custom allocator need not implement the native eraseStream guard.
    # Leave graph capture's allocator bookkeeping unchanged as well.
    if torch.npu.get_allocator_backend() != "native" or torch.npu.is_current_stream_capturing():
        return None
    return getattr(torch_npu, "erase_stream", None)


def _launch(executor, runtime, *, block_num, device, tensor_shapes=None, fp8=False):
    # Current-stream ordering remains the caller's dependency contract. In
    # addition, record every allocation used by this external launch so a
    # tensor created on a different stream cannot be recycled too early.
    # Local runtime references remain live until launch submission completes;
    # record_stream protects their storage after this function returns.
    stream = torch.npu.current_stream(device)
    erase_stream = _same_stream_eraser() if device.type == "npu" else None
    seen = set()
    shapes = tensor_shapes or {}
    bindings = {}

    def bind(value, shape=None, *, logical=False, quantized=False):
        if isinstance(value, torch.Tensor):
            if id(value) not in seen:
                seen.add(id(value))
                value.record_stream(stream)
                if erase_stream is not None:
                    # Older torch_npu versions also record the allocation
                    # stream, preventing normal same-stream buffer reuse.
                    # Native eraseStream refuses to erase when the allocation
                    # stream differs from the current stream. Since `stream`
                    # is current, only a redundant self-record is removed;
                    # side-stream uses remain protected. Runtime owners stay
                    # live until submission, then FIFO ordering makes reuse
                    # on this stream safe without a device synchronization.
                    erase_stream(value, stream)
            key = (id(value), shape, logical, quantized)
            if key not in bindings:
                bindings[key] = _tensor(value, shape, logical=logical, fp8=quantized)
            return bindings[key]
        if isinstance(value, tuple):
            return tuple(bind(item, logical=logical) for item in value)
        return value

    try:
        bound = tuple(
            bind(
                arg,
                shapes.get(i),
                logical=(i == 14 if fp8 else i in (6, 15)) and isinstance(arg, tuple),
                quantized=fp8 and i < 3,
            )
            for i, arg in enumerate(runtime)
        )
        executor(*bound, block_num=block_num, stream=stream)
    finally:
        bindings.clear()


@lru_cache(maxsize=32)
def _cores(device, mixed=True):
    props = torch.npu.get_device_properties(device)
    if "950" not in props.name:
        raise RuntimeError(f"only Ascend 950 / architecture 3510 is supported, got {props.name}")
    return int(props.cube_core_num if mixed else props.vector_core_num)


@_on_tensor_device
def launch_mask(
    pc,
    pi,
    fc,
    fi,
    cu_q,
    cu_k,
    program,
    aux_tensors,
    aux_scalars,
    B,
    H,
    Sq,
    Sk,
    *,
    use_fast_sampling=False,
):
    if program.simt is None:
        from .mods import UnsupportedModError

        raise UnsupportedModError(
            "device sparse metadata construction requires a SIMT implementation; use @simd(simt=...)"
        )
    from .kernels.mask import mask_kernel

    tla = _tla()
    varlen = (cu_q is not None, cu_k is not None)
    dummy = _sentinel(pc.device)
    rows, cols = pc.numel(), pi.shape[-1]
    ts, ss = _aux(aux_tensors, aux_scalars)
    runtime = (
        _buffer(pc),
        _buffer(pi),
        _buffer(fc),
        _buffer(fi),
        _buffer(cu_q if varlen[0] else dummy),
        _buffer(cu_k if varlen[1] else dummy),
        ts,
        ss,
        tla.Int32(B),
        tla.Int32(H),
        tla.Int32(Sq),
        tla.Int32(Sk),
        tla.Int32(cols),
        tla.Int32(fi.shape[-1]),
    )
    from .auxiliary import bind_aux

    specs = _aux_specs(aux_tensors)
    mod = bind_aux(program.simt, "mask", specs)
    executor = _compile(
        (
            "mask",
            pc.device,
            "3510",
            program.key,
            varlen,
            use_fast_sampling,
            _aux_key(aux_tensors),
            tuple(type(x).__name__ for x in aux_scalars),
        ),
        mask_kernel,
        (*runtime, varlen, mod, use_fast_sampling),
        {i: "pointer" for i in range(4)},
    )
    _launch(
        executor,
        runtime,
        block_num=min(rows, _cores(pc.device, mixed=False)),
        device=pc.device,
        tensor_shapes={i: "pointer" for i in range(4)},
    )


def _kv_group_executor(executor, heads, group):
    """Bind the shared tensors once and vary only the first KV head per launch."""

    def run(*bound, **kwargs):
        # The first launch already has offset zero. Keep the stream and
        # descriptors live for the whole group loop, as in a single launch.
        executor(*bound, **kwargs)
        prefix, workspace, dlse = bound[:-2], bound[-2], bound[-1]
        dk, dv, size, _, width = workspace
        int32 = _tla().Int32
        for start in range(group, heads, group):
            executor(*prefix, (dk, dv, size, int32(start), width), dlse, **kwargs)

    return run


@dataclass(frozen=True)
class _AttentionPlan:
    """Per-invocation launch geometry referencing a cached compiled function.

    These plans are never cached. Dimensions, scratch storage and arguments
    belong to one launch; concurrent streams share only the compiled code.
    """

    executor: object
    integers: tuple
    total_tokens: object
    workspace_size: object
    kv_group: int
    scale_type: object
    dummy: torch.Tensor
    backward: bool
    block_num: int

    def arguments(self, q, k, v, out, lse, config, sparse, dout, dq, dk_acc, dv_acc, dk, dv, dlse):
        dummy = self.dummy
        pc, pi, fc, fi = (
            (dummy, dummy, dummy, dummy)
            if sparse is None
            else (
                sparse.mask_block_cnt,
                sparse.mask_block_idx,
                sparse.full_block_cnt,
                sparse.full_block_idx,
            )
        )
        tensors = (
            q,
            k,
            v,
            out,
            lse,
            dout if self.backward else q,
            dq if self.backward else q,
            dk_acc if self.backward else k,
            dv_acc if self.backward else v,
            pc,
            pi,
            fc,
            fi,
            config["cu_q"] if config["cu_q"] is not None else dummy,
            config["cu_k"] if config["cu_k"] is not None else dummy,
        )
        aux, scalars = _aux(config["aux_tensors"], config["aux_scalars"])
        args = (
            *(_buffer(t) for t in tensors),
            aux,
            scalars,
            *self.integers,
            self.scale_type(config["scale"]),
            self.total_tokens,
        )
        if self.backward:
            workspace = (
                (_buffer(dk), _buffer(dv), self.workspace_size)
                if self.workspace_size is not None
                else ()
            )
            if self.kv_group:
                tla = _tla()
                workspace += (tla.Int32(0), tla.Int32(self.kv_group))
            args += (workspace, () if dlse is None else (_buffer(dlse),))
        return args

    def __call__(self, q, k, v, out, lse, config, sparse, dout, dq, dk_acc, dv_acc, dk, dv, dlse):
        args = self.arguments(
            q, k, v, out, lse, config, sparse, dout, dq, dk_acc, dv_acc, dk, dv, dlse
        )
        _launch(
            self.executor,
            args,
            block_num=self.block_num,
            device=q.device,
            tensor_shapes=_index_shapes(sparse),
        )


@_on_tensor_device
def launch_attention(
    q,
    k,
    v,
    out,
    lse,
    config,
    *,
    dout=None,
    dq=None,
    dk_acc=None,
    dv_acc=None,
    dk=None,
    dv=None,
    dlse=None,
):
    if config.get("mxfp8_scales") is not None:
        if any(t is not None for t in (dout, dq, dk_acc, dv_acc, dk, dv, dlse)):
            raise NotImplementedError("MXFP8 supports inference forward only")
        return launch_mxfp8(q, k, v, out, lse, config)
    if q.numel() == 0 and dout is None:
        return
    backward = dout is not None
    sparse = (config.get("block_sparse_tensors_bwd") if backward else None) or config[
        "block_sparse_tensors"
    ]
    plan = _make_attention_plan(
        q,
        k,
        v,
        out,
        lse,
        config,
        dout=dout,
        dq=dq,
        dk_acc=dk_acc,
        dv_acc=dv_acc,
        dk=dk,
        dv=dv,
        dlse=dlse,
    )
    plan(q, k, v, out, lse, config, sparse, dout, dq, dk_acc, dv_acc, dk, dv, dlse)


@lru_cache(maxsize=256)
def _attention_specialization(
    score_mod,
    mask_mod,
    score_mod_bwd,
    specs,
    varlen,
    sequence_major,
    dense,
    backward,
    uniform_layout,
    mha,
    aligned,
    can_stabilize,
):
    """Only code-generation choices. Never retain a launch tensor or executor."""
    from .builtin import identity, identity_bwd, all_visible, pipeline_adapter
    from .mods import builtin_info, callback_mode

    program = score_mod or identity
    mask_program = mask_mod or all_visible
    dense_mask = dense and mask_program is not all_visible
    backward_program = score_mod_bwd or identity_bwd
    # Never classify user code as identity, even if its forward is equivalent.
    identity_score = score_mod is None or (program is identity and backward_program is identity_bwd)
    stabilize = can_stabilize and identity_score
    mode = callback_mode(*(program, mask_program, backward_program)[: 3 if backward else 2])
    indexed = mode == "simt"
    from .auxiliary import bind_aux

    grad = bind_aux(getattr(backward_program, mode), "score_bwd", specs)
    # The SIMD fast path supports fixed layouts and uniform packed MHA.
    pipeline_layout = not any(varlen) or (uniform_layout and mha)
    # Only registered built-ins can replace a dense mask with analytic bounds.
    # Explicit sparse lists remain authoritative, including caller-supplied subsets.
    implicit_window = ()
    known_mask = builtin_info(mask_program)
    if (
        dense_mask
        and identity_score
        and not indexed
        and known_mask is not None
        and (mha or (not any(varlen) and aligned))
    ):
        if known_mask[0] == "local_window" and all(x is None or x >= 0 for x in known_mask[1]):
            implicit_window = (*(-1 if x is None else x for x in known_mask[1]), True)
        elif known_mask[0] in ("causal", "causal_bottom_right"):
            implicit_window = (-1, 0, known_mask[0] == "causal_bottom_right")
        elif known_mask[0] == "window":
            implicit_window = (known_mask[1] - 1, 0, False)
    # SIMT-only masks need scalar evaluation only on partial sparse blocks.
    # Identity scores let us scale/mask those scores before the SIMD pipeline.
    simt_mask_pipeline = (
        not dense and mask_program.simd is None and identity_score and pipeline_layout and aligned
    )
    # The bounded DN kernels also support fixed-layout MHA tails. Their
    # ragged flag enables padded tile loads and bounded stores independently
    # of the packed-layout flags.
    ragged = (
        (not uniform_layout or not aligned)
        and mha
        and identity_score
        and (not dense_mask or bool(implicit_window))
    )
    aligned_pipeline = not dense_mask and pipeline_layout and not indexed and aligned
    if backward:
        from .kernels.flash_bwd_arch35 import flash_bwd_kernel as kernel
    else:
        from .kernels.flash_fwd_arch35 import flash_fwd_kernel as kernel

    generic = not (
        implicit_window
        or ragged
        or simt_mask_pipeline
        or (aligned_pipeline and (identity_score or not backward))
    )
    if generic:
        ragged = not uniform_layout or not aligned
    # Both DN kernels use head-major packed LSE, including nonuniform TND.
    score = pipeline_adapter(
        program,
        "score",
        specs,
        mode="simt" if generic and indexed else "simd",
        varlen=varlen,
    )
    mask = pipeline_adapter(
        mask_program,
        "mask",
        specs,
        mode="simt"
        if (generic and indexed) or simt_mask_pipeline or (ragged and mask_program.simd is None)
        else "simd",
        varlen=varlen,
    )
    # An indexed mask alone only needs SIMT for the visibility predicates.
    # Keep its scalar adapter and let SIMD produce P, dS and the row sum in
    # one pass, just as for partial sparse blocks.
    if stabilize and dense_mask and indexed:
        generic = False
    static = (
        varlen,
        dense,
        backward,
        indexed,
        score,
        mask,
        grad,
        sequence_major,
        ragged,
        implicit_window,
        generic,
        dense_mask,
    )
    if not backward:
        # A scalar mask does not force a vector-capable score callback into SIMT.
        # Pass both adapters explicitly; the forward kernel owns their scheduling.
        vector_score = None
        if dense and generic and indexed and program.simd is not None:
            vector_score = pipeline_adapter(program, "score", specs, mode="simd", varlen=varlen)
        # Preserve unsigned storage metadata across the signed auxiliary ABI.
        temporal_aux = bool(specs) and all(spec[2] for spec in specs)
        static += (vector_score, temporal_aux)
    return kernel, static, stabilize


@lru_cache(maxsize=128)
def _geometry(int32, batch, heads, kv_heads, sq, sk, mb, mh, tokens, workspace):
    # Host scalars only. Tensor bindings and streams are always per launch.
    return (
        tuple(int32(x) for x in (batch, heads, kv_heads, sq, sk, (sq + 127) // 128, mb, mh)),
        int32(tokens),
        None if workspace is None else int32(workspace),
    )


def _make_attention_plan(
    q,
    k,
    v,
    out,
    lse,
    config,
    *,
    dout=None,
    dq=None,
    dk_acc=None,
    dv_acc=None,
    dk=None,
    dv=None,
    dlse=None,
):
    tla = _tla()
    backward = dout is not None
    sparse = (config.get("block_sparse_tensors_bwd") if backward else None) or config[
        "block_sparse_tensors"
    ]
    dense = sparse is None
    varlen = (config["cu_q"] is not None, config["cu_k"] is not None)
    # BSND and TND interleave heads between consecutive sequence rows. Keep
    # this separate from varlen: fixed BSND still has batch-major LSE and no cu.
    sequence_major = tuple(packed or config.get("layout", "BNSD") == "BSND" for packed in varlen)
    if dense:
        mb, mh = 1, 1
    else:
        mb, mh = sparse.mask_block_cnt.shape[:2]
    B, H, KH, Sq, Sk = (config[n] for n in ("B", "H", "KH", "Sq", "Sk"))
    uniform_layout = (not varlen[0] or q.shape[0] == B * Sq) and (
        not varlen[1] or k.shape[0] == B * Sk
    )
    # Only the softmax derivative of an output-only loss sums to zero.
    # Older CATLASS builds lack SIMT atomics for the deferred dK update.
    can_stabilize = (
        backward
        and q.dtype == torch.bfloat16
        and dlse is None
        and hasattr(tla.arch, "atomic_add")
        and hasattr(tla.arch, "sub_exp")
    )
    kernel, static, stabilize = _attention_specialization(
        config["score_mod"],
        config.get("mask_mod"),
        config["score_mod_bwd"],
        _aux_specs(config["aux_tensors"]),
        varlen,
        sequence_major,
        dense,
        backward,
        uniform_layout,
        H == KH,
        Sq % 128 == 0 and Sk % 128 == 0,
        can_stabilize,
    )
    core_count = _cores(q.device)
    integers, tokens, workspace = _geometry(
        tla.Int32,
        B,
        H,
        KH,
        Sq,
        Sk,
        mb,
        mh,
        q.shape[0] if varlen[0] else B * Sq,
        dk_acc.numel() if backward and dk is not None and dv is not None else None,
    )
    grouped = backward and dk is not None and dk_acc is not None and dk_acc.numel() < dk.numel()
    kv_group = dk_acc.shape[1] if grouped else 0
    tasks = B * H * ((Sq + 127) // 128)
    if backward:
        # Two 128-key tiles fit in UB. Longer dense sequences can still
        # restore peaks in the final prefix tile without an extra GM write.
        scatter = (
            stabilize
            and hasattr(tla, "scatter")
            and hasattr(tla, "pack")
            and hasattr(tla, "RegPart")
        )
        retain_ds = scatter and Sk <= 256
        scatter_prefix = (
            scatter
            and not retain_ds
            and dense
            and config.get("mask_mod") is None
            and not any(varlen)
        )
        static += (stabilize, retain_ds, scatter_prefix)
        # For long BSND inputs, use the existing flat FP32 buffers as one
        # head-major group. This keeps dK/dV updates contiguous in one launch.
        # Aligned sequences keep every 32-row writeback within a single head.
        if (
            scatter_prefix
            and workspace is not None
            and not grouped
            and sequence_major[1]
            and Sq >= 1024
            and Sk >= 1024
            and Sq % 128 == 0
            and Sk % 128 == 0
        ):
            kv_group = KH
        if stabilize and dk is not None:
            # With few tiles per head or only a few waves, use the smallest
            # worker count that preserves the number of uniform dense waves.
            if (
                dense
                and config.get("mask_mod") is None
                and Sq % 128 == 0
                and not any(varlen)
                and Sq == Sk
                and core_count < tasks
                and (tasks <= 3 * core_count or Sq // 128 * 2 < core_count)
            ):
                waves = (tasks + core_count - 1) // core_count
                core_count = (tasks + waves - 1) // waves
            # Extra workers only pay for themselves with large KV workspaces
            # and too few query tiles to distribute the clear and conversion.
            if Sk > 256 and Sq != Sk:
                tasks = max(tasks, (dk_acc.numel() + 8191) // 8192)
    plan = _AttentionPlan(
        executor=None,
        integers=integers,
        total_tokens=tokens,
        workspace_size=workspace,
        kv_group=kv_group,
        scale_type=tla.Float32,
        dummy=_sentinel(q.device),
        backward=backward,
        block_num=max(1, min(tasks, core_count)),
    )
    key = (
        "bwd" if backward else "fwd",
        q.device,
        str(q.dtype),
        "3510",
        H,
        KH,
        static,
        _aux_key(config["aux_tensors"]),
        tuple(type(x).__name__ for x in config["aux_scalars"]),
        plan.workspace_size is not None,
        bool(kv_group),
        dlse is not None,
    )

    def compile_kernel():
        # Only a cache miss needs sample arguments. The launch binds the
        # current tensors, geometry, scalar values and stream independently.
        args = plan.arguments(
            q, k, v, out, lse, config, sparse, dout, dq, dk_acc, dv_acc, dk, dv, dlse
        )
        # Backward workspace and optional dLSE follow the Constexpr slots.
        compile_args = (*args[:-2], *static, *args[-2:]) if backward else (*args, *static)
        return _compile_kernel(kernel, compile_args, _index_shapes(sparse))

    executor = compile_cache.get_or_compile(key, compile_kernel)
    if grouped:
        executor = _kv_group_executor(executor, KH, plan.kv_group)
    return replace(plan, executor=executor)


# MXFP8 forward planning uses the same cache, bindings and stream ownership.


def _compile_mxfp8(args, index_shape):
    from .kernels.flash_fwd_mxfp8_arch35 import flash_fwd_mxfp8_kernel

    tla = _tla()
    samples = tuple(_sample(arg, index_shape.get(i), logical=i == 14) for i, arg in enumerate(args))
    return tla.compile(flash_fwd_mxfp8_kernel, *samples, options="--npu-arch 3510")


class _MXFP8Features(NamedTuple):
    """All MXFP8 launch choices that affect generated instructions."""

    single_sequence: bool
    q_heads: int
    kv_heads: int
    stream_output: bool
    query_major: bool
    dense_bounds: tuple = ()
    key_aux_scope: tuple = ()
    periodic_prefix: bool = False
    schedule_l2_bytes: int = 0


@dataclass(frozen=True)
class _MXFP8Plan:
    executor: object
    integers: tuple
    total_tokens: object
    scale_type: object
    dummy: torch.Tensor
    block_num: int
    pack_kv: bool = False

    def arguments(self, q, k, v, out, lse, config):
        sparse = config["block_sparse_tensors"]
        pc, pi, fc, fi = (
            (self.dummy,) * 4
            if sparse is None
            else (
                sparse.mask_block_cnt,
                sparse.mask_block_idx,
                sparse.full_block_cnt,
                sparse.full_block_idx,
            )
        )
        tensors = (
            q,
            k,
            v,
            *config["mxfp8_scales"],
            out,
            lse,
            pc,
            pi,
            fc,
            fi,
            self.dummy if config["cu_q"] is None else config["cu_q"],
            self.dummy if config["cu_k"] is None else config["cu_k"],
        )
        aux, scalars = _aux(config["aux_tensors"], config["aux_scalars"])
        return (
            *(_buffer(t) for t in tensors),
            aux,
            scalars,
            *self.integers,
            self.scale_type(config["scale"]),
            self.total_tokens,
            _tla().Int32(k.shape[0] if config["cu_k"] is not None else config["B"] * config["Sk"]),
            _tla().Int32(config["mxfp8_scales"][2].shape[0] if config["cu_k"] is not None else 0),
        )


def _mxfp8_stream_output(tensors, l2_bytes):
    """Reserve shared L2 for input reuse when the launch's working set grows.

    This decision uses tensor metadata and device capacity, never sequence
    length cutoffs or input values. Smaller launches retain cached output
    writes; larger launches avoid evicting Q/K/V with write-only output.
    """
    working_bytes = sum(t.numel() * t.element_size() for t in tensors)
    return l2_bytes > 0 and working_bytes > l2_bytes // 2


def _mxfp8_should_pack_kv(kv_bytes, reuse, l2_bytes):
    """Amortize layout copies only when wide traversal exceeds shared cache."""
    return l2_bytes > 0 and kv_bytes > l2_bytes // 2 and reuse >= 8


def _make_mxfp8_plan(q, k, v, out, lse, config):
    from .builtin import all_visible, identity, pipeline_adapter
    from .kernels.flash_fwd_mxfp8_arch35 import (
        _mx_is_periodic_prefix,
        _mx_mask_bounds,
        _mx_mask_depends_on_query,
        _mx_mask_is_all_visible,
        _mx_mask_span,
        _mx_trace_affine_tree,
        _mx_trace_key_aux,
    )
    from .mods import callback_mode

    tla = _tla()
    B, H, KH, Sq, Sk = (config[n] for n in ("B", "H", "KH", "Sq", "Sk"))
    varlen = (config["cu_q"] is not None, config["cu_k"] is not None)
    packed = any(varlen)
    sparse = config["block_sparse_tensors"]
    dense = sparse is None
    aux_tensors, aux_scalars = config["aux_tensors"], config["aux_scalars"]
    program = config["score_mod"] or identity
    mask_program = config["mask_mod"] or all_visible
    if (
        dense
        and mask_program is not all_visible
        and mask_program.simt is not None
        and not aux_tensors
        and not aux_scalars
        and _mx_mask_is_all_visible(mask_program.simt)
    ):
        mask_program = all_visible
    specialize = (
        program is identity
        and mask_program.simt is not None
        and (packed or (Sq >= 1024 and Sk >= 1024))
    )
    mode = callback_mode(program, mask_program)
    if specialize and mask_program is not all_visible:
        mode = "simt"
    indexed = mode == "simt"
    sequence_major = tuple(side or config.get("layout", "BNSD") == "BSND" for side in varlen)
    specs = _aux_specs(aux_tensors)
    score = pipeline_adapter(program, "score", specs, mode=mode, varlen=varlen)
    mask = pipeline_adapter(mask_program, "mask", specs, mode=mode, varlen=varlen)
    vector_score = (
        pipeline_adapter(program, "score", specs, mode="simd", varlen=varlen)
        if indexed and program.simd is not None
        else None
    )
    mb, mh = (1, 1) if dense else sparse.mask_block_cnt.shape[:2]
    plan = _MXFP8Plan(
        executor=None,
        integers=tuple(tla.Int32(x) for x in (B, H, KH, Sq, Sk, (Sq + 127) // 128, mb, mh)),
        total_tokens=tla.Int32(q.shape[0] if varlen[0] else B * Sq),
        scale_type=tla.Float32,
        dummy=_sentinel(q.device),
        block_num=max(1, min(B * H * ((Sq + 127) // 128), _cores(q.device))),
    )
    args = plan.arguments(q, k, v, out, lse, config)
    aux_cache_meta = ()
    mask_tree = None
    if specialize and mask_program is not all_visible:
        if not aux_tensors:
            mask_tree = _mx_trace_affine_tree(mask_program.simt, len(aux_scalars), packed)
        elif len(aux_tensors) <= 4 and all(
            1 <= t.ndim <= 3
            and t.is_contiguous()
            and t.dtype in (torch.int32, torch.int64)
            and t.shape[-1] >= max(Sq, Sk)
            and (
                not packed
                or t.ndim >= 2
                or t.shape[0]
                >= max(q.shape[0] if varlen[0] else Sq, k.shape[0] if varlen[1] else Sk)
            )
            for t in aux_tensors
        ):
            offset = 0
            for tensor in aux_tensors:
                axes = (None,) * tensor.ndim
                aux_cache_meta += ((offset, axes, axes, tensor.element_size() == 8),)
                offset += 3 * 128 * tensor.element_size()
    generic = not specialize or (
        mask_program is not all_visible and mask_tree is None and not aux_cache_meta
    )
    mask_span = _mx_mask_span(mask_tree) if mask_tree is not None else None
    wide_mask = mask_tree is not None and mask_span is None
    if aux_cache_meta:
        # A KV-only mask permits the same head-major reuse as a wide affine mask.
        wide_mask = not _mx_mask_depends_on_query(mask, aux_tensors, args[15])
    selected = (
        (Sk + 127) // 128
        if dense
        else max(sparse.mask_block_idx.shape[-1], sparse.full_block_idx.shape[-1])
    )
    group_size = 4 if aux_tensors and specialize else 6
    if specialize and not dense:
        group_size = max(1, min(group_size, selected))
    stream_output = False
    pack_kv = False
    l2_bytes, kv_bytes = 0, 0
    if specialize:
        properties = torch.npu.get_device_properties(q.device)
        l2_bytes = int(getattr(properties, "L2_cache_size", 0))
        stream_output = _mxfp8_stream_output((*args[:12], *aux_tensors), l2_bytes)
        reuse = H * ((Sq + 127) // 128) * selected / max(1, KH * ((Sk + 127) // 128))
        kv_bytes = sum(t.numel() * t.element_size() for t in (k, v, *config["mxfp8_scales"][1:]))
        pack_kv = (
            sequence_major[1]
            and (wide_mask or (dense and mask_span is None))
            and _mxfp8_should_pack_kv(kv_bytes, reuse, l2_bytes)
        )
        if pack_kv:
            sequence_major = (sequence_major[0], False)
    query_major = (not dense and not wide_mask) or (
        dense and not generic and kv_bytes <= l2_bytes // 2
    )
    dense_bounds = ()
    if dense and mask_tree is not None:
        lower, upper = _mx_mask_bounds(mask_tree)
        if lower or upper:
            dense_bounds = (tuple(lower), tuple(upper))
    key_aux_scope = ()
    if (
        dense
        and len(aux_cache_meta) == 1
        and aux_tensors[0].ndim == 1
        and aux_tensors[0].dtype == torch.int32
        and not aux_scalars
    ):
        key_aux_scope = _mx_trace_key_aux(mask_program.simt)
    features = _MXFP8Features(
        single_sequence=B == 1 and packed,
        q_heads=H,
        kv_heads=KH,
        stream_output=stream_output,
        query_major=query_major,
        schedule_l2_bytes=l2_bytes
        if (
            not generic
            and query_major
            and not dense
            and not packed
            and sequence_major[0]
            and kv_bytes > l2_bytes > 0
        )
        else 0,
        dense_bounds=dense_bounds,
        key_aux_scope=key_aux_scope,
        periodic_prefix=dense
        and mask_tree is not None
        and not aux_scalars
        and _mx_is_periodic_prefix(mask_program.simt, len(aux_scalars), packed),
    )
    static = (
        varlen,
        dense,
        indexed,
        score,
        mask,
        sequence_major,
        dense and mask_program is not all_visible,
        vector_score,
        packed or Sq % 128 != 0 or Sk % 128 != 0,
    )
    options = (generic, group_size, features, aux_cache_meta)
    key = (
        "mxfp8",
        q.device,
        str(q.dtype),
        str(out.dtype),
        "3510",
        H,
        KH,
        (*static, *options),
        _aux_key(aux_tensors),
        tuple(str(t.dtype) for t in config["mxfp8_scales"]),
        tuple(type(x).__name__ for x in aux_scalars),
    )

    def compile_selected():
        index_shapes = _index_shapes(sparse, first=9, second=11)
        try:
            return _compile_mxfp8((*args, *static, *options), index_shapes)
        except Exception:
            if generic:
                raise
            # Unsupported vector callbacks can use the general FP32 pipeline.
            fallback = features._replace(
                key_aux_scope=(), periodic_prefix=False, schedule_l2_bytes=0
            )
            return _compile_mxfp8((*args, *static, True, group_size, fallback, ()), index_shapes)

    executor = compile_cache.get_or_compile(key, compile_selected)
    return replace(plan, executor=executor, pack_kv=pack_kv)


def launch_mxfp8(q, k, v, out, lse, config):
    from .interface import _resolve_mxfp8_scales
    from .utils import require_mxfp8_runtime

    require_mxfp8_runtime()
    scales = _resolve_mxfp8_scales(
        q, k, v, config["mxfp8_scales"], layout=config.get("layout", "BNSD")
    )
    if scales is None:
        raise ValueError("MXFP8 launch requires all three dequant scales")
    if out.dtype != torch.bfloat16 or lse.dtype != torch.float32:
        raise ValueError("MXFP8 outputs must be BF16 with FP32 LSE")
    if any(t.requires_grad for t in config["aux_tensors"]):
        raise NotImplementedError("MXFP8 auxiliary inputs must not require gradients")
    if q.numel() == 0:
        return
    sparse = config["block_sparse_tensors"]
    plan = _make_mxfp8_plan(q, k, v, out, lse, config)
    if plan.pack_kv:
        # Preserve the public TND/BSND metadata while packing internal storage
        # by head. The complete cu_seqlens contract remains device-side.
        axes = (0, 1) if config["cu_k"] is not None else (1, 2)
        stream = torch.npu.current_stream(q.device)
        packed = []
        for tensor in (k, v, *scales[1:]):
            tensor.record_stream(stream)
            packed.append(
                tensor.view(torch.uint8)
                .transpose(*axes)
                .contiguous()
                .reshape(tensor.shape)
                .view(tensor.dtype)
            )
        k, v, ks, vs = packed
        config = dict(config, mxfp8_scales=(scales[0], ks, vs))
    args = plan.arguments(q, k, v, out, lse, config)
    _launch(
        plan.executor,
        args,
        block_num=plan.block_num,
        device=q.device,
        tensor_shapes=_index_shapes(sparse, first=9, second=11),
        fp8=True,
    )


def clear_compile_cache(*, persistent=False):
    """Drop executors; optionally purge this frontend cache namespace on disk."""
    _attention_specialization.cache_clear()
    _geometry.cache_clear()
    compile_cache.clear(persistent=persistent)
