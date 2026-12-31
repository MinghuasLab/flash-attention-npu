# Copyright (c) 2026, Minghua Shen.

"""Contract tests for graph owners that launch the two directions separately."""

import inspect

import catlass.tla as tla
import pytest
import torch

from flash_attn_npu_4 import catlass_dsl
from flash_attn_npu_4.catlass_dsl import compute_block_sparsity, interface
from flash_attn_npu_4.catlass_dsl.interface import _flash_attn_bwd, _flash_attn_fwd
from flash_attn_npu_4.catlass_dsl.block_sparsity import (
    BlockSparseTensorsTorch,
    transpose_block_sparsity,
)
from . import examples
from .test_utils import DTYPES, check, make_inputs, oracle

pytestmark = pytest.mark.npu


def _offset(t):
    # A contiguous tensor with a deliberately misaligned start address.
    view = t.new_empty(t.numel() + 1)[1:].view(t.shape)
    view.copy_(t.detach())
    return view


def test_private_launch_contract():
    for name in ("flash_attn_forward", "flash_attn_backward", "_flash_attn_fwd", "_flash_attn_bwd"):
        assert name not in catlass_dsl.__all__ and not hasattr(catlass_dsl, name)
    assert list(inspect.signature(_flash_attn_bwd).parameters)[:6] == [
        "q",
        "k",
        "v",
        "out",
        "dout",
        "lse",
    ]
    assert inspect.signature(_flash_attn_fwd).parameters["return_lse"].default is False


@pytest.mark.skipif(
    not (hasattr(tla.arch, "atomic_add") and hasattr(tla.arch, "sub_exp")),
    reason="requires CATLASS SIMT atomics and ExpSub",
)
@pytest.mark.parametrize("layout", ["BSND", "BNSD"])
def test_grouped_concentrated_backward(device, layout, monkeypatch):
    # Exercise all columns (including odd lanes of packed BF16 pairs), a
    # partial Q tile, and distinct local and global dK head offsets.
    monkeypatch.setattr(interface, "_backward_kv_group", lambda config: 2)
    rows = torch.arange(193)
    heads = torch.arange(4)
    columns = (rows[:, None] + 7 * heads) % 128
    keys = (rows[:, None] + 23 * heads) % 128 + 128
    q = torch.zeros(1, 193, 4, 128, dtype=torch.bfloat16)
    k = torch.zeros(1, 256, 4, 128, dtype=torch.bfloat16)
    q[0, rows[:, None], heads, columns] = 32
    k[0, keys, heads, columns] = 4.25
    v = torch.zeros_like(k)
    v[:, 128:, :, 0] = 1
    dout = torch.zeros_like(q)
    dout[..., 0] = 1
    cpu = [t.requires_grad_() for t in (q, k, v)]

    def native(t):
        value = t.detach().to(device)
        if layout == "BNSD":
            return value.transpose(1, 2).contiguous().transpose(1, 2)
        return value

    inputs = [native(t) for t in cpu]
    out, lse, *_ = _flash_attn_fwd(*inputs, return_lse=True)
    actual = _flash_attn_bwd(*inputs, out, native(dout), lse)
    expected, _ = oracle(cpu)
    grads = torch.autograd.grad(expected, cpu, dout)
    for got, wanted in zip(actual, grads):
        check(got, wanted)
    # Per-row gradients are below the usual absolute floor.
    for got, wanted, idx in zip(actual[:2], grads[:2], (rows[:, None], keys)):
        index = (0, idx, heads, columns)
        torch.testing.assert_close(got.cpu()[index], wanted[index], atol=0, rtol=2**-6)


@pytest.mark.parametrize("layout", ["BSND", "BNSD"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("loss", ["out", "lse", "both"])
def test_separate_launches(device, layout, dtype, loss):
    cpu, inputs, *_ = make_inputs(device, dtype, sq=17, sk=23)

    def storage(t):
        # Inductor passes a BSND view even when storage is head-major.
        return t.transpose(1, 2).contiguous().transpose(1, 2) if layout == "BNSD" else t

    tensors = [storage(t) for t in inputs]
    out = storage(torch.empty_like(inputs[0]))
    lse = torch.empty((2, 4, 17), dtype=torch.float32, device=device)
    # A compiler can pass the same optional softcap to both launches.
    opts = dict(softmax_scale=0.125, softcap=None)
    result = _flash_attn_fwd(*tensors, out=out, lse=lse, return_lse=True, **opts)
    assert result[0] is out and result[1] is lse and result[2:] == (None, None, None)
    assert not out.requires_grad and not lse.requires_grad
    expected, logs = oracle(cpu, scale=0.125)
    check(out, expected)
    check(lse, logs)
    g = torch.randn_like(expected) * 0.2 if loss != "lse" else torch.zeros_like(expected)
    gl = torch.randn_like(logs) * 0.2 if loss != "out" else torch.zeros_like(logs)
    # A compiler may suballocate all three gradient buffers from one pool.
    pool = out.new_empty(sum(t.numel() for t in tensors))
    dq, dk, dv = [
        chunk.as_strided(t.shape, t.stride())
        for chunk, t in zip(pool.split([t.numel() for t in tensors]), tensors)
    ]
    got = _flash_attn_bwd(
        *tensors,
        out,
        None if loss == "lse" else storage(g.to(device)),
        lse,
        dlse=None if loss == "out" else _offset(gl.to(device)),
        dq=dq,
        dk=dk,
        dv=dv,
        deterministic=False,
        **opts,
    )
    wanted = torch.autograd.grad((expected, logs), cpu, (g, gl))
    for actual, buf, gold in zip(got, (dq, dk, dv), wanted):
        assert actual is buf and not actual.requires_grad
        check(actual, gold)
    if loss == "lse":
        assert not got[2].count_nonzero()


@tla.jit
def _score(s, b, h, q, k, info, aux, scalars):
    return s * aux[0][h] * scalars[0]


@tla.jit
def _vjp(g, s, b, h, q, k, info, aux, scalars):
    return g * aux[0][h] * scalars[0]


def test_rebind_captures_and_score_vjp(device):
    cpu, inputs, *_ = make_inputs(device, torch.bfloat16, sq=37, sk=49)
    weights = torch.ones(4, device=device)
    for value, scalar in [(0.5, 0.75), (1.25, 1.5)]:
        weights.fill_(value)
        opts = dict(score_mod=_score, aux_tensors=[weights], aux_scalars=(scalar,))
        out, lse, *_ = _flash_attn_fwd(*inputs, **opts)
        g = torch.randn_like(cpu[0]) * 0.2
        grads = _flash_attn_bwd(*inputs, out, g.to(device), lse, score_mod_bwd=_vjp, **opts)
        expected, logs = oracle(cpu, score_mod=lambda s, b, h, q, k: s * value * scalar)
        wanted = torch.autograd.grad(expected, cpu, g)
        for actual, gold in zip((out, lse, *grads), (expected, logs, *wanted)):
            check(actual, gold)


@pytest.mark.parametrize("transpose", [False, True])
def test_full_and_partial_sparse_lists(device, transpose):
    cpu, inputs, *_ = make_inputs(device, torch.float16, sq=256, sk=384, kh=4)
    mask = examples.mask("causal")
    blocks = compute_block_sparsity(128, 128, 2, 4, 256, 384, mask, None, device)
    assert blocks.mask_block_cnt.any() and blocks.full_block_cnt.any()
    backward = (
        transpose_block_sparsity(blocks, batch_size=2, num_heads=4, seqlen_q=256, seqlen_k=384)
        if transpose
        else None
    )
    opts = dict(mask_mod=mask, block_sparse_tensors=blocks)
    out, lse, *_ = _flash_attn_fwd(*inputs, **opts)
    dout = torch.randn_like(cpu[0]) * 0.2
    grads = _flash_attn_bwd(
        *inputs, out, dout.to(device), lse, block_sparse_tensors=backward, mask_mod=mask
    )
    expected, logs = oracle(cpu, mask_mod=mask)
    wanted = torch.autograd.grad(expected, cpu, dout)
    for actual, gold in zip((out, lse, *grads), (expected, logs, *wanted)):
        check(actual, gold)


def test_validation_and_optional_lse(device):
    _, inputs, *_ = make_inputs(device, torch.float16, sq=9, sk=13)
    detached = [t.detach() for t in inputs]
    assert _flash_attn_fwd(*detached)[1:] == (None, None, None, None)
    out, lse, *_ = _flash_attn_fwd(*inputs)
    assert lse is not None
    with pytest.raises(ValueError, match="packed"):
        _flash_attn_fwd(*(t.flatten(0, 1) for t in inputs))
    with pytest.raises(ValueError, match="score_mod_bwd"):
        _flash_attn_bwd(*inputs, out, out, lse, score_mod=_score)
    for name, args, kwargs in (
        ("out", (out[..., :32], out, lse), {}),
        ("lse", (out, out, lse.half()), {}),
        ("dout", (out, out.float(), lse), {}),
        ("dlse", (out, None, lse), {"dlse": lse.transpose(1, 2)}),
        ("dq", (out, out, lse), {"dq": _offset(out)}),
        ("dk", (out, out, lse), {"dk": out}),
        ("overlap", (out, out, lse), {"dk": inputs[1]}),
    ):
        with pytest.raises(ValueError, match=name):
            _flash_attn_bwd(*inputs, *args, **kwargs)
    with pytest.raises(ValueError, match="aligned"):
        _flash_attn_fwd(*inputs, out=_offset(out))
    with pytest.raises(ValueError, match="overlap"):
        _flash_attn_fwd(*inputs, out=inputs[0])
    with pytest.raises(NotImplementedError, match="deterministic"):
        _flash_attn_bwd(*inputs, out, out, lse, deterministic=True)
    with pytest.raises(NotImplementedError, match="qv"):
        _flash_attn_fwd(*inputs, qv=inputs[0])


@pytest.mark.parametrize("packed", [False, True])
def test_unaligned_inputs_and_partial_destinations(device, packed):
    cpu, inputs, cq, ck, options = make_inputs(device, torch.float16, qp=packed, kp=packed)
    tensors = [_offset(t) for t in inputs]
    options.update(window_size_left=-1, window_size_right=0)
    out, lse, *_ = _flash_attn_fwd(*tensors, return_lse=True, **options)
    expected, logs = oracle(
        cpu,
        cu_q=cq,
        cu_k=ck,
        mask_mod=lambda b, h, q, k, info, aux, scalars: k <= q + info[1] - info[0],
    )
    check(out, expected)
    check(lse, logs)
    g = torch.randn_like(expected) * 0.2
    dk = torch.empty_like(inputs[1])
    grads = _flash_attn_bwd(
        *tensors, _offset(out), _offset(g.to(device)), _offset(lse), dk=dk, **options
    )
    assert grads[1] is dk
    for actual, gold in zip(grads, torch.autograd.grad(expected, cpu, g)):
        check(actual, gold)


def test_head_major_destinations(device):
    _, inputs, *_ = make_inputs(device, torch.bfloat16, sq=17, sk=23, kh=1)
    q, k, v = [t.transpose(1, 2).contiguous().transpose(1, 2) for t in inputs]
    with pytest.raises(ValueError, match="launch layout"):
        _flash_attn_fwd(q, k, v, out=torch.empty_like(inputs[0]))
    out, lse, *_ = _flash_attn_fwd(q, k, v)
    dk = torch.empty_like(k)
    grads = _flash_attn_bwd(q, k, v, out, out, lse, dk=dk)
    assert grads[1] is dk
    assert out.stride() == grads[0].stride() == q.stride()


def test_negative_window_offsets(device):
    _, inputs, *_ = make_inputs(device, torch.float16, sq=17, sk=23)
    out, lse, *_ = _flash_attn_fwd(*inputs, window_size_left=-2, window_size_right=-2)
    assert not out.count_nonzero() and torch.isneginf(lse).all()


def test_empty_and_zero_gradients(device):
    q = torch.ones((1, 3, 2, 128), device=device, dtype=torch.float16)
    k = q[:, :0]
    output = torch.ones_like(q)
    lse = torch.ones((1, 2, 3), device=device)
    result = _flash_attn_fwd(q, k, k, out=output, lse=lse)
    assert result[0] is output and result[1] is lse
    assert not output.count_nonzero() and torch.isneginf(lse).all()
    for kv in (k, q):
        dq = torch.ones_like(q)
        grads = _flash_attn_bwd(q, kv, kv, output, None, lse, dq=dq)
        assert grads[0] is dq and all(not t.count_nonzero() for t in grads)


def test_cross_stream_strided_inputs(device):
    cpu, inputs, *_ = make_inputs(device, torch.float16, sq=19, sk=27)
    # Producer and consumer share no current stream. Exercise a non-contiguous
    # input layout and broadcast output cotangent without retaining a context.
    caller = torch.npu.current_stream(device)
    producer = torch.npu.Stream(device=device)
    consumer = torch.npu.Stream(device=device)
    producer.wait_stream(caller)
    with torch.npu.stream(producer):
        views = [x.transpose(1, 2).contiguous().transpose(1, 2) for x in inputs]
        out, lse, *_ = _flash_attn_fwd(*views, return_lse=True)
    consumer.wait_stream(producer)
    with torch.npu.stream(consumer):
        dout = torch.full((), 0.125, device=device, dtype=out.dtype).expand_as(out)
        grads = _flash_attn_bwd(*views, out, dout, lse)
    caller.wait_stream(consumer)
    expected, _ = oracle(cpu)
    wanted = torch.autograd.grad(expected, cpu, torch.full_like(expected, 0.125))
    for actual, gold in zip(grads, wanted):
        check(actual, gold)


@pytest.mark.parametrize("grouped", [False, True])
def test_sparse_graph_replay(device, monkeypatch, grouped):
    """A warmed sparse launch must observe new block indices on every replay."""
    if grouped:
        monkeypatch.setattr(interface, "_backward_kv_group", lambda config: 2)
    q = torch.zeros((1, 256, 4, 128), dtype=torch.float16, device=device)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    v[:, 128:] = -1
    dout = torch.ones_like(q)
    counts = torch.ones((1, 1, 2), dtype=torch.int32, device=device)
    # Canonicalization must copy this strided view inside the captured graph.
    indices = torch.zeros((1, 1, 2, 2), dtype=torch.int32, device=device)[..., :1]
    blocks = BlockSparseTensorsTorch(
        torch.zeros_like(counts), torch.zeros_like(indices), counts, indices
    )

    # KV-major rows select both query blocks for the active KV block.
    bcounts = torch.tensor([[[2, 0]]], dtype=torch.int32, device=device)
    bindices = torch.tensor([[[[0, 1], [0, 1]]]], dtype=torch.int32, device=device)
    backward = BlockSparseTensorsTorch(
        torch.zeros_like(bcounts), torch.zeros_like(bindices), bcounts, bindices
    )
    destinations = dict(dq=torch.empty_like(q), dk=torch.empty_like(k), dv=torch.empty_like(v))

    def step():
        out, lse, *_ = _flash_attn_fwd(q, k, v, return_lse=True, block_sparse_tensors=blocks)
        grads = _flash_attn_bwd(
            q, k, v, out, dout, lse, block_sparse_tensors=backward, **destinations
        )
        return out, grads[2]

    stream = torch.npu.Stream(device=device)
    stream.wait_stream(torch.npu.current_stream(device))
    with torch.npu.stream(stream):
        step()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            out, dv = step()
        for index in (0, 1, 0):
            indices.fill_(index)
            bcounts.zero_()
            bcounts[..., index].fill_(2)
            graph.replay()
            expected = torch.zeros_like(dv)
            expected[:, index * 128 : (index + 1) * 128] = 2
            torch.testing.assert_close(out, torch.full_like(out, 1 - 2 * index))
            torch.testing.assert_close(dv, expected)
