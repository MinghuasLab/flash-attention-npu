# Copyright (c) 2026, Minghua Shen.

import math
from unittest.mock import Mock

import pytest
import torch

from flash_attn_npu_3 import (
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    get_scheduler_metadata,
    is_ascend910,
)
from flash_attn_npu_3.custom_mask import fa3_custom_mask


IS_910 = is_ascend910()
Q_LENGTHS = (3, 5)
KV_LENGTHS = (37, 64)
NUM_HEADS = 4
NUM_KV_HEADS = 2
HEAD_SIZE = 64
BLOCK_SIZE = 16 if IS_910 else 128
MAX_KV = 64


def _native_module():
    if IS_910:
        from flash_attn_npu_3.flash_attn_npu_interface import flash_attn_npu_3 as native
    else:
        from flash_attn_npu_3.flash_attn_npu_interface_950 import flash_attn_npu_3_950 as native
    return native


def _make_inputs(dtype, max_kv=MAX_KV, q_lengths=Q_LENGTHS, kv_lengths=KV_LENGTHS):
    assert len(q_lengths) == len(kv_lengths)
    assert max(kv_lengths) <= max_kv
    generator = torch.Generator().manual_seed(20261210)
    total_q = sum(q_lengths)
    query = torch.randn(total_q, NUM_HEADS, HEAD_SIZE, generator=generator).to(dtype)
    blocks_per_sequence = (max_kv + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_blocks = len(q_lengths) * blocks_per_sequence
    cache_shape = (num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)
    key_cache = torch.randn(cache_shape, generator=generator).to(dtype)
    value_cache = torch.randn(cache_shape, generator=generator).to(dtype)
    page_table = torch.arange(num_blocks, dtype=torch.int32).reshape(
        len(q_lengths), blocks_per_sequence
    )
    cu_seqlens_q = torch.tensor([0, *torch.tensor(q_lengths).cumsum(0).tolist()], dtype=torch.int32)
    cu_seqlens_k = torch.tensor(
        [0, *torch.tensor(kv_lengths).cumsum(0).tolist()], dtype=torch.int32
    )
    cache_seqlens = torch.tensor(kv_lengths, dtype=torch.int32)

    key_packed = []
    value_packed = []
    for batch, kv_length in enumerate(kv_lengths):
        block_indices = page_table[batch].long()[:, None] * BLOCK_SIZE
        block_indices = (block_indices + torch.arange(BLOCK_SIZE)[None, :]).flatten()
        flat_key = key_cache.reshape(-1, NUM_KV_HEADS, HEAD_SIZE)
        flat_value = value_cache.reshape(-1, NUM_KV_HEADS, HEAD_SIZE)
        key_packed.append(flat_key[block_indices][:kv_length])
        value_packed.append(flat_value[block_indices][:kv_length])

    mask = torch.zeros(total_q, max_kv, dtype=torch.int8)
    for batch, (q_length, kv_length) in enumerate(zip(q_lengths, kv_lengths)):
        q_start = int(cu_seqlens_q[batch])
        for local_row in range(q_length):
            row = q_start + local_row
            blocked = (torch.arange(kv_length) + 3 * row) % 11 == 0
            mask[row, :kv_length] = blocked.to(torch.int8)
            mask[row, kv_length:] = 1
            mask[row, 0] = 0
    mask[1, :] = 1
    return {
        "query": query,
        "key_cache": key_cache,
        "value_cache": value_cache,
        "key_packed": torch.cat(key_packed),
        "value_packed": torch.cat(value_packed),
        "page_table": page_table,
        "cu_seqlens_q": cu_seqlens_q,
        "cu_seqlens_k": cu_seqlens_k,
        "cache_seqlens": cache_seqlens,
        "mask": mask,
    }


def _reference(inputs, mask):
    query = inputs["query"].float()
    output = torch.empty_like(query)
    group_size = NUM_HEADS // NUM_KV_HEADS
    q_lengths = inputs["cu_seqlens_q"].diff().tolist()
    kv_lengths = inputs["cu_seqlens_k"].diff().tolist()
    for batch, (q_length, kv_length) in enumerate(zip(q_lengths, kv_lengths)):
        q_start = int(inputs["cu_seqlens_q"][batch])
        k_start = int(inputs["cu_seqlens_k"][batch])
        query_batch = query[q_start : q_start + q_length]
        key = inputs["key_packed"][k_start : k_start + kv_length].float()
        value = inputs["value_packed"][k_start : k_start + kv_length].float()
        key = key.repeat_interleave(group_size, dim=1)
        value = value.repeat_interleave(group_size, dim=1)
        scores = torch.einsum("qhd,lhd->qhl", query_batch, key) * HEAD_SIZE**-0.5
        blocked = mask[q_start : q_start + q_length, :kv_length].bool()
        for row in range(q_length):
            if blocked[row].all():
                output[q_start + row] = value.mean(dim=0).to(query.dtype)
                continue
            row_scores = scores[row].masked_fill(blocked[row][None, :], -torch.inf)
            probabilities = torch.softmax(row_scores, dim=-1)
            output[q_start + row] = torch.einsum("hl,lhd->hd", probabilities, value)
    return output.to(query.dtype)


def _pack_keep(mask):
    """Pack int8 blocked bits into LSB-first uint8 keep bits."""
    keep = mask == 0
    total_q, width = keep.shape
    padded_width = (width + 7) // 8 * 8
    if padded_width != width:
        keep = torch.nn.functional.pad(keep, (0, padded_width - width), value=False)
    bits = keep.reshape(total_q, padded_width // 8, 8)
    packed = torch.zeros(total_q, padded_width // 8, dtype=torch.uint8)
    for bit in range(8):
        packed |= bits[:, :, bit].to(torch.uint8) << bit
    return packed


def _make_metadata(inputs, max_seqlen_q=max(Q_LENGTHS), num_splits=0):
    return get_scheduler_metadata(
        batch_size=inputs["page_table"].shape[0],
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=BLOCK_SIZE * inputs["page_table"].shape[1],
        num_heads_q=NUM_HEADS,
        num_heads_kv=NUM_KV_HEADS,
        headdim=HEAD_SIZE,
        cache_seqlens=inputs["cache_seqlens"],
        qkv_dtype=inputs["query"].dtype,
        page_size=BLOCK_SIZE,
        causal=False,
        window_size=(-1, -1),
        cu_seqlens_q=inputs["cu_seqlens_q"],
        num_splits=num_splits,
    )


def _run_paged(
    inputs,
    mask,
    metadata,
    *,
    use_mask=True,
    packed_keep=None,
    max_seqlen_q=max(Q_LENGTHS),
    causal=False,
    num_splits=0,
):
    custom_mask = packed_keep if packed_keep is not None else (mask if use_mask else None)

    def call():
        return flash_attn_with_kvcache(
            inputs["query"],
            inputs["key_cache"],
            inputs["value_cache"],
            cache_seqlens=inputs["cache_seqlens"],
            page_table=inputs["page_table"],
            cu_seqlens_q=inputs["cu_seqlens_q"],
            max_seqlen_q=max_seqlen_q,
            softmax_scale=HEAD_SIZE**-0.5,
            causal=causal,
            scheduler_metadata=metadata,
            num_splits=num_splits,
            return_softmax_lse=True,
        )[0]

    if custom_mask is None:
        return call()
    with fa3_custom_mask(custom_mask):
        return call()


def _assert_close(actual, expected, dtype):
    tolerance = 2e-2 if dtype == torch.float16 else 3e-2
    torch.testing.assert_close(
        actual.float().cpu(), expected.float(), rtol=tolerance, atol=tolerance
    )


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_custom_mask_varlen_paged_and_graph(dtype):
    cpu_inputs = _make_inputs(dtype)
    inputs = {name: tensor.npu() for name, tensor in cpu_inputs.items()}
    mask = inputs["mask"].contiguous()
    expected = _reference(cpu_inputs, cpu_inputs["mask"])

    if IS_910:
        varlen_output = flash_attn_varlen_func(
            inputs["query"],
            inputs["key_packed"],
            inputs["value_packed"],
            inputs["cu_seqlens_q"],
            inputs["cu_seqlens_k"],
            max(Q_LENGTHS),
            MAX_KV,
            softmax_scale=HEAD_SIZE**-0.5,
            causal=False,
            attn_mask=mask,
        )
        _assert_close(varlen_output, expected, dtype)

    metadata = _make_metadata(inputs)
    paged_output = _run_paged(inputs, mask, metadata)
    _assert_close(paged_output, expected, dtype)

    zero_mask = torch.zeros_like(cpu_inputs["mask"])
    for batch, (q_length, kv_length) in enumerate(zip(Q_LENGTHS, KV_LENGTHS)):
        q_start = int(cpu_inputs["cu_seqlens_q"][batch])
        zero_mask[q_start : q_start + q_length, kv_length:] = 1
    unmasked_expected = _reference(cpu_inputs, zero_mask)
    unmasked_output = _run_paged(inputs, mask, metadata, use_mask=False)
    _assert_close(unmasked_output, unmasked_expected, dtype)

    poisoned = cpu_inputs["mask"].clone()
    for batch, (q_length, kv_length) in enumerate(zip(Q_LENGTHS, KV_LENGTHS)):
        q_start = int(cpu_inputs["cu_seqlens_q"][batch])
        tail = torch.arange(MAX_KV - kv_length)
        values = torch.where(tail % 2 == 0, -1, 1).to(torch.int8)
        poisoned[q_start : q_start + q_length, kv_length:] = values

    static_mask = mask.clone()
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        graph_output = _run_paged(inputs, static_mask, metadata)
    graph.replay()
    torch.npu.synchronize()
    baseline_replay = graph_output.cpu().clone()
    _assert_close(graph_output, expected, dtype)

    static_mask.copy_(poisoned.npu())
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(graph_output.cpu(), baseline_replay)

    updated = cpu_inputs["mask"].clone()
    updated[0, 0] = 1
    static_mask.copy_(updated.npu())
    graph.replay()
    torch.npu.synchronize()
    _assert_close(graph_output, _reference(cpu_inputs, updated), dtype)
    assert not torch.equal(graph_output.cpu(), baseline_replay)

    static_mask.copy_(mask)
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(graph_output.cpu(), baseline_replay)


@pytest.mark.parametrize("kv_lengths", [(37, 97), (165, 225)])
def test_custom_mask_fully_blocked_excludes_padding(kv_lengths):
    cpu_inputs = _make_inputs(torch.float16, max_kv=256, kv_lengths=kv_lengths)
    cpu_inputs["mask"].fill_(1)
    values = cpu_inputs["value_cache"].view(len(kv_lengths), 256, NUM_KV_HEADS, HEAD_SIZE)
    for row, length in zip(values, kv_lengths):
        row[:length].fill_(1)
        row[length:].fill_(13)
    inputs = {name: tensor.npu() for name, tensor in cpu_inputs.items()}
    metadata = _make_metadata(inputs)
    for mask in (inputs["mask"], _pack_keep(cpu_inputs["mask"]).npu()):
        actual = _run_paged(inputs, mask, metadata)
        torch.testing.assert_close(actual, torch.ones_like(actual), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("masked_first", [False, True])
def test_custom_mask_compiled_kvcache_reads_current_context(masked_first):
    import flash_attn_npu_3 as fa3

    cpu_inputs = _make_inputs(torch.float16)
    inputs = {name: tensor.npu() for name, tensor in cpu_inputs.items()}
    metadata = _make_metadata(inputs)

    torch._dynamo.reset()
    compiled = torch.compile(fa3.flash_attn_with_kvcache, backend="aot_eager", fullgraph=True)

    def run():
        return compiled(
            inputs["query"],
            inputs["key_cache"],
            inputs["value_cache"],
            cache_seqlens=inputs["cache_seqlens"],
            page_table=inputs["page_table"],
            cu_seqlens_q=inputs["cu_seqlens_q"],
            max_seqlen_q=max(Q_LENGTHS),
            scheduler_metadata=metadata,
            return_softmax_lse=True,
        )[0]

    first = cpu_inputs["mask"]
    second = first.clone()
    second[0, :16] = 1
    masks = [None, inputs["mask"], second.npu(), _pack_keep(second).npu(), None]
    if masked_first:
        masks = masks[1:] + [inputs["mask"]]
    expected = []
    for mask in masks:
        with fa3_custom_mask(mask):
            expected.append(_run_paged(inputs, None, metadata))
            torch.testing.assert_close(run(), expected[-1])
    assert not torch.equal(expected[0], expected[1])
    torch.testing.assert_close(run(), _run_paged(inputs, None, metadata))


def test_custom_mask_validates_dtype_and_causal_exclusion():
    dtype = torch.float16
    cpu_inputs = _make_inputs(dtype)
    inputs = {name: tensor.npu() for name, tensor in cpu_inputs.items()}
    metadata = _make_metadata(inputs)
    with pytest.raises(TypeError, match="int8 blocked mask or uint8 packed keep-bits"):
        _run_paged(inputs, inputs["mask"].float(), metadata)
    with pytest.raises(RuntimeError, match="cannot be combined"):
        _run_paged(inputs, inputs["mask"], metadata, causal=True)
    with pytest.raises(RuntimeError, match="2-dimensional"):
        _run_paged(inputs, inputs["mask"].new_zeros((8,), dtype=torch.uint8), metadata)

    if not IS_910:
        return
    args = (
        inputs["query"],
        inputs["key_packed"],
        inputs["value_packed"],
        inputs["cu_seqlens_q"],
        inputs["cu_seqlens_k"],
        max(Q_LENGTHS),
        MAX_KV,
    )
    with pytest.raises(RuntimeError, match="torch.int8"):
        flash_attn_varlen_func(*args, causal=False, attn_mask=inputs["mask"].float())
    with pytest.raises(RuntimeError, match="cannot be combined"):
        flash_attn_varlen_func(*args, causal=True, attn_mask=inputs["mask"])
    with pytest.raises(RuntimeError, match="torch.uint8"):
        flash_attn_varlen_func(*args, causal=False, attn_mask_packed_keep=inputs["mask"])
    with pytest.raises(RuntimeError, match="2-dimensional"):
        flash_attn_varlen_func(
            *args, causal=False, attn_mask_packed_keep=torch.zeros(8, dtype=torch.uint8).npu()
        )


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("max_kv", "q_lengths", "kv_lengths"),
    [(64, (3, 5), (37, 64)), (1040, (40, 48), (777, 1040))],
    ids=["wide", "narrow-nonaligned-stride"],
)
def test_custom_mask_packed_keep_equivalence_and_graph(dtype, max_kv, q_lengths, kv_lengths):
    cpu_inputs = _make_inputs(dtype, max_kv=max_kv, q_lengths=q_lengths, kv_lengths=kv_lengths)
    inputs = {name: tensor.npu() for name, tensor in cpu_inputs.items()}
    mask = inputs["mask"].contiguous()
    packed_cpu = _pack_keep(cpu_inputs["mask"])
    packed = packed_cpu.npu().contiguous()
    expected = _reference(cpu_inputs, cpu_inputs["mask"])
    args = (
        inputs["query"],
        inputs["key_packed"],
        inputs["value_packed"],
        inputs["cu_seqlens_q"],
        inputs["cu_seqlens_k"],
        max(q_lengths),
        max_kv,
    )

    if IS_910:
        for kwargs in (
            {"attn_mask_packed_keep": packed},
            {"attn_mask": mask, "attn_mask_packed_keep": packed},
            {"attn_mask": mask},
        ):
            output = flash_attn_varlen_func(
                *args, softmax_scale=HEAD_SIZE**-0.5, causal=False, **kwargs
            )
            _assert_close(output, expected, dtype)

    metadata = _make_metadata(inputs, max_seqlen_q=max(q_lengths))
    if not IS_910:
        int8_output = _run_paged(inputs, mask, metadata, max_seqlen_q=max(q_lengths))
        _assert_close(int8_output, expected, dtype)
    paged_output = _run_paged(
        inputs,
        None,
        metadata,
        use_mask=False,
        packed_keep=packed,
        max_seqlen_q=max(q_lengths),
    )
    _assert_close(paged_output, expected, dtype)

    static_packed = packed.clone()
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        graph_output = _run_paged(
            inputs,
            None,
            metadata,
            use_mask=False,
            packed_keep=static_packed,
            max_seqlen_q=max(q_lengths),
        )
    graph.replay()
    torch.npu.synchronize()
    baseline_replay = graph_output.cpu().clone()
    _assert_close(graph_output, expected, dtype)

    updated = cpu_inputs["mask"].clone()
    updated[0, 0] = 1
    static_packed.copy_(_pack_keep(updated).npu())
    graph.replay()
    torch.npu.synchronize()
    _assert_close(graph_output, _reference(cpu_inputs, updated), dtype)
    assert not torch.equal(graph_output.cpu(), baseline_replay)

    static_packed.copy_(packed)
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(graph_output.cpu(), baseline_replay)


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.skipif(not IS_910, reason="Only Ascend 910 exposes varlen mask arguments")
@pytest.mark.parametrize("mask_kind", ["int8", "packed"])
@pytest.mark.parametrize("grad_input", ["q", "k", "v"])
def test_custom_mask_rejects_requires_grad(mask_kind, grad_input):
    cpu_inputs = _make_inputs(torch.float16)
    inputs = {name: tensor.npu() for name, tensor in cpu_inputs.items()}
    qkv = {
        "q": inputs["query"],
        "k": inputs["key_packed"],
        "v": inputs["value_packed"],
    }
    qkv[grad_input].requires_grad_()
    mask_kwargs = (
        {"attn_mask": inputs["mask"]}
        if mask_kind == "int8"
        else {"attn_mask_packed_keep": _pack_keep(cpu_inputs["mask"]).npu().contiguous()}
    )
    with pytest.raises(RuntimeError, match="Custom masks only support inference"):
        flash_attn_varlen_func(
            qkv["q"],
            qkv["k"],
            qkv["v"],
            inputs["cu_seqlens_q"],
            inputs["cu_seqlens_k"],
            max(Q_LENGTHS),
            MAX_KV,
            softmax_scale=HEAD_SIZE**-0.5,
            causal=False,
            **mask_kwargs,
        )


def test_custom_mask_none_varlen_backward_regression():
    cpu_inputs = _make_inputs(torch.float16)
    query = cpu_inputs["query"].npu().requires_grad_()
    key = cpu_inputs["key_packed"].npu().requires_grad_()
    value = cpu_inputs["value_packed"].npu().requires_grad_()
    output = flash_attn_varlen_func(
        query,
        key,
        value,
        cpu_inputs["cu_seqlens_q"].npu(),
        cpu_inputs["cu_seqlens_k"].npu(),
        max(Q_LENGTHS),
        MAX_KV,
        softmax_scale=HEAD_SIZE**-0.5,
        causal=False,
    )
    output.sum().backward()
    torch.npu.synchronize()
    for tensor in (query, key, value):
        assert tensor.grad is not None
        assert tensor.grad.shape == tensor.shape
        assert torch.isfinite(tensor.grad.float()).all()


def test_custom_mask_native_forward_routing(monkeypatch):
    native = _native_module()
    cpu = _make_inputs(torch.float16)
    inputs = {name: tensor.npu() for name, tensor in cpu.items()}
    metadata = _make_metadata(inputs)
    plain = Mock(wraps=native.fwd)
    tree = Mock(wraps=native.tree_fwd)
    monkeypatch.setattr(native, "fwd", plain)
    monkeypatch.setattr(native, "tree_fwd", tree)

    _run_paged(inputs, None, metadata)
    _run_paged(inputs, inputs["mask"], metadata)
    _run_paged(inputs, _pack_keep(cpu["mask"]).npu(), metadata)
    _run_paged(inputs, None, metadata)

    assert plain.call_count == tree.call_count == 2
    nargs = 35 if IS_910 else 36
    assert all(len(call.args) == nargs for call in plain.call_args_list)
    blocked, packed = (call.args[nargs : nargs + 2] for call in tree.call_args_list)
    assert blocked[0].dtype == torch.int8 and blocked[1] is None
    assert packed[0] is None and packed[1].dtype == torch.uint8
    with pytest.raises(RuntimeError, match="tree_fwd requires"):
        native.tree_fwd(*plain.call_args.args)


@pytest.mark.skipif(not IS_910, reason="Ascend 910 native fwd signature")
def test_native_fwd_accepts_legacy_35_arguments():
    import inspect

    from flash_attn_npu_3 import flash_attn_npu_interface as api

    cpu_inputs = _make_inputs(torch.float16)
    inputs = {name: tensor.npu() for name, tensor in cpu_inputs.items()}
    args = inspect.signature(api._flash_attn_forward_fake).bind(
        inputs["query"],
        inputs["key_cache"],
        inputs["value_cache"],
        cu_seqlens_q=inputs["cu_seqlens_q"],
        seqused_k=inputs["cache_seqlens"],
        max_seqlen_q=max(Q_LENGTHS),
        page_table=inputs["page_table"],
        softmax_scale=HEAD_SIZE**-0.5,
        layout=0,
    )
    args.apply_defaults()
    assert len(args.arguments) == 35
    actual, _ = api.flash_attn_npu_3.fwd(*args.arguments.values())
    expected = _reference(cpu_inputs, torch.zeros_like(cpu_inputs["mask"]))
    _assert_close(actual, expected, torch.float16)


@pytest.mark.parametrize("packed", [False, True], ids=["int8", "packed"])
def test_custom_mask_metadata_checks_actual_kv_width(packed):
    # The final page has spare capacity on both 910 and 950.
    cpu_inputs = _make_inputs(torch.float16, max_kv=97, kv_lengths=(37, 97))
    inputs = {name: tensor.npu() for name, tensor in cpu_inputs.items()}
    metadata = _make_metadata(inputs)
    mask = _pack_keep(cpu_inputs["mask"]).npu() if packed else inputs["mask"]
    expected = _reference(cpu_inputs, cpu_inputs["mask"])
    _assert_close(_run_paged(inputs, mask, metadata), expected, torch.float16)
    with pytest.raises(RuntimeError, match="width"):
        _run_paged(inputs, mask[:, :-1].contiguous(), metadata)

    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        replay = _run_paged(inputs, mask, metadata)
    graph.replay()
    original = replay.cpu()
    _assert_close(original, expected, torch.float16)
    # 106 exceeds both 97 int8 entries and 13 packed bytes, within the same pages.
    inputs["cache_seqlens"].copy_(torch.tensor([37, 106], dtype=torch.int32).npu())
    graph.replay()
    assert torch.isnan(replay.cpu()).all()
    inputs["cache_seqlens"].copy_(cpu_inputs["cache_seqlens"].npu())
    graph.replay()
    assert torch.equal(replay.cpu(), original)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_custom_mask_rejects_nonpaged_kvcache_metadata(compiled):
    import flash_attn_npu_3 as fa3

    cpu = _make_inputs(torch.float16)
    inputs = {name: tensor.npu() for name, tensor in cpu.items()}
    metadata = get_scheduler_metadata(
        len(Q_LENGTHS),
        max(Q_LENGTHS),
        max(KV_LENGTHS),
        NUM_HEADS,
        NUM_KV_HEADS,
        HEAD_SIZE,
        inputs["cache_seqlens"],
        qkv_dtype=torch.float16,
        cu_seqlens_q=inputs["cu_seqlens_q"],
    )
    args = (inputs["query"], inputs["key_packed"], inputs["value_packed"])
    kwargs = dict(
        cache_seqlens=inputs["cache_seqlens"],
        cu_seqlens_q=inputs["cu_seqlens_q"],
        max_seqlen_q=max(Q_LENGTHS),
        page_table=None,
    )
    forward = flash_attn_with_kvcache
    if compiled:
        forward = torch.compile(fa3.flash_attn_with_kvcache, backend="aot_eager", fullgraph=True)

    # Reuse the same compiled call after switching from no mask to a custom mask.
    unmasked = forward(*args, **kwargs, scheduler_metadata=metadata)
    _assert_close(unmasked, _reference(cpu, torch.zeros_like(cpu["mask"])), torch.float16)
    expected = _reference(cpu, cpu["mask"])
    for mask in (inputs["mask"], _pack_keep(cpu["mask"]).npu()):
        with fa3_custom_mask(mask):
            with pytest.raises(RuntimeError, match="scheduler_metadata with a non-paged KV cache"):
                forward(*args, **kwargs, scheduler_metadata=metadata)
            if not compiled:
                # 950 may generate its own metadata when the caller omits it.
                _assert_close(forward(*args, **kwargs), expected, torch.float16)


@pytest.mark.parametrize("with_metadata", [False, True] if IS_910 else [False])
def test_custom_mask_split_kv_fully_blocked_mean(with_metadata):
    # Unequal split lengths and distinct values expose incorrect per-split weighting.
    kv_length = 1025
    cpu_inputs = _make_inputs(torch.float16, kv_length, q_lengths=(2,), kv_lengths=(kv_length,))
    values = cpu_inputs["value_cache"].view(-1, NUM_KV_HEADS, HEAD_SIZE)
    values[:512].fill_(1)
    values[512:kv_length].fill_(5)
    values[kv_length:].fill_(13)
    cpu_inputs["value_packed"].copy_(values[:kv_length])
    cpu_inputs["mask"].fill_(1)
    cpu_inputs["mask"][0, 512:] = 0  # One partially visible row and one fully blocked row.
    expected = _reference(cpu_inputs, cpu_inputs["mask"])
    inputs = {name: tensor.npu() for name, tensor in cpu_inputs.items()}
    metadata = _make_metadata(inputs, max_seqlen_q=2, num_splits=2) if with_metadata else None
    for mask in (inputs["mask"], _pack_keep(cpu_inputs["mask"]).npu()):
        actual = _run_paged(inputs, mask, metadata, max_seqlen_q=2, num_splits=2)
        torch.testing.assert_close(actual.float().cpu(), expected.float(), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("num_splits", [0, 3], ids=["auto", "three"])
@pytest.mark.parametrize("packed", [False, True], ids=["int8", "packed"])
def test_custom_mask_split_kv_decode(packed, num_splits):
    # A short final split must contribute its actual length only for a fully blocked row.
    lengths = (1025, 1537)
    capacity = 1792
    cpu = _make_inputs(torch.float16, capacity, q_lengths=(1, 1), kv_lengths=lengths)
    cpu["query"].zero_()  # Equal scores for visible tokens.
    values = cpu["value_cache"].view(2, capacity, NUM_KV_HEADS, HEAD_SIZE)
    for row, length in zip(values, lengths):
        row[:512].fill_(1)
        row[512 : length - 1].fill_(5)
        row[length - 1].fill_(9)
        row[length:].fill_(13)
    cpu["value_packed"].copy_(torch.cat([row[:n] for row, n in zip(values, lengths)]))

    # Swap the fully blocked request. Keep only the last token, then both endpoints.
    first = torch.ones_like(cpu["mask"])
    first[1, lengths[1] - 1] = 0
    second = torch.ones_like(first)
    second[0, [0, lengths[0] - 1]] = 0
    expected = [_reference(cpu, mask) for mask in (first, second)]
    masks = [(_pack_keep(mask) if packed else mask).npu() for mask in (first, second)]
    inputs = {name: tensor.npu() for name, tensor in cpu.items()}

    def run(mask, metadata=None):
        return _run_paged(inputs, mask, metadata, max_seqlen_q=1, num_splits=num_splits)

    for mask, ref in zip(masks, expected):
        torch.testing.assert_close(run(mask).float().cpu(), ref, rtol=2e-3, atol=2e-3)

    if not IS_910:
        return  # 950 only schedules Split-KV without precomputed metadata.
    metadata = _make_metadata(inputs, max_seqlen_q=1, num_splits=num_splits)
    static = masks[0].clone()
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        replay = run(static, metadata)
    for i in (0, 1, 0):
        static.copy_(masks[i])
        graph.replay()
        torch.testing.assert_close(replay.float().cpu(), expected[i], rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("empty", [0, 1])
@pytest.mark.parametrize("with_metadata", [False, True] if IS_910 else [False])
@pytest.mark.parametrize(
    "head_size,num_splits",
    [(d, splits) for d in (64, 128) for splits in ((0, 1, 3) if IS_910 else (2, 3))],
)
def test_custom_mask_split_kv_empty_request(
    monkeypatch, empty, head_size, num_splits, with_metadata
):
    # A request with no KV still needs one task to write its output.
    native = _native_module()

    q = torch.zeros((2, 4, head_size), dtype=torch.float16, device="npu")
    k = torch.zeros((16, 128, 1, head_size), dtype=q.dtype, device=q.device)
    v = torch.ones_like(k)
    v[-1, -1].fill_(9)
    lengths = [2048, 2048]
    lengths[empty] = 0
    kwargs = dict(
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32, device=q.device),
        cache_seqlens=torch.tensor(lengths, dtype=torch.int32, device=q.device),
        page_table=torch.arange(16, dtype=torch.int32, device=q.device).repeat(2, 1),
        max_seqlen_q=1,
        num_splits=num_splits,
        return_softmax_lse=True,
    )
    if with_metadata:
        # Produce this once outside any mask context and reuse it for all three calls.
        kwargs["scheduler_metadata"] = get_scheduler_metadata(
            batch_size=2,
            max_seqlen_q=1,
            max_seqlen_k=2048,
            num_heads_q=4,
            num_heads_kv=1,
            headdim=head_size,
            cache_seqlens=kwargs["cache_seqlens"],
            qkv_dtype=q.dtype,
            page_size=128,
            cu_seqlens_q=kwargs["cu_seqlens_q"],
            num_splits=num_splits,
        )
        original_metadata = kwargs["scheduler_metadata"].clone()
    original = native.tree_fwd
    prefilled = torch.empty_like(q)

    def prefill(query, key, value, k_new, v_new, qv, out, *args, **kw):
        return original(query, key, value, k_new, v_new, qv, prefilled.fill_(7), *args, **kw)

    monkeypatch.setattr(native, "tree_fwd", prefill)
    blocked = torch.ones((2, 2048), dtype=torch.int8)
    blocked[:, -1] = 0
    expected = torch.full_like(q, 9)
    expected[empty].zero_()
    for mask in (blocked, _pack_keep(blocked)):
        with fa3_custom_mask(mask.npu()):
            out, lse, *_ = flash_attn_with_kvcache(q, k, v, **kwargs)
        assert out.data_ptr() == prefilled.data_ptr()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        assert torch.isposinf(lse[..., empty]).all()
        torch.testing.assert_close(lse[..., 1 - empty], torch.zeros_like(lse[..., 1 - empty]))

    # Outside the mask context all 2048 keys are visible again. Upstream
    # fixed splits may leave the empty row unwritten, so only read the live row.
    out, lse, *_ = flash_attn_with_kvcache(q, k, v, **kwargs)
    live = 1 - empty
    torch.testing.assert_close(
        out[live], torch.full_like(out[live], 1 + 8 / 2048), rtol=0, atol=2e-3
    )
    torch.testing.assert_close(
        lse[..., live], torch.full_like(lse[..., live], math.log(2048)), rtol=0, atol=1e-5
    )
    if with_metadata:
        assert torch.equal(kwargs["scheduler_metadata"], original_metadata)


@pytest.mark.skipif(not IS_910, reason="910 supports fixed splits with precomputed metadata")
@pytest.mark.parametrize("packed", [False, True], ids=["int8", "packed"])
def test_custom_mask_empty_kv_replay_910(packed):
    # Reuse the same graph while empty requests move between the ends and the middle.
    q_lengths = (1, 2, 3, 1)
    length = 3 * 512  # Exactly three KV tiles for three requested splits.
    first = (0, length, length, 0)
    second = (length, 0, 0, length)
    cpu = _make_inputs(torch.float16, length, q_lengths=q_lengths, kv_lengths=(length,) * 4)
    cpu["query"].zero_()
    values = cpu["value_cache"].view(4, length, NUM_KV_HEADS, HEAD_SIZE)
    values.fill_(1)
    values[:, -1].fill_(9)
    cpu["mask"].fill_(1)
    cpu["mask"][:, -1] = 0
    cpu["cache_seqlens"].copy_(torch.tensor(first, dtype=torch.int32))
    inputs = {name: tensor.npu() for name, tensor in cpu.items()}
    mask = _pack_keep(cpu["mask"]).npu() if packed else inputs["mask"]
    metadata = _make_metadata(inputs, max_seqlen_q=max(q_lengths), num_splits=3)

    def run():
        with fa3_custom_mask(mask):
            return flash_attn_with_kvcache(
                inputs["query"],
                inputs["key_cache"],
                inputs["value_cache"],
                cu_seqlens_q=inputs["cu_seqlens_q"],
                max_seqlen_q=max(q_lengths),
                cache_seqlens=inputs["cache_seqlens"],
                page_table=inputs["page_table"],
                scheduler_metadata=metadata,
                num_splits=3,
                return_softmax_lse=True,
            )

    run()
    graph = torch.npu.NPUGraph()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        out, lse = run()
    for lengths in (first, second, first):
        inputs["cache_seqlens"].copy_(torch.tensor(lengths, dtype=torch.int32, device="npu"))
        metadata.copy_(_make_metadata(inputs, max_seqlen_q=max(q_lengths), num_splits=3))
        out.fill_(7)
        lse.fill_(7)
        graph.replay()
        offset = 0
        for nq, nk in zip(q_lengths, lengths):
            rows = slice(offset, offset + nq)
            torch.testing.assert_close(out[rows], torch.full_like(out[rows], 9 if nk else 0))
            expected_lse = torch.full_like(lse[:, rows], 0 if nk else math.inf)
            torch.testing.assert_close(lse[:, rows], expected_lse)
            offset += nq
