# Copyright (c) 2026, Minghua Shen.

import pytest
import torch

from flash_attn_npu_3 import (
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    get_scheduler_metadata,
)


Q_LENGTHS = (3, 5)
KV_LENGTHS = (37, 64)
NUM_HEADS = 4
NUM_KV_HEADS = 2
HEAD_SIZE = 64
BLOCK_SIZE = 16
MAX_KV = 64


def _make_inputs(dtype):
    generator = torch.Generator().manual_seed(20261210)
    total_q = sum(Q_LENGTHS)
    query = torch.randn(total_q, NUM_HEADS, HEAD_SIZE, generator=generator).to(dtype)
    blocks_per_sequence = MAX_KV // BLOCK_SIZE
    num_blocks = len(Q_LENGTHS) * blocks_per_sequence
    cache_shape = (num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)
    key_cache = torch.randn(cache_shape, generator=generator).to(dtype)
    value_cache = torch.randn(cache_shape, generator=generator).to(dtype)
    page_table = torch.arange(num_blocks, dtype=torch.int32).reshape(
        len(Q_LENGTHS), blocks_per_sequence
    )
    cu_seqlens_q = torch.tensor([0, *torch.tensor(Q_LENGTHS).cumsum(0).tolist()], dtype=torch.int32)
    cu_seqlens_k = torch.tensor(
        [0, *torch.tensor(KV_LENGTHS).cumsum(0).tolist()], dtype=torch.int32
    )
    cache_seqlens = torch.tensor(KV_LENGTHS, dtype=torch.int32)

    key_packed = []
    value_packed = []
    for batch, kv_length in enumerate(KV_LENGTHS):
        block_indices = page_table[batch].long()[:, None] * BLOCK_SIZE
        block_indices = (block_indices + torch.arange(BLOCK_SIZE)[None, :]).flatten()
        flat_key = key_cache.reshape(-1, NUM_KV_HEADS, HEAD_SIZE)
        flat_value = value_cache.reshape(-1, NUM_KV_HEADS, HEAD_SIZE)
        key_packed.append(flat_key[block_indices][:kv_length])
        value_packed.append(flat_value[block_indices][:kv_length])

    mask = torch.zeros(total_q, MAX_KV, dtype=torch.int8)
    for batch, (q_length, kv_length) in enumerate(zip(Q_LENGTHS, KV_LENGTHS)):
        q_start = int(cu_seqlens_q[batch])
        for local_row in range(q_length):
            row = q_start + local_row
            blocked = (torch.arange(kv_length) + 3 * row) % 11 == 0
            mask[row, :kv_length] = blocked.to(torch.int8)
            mask[row, kv_length:] = 1
            mask[row, 0] = 0
    # The custom-mask contract defines a fully blocked row as mean(V).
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
    for batch, (q_length, kv_length) in enumerate(zip(Q_LENGTHS, KV_LENGTHS)):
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


def _make_metadata(inputs):
    return get_scheduler_metadata(
        batch_size=len(Q_LENGTHS),
        max_seqlen_q=max(Q_LENGTHS),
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
    )


def _run_paged(inputs, mask, metadata, *, use_mask=True):
    kwargs = {}
    if use_mask:
        kwargs["attn_mask"] = mask
    return flash_attn_with_kvcache(
        inputs["query"],
        inputs["key_cache"],
        inputs["value_cache"],
        cache_seqlens=inputs["cache_seqlens"],
        page_table=inputs["page_table"],
        cu_seqlens_q=inputs["cu_seqlens_q"],
        max_seqlen_q=max(Q_LENGTHS),
        softmax_scale=HEAD_SIZE**-0.5,
        causal=False,
        scheduler_metadata=metadata,
        return_softmax_lse=True,
        **kwargs,
    )[0]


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

    # mask=None keeps the original unmasked entry point functional.
    zero_mask = torch.zeros_like(cpu_inputs["mask"])
    for batch, (q_length, kv_length) in enumerate(zip(Q_LENGTHS, KV_LENGTHS)):
        q_start = int(cpu_inputs["cu_seqlens_q"][batch])
        zero_mask[q_start : q_start + q_length, kv_length:] = 1
    unmasked_expected = _reference(cpu_inputs, zero_mask)
    unmasked_output = _run_paged(inputs, mask, metadata, use_mask=False)
    _assert_close(unmasked_output, unmasked_expected, dtype)

    # Nonzero poison values beyond each actual KV length must not affect the result.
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

    # Update the captured mask buffer in place, then restore it. No recapture is needed.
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


def test_custom_mask_validates_dtype_and_causal_exclusion():
    dtype = torch.float16
    cpu_inputs = _make_inputs(dtype)
    inputs = {name: tensor.npu() for name, tensor in cpu_inputs.items()}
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
