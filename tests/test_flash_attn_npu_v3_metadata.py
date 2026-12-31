# Copyright (c) 2026, Minghua Shen.
import math

import pytest
import torch
import torch_npu

from flash_attn_npu_3 import (
    flash_attn_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    get_scheduler_metadata,
)
from tests.common.attention_ref import ref_flash_attention_pair
from tests.common.compare import assert_fa_close
from tests.common.test_utils import (
    gather_paged_kv_batch,
    make_padded_varlen_mask,
    make_random_tensor,
    make_varlen_seqlens_with_unused,
)


def _is_ascend910():
    name = torch_npu.npu.get_device_name() if torch_npu.npu.device_count() > 0 else ""
    return "Ascend910" in name


def _is_ascend950():
    name = torch_npu.npu.get_device_name() if torch_npu.npu.device_count() > 0 else ""
    return "Ascend950" in name


WINDOW_SIZE = (-1, -1)
SMALL_RANGE = (-1.0, 1.0)
WIDE_RANGE = (-5.0, 5.0)


def _rand_npu(shape, data_type, value_range):
    low, high = value_range
    return (low + (high - low) * torch.rand(shape)).to(data_type).npu()


def _prefix_sums(lengths):
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    return offsets


def _int32_npu(values):
    return torch.tensor(values, dtype=torch.int32).npu()


def _causal_mask(q_seqlen, kv_seqlen, is_causal):
    if not is_causal:
        return None
    return torch.triu(
        torch.ones(q_seqlen, kv_seqlen),
        diagonal=kv_seqlen - q_seqlen + 1,
    ).bool()


def _band_mask(q_seqlen, kv_seqlen, window_size_left, window_size_right):
    pre_token = kv_seqlen - q_seqlen - window_size_left
    next_token = kv_seqlen - q_seqlen + window_size_right
    rows = torch.arange(q_seqlen).unsqueeze(1)
    cols = torch.arange(kv_seqlen).unsqueeze(0)
    diag = cols - rows
    # A negative window side is unbounded, including after normalization.
    blocked = torch.zeros((q_seqlen, kv_seqlen), dtype=torch.bool)
    if window_size_left >= 0:
        blocked |= diag < pre_token
    if window_size_right >= 0:
        blocked |= diag > next_token
    return blocked


def _attn_mask(q_seqlen, kv_seqlen, is_causal, window_size):
    # Mirrors the window normalization in the C++ host/metadata paths.
    window_left, window_right = window_size
    if kv_seqlen > 0 and window_left >= kv_seqlen - 1:
        window_left = -1
    if q_seqlen > 0 and window_right >= q_seqlen - 1:
        window_right = -1
    if is_causal:
        window_right = 0
    causal_golden = window_left < 0 and window_right == 0
    local_golden = (window_left >= 0 or window_right >= 0) and not causal_golden
    if causal_golden:
        return _causal_mask(q_seqlen, kv_seqlen, True)
    if local_golden:
        return _band_mask(q_seqlen, kv_seqlen, window_left, window_right)
    return None


@pytest.mark.parametrize(
    "q_seqlen,kv_seqlen,window",
    [
        (63, 2500, (255, 63)),
        (64, 2500, (255, 63)),
        (32, 8064, (1023, 31)),
        (65, 2500, (255, 63)),
        (63, 2500, (-1, 17)),
        (63, 2500, (255, -1)),
    ],
)
def test_local_reference_unbounded_sides(q_seqlen, kv_seqlen, window):
    rows = torch.arange(q_seqlen).unsqueeze(1)
    cols = torch.arange(kv_seqlen).unsqueeze(0)
    center = rows + kv_seqlen - q_seqlen
    expected = torch.zeros((q_seqlen, kv_seqlen), dtype=torch.bool)
    if window[0] >= 0:
        expected |= cols < center - window[0]
    if window[1] >= 0:
        expected |= cols > center + window[1]
    assert torch.equal(_attn_mask(q_seqlen, kv_seqlen, False, window), expected)


def _metadata(
    *,
    batch_size,
    q_seqlen,
    kv_seqlen,
    num_heads,
    kv_heads,
    head_size,
    data_type,
    cache_seqlens,
    cu_seqlens_q=None,
    page_size=None,
    is_causal=False,
    window_size=WINDOW_SIZE,
    softcap=0.0,
    num_splits=0,
    max_seqlen_k_new=0,
):
    return get_scheduler_metadata(
        batch_size=batch_size,
        max_seqlen_q=q_seqlen,
        max_seqlen_k=kv_seqlen,
        num_heads_q=num_heads,
        num_heads_kv=kv_heads,
        headdim=head_size,
        cu_seqlens_q=cu_seqlens_q,
        cache_seqlens=cache_seqlens,
        qkv_dtype=data_type,
        page_size=page_size,
        causal=is_causal,
        window_size=window_size,
        has_softcap=softcap > 0.0,
        num_splits=num_splits,
        max_seqlen_k_new=max_seqlen_k_new,
        sm_margin=0,
    )


def _make_paged_cache(batch_size, kv_seqlen, kv_heads, head_size, block_size, data_type):
    max_blocks_per_seq = (kv_seqlen + block_size - 1) // block_size
    num_blocks = batch_size * max_blocks_per_seq
    key_cache = make_random_tensor(
        (num_blocks, block_size, kv_heads, head_size), data_type, device="npu"
    )
    value_cache = make_random_tensor(
        (num_blocks, block_size, kv_heads, head_size), data_type, device="npu"
    )
    page_table = (
        torch.arange(num_blocks, dtype=torch.int32).reshape(batch_size, max_blocks_per_seq).npu()
    )
    return key_cache, value_cache, page_table


def _paged_kv_for_batch(
    key_cache_cpu, value_cache_cpu, page_table_cpu, batch_idx, kv_seqlen, block_size
):
    key_blocks = []
    value_blocks = []
    page_row = page_table_cpu[batch_idx]
    for pos in range(kv_seqlen):
        block_number = int(page_row[pos // block_size])
        block_offset = pos % block_size
        key_blocks.append(key_cache_cpu[block_number, block_offset])
        value_blocks.append(value_cache_cpu[block_number, block_offset])
    return torch.stack(key_blocks, dim=0), torch.stack(value_blocks, dim=0)


@pytest.mark.parametrize("data_type", [torch.float16, torch.bfloat16])
def test_d512_append_kv_metadata_matches_direct(data_type):
    if not _is_ascend910():
        pytest.skip("D=512 append-KV metadata test requires Ascend910")

    torch.manual_seed(2026)
    batch_size = 1
    q_seqlen = 8
    old_len = 512
    new_len = 256
    num_heads = 16
    kv_heads = 2
    head_size = 512
    block_size = 128
    max_blocks = (old_len + new_len) // block_size

    q = _rand_npu((q_seqlen, num_heads, head_size), data_type, WIDE_RANGE)
    cu_seqlens_q = _int32_npu([0, q_seqlen])
    cache_seqlens = _int32_npu([old_len])
    page_table = torch.arange(max_blocks, dtype=torch.int32).reshape(1, max_blocks).npu()
    key_cache = _rand_npu((max_blocks, block_size, kv_heads, head_size), data_type, WIDE_RANGE)
    value_cache = _rand_npu((max_blocks, block_size, kv_heads, head_size), data_type, WIDE_RANGE)
    k_new = _rand_npu((batch_size, new_len, kv_heads, head_size), data_type, WIDE_RANGE)
    v_new = _rand_npu((batch_size, new_len, kv_heads, head_size), data_type, WIDE_RANGE)

    metadata = _metadata(
        batch_size=batch_size,
        q_seqlen=q_seqlen,
        kv_seqlen=old_len + new_len,
        num_heads=num_heads,
        kv_heads=kv_heads,
        head_size=head_size,
        data_type=data_type,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        page_size=block_size,
        is_causal=True,
        max_seqlen_k_new=new_len,
    )

    outputs = []
    caches = []
    for scheduler_metadata in (None, metadata):
        key_cache_run = key_cache.clone()
        value_cache_run = value_cache.clone()
        out = flash_attn_with_kvcache(
            q,
            key_cache_run,
            value_cache_run,
            k=k_new,
            v=v_new,
            cache_seqlens=cache_seqlens,
            page_table=page_table,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=q_seqlen,
            causal=True,
            scheduler_metadata=scheduler_metadata,
        )
        outputs.append(out)
        caches.append((key_cache_run, value_cache_run))

    assert torch.equal(outputs[0], outputs[1])
    assert torch.equal(caches[0][0], caches[1][0])
    assert torch.equal(caches[0][1], caches[1][1])


def _assert_bsnd_matches_ref(
    output_npu,
    softmax_lse_npu,
    query,
    kv_batched,
    *,
    batch_size,
    q_seqlen,
    num_heads,
    head_size,
    scale,
    data_type,
    is_causal,
    window_size=WINDOW_SIZE,
    softcap=0.0,
):
    query_cpu = query.detach().cpu()
    key_cpu, value_cpu = kv_batched
    golden_out_ref, golden_lse_ref, golden_out_pt, golden_lse_pt = ref_flash_attention_pair(
        query_cpu,
        key_cpu,
        value_cpu,
        scale,
        _attn_mask(q_seqlen, key_cpu.shape[1], is_causal, window_size),
        data_type,
        softcap=softcap,
    )

    assert_fa_close(output_npu, golden_out_ref, golden_out_pt, softcap=softcap, name="out")
    if softmax_lse_npu is not None:
        assert_fa_close(
            softmax_lse_npu, golden_lse_ref, golden_lse_pt, softcap=softcap, name="softmax_lse"
        )


def _assert_tnd_matches_ref(
    output_npu,
    softmax_lse_npu,
    query,
    kv_batched,
    *,
    q_offsets,
    batch_size,
    num_heads,
    head_size,
    scale,
    data_type,
    is_causal,
    window_size=WINDOW_SIZE,
    softcap=0.0,
):
    query_cpu = query.detach().cpu().reshape(batch_size, q_offsets[1], num_heads, head_size)
    key_cpu, value_cpu = kv_batched
    key_cpu = key_cpu.reshape(batch_size, key_cpu.shape[1], key_cpu.shape[2], key_cpu.shape[3])
    value_cpu = value_cpu.reshape_as(key_cpu)
    mask = _attn_mask(q_offsets[1], key_cpu.shape[1], is_causal, window_size)
    golden_out_ref, golden_lse_batched_ref, golden_out_pt, golden_lse_batched_pt = (
        ref_flash_attention_pair(
            query_cpu, key_cpu, value_cpu, scale, mask, data_type, softcap=softcap
        )
    )
    golden_out_ref = golden_out_ref.reshape(q_offsets[-1], num_heads, head_size)
    golden_out_pt = golden_out_pt.reshape(q_offsets[-1], num_heads, head_size)
    golden_lse_ref = golden_lse_batched_ref.permute(1, 0, 2).reshape(num_heads, q_offsets[-1])
    golden_lse_pt = golden_lse_batched_pt.permute(1, 0, 2).reshape(num_heads, q_offsets[-1])

    assert_fa_close(output_npu, golden_out_ref, golden_out_pt, softcap=softcap, name="out")
    if softmax_lse_npu is not None:
        assert_fa_close(
            softmax_lse_npu, golden_lse_ref, golden_lse_pt, softcap=softcap, name="softmax_lse"
        )


FLASH_ATTN_FUNC_CASES = [
    # data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal
    (torch.bfloat16, 1, 1, 1, 1024, 1024, 128, False),
    (torch.bfloat16, 2, 4, 4, 1024, 1024, 128, True),
    (torch.float16, 7, 1, 1, 512, 512, 128, False),
]


FLASH_ATTN_VARLEN_CASES = [
    # data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal
    (torch.bfloat16, 1, 1, 1, 512, 1024, 128, True),
    (torch.bfloat16, 2, 4, 4, 1024, 1024, 128, False),
    (torch.float16, 7, 5, 1, 512, 512, 128, True),
    (torch.bfloat16, 5, 4, 4, 512, 512, 128, True),
    (torch.float16, 7, 5, 1, 777, 888, 192, False),
    (torch.bfloat16, 1, 1, 1, 7777, 8192, 64, True),
    # D=512 dense varlen-KV uses cu_seqlens_k, matching the supported <=256 path.
    (torch.float16, 1, 8, 2, 16, 1024, 512, True),
    (torch.bfloat16, 1, 8, 2, 16, 1024, 512, False),
]


KV_CACHE_BSND_CASES = [
    # data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, block_size, is_causal
    (torch.bfloat16, 1, 1, 1, 1024, 1024, 128, 128, False),
    (torch.bfloat16, 5, 4, 4, 1024, 1024, 128, 128, True),
    (torch.bfloat16, 1, 1, 1, 2048, 2048, 128, 128, False),
]


KV_CACHE_TND_CASES = [
    # data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, block_size, is_causal
    (torch.bfloat16, 5, 4, 4, 1024, 1024, 128, 128, True),
    (torch.bfloat16, 5, 4, 4, 512, 512, 128, 128, True),
]


KV_CACHE_FLASH_DECODE_CASES = [
    # data_type, q_seqlen, num_heads, head_size, num_splits, is_causal, softcap, new_length
    # Existing idle-core decode coverage.
    (torch.bfloat16, 1, 1, 128, 0, False, 0.0, 0),
    # Reported 24-AIC failures.
    (torch.float16, 8, 1, 64, 2, False, 0.0, 0),
    (torch.bfloat16, 8, 1, 64, 2, False, 0.0, 0),
    (torch.float16, 4, 2, 64, 2, False, 30.0, 0),
    (torch.bfloat16, 4, 2, 64, 2, False, 30.0, 0),
    # Auto/no-split controls and Q/G/D boundaries.
    (torch.float16, 8, 1, 64, 0, False, 0.0, 0),
    (torch.bfloat16, 8, 1, 64, 0, False, 0.0, 0),
    (torch.float16, 8, 1, 64, 1, False, 0.0, 0),
    (torch.bfloat16, 8, 1, 64, 1, False, 0.0, 0),
    (torch.float16, 16, 8, 256, 2, True, 0.0, 0),
    (torch.bfloat16, 16, 8, 256, 2, True, 0.0, 0),
    (torch.float16, 9, 8, 128, 0, False, 30.0, 0),
    (torch.bfloat16, 9, 8, 128, 0, False, 30.0, 0),
    # Append-KV coverage, including a partial S2 block.
    (torch.float16, 8, 1, 64, 0, False, 0.0, 128),
    (torch.bfloat16, 8, 1, 64, 0, False, 0.0, 128),
    (torch.float16, 8, 1, 64, 1, False, 0.0, 128),
    (torch.bfloat16, 8, 1, 64, 1, False, 0.0, 128),
    (torch.float16, 8, 1, 64, 2, False, 0.0, 128),
    (torch.bfloat16, 8, 1, 64, 2, False, 0.0, 128),
    (torch.float16, 4, 2, 64, 2, True, 0.0, 513),
    (torch.bfloat16, 4, 2, 64, 2, True, 0.0, 513),
]


KV_CACHE_FD_CONSTANT_CASES = [
    # data_type, num_splits; Q=K=0, V=-80, Sk=1024 gives an exact O/LSE oracle.
    (torch.float16, 0),
    (torch.bfloat16, 0),
    (torch.float16, 1),
    (torch.bfloat16, 1),
    (torch.float16, 2),
    (torch.bfloat16, 2),
]


@pytest.fixture
def metadata_spy(monkeypatch):
    """Spy on _get_scheduler_metadata_op to prove the training interfaces route
    through the AICPU scheduler-metadata path internally (official flash-attn
    only exposes scheduler_metadata on flash_attn_with_kvcache)."""
    from flash_attn_npu_3 import flash_attn_npu_interface as interface

    calls = []
    original = interface._get_scheduler_metadata_op

    def _spy(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(interface, "_get_scheduler_metadata_op", _spy)
    return calls


@pytest.fixture
def metadata_spy_950(monkeypatch):
    """Ascend 950 版本的 metadata_spy：950 走 flash_attn_npu_interface_950。"""
    from flash_attn_npu_3 import flash_attn_npu_interface_950 as interface

    calls = []
    original = interface._get_scheduler_metadata_op

    def _spy(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(interface, "_get_scheduler_metadata_op", _spy)
    return calls


@pytest.mark.golden_api("flash_attn_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal",
    FLASH_ATTN_FUNC_CASES,
)
@pytest.mark.skipif(not _is_ascend910(), reason="Ascend910 only")
def test_flash_attn_func_metadata_bsnd(
    data_type,
    batch_size,
    num_heads,
    kv_heads,
    q_seqlen,
    kv_seqlen,
    head_size,
    is_causal,
    metadata_spy,
):
    query = make_random_tensor(
        (batch_size, q_seqlen, num_heads, head_size), data_type, device="npu"
    )
    key = make_random_tensor((batch_size, kv_seqlen, kv_heads, head_size), data_type, device="npu")
    value = make_random_tensor(
        (batch_size, kv_seqlen, kv_heads, head_size), data_type, device="npu"
    )
    scale = 1.0 / (head_size**0.5)

    output_npu, softmax_lse_npu = flash_attn_func(
        query,
        key,
        value,
        softmax_scale=scale,
        causal=is_causal,
        window_size=WINDOW_SIZE,
        num_splits=1,
        return_attn_probs=True,
    )
    assert len(metadata_spy) == 1

    key_cpu = key.detach().cpu()
    value_cpu = value.detach().cpu()
    _assert_bsnd_matches_ref(
        output_npu,
        softmax_lse_npu,
        query,
        (key_cpu, value_cpu),
        batch_size=batch_size,
        q_seqlen=q_seqlen,
        num_heads=num_heads,
        head_size=head_size,
        scale=scale,
        data_type=data_type,
        is_causal=is_causal,
    )


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal",
    FLASH_ATTN_VARLEN_CASES,
)
@pytest.mark.skipif(not _is_ascend910(), reason="Ascend910 only")
@pytest.mark.parametrize("add_unused_qkv", [False, True])
def test_flash_attn_varlen_func_metadata_tnd(
    data_type,
    batch_size,
    num_heads,
    kv_heads,
    q_seqlen,
    kv_seqlen,
    head_size,
    is_causal,
    metadata_spy,
    add_unused_qkv,
    monkeypatch,
):
    if add_unused_qkv:
        q_lengths, kv_lengths, used_q_lengths, used_k_lengths = make_varlen_seqlens_with_unused(
            batch_size, q_seqlen, kv_seqlen, is_causal
        )
    else:
        q_lengths = used_q_lengths = [q_seqlen] * batch_size
        kv_lengths = used_k_lengths = [kv_seqlen] * batch_size
    q_offsets = _prefix_sums(q_lengths)
    kv_offsets = _prefix_sums(kv_lengths)
    cu_seqlens_q = _int32_npu(q_offsets)
    cu_seqlens_k = _int32_npu(kv_offsets)

    seqused_q = _int32_npu(used_q_lengths) if add_unused_qkv else None
    seqused_k = _int32_npu(used_k_lengths) if add_unused_qkv else None

    query = make_random_tensor((q_offsets[-1], num_heads, head_size), data_type, device="npu")
    key = make_random_tensor((kv_offsets[-1], kv_heads, head_size), data_type, device="npu")
    value = make_random_tensor((kv_offsets[-1], kv_heads, head_size), data_type, device="npu")
    scale = 1.0 / (head_size**0.5)

    output_npu = flash_attn_varlen_func(
        query,
        key,
        value,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        max_seqlen_q=q_seqlen,
        max_seqlen_k=kv_seqlen,
        softmax_scale=scale,
        causal=is_causal,
        window_size=WINDOW_SIZE,
        num_splits=1,
    )
    assert len(metadata_spy) == 1

    if add_unused_qkv:
        from flash_attn_npu_3 import flash_attn_npu_interface as interface

        # v3 has no public metadata-disable flag; bypass generation for this call.
        with monkeypatch.context() as patch:
            patch.setattr(interface, "_get_scheduler_metadata_op", lambda *args, **kwargs: None)
            output_eager = flash_attn_varlen_func(
                query,
                key,
                value,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                seqused_q=seqused_q,
                seqused_k=seqused_k,
                max_seqlen_q=q_seqlen,
                max_seqlen_k=kv_seqlen,
                softmax_scale=scale,
                causal=is_causal,
                window_size=WINDOW_SIZE,
                num_splits=1,
            )
        assert len(metadata_spy) == 1

    # Physical offsets come from allocated lengths; compare only used prefixes.
    for batch_idx in range(batch_size):
        q_start, k_start = q_offsets[batch_idx], kv_offsets[batch_idx]
        used_q, used_k = used_q_lengths[batch_idx], used_k_lengths[batch_idx]
        output_batch = output_npu[q_start : q_start + used_q]
        if add_unused_qkv:
            torch.testing.assert_close(output_batch, output_eager[q_start : q_start + used_q])
        _assert_tnd_matches_ref(
            output_batch,
            None,
            query[q_start : q_start + used_q],
            (
                key[k_start : k_start + used_k].detach().cpu().unsqueeze(0),
                value[k_start : k_start + used_k].detach().cpu().unsqueeze(0),
            ),
            q_offsets=[0, used_q],
            batch_size=1,
            num_heads=num_heads,
            head_size=head_size,
            scale=scale,
            data_type=data_type,
            is_causal=is_causal,
        )


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, block_size, is_causal",
    KV_CACHE_BSND_CASES,
)
@pytest.mark.skipif(not _is_ascend910(), reason="Ascend910 only")
def test_flash_attn_kvcache_metadata_bsnd(
    data_type,
    batch_size,
    num_heads,
    kv_heads,
    q_seqlen,
    kv_seqlen,
    head_size,
    block_size,
    is_causal,
):
    query = make_random_tensor(
        (batch_size, q_seqlen, num_heads, head_size), data_type, device="npu"
    )
    key_cache, value_cache, page_table = _make_paged_cache(
        batch_size, kv_seqlen, kv_heads, head_size, block_size, data_type
    )
    cache_seqlens = _int32_npu([kv_seqlen] * batch_size)
    scale = 1.0 / (head_size**0.5)

    scheduler_metadata = _metadata(
        batch_size=batch_size,
        q_seqlen=q_seqlen,
        kv_seqlen=kv_seqlen,
        num_heads=num_heads,
        kv_heads=kv_heads,
        head_size=head_size,
        cu_seqlens_q=None,
        cache_seqlens=cache_seqlens,
        data_type=data_type,
        page_size=block_size,
        is_causal=is_causal,
    )
    output_npu, softmax_lse_npu, *_ = flash_attn_with_kvcache(
        query,
        key_cache,
        value_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        max_seqlen_q=q_seqlen,
        softmax_scale=None,
        causal=is_causal,
        window_size=WINDOW_SIZE,
        rotary_interleaved=False,
        scheduler_metadata=scheduler_metadata,
        num_splits=0,
        return_softmax_lse=True,
    )

    key_cache_cpu = key_cache.detach().cpu()
    value_cache_cpu = value_cache.detach().cpu()
    page_table_cpu = page_table.cpu()
    _assert_bsnd_matches_ref(
        output_npu,
        softmax_lse_npu,
        query,
        gather_paged_kv_batch(
            key_cache_cpu, value_cache_cpu, page_table_cpu, kv_seqlen, block_size
        ),
        batch_size=batch_size,
        q_seqlen=q_seqlen,
        num_heads=num_heads,
        head_size=head_size,
        scale=scale,
        data_type=data_type,
        is_causal=is_causal,
    )


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, block_size, is_causal",
    KV_CACHE_TND_CASES,
)
@pytest.mark.skipif(not _is_ascend910(), reason="Ascend910 only")
def test_flash_attn_kvcache_metadata_tnd(
    data_type,
    batch_size,
    num_heads,
    kv_heads,
    q_seqlen,
    kv_seqlen,
    head_size,
    block_size,
    is_causal,
):
    q_lengths = [q_seqlen] * batch_size
    q_offsets = _prefix_sums(q_lengths)
    cache_seqlens = _int32_npu([kv_seqlen] * batch_size)
    cu_seqlens_q = _int32_npu(q_offsets)

    query = make_random_tensor((q_offsets[-1], num_heads, head_size), data_type, device="npu")
    key_cache, value_cache, page_table = _make_paged_cache(
        batch_size, kv_seqlen, kv_heads, head_size, block_size, data_type
    )
    scale = 1.0 / (head_size**0.5)

    scheduler_metadata = _metadata(
        batch_size=batch_size,
        q_seqlen=q_seqlen,
        kv_seqlen=kv_seqlen,
        num_heads=num_heads,
        kv_heads=kv_heads,
        head_size=head_size,
        cu_seqlens_q=cu_seqlens_q,
        cache_seqlens=cache_seqlens,
        data_type=data_type,
        page_size=block_size,
        is_causal=is_causal,
    )
    output_npu, softmax_lse_npu, *_ = flash_attn_with_kvcache(
        query,
        key_cache,
        value_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=q_seqlen,
        softmax_scale=None,
        causal=is_causal,
        window_size=WINDOW_SIZE,
        rotary_interleaved=False,
        scheduler_metadata=scheduler_metadata,
        num_splits=0,
        return_softmax_lse=True,
    )

    key_cache_cpu = key_cache.detach().cpu()
    value_cache_cpu = value_cache.detach().cpu()
    page_table_cpu = page_table.cpu()
    _assert_tnd_matches_ref(
        output_npu,
        softmax_lse_npu,
        query,
        gather_paged_kv_batch(
            key_cache_cpu, value_cache_cpu, page_table_cpu, kv_seqlen, block_size
        ),
        q_offsets=q_offsets,
        batch_size=batch_size,
        num_heads=num_heads,
        head_size=head_size,
        scale=scale,
        data_type=data_type,
        is_causal=is_causal,
    )


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize(
    "data_type, q_seqlen, num_heads, head_size, num_splits, is_causal, softcap, new_length",
    KV_CACHE_FLASH_DECODE_CASES,
)
@pytest.mark.skipif(not _is_ascend910(), reason="Ascend910 only")
def test_flash_attn_kvcache_metadata_flash_decode(
    data_type,
    q_seqlen,
    num_heads,
    head_size,
    num_splits,
    is_causal,
    softcap,
    new_length,
):
    """Check both scheduling paths against golden, with identical fresh caches."""
    old_length, block_size = 1024, 128
    total_length = old_length + new_length
    capacity = ((total_length + block_size - 1) // block_size) * block_size
    query = _rand_npu((q_seqlen, num_heads, head_size), data_type, SMALL_RANGE)
    key_cache = _rand_npu(
        (capacity // block_size, block_size, 1, head_size), data_type, SMALL_RANGE
    )
    value_cache = _rand_npu(key_cache.shape, data_type, WIDE_RANGE)
    page_table = _int32_npu(list(range(capacity // block_size))).reshape(1, -1)
    cu_seqlens_q = _int32_npu([0, q_seqlen])
    cache_seqlens = _int32_npu([old_length])
    k_new = _rand_npu((1, new_length, 1, head_size), data_type, SMALL_RANGE) if new_length else None
    v_new = _rand_npu((1, new_length, 1, head_size), data_type, WIDE_RANGE) if new_length else None
    key_ref = key_cache.cpu().reshape(1, capacity, 1, head_size).clone()
    value_ref = value_cache.cpu().reshape_as(key_ref).clone()
    if new_length:
        key_ref[:, old_length:total_length] = k_new.cpu()
        value_ref[:, old_length:total_length] = v_new.cpu()
    scale = head_size**-0.5

    for use_metadata in (False, True):
        metadata = (
            _metadata(
                batch_size=1,
                q_seqlen=q_seqlen,
                kv_seqlen=capacity,
                num_heads=num_heads,
                kv_heads=1,
                head_size=head_size,
                cache_seqlens=cache_seqlens,
                data_type=data_type,
                cu_seqlens_q=cu_seqlens_q,
                page_size=block_size,
                is_causal=is_causal,
                softcap=softcap,
                num_splits=num_splits,
                max_seqlen_k_new=new_length,
            )
            if use_metadata
            else None
        )
        keys, values = key_cache.clone(), value_cache.clone()
        output, lse, *_ = flash_attn_with_kvcache(
            query,
            keys,
            values,
            k=k_new,
            v=v_new,
            cache_seqlens=cache_seqlens,
            page_table=page_table,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=q_seqlen,
            softmax_scale=scale,
            causal=is_causal,
            softcap=softcap,
            num_splits=num_splits,
            scheduler_metadata=metadata,
            return_softmax_lse=True,
        )
        _assert_bsnd_matches_ref(
            output.reshape(1, q_seqlen, num_heads, head_size),
            lse.reshape(1, num_heads, q_seqlen),
            query.reshape(1, q_seqlen, num_heads, head_size),
            (key_ref[:, :total_length], value_ref[:, :total_length]),
            batch_size=1,
            q_seqlen=q_seqlen,
            num_heads=num_heads,
            head_size=head_size,
            scale=scale,
            data_type=data_type,
            is_causal=is_causal,
            softcap=softcap,
        )
        if new_length:
            # Appending must update the cache without changing its old prefix
            # or unused capacity. Each scheduling path starts with its own copy.
            torch.testing.assert_close(keys.cpu().reshape_as(key_ref), key_ref, rtol=0, atol=0)
            torch.testing.assert_close(
                values.cpu().reshape_as(value_ref), value_ref, rtol=0, atol=0
            )


@pytest.mark.skipif(not _is_ascend950(), reason="Ascend950 only")
@pytest.mark.parametrize("num_heads,kv_heads", [(0, 1), (3, 0)])
def test_950_metadata_rejects_zero_heads(num_heads, kv_heads):
    with pytest.raises(RuntimeError, match="heads in query and key/value must be positive"):
        get_scheduler_metadata(
            batch_size=1,
            max_seqlen_q=8,
            max_seqlen_k=8,
            num_heads_q=num_heads,
            num_heads_kv=kv_heads,
            headdim=64,
            cache_seqlens=_int32_npu([8]),
        )


@pytest.mark.skipif(not _is_ascend910(), reason="Ascend910 only")
@pytest.mark.parametrize("paged,varlen_q", [(False, False), (True, False), (False, True)])
def test_kvcache_rejects_unsupported_split_layout(paged, varlen_q):
    q = torch.zeros((1, 200, 3, 1), dtype=torch.bfloat16, device="npu")
    k = torch.zeros((1, 128 if paged else 32, 1, 1), dtype=q.dtype, device=q.device)
    v = torch.zeros_like(k)
    table = _int32_npu([[0]]) if paged else None
    kwargs = dict(
        cache_seqlens=_int32_npu([32]),
        cu_seqlens_q=_int32_npu([0, 200]) if varlen_q else None,
        window_size=(0, 1),
        num_splits=5,
    )
    message = "num_splits>1 currently requires paged KV cache and varlen-q"
    with pytest.raises(RuntimeError, match=message):
        flash_attn_with_kvcache(
            q[0] if varlen_q else q,
            k,
            v,
            page_table=table,
            max_seqlen_q=200 if varlen_q else None,
            **kwargs,
        )
    with pytest.raises(RuntimeError, match=message):
        get_scheduler_metadata(
            batch_size=1,
            max_seqlen_q=200,
            max_seqlen_k=k.size(1),
            num_heads_q=3,
            num_heads_kv=1,
            headdim=1,
            page_size=128 if paged else None,
            **kwargs,
        )


@pytest.mark.parametrize("data_type, num_splits", KV_CACHE_FD_CONSTANT_CASES)
@pytest.mark.skipif(not _is_ascend910(), reason="Ascend910 only")
def test_flash_attn_kvcache_metadata_fd_constant_value(data_type, num_splits):
    """Exact uniform-attention oracle for unwritten O / log(2) LSE regressions."""
    sq, sk, dim, page_size = 8, 1024, 64, 128
    query = torch.zeros((sq, 1, dim), dtype=data_type, device="npu")
    keys = torch.zeros((sk // page_size, page_size, 1, dim), dtype=data_type, device="npu")
    values = torch.full_like(keys, -80)
    lengths = _int32_npu([sk])
    cu = _int32_npu([0, sq])
    table = _int32_npu(list(range(sk // page_size))).reshape(1, -1)
    metadata = _metadata(
        batch_size=1,
        q_seqlen=sq,
        kv_seqlen=sk,
        num_heads=1,
        kv_heads=1,
        head_size=dim,
        cache_seqlens=lengths,
        data_type=data_type,
        cu_seqlens_q=cu,
        page_size=page_size,
        num_splits=num_splits,
    )
    output, lse, *_ = flash_attn_with_kvcache(
        query,
        keys,
        values,
        cache_seqlens=lengths,
        page_table=table,
        cu_seqlens_q=cu,
        max_seqlen_q=sq,
        num_splits=num_splits,
        scheduler_metadata=metadata,
        return_softmax_lse=True,
    )
    # P=1/1024 and V=-80 are exactly representable in both low-precision types.
    torch.testing.assert_close(
        output.cpu(), torch.full((sq, 1, dim), -80, dtype=data_type), rtol=0, atol=0
    )
    expected_lse = torch.full((1, sq), torch.tensor(float(sk)).log().item())
    torch.testing.assert_close(lse.cpu(), expected_lse, rtol=0, atol=1e-6)


FLASH_ATTN_FUNC_SWA_CASES = [
    # data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal, window_size
    (torch.bfloat16, 2, 4, 4, 1024, 1024, 128, False, (256, 256)),
    (torch.bfloat16, 2, 4, 2, 1024, 1024, 128, True, (512, -1)),
    (torch.float16, 1, 2, 1, 777, 1024, 64, False, (300, 0)),
]


FLASH_ATTN_FUNC_SOFTCAP_CASES = [
    # data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal, softcap, softmax_scale
    (torch.bfloat16, 2, 4, 4, 1024, 1024, 128, True, 30.0, None),
    (torch.bfloat16, 2, 4, 4, 512, 512, 128, False, 0.0, 0.05),
    (torch.float16, 1, 2, 2, 512, 512, 128, True, 50.0, 0.06),
]


FLASH_ATTN_VARLEN_SWA_CASES = [
    # data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal, window_size
    (torch.bfloat16, 3, 4, 2, 512, 768, 128, False, (200, 200)),
    (torch.bfloat16, 2, 4, 4, 1024, 1024, 128, True, (511, -1)),
    (torch.float16, 2, 4, 4, 512, 512, 128, True, (128, -1)),
]


KV_CACHE_SWA_SOFTCAP_CASES = [
    # data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, block_size, is_causal, window_size, softcap
    (torch.bfloat16, 2, 4, 4, 512, 1024, 128, 128, False, (256, 256), 0.0),
    (torch.bfloat16, 2, 4, 4, 512, 1024, 128, 128, True, (300, -1), 0.0),
    (torch.bfloat16, 2, 4, 2, 128, 1024, 128, 128, True, (-1, -1), 30.0),
    (torch.float16, 1, 2, 1, 256, 512, 128, 128, False, (128, 128), 50.0),
]


KV_CACHE_PAGED_SHORT_KV_WINDOW_CASES = [
    (torch.float16, 2, 4, 2, 15, 2, 8, 128, False, (3, 2), 2.0),
    (torch.float16, 2, 4, 4, 9, 2, 64, 128, True, (3, 2), 2.0),
]


@pytest.mark.golden_api("flash_attn_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal, window_size",
    FLASH_ATTN_FUNC_SWA_CASES,
)
@pytest.mark.skipif(not _is_ascend910(), reason="Ascend910 only")
def test_flash_attn_func_metadata_swa(
    data_type,
    batch_size,
    num_heads,
    kv_heads,
    q_seqlen,
    kv_seqlen,
    head_size,
    is_causal,
    window_size,
    metadata_spy,
):
    query = make_random_tensor(
        (batch_size, q_seqlen, num_heads, head_size), data_type, device="npu"
    )
    key = make_random_tensor((batch_size, kv_seqlen, kv_heads, head_size), data_type, device="npu")
    value = make_random_tensor(
        (batch_size, kv_seqlen, kv_heads, head_size), data_type, device="npu"
    )
    scale = 1.0 / (head_size**0.5)

    output_npu, softmax_lse_npu = flash_attn_func(
        query,
        key,
        value,
        softmax_scale=scale,
        causal=is_causal,
        window_size=window_size,
        num_splits=1,
        return_attn_probs=True,
    )
    assert len(metadata_spy) == 1

    key_cpu = key.detach().cpu()
    value_cpu = value.detach().cpu()
    _assert_bsnd_matches_ref(
        output_npu,
        softmax_lse_npu,
        query,
        (key_cpu, value_cpu),
        batch_size=batch_size,
        q_seqlen=q_seqlen,
        num_heads=num_heads,
        head_size=head_size,
        scale=scale,
        data_type=data_type,
        is_causal=is_causal,
        window_size=window_size,
    )


@pytest.mark.golden_api("flash_attn_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal, softcap, softmax_scale",
    FLASH_ATTN_FUNC_SOFTCAP_CASES,
)
@pytest.mark.skipif(not _is_ascend910(), reason="Ascend910 only")
def test_flash_attn_func_metadata_softcap_scale(
    data_type,
    batch_size,
    num_heads,
    kv_heads,
    q_seqlen,
    kv_seqlen,
    head_size,
    is_causal,
    softcap,
    softmax_scale,
    metadata_spy,
):
    query = make_random_tensor(
        (batch_size, q_seqlen, num_heads, head_size), data_type, device="npu"
    )
    key = make_random_tensor((batch_size, kv_seqlen, kv_heads, head_size), data_type, device="npu")
    value = make_random_tensor(
        (batch_size, kv_seqlen, kv_heads, head_size), data_type, device="npu"
    )
    scale = softmax_scale if softmax_scale is not None else 1.0 / (head_size**0.5)

    output_npu, softmax_lse_npu = flash_attn_func(
        query,
        key,
        value,
        softmax_scale=scale,
        causal=is_causal,
        window_size=WINDOW_SIZE,
        softcap=softcap,
        num_splits=1,
        return_attn_probs=True,
    )
    assert len(metadata_spy) == 1

    key_cpu = key.detach().cpu()
    value_cpu = value.detach().cpu()
    _assert_bsnd_matches_ref(
        output_npu,
        softmax_lse_npu,
        query,
        (key_cpu, value_cpu),
        batch_size=batch_size,
        q_seqlen=q_seqlen,
        num_heads=num_heads,
        head_size=head_size,
        scale=scale,
        data_type=data_type,
        is_causal=is_causal,
        softcap=softcap,
    )


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal, window_size",
    FLASH_ATTN_VARLEN_SWA_CASES,
)
@pytest.mark.skipif(not _is_ascend910(), reason="Ascend910 only")
def test_flash_attn_varlen_func_metadata_swa(
    data_type,
    batch_size,
    num_heads,
    kv_heads,
    q_seqlen,
    kv_seqlen,
    head_size,
    is_causal,
    window_size,
    metadata_spy,
):
    q_lengths = [q_seqlen] * batch_size
    kv_lengths = [kv_seqlen] * batch_size
    q_offsets = _prefix_sums(q_lengths)
    kv_offsets = _prefix_sums(kv_lengths)
    cu_seqlens_q = _int32_npu(q_offsets)
    cu_seqlens_k = _int32_npu(kv_offsets)

    query = make_random_tensor((q_offsets[-1], num_heads, head_size), data_type, device="npu")
    key = make_random_tensor((kv_offsets[-1], kv_heads, head_size), data_type, device="npu")
    value = make_random_tensor((kv_offsets[-1], kv_heads, head_size), data_type, device="npu")
    scale = 1.0 / (head_size**0.5)

    output_npu = flash_attn_varlen_func(
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        q_seqlen,
        kv_seqlen,
        softmax_scale=scale,
        causal=is_causal,
        window_size=window_size,
        num_splits=1,
    )
    assert len(metadata_spy) == 1

    key_cpu = key.detach().cpu()
    value_cpu = value.detach().cpu()
    _assert_tnd_matches_ref(
        output_npu,
        None,
        query,
        (
            key_cpu.reshape(batch_size, kv_seqlen, kv_heads, head_size),
            value_cpu.reshape(batch_size, kv_seqlen, kv_heads, head_size),
        ),
        q_offsets=q_offsets,
        batch_size=batch_size,
        num_heads=num_heads,
        head_size=head_size,
        scale=scale,
        data_type=data_type,
        is_causal=is_causal,
        window_size=window_size,
    )


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, block_size, is_causal, window_size, softcap",
    KV_CACHE_SWA_SOFTCAP_CASES,
)
@pytest.mark.parametrize("execution", ["eager", "streams", "graph"])
@pytest.mark.skipif(not _is_ascend910(), reason="Ascend910 only")
def test_flash_attn_kvcache_metadata_swa_softcap(
    data_type,
    batch_size,
    num_heads,
    kv_heads,
    q_seqlen,
    kv_seqlen,
    head_size,
    block_size,
    is_causal,
    window_size,
    softcap,
    execution,
):
    """A reusable schedule must not retain a forward's scale or softcap."""
    query = make_random_tensor(
        (batch_size, q_seqlen, num_heads, head_size), data_type, low=-1.0, high=1.0, device="npu"
    )
    key_cache, value_cache, page_table = _make_paged_cache(
        batch_size, kv_seqlen, kv_heads, head_size, block_size, data_type
    )
    cache_seqlens = _int32_npu([kv_seqlen] * batch_size)
    scale = 1.0 / (head_size**0.5)

    scheduler_metadata = _metadata(
        batch_size=batch_size,
        q_seqlen=q_seqlen,
        kv_seqlen=kv_seqlen,
        num_heads=num_heads,
        kv_heads=kv_heads,
        head_size=head_size,
        cu_seqlens_q=None,
        cache_seqlens=cache_seqlens,
        data_type=data_type,
        page_size=block_size,
        is_causal=is_causal,
        window_size=window_size,
        softcap=softcap,
    )
    metadata_before = scheduler_metadata.cpu().clone()
    parameters = [(None, softcap), (0.23, softcap * 0.5), (0.07, softcap * 1.5)]

    def run(call_scale, call_softcap):
        return flash_attn_with_kvcache(
            query,
            key_cache,
            value_cache,
            cache_seqlens=cache_seqlens,
            page_table=page_table,
            max_seqlen_q=q_seqlen,
            softmax_scale=call_scale,
            causal=is_causal,
            window_size=window_size,
            softcap=call_softcap,
            rotary_interleaved=False,
            scheduler_metadata=scheduler_metadata,
            num_splits=0,
            return_softmax_lse=True,
        )

    if execution == "streams":
        current_stream = torch.npu.current_stream()
        streams = [torch.npu.Stream() for _ in parameters]
        outputs = []
        for stream, (call_scale, call_softcap) in zip(streams, parameters):
            stream.wait_stream(current_stream)
            with torch.npu.stream(stream):
                outputs.append(run(call_scale, call_softcap))
        for stream in streams:
            current_stream.wait_stream(stream)
    elif execution == "graph":
        for call_scale, call_softcap in parameters:
            run(call_scale, call_softcap)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outputs = [run(*params) for params in parameters]
        for _ in range(2):
            graph.replay()
        torch.npu.synchronize()
    else:
        outputs = [run(*params) for params in parameters]

    assert torch.equal(scheduler_metadata.cpu(), metadata_before)

    key_cache_cpu = key_cache.detach().cpu()
    value_cache_cpu = value_cache.detach().cpu()
    page_table_cpu = page_table.cpu()
    kv_batches = gather_paged_kv_batch(
        key_cache_cpu, value_cache_cpu, page_table_cpu, kv_seqlen, block_size
    )
    for (output_npu, softmax_lse_npu, *_), (call_scale, call_softcap) in zip(outputs, parameters):
        _assert_bsnd_matches_ref(
            output_npu,
            softmax_lse_npu,
            query,
            kv_batches,
            batch_size=batch_size,
            q_seqlen=q_seqlen,
            num_heads=num_heads,
            head_size=head_size,
            scale=scale if call_scale is None else call_scale,
            data_type=data_type,
            is_causal=is_causal,
            window_size=window_size,
            softcap=call_softcap,
        )


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, block_size, is_causal, window_size, softcap",
    KV_CACHE_PAGED_SHORT_KV_WINDOW_CASES,
    ids=["noncausal-window-collapses", "causal-window-collapses"],
)
@pytest.mark.skipif(not _is_ascend910(), reason="Ascend910 only")
def test_flash_attn_kvcache_metadata_paged_short_kv_window(
    data_type,
    batch_size,
    num_heads,
    kv_heads,
    q_seqlen,
    kv_seqlen,
    head_size,
    block_size,
    is_causal,
    window_size,
    softcap,
):
    """Window classification uses capacity; alignment uses actual cache lengths."""
    query = make_random_tensor(
        (batch_size, q_seqlen, num_heads, head_size), data_type, low=-1.0, high=1.0, device="npu"
    )
    key_cache, value_cache, page_table = _make_paged_cache(
        batch_size, kv_seqlen, kv_heads, head_size, block_size, data_type
    )
    cache_seqlens = _int32_npu([kv_seqlen] * batch_size)
    scale = 1.0 / (head_size**0.5)
    capacity = int(page_table.shape[1]) * block_size
    assert capacity > kv_seqlen

    scheduler_metadata = _metadata(
        batch_size=batch_size,
        q_seqlen=q_seqlen,
        kv_seqlen=capacity,
        num_heads=num_heads,
        kv_heads=kv_heads,
        head_size=head_size,
        cu_seqlens_q=None,
        cache_seqlens=cache_seqlens,
        data_type=data_type,
        page_size=block_size,
        is_causal=is_causal,
        window_size=window_size,
        softcap=softcap,
    )

    def _run(metadata):
        out, lse, *_ = flash_attn_with_kvcache(
            query,
            key_cache,
            value_cache,
            cache_seqlens=cache_seqlens,
            page_table=page_table,
            max_seqlen_q=q_seqlen,
            softmax_scale=scale,
            causal=is_causal,
            window_size=window_size,
            softcap=softcap,
            rotary_interleaved=False,
            scheduler_metadata=metadata,
            num_splits=0,
            return_softmax_lse=True,
        )
        return out, lse

    out_host, lse_host = _run(None)
    out_meta, lse_meta = _run(scheduler_metadata)

    key_batched, value_batched = gather_paged_kv_batch(
        key_cache.detach().cpu(),
        value_cache.detach().cpu(),
        page_table.cpu(),
        kv_seqlen,
        block_size,
    )
    _, _, mask = make_padded_varlen_mask(
        [q_seqlen],
        [kv_seqlen],
        q_seqlen,
        capacity,
        is_causal,
        window_size[0],
        window_size[1],
    )
    mask = mask[0, :, :kv_seqlen]
    golden_out_ref, golden_lse_ref, golden_out_pt, golden_lse_pt = ref_flash_attention_pair(
        query.detach().cpu(),
        key_batched,
        value_batched,
        scale,
        mask,
        data_type,
        softcap=softcap,
    )
    if mask is not None:
        fully_masked = mask.all(dim=-1)
        golden_out_ref[:, fully_masked] = 0
        golden_out_pt[:, fully_masked] = 0
        golden_lse_ref[:, :, fully_masked] = torch.inf
        golden_lse_pt[:, :, fully_masked] = torch.inf

    assert_fa_close(out_host, golden_out_ref, golden_out_pt, softcap=softcap, name="host_out")
    assert_fa_close(out_meta, golden_out_ref, golden_out_pt, softcap=softcap, name="meta_out")
    assert_fa_close(lse_host, golden_lse_ref, golden_lse_pt, softcap=softcap, name="host_lse")
    assert_fa_close(lse_meta, golden_lse_ref, golden_lse_pt, softcap=softcap, name="meta_lse")


# Metadata contents are a caller-owned schedule contract. Mask, paging and
# split mismatches are no longer checked through Python Tensor attributes.
@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize("copy_mode", ["clone", "copy_", "detach"])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.skipif(not _is_ascend910(), reason="Ascend910 only")
def test_flash_attn_kvcache_metadata_copied_matches(copy_mode, is_causal):
    data_type = torch.bfloat16
    batch_size, num_heads, kv_heads = 1, 2, 2
    q_seqlen, kv_seqlen, head_size, block_size = 32, 128, 128, 128
    query = make_random_tensor(
        (batch_size, q_seqlen, num_heads, head_size),
        data_type,
        low=-1.0,
        high=1.0,
        device="npu",
    )
    key_cache, value_cache, page_table = _make_paged_cache(
        batch_size, kv_seqlen, kv_heads, head_size, block_size, data_type
    )
    cache_seqlens = _int32_npu([kv_seqlen] * batch_size)
    metadata = _metadata(
        batch_size=batch_size,
        q_seqlen=q_seqlen,
        kv_seqlen=kv_seqlen,
        num_heads=num_heads,
        kv_heads=kv_heads,
        head_size=head_size,
        cache_seqlens=cache_seqlens,
        data_type=data_type,
        page_size=block_size,
        is_causal=is_causal,
    )
    assert not hasattr(metadata, "_fa_scheduler_params")
    if copy_mode == "copy_":
        copied = torch.empty_like(metadata).copy_(metadata)
    else:
        copied = getattr(metadata, copy_mode)()
    out, lse, *_ = flash_attn_with_kvcache(
        query,
        key_cache,
        value_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        causal=is_causal,
        scheduler_metadata=copied,
        return_softmax_lse=True,
    )
    key_cpu, value_cpu = gather_paged_kv_batch(
        key_cache.cpu(),
        value_cache.cpu(),
        page_table.cpu(),
        kv_seqlen,
        block_size,
    )
    out_ref, lse_ref, out_pt, lse_pt = ref_flash_attention_pair(
        query.cpu(),
        key_cpu,
        value_cpu,
        head_size**-0.5,
        _causal_mask(q_seqlen, kv_seqlen, is_causal),
        data_type,
        0.0,
    )
    assert_fa_close(out, out_ref, out_pt, name="copied metadata out")
    assert_fa_close(lse, lse_ref, lse_pt, name="copied metadata lse")


@pytest.mark.parametrize(
    "invalid, message",
    [
        ("size", "must exactly match"),
        ("dtype", "must be a byte tensor"),
        ("device", "must be an NPU tensor"),
        ("stride", "must be contiguous"),
    ],
)
@pytest.mark.skipif(not _is_ascend910(), reason="Ascend910 only")
def test_flash_attn_kvcache_metadata_invalid_buffer_rejected(invalid, message):
    """The C++ buffer checks do not require Python creation attributes."""
    data_type = torch.bfloat16
    batch_size, num_heads, kv_heads = 1, 2, 2
    q_seqlen, kv_seqlen, head_size, block_size = 512, 512, 128, 128

    query = make_random_tensor(
        (batch_size, q_seqlen, num_heads, head_size), data_type, low=-1.0, high=1.0, device="npu"
    )
    key_cache, value_cache, page_table = _make_paged_cache(
        batch_size, kv_seqlen, kv_heads, head_size, block_size, data_type
    )
    cache_seqlens = _int32_npu([kv_seqlen] * batch_size)

    good = _metadata(
        batch_size=batch_size,
        q_seqlen=q_seqlen,
        kv_seqlen=kv_seqlen,
        num_heads=num_heads,
        kv_heads=kv_heads,
        head_size=head_size,
        cu_seqlens_q=None,
        cache_seqlens=cache_seqlens,
        data_type=data_type,
        page_size=block_size,
    )
    if invalid == "size":
        bad = torch.empty(good.numel() - 8, dtype=torch.uint8, device=good.device)
    elif invalid == "dtype":
        bad = good.to(torch.int32)
    elif invalid == "device":
        bad = good.cpu()
    else:
        bad = torch.empty(good.numel() * 2, dtype=torch.uint8, device=good.device)[::2]
    with pytest.raises(RuntimeError, match=message):
        flash_attn_with_kvcache(
            query,
            key_cache,
            value_cache,
            cache_seqlens=cache_seqlens,
            page_table=page_table,
            scheduler_metadata=bad,
        )


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.skipif(not _is_ascend950(), reason="Ascend950 only")
@pytest.mark.parametrize(
    "data_type, is_causal",
    [
        (torch.bfloat16, False),
        (torch.bfloat16, True),
        (torch.float16, True),
    ],
)
@pytest.mark.parametrize("use_explicit_lengths", [False, True])
def test_flash_attn_varlen_func_metadata_matches(
    data_type, is_causal, metadata_spy_950, use_explicit_lengths
):
    batch, q_seqlen, kv_seqlen, heads, kv_heads, head = 2, 32, 64, 4, 2, 128
    total_q = batch * q_seqlen
    total_kv = batch * kv_seqlen
    query = _rand_npu((total_q, heads, head), data_type, WIDE_RANGE)
    key = _rand_npu((total_kv, kv_heads, head), data_type, WIDE_RANGE)
    value = _rand_npu((total_kv, kv_heads, head), data_type, WIDE_RANGE)
    q_offsets = [0, q_seqlen, q_seqlen * 2]
    kv_offsets = [0, kv_seqlen, kv_seqlen * 2]
    cu_seqlens_q = _int32_npu(q_offsets)
    cu_seqlens_k = _int32_npu(kv_offsets)
    seqused_q = _int32_npu([q_seqlen] * batch) if use_explicit_lengths else None
    seqused_k = _int32_npu([kv_seqlen] * batch) if use_explicit_lengths else None
    scale = 1.0 / (head**0.5)

    output_npu = flash_attn_varlen_func(
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        q_seqlen,
        kv_seqlen,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        softmax_scale=scale,
        causal=is_causal,
        window_size=WINDOW_SIZE,
        num_splits=1,
    )
    assert len(metadata_spy_950) == 1
    args, _ = metadata_spy_950[0]
    assert args[6] is seqused_k
    assert args[7] is seqused_q
    assert args[8] is (None if use_explicit_lengths else cu_seqlens_k)
    assert args[-1] is (None if use_explicit_lengths else cu_seqlens_q)

    _assert_tnd_matches_ref(
        output_npu,
        None,
        query,
        (
            key.detach().cpu().reshape(batch, kv_seqlen, kv_heads, head),
            value.detach().cpu().reshape(batch, kv_seqlen, kv_heads, head),
        ),
        q_offsets=q_offsets,
        batch_size=batch,
        num_heads=heads,
        head_size=head,
        scale=scale,
        data_type=data_type,
        is_causal=is_causal,
    )


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.skipif(not _is_ascend950(), reason="Ascend950 only")
@pytest.mark.parametrize("data_type", [torch.bfloat16, torch.float16])
def test_flash_attn_with_kvcache_metadata_matches(data_type):
    batch, q_seqlen, kv_seqlen, heads, kv_heads, head = 2, 16, 128, 4, 2, 128
    block_size = 128
    query = _rand_npu((batch, q_seqlen, heads, head), data_type, SMALL_RANGE)
    key_cache, value_cache, page_table = _make_paged_cache(
        batch, kv_seqlen, kv_heads, head, block_size, data_type
    )
    cache_seqlens = _int32_npu([kv_seqlen] * batch)
    scale = 1.0 / (head**0.5)

    scheduler_metadata = get_scheduler_metadata(
        batch_size=batch,
        max_seqlen_q=q_seqlen,
        max_seqlen_k=kv_seqlen,
        num_heads_q=heads,
        num_heads_kv=kv_heads,
        headdim=head,
        cu_seqlens_q=None,
        cache_seqlens=cache_seqlens,
        qkv_dtype=data_type,
        page_size=block_size,
        causal=False,
        has_softcap=False,
    )
    output_npu = flash_attn_with_kvcache(
        query,
        key_cache,
        value_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        max_seqlen_q=q_seqlen,
        softmax_scale=None,
        causal=False,
        window_size=WINDOW_SIZE,
        rotary_interleaved=False,
        scheduler_metadata=scheduler_metadata,
        num_splits=0,
    )

    key_cache_cpu = key_cache.detach().cpu()
    value_cache_cpu = value_cache.detach().cpu()
    page_table_cpu = page_table.cpu()
    key_cpu = torch.stack(
        [
            _paged_kv_for_batch(
                key_cache_cpu, value_cache_cpu, page_table_cpu, batch_idx, kv_seqlen, block_size
            )[0]
            for batch_idx in range(batch)
        ],
        dim=0,
    )
    value_cpu = torch.stack(
        [
            _paged_kv_for_batch(
                key_cache_cpu, value_cache_cpu, page_table_cpu, batch_idx, kv_seqlen, block_size
            )[1]
            for batch_idx in range(batch)
        ],
        dim=0,
    )
    # 950 kernel 目前不输出有效 softmax_lse（始终为 inf），只校验 output 与 golden。
    _assert_bsnd_matches_ref(
        output_npu,
        None,
        query,
        (key_cpu, value_cpu),
        batch_size=batch,
        q_seqlen=q_seqlen,
        num_heads=heads,
        head_size=head,
        scale=scale,
        data_type=data_type,
        is_causal=False,
    )


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.skipif(not _is_ascend950(), reason="Ascend950 only")
@pytest.mark.parametrize("data_type", [torch.bfloat16, torch.float16])
def test_flash_attn_kvcache_metadata_reuse_scale_softcap_950(data_type):
    """One 950 metadata buffer must serve several (softmax_scale, softcap) pairs."""
    batch, q_seqlen, kv_seqlen, heads, kv_heads, head = 2, 16, 128, 4, 2, 128
    block_size = 128
    query = _rand_npu((batch, q_seqlen, heads, head), data_type, SMALL_RANGE)
    key_cache, value_cache, page_table = _make_paged_cache(
        batch, kv_seqlen, kv_heads, head, block_size, data_type
    )
    cache_seqlens = _int32_npu([kv_seqlen] * batch)
    base_scale = 1.0 / (head**0.5)

    scheduler_metadata = get_scheduler_metadata(
        batch_size=batch,
        max_seqlen_q=q_seqlen,
        max_seqlen_k=kv_seqlen,
        num_heads_q=heads,
        num_heads_kv=kv_heads,
        headdim=head,
        cache_seqlens=cache_seqlens,
        qkv_dtype=data_type,
        page_size=block_size,
        causal=False,
        has_softcap=False,
    )
    metadata_before = scheduler_metadata.cpu().clone()

    key_cache_cpu = key_cache.detach().cpu()
    value_cache_cpu = value_cache.detach().cpu()
    page_table_cpu = page_table.cpu()
    key_cpu = torch.stack(
        [
            _paged_kv_for_batch(
                key_cache_cpu, value_cache_cpu, page_table_cpu, idx, kv_seqlen, block_size
            )[0]
            for idx in range(batch)
        ],
        dim=0,
    )
    value_cpu = torch.stack(
        [
            _paged_kv_for_batch(
                key_cache_cpu, value_cache_cpu, page_table_cpu, idx, kv_seqlen, block_size
            )[1]
            for idx in range(batch)
        ],
        dim=0,
    )

    for call_scale, call_softcap in (
        (None, 0.0),
        (base_scale * 0.5, 30.0),
        (base_scale * 1.5, 60.0),
    ):
        output_npu = flash_attn_with_kvcache(
            query,
            key_cache,
            value_cache,
            cache_seqlens=cache_seqlens,
            page_table=page_table,
            max_seqlen_q=q_seqlen,
            softmax_scale=call_scale,
            causal=False,
            window_size=WINDOW_SIZE,
            softcap=call_softcap,
            rotary_interleaved=False,
            scheduler_metadata=scheduler_metadata,
            num_splits=0,
        )
        effective_scale = base_scale if call_scale is None else call_scale
        _assert_bsnd_matches_ref(
            output_npu,
            None,
            query,
            (key_cpu, value_cpu),
            batch_size=batch,
            q_seqlen=q_seqlen,
            num_heads=heads,
            head_size=head,
            scale=effective_scale,
            data_type=data_type,
            is_causal=False,
            softcap=call_softcap,
        )

    assert torch.equal(scheduler_metadata.cpu(), metadata_before), (
        "scheduler_metadata must be reused unchanged across scale/softcap"
    )


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.skipif(not _is_ascend950(), reason="Ascend950 only")
def test_flash_attn_with_kvcache_metadata_matches_tnd_3d_nonpaged():
    # 3D TND kvcache (total_tokens, kv_heads, head_dim): regression for the
    # wrapper assuming a 4D cache when auto-generating scheduler_metadata.
    data_type = torch.bfloat16
    batch, q_seqlen, kv_seqlen, heads, kv_heads, head = 2, 16, 128, 4, 2, 128
    total_q = batch * q_seqlen
    total_kv = batch * kv_seqlen
    query = _rand_npu((total_q, heads, head), data_type, SMALL_RANGE)
    key_cache = _rand_npu((total_kv, kv_heads, head), data_type, SMALL_RANGE)
    value_cache = _rand_npu((total_kv, kv_heads, head), data_type, SMALL_RANGE)
    q_offsets = [0, q_seqlen, q_seqlen * 2]
    cu_seqlens_q = _int32_npu(q_offsets)
    cache_seqlens = _int32_npu([kv_seqlen] * batch)
    scale = 1.0 / (head**0.5)

    scheduler_metadata = get_scheduler_metadata(
        batch_size=batch,
        max_seqlen_q=q_seqlen,
        max_seqlen_k=kv_seqlen,
        num_heads_q=heads,
        num_heads_kv=kv_heads,
        headdim=head,
        cu_seqlens_q=cu_seqlens_q,
        cache_seqlens=cache_seqlens,
        qkv_dtype=data_type,
        causal=False,
    )
    output_npu = flash_attn_with_kvcache(
        query,
        key_cache,
        value_cache,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=q_seqlen,
        softmax_scale=None,
        causal=False,
        window_size=WINDOW_SIZE,
        rotary_interleaved=False,
        scheduler_metadata=scheduler_metadata,
        num_splits=0,
    )

    # 950 kernel 目前不输出有效 softmax_lse（始终为 inf），只校验 output 与 golden。
    _assert_tnd_matches_ref(
        output_npu,
        None,
        query,
        (
            key_cache.detach().cpu().reshape(batch, kv_seqlen, kv_heads, head),
            value_cache.detach().cpu().reshape(batch, kv_seqlen, kv_heads, head),
        ),
        q_offsets=q_offsets,
        batch_size=batch,
        num_heads=heads,
        head_size=head,
        scale=scale,
        data_type=data_type,
        is_causal=False,
    )


@pytest.mark.skipif(not _is_ascend950(), reason="Ascend950 only")
def test_flash_attn_kvcache_metadata_950_short_kv_swa():
    q = torch.zeros((1, 1, 1, 64), dtype=torch.float16, device="npu")
    k = torch.zeros((1, 128, 1, 64), dtype=q.dtype, device=q.device)
    v = torch.zeros_like(k)
    v[:, :2] = 1

    # On 950, None auto-generates metadata using the actual KV length (2).
    out, lse, *_ = flash_attn_with_kvcache(
        q,
        k,
        v,
        cache_seqlens=_int32_npu([2]),
        page_table=_int32_npu([[0]]),
        max_seqlen_q=1,
        causal=False,
        window_size=(3, 2),
        num_splits=0,
        scheduler_metadata=None,
        return_softmax_lse=True,
    )
    # Q=K=0 gives equal scores: O=(1+1)/2 and LSE=log(exp(0)+exp(0)).
    torch.testing.assert_close(out.cpu(), torch.ones_like(out.cpu()), rtol=0, atol=0)
    torch.testing.assert_close(
        lse.cpu(),
        torch.full_like(lse.cpu(), math.log(2)),
        rtol=0,
        atol=1e-6,
    )


@pytest.mark.skipif(not _is_ascend950(), reason="Ascend950 only")
def test_d512_paged_fixed_split_writes_empty_kv_output(monkeypatch):
    from flash_attn_npu_3 import flash_attn_npu_interface_950 as api

    q = torch.zeros((2, 1, 512), dtype=torch.float16, device="npu")
    k = torch.zeros((16, 128, 1, 512), dtype=q.dtype, device=q.device)
    v = torch.ones_like(k)
    kwargs = dict(
        cu_seqlens_q=_int32_npu([0, 1, 2]),
        max_seqlen_q=1,
        cache_seqlens=_int32_npu([2048, 0]),
        page_table=_int32_npu([list(range(16)), [0] * 16]),
        return_softmax_lse=True,
    )
    s1, lse1, *_ = flash_attn_with_kvcache(q, k, v, num_splits=1, **kwargs)
    # Use the native out argument to detect a skipped write regardless of allocator contents.
    prefilled = torch.full_like(q, 7)

    def forward_with_prefilled_out(q, k, v, k_new, v_new, qv, out, *args, **kwargs):
        return api._flash_attn_forward_impl(q, k, v, k_new, v_new, qv, prefilled, *args, **kwargs)

    monkeypatch.setattr(api, "_flash_attn_forward", forward_with_prefilled_out)
    s4, lse4, *_ = flash_attn_with_kvcache(q, k, v, num_splits=4, **kwargs)

    expected = torch.ones_like(q)
    expected[1].zero_()
    for out, lse in ((s1, lse1), (s4, lse4)):
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        torch.testing.assert_close(lse[..., 1], torch.full_like(lse[..., 1], math.inf))
    torch.testing.assert_close(lse4[..., 0], lse1[..., 0], rtol=0, atol=2e-6)


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.skipif(not _is_ascend950(), reason="Ascend950 D512 paged FlashDecode")
def test_d512_paged_auto_flashdecode_varlen():
    dtype = torch.float16
    q_offsets, kv_lengths = [0, 1, 3], [2049, 1537]
    page_size, heads, kv_heads, head_size = 256, 16, 4, 512
    q = make_random_tensor((q_offsets[-1], heads, head_size), dtype, device="npu")
    k, v, page_table = _make_paged_cache(2, max(kv_lengths), kv_heads, head_size, page_size, dtype)
    scale = head_size**-0.5
    out, lse, *_ = flash_attn_with_kvcache(
        q,
        k,
        v,
        cu_seqlens_q=_int32_npu(q_offsets),
        max_seqlen_q=2,
        cache_seqlens=_int32_npu(kv_lengths),
        page_table=page_table,
        num_splits=0,
        softmax_scale=scale,
        return_softmax_lse=True,
    )
    keys, values = gather_paged_kv_batch(
        k.cpu(), v.cpu(), page_table.cpu(), max(kv_lengths), page_size
    )
    for batch, kv_len in enumerate(kv_lengths):
        start, end = q_offsets[batch : batch + 2]
        _assert_tnd_matches_ref(
            out[start:end],
            lse[:, start:end],
            q[start:end],
            (keys[batch : batch + 1, :kv_len], values[batch : batch + 1, :kv_len]),
            q_offsets=[0, end - start],
            batch_size=1,
            num_heads=heads,
            head_size=head_size,
            scale=scale,
            data_type=dtype,
            is_causal=False,
        )


@pytest.mark.skipif(not _is_ascend950(), reason="Ascend950 v3 AICPU backward")
@pytest.mark.parametrize(
    "q_offsets,k_offsets,max_q,max_k,total_q,total_k,expected",
    [
        ([0, 2, 5], [0, 3, 4], 3, 3, 5, 4, 0),
        ([0, 0, 2], [0, 3, 3], 2, 3, 2, 3, 0),
        ([0], [0], 2, 2, 0, 0, 1),
        ([1, 2], [0, 2], 2, 2, 2, 2, 2),
        ([0, 2, 1], [0, 1, 3], 2, 2, 2, 3, 3),
        ([0, 2], [0, 4], 2, 3, 2, 4, 4),
        ([0, 4], [0, 3], 4, 3, 3, 3, 5),
    ],
)
def test_aicpu_bwd_prefix_status(q_offsets, k_offsets, max_q, max_k, total_q, total_k, expected):
    from flash_attn_npu_3_950 import _fag_aicpu_prefix_status

    with torch.npu.stream(torch.npu.Stream()):
        q, k = _int32_npu(q_offsets), _int32_npu(k_offsets)
        assert _fag_aicpu_prefix_status(q, k, max_q, max_k, total_q, total_k) == expected


@pytest.mark.skipif(not _is_ascend950(), reason="Ascend950 AICPU backward length validation")
@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize(
    "q_offsets,k_offsets,used_q,used_k,max_q,status_v3,status_v4",
    [
        ([0, 3, 8], [0, 4, 8], None, None, 5, 0, 0),
        ([0, 3, 8], [0, 4, 8], [0, 5], None, 5, 0, 0),
        ([0, 0, 8], [0, 0, 8], [0, 8], [0, 8], 8, 0, 0),
        ([0, 3, 7], [0, 4, 8], None, [4, 4], 5, 0, 7),
        ([0, 3, 8], [0, 4, 7], None, None, 5, 0, 7),
        ([1, 3, 8], [0, 4, 8], [-1, 4], None, 5, 2, 2),
        ([0, 5, 4, 8], [0, 3, 6, 8], None, None, 5, 3, 3),
        ([0, 3, 8], [0, 4, 8], [3, -1], None, 4, 4, 4),
        ([0, 4, 9], [0, 4, 8], [-1, 5], None, 5, 5, 7),
        ([0, 3, 8], [0, 4, 8], [-1, 5], None, 5, 8, 8),
        ([0, 3, 8], [0, 4, 8], [4, 5], [5, 4], 5, 8, 8),
        ([0, 3, 8], [0, 4, 8], [3, -1], [-1, 4], 5, 9, 9),
        ([0, 3, 8], [0, 4, 8], None, [4, 5], 5, 9, 9),
    ],
)
def test_aicpu_bwd_length_checks_match_host(
    version,
    q_offsets,
    k_offsets,
    used_q,
    used_k,
    max_q,
    status_v3,
    status_v4,
):
    from flash_attn_npu_3_950 import _fag_aicpu_prefix_status

    backend = pytest.importorskip(f"flash_attn_npu_{version}_950")
    expected = status_v3 if version == 3 else status_v4
    errors = {
        2: "cu_seqlens must start at zero",
        3: "cu_seqlens must be nondecreasing",
        4: "an actual sequence length exceeds max_seqlen",
        5: "final cu_seqlens values must not exceed packed tensor lengths",
        7: "final cu_seqlens values must match packed tensor lengths",
        8: "seqused_q must lie within the allocated sequence length",
        9: "seqused_k must lie within the allocated sequence length",
    }
    with torch.npu.stream(torch.npu.Stream()):
        q = torch.zeros((8, 4, 64), device="npu", dtype=torch.float16)
        k = torch.zeros((8, 2, 64), device=q.device, dtype=q.dtype)
        lse = torch.zeros((4, 8), device=q.device, dtype=torch.float32)
        cq = _int32_npu(q_offsets)
        ck = cq if q_offsets == k_offsets else _int32_npu(k_offsets)
        uq = _int32_npu(used_q) if used_q is not None else None
        uk = _int32_npu(used_k) if used_k is not None else None
        assert _fag_aicpu_prefix_status(cq, ck, max_q, 8, 8, 8, uq, uk, version == 4) == expected

        def backward():
            return backend.bwd(
                q,
                q,
                k,
                k,
                q,
                lse,
                None,
                None,
                None,
                cq,
                ck,
                uq,
                uk,
                max_q,
                8,
                None,
                False,
                -1,
                -1,
                0.0,
                False,
                0,
                0,
            )

        if expected:
            with pytest.raises(RuntimeError, match=errors[expected]):
                backward()
        else:
            backward()
    torch.npu.synchronize()


@pytest.mark.skipif(not _is_ascend950(), reason="Ascend950 AICPU backward length validation")
def test_aicpu_bwd_seqused_observes_same_stream_updates():
    from flash_attn_npu_3_950 import _fag_aicpu_prefix_status

    with torch.npu.stream(torch.npu.Stream()):
        prefix = _int32_npu([0, 3, 8])
        used_q = _int32_npu([4, 5])
        assert _fag_aicpu_prefix_status(prefix, prefix, 5, 5, 8, 8, used_q=used_q) == 8
        used_q[0].fill_(3)
        assert _fag_aicpu_prefix_status(prefix, prefix, 5, 5, 8, 8, used_q=used_q) == 0
