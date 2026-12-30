# Copyright (c) 2026, Minghua Shen.

import pytest
import torch
import torch_npu
import inspect

_device_name = torch_npu.npu.get_device_name() if torch_npu.npu.device_count() > 0 else ""
if "Ascend910" not in _device_name and "Ascend950" not in _device_name:
    pytest.skip("FA4 metadata tests require Ascend910 or Ascend950", allow_module_level=True)

from tests.common.attention_ref import ref_flash_attention_pair  # noqa: E402
from tests.common.compare import assert_fa_close  # noqa: E402
from tests.common.test_utils import (  # noqa: E402
    gather_paged_kv_batch,
    make_padded_varlen_mask,
    make_random_tensor,
    make_varlen_seqlens_with_unused,
)
from flash_attn_npu_4 import (  # noqa: E402
    flash_attn_func,
    flash_attn_varlen_func,
    get_scheduler_metadata,
)


@pytest.mark.parametrize("layout", ["BSND", "TND"])
@pytest.mark.parametrize("num_pages", [1, 2])
def test_paged_swa_inferred_kv_length_ignores_unused_capacity(layout, num_pages):
    """Inferring max_seqlen_k must preserve the used-length window contract."""
    query = torch.zeros((1, 512, 1, 16), dtype=torch.bfloat16, device="npu")
    key = torch.zeros((num_pages, 128, 1, 16), dtype=query.dtype, device=query.device)
    value = torch.ones_like(key)
    kwargs = dict(
        max_seqlen_q=512,
        seqused_k=torch.tensor([32], dtype=torch.int32, device=query.device),
        page_table=torch.arange(num_pages, dtype=torch.int32, device=query.device)[None],
        window_size=(8, -1),
        return_lse=True,
    )
    if layout == "TND":
        query = query.squeeze(0)
        kwargs["cu_seqlens_q"] = torch.tensor([0, 512], dtype=torch.int32, device=query.device)

    expected_out, expected_lse, *_ = flash_attn_varlen_func(
        query, key, value, max_seqlen_k=32, **kwargs
    )
    out, lse, *_ = flash_attn_varlen_func(query, key, value, **kwargs)
    torch.testing.assert_close(out, expected_out, rtol=0, atol=0)
    torch.testing.assert_close(lse, expected_lse, rtol=0, atol=0)

    # An unlimited right window preserves visible keys even when Q > K.
    # Q=K=0 gives uniform attention over each row's visible keys.
    rows = out.reshape(512, 16)
    torch.testing.assert_close(rows, torch.ones_like(rows), rtol=0, atol=0)
    first_key = (torch.arange(512, device=lse.device) + 32 - 512 - 8).clamp(0, 32)
    expected_lse = (32 - first_key).float().log()
    torch.testing.assert_close(lse.reshape(512), expected_lse, rtol=0, atol=1e-6)


def _fd_word(tiling, word):
    return tiling.cpu().view(torch.int32)[word].item()


def _assert_950_flashdecode_metadata(tiling):
    # Ascend950 FAInferStaticTilingData uint32 fields: FD flag, combine tasks, partial tasks.
    flash_decode, combine_tasks, partial_tasks = [_fd_word(tiling, word) for word in (24, 28, 260)]
    assert flash_decode == 1
    assert partial_tasks > combine_tasks > 0


@pytest.mark.golden_api("flash_attn_func")
@pytest.mark.skipif("Ascend950" not in _device_name, reason="Ascend950-only D512 dense FlashDecode")
@pytest.mark.parametrize(
    "dtype, q_shape, kv_shape",
    [
        (torch.float16, (2, 2, 16, 512), (2, 4097, 4, 512)),
        (torch.bfloat16, (1, 1, 16, 512), (1, 4096, 1, 512)),
    ],
)
def test_950_d512_dense_auto_flashdecode(dtype, q_shape, kv_shape):
    query = make_random_tensor(q_shape, dtype, device="npu")
    key = make_random_tensor(kv_shape, dtype, device="npu")
    value = make_random_tensor(kv_shape, dtype, device="npu")
    scale = q_shape[-1] ** -0.5
    out, lse = flash_attn_func(
        query,
        key,
        value,
        num_splits=0,
        softmax_scale=scale,
        return_lse=True,
    )
    # The fixed-length interface leaves tiling to the C++ host tiler. This
    # shape is still an auto-FlashDecode candidate, so the standalone metadata
    # API must select the FlashDecode plan for the same inputs.
    metadata = get_scheduler_metadata(
        max_seqlen_q=q_shape[1],
        max_seqlen_k=kv_shape[1],
        nheads=q_shape[2],
        nheads_kv=kv_shape[2],
        headdim=q_shape[-1],
        num_splits=0,
        seqused_k=_int32_npu([kv_shape[1]] * q_shape[0]),
    )
    _assert_950_flashdecode_metadata(metadata)

    out_ref, lse_ref, out_pt, lse_pt = ref_flash_attention_pair(
        query.cpu(), key.cpu(), value.cpu(), scale, None, dtype
    )
    assert_fa_close(out, out_ref, out_pt, name="D512 dense auto FlashDecode out")
    assert_fa_close(lse, lse_ref, lse_pt, name="D512 dense auto FlashDecode lse")


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.skipif("Ascend950" not in _device_name, reason="Ascend950-only D512 paged FlashDecode")
def test_950_d512_paged_auto_flashdecode_varlen():
    dtype = torch.bfloat16
    q_offsets, kv_lengths = [0, 2, 3], [4097, 2049]
    page_size, heads, kv_heads, head_size = 512, 16, 4, 512
    q = make_random_tensor((q_offsets[-1], heads, head_size), dtype, device="npu")
    k, v, page_table = _make_paged_cache(2, max(kv_lengths), kv_heads, head_size, page_size, dtype)
    scale = head_size**-0.5
    kwargs = dict(
        cu_seqlens_q=_int32_npu(q_offsets),
        max_seqlen_q=2,
        max_seqlen_k=max(kv_lengths),
        seqused_k=_int32_npu(kv_lengths),
        page_table=page_table,
        num_splits=0,
        softmax_scale=scale,
        return_lse=True,
    )
    out, lse, *_ = flash_attn_varlen_func(q, k, v, **kwargs)
    metadata = get_scheduler_metadata(
        max_seqlen_q=kwargs["max_seqlen_q"],
        max_seqlen_k=kwargs["max_seqlen_k"],
        nheads=heads,
        nheads_kv=kv_heads,
        headdim=head_size,
        num_splits=0,
        cu_seqlens_q=kwargs["cu_seqlens_q"],
        seqused_k=kwargs["seqused_k"],
    )
    _assert_950_flashdecode_metadata(metadata)
    explicit_out, explicit_lse, *_ = flash_attn_varlen_func(
        q, k, v, scheduler_metadata=metadata, **kwargs
    )
    torch.testing.assert_close(out, explicit_out, rtol=0, atol=0)
    torch.testing.assert_close(lse, explicit_lse, rtol=0, atol=0)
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


def test_950_scheduler_metadata_matches_signature():
    if "Ascend950" not in _device_name:
        pytest.skip("Ascend950-only API signature")
    from flash_attn_npu_4.flash_attn_npu_interface_950 import get_scheduler_metadata

    names = list(inspect.signature(get_scheduler_metadata).parameters)
    assert names == [
        "max_seqlen_q",
        "max_seqlen_k",
        "nheads",
        "nheads_kv",
        "headdim",
        "num_splits",
        "headdim_v",
        "pack_gqa",
        "causal",
        "window_size_left",
        "window_size_right",
        "seqlen_k_new",
        "cu_seqlens_q",
        "cu_seqlens_k",
        "cu_seqlens_k_new",
        "seqused_q",
        "seqused_k",
        "leftpad_k",
        "seqlen_k_per_split",
        "_arch",
        "qkv_dtype",
    ]


@pytest.mark.skipif(
    "Ascend950" not in _device_name, reason="Ascend950-only native metadata contract"
)
def test_950_scheduler_metadata_kv_length_contract():
    import flash_attn_npu_4_950

    args = dict(
        max_seqlen_q=2, max_seqlen_k=4096, nheads=16, nheads_kv=4, headdim=512, num_splits=0
    )
    lengths = _int32_npu([4096, 4096])
    prefix = _int32_npu([0, 4096, 8192])
    expected = get_scheduler_metadata(**args, seqused_k=lengths)
    assert torch.equal(expected, get_scheduler_metadata(**args, cu_seqlens_k=prefix))

    def native_metadata(cache_seqlens=None, **kwargs):
        return flash_attn_npu_4_950.get_scheduler_metadata(
            2,
            2,
            4096,
            16,
            4,
            512,
            512,
            cache_seqlens,
            None,
            False,
            -1,
            -1,
            0,
            None,
            0,
            None,
            0,
            **kwargs,
        )

    strided_lengths = _int32_npu([4096, 0, 4096, 0])[::2]
    strided_prefix = _int32_npu([0, 0, 4096, 0, 8192])[::2]
    assert torch.equal(expected, native_metadata(lengths))
    assert torch.equal(expected, native_metadata(strided_lengths))
    assert torch.equal(expected, native_metadata(cu_seqlens_k=prefix))
    assert torch.equal(expected, native_metadata(cu_seqlens_k=strided_prefix))
    short_prefix = _int32_npu([0, 16, 32])
    assert not torch.equal(expected, native_metadata(cu_seqlens_k=short_prefix))
    assert torch.equal(expected, native_metadata(lengths, cu_seqlens_k=short_prefix))
    assert torch.equal(
        expected, get_scheduler_metadata(**args, seqused_k=lengths, cu_seqlens_k=short_prefix)
    )
    with pytest.raises(RuntimeError, match=r"cache_seqlens must be int32 \[batch\]"):
        native_metadata(prefix)
    with pytest.raises(RuntimeError, match=r"cu_seqlens_k must be int32 \[batch \+ 1\]"):
        native_metadata(cu_seqlens_k=lengths)
    with pytest.raises(RuntimeError, match="cache_seqlens or cu_seqlens_k is required"):
        native_metadata()

    cu_q = _int32_npu([0, 2, 4])
    q = torch.zeros((4, 2, 64), dtype=torch.bfloat16, device="npu")
    with pytest.raises(RuntimeError, match="seqused_k must contain one KV length per batch"):
        flash_attn_varlen_func(
            q,
            q,
            q,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_q,
            seqused_k=cu_q,
            max_seqlen_q=2,
            max_seqlen_k=2,
        )


@pytest.mark.parametrize("page_size", [128, 256, 512, 1024])
@pytest.mark.parametrize("paged", [False, True])
def test_950_metadata_reuse_with_forward_parameters(page_size, paged):
    if "Ascend950" not in _device_name:
        pytest.skip("Ascend950-only metadata merging")
    batch, q_len, kv_len, heads, dim = 2, 8, 2048, 2, 64
    q = make_random_tensor((batch * q_len, heads, dim), torch.bfloat16, device="npu")
    if paged:
        k, v, table = _make_paged_cache(batch, kv_len, heads, dim, page_size, torch.bfloat16)
        # A wider table must use its actual row stride, not ceil(maxK/page).
        table = torch.cat([table, table[:, :1]], dim=1)
        cu_k = None
    else:
        k = make_random_tensor((batch * kv_len, heads, dim), torch.bfloat16, device="npu")
        v = make_random_tensor((batch * kv_len, heads, dim), torch.bfloat16, device="npu")
        table = None
        cu_k = _int32_npu([0, kv_len, 2 * kv_len])
    cu_q = _int32_npu([0, q_len, 2 * q_len])
    used_k = _int32_npu([kv_len] * batch)
    metadata = get_scheduler_metadata(
        q_len,
        kv_len,
        heads,
        heads,
        dim,
        0,
        cu_seqlens_q=cu_q,
        seqused_k=used_k,
    )
    before = metadata.clone()
    assert metadata.numel() == 5976
    for scale in (0.05, 0.2):
        kwargs = dict(
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            seqused_k=used_k,
            page_table=table,
            max_seqlen_q=q_len,
            max_seqlen_k=kv_len,
            num_splits=0,
            softmax_scale=scale,
            return_lse=True,
        )
        out, lse, *_ = flash_attn_varlen_func(q, k, v, scheduler_metadata=metadata, **kwargs)
        ref, ref_lse, *_ = flash_attn_varlen_func(
            q, k, v, disable_scheduler_metadata=True, **kwargs
        )
        assert_fa_close(out, ref, ref, name="merged metadata out")
        assert_fa_close(lse, ref_lse, ref_lse, name="merged metadata lse")
        if page_size == 256:
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                graph_out, graph_lse, *_ = flash_attn_varlen_func(
                    q, k, v, scheduler_metadata=metadata, **kwargs
                )
            for _ in range(2):
                graph.replay()
                torch.npu.synchronize()
                assert_fa_close(graph_out, ref, ref, name="merged graph out")
                assert_fa_close(graph_lse, ref_lse, ref_lse, name="merged graph lse")
        assert torch.equal(metadata, before)

    if page_size == 256:
        current = torch.npu.current_stream()
        results = []
        for scale in (0.05, 0.2):
            kwargs["softmax_scale"] = scale
            ref, ref_lse, *_ = flash_attn_varlen_func(
                q, k, v, disable_scheduler_metadata=True, **kwargs
            )
            stream = torch.npu.Stream()
            stream.wait_stream(current)
            with torch.npu.stream(stream):
                out, lse, *_ = flash_attn_varlen_func(
                    q, k, v, scheduler_metadata=metadata, **kwargs
                )
            results.append((stream, out, lse, ref, ref_lse))
        for stream, out, lse, ref, ref_lse in results:
            current.wait_stream(stream)
            assert_fa_close(out, ref, ref, name="multi-stream metadata out")
            assert_fa_close(lse, ref_lse, ref_lse, name="multi-stream metadata lse")
        assert torch.equal(metadata, before)


@pytest.mark.skipif("Ascend950" not in _device_name, reason="Ascend950-only metadata reuse")
def test_950_static_metadata_reuse_with_packed_padding():
    used = _int32_npu([2, 2])
    packed = _int32_npu([0, 2, 4])
    metadata = get_scheduler_metadata(
        2, 2, 1, 1, 64, 1, cu_seqlens_q=packed, cu_seqlens_k=packed, seqused_q=used
    )
    for q_start, k_start in ((2, 2), (2, 8), (4, 8)):
        q = torch.zeros((q_start + 2, 1, 64), dtype=torch.bfloat16, device="npu")
        k = torch.zeros((k_start + 2, 1, 64), dtype=q.dtype, device=q.device)
        v = torch.full_like(k, 99)
        v[:2] = 1
        v[k_start:] = 7
        out, lse, *_ = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=_int32_npu([0, q_start, q_start + 2]),
            cu_seqlens_k=_int32_npu([0, k_start, k_start + 2]),
            seqused_q=used,
            seqused_k=used,
            max_seqlen_q=2,
            max_seqlen_k=2,
            num_splits=1,
            return_lse=True,
            scheduler_metadata=metadata,
        )
        torch.testing.assert_close(out[:2], v[:2], rtol=0, atol=0)
        torch.testing.assert_close(out[q_start:], v[k_start:], rtol=0, atol=0)
        expected_lse = torch.full_like(lse[:, :2], 2).log()
        torch.testing.assert_close(lse[:, :2], expected_lse, rtol=0, atol=1e-6)
        torch.testing.assert_close(lse[:, q_start:], expected_lse, rtol=0, atol=1e-6)


def test_950_static_metadata_reuse_across_kv_layouts():
    if "Ascend950" not in _device_name:
        pytest.skip("Ascend950-only split tiling ABI")
    q_len, kv_len, heads, dim, page_size = 8, 2048, 2, 64, 256
    q = make_random_tensor((q_len, heads, dim), torch.bfloat16, device="npu")
    k = make_random_tensor((kv_len, heads, dim), torch.bfloat16, device="npu")
    v = make_random_tensor((kv_len, heads, dim), torch.bfloat16, device="npu")
    paged_k = k.view(-1, page_size, heads, dim)
    paged_v = v.view(-1, page_size, heads, dim)
    table = torch.arange(kv_len // page_size, dtype=torch.int32, device="npu").view(1, -1)
    cu_q = _int32_npu([0, q_len])
    cu_k = _int32_npu([0, kv_len])
    used_k = _int32_npu([kv_len])
    metadata = get_scheduler_metadata(
        q_len,
        kv_len,
        heads,
        heads,
        dim,
        0,
        cu_seqlens_q=cu_q,
        seqused_k=used_k,
    )
    before = metadata.clone()
    for paged, scale in ((True, 0.05), (False, 0.2), (True, 0.2), (False, 0.05)):
        key, value = (paged_k, paged_v) if paged else (k, v)
        kwargs = dict(
            cu_seqlens_q=cu_q,
            cu_seqlens_k=None if paged else cu_k,
            seqused_k=used_k,
            page_table=table if paged else None,
            max_seqlen_q=q_len,
            max_seqlen_k=kv_len,
            num_splits=0,
            softmax_scale=scale,
            return_lse=True,
        )
        out, lse, *_ = flash_attn_varlen_func(q, key, value, scheduler_metadata=metadata, **kwargs)
        ref, ref_lse, *_ = flash_attn_varlen_func(
            q, key, value, disable_scheduler_metadata=True, **kwargs
        )
        assert_fa_close(out, ref, ref, name="shared static metadata out")
        assert_fa_close(lse, ref_lse, ref_lse, name="shared static metadata lse")
        assert torch.equal(metadata, before)

    # Cached metadata produced by the old single-buffer ABI must be regenerated.
    old_metadata = torch.zeros(3584, dtype=torch.uint8, device="npu")
    with pytest.raises(RuntimeError, match="incompatible.*size"):
        flash_attn_varlen_func(q, key, value, scheduler_metadata=old_metadata, **kwargs)


@pytest.mark.parametrize(
    "unsupported, value",
    [
        ("seqlen_k_new", 1),
        ("cu_seqlens_k_new", torch.tensor([0, 1], dtype=torch.int32)),
        ("leftpad_k", torch.tensor([1], dtype=torch.int32)),
        ("seqlen_k_per_split", 128),
        ("_arch", 950),
    ],
)
def test_950_scheduler_metadata_rejects_unsupported_parameters(unsupported, value):
    if "Ascend950" not in _device_name:
        pytest.skip("Ascend950-only API behavior")
    from flash_attn_npu_4.flash_attn_npu_interface_950 import get_scheduler_metadata

    with pytest.raises(ValueError, match="does not support|does not accept"):
        get_scheduler_metadata(
            max_seqlen_q=16,
            max_seqlen_k=16,
            nheads=4,
            nheads_kv=4,
            headdim=32,
            num_splits=1,
            seqused_k=torch.tensor([16], dtype=torch.int32, device="npu"),
            **{unsupported: value},
        )


WINDOW_SIZE = (-1, -1)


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
    return (diag < pre_token) | (diag > next_token)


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


def _metadata(
    *,
    batch_size,
    q_seqlen,
    kv_seqlen,
    num_heads,
    kv_heads,
    head_size,
    seqlens_q,
    seqlens_k,
    data_type,
    page_size=None,
    is_causal=False,
    window_size=WINDOW_SIZE,
    softcap=0.0,
    softmax_scale=None,
    num_splits=0,
):
    if "Ascend950" in _device_name:
        return get_scheduler_metadata(
            max_seqlen_q=q_seqlen,
            max_seqlen_k=kv_seqlen,
            nheads=num_heads,
            nheads_kv=kv_heads,
            headdim=head_size,
            num_splits=num_splits,
            headdim_v=head_size,
            causal=is_causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            seqused_q=seqlens_q,
            seqused_k=seqlens_k,
        )

    # Ascend910 uses the same Tri Dao FA4 signature. The metadata is reusable
    # static tiling only: dtype / page-size / softmax-scale / softcap are
    # per-call runtime values, so they are intentionally dropped here.
    return get_scheduler_metadata(
        max_seqlen_q=q_seqlen,
        max_seqlen_k=kv_seqlen,
        nheads=num_heads,
        nheads_kv=kv_heads,
        headdim=head_size,
        num_splits=num_splits,
        headdim_v=head_size,
        causal=is_causal,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
        seqused_q=seqlens_q,
        seqused_k=seqlens_k,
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


def _flash_attn_kvcache(
    query,
    key_cache,
    value_cache,
    cache_seqlens,
    page_table,
    scheduler_metadata,
    *,
    cu_seqlens_q=None,
    max_seqlen_q,
    max_seqlen_k=None,
    softmax_scale=None,
    causal=False,
    window_size=WINDOW_SIZE,
    softcap=0.0,
):
    return flash_attn_varlen_func(
        query,
        key_cache,
        value_cache,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=cache_seqlens,
        page_table=page_table,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        scheduler_metadata=scheduler_metadata,
        num_splits=0,
        return_lse=True,
    )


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


def test_flash_attn_varlen_metadata_flashdecode_matches_host_tiling():
    """Automatic AICPU metadata must preserve the paged FlashDecode path.

    ``num_splits > 1`` used to force host tiling because the metadata producer
    did not populate the FlashDecode schedules. Compare the new automatic
    metadata path against the explicit host-tiling fallback.
    """
    data_type = torch.bfloat16
    batch_size, q_seqlen, kv_seqlen = 2, 8, 2048
    num_heads = kv_heads = 8
    head_size = 64
    block_size = 128
    query = make_random_tensor(
        (batch_size * q_seqlen, num_heads, head_size), data_type, device="npu"
    )
    key_cache, value_cache, page_table = _make_paged_cache(
        batch_size, kv_seqlen, kv_heads, head_size, block_size, data_type
    )
    cache_seqlens = _int32_npu([kv_seqlen] * batch_size)
    cu_seqlens_q = _int32_npu([0, q_seqlen, 2 * q_seqlen])
    scale = head_size**-0.5

    out_metadata, lse_metadata, *_ = flash_attn_varlen_func(
        query,
        key_cache,
        value_cache,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=cache_seqlens,
        page_table=page_table,
        max_seqlen_q=q_seqlen,
        max_seqlen_k=kv_seqlen,
        softmax_scale=scale,
        num_splits=2,
        return_lse=True,
    )
    out_host, lse_host, *_ = flash_attn_varlen_func(
        query,
        key_cache,
        value_cache,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=cache_seqlens,
        page_table=page_table,
        max_seqlen_q=q_seqlen,
        max_seqlen_k=kv_seqlen,
        softmax_scale=scale,
        num_splits=2,
        return_lse=True,
        disable_scheduler_metadata=True,
    )

    assert out_metadata.shape == out_host.shape
    assert lse_metadata.shape == lse_host.shape
    assert_fa_close(out_metadata, out_host, out_host, name="metadata FlashDecode out")
    assert_fa_close(lse_metadata, lse_host, lse_host, name="metadata FlashDecode lse")


@pytest.mark.skipif("Ascend910" not in _device_name, reason="Ascend910 only")
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("num_heads,kv_heads", [(0, 1), (3, 0)])
@pytest.mark.parametrize("disable_scheduler_metadata", [True, False])
def test_forward_rejects_zero_heads(varlen, num_heads, kv_heads, disable_scheduler_metadata):
    q = torch.zeros((1, 8, num_heads, 64), dtype=torch.bfloat16, device="npu")
    k = torch.zeros((1, 8, kv_heads, 64), dtype=q.dtype, device=q.device)
    v = torch.zeros_like(k)
    message = (
        "heads in query and key/value must be positive"
        if disable_scheduler_metadata
        else "invalid batch or head dimensions"
    )
    with pytest.raises(RuntimeError, match=message):
        if varlen:
            cu = _int32_npu([0, 8])
            flash_attn_varlen_func(
                q[0],
                k[0],
                v[0],
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=8,
                max_seqlen_k=8,
                disable_scheduler_metadata=disable_scheduler_metadata,
            )
        else:
            flash_attn_func(q, k, v, disable_scheduler_metadata=disable_scheduler_metadata)


@pytest.mark.skipif("Ascend910" not in _device_name, reason="Ascend910-only FD tiling ABI")
@pytest.mark.parametrize(
    ("num_splits", "expected_fd"),
    [(0, True), (1, False), (2, True)],
)
def test_flashdecode_respects_num_splits(num_splits, expected_fd):
    """num_splits=1 disables FD; 0 is auto and values >1 request splitting."""
    batch_size, q_seqlen, kv_seqlen = 1, 8, 4096
    num_heads, kv_heads, head_size = 32, 2, 128
    used_k = _int32_npu([kv_seqlen])

    scheduler_metadata = get_scheduler_metadata(
        max_seqlen_q=q_seqlen,
        max_seqlen_k=kv_seqlen,
        nheads=num_heads,
        nheads_kv=kv_heads,
        headdim=head_size,
        headdim_v=head_size,
        num_splits=num_splits,
        seqused_k=used_k,
    )
    torch.npu.synchronize()

    # FAInferStaticTilingData uint32 fields: totalSplitNodeNum,
    # needCoreNum, flashDecodeFlag and numSplits at word offsets 30..33.
    tiling_words = scheduler_metadata.cpu().view(torch.int32)
    assert bool(tiling_words[32].item()) is expected_fd
    assert tiling_words[33].item() == max(num_splits, 1)
    if expected_fd:
        assert tiling_words[30].item() > 0
        assert tiling_words[31].item() > batch_size * kv_heads
    else:
        assert tiling_words[30].item() == 0
        assert tiling_words[31].item() == 0


@pytest.mark.skipif("Ascend910" not in _device_name, reason="Ascend910-only FD tiling ABI")
@pytest.mark.parametrize("metadata_path", [True, False])
def test_flashdecode_is_independent_of_kv_storage_and_q_layout(metadata_path):
    """One logical FD shape must work for dense/paged KV and BSND/TND Q."""
    batch_size, q_seqlen, kv_seqlen = 1, 8, 4096
    num_heads, kv_heads, head_size, page_size = 32, 2, 128, 128
    query = make_random_tensor(
        (batch_size, q_seqlen, num_heads, head_size), torch.float16, device="npu"
    )
    key = make_random_tensor(
        (batch_size, kv_seqlen, kv_heads, head_size), torch.float16, device="npu"
    )
    value = make_random_tensor(
        (batch_size, kv_seqlen, kv_heads, head_size), torch.float16, device="npu"
    )
    cu_q = _int32_npu([0, q_seqlen])
    cu_k = _int32_npu([0, kv_seqlen])
    used_k = _int32_npu([kv_seqlen])
    page_table = torch.arange(kv_seqlen // page_size, dtype=torch.int32, device="npu").view(
        batch_size, -1
    )
    paged_key = key.view(-1, page_size, kv_heads, head_size)
    paged_value = value.view(-1, page_size, kv_heads, head_size)

    scheduler_metadata = get_scheduler_metadata(
        max_seqlen_q=q_seqlen,
        max_seqlen_k=kv_seqlen,
        nheads=num_heads,
        nheads_kv=kv_heads,
        headdim=head_size,
        headdim_v=head_size,
        num_splits=0,
        seqused_k=used_k,
    )
    torch.npu.synchronize()
    # FAInferStaticTilingData: needCoreNum and flashDecodeFlag are uint32
    # fields at byte offsets 124 and 128 respectively.
    tiling_words = scheduler_metadata.cpu().view(torch.int32)
    assert tiling_words[32].item() == 1
    assert tiling_words[31].item() > batch_size * kv_heads

    scheduling = (
        {"scheduler_metadata": scheduler_metadata, "num_splits": 0}
        if metadata_path
        else {"disable_scheduler_metadata": True, "num_splits": 2}
    )
    common = dict(
        max_seqlen_q=q_seqlen,
        max_seqlen_k=kv_seqlen,
        causal=True,
        return_lse=True,
        **scheduling,
    )
    cases = {
        "dense_bsnd": (query, key, value, {}),
        "dense_tnd": (
            query.view(-1, num_heads, head_size),
            key.view(-1, kv_heads, head_size),
            value.view(-1, kv_heads, head_size),
            {"cu_seqlens_q": cu_q, "cu_seqlens_k": cu_k},
        ),
        "paged_bsnd": (
            query,
            paged_key,
            paged_value,
            {"seqused_k": used_k, "page_table": page_table},
        ),
        "paged_tnd": (
            query.view(-1, num_heads, head_size),
            paged_key,
            paged_value,
            {"cu_seqlens_q": cu_q, "seqused_k": used_k, "page_table": page_table},
        ),
    }
    results = {
        name: flash_attn_varlen_func(q, k, v, **case_kwargs, **common)[:2]
        for name, (q, k, v, case_kwargs) in cases.items()
    }
    reference_out, reference_lse = results["dense_bsnd"]
    for name, (output, lse) in results.items():
        torch.testing.assert_close(
            output.view_as(reference_out),
            reference_out,
            rtol=2e-3,
            atol=2e-3,
            msg=lambda message, case_name=name: f"{case_name} output: {message}",
        )
        torch.testing.assert_close(
            lse.view_as(reference_lse),
            reference_lse,
            rtol=2e-3,
            atol=2e-3,
            msg=lambda message, case_name=name: f"{case_name} LSE: {message}",
        )


@pytest.fixture
def metadata_spy(monkeypatch):
    """Record scheduler-metadata construction for the dense and varlen paths."""
    calls = []
    if "Ascend950" in _device_name:
        from flash_attn_npu_4 import flash_attn_npu_interface_950 as interface

        # Ascend910 builds dense-path metadata on the host; Ascend950 leaves
        # the fixed-length path to the C++ host tiler.
        original_get = interface.get_scheduler_metadata

        def _get_spy(*args, **kwargs):
            calls.append((args, kwargs))
            return original_get(*args, **kwargs)

        monkeypatch.setattr(interface, "get_scheduler_metadata", _get_spy)

        # The variable-length path still asks the kernel to build metadata.
        target, name = interface.flash_attn_npu_4_950, "fwd"
        original_fwd = getattr(target, name)

        def _fwd_spy(*args, **kwargs):
            if kwargs.get("build_scheduler_metadata"):
                calls.append((args, kwargs))
            return original_fwd(*args, **kwargs)

        monkeypatch.setattr(target, name, _fwd_spy)
        return calls

    from flash_attn_npu_4 import flash_attn_npu_interface as interface

    target, name = interface, "get_scheduler_metadata"
    original = getattr(target, name)

    def _spy(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(target, name, _spy)
    return calls


@pytest.mark.golden_api("flash_attn_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal",
    FLASH_ATTN_FUNC_CASES,
)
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
        return_lse=True,
    )
    # Dense forward uses host tiling by default on both devices.
    assert len(metadata_spy) == 0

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
    # Ascend910 defaults to metadata-free; Ascend950 builds metadata by default.
    expected_default_calls = 1 if "Ascend950" in _device_name else 0
    assert len(metadata_spy) == expected_default_calls

    # Explicitly enabling metadata adds one request on either device.
    output_meta = flash_attn_varlen_func(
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
        disable_scheduler_metadata=False,
    )
    assert len(metadata_spy) == expected_default_calls + 1
    # Unused Q/KV tails are undefined in both paths; compare only used prefixes.
    for batch_idx in range(batch_size):
        q_start = q_offsets[batch_idx]
        used_q = used_q_lengths[batch_idx]
        torch.testing.assert_close(
            output_meta[q_start : q_start + used_q], output_npu[q_start : q_start + used_q]
        )

    if add_unused_qkv:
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
            disable_scheduler_metadata=True,
        )
        assert len(metadata_spy) == expected_default_calls + 1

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


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, block_size, is_causal",
    KV_CACHE_BSND_CASES,
)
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
        seqlens_k=cache_seqlens,
        seqlens_q=None,
        data_type=data_type,
        page_size=block_size,
        is_causal=is_causal,
    )
    output_npu, softmax_lse_npu, *_ = _flash_attn_kvcache(
        query,
        key_cache,
        value_cache,
        cache_seqlens,
        page_table,
        scheduler_metadata,
        max_seqlen_q=q_seqlen,
        causal=is_causal,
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


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, block_size, is_causal",
    KV_CACHE_TND_CASES,
)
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
    cu_seqlens_q = _int32_npu(q_offsets)
    cache_seqlens = _int32_npu([kv_seqlen] * batch_size)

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
        seqlens_k=cache_seqlens,
        seqlens_q=_int32_npu([q_seqlen] * batch_size),
        data_type=data_type,
        page_size=block_size,
        is_causal=is_causal,
    )
    output_npu, softmax_lse_npu, *_ = _flash_attn_kvcache(
        query,
        key_cache,
        value_cache,
        cache_seqlens,
        page_table,
        scheduler_metadata,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=q_seqlen,
        causal=is_causal,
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


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.parametrize("is_causal", [False])
def test_flash_attn_kvcache_metadata_flash_decode(is_causal):
    """FD + metadata path with idle cores (needCoreNum < blockDim)."""
    batch_size, num_heads, kv_heads = 1, 1, 1
    q_seqlen, kv_seqlen, head_size, block_size = 1, 1024, 128, 128
    data_type = torch.bfloat16

    query = make_random_tensor(
        (q_seqlen, num_heads, head_size), data_type, low=-1.0, high=1.0, device="npu"
    )
    key_cache, value_cache, page_table = _make_paged_cache(
        batch_size, kv_seqlen, kv_heads, head_size, block_size, data_type
    )
    cu_seqlens_q = _int32_npu([0, q_seqlen])
    cache_seqlens = _int32_npu([kv_seqlen])
    scale = 1.0 / (head_size**0.5)

    scheduler_metadata = _metadata(
        batch_size=batch_size,
        q_seqlen=q_seqlen,
        kv_seqlen=kv_seqlen,
        num_heads=num_heads,
        kv_heads=kv_heads,
        head_size=head_size,
        seqlens_k=cache_seqlens,
        seqlens_q=_int32_npu([q_seqlen] * batch_size),
        data_type=data_type,
        page_size=block_size,
        is_causal=is_causal,
    )
    output_npu, softmax_lse_npu, *_ = _flash_attn_kvcache(
        query,
        key_cache,
        value_cache,
        cache_seqlens,
        page_table,
        scheduler_metadata,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=q_seqlen,
        softmax_scale=scale,
        causal=is_causal,
    )

    key_cache_cpu = key_cache.detach().cpu()
    value_cache_cpu = value_cache.detach().cpu()
    page_table_cpu = page_table.cpu()
    _assert_bsnd_matches_ref(
        output_npu.reshape(batch_size, q_seqlen, num_heads, head_size),
        softmax_lse_npu.reshape(batch_size, num_heads, q_seqlen),
        query.reshape(batch_size, q_seqlen, num_heads, head_size),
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


FLASH_ATTN_FUNC_SWA_CASES = [
    # data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal, window_size
    (torch.bfloat16, 2, 4, 4, 1024, 1024, 128, False, (256, 256)),
    (torch.bfloat16, 2, 4, 2, 1024, 1024, 128, True, (512, -1)),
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
        return_lse=True,
    )
    # Dense forward uses host tiling by default on both devices.
    assert len(metadata_spy) == 0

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
    if "Ascend950" in _device_name and softcap != 0.0:
        pytest.skip("Ascend950 FA4 kernel does not support softcap")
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
        return_lse=True,
    )
    # Dense forward uses host tiling by default on both devices.
    assert len(metadata_spy) == 0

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
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=q_seqlen,
        max_seqlen_k=kv_seqlen,
        softmax_scale=scale,
        causal=is_causal,
        window_size=window_size,
        num_splits=1,
    )
    # Ascend910 defaults to metadata-free; Ascend950 builds metadata by default.
    expected_default_calls = 1 if "Ascend950" in _device_name else 0
    assert len(metadata_spy) == expected_default_calls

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


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, block_size, is_causal, window_size, softcap",
    KV_CACHE_SWA_SOFTCAP_CASES,
)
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
):
    if "Ascend950" in _device_name and softcap != 0.0:
        pytest.skip("Ascend950 FA4 kernel does not support softcap")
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
        seqlens_k=cache_seqlens,
        seqlens_q=None,
        data_type=data_type,
        page_size=block_size,
        is_causal=is_causal,
        window_size=window_size,
        softcap=softcap,
    )
    output_npu, softmax_lse_npu, *_ = _flash_attn_kvcache(
        query,
        key_cache,
        value_cache,
        cache_seqlens,
        page_table,
        scheduler_metadata,
        max_seqlen_q=q_seqlen,
        causal=is_causal,
        window_size=window_size,
        softcap=softcap,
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
        window_size=window_size,
        softcap=softcap,
    )


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, block_size, is_causal, window_size, softcap",
    KV_CACHE_PAGED_SHORT_KV_WINDOW_CASES,
    ids=["noncausal-window-collapses", "causal-window-collapses"],
)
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
    """An explicit capacity bound controls the window on both metadata paths."""
    if "Ascend950" in _device_name and softcap != 0.0:
        pytest.skip("Ascend950 FA4 kernel does not support softcap")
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

    def _mask_kind(bound):
        wl, wr = window_size
        if bound > 0 and wl >= bound:
            wl = -1
        if bound > 0 and wr >= bound:
            wr = -1
        if is_causal:
            wr = 0
        is_c = wl < 0 and wr == 0
        is_l = (wl >= 0 or wr >= 0) and not is_c
        return (is_c, is_l)

    assert _mask_kind(capacity) != _mask_kind(kv_seqlen)

    scheduler_metadata = _metadata(
        batch_size=batch_size,
        q_seqlen=q_seqlen,
        kv_seqlen=capacity,
        num_heads=num_heads,
        kv_heads=kv_heads,
        head_size=head_size,
        seqlens_q=None,
        seqlens_k=cache_seqlens,
        data_type=data_type,
        page_size=block_size,
        is_causal=is_causal,
        window_size=window_size,
        softcap=softcap,
        softmax_scale=scale,
    )

    def _run(metadata):
        out, lse, *_ = _flash_attn_kvcache(
            query,
            key_cache,
            value_cache,
            cache_seqlens,
            page_table,
            metadata,
            max_seqlen_q=q_seqlen,
            # This test explicitly exercises capacity-based normalization.
            # Omission now infers the used length in the automatic path.
            max_seqlen_k=capacity,
            softmax_scale=scale,
            causal=is_causal,
            window_size=window_size,
            softcap=softcap,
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


def test_950_flashdecode_with_empty_batches_matches_active_sequence():
    if "Ascend950" not in _device_name:
        pytest.skip("Ascend950 FlashDecode task scheduling")

    torch.manual_seed(17)
    heads, dim, q_len, k_len = 4, 128, 3, 2048
    q, k, v = [
        (torch.randn(length, heads, dim) * 0.4).to(dtype=torch.bfloat16, device="npu")
        for length in (q_len, k_len, k_len)
    ]
    # The third sequence is active. Normal forward can group its four KV
    # heads, whereas the split-KV combiner owns one base task per head.
    cu_q = torch.tensor([0] * 3 + [q_len] * 62, dtype=torch.int32, device="npu")
    used_k = torch.tensor([0, 0, k_len] + [0] * 61, dtype=torch.int32, device="npu")
    page = torch.arange(k_len // 128, dtype=torch.int32, device="npu").repeat(64, 1)
    k = k.reshape(-1, 128, heads, dim)
    v = v.reshape_as(k)
    args = dict(max_seqlen_q=q_len, max_seqlen_k=k_len, num_splits=2, return_lse=True)
    actual_o, actual_lse, *_ = flash_attn_varlen_func(
        q, k, v, cu_seqlens_q=cu_q, seqused_k=used_k, page_table=page, **args
    )
    single_q = torch.tensor([0, q_len], dtype=torch.int32, device="npu")
    expected_o, expected_lse, *_ = flash_attn_varlen_func(
        q, k, v, cu_seqlens_q=single_q, seqused_k=used_k[2:3], page_table=page[2:3], **args
    )
    torch.testing.assert_close(actual_o, expected_o, rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(actual_lse, expected_lse, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif("Ascend950" not in _device_name, reason="Ascend950-only metadata FlashDecode")
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("num_splits", [0, 2, 4])
@pytest.mark.parametrize(
    "q_len, kv_len, heads, kv_heads, head_size, auto_fd",
    [
        (16, 4096, 8, 2, 128, True),
        (1, 8192, 8, 1, 128, True),
        # Several Q rows per base task. The auto planner gates these harder
        # (fwd_tiling_policy.h: FdMultiRowSplitCount) and leaves this one
        # unsplit: 8 base tasks of 16 KV tiles already run in one wave, and on
        # the host path splitting them measures the same latency as the
        # round-robin baseline (75-80us, launch bound), so the combine pass
        # cannot pay for itself. An explicit num_splits still forces the split.
        (8, 2048, 16, 4, 64, False),
        (16, 2048, 8, 2, 512, True),
    ],
)
def test_950_flashdecode_metadata_is_storage_agnostic(
    q_len, kv_len, heads, kv_heads, head_size, auto_fd, num_splits, causal
):
    """The FD plan only depends on used lengths, heads and num_splits.

    Paged vs dense KV and BSND/TND Q storage are forward-side choices, so the
    standalone metadata must select FlashDecode for both. `auto_fd` records the
    plan the shared Host/AICPU auto scheduler picks for num_splits == 0; the
    metadata must reproduce it, otherwise forward and metadata disagree.
    """
    metadata = get_scheduler_metadata(
        max_seqlen_q=q_len,
        max_seqlen_k=kv_len,
        nheads=heads,
        nheads_kv=kv_heads,
        headdim=head_size,
        num_splits=num_splits,
        causal=causal,
        seqused_k=_int32_npu([kv_len] * 2),
    )
    if num_splits == 0 and not auto_fd:
        assert _fd_word(metadata, 24) == 0
        return
    _assert_950_flashdecode_metadata(metadata)


@pytest.mark.skipif("Ascend950" not in _device_name, reason="Ascend950-only metadata FlashDecode")
def test_950_flashdecode_metadata_rejects_ineligible_shapes():
    common = dict(nheads=8, nheads_kv=2, headdim=128, seqused_k=_int32_npu([4096]))

    def fd_flag(**kwargs):
        args = dict(max_seqlen_q=16, max_seqlen_k=4096, num_splits=0, **common)
        args.update(kwargs)
        return _fd_word(get_scheduler_metadata(**args), 24)

    assert fd_flag() == 1
    # An explicit num_splits == 1 is a hard veto.
    assert fd_flag(num_splits=1) == 0
    # So is a sliding window (the combine pass cannot rebuild the mask).
    assert fd_flag(window_size_left=64, window_size_right=-1) == 0
    # More than one 16-row Q tile per base task does not fit the partial plan.
    assert fd_flag(max_seqlen_q=64) == 0
    # Grouped Q rows must stay within the 128-row partial capacity.
    assert fd_flag(nheads=32, nheads_kv=2) == 0
    # Too few KV tiles are not worth splitting (used lengths decide, not the
    # declared max_seqlen_k).
    assert fd_flag(max_seqlen_k=512, seqused_k=_int32_npu([512])) == 0
