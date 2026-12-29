"""Regression tests for paged Flash Decode on Ascend 910."""

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
if not torch_npu.npu.device_count() or "Ascend910" not in torch_npu.npu.get_device_name():
    pytest.skip("Requires the Ascend 910 Flash Decode kernels", allow_module_level=True)


def _decode(version, q, k, v, lengths, *, splits=2, append=0):
    """Use contiguous pages and normalize the three public APIs to BSND and BNS."""
    batch, seqlen, heads, dim = q.shape
    q = q.npu()
    k = k.reshape(-1, 256, 1, dim).npu()
    v = v.reshape_as(k).npu()
    pages = torch.arange(k.shape[0], dtype=torch.int32).reshape(batch, -1).npu()
    used = torch.tensor(lengths, dtype=torch.int32).npu()
    kwargs = dict(causal=True, softmax_scale=1.0, num_splits=splits)
    if version == 2:
        from flash_attn_npu import flash_attn_with_kvcache

        kwargs.update(block_table=pages)
    else:
        q = q.flatten(0, 1)
        kwargs.update(
            page_table=pages,
            cu_seqlens_q=(torch.arange(batch + 1, dtype=torch.int32) * seqlen).npu(),
            max_seqlen_q=seqlen,
        )
        if version == 3:
            from flash_attn_npu_3 import flash_attn_with_kvcache

    if version == 4:
        from flash_attn_npu_4 import flash_attn_varlen_func

        out, lse, *_ = flash_attn_varlen_func(
            q, k, v, seqused_k=used, max_seqlen_k=max(lengths), return_lse=True, **kwargs
        )
    else:
        if append:
            new_k = q.new_zeros((batch, append, 1, dim))
            kwargs.update(k=new_k, v=torch.ones_like(new_k))
        out, lse = flash_attn_with_kvcache(
            q, k, v, cache_seqlens=used, return_softmax_lse=True, **kwargs
        )

    if version != 2:
        lse = lse.reshape(heads, batch, seqlen).transpose(0, 1)
    return out.cpu().reshape(batch, seqlen, heads, dim), lse.cpu()


@pytest.mark.parametrize("version", [2, 3, 4])
@pytest.mark.parametrize("cached", [0, 4])
def test_paged_decode_invalid_rows(version, cached):
    # The long sequence enables FD. Even an empty first sequence must write O and LSE.
    q = torch.zeros((2, 8, 1, 64), dtype=torch.float16)
    k = q.new_zeros((2, 4096, 1, 64))
    out, lse = _decode(version, q, k, torch.ones_like(k), [cached, 4096])
    _check_uniform(out, lse, [cached, 4096])


@pytest.mark.parametrize("version", [2, 3])
def test_paged_decode_append_invalid_rows(version):
    # The second split starts at logical key 2, within the partially filled page.
    q = torch.zeros((2, 8, 1, 64), dtype=torch.float16)
    k = q.new_zeros((2, 4352, 1, 64))
    out, lse = _decode(version, q, k, torch.ones_like(k), [2, 4096], append=2)
    _check_uniform(out, lse, [4, 4098])


def _check_uniform(out, lse, lengths):
    count = (torch.tensor(lengths)[:, None] - 7 + torch.arange(8)).clamp_min(0)
    expected_o = (count > 0).to(out.dtype)[:, :, None, None].expand_as(out)
    expected_lse = count.float().log().masked_fill(count == 0, torch.inf)
    torch.testing.assert_close(out, expected_o, rtol=0, atol=0)
    torch.testing.assert_close(lse, expected_lse[:, None, :], rtol=0, atol=1e-5)


@pytest.mark.parametrize("version", [2, 3, 4])
def test_paged_decode_masked_split_overflow(version):
    # For the first four queries, only the first split is visible. The masked
    # split can overflow its FP32 accumulator even though all inputs are finite.
    q = torch.zeros((2, 8, 1, 64), dtype=torch.bfloat16)
    q[..., 0] = 1
    k = q.new_zeros((2, 4096, 1, 64))
    k[0, 513:516, 0, 0] = -100
    v = torch.ones_like(k)
    v[0, 512] = 0
    v[0, 513:516] = 2.0**127
    out, lse = _decode(version, q, k, v, [516, 4096])
    torch.testing.assert_close(out[0, :4], torch.ones_like(out[0, :4]), rtol=0, atol=0)
    expected_lse = torch.arange(509, 513, dtype=torch.float32).log()
    torch.testing.assert_close(lse[0, 0, :4], expected_lse, rtol=0, atol=1e-5)


@pytest.mark.parametrize("version", [2, 3, 4])
@pytest.mark.parametrize("heads", [40, 42])
def test_paged_decode_wide_split_reduction(version, heads):
    if torch.npu.get_device_properties(torch.npu.current_device()).cube_core_num < 20:
        pytest.skip("Requires 20 KV splits")
    # The second vector subblock needs 80 or 88 aligned columns and 24 padded splits.
    q = torch.zeros((1, 3, heads, 64), dtype=torch.float16)
    q[..., 0] = 1
    k = q.new_zeros((1, 10240, 1, 64))
    k[:, -512:, 0, 0] = -10
    v = torch.ones_like(k)
    v[:, -512:] = 0
    out, lse = _decode(version, q, k, v, [10240], splits=20)
    denom = 9728 + torch.arange(510, 513) * torch.exp(torch.tensor(-10.0))
    expected_o = (9728 / denom).to(q.dtype)[None, :, None, None].expand_as(out)
    torch.testing.assert_close(out, expected_o, rtol=0, atol=0.002)
    torch.testing.assert_close(lse, denom.log().expand_as(lse), rtol=0, atol=1e-5)


def test_fa2_paged_decode_output_tile_alignment():
    # Each subblock handles 48 rows. A 32 KiB buffer fits 42 rows of D=192,
    # so the next broadcast must start at a smaller, 8-float-aligned offset.
    q = torch.zeros((1, 1, 96, 192), dtype=torch.float16)
    scores = (torch.arange(96) % 17 - 8).float() / 4
    q[0, 0, :, 0] = scores
    k = q.new_zeros((1, 4096, 1, 192))
    k[:, 2048:, 0, 0] = 1
    v = torch.zeros_like(k)
    v[:, 2048:] = 1
    out, lse = _decode(2, q, k, v, [4096])
    expected_o = scores.sigmoid().to(q.dtype)[:, None].expand(96, 192)
    expected_lse = (2048 * (1 + scores.exp())).log()
    torch.testing.assert_close(out[0, 0], expected_o, rtol=0, atol=0.001)
    torch.testing.assert_close(lse[0, :, 0], expected_lse, rtol=0, atol=1e-5)
