# Copyright (c) 2026, Minghua Shen.

"""Shared data, paged-KV, and mask construction utilities for attention tests."""

import os
import pytest
import torch
import time

from tests.common.timing import record

CASE_SEED = 42


def make_alibi_slopes(batch_size, num_heads):
    """Create the standard ALiBi slope table [batch_size, num_heads] on CPU fp32."""
    slopes = torch.tensor([0.5 / (2**h) for h in range(num_heads)], dtype=torch.float32)
    return slopes.unsqueeze(0).repeat(batch_size, 1)


def make_random_tensor(
    shape,
    data_type,
    *,
    low=-5.0,
    high=5.0,
    generator=None,
    device=None,
    requires_grad=False,
):
    """Create a random test tensor with consistent dtype, range, device, and grad settings.

    Random values are generated on CPU before moving to the target device to
    preserve the existing random-number order and reproducibility.
    """
    started = time.perf_counter()
    tensor = low + (high - low) * torch.rand(shape, generator=generator)
    tensor = tensor.to(data_type)
    record("input_cpu", time.perf_counter() - started)
    if device is not None:
        if device == "npu":
            started = time.perf_counter()
            tensor = tensor.npu()
            if os.environ.get("CI_TIMING_SYNC", "0") == "1":
                torch.npu.synchronize()
            record("h2d", time.perf_counter() - started)
        else:
            tensor = tensor.to(device)
    return tensor.requires_grad_(requires_grad)


def make_attention_inputs(
    query_shape,
    key_shape,
    value_shape,
    dout_shape,
    data_type,
    *,
    generator=None,
    device=None,
    requires_grad=(True, True, True),
):
    """Create attention Q, K, V, and backward dout inputs consistently.

    Q/K/V use ``[-5, 5]`` by default, while dout uses ``[-1, 1]``. The caller
    supplies all input shapes, allowing reuse for BSND, packed TND, and paged
    KV. Each paged-KV test still constructs its own block table.
    """
    query = make_random_tensor(
        query_shape,
        data_type,
        generator=generator,
        device=device,
        requires_grad=requires_grad[0],
    )
    key = make_random_tensor(
        key_shape,
        data_type,
        generator=generator,
        device=device,
        requires_grad=requires_grad[1],
    )
    value = make_random_tensor(
        value_shape,
        data_type,
        generator=generator,
        device=device,
        requires_grad=requires_grad[2],
    )
    dout = make_random_tensor(
        dout_shape,
        data_type,
        low=-1.0,
        high=1.0,
        generator=generator,
        device=device,
    )
    return query, key, value, dout


def make_cu_seqlens(seqlens):
    """Convert per-batch sequence lengths to cumulative int32 offsets.

    Returns a CPU tensor of length ``len(seqlens) + 1`` whose first element is
    zero and whose last element is the sum of all sequence lengths. It can be
    passed directly as ``cu_seqlens`` for variable-length attention.
    """
    cu = torch.zeros(len(seqlens) + 1, dtype=torch.int32)
    for i, seqlen in enumerate(seqlens, start=1):
        cu[i] = cu[i - 1] + int(seqlen)
    return cu


def make_varlen_seqlens(batch_size, max_seqlen_q, max_seqlen_k, seed=CASE_SEED):
    """Generate reproducible variable Q/KV sequence lengths.

    Following Tri Dao's tests, valid lengths are sampled near the maximum from
    ``[max_seqlen - 20, max_seqlen]``. Returns separate Python lists for Q and
    KV lengths. A dedicated generator keeps these lengths independent of the
    order in which other random tensors are created.
    """
    generator = torch.Generator().manual_seed(seed)
    min_q = max(1, max_seqlen_q - 20)
    min_k = max(1, max_seqlen_k - 20)
    seqlens_q = torch.randint(min_q, max_seqlen_q + 1, (batch_size,), generator=generator).tolist()
    seqlens_k = []
    for q_seqlen in seqlens_q:
        # Keep the Tri Dao near-max distribution while preserving the
        # q_seqlen <= kv_seqlen contract used by the NPU varlen causal path.
        k_low = max(min_k, q_seqlen)
        if k_low > max_seqlen_k:
            k_low = max_seqlen_k
        seqlens_k.append(
            int(torch.randint(k_low, max_seqlen_k + 1, (1,), generator=generator).item())
        )
    return seqlens_q, seqlens_k


def make_varlen_seqlens_with_unused(
    batch_size, max_seqlen_q, max_seqlen_k, is_causal, seed=CASE_SEED
):
    """Generate allocated and used lengths for the Tri Dao unused-token path."""
    # Use a separate reproducible stream for the second prefix sample.
    generator = torch.Generator().manual_seed(seed + 1)
    q_lengths_a, k_lengths_a = make_varlen_seqlens(
        batch_size, max_seqlen_q, max_seqlen_k, seed=seed
    )
    q_lengths_b = torch.randint(
        max(1, max_seqlen_q - 20),
        max_seqlen_q + 1,
        (batch_size,),
        generator=generator,
    ).tolist()
    k_lengths_b = torch.randint(
        max(1, max_seqlen_k - 20),
        max_seqlen_k + 1,
        (batch_size,),
        generator=generator,
    ).tolist()
    allocated_q = [max(a, b) for a, b in zip(q_lengths_a, q_lengths_b)]
    allocated_k = [max(a, b) for a, b in zip(k_lengths_a, k_lengths_b)]
    used_q = [min(a, b) for a, b in zip(q_lengths_a, q_lengths_b)]
    used_k = [min(a, b) for a, b in zip(k_lengths_a, k_lengths_b)]
    if is_causal:
        used_q = [min(q, k) for q, k in zip(used_q, used_k)]
    return allocated_q, allocated_k, used_q, used_k


def make_packed_random_tensor(
    seqlens,
    max_seqlen,
    num_heads,
    head_size,
    data_type,
    *,
    generator=None,
    device=None,
    requires_grad=False,
):
    """Generate random TND inputs using Tri Dao's padded-to-unpadded flow."""
    padded = make_random_tensor(
        (len(seqlens), max_seqlen, num_heads, head_size),
        data_type,
        generator=generator,
    )
    started = time.perf_counter()
    valid = torch.arange(max_seqlen) < torch.tensor(seqlens)[:, None]
    packed = padded[valid]
    record("pack", time.perf_counter() - started)
    if device is not None:
        if device == "npu":
            started = time.perf_counter()
            packed = packed.npu()
            if os.environ.get("CI_TIMING_SYNC", "0") == "1":
                torch.npu.synchronize()
            record("h2d", time.perf_counter() - started)
        else:
            packed = packed.to(device)
    return packed.detach().requires_grad_(requires_grad)


def pad_packed_tensor(packed, seqlens, max_seqlen):
    """Restore a packed TND tensor to a padded 4D tensor using ``seqlens``."""
    valid = (
        torch.arange(max_seqlen, device=packed.device)
        < torch.as_tensor(seqlens, device=packed.device)[:, None]
    )
    padded = torch.zeros(
        (len(seqlens), max_seqlen, *packed.shape[1:]),
        dtype=packed.dtype,
        device=packed.device,
    )
    padded[valid] = packed
    return padded


def make_block_table(batch_size, kv_seqlen, block_size):
    """Create a paged-KV index table with contiguous physical blocks per batch.

    Returns an int32 CPU tensor shaped
    ``[batch_size, ceil(kv_seqlen / block_size)]``. Each row represents one
    batch, with contiguous physical block indices that do not overlap batches.
    """
    blocks_per_sequence = (kv_seqlen + block_size - 1) // block_size
    return torch.arange(
        batch_size * blocks_per_sequence,
        dtype=torch.int32,
    ).reshape(batch_size, blocks_per_sequence)


def make_paged_kv_cache(
    batch_size,
    kv_seqlen,
    block_size,
    kv_heads,
    head_size,
    data_type,
    *,
    device="npu",
    requires_grad=False,
    generator=None,
):
    """Allocate paged K/V caches matching ``make_block_table``'s block count.

    ``make_block_table`` assigns ``ceil(kv_seqlen/block_size)`` physical blocks
    to each batch, so the cache must contain
    ``batch_size * ceil(kv_seqlen/block_size)`` blocks. Otherwise, long-KV
    cases such as Tri Dao's ``(1, 131072)`` can make the block table reference
    nonexistent blocks, causing a kernel-side DDR overrun (AICore exception
    0x800000) and cascading failures in later cases.
    """
    num_blocks = batch_size * ((kv_seqlen + block_size - 1) // block_size)
    key_cache = make_random_tensor(
        (num_blocks, block_size, kv_heads, head_size),
        data_type,
        generator=generator,
        device=device,
        requires_grad=requires_grad,
    )
    value_cache = make_random_tensor(
        (num_blocks, block_size, kv_heads, head_size),
        data_type,
        generator=generator,
        device=device,
        requires_grad=requires_grad,
    )
    return key_cache, value_cache


def gather_paged_kv(key_cache, value_cache, block_table_row, kv_seqlen, block_size):
    """Gather valid-length K/V values from paged indices for one batch.

    The first two dimensions of ``key_cache`` and ``value_cache`` are the
    physical block and in-block offset. ``block_table_row`` maps logical blocks
    to physical block indices. The returned K/V tensors both have
    ``kv_seqlen`` as their first dimension, and vectorized indexing preserves
    the input cache's autograd path.
    """
    block_table_row = block_table_row.to(device=key_cache.device, dtype=torch.long)
    positions = torch.arange(kv_seqlen, device=key_cache.device)
    block_indices = block_table_row[positions // block_size]
    block_offsets = positions % block_size
    return (
        key_cache[block_indices, block_offsets],
        value_cache[block_indices, block_offsets],
    )


def gather_paged_kv_batch(key_cache, value_cache, block_tables, kv_seqlen, block_size):
    """Batched paged-KV gather returning ``[B, kv_seqlen, H, D]``."""
    block_tables = block_tables.to(device=key_cache.device, dtype=torch.long)
    positions = torch.arange(kv_seqlen, device=key_cache.device)
    block_indices = block_tables[:, positions // block_size]
    block_offsets = positions % block_size
    return (
        key_cache[block_indices, block_offsets[None, :]],
        value_cache[block_indices, block_offsets[None, :]],
    )


def make_local_attention_mask(q_seqlen, kv_seqlen, window_size_left, window_size_right):
    """Build a right-aligned boolean mask for local attention.

    Returns a CPU tensor shaped ``[q_seqlen, kv_seqlen]``. ``True`` marks Q/KV
    positions outside the left/right window that the reference must mask.
    """
    left_boundary = kv_seqlen - q_seqlen - window_size_left
    right_boundary = kv_seqlen - q_seqlen + window_size_right
    row = torch.arange(q_seqlen)[:, None]
    col = torch.arange(kv_seqlen)[None, :]
    mask = torch.zeros(q_seqlen, kv_seqlen, dtype=torch.bool)
    if window_size_left >= 0:
        mask |= col - row < left_boundary
    if window_size_right >= 0:
        mask |= col - row > right_boundary
    return mask


def make_golden_attention_mask(q_seqlen, kv_seqlen, is_causal, window_size_left, window_size_right):
    """Build the reference directly from the API inequalities, without Host rewrites.

    Negative sides are unlimited; causal takes precedence over the right side.
    Returns (mask, is_causal_golden, is_local_golden), with True meaning masked.
    """
    wl = window_size_left
    wr = 0 if is_causal else window_size_right
    is_causal_golden = wl < 0 and wr == 0
    is_local_golden = (wl >= 0 or wr >= 0) and not is_causal_golden
    mask = (
        make_local_attention_mask(q_seqlen, kv_seqlen, wl, wr)
        if is_causal_golden or is_local_golden
        else None
    )
    return mask, is_causal_golden, is_local_golden


def make_padded_varlen_mask(
    q_seqlens,
    kv_seqlens,
    max_q_seqlen,
    max_kv_seqlen,
    is_causal,
    window_size_left,
    window_size_right,
):
    """Build batch-level valid positions and the attention mask for padded TND golden data."""
    q_seqlens = torch.as_tensor(q_seqlens)
    kv_seqlens = torch.as_tensor(kv_seqlens)
    q_valid = torch.arange(max_q_seqlen) < q_seqlens[:, None]
    k_valid = torch.arange(max_kv_seqlen) < kv_seqlens[:, None]
    mask = (~q_valid[:, :, None]) | (~k_valid[:, None, :])
    row = torch.arange(max_q_seqlen)[None, :, None]
    col = torch.arange(max_kv_seqlen)[None, None, :]
    offsets = (kv_seqlens - q_seqlens)[:, None, None]
    diff = col - row
    if window_size_left >= 0:
        mask |= diff < offsets - window_size_left
    if is_causal:
        mask |= diff > offsets
    elif window_size_right >= 0:
        mask |= diff > offsets + window_size_right
    return q_valid, k_valid, mask


def check_kvcache_inplace(
    key_cache_orig,
    value_cache_orig,
    key_cache,
    value_cache,
    k_new,
    v_new,
    cache_seqlens,
    block_tables,
    block_size,
):
    """Validate the in-place append: cache[i][old:old+s_new] == k_new[i], the rest untouched.
    Non-paged: row-internal coordinates; paged: locate each token via the block table."""
    torch.npu.synchronize()
    kc, vc = key_cache.detach().cpu(), value_cache.detach().cpu()
    kc0, vc0 = key_cache_orig.detach().cpu(), value_cache_orig.detach().cpu()
    kn, vn = k_new.detach().cpu(), v_new.detach().cpu()
    sl = cache_seqlens.detach().cpu()
    bt = block_tables.detach().cpu() if block_tables is not None else None
    s_new = kn.shape[1]
    page_size = kc.shape[1] if bt is not None else 0
    n_fail = 0
    for i in range(len(sl)):
        old = int(sl[i])
        if bt is not None:
            table = bt[i]
            ok_region = all(
                torch.equal(kc[int(table[(old + j) // page_size]), (old + j) % page_size], kn[i, j])
                and torch.equal(
                    vc[int(table[(old + j) // page_size]), (old + j) % page_size], vn[i, j]
                )
                for j in range(s_new)
            )
            ok_keep = all(
                torch.equal(
                    kc[int(table[j // page_size]), j % page_size],
                    kc0[int(table[j // page_size]), j % page_size],
                )
                and torch.equal(
                    vc[int(table[j // page_size]), j % page_size],
                    vc0[int(table[j // page_size]), j % page_size],
                )
                for j in range(old)
            )
        else:
            ok_region = torch.equal(kc[i, old : old + s_new], kn[i]) and torch.equal(
                vc[i, old : old + s_new], vn[i]
            )
            ok_keep = (
                torch.equal(kc[i, :old], kc0[i, :old])
                and torch.equal(vc[i, :old], vc0[i, :old])
                and torch.equal(kc[i, old + s_new :], kc0[i, old + s_new :])
                and torch.equal(vc[i, old + s_new :], vc0[i, old + s_new :])
            )
        if not (ok_region and ok_keep):
            n_fail += 1
    assert n_fail == 0, f"kvcache in-place append mismatch: {n_fail}/{len(sl)} batches"


class CrossPrefix950Mixin:
    """Verify packed cross-attention gradients against Fusion for both FA3 and FA4."""

    @staticmethod
    def _tensor(rows, heads, dim, dtype):
        return torch.randn(rows, heads, dim, device="npu", dtype=dtype, requires_grad=True)

    @staticmethod
    def _prefix(ends):
        return torch.tensor([0, *ends], device="npu", dtype=torch.int32)

    def _forward(self, inp, cq, ck, sq, sk):
        out = self.varlen(*inp, cu_seqlens_q=cq, cu_seqlens_k=ck, max_seqlen_q=sq, max_seqlen_k=sk)
        return out[0] if isinstance(out, tuple) else out

    @pytest.mark.parametrize("dim", [128, 256, 512])
    @pytest.mark.parametrize(
        "ak, boundaries, max_k",
        [
            pytest.param((535,), (535,), 535, id="case6-single"),
            pytest.param((261, 358), (261, 199), 261, id="two-segments"),
            pytest.param((261,), (261,), 535, id="padded-max-k"),
            # 261+223 fits five 112-wide tiles. With 259+225 the second
            # sequence needs a third tile at width 112, so retain width 128.
            pytest.param((261, 484), (261, 259, 261), 261, id="kv-tile-boundary"),
        ],
    )
    def test_cross_attention_snapshot(self, dim, ak, boundaries, max_k):
        torch.manual_seed(627)
        ragged = len(ak) > 1
        h = 2 if ragged else 1
        dtype = torch.float16 if ragged else torch.bfloat16
        aq = (1537, 1602) if ragged else (6017,)
        cq, ck = self._prefix(aq), self._prefix(ak)
        inp = (
            self._tensor(aq[-1], h, dim, dtype),
            *[self._tensor(ak[-1], 1, dim, dtype) for _ in range(2)],
        )
        dy = torch.randn_like(inp[0])
        # Same storage and same max lengths, but different actual boundaries.
        for middle in boundaries:
            ck[1] = middle
            out = self._forward(inp, cq, ck, aq[0], max_k)
            observed = [torch.autograd.grad(out, inp, dy, retain_graph=True) for _ in range(2)]
            snapshot = out.grad_fn.prefix_copy
            assert snapshot is not None
            if hasattr(snapshot, "prefix_reads"):
                assert snapshot.prefix_reads == 1
                assert out.grad_fn.cross_ready
            else:
                assert snapshot.ready is None
                assert snapshot.k.tolist() == [0, middle, *ak[1:]]
            ref = self.fusion(
                *inp,
                h,
                "TND",
                scale=dim**-0.5,
                keep_prob=1.0,
                actual_seq_qlen=aq,
                actual_seq_kvlen=(middle, *ak[1:]),
            )[0]
            expected = torch.autograd.grad(ref, inp, dy)
            for gradients in observed:
                for got, target in zip(gradients, expected):
                    error = (got.float() - target.float()).norm() / target.float().norm()
                    assert float(error) < 0.002

    def test_saved_prefix_mutation(self):
        inp = tuple(self._tensor(n, 1, 128, torch.float16) for n in (1025, 187, 187))
        cq, ck = self._prefix([1025]), self._prefix([187])
        out = self._forward(inp, cq, ck, 1025, 187)
        ck.add_(0)
        with pytest.raises(RuntimeError, match="inplace|version"):
            torch.autograd.grad(out, inp, torch.randn_like(out))

    def test_interleaved_prefix_streams(self):
        """Exercise cache replacement while another stream still owns its upload."""
        torch.manual_seed(627)
        jobs = []
        streams = [torch.npu.Stream(), torch.npu.Stream()]
        for idx in (0, 1, 0):
            with torch.npu.stream(streams[idx]):
                inp = tuple(self._tensor(n, 1, 128, torch.float16) for n in (1602, 358, 358))
                aq, ak = (1537, 1602), (261 - idx * 62, 358)
                out = self._forward(inp, self._prefix(aq), self._prefix(ak), 1537, 261)
                dy = torch.randn_like(out)
                got = torch.autograd.grad(out, inp, dy)
                ref = self.fusion(
                    *inp,
                    1,
                    "TND",
                    scale=128**-0.5,
                    keep_prob=1.0,
                    actual_seq_qlen=aq,
                    actual_seq_kvlen=ak,
                )[0]
                jobs.append((got, torch.autograd.grad(ref, inp, dy)))
        for stream in streams:
            stream.synchronize()
        for gradients, reference in jobs:
            for got, target in zip(gradients, reference):
                assert float((got.float() - target.float()).norm() / target.float().norm()) < 0.002

    def test_replay_keeps_packed_boundaries(self):
        """A later graph with the same totals must not rewrite an earlier replay."""
        torch.manual_seed(627)
        aq, totals = (1537, 1602), 358
        graphs = []
        for middle in (261, 199):
            inp = tuple(self._tensor(n, 1, 128, torch.float16) for n in (aq[-1], totals, totals))
            out = self._forward(inp, self._prefix(aq), self._prefix((middle, totals)), aq[0], 261)
            graphs.append((inp, out, torch.randn_like(out), (middle, totals)))
        first_inp, first_out, first_dy, first_ak = graphs[0]
        torch.autograd.grad(first_out, first_inp, first_dy, retain_graph=True)
        second_inp, second_out, second_dy, second_ak = graphs[1]
        torch.autograd.grad(second_out, second_inp, second_dy)
        replayed = torch.autograd.grad(first_out, first_inp, first_dy)
        ref = self.fusion(
            *first_inp,
            1,
            "TND",
            scale=128**-0.5,
            keep_prob=1.0,
            actual_seq_qlen=aq,
            actual_seq_kvlen=first_ak,
        )[0]
        expected = torch.autograd.grad(ref, first_inp, first_dy)
        for got, target in zip(replayed, expected):
            assert float((got.float() - target.float()).norm() / target.float().norm()) < 0.002

    def test_three_segments_fallback(self):
        torch.manual_seed(627)
        inp = tuple(self._tensor(n, 1, 128, torch.float16) for n in (1602, 358, 358))
        aq, ak = (1250, 1500, 1602), (200, 320, 358)
        out = self._forward(inp, self._prefix(aq), self._prefix(ak), 1250, 200)
        assert out.grad_fn.prefix_copy is None
        dy = torch.randn_like(out)
        ref = self.fusion(
            *inp,
            1,
            "TND",
            scale=128**-0.5,
            keep_prob=1.0,
            actual_seq_qlen=aq,
            actual_seq_kvlen=ak,
        )[0]
        for got, target in zip(
            torch.autograd.grad(out, inp, dy), torch.autograd.grad(ref, inp, dy)
        ):
            assert float((got.float() - target.float()).norm() / target.float().norm()) < 0.002

    @pytest.mark.parametrize("dim", [128, 256, 512])
    def test_cross_reuse_changes_scale_and_grad_layout(self, dim):
        """Fresh outputs, a different scale, and a sliced gradient on the same stream."""
        torch.manual_seed(629)
        aq, ak = (1537, 1921), (131, 222)
        inp = tuple(self._tensor(n, 1, dim, torch.bfloat16) for n in (aq[-1], ak[-1], ak[-1]))
        cq, ck = self._prefix(aq), self._prefix(ak)
        for factor in (1.0, 0.625):
            scale = factor * dim**-0.5
            out = self.varlen(
                *inp,
                cu_seqlens_q=cq,
                cu_seqlens_k=ck,
                max_seqlen_q=aq[0],
                max_seqlen_k=ak[0],
                softmax_scale=scale,
            )
            out = out[0] if isinstance(out, tuple) else out
            ref = self.fusion(
                *inp,
                1,
                "TND",
                scale=scale,
                keep_prob=1.0,
                actual_seq_qlen=aq,
                actual_seq_kvlen=ak,
            )[0]
            # A row-strided view cannot use a cached dense plan.
            buf = torch.randn((aq[-1] * 2, 1, dim), dtype=out.dtype, device=out.device)
            jobs = []
            for dy in (
                buf[::2].contiguous(),
                buf[1::2].contiguous(),
                buf[::2],
                buf.view(aq[-1], 1, dim * 2)[:, :, ::2],
                buf[1::2].contiguous(),
            ):
                got = torch.autograd.grad(out, inp, dy, retain_graph=True)
                target = torch.autograd.grad(ref, inp, dy.contiguous(), retain_graph=True)
                jobs.append((got, target))
            for grads, expected in jobs:
                for g, t in zip(grads, expected):
                    assert float((g.float() - t.float()).norm() / t.float().norm()) < 0.002
            assert all(
                len({pair[0][idx].data_ptr() for pair in jobs}) == len(jobs) for idx in range(3)
            )

    @pytest.mark.parametrize("dim", [128, 256])
    @pytest.mark.parametrize(
        "batch, sq, sk, hq, hk, dtype",
        [
            pytest.param(1, 2049, 261, 4, 1, torch.bfloat16, id="compact-kv"),
            pytest.param(1, 1537, 1155, 8, 1, torch.float16, id="uneven-columns"),
            pytest.param(2, 385, 641, 4, 1, torch.bfloat16, id="short-batched"),
            pytest.param(1, 513, 2049, 4, 2, torch.float16, id="dense-columns"),
            pytest.param(1, 1024, 1024, 4, 4, torch.bfloat16, id="whole-columns"),
            pytest.param(1, 61, 1023, 8, 8, torch.float16, id="short-query"),
        ],
    )
    def test_dense_balanced_backward(self, dim, batch, sq, sk, hq, hk, dtype):
        """Check dense BSND gradients for balanced splits and the wide-head pipeline."""
        torch.manual_seed(627)
        inp = tuple(
            torch.randn(batch, n, h, dim, device="npu", dtype=dtype, requires_grad=True)
            for n, h in ((sq, hq), (sk, hk), (sk, hk))
        )
        dy = torch.randn_like(inp[0])
        buf = torch.randn(batch, sq * 2, hq, dim, device="npu", dtype=dtype)
        for scale in (dim**-0.5, 0.5 * dim**-0.5):
            out = self.dense(*inp, softmax_scale=scale)
            out = out[0] if isinstance(out, tuple) else out
            ref = self.fusion(*inp, hq, "BSND", scale=scale, keep_prob=1.0)[0]
            jobs = []
            for grad in (dy, dy, buf[:, ::2], dy):
                got = torch.autograd.grad(out, inp, grad, retain_graph=True)
                expected = torch.autograd.grad(ref, inp, grad.contiguous(), retain_graph=True)
                jobs.append((got, expected))
            for grads, expected in jobs:
                for g, t in zip(grads, expected):
                    assert float((g.float() - t.float()).norm() / t.float().norm()) < 0.002

    @pytest.mark.parametrize("dim", [128, 256])
    @pytest.mark.parametrize(
        "aq, ak, hq, hk",
        [
            pytest.param((700, 1100, 1500), (300, 900, 1400), 4, 1, id="ragged-split"),
            pytest.param((1024, 2048), (1024, 2048), 2, 2, id="whole-columns"),
        ],
    )
    def test_dense_varlen_backward(self, dim, aq, ak, hq, hk):
        """Check packed gradients on the fixed-dimension kernel."""
        torch.manual_seed(627)
        dtype = torch.bfloat16
        inp = (
            self._tensor(aq[-1], hq, dim, dtype),
            *[self._tensor(ak[-1], hk, dim, dtype) for _ in range(2)],
        )
        sq = max(b - a for a, b in zip((0, *aq), aq))
        sk = max(b - a for a, b in zip((0, *ak), ak))
        out = self._forward(inp, self._prefix(aq), self._prefix(ak), sq, sk)
        ref = self.fusion(
            *inp,
            hq,
            "TND",
            scale=dim**-0.5,
            keep_prob=1.0,
            actual_seq_qlen=aq,
            actual_seq_kvlen=ak,
        )[0]
        dy = torch.randn_like(inp[0])
        for g, t in zip(torch.autograd.grad(out, inp, dy), torch.autograd.grad(ref, inp, dy)):
            assert float((g.float() - t.float()).norm() / t.float().norm()) < 0.002
