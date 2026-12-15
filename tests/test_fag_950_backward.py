"""Ascend 950 backward scheduling and tiling upload regressions."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
ext = pytest.importorskip("flash_attn_npu_3_950")
api = pytest.importorskip("flash_attn_npu_3.flash_attn_npu_interface_950")


def test_thread_local_slots():
    # Hold more live threads than either former LRU could accommodate.
    workers = 33
    barrier = threading.Barrier(workers, timeout=30)

    def slots(_):
        upload, plan = api._upload_slot(), api._aicpu_reuse()
        barrier.wait()
        assert upload is api._upload_slot()
        assert plan is api._aicpu_reuse()
        return upload, plan

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(slots, range(workers)))
    for group in zip(*results):
        assert len({id(slot) for slot in group}) == workers


requires_950 = pytest.mark.skipif(
    not torch.npu.is_available() or "950" not in torch.npu.get_device_name(),
    reason="requires Ascend 950",
)


def _case(batch, seq, heads, kv_heads, dim, causal, packed):
    # Independent FP32 reference. Autograd sums gradients across shared KV heads.
    gen = torch.Generator().manual_seed(583)

    def sample(n, d):
        return torch.randn(batch, seq, n, d, generator=gen).half().float().requires_grad_()

    q, k, v = sample(heads, dim), sample(kv_heads, dim), sample(kv_heads, 128)
    scale = dim**-0.5
    kh, vh = (x.repeat_interleave(heads // kv_heads, dim=2).transpose(1, 2) for x in (k, v))
    scores = (q.transpose(1, 2) @ kh.transpose(-1, -2)) * scale
    if causal:
        scores = scores.masked_fill(torch.ones(seq, seq, dtype=torch.bool).triu(1), -torch.inf)
    lse = scores.detach().logsumexp(-1)
    out = (scores.softmax(-1) @ vh).transpose(1, 2)
    dout = sample(heads, 128).detach()
    golden = torch.autograd.grad(out, (q, k, v), dout)
    if packed:
        lse = lse.transpose(0, 1).reshape(heads, batch * seq)

    def layout(x):
        return (x.flatten(0, 1) if packed else x).contiguous()

    cu = torch.arange(batch + 1, dtype=torch.int32, device="npu") * seq if packed else None
    inputs = [layout(x.detach()).half().npu() for x in (dout, q, k, v, out)]
    return (*inputs, lse.contiguous().npu()), cu, scale, tuple(layout(x) for x in golden)


def _check(grads, golden):
    for actual, expected in zip(grads, golden, strict=True):
        relative = (actual.float().cpu() - expected).norm() / expected.norm()
        assert relative < 0.003


@requires_950
@pytest.mark.parametrize(
    "seq,heads,kv_heads,dim,causal,packed",
    [
        (1032, 8, 1, 128, False, False),  # BSND MQA, shared L0A/L0B
        (1025, 8, 2, 128, False, True),  # TND GQA, one-row tail
        (192, 96, 1, 192, True, True),  # MLA, multiple local heads per lane
    ],
)
def test_backward_schedules(seq, heads, kv_heads, dim, causal, packed):
    args, cu, scale, golden = _case(1 if causal else 2, seq, heads, kv_heads, dim, causal, packed)
    grads = [torch.empty_like(x) for x in args[1:4]]
    maximum = seq if packed else None
    api._flash_attn_backward(*args, cu, cu, None, None, maximum, maximum, *grads, scale, causal)
    _check(grads, golden)


@requires_950
def test_async_tnd_status():
    args, cu, scale, golden = _case(2, 1032, 8, 1, 128, False, True)
    ready = 1 << 8  # fag_aicpu::PLAN_READY
    *grads, status = ext._bwd_async_tnd(*args, cu, cu, 1032, 1032, scale)
    assert status.item() & ready
    _check(grads, golden)

    invalid = cu.clone()
    invalid[0] = 1
    # Outputs of a rejected plan are undefined. Only consume the status.
    status = ext._bwd_async_tnd(*args, invalid, cu, 1032, 1032, scale)[-1]
    assert status.item() == 2  # fag_aicpu::Status::InvalidStart
    torch.npu.synchronize()


@requires_950
def test_upload_eviction():
    args, _, scale, golden = _case(1, 128, 8, 1, 128, False, False)
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    torch.npu.synchronize()

    def launch():
        torch.npu.set_device(args[1].device)
        slot = api._upload_slot()
        outputs = []
        for stream in streams:
            hits, uploads = slot.hits, slot.uploads
            with torch.npu.stream(stream):
                # Allow for a cold first plan. Nine unique successors must
                # evict the original entry from the eight-slot ring.
                for index in (0, 0, 0, *range(1, 10), 0, 0):
                    # Vary the plan without synchronizing on cache replacement.
                    grads = [torch.empty_like(x) for x in args[1:4]]
                    api._flash_attn_backward(
                        *args,
                        dq=grads[0],
                        dk=grads[1],
                        dv=grads[2],
                        softmax_scale=scale + index * 0.001,
                    )
                    if index == 0:
                        outputs.append(grads)
            assert slot.hits > hits
            assert slot.uploads - uploads >= 11
        return outputs

    # Release the worker's slot before waiting for either stream.
    with ThreadPoolExecutor(max_workers=1) as pool:
        outputs = pool.submit(launch).result()
    for stream in streams:
        stream.synchronize()
    for grads in outputs:
        _check(grads, golden)
