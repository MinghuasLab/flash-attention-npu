"""Ascend 950 TND backward metadata and gradient regressions for issue 627."""

import importlib

import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")
if not torch.npu.is_available() or "950" not in torch.npu.get_device_name():
    pytest.skip("Requires Ascend 950", allow_module_level=True)


@pytest.fixture(params=(3, 4))
def varlen(request):
    package = f"flash_attn_npu_{request.param}"
    pytest.importorskip(package + "_950")
    return importlib.import_module(package).flash_attn_varlen_func


def _tensor(rows, heads, dim, dtype):
    return torch.randn(rows, heads, dim, device="npu", dtype=dtype, requires_grad=True)


def _prefix(ends):
    return torch.tensor([0, *ends], device="npu", dtype=torch.int32)


def _forward(fn, inp, cq, ck, sq, sk):
    out = fn(*inp, cu_seqlens_q=cq, cu_seqlens_k=ck, max_seqlen_q=sq, max_seqlen_k=sk)
    return out[0] if isinstance(out, tuple) else out


@pytest.mark.parametrize("dim", [128, 256, 512])
@pytest.mark.parametrize(
    "ak, boundaries",
    [
        pytest.param((535,), (535,), id="case6-single"),
        pytest.param((261, 358), (261, 199), id="two-segments"),
        # 261+223 fits five 112-wide tiles. With 259+225 the second
        # sequence needs a third tile at width 112, so retain width 128.
        pytest.param((261, 484), (261, 259, 261), id="kv-tile-boundary"),
    ],
)
def test_cross_attention_snapshot(varlen, dim, ak, boundaries):
    torch.manual_seed(627)
    ragged = len(ak) > 1
    h = 2 if ragged else 1
    dtype = torch.float16 if ragged else torch.bfloat16
    aq = (1537, 1602) if ragged else (6017,)
    cq, ck = _prefix(aq), _prefix(ak)
    inp = (_tensor(aq[-1], h, dim, dtype), *[_tensor(ak[-1], 1, dim, dtype) for _ in range(2)])
    dy = torch.randn_like(inp[0])
    # Same storage and same max lengths, but different actual boundaries.
    for middle in boundaries:
        ck[1] = middle
        out = _forward(varlen, inp, cq, ck, aq[0], ak[0])
        observed = [torch.autograd.grad(out, inp, dy, retain_graph=True) for _ in range(2)]
        snapshot = out.grad_fn.prefix_copy
        assert snapshot is not None
        if hasattr(snapshot, "prefix_reads"):
            assert snapshot.prefix_reads == 1
            assert snapshot.prefix_hits == 1
        else:
            assert snapshot.ready is None
            assert snapshot.k.tolist() == [0, middle, *ak[1:]]
        ref = torch_npu.npu_fusion_attention(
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


def test_saved_prefix_mutation(varlen):
    inp = tuple(_tensor(n, 1, 128, torch.float16) for n in (1025, 187, 187))
    cq, ck = _prefix([1025]), _prefix([187])
    out = _forward(varlen, inp, cq, ck, 1025, 187)
    ck.add_(0)
    with pytest.raises(RuntimeError, match="inplace|version"):
        torch.autograd.grad(out, inp, torch.randn_like(out))


def test_interleaved_prefix_streams(varlen):
    """Exercise cache replacement while another stream still owns its upload."""
    torch.manual_seed(627)
    jobs = []
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    for idx in (0, 1, 0):
        with torch.npu.stream(streams[idx]):
            inp = tuple(_tensor(n, 1, 128, torch.float16) for n in (1602, 358, 358))
            aq, ak = (1537, 1602), (261 - idx * 62, 358)
            out = _forward(varlen, inp, _prefix(aq), _prefix(ak), 1537, 261)
            dy = torch.randn_like(out)
            got = torch.autograd.grad(out, inp, dy)
            ref = torch_npu.npu_fusion_attention(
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


def test_three_segments_fallback(varlen):
    torch.manual_seed(627)
    inp = tuple(_tensor(n, 1, 128, torch.float16) for n in (1602, 358, 358))
    aq, ak = (1250, 1500, 1602), (200, 320, 358)
    out = _forward(varlen, inp, _prefix(aq), _prefix(ak), 1250, 200)
    assert out.grad_fn.prefix_copy is None
    dy = torch.randn_like(out)
    ref = torch_npu.npu_fusion_attention(
        *inp,
        1,
        "TND",
        scale=128**-0.5,
        keep_prob=1.0,
        actual_seq_qlen=aq,
        actual_seq_kvlen=ak,
    )[0]
    for got, target in zip(torch.autograd.grad(out, inp, dy), torch.autograd.grad(ref, inp, dy)):
        assert float((got.float() - target.float()).norm() / target.float().norm()) < 0.002


def test_v3_single_backward_needs_no_cache():
    pytest.importorskip("flash_attn_npu_3_950")
    fn = importlib.import_module("flash_attn_npu_3").flash_attn_varlen_func
    inp = tuple(_tensor(n, 1, 128, torch.float16) for n in (1025, 187, 187))
    out = _forward(fn, inp, _prefix([1025]), _prefix([187]), 1025, 187)
    assert out.grad_fn.prefix_copy is None
    dy = torch.randn_like(out)
    grads = torch.autograd.grad(out, inp, dy)
    assert out.grad_fn.prefix_copy is None
    ref = torch_npu.npu_fusion_attention(
        *inp,
        1,
        "TND",
        scale=128**-0.5,
        keep_prob=1.0,
        actual_seq_qlen=(1025,),
        actual_seq_kvlen=(187,),
    )[0]
    for got, target in zip(grads, torch.autograd.grad(ref, inp, dy)):
        assert float((got.float() - target.float()).norm() / target.float().norm()) < 0.002


@pytest.mark.parametrize("dim", [128, 256, 512])
def test_cross_reuse_changes_scale_and_grad_layout(varlen, dim):
    """Fresh outputs, a different scale, and a sliced gradient on the same stream."""
    torch.manual_seed(629)
    aq, ak = (1537, 1921), (131, 222)
    inp = tuple(_tensor(n, 1, dim, torch.bfloat16) for n in (aq[-1], ak[-1], ak[-1]))
    cq, ck = _prefix(aq), _prefix(ak)
    for factor in (1.0, 0.625):
        scale = factor * dim**-0.5
        out = varlen(
            *inp,
            cu_seqlens_q=cq,
            cu_seqlens_k=ck,
            max_seqlen_q=aq[0],
            max_seqlen_k=ak[0],
            softmax_scale=scale,
        )
        out = out[0] if isinstance(out, tuple) else out
        ref = torch_npu.npu_fusion_attention(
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
        assert all(len({pair[0][idx].data_ptr() for pair in jobs}) == len(jobs) for idx in range(3))
