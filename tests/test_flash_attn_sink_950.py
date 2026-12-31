# Copyright (c) 2026, Minghua Shen.

"""Ascend 950 FA4 forward/backward learnable_sink tests."""

import importlib
import inspect
import math

import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")
if torch_npu.npu.device_count() == 0:
    pytest.skip("Ascend 950 sink tests require an Ascend NPU", allow_module_level=True)
if "Ascend950" not in torch_npu.npu.get_device_name():
    pytest.skip("Ascend 950 sink tests require Ascend 950", allow_module_level=True)

import flash_attn_npu_3  # noqa: E402
import flash_attn_npu_4  # noqa: E402


def _tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float16:
        return 6e-3, 6e-3
    return 2.5e-2, 2.5e-2


def _lse_tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float16:
        return 2e-3, 2e-3
    return 8e-3, 8e-3


def _build_mask(
    sq: int, sk: int, causal: bool, window_size: tuple[int | None, int | None]
) -> torch.Tensor:
    row = torch.arange(sq)[:, None] + sk - sq
    col = torch.arange(sk)[None, :]
    visible = torch.ones((sq, sk), dtype=torch.bool)
    if causal:
        visible &= col <= row
    wl = -1 if window_size[0] is None else window_size[0]
    wr = -1 if window_size[1] is None else window_size[1]
    if wl >= 0:
        visible &= col >= row - wl
    if wr >= 0:
        visible &= col <= row + wr
    return visible


def _sink_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor | None,
    dout: torch.Tensor | None = None,
    *,
    causal: bool = False,
    window_size: tuple[int | None, int | None] = (-1, -1),
    softcap: float = 0.0,
    softmax_scale: float | None = None,
):
    """Exact CPU float64 forward and optional backward reference for BSND inputs."""
    need_bwd = dout is not None
    q_f = q.detach().cpu().double().requires_grad_(need_bwd)
    k_f = k.detach().cpu().double().requires_grad_(need_bwd)
    v_f = v.detach().cpu().double().requires_grad_(need_bwd)
    s_f = sink.detach().cpu().double().requires_grad_(need_bwd) if sink is not None else None

    b, sq, hq, dqk = q_f.shape
    sk, hkv = k_f.shape[1], k_f.shape[2]
    scale = (dqk**-0.5) if softmax_scale is None else float(softmax_scale)
    group = hq // hkv

    # [B, H, S, D]
    qh = q_f.transpose(1, 2)
    kh = k_f.transpose(1, 2).repeat_interleave(group, dim=1)
    vh = v_f.transpose(1, 2).repeat_interleave(group, dim=1)

    scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)
    visible = _build_mask(sq, sk, causal, window_size)
    scores = scores.masked_fill(~visible[None, None, :, :], float("-inf"))

    if s_f is not None:
        sink_col = s_f.view(1, hq, 1, 1).expand(b, hq, sq, 1)
        logits = torch.cat([scores, sink_col], dim=-1)
        lse = torch.logsumexp(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)[..., :-1]
        out = torch.matmul(probs, vh).transpose(1, 2)
        if not need_bwd:
            return out.detach(), lse.detach()
        dq, dk, dv, dsink = torch.autograd.grad(
            out, (q_f, k_f, v_f, s_f), dout.detach().cpu().double()
        )
        return out.detach(), lse.detach(), dq.detach(), dk.detach(), dv.detach(), dsink.detach()

    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(visible[None, None, :, :], probs, torch.zeros_like(probs))
    out = torch.matmul(probs, vh).transpose(1, 2)
    if not need_bwd:
        return out.detach(), lse.detach()
    dq, dk, dv = torch.autograd.grad(out, (q_f, k_f, v_f), dout.detach().cpu().double())
    return out.detach(), lse.detach(), dq.detach(), dk.detach(), dv.detach(), None


def _sink_varlen_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor,
    cu_q: list[int],
    cu_k: list[int],
    dout: torch.Tensor | None = None,
    *,
    seqused_q: list[int] | None = None,
    seqused_k: list[int] | None = None,
    causal: bool = False,
    window_size: tuple[int | None, int | None] = (-1, -1),
    softcap: float = 0.0,
    softmax_scale: float | None = None,
):
    total_q, hq, dqk = q.shape
    total_k, hkv, _ = k.shape
    dv_dim = v.shape[-1]
    batch = len(cu_q) - 1

    out_ref = torch.zeros((total_q, hq, dv_dim), dtype=torch.float64)
    lse_ref = torch.zeros((hq, total_q), dtype=torch.float64)
    dq_ref = torch.zeros((total_q, hq, dqk), dtype=torch.float64)
    dk_ref = torch.zeros((total_k, hkv, dqk), dtype=torch.float64)
    dv_ref = torch.zeros((total_k, hkv, dv_dim), dtype=torch.float64)
    dsink_ref = torch.zeros((hq,), dtype=torch.float64)
    active_q = torch.zeros((total_q,), dtype=torch.bool)
    active_k = torch.zeros((total_k,), dtype=torch.bool)

    for bi in range(batch):
        qs, qe = cu_q[bi], cu_q[bi + 1]
        ks, ke = cu_k[bi], cu_k[bi + 1]
        uq = (qe - qs) if seqused_q is None else seqused_q[bi]
        uk = (ke - ks) if seqused_k is None else seqused_k[bi]
        if uq == 0:
            continue
        active_q[qs : qs + uq] = True
        active_k[ks : ks + uk] = True
        qb = q[qs : qs + uq].unsqueeze(0)
        kb = k[ks : ks + uk].unsqueeze(0)
        vb = v[ks : ks + uk].unsqueeze(0)
        if uk == 0:
            lse_ref[:, qs : qs + uq] = sink.detach().cpu().double().view(hq, 1)
            continue
        if dout is None:
            ob, lb = _sink_attention_ref(
                qb,
                kb,
                vb,
                sink,
                None,
                causal=causal,
                window_size=window_size,
                softcap=softcap,
                softmax_scale=softmax_scale,
            )
        else:
            dob = dout[qs : qs + uq].unsqueeze(0)
            ob, lb, dqb, dkb, dvb, dsb = _sink_attention_ref(
                qb,
                kb,
                vb,
                sink,
                dob,
                causal=causal,
                window_size=window_size,
                softcap=softcap,
                softmax_scale=softmax_scale,
            )
            dq_ref[qs : qs + uq] = dqb.squeeze(0)
            dk_ref[ks : ks + uk] = dkb.squeeze(0)
            dv_ref[ks : ks + uk] = dvb.squeeze(0)
            dsink_ref += dsb
        out_ref[qs : qs + uq] = ob.squeeze(0)
        lse_ref[:, qs : qs + uq] = lb.squeeze(0)

    if dout is None:
        return out_ref, lse_ref, active_q
    return out_ref, lse_ref, dq_ref, dk_ref, dv_ref, dsink_ref, active_q, active_k


def _call_dense(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    causal: bool = False,
    window_size: tuple[int | None, int | None] = (-1, -1),
    softcap: float = 0.0,
    deterministic: bool = False,
    return_lse: bool = True,
):
    return flash_attn_npu_4.flash_attn_func(
        q,
        k,
        v,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        deterministic=deterministic,
        return_lse=return_lse,
        learnable_sink=sink,
    )


def _call_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q: int,
    max_k: int,
    sink: torch.Tensor | None,
    *,
    seqused_q: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    causal: bool = False,
    window_size: tuple[int | None, int | None] = (-1, -1),
    softcap: float = 0.0,
    deterministic: bool = False,
    return_lse: bool = True,
):
    return flash_attn_npu_4.flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        deterministic=deterministic,
        return_lse=return_lse,
        learnable_sink=sink,
    )


def _assert_close_f64(actual: torch.Tensor, ref: torch.Tensor, rtol: float, atol: float, name: str):
    actual_f64 = actual.detach().cpu().double()
    assert torch.isfinite(actual_f64).all(), f"{name} contains non-finite values"
    torch.testing.assert_close(actual_f64, ref, rtol=rtol, atol=atol, msg=f"{name} mismatch")


def test_fa3_no_sink_interface_and_fa4_tridao_signature():
    """FA3 matches Tri Dao (no sink parameter); FA4 exposes learnable_sink at Tri Dao positions."""
    for fn in (
        flash_attn_npu_3.flash_attn_func,
        flash_attn_npu_3.flash_attn_varlen_func,
        flash_attn_npu_3.flash_attn_with_kvcache,
    ):
        assert "learnable_sink" not in inspect.signature(fn).parameters

    fa4_dense_params = list(inspect.signature(flash_attn_npu_4.flash_attn_func).parameters)
    fa4_varlen_params = list(inspect.signature(flash_attn_npu_4.flash_attn_varlen_func).parameters)
    assert fa4_dense_params.index("learnable_sink") == 8
    assert fa4_varlen_params.index("learnable_sink") == 16

    # Tri Dao FA4 window_size=(None, None) is accepted cleanly.
    torch.manual_seed(77)
    q = torch.randn(1, 64, 4, 128, dtype=torch.bfloat16, device="npu") * 0.3
    k = torch.randn(1, 64, 2, 128, dtype=torch.bfloat16, device="npu") * 0.3
    v = torch.randn(1, 64, 2, 128, dtype=torch.bfloat16, device="npu") * 0.3
    sink = torch.randn(4, dtype=torch.float32, device="npu")
    out, lse = _call_dense(q, k, v, sink, window_size=(None, None))
    torch_npu.npu.synchronize()
    out_ref, lse_ref = _sink_attention_ref(q, k, v, sink, window_size=(None, None))
    _assert_close_f64(out, out_ref, *_tol(torch.bfloat16), "window_none out")
    _assert_close_f64(lse, lse_ref, *_lse_tol(torch.bfloat16), "window_none lse")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("sink_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("deterministic", [False, True])
def test_sink_dense_core_dtypes_and_determinism(dtype, sink_dtype, deterministic):
    torch.manual_seed(101)
    b, sq, sk, hq, hkv, d = 2, 137, 149, 8, 2, 128
    q = (torch.randn(b, sq, hq, d, dtype=dtype, device="npu") * 0.35).requires_grad_()
    k = (torch.randn(b, sk, hkv, d, dtype=dtype, device="npu") * 0.35).requires_grad_()
    v = (torch.randn(b, sk, hkv, d, dtype=dtype, device="npu") * 0.35).requires_grad_()
    sink = torch.linspace(-2.0, 3.0, hq, dtype=sink_dtype, device="npu").requires_grad_()
    dout = torch.randn(b, sq, hq, d, dtype=dtype, device="npu") * 0.35

    out, lse = _call_dense(q, k, v, sink, causal=True, deterministic=deterministic)
    out.backward(dout)
    torch_npu.npu.synchronize()

    out_ref, lse_ref, dq_ref, dk_ref, dv_ref, dsink_ref = _sink_attention_ref(
        q, k, v, sink, dout, causal=True
    )
    rtol, atol = _tol(dtype)
    lse_rtol, lse_atol = _lse_tol(dtype)
    sink_rtol, sink_atol = _tol(sink_dtype if sink_dtype != torch.float32 else dtype)

    _assert_close_f64(out, out_ref, rtol, atol, "out")
    _assert_close_f64(lse, lse_ref, lse_rtol, lse_atol, "lse")
    _assert_close_f64(q.grad, dq_ref, rtol, atol, "dq")
    _assert_close_f64(k.grad, dk_ref, rtol, atol, "dk")
    _assert_close_f64(v.grad, dv_ref, rtol, atol, "dv")
    assert sink.grad.dtype == sink_dtype
    _assert_close_f64(sink.grad, dsink_ref, sink_rtol, sink_atol, "dsink")


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize(
    "case_id,shape,causal,window,softcap,extreme_sink",
    [
        # Fused short-Q GQA (qNBlockSize > 1 and multi-segment cross-group)
        ("gqa_fused_short_q", (2, 8, 256, 16, 4, 128, 128), False, (-1, -1), 0.0, False),
        ("gqa_fused_short_q_causal", (2, 6, 192, 16, 4, 128, 128), True, (-1, -1), 0.0, True),
        # Causal S_q > S_k empty prefix rows (O=0, LSE=sink)
        ("causal_empty_prefix", (2, 192, 96, 6, 2, 128, 128), True, (-1, -1), 0.0, True),
        # Sliding window with valid + invalid rows
        ("swa_mqa", (2, 256, 256, 6, 1, 128, 128), False, (32, 16), 0.0, False),
        ("swa_empty_rows", (1, 160, 64, 4, 2, 64, 64), False, (16, 0), 0.0, True),
        # Softcap + causal
        ("softcap_causal", (2, 144, 160, 4, 2, 128, 128), True, (-1, -1), 20.0, False),
        # D=256 causal & SWA
        ("d256_causal", (1, 192, 192, 4, 2, 256, 256), True, (-1, -1), 0.0, False),
        ("d256_swa", (1, 192, 192, 4, 2, 256, 256), False, (64, 32), 0.0, False),
        # D=512 dense & causal
        ("d512_dense", (1, 128, 128, 2, 2, 512, 512), False, (-1, -1), 0.0, False),
        ("d512_causal", (1, 128, 128, 2, 2, 512, 512), True, (-1, -1), 0.0, False),
        # Unaligned / odd head dimensions
        ("d72_unaligned", (2, 96, 112, 4, 2, 72, 72), False, (-1, -1), 0.0, False),
        ("d127_odd", (1, 80, 96, 4, 2, 127, 127), True, (-1, -1), 0.0, False),
        # Asymmetric / MLA head dims (qk=192, v=128)
        ("mla_192_128", (1, 144, 160, 4, 2, 192, 128), True, (-1, -1), 0.0, False),
    ],
)
def test_sink_dense_feature_matrix(
    deterministic, case_id, shape, causal, window, softcap, extreme_sink
):
    b, sq, sk, hq, hkv, dqk, dv = shape
    if deterministic and (dqk, dv) == (192, 128):
        pytest.skip("Ascend 950 deterministic MLA backward requires TND")
    if deterministic and (dqk > 256 or dv > 256):
        pytest.skip("Ascend 950 deterministic backward does not support head_dim > 256")
    torch.manual_seed(202)
    dtype = torch.bfloat16
    q = (torch.randn(b, sq, hq, dqk, dtype=dtype, device="npu") * 0.3).requires_grad_()
    k = (torch.randn(b, sk, hkv, dqk, dtype=dtype, device="npu") * 0.3).requires_grad_()
    v = (torch.randn(b, sk, hkv, dv, dtype=dtype, device="npu") * 0.3).requires_grad_()
    if extreme_sink:
        sink = torch.linspace(-8.0, 10.0, hq, dtype=torch.float32, device="npu").requires_grad_()
    else:
        sink = (torch.randn(hq, dtype=torch.float32, device="npu") * 1.5).requires_grad_()
    dout = torch.randn(b, sq, hq, dv, dtype=dtype, device="npu") * 0.3

    out, lse = _call_dense(
        q,
        k,
        v,
        sink,
        causal=causal,
        window_size=window,
        softcap=softcap,
        deterministic=deterministic,
    )
    out.backward(dout)
    torch_npu.npu.synchronize()

    out_ref, lse_ref, dq_ref, dk_ref, dv_ref, dsink_ref = _sink_attention_ref(
        q, k, v, sink, dout, causal=causal, window_size=window, softcap=softcap
    )
    rtol, atol = _tol(dtype)
    lse_rtol, lse_atol = _lse_tol(dtype)
    _assert_close_f64(out, out_ref, rtol, atol, f"{case_id} out")
    _assert_close_f64(lse, lse_ref, lse_rtol, lse_atol, f"{case_id} lse")
    _assert_close_f64(q.grad, dq_ref, rtol, atol, f"{case_id} dq")
    _assert_close_f64(k.grad, dk_ref, rtol, atol, f"{case_id} dk")
    _assert_close_f64(v.grad, dv_ref, rtol, atol, f"{case_id} dv")
    _assert_close_f64(sink.grad, dsink_ref, rtol, atol, f"{case_id} dsink")

    if causal and sq > sk:
        prefix = sq - sk
        assert torch.equal(out[:, :prefix], torch.zeros_like(out[:, :prefix]))
        expected_lse = sink.detach().float().view(1, hq, 1).expand(b, hq, prefix)
        torch.testing.assert_close(lse[:, :, :prefix], expected_lse, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_sink_bnsd_and_strided_sink_autograd(dtype, deterministic, causal):
    torch.manual_seed(303)
    b, sq, sk, hq, hkv, d = 2, 129, 145, 6, 2, 128
    q_bnsd = (torch.randn(b, hq, sq, d, dtype=dtype, device="npu") * 0.3).requires_grad_()
    k_bnsd = (torch.randn(b, hkv, sk, d, dtype=dtype, device="npu") * 0.3).requires_grad_()
    v_bnsd = (torch.randn(b, hkv, sk, d, dtype=dtype, device="npu") * 0.3).requires_grad_()
    sink_storage = torch.randn(hq * 2, dtype=torch.float32, device="npu").requires_grad_()
    sink_view = sink_storage[::2]
    assert not sink_view.is_contiguous()

    q_view = q_bnsd.transpose(1, 2)
    k_view = k_bnsd.transpose(1, 2)
    v_view = v_bnsd.transpose(1, 2)
    dout = torch.randn(b, sq, hq, d, dtype=dtype, device="npu") * 0.3

    out, lse = _call_dense(
        q_view, k_view, v_view, sink_view, causal=causal, deterministic=deterministic
    )
    out.backward(dout)
    torch_npu.npu.synchronize()

    out_ref, lse_ref, dq_ref, dk_ref, dv_ref, dsink_ref = _sink_attention_ref(
        q_view, k_view, v_view, sink_view, dout, causal=causal
    )
    rtol, atol = _tol(dtype)
    lse_rtol, lse_atol = _lse_tol(dtype)
    _assert_close_f64(out, out_ref, rtol, atol, "bnsd out")
    _assert_close_f64(lse, lse_ref, lse_rtol, lse_atol, "bnsd lse")
    _assert_close_f64(q_bnsd.grad.transpose(1, 2), dq_ref, rtol, atol, "bnsd dq")
    _assert_close_f64(k_bnsd.grad.transpose(1, 2), dk_ref, rtol, atol, "bnsd dk")
    _assert_close_f64(v_bnsd.grad.transpose(1, 2), dv_ref, rtol, atol, "bnsd dv")
    _assert_close_f64(sink_storage.grad[::2], dsink_ref, rtol, atol, "strided dsink")
    assert torch.equal(sink_storage.grad[1::2], torch.zeros(hq, dtype=torch.float32, device="npu"))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize(
    "case_id,q_lens,k_lens,hq,hkv,dqk,dv,causal,window,softcap",
    [
        (
            "ragged_causal_zero",
            [64, 137, 0, 192],
            [128, 96, 64, 128],
            8,
            2,
            128,
            128,
            True,
            (-1, -1),
            0.0,
        ),
        ("ragged_causal", [64, 137, 192], [128, 96, 128], 8, 2, 128, 128, True, (-1, -1), 0.0),
        ("ragged_swa", [96, 160, 48], [160, 128, 96], 6, 2, 128, 128, False, (48, 16), 0.0),
        ("ragged_softcap", [80, 129], [144, 129], 4, 2, 64, 64, True, (-1, -1), 15.0),
        ("uniform_d256", [128, 128, 128], [128, 128, 128], 4, 2, 256, 256, True, (-1, -1), 0.0),
        ("d512_varlen", [96, 128], [128, 96], 2, 2, 512, 512, True, (-1, -1), 0.0),
        ("mla_varlen", [128, 96], [128, 160], 4, 2, 192, 128, True, (-1, -1), 0.0),
    ],
)
def test_sink_varlen_tnd_fwd_bwd(
    dtype,
    deterministic,
    case_id,
    q_lens,
    k_lens,
    hq,
    hkv,
    dqk,
    dv,
    causal,
    window,
    softcap,
):
    if dtype == torch.float16 and case_id not in ("ragged_causal", "uniform_d256"):
        pytest.skip("Run full varlen matrix in bf16 plus key fp16 cases")
    if deterministic and (dqk > 256 or dv > 256):
        pytest.skip("Ascend 950 deterministic backward does not support head_dim > 256")
    if deterministic and any(ln == 0 for ln in q_lens):
        pytest.skip("Ascend 950 deterministic TND backward requires non-empty query segments")
    torch.manual_seed(404)
    cu_q_list = [0]
    for ln in q_lens:
        cu_q_list.append(cu_q_list[-1] + ln)
    cu_k_list = [0]
    for ln in k_lens:
        cu_k_list.append(cu_k_list[-1] + ln)
    total_q, total_k = cu_q_list[-1], cu_k_list[-1]

    q = (torch.randn(total_q, hq, dqk, dtype=dtype, device="npu") * 0.3).requires_grad_()
    k = (torch.randn(total_k, hkv, dqk, dtype=dtype, device="npu") * 0.3).requires_grad_()
    v = (torch.randn(total_k, hkv, dv, dtype=dtype, device="npu") * 0.3).requires_grad_()
    sink = (torch.randn(hq, dtype=torch.float32, device="npu") * 1.5).requires_grad_()
    dout = torch.randn(total_q, hq, dv, dtype=dtype, device="npu") * 0.3
    cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device="npu")
    cu_k = torch.tensor(cu_k_list, dtype=torch.int32, device="npu")

    out, lse = _call_varlen(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max(q_lens),
        max(k_lens),
        sink,
        causal=causal,
        window_size=window,
        softcap=softcap,
        deterministic=deterministic,
    )
    out.backward(dout)
    torch_npu.npu.synchronize()

    out_ref, lse_ref, dq_ref, dk_ref, dv_ref, dsink_ref, active_q, active_k = _sink_varlen_ref(
        q,
        k,
        v,
        sink,
        cu_q_list,
        cu_k_list,
        dout,
        causal=causal,
        window_size=window,
        softcap=softcap,
    )
    rtol, atol = _tol(dtype)
    lse_rtol, lse_atol = _lse_tol(dtype)
    _assert_close_f64(out[active_q], out_ref[active_q], rtol, atol, f"{case_id} out")
    _assert_close_f64(lse[:, active_q], lse_ref[:, active_q], lse_rtol, lse_atol, f"{case_id} lse")
    _assert_close_f64(q.grad[active_q], dq_ref[active_q], rtol, atol, f"{case_id} dq")
    _assert_close_f64(k.grad[active_k], dk_ref[active_k], rtol, atol, f"{case_id} dk")
    _assert_close_f64(v.grad[active_k], dv_ref[active_k], rtol, atol, f"{case_id} dv")
    _assert_close_f64(sink.grad, dsink_ref, rtol, atol, f"{case_id} dsink")


def test_sink_varlen_seqused_skips_padding():
    deterministic = False
    torch.manual_seed(505)
    alloc_q = [128, 96, 160]
    used_q = [73, 0, 111]
    alloc_k = [160, 128, 192]
    used_k = [105, 64, 140]
    hq, hkv, d = 6, 2, 128
    dtype = torch.bfloat16

    cu_q_list = [0, 128, 224, 384]
    cu_k_list = [0, 160, 288, 480]
    q_data = torch.randn(cu_q_list[-1], hq, d, dtype=dtype, device="npu") * 0.3
    k_data = torch.randn(cu_k_list[-1], hkv, d, dtype=dtype, device="npu") * 0.3
    v_data = torch.randn(cu_k_list[-1], hkv, d, dtype=dtype, device="npu") * 0.3
    dout = torch.randn(cu_q_list[-1], hq, d, dtype=dtype, device="npu") * 0.3

    # Poison padded tail tokens with huge values so any leak into dsink fails immediately.
    for bi in range(len(alloc_q)):
        pad_start = cu_q_list[bi] + used_q[bi]
        pad_end = cu_q_list[bi + 1]
        if pad_start < pad_end:
            q_data[pad_start:pad_end] = 50.0
            dout[pad_start:pad_end] = 50.0

    q = q_data.detach().clone().requires_grad_()
    k = k_data.detach().clone().requires_grad_()
    v = v_data.detach().clone().requires_grad_()
    sink = (torch.randn(hq, dtype=torch.float32, device="npu") * 1.2).requires_grad_()
    cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device="npu")
    cu_k = torch.tensor(cu_k_list, dtype=torch.int32, device="npu")
    seqused_q = torch.tensor(used_q, dtype=torch.int32, device="npu")
    seqused_k = torch.tensor(used_k, dtype=torch.int32, device="npu")

    out, lse = _call_varlen(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max(alloc_q),
        max(alloc_k),
        sink,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        causal=True,
        deterministic=deterministic,
    )
    out.backward(dout)
    torch_npu.npu.synchronize()

    out_ref, lse_ref, dq_ref, dk_ref, dv_ref, dsink_ref, active_q, active_k = _sink_varlen_ref(
        q,
        k,
        v,
        sink,
        cu_q_list,
        cu_k_list,
        dout,
        seqused_q=used_q,
        seqused_k=used_k,
        causal=True,
    )
    rtol, atol = _tol(dtype)
    lse_rtol, lse_atol = _lse_tol(dtype)
    _assert_close_f64(out[active_q], out_ref[active_q], rtol, atol, "seqused out")
    _assert_close_f64(lse[:, active_q], lse_ref[:, active_q], lse_rtol, lse_atol, "seqused lse")
    _assert_close_f64(q.grad[active_q], dq_ref[active_q], rtol, atol, "seqused dq")
    _assert_close_f64(k.grad[active_k], dk_ref[active_k], rtol, atol, "seqused dk")
    _assert_close_f64(v.grad[active_k], dv_ref[active_k], rtol, atol, "seqused dv")
    _assert_close_f64(sink.grad, dsink_ref, rtol, atol, "seqused dsink")


@pytest.mark.parametrize("mode", ["bsnd_d128", "bnsd_d128", "tnd_d128_ragged", "tnd_d256"])
def test_sink_deterministic_bit_exact(mode):
    torch.manual_seed(606)
    dtype = torch.bfloat16
    if mode in ("bsnd_d128", "bnsd_d128"):
        b, sq, sk, hq, hkv, d = 2, 256, 256, 8, 2, 128
        if mode == "bnsd_d128":
            q0 = torch.randn(b, hq, sq, d, dtype=dtype, device="npu") * 0.3
            k0 = torch.randn(b, hkv, sk, d, dtype=dtype, device="npu") * 0.3
            v0 = torch.randn(b, hkv, sk, d, dtype=dtype, device="npu") * 0.3
        else:
            q0 = torch.randn(b, sq, hq, d, dtype=dtype, device="npu") * 0.3
            k0 = torch.randn(b, sk, hkv, d, dtype=dtype, device="npu") * 0.3
            v0 = torch.randn(b, sk, hkv, d, dtype=dtype, device="npu") * 0.3
        sink0 = torch.randn(hq, dtype=torch.float32, device="npu")
        dout = torch.randn(b, sq, hq, d, dtype=dtype, device="npu") * 0.3
    else:
        d = 256 if mode == "tnd_d256" else 128
        hq, hkv = 8, 2
        q_lens = [192, 128, 256] if mode == "tnd_d256" else [137, 259, 96]
        cu_list = [0]
        for ln in q_lens:
            cu_list.append(cu_list[-1] + ln)
        cu = torch.tensor(cu_list, dtype=torch.int32, device="npu")
        q0 = torch.randn(sum(q_lens), hq, d, dtype=dtype, device="npu") * 0.3
        k0 = torch.randn(sum(q_lens), hkv, d, dtype=dtype, device="npu") * 0.3
        v0 = torch.randn(sum(q_lens), hkv, d, dtype=dtype, device="npu") * 0.3
        sink0 = torch.randn(hq, dtype=torch.float32, device="npu")
        dout = torch.randn(sum(q_lens), hq, d, dtype=dtype, device="npu") * 0.3

    baseline = None
    for _ in range(5):
        q = q0.detach().clone().requires_grad_()
        k = k0.detach().clone().requires_grad_()
        v = v0.detach().clone().requires_grad_()
        sink = sink0.detach().clone().requires_grad_()
        if mode == "bnsd_d128":
            out = _call_dense(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                sink,
                causal=True,
                deterministic=True,
                return_lse=False,
            )
        elif mode == "bsnd_d128":
            out = _call_dense(q, k, v, sink, causal=True, deterministic=True, return_lse=False)
        else:
            out = _call_varlen(
                q,
                k,
                v,
                cu,
                cu,
                max(q_lens),
                max(q_lens),
                sink,
                causal=True,
                deterministic=True,
                return_lse=False,
            )
        out.backward(dout)
        torch_npu.npu.synchronize()
        grads = (q.grad.clone(), k.grad.clone(), v.grad.clone(), sink.grad.clone())
        if baseline is None:
            baseline = grads
        else:
            for name, cur, ref in zip(("dq", "dk", "dv", "dsink"), grads, baseline):
                assert torch.equal(cur, ref), f"Non-deterministic {name} in {mode}"


def test_sink_no_grad_direct_bwd_and_dlse_guard():
    torch.manual_seed(707)
    b, sq, sk, hq, hkv, d = 2, 96, 112, 4, 2, 128
    dtype = torch.bfloat16
    q = (torch.randn(b, sq, hq, d, dtype=dtype, device="npu") * 0.3).requires_grad_()
    k = (torch.randn(b, sk, hkv, d, dtype=dtype, device="npu") * 0.3).requires_grad_()
    v = (torch.randn(b, sk, hkv, d, dtype=dtype, device="npu") * 0.3).requires_grad_()
    sink = torch.randn(hq, dtype=torch.float32, device="npu")  # requires_grad=False
    dout = torch.randn(b, sq, hq, d, dtype=dtype, device="npu") * 0.3

    # 1) requires_grad=False on sink: dq/dk/dv match sink reference, sink.grad stays None.
    out, lse = _call_dense(q, k, v, sink, causal=True)
    out.backward(dout)
    torch_npu.npu.synchronize()
    assert sink.grad is None

    out_ref, lse_ref, dq_ref, dk_ref, dv_ref, dsink_ref = _sink_attention_ref(
        q, k, v, sink, dout, causal=True
    )
    rtol, atol = _tol(dtype)
    _assert_close_f64(q.grad, dq_ref, rtol, atol, "no-sink-grad dq")
    _assert_close_f64(k.grad, dk_ref, rtol, atol, "no-sink-grad dk")
    _assert_close_f64(v.grad, dv_ref, rtol, atol, "no-sink-grad dv")

    # 2) Direct _flash_attn_backward call computes explicit dsink buffer.
    mod = importlib.import_module("flash_attn_npu_4.flash_attn_npu_interface_950")
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dsink = torch.empty_like(sink)
    mod._flash_attn_backward(
        q.detach(),
        k.detach(),
        v.detach(),
        out.detach(),
        dout,
        lse.detach(),
        causal=True,
        dq=dq,
        dk=dk,
        dv=dv,
        learnable_sink=sink,
        dsink=dsink,
    )
    torch_npu.npu.synchronize()
    _assert_close_f64(dsink, dsink_ref, rtol, atol, "direct bwd dsink")

    # 3) Non-zero dlse with learnable_sink must fail explicitly.
    q2 = q.detach().clone().requires_grad_()
    k2 = k.detach().clone().requires_grad_()
    v2 = v.detach().clone().requires_grad_()
    s2 = sink.detach().clone().requires_grad_()
    out2, lse2 = _call_dense(q2, k2, v2, s2, causal=True, return_lse=True)
    with pytest.raises(NotImplementedError, match="LSE"):
        (out2.sum() + lse2.sum()).backward()


@pytest.mark.parametrize("page_layout", ["BBND", "BNBD"])
@pytest.mark.parametrize("num_splits", [1, 4])
@pytest.mark.parametrize("causal", [False, True])
def test_sink_paged_kv_and_flash_decode(page_layout, num_splits, causal):
    torch.manual_seed(808)
    dtype = torch.bfloat16
    q_lens = [1, 4, 2]
    kv_lens = [384, 512, 160]
    page_size = 128
    hq, hkv, d = 16, 4, 128
    batch = len(q_lens)
    max_pages = max(math.ceil(kl / page_size) for kl in kv_lens)
    num_pages = batch * max_pages

    cu_q_list = [0]
    for ql in q_lens:
        cu_q_list.append(cu_q_list[-1] + ql)
    q = torch.randn(cu_q_list[-1], hq, d, dtype=dtype, device="npu") * 0.3
    k_logical = torch.randn(num_pages, page_size, hkv, d, dtype=dtype, device="npu") * 0.3
    v_logical = torch.randn(num_pages, page_size, hkv, d, dtype=dtype, device="npu") * 0.3
    if page_layout == "BNBD":
        k_cache = k_logical.transpose(1, 2).contiguous().transpose(1, 2)
        v_cache = v_logical.transpose(1, 2).contiguous().transpose(1, 2)
    else:
        k_cache = k_logical
        v_cache = v_logical

    page_table = torch.arange(num_pages, dtype=torch.int32, device="npu").view(batch, max_pages)
    cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device="npu")
    cache_seqlens = torch.tensor(kv_lens, dtype=torch.int32, device="npu")
    sink = torch.linspace(-3.0, 4.0, hq, dtype=torch.float32, device="npu")

    out, lse = flash_attn_npu_4.flash_attn_varlen_func(
        q,
        k_cache,
        v_cache,
        cu_seqlens_q=cu_q,
        max_seqlen_q=max(q_lens),
        seqused_k=cache_seqlens,
        page_table=page_table,
        causal=causal,
        num_splits=num_splits,
        return_lse=True,
        learnable_sink=sink,
    )
    torch_npu.npu.synchronize()

    # Build gathered reference per batch sequence.
    out_pieces, lse_pieces = [], []
    for bi in range(batch):
        qs, qe = cu_q_list[bi], cu_q_list[bi + 1]
        kl = kv_lens[bi]
        blocks = page_table[bi].cpu().tolist()
        kb = k_logical[blocks].reshape(-1, hkv, d)[:kl].unsqueeze(0)
        vb = v_logical[blocks].reshape(-1, hkv, d)[:kl].unsqueeze(0)
        qb = q[qs:qe].unsqueeze(0)
        ob, lb = _sink_attention_ref(qb, kb, vb, sink, causal=causal)
        out_pieces.append(ob.squeeze(0))
        lse_pieces.append(lb.squeeze(0))

    out_ref = torch.cat(out_pieces, dim=0)
    lse_ref = torch.cat(lse_pieces, dim=1)
    rtol, atol = _tol(dtype)
    lse_rtol, lse_atol = _lse_tol(dtype)
    _assert_close_f64(out, out_ref, rtol, atol, f"paged {page_layout} splits={num_splits} out")
    _assert_close_f64(
        lse, lse_ref, lse_rtol, lse_atol, f"paged {page_layout} splits={num_splits} lse"
    )


def test_sink_validation_errors():
    b, sq, sk, hq, hkv, d = 1, 32, 32, 4, 2, 128
    q = torch.randn(b, sq, hq, d, dtype=torch.bfloat16, device="npu")
    k = torch.randn(b, sk, hkv, d, dtype=torch.bfloat16, device="npu")
    v = torch.randn(b, sk, hkv, d, dtype=torch.bfloat16, device="npu")

    # Wrong shape
    with pytest.raises((RuntimeError, ValueError), match="learnable_sink|num_heads|shape"):
        _call_dense(q, k, v, torch.randn(hq + 1, dtype=torch.float32, device="npu"))

    # Wrong rank
    with pytest.raises((RuntimeError, ValueError), match="learnable_sink|1D"):
        _call_dense(q, k, v, torch.randn(1, hq, dtype=torch.float32, device="npu"))

    # Unsupported sink dtype
    with pytest.raises((RuntimeError, ValueError), match="learnable_sink|FP32"):
        _call_dense(q, k, v, torch.randn(hq, dtype=torch.float64, device="npu"))

    # FP8 QKV with learnable_sink rejected
    qf = torch.randn(b, sq, hq, d, dtype=torch.bfloat16, device="npu").to(torch.float8_e4m3fn)
    kf = torch.randn(b, sk, hkv, d, dtype=torch.bfloat16, device="npu").to(torch.float8_e4m3fn)
    vf = torch.randn(b, sk, hkv, d, dtype=torch.bfloat16, device="npu").to(torch.float8_e4m3fn)
    with pytest.raises((RuntimeError, ValueError, NotImplementedError), match="FP8|learnable_sink"):
        _call_dense(
            qf,
            kf,
            vf,
            torch.randn(hq, dtype=torch.float32, device="npu"),
            return_lse=False,
        )

    # Direct backward validation: dsink without sink, non-contiguous dsink, mismatched dtype
    out, lse = _call_dense(q, k, v, torch.randn(hq, dtype=torch.float32, device="npu"))
    dout = torch.randn_like(out)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    mod = importlib.import_module("flash_attn_npu_4.flash_attn_npu_interface_950")

    def _run_bwd(sink_arg, dsink_arg):
        mod._flash_attn_backward(
            q,
            k,
            v,
            out,
            dout,
            lse,
            dq=dq,
            dk=dk,
            dv=dv,
            learnable_sink=sink_arg,
            dsink=dsink_arg,
        )

    with pytest.raises((RuntimeError, ValueError), match="sink"):
        _run_bwd(None, torch.empty(hq, dtype=torch.float32, device="npu"))

    with pytest.raises((RuntimeError, ValueError), match="contiguous"):
        _run_bwd(
            torch.randn(hq, dtype=torch.float32, device="npu"),
            torch.empty(hq * 2, dtype=torch.float32, device="npu")[::2],
        )

    with pytest.raises((RuntimeError, ValueError), match="dtype"):
        _run_bwd(
            torch.randn(hq, dtype=torch.float32, device="npu"),
            torch.empty(hq, dtype=torch.bfloat16, device="npu"),
        )


@pytest.mark.parametrize(
    "case_id,batch,seqlen,heads,causal,window",
    [
        # Generalized non-4K/32K sequence lengths covering m < aicNum (G > 1),
        # m == aicNum (dblPairDq), partial last wave (m % groupCols != 0),
        # and multi-wave Causal + SWA.
        ("wide_det_causal_256", 1, 256, 4, True, (-1, -1)),
        ("wide_det_causal_1024_g", 2, 1024, 4, True, (-1, -1)),
        ("wide_det_causal_1536_g", 2, 1536, 4, True, (-1, -1)),
        ("wide_det_causal_2048_g", 2, 2048, 4, True, (-1, -1)),
        ("wide_det_causal_3072", 1, 3072, 4, True, (-1, -1)),
        ("wide_det_causal_3584", 1, 3584, 4, True, (-1, -1)),
        ("wide_det_causal_4096", 1, 4096, 4, True, (-1, -1)),
        ("wide_det_causal_4608_tail", 1, 4608, 4, True, (-1, -1)),
        ("wide_det_causal_6144_g", 1, 6144, 4, True, (-1, -1)),
        ("wide_det_swa_512_w1", 2, 512, 4, False, (127, 0)),
        ("wide_det_swa_2048_w2", 1, 2048, 8, False, (255, 0)),
        ("wide_det_swa_4096_w4", 1, 4096, 4, False, (511, 0)),
    ],
)
def test_sink_wide_det_d256_tnd_generalized_causal_and_swa(
    case_id, batch, seqlen, heads, causal, window
):
    """Verify generalized D=256 uniform TND wide-det Causal and SWA schedules with learnable_sink."""
    torch.manual_seed(909)
    dtype = torch.bfloat16
    d = 256
    total_q = batch * seqlen
    q0 = torch.randn(total_q, heads, d, dtype=dtype, device="npu") * 0.25
    k0 = torch.randn(total_q, heads, d, dtype=dtype, device="npu") * 0.25
    v0 = torch.randn(total_q, heads, d, dtype=dtype, device="npu") * 0.25
    sink0 = torch.linspace(-1.5, 2.5, heads, dtype=torch.float32, device="npu")
    dout = torch.randn(total_q, heads, d, dtype=dtype, device="npu") * 0.25
    cu = torch.tensor([bi * seqlen for bi in range(batch + 1)], dtype=torch.int32, device="npu")

    runs = []
    for _ in range(2):
        q = q0.detach().clone().requires_grad_()
        k = k0.detach().clone().requires_grad_()
        v = v0.detach().clone().requires_grad_()
        sink = sink0.detach().clone().requires_grad_()
        out, lse = _call_varlen(
            q,
            k,
            v,
            cu,
            cu,
            seqlen,
            seqlen,
            sink,
            causal=causal,
            window_size=window,
            deterministic=True,
        )
        out.backward(dout)
        torch_npu.npu.synchronize()
        runs.append(
            (
                out.detach().cpu(),
                lse.detach().cpu(),
                q.grad.detach().cpu(),
                k.grad.detach().cpu(),
                v.grad.detach().cpu(),
                sink.grad.detach().cpu(),
            )
        )

    for name, a, b in zip(("out", "lse", "dq", "dk", "dv", "dsink"), runs[0], runs[1]):
        assert torch.equal(a, b), f"{case_id} {name} not bit-exact deterministic"

    # Compute exact FP64 reference per batch/head to keep peak CPU RAM small.
    out_ref = torch.empty((total_q, heads, d), dtype=torch.float64)
    lse_ref = torch.empty((heads, total_q), dtype=torch.float64)
    dq_ref = torch.empty((total_q, heads, d), dtype=torch.float64)
    dk_ref = torch.empty((total_q, heads, d), dtype=torch.float64)
    dv_ref = torch.empty((total_q, heads, d), dtype=torch.float64)
    dsink_ref = torch.zeros((heads,), dtype=torch.float64)
    for bi in range(batch):
        qs, qe = bi * seqlen, (bi + 1) * seqlen
        for h in range(heads):
            ob, lb, dqb, dkb, dvb, dsb = _sink_attention_ref(
                q0[qs:qe, h : h + 1].unsqueeze(0),
                k0[qs:qe, h : h + 1].unsqueeze(0),
                v0[qs:qe, h : h + 1].unsqueeze(0),
                sink0[h : h + 1],
                dout[qs:qe, h : h + 1].unsqueeze(0),
                causal=causal,
                window_size=window,
            )
            out_ref[qs:qe, h : h + 1] = ob.squeeze(0)
            lse_ref[h : h + 1, qs:qe] = lb.squeeze(0)
            dq_ref[qs:qe, h : h + 1] = dqb.squeeze(0)
            dk_ref[qs:qe, h : h + 1] = dkb.squeeze(0)
            dv_ref[qs:qe, h : h + 1] = dvb.squeeze(0)
            dsink_ref[h : h + 1] += dsb

    out_act, lse_act, dq_act, dk_act, dv_act, dsink_act = runs[0]
    rtol, atol = _tol(dtype)
    lse_rtol, lse_atol = _lse_tol(dtype)
    _assert_close_f64(out_act, out_ref, rtol, atol, f"{case_id} out")
    _assert_close_f64(lse_act, lse_ref, lse_rtol, lse_atol, f"{case_id} lse")
    _assert_close_f64(dq_act, dq_ref, rtol, atol, f"{case_id} dq")
    _assert_close_f64(dk_act, dk_ref, rtol, atol, f"{case_id} dk")
    _assert_close_f64(dv_act, dv_ref, rtol, atol, f"{case_id} dv")
    _assert_close_f64(dsink_act, dsink_ref, rtol, atol, f"{case_id} dsink")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal,window", [(True, (-1, -1)), (False, (511, 0)), (False, (-1, -1))])
def test_sink_vs_nosink_accuracy_parity(dtype, causal, window):
    """Ensure enabling learnable_sink (including large positive/negative sinks) does not degrade accuracy."""
    torch.manual_seed(1010)
    seqlen, heads, d = 1024, 4, 256
    q0 = torch.randn(seqlen, heads, d, dtype=dtype, device="npu") * 0.5
    k0 = torch.randn(seqlen, heads, d, dtype=dtype, device="npu") * 0.5
    v0 = torch.randn(seqlen, heads, d, dtype=dtype, device="npu") * 0.5
    dout = torch.randn(seqlen, heads, d, dtype=dtype, device="npu") * 0.5
    cu = torch.tensor([0, seqlen], dtype=torch.int32, device="npu")

    def _rel_rms(act: torch.Tensor, ref: torch.Tensor) -> float:
        a = act.detach().cpu().double()
        r = ref.double()
        return math.sqrt(((a - r) ** 2).sum().item() / max((r**2).sum().item(), 1e-12))

    def _run(sink_val: torch.Tensor | None):
        q = q0.clone().requires_grad_()
        k = k0.clone().requires_grad_()
        v = v0.clone().requires_grad_()
        s = sink_val.clone().requires_grad_() if sink_val is not None else None
        out, lse = _call_varlen(
            q,
            k,
            v,
            cu,
            cu,
            seqlen,
            seqlen,
            s,
            causal=causal,
            window_size=window,
            deterministic=True,
        )
        out.backward(dout)
        torch_npu.npu.synchronize()
        oref, lref, dqref, dkref, dvref, dsref = _sink_attention_ref(
            q0.unsqueeze(0),
            k0.unsqueeze(0),
            v0.unsqueeze(0),
            sink_val,
            dout.unsqueeze(0),
            causal=causal,
            window_size=window,
        )
        return (
            _rel_rms(out, oref.squeeze(0)),
            (lse.detach().cpu().double() - lref.squeeze(0)).abs().max().item(),
            _rel_rms(q.grad, dqref.squeeze(0)),
            _rel_rms(k.grad, dkref.squeeze(0)),
            _rel_rms(v.grad, dvref.squeeze(0)),
        )

    base = _run(None)
    # Test negative, moderate, and large positive sink logits.
    for sink_vals in (
        torch.full((heads,), -10.0, dtype=torch.float32, device="npu"),
        torch.linspace(-2.0, 2.0, heads, dtype=torch.float32, device="npu"),
        torch.full((heads,), 10.0, dtype=torch.float32, device="npu"),
    ):
        cur = _run(sink_vals)
        floor = 5e-4 if dtype == torch.float16 else 3e-3
        for metric_name, b_err, s_err in zip(("out", "lse", "dq", "dk", "dv"), base, cur):
            assert s_err <= max(b_err * 2.0, floor), (
                f"Sink accuracy degraded vs NoSink on {metric_name} ({dtype}, causal={causal}, "
                f"window={window}): base={b_err:.4e}, sink={s_err:.4e}"
            )
