import json

import pytest
import torch

from reference import attention, dual_metrics, compute_reference
from execution import prepare
from specs import ROOT, APIS, validate, coverage
from run import execution_started
from dropout_mask import decode_signed_mask


def test_dropout_sign_decoding_preserves_positive_and_negative_zero():
    returned = torch.tensor([0.0, -0.0, 0.5, -0.5])
    assert torch.equal(decode_signed_mask(returned), torch.tensor([True, False, True, False]))


def test_all_manifests_have_exact_quotas_and_distinct_configurations():
    for api in APIS:
        cases = json.loads((ROOT / "manifests" / f"{api}.json").read_text())
        assert len(cases) == 800
        assert coverage(cases)["dtype"] == {"fp16": 400, "bf16": 400}
        assert len({s["configuration_sha256"] for s in cases}) == 800
        for s in cases:
            validate(s, 20)


@pytest.mark.parametrize("nq,nk", [(5, 2), (2, 5), (3, 0), (0, 3)])
def test_causal_empty_rows_and_gradients(nq, nk):
    q = torch.randn(nq, 4, 8, dtype=torch.float64, requires_grad=True)
    k = torch.randn(nk, 2, 8, dtype=torch.float64, requires_grad=True)
    v = torch.randn(nk, 2, 8, dtype=torch.float64, requires_grad=True)
    spec = dict(dtype="fp16", softmax_scale=None, softcap=0, window=[-1, -1], causal=True, dropout_p=0)
    out, lse = attention(q, k, v, spec)
    if nq > nk:
        assert torch.equal(out[:nq-nk], torch.zeros_like(out[:nq-nk]))
        assert torch.isposinf(lse[:, :nq-nk]).all()
    grads = torch.autograd.grad(out.sum(), (q, k, v))
    assert all(torch.isfinite(x).all() for x in grads)
    if nq and nk:
        scores = (q.transpose(0, 1) @ k.repeat_interleave(2, dim=1).permute(1, 2, 0)) / 8**0.5
        keep = torch.arange(nk)[None] <= torch.arange(nq)[:, None] + nk - nq
        scores = scores.masked_fill(~keep, -float("inf"))
        expected = (scores.softmax(-1).nan_to_num() @ v.repeat_interleave(2, dim=1).transpose(0, 1)).transpose(0, 1)
        torch.testing.assert_close(out, expected)


def test_comparator_rejects_nan_inf_shape_and_wrong_cache():
    zero = torch.zeros(2)
    assert not dual_metrics(torch.full((2,), float("nan")), zero, zero)["passed"]
    assert not dual_metrics(torch.full((2,), float("inf")), zero, zero)["passed"]
    assert not dual_metrics(torch.zeros(1), zero, zero)["passed"]
    assert not dual_metrics(torch.ones(2), zero, zero, exact=True)["passed"]
    inf = torch.tensor([float("inf"), 1.0])
    assert dual_metrics(inf, inf, inf)["passed"]


def test_case_seed_reproduces_input_tensors():
    s = json.loads((ROOT / "manifests" / "fixed.json").read_text())[0]
    a, b = prepare(s), prepare(s)
    for name in ("q", "k", "v", "dout"):
        assert torch.equal(a[name], b[name])


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_reference_gradients_match_input_dtype_autograd(dtype):
    s = json.loads((ROOT / "manifests" / "fixed.json").read_text())[0]
    s.update(dtype=dtype, batch=2, heads=4, kv_heads=2, dim=8, sq=5, sk=7,
             q_lengths=[5, 5], k_lengths=[7, 7], capacity=7,
             dropout_p=0, softcap=0, softmax_scale=None, window=[-1, -1],
             causal=False, alibi="none", distribution="normal1", backward=True)
    context = prepare(s)
    reference = compute_reference(context)
    q, k, v = [context[n].clone().requires_grad_() for n in ("q", "k", "v")]
    kr = k.float().repeat_interleave(2, dim=2).permute(0, 2, 3, 1)
    vr = v.float().repeat_interleave(2, dim=2).transpose(1, 2)
    scores = (q.float().transpose(1, 2) * 8**-0.5) @ kr
    expected = (scores.softmax(-1) @ vr).transpose(1, 2).to(q.dtype)
    grads = torch.autograd.grad(expected, (q, k, v), context["dout"])
    torch.testing.assert_close(reference["out"], expected)
    for name, grad in zip(("dq", "dk", "dv"), grads):
        torch.testing.assert_close(reference[name], grad)


def test_recovery_distinguishes_tensor_cleanup_from_cases_never_launched(tmp_path):
    # A CPU FileNotFoundError from a poisoned previous NPU case is not proof
    # that the public API ran. An input snapshot is proof of an attempted call.
    assert not execution_started(tmp_path, {"status": "error"})
    (tmp_path / "inputs.pt").write_bytes(b"input snapshot")
    assert execution_started(tmp_path, {"status": "error"})
    # Successful comparisons delete their large tensors. Keep the verdict.
    (tmp_path / "inputs.pt").unlink()
    assert execution_started(tmp_path, {"status": "passed"})
