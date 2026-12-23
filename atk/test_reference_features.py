# Copyright (c) 2026, Minghua Shen.

"""Small CPU examples independent of the NPU and the ATK precision provider."""

import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parent


def module(relative):
    return SimpleNamespace(**runpy.run_path(str(ROOT / relative)))


ref = module("fa3/reference/reference.py")
accuracy = module("report/standard_accuracy.py")
dropout = module("fa3/reference/dropout_mask.py")


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.delenv("FA_ATK_VECTOR_DEVICE", raising=False)


def spec(**kwargs):
    return (
        dict(
            api="fixed",
            dtype="fp16",
            causal=False,
            window=[-1, -1],
            softmax_scale=None,
            softcap=0.0,
            dropout_p=0.0,
            return_aux=True,
            backward=False,
            paged=False,
            q_lengths=[2],
            k_lengths=[3],
        )
        | kwargs
    )


@pytest.mark.parametrize("low", [False, True])
def test_overflow_and_empty_causal_rows(low):
    q = torch.full((5, 2, 64), 100.0, dtype=torch.float16)
    k = q[:2, :1]
    out, lse = ref.attention(
        q, k, torch.full_like(k, 3), spec(softmax_scale=1.0, causal=True), low_precision=low
    )
    assert (out[:3] == 0).all() and (out[3:] == 3).all()
    assert lse[:, :3].isposinf().all() and lse[:, 3:].isfinite().all()


def test_storage_rounding_preserves_finite_fp64():
    x = torch.tensor([-65529.31825597791, -64394.11805636], dtype=torch.float64)
    high = ref._store(x, torch.float16, False)
    low = ref._store(x.float(), torch.float16, True)
    assert high[0].isneginf() and low[0].isneginf()
    assert high[1] == x[1] and low[1] == -64384


@pytest.mark.parametrize("low", [False, True])
def test_combine_empty_and_single_live_split(low):
    lse = torch.tensor([[[-torch.inf, 0.0]], [[-torch.inf, -torch.inf]]])
    part = torch.tensor([[[[3.0], [4.0]]], [[[0.0], [7.0]]]])
    result = ref.compute_reference(
        dict(spec=spec(api="combine"), out_partial=part, lse_partial=lse), low
    )
    assert result["out"].flatten().tolist() == [0.0, 4.0]
    assert result["lse"].flatten().tolist() == [-torch.inf, 0.0]


def test_gqa_gradients_with_unequal_value_width_and_dropout():
    rng = torch.Generator().manual_seed(131)
    q, k, v = [
        torch.randn(shape, dtype=torch.float64, generator=rng, requires_grad=True)
        for shape in ((1, 2, 4, 3), (1, 3, 2, 3), (1, 3, 2, 5))
    ]
    mask = torch.rand((1, 4, 2, 3), generator=rng) > 0.25
    dy = torch.randn((1, 2, 4, 5), dtype=torch.float64, generator=rng)
    s = spec(backward=True, softmax_scale=0.25, softcap=3.0, dropout_p=0.25)
    result = ref.compute_reference(
        dict(spec=s, q=q.detach(), k=k.detach(), v=v.detach(), dout=dy, drop_mask=mask)
    )
    logits = torch.einsum("bihd,bjhd->bhij", q, k.repeat_interleave(2, 2)) * 0.25
    probs = (3 * torch.tanh(logits / 3)).softmax(-1) * mask / 0.75
    out = torch.einsum("bhij,bjhd->bihd", probs, v.repeat_interleave(2, 2))
    torch.testing.assert_close(result["out"], out)
    for key, grad in zip(("dq", "dk", "dv"), torch.autograd.grad(out, (q, k, v), dy)):
        torch.testing.assert_close(result[key], grad)


def test_fp8_tensor_and_block_grouping():
    x = torch.ones((2, 4, 64), dtype=torch.float64)
    y = torch.ones((3, 2, 64), dtype=torch.float64)
    q, _, _ = ref._decode_fp8(dict(spec={}, q_descale=torch.tensor([[2.0, 3.0]])), 0, x, y, y, 0, 0)
    assert q[0, :, 0].tolist() == [2.0, 2.0, 3.0, 3.0]
    blocks = dict(
        spec=spec(block_scales=True, k_lengths=[1, 3]),
        q_descale=torch.full((4, 4, 1, 2), 127, dtype=torch.uint8),
        k_descale=torch.full((4, 2, 1, 2), 127, dtype=torch.uint8),
        v_descale=torch.full((2, 2, 64, 2), 127, dtype=torch.uint8),
    )
    blocks["q_descale"][2:, ..., 1] = 128
    blocks["v_descale"][1, ..., 0] = 126
    q, k, v = ref._decode_fp8(blocks, 1, x, y, y, 2, 1)
    assert (q[..., :32] == 1).all() and (q[..., 32:] == 2).all()
    assert (v == 0.5).all() and (k == 1).all()


@pytest.mark.parametrize("low", [False, True])
def test_flex_aux_mask_and_lse_gradient(low):
    q = torch.ones(1, 2, 1, 1)
    k = torch.zeros(1, 3, 1, 1)
    v = torch.tensor([1.0, 3.0, 9.0]).reshape(1, 3, 1, 1)
    ctx = dict(
        spec=spec(flex=True, backward=True, arch=950),
        q=q,
        k=k,
        v=v,
        dout=torch.zeros_like(q),
        dlse=torch.ones(1, 1, 2),
        aux_tensors=[torch.zeros(3)],
        aux_scalars=(0.5,),
    )
    result = ref.compute_reference(ctx, low)
    assert result["out"].flatten().tolist() == [1.0, 2.0]
    assert result["dk"].flatten().tolist() == [0.75, 0.25, 0.0]


def test_sink_and_packed_keep():
    keep = ref._custom_keep(
        {"attn_mask_packed_keep": torch.tensor([[5], [2]], dtype=torch.uint8)}, 0, 2, 3
    )
    assert keep.tolist() == [[True, False, True], [False, True, False]]
    ctx = dict(
        spec=spec(),
        q=torch.zeros(1, 2, 1, 1),
        k=torch.zeros(1, 3, 1, 1),
        v=torch.ones(1, 3, 1, 1),
        learnable_sink=torch.zeros(1),
    )
    for low in (False, True):
        assert (ref.compute_reference(ctx, low)["out"] == 0.75).all()


def test_sign_bit_distinguishes_positive_and_negative_zero():
    mask = torch.tensor([[[[0.0, -0.0, 1.0], [-1.0, 0.0, 1.0]]]])
    expected = torch.tensor([[[[True, False, True], [False, True, True]]]])
    dropout.validate_signed_mask(spec(), expected, mask)
    with pytest.raises(ValueError, match="Dropout mask"):
        dropout.validate_signed_mask(spec(), ~expected, mask)


def test_structural_checks_cannot_be_hidden_by_finite_projection():
    x = torch.tensor([1.0, torch.inf, -torch.inf, torch.nan])
    y = torch.tensor([1.0, torch.inf, 65504.0, 0.0])
    assert accuracy.finite_domain("out", x, y, x)[1] == 1
    assert accuracy.finite_domain("lse", x, y, x)[1] == 2
    assert accuracy.finite_domain("out", x, -x, x)[1] == 2
    assert accuracy.finite_domain("out", x, x, y)[1] == 2
    assert accuracy.numeric_outputs(spec(), {"lse": x[1:3]})["lse"].tolist() == [0.0]


def test_accuracy_stages_share_one_mask(tmp_path):
    s = spec(id=7, seed=7, dropout_p=0.25)
    config = SimpleNamespace(
        inputs=[SimpleNamespace(name="case_spec", range_values=json.dumps(s))], id=7
    )

    def run_npu(s):
        torch.save(dict(spec=s), tmp_path / "inputs.pt")
        return {"out": torch.tensor([2.0, 65504.0])}

    calls = []

    def reference(context, low_precision):
        calls.append(low_precision)
        return {"out": torch.tensor([2.0, 65504.0 if low_precision else torch.inf])}

    for device, high in (("npu", False), ("cpu", True), ("cpu", False)):
        task = SimpleNamespace(case_config=config, is_benchmark_task=high)
        (value,) = accuracy.run_accuracy_api(
            SimpleNamespace(device=device, task_result=task),
            run_npu,
            reference,
            lambda _: tmp_path,
            lambda path, x: torch.save(x, path),
            lambda path, x: path.write_text(json.dumps(x)),
        )
        assert value.tolist() == [2.0]
    assert calls == [False, True]
