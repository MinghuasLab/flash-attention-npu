"""Test Ascend 950 backward alignment using shape-only tensors."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
pytest.importorskip("flash_attn_npu_3_950")
api = pytest.importorskip("flash_attn_npu_3.flash_attn_npu_interface_950")


def select(d, dv=None, *, s=4096, tnd=False, causal=False, batch=1, heads=16, kv_heads=4):
    prefix = (s * batch,) if tnd else (batch, s)
    q, k, v = [
        torch.empty((*prefix, n, width), device="meta", dtype=torch.float16)
        for n, width in [(heads, d), (kv_heads, d), (kv_heads, dv or d)]
    ]
    cu = torch.empty(batch + 1, device="meta", dtype=torch.int32) if tnd else None
    return api._backward_alignment(q, k, v, cu, cu, s, s, None, None, causal, -1, -1, 0.0, False)


@pytest.mark.parametrize("tnd", [False, True])
def test_dense_alignment(tnd):
    assert select(127, s=16384, tnd=tnd, heads=128, kv_heads=32) == (128, 128)
    assert select(127, tnd=tnd, s=512) is None
    assert select(127, tnd=tnd, causal=True) is None
    assert select(127, tnd=tnd, s=2047) == (128, 128)
    assert select(127, tnd=tnd, s=2048, heads=8, kv_heads=8) is None
    assert select(120, tnd=tnd, s=4096) == (128, 128)


def test_multi_segment_tnd_keeps_native_layout():
    assert select(127, tnd=True, batch=2) is None


def test_estimates_and_margin(monkeypatch):
    assert api._backward_pad_cost_ns(1, 512, 16, 4, 127, False) == (101081, 231912)
    assert select(120, s=2048) is None
    assert select(127, s=2048) == (128, 128)
    for cost, expected in [(91, None), (90, (128, 128))]:
        monkeypatch.setattr(api, "_backward_pad_cost_ns", lambda *args, cost=cost: (100, cost))
        assert select(127) == expected


def test_all_head_widths():
    for d in range(1, 513):
        choice = select(d)
        if d % 16 == 0:
            assert choice is None
        if choice is not None:
            width = (d + 15) // 16 * 16
            assert choice == (width, width)
    assert select(111, 125) is None
    assert select(165, 22) is None
    assert api._backward_head_dims(165, 22) == (192, 128)
    assert select(513) is None
