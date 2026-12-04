# Copyright (c) 2026, Minghua Shen.
"""Public FA4 regression cases for Ascend 950 deterministic TND backward."""

import pytest

from tests.common.det_tnd_workloads import FEATURE_CASES, check_gradients

torch_npu = pytest.importorskip("torch_npu")

if not torch_npu.npu.device_count() or "950" not in torch_npu.npu.get_device_name():
    pytest.skip("deterministic TND workloads require Ascend 950", allow_module_level=True)


@pytest.mark.golden_api("flash_attn_varlen_func")
@FEATURE_CASES
def test_det_tnd_gradients(q_lengths, kv_lengths, hq, hkv, dqk, dv, dtype, scale, causal):
    from flash_attn_npu_4 import flash_attn_varlen_func

    check_gradients(
        flash_attn_varlen_func, q_lengths, kv_lengths, hq, hkv, dqk, dv, dtype, scale, causal
    )
