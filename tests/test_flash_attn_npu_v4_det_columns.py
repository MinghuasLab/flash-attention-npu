# Copyright (c) 2026, Minghua Shen.

import pytest

from tests import test_flash_attn_npu_v4_bwd_det as flash_attn_npu_4
from tests.common.det_columns import check_det_column_gradients, column_cases


@pytest.mark.golden_api("_flash_attn_backward")
@column_cases
def test_det_column_gradients(layout, lengths, hq, hkv, dim, causal, dtype, kv_lengths):
    check_det_column_gradients(
        flash_attn_npu_4, layout, lengths, hq, hkv, dim, causal, dtype, kv_lengths
    )
