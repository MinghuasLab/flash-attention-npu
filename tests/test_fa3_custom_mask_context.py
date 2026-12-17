# Copyright (c) 2026, Minghua Shen.

import inspect
import threading

import pytest

from flash_attn_npu_3 import fa3_custom_mask, flash_attn_with_kvcache
from flash_attn_npu_3.custom_mask import _FA3_CUSTOM_MASK


def test_custom_mask_public_signature_and_nested_exception_restore():
    parameters = inspect.signature(flash_attn_with_kvcache).parameters
    assert "attn_mask" not in parameters
    assert "attn_mask_packed_keep" not in parameters

    outer = object()
    inner = object()
    assert _FA3_CUSTOM_MASK.get() is None
    with fa3_custom_mask(outer):
        assert _FA3_CUSTOM_MASK.get() is outer
        with pytest.raises(ValueError, match="stop inner scope"):
            with fa3_custom_mask(inner):
                assert _FA3_CUSTOM_MASK.get() is inner
                raise ValueError("stop inner scope")
        assert _FA3_CUSTOM_MASK.get() is outer
    assert _FA3_CUSTOM_MASK.get() is None


def test_custom_mask_context_is_thread_local():
    outer = object()
    inner = object()
    observed = []

    def worker():
        observed.append(_FA3_CUSTOM_MASK.get() is None)
        with fa3_custom_mask(inner):
            observed.append(_FA3_CUSTOM_MASK.get() is inner)
        observed.append(_FA3_CUSTOM_MASK.get() is None)

    with fa3_custom_mask(outer):
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        assert _FA3_CUSTOM_MASK.get() is outer
    assert observed == [True, True, True]
    assert _FA3_CUSTOM_MASK.get() is None
