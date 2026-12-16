# Copyright (c) 2026, Minghua Shen.

"""Shared fixtures for CATLASS DSL tests."""

import pytest
import torch

from tests.common.golden_cache import get_or_compute_golden
from tests.common.timing import begin, finish

try:
    import torch_npu
except (ImportError, OSError):
    torch_npu = None


class _UnsupportedHardwareModule(pytest.Module):
    def collect(self):
        # Skip before importing tests that load CATLASS or the FA4 extension.
        pytest.skip("CATLASS DSL tests require Ascend950")


def pytest_pycollect_makemodule(module_path, parent):
    if (
        torch_npu is None
        or not torch_npu.npu.is_available()
        or "Ascend950" not in torch_npu.npu.get_device_name()
    ):
        return _UnsupportedHardwareModule.from_parent(parent, path=module_path)


@pytest.fixture(autouse=True)
def _seed_per_case(request, monkeypatch, _golden_case_id):
    # Override the repository timing fixture, which wraps attention callables.
    torch.manual_seed(0)
    nodeid = request.node.nodeid
    state = begin()
    monkeypatch.setattr(get_or_compute_golden, "_ci_timing_state", state, raising=False)
    yield
    request.node.user_properties.append(("ci_timing", finish(state, nodeid)))


@pytest.fixture(scope="module")
def device():
    pytest.importorskip("torch_npu")
    device_count = torch.npu.device_count()
    if device_count < 1:
        pytest.skip("Ascend NPU unavailable")
    return torch.device("npu:0")


@pytest.fixture
def isolated_compile_cache(monkeypatch):
    """Ensure each invocation observes compilation, even with disk caching enabled."""
    from flash_attn_npu_4.catlass_dsl import runtime
    from flash_attn_npu_4.catlass_dsl.cache_utils import JITCache

    cache = JITCache()
    monkeypatch.setattr(runtime, "compile_cache", cache)
    yield cache
    cache.clear()


@pytest.fixture(scope="module")
def requires_mxfp8():
    from flash_attn_npu_4.catlass_dsl.utils import catlass_version

    if catlass_version()[0] < (2, 2):
        pytest.skip("MXFP8 kernels require CATLASS >=2.2")


@pytest.fixture(scope="module")
def mxfp8_device(device, requires_mxfp8):
    return device
