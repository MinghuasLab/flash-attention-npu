"""Host-side MXFP8 callback tracing and Tensor ownership regressions."""

import builtins
import gc
from types import FunctionType
import weakref

import pytest
import torch
from catlass import tla

from flash_attn_npu_4.catlass_dsl.kernels.flash_fwd_mxfp8_arch35 import _mx_trace_callback


def _native_source(fn):
    # Exercise the source-unwrapping protocol without compiler/runtime owners.
    fn._tla_jit = True
    return fn


@pytest.fixture
def trace_without_gc():
    _mx_trace_callback.cache_clear()
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        _mx_trace_callback.cache_clear()
        if enabled:
            gc.enable()
        gc.collect()


def _attribute_predicate(q, k):
    return q.real >= k


def test_trace_does_not_capture_unused_globals(trace_without_gc):
    tensor = torch.empty(32)
    reference = weakref.ref(tensor)
    # "real" is an attribute name in co_names, not a global dependency.
    scope = {"__builtins__": builtins, "unused": tensor, "real": tensor}
    callback = _native_source(FunctionType(_attribute_predicate.__code__, scope))
    traced = _mx_trace_callback(callback)
    del scope["unused"], scope["real"], tensor
    assert traced(3, 2)
    assert not traced(1, 2)
    assert reference() is None


_TRACE_STEP = 2
_TRACE_OFFSET = 3


@_native_source
def _trace_helper(value):
    return value + _TRACE_STEP


@_native_source
def _nested_globals(length):
    def inner():
        return _TRACE_OFFSET

    return tuple(_trace_helper(value) + inner() for value in range(length))


def test_trace_preserves_nested_globals_and_jit_helpers():
    traced = _mx_trace_callback(_nested_globals)
    assert traced(3) == (5, 6, 7)
    assert traced.__module__ == _nested_globals.__module__


def _shared_helpers(value):
    return first(value) + second(value)  # noqa: F821


def test_trace_preserves_shared_helper_dependencies():
    scope = {"first": _trace_helper, "second": _trace_helper}
    callback = _native_source(FunctionType(_shared_helpers.__code__, scope))
    assert _mx_trace_callback(callback)(1) == 6


def test_trace_preserves_closure_and_defaults():
    offset = 4

    @_native_source
    def callback(value, bias=2, *, scale=3):
        return (value + offset + bias) * scale

    traced = _mx_trace_callback(callback)
    assert traced(1) == 21
    assert traced(1, 5, scale=2) == 20


def _default_owner(value, owner=None):
    return value


def _recursive_source(value):
    return helper(value) + recursive(value)  # noqa: F821


@pytest.mark.parametrize("raises", [False, True], ids=["success", "recursive-error"])
def test_trace_releases_memo_without_gc(trace_without_gc, raises):
    def invoke():
        tensor = torch.empty(32)
        reference = weakref.ref(tensor)
        scope = {"__builtins__": builtins}
        helper = _native_source(FunctionType(_default_owner.__code__, scope, argdefs=(tensor,)))
        if raises:
            callback = _native_source(FunctionType(_recursive_source.__code__, scope))
            scope.update(helper=helper, recursive=callback)
            try:
                with pytest.raises(NotImplementedError, match="recursive callbacks"):
                    _mx_trace_callback(callback)
            finally:
                # Remove the original callback's explicit recursion cycle.
                scope.clear()
        else:
            assert _mx_trace_callback(helper)(7) == 7
        _mx_trace_callback.cache_clear()
        return reference

    reference = invoke()
    assert reference() is None


@pytest.mark.parametrize("alias", [False, True], ids=["direct", "alias"])
def test_trace_rejects_dynamic_global_namespaces(alias):
    def direct():
        return globals().get("_TRACE_OFFSET", 0)

    def indirect():
        return namespace().get("_TRACE_OFFSET", 0)  # noqa: F821

    template = indirect if alias else direct
    scope = {"__builtins__": builtins, "namespace": globals}
    callback = _native_source(FunctionType(template.__code__, scope))
    with pytest.raises(NotImplementedError, match="dynamic namespace"):
        _mx_trace_callback(callback)


def _causal_predicate(b, h, q, k, info, aux, scalars):
    return q >= k


@pytest.mark.npu
@pytest.mark.usefixtures("requires_mxfp8")
def test_public_mxfp8_does_not_retain_unused_global_tensor(device):
    from flash_attn_npu_4.catlass_dsl import flash_attn_func

    from .mxfp8_reference import check_quantized_lse, make_case, reference, to_device
    from .test_utils import check

    case = make_case(q_lengths=(128,), k_lengths=(128,), q_heads=1, kv_heads=1)
    expected, expected_lse = reference(case, causal=True)
    data, options = to_device(case, device)
    tensor = torch.empty(2 << 20, device=device)
    owner = weakref.ref(tensor)
    scope = {"__builtins__": builtins, "__name__": __name__, "unused": tensor}
    callback = tla.jit(FunctionType(_causal_predicate.__code__, scope))
    _mx_trace_callback.cache_clear()
    try:
        with torch.no_grad():
            out, lse = flash_attn_func(
                *data, scales=options["scales"], mask_mod=callback, return_lse=True
            )
        torch.npu.synchronize(device)
        del scope["unused"], tensor
        gc.collect()
        assert owner() is None
        check(out, expected)
        check_quantized_lse(lse.cpu(), expected_lse)
    finally:
        _mx_trace_callback.cache_clear()
