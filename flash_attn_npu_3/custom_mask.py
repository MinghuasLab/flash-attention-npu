# Copyright (c) 2026, Minghua Shen.

import inspect
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch


_FA3_CUSTOM_MASK = ContextVar("fa3_custom_mask", default=None)


def _ignore_mask_args(func):
    """Ignore mask arguments during shape inference and preserve the native signature."""
    count = len(inspect.getfullargspec(func).args)

    @wraps(func)
    def wrapper(
        *args, attn_mask=None, attn_mask_packed_keep=None, use_mask_context=False, **kwargs
    ):
        return func(*args[:count], **kwargs)

    return wrapper


def _get_custom_masks():
    # Defer the context lookup so each compiled call sees its current mask.
    if torch.compiler.is_compiling():
        return None, None, True
    attn_mask, attn_mask_packed_keep = _read_mask_context()
    return attn_mask, attn_mask_packed_keep, False


def _read_mask_context():
    mask = _FA3_CUSTOM_MASK.get()
    if mask is None:
        return None, None
    if not isinstance(mask, torch.Tensor):
        raise TypeError("fa3_custom_mask expects a torch.Tensor")
    if mask.dtype == torch.int8:
        return mask, None
    if mask.dtype == torch.uint8:
        return None, mask
    raise TypeError("fa3_custom_mask expects an int8 blocked mask or uint8 packed keep-bits")


@contextmanager
def fa3_custom_mask(mask):
    """This interface is deprecated and no longer maintained.

    Use an int8 blocked mask or uint8 packed keep bits for FA3 inference.

    Each row must cover the live KV length, including on graph replay. Eager
    calls reject short masks. A replay with insufficient coverage returns NaN
    for the call's output and LSE. Update lengths within the captured bounds.
    Fully blocked rows return mean(V) over live tokens, including with Split-KV.

    For a non-paged KV cache, omit ``scheduler_metadata`` when calling
    ``flash_attn_with_kvcache`` with a custom mask.
    """
    token = _FA3_CUSTOM_MASK.set(mask)
    try:
        yield
    finally:
        _FA3_CUSTOM_MASK.reset(token)
