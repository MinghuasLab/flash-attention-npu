# Copyright (c) 2026, Minghua Shen.

"""Recover dropout bits without discarding kept probabilities that underflow to +0."""

from contextlib import contextmanager
import torch


def decode_signed_mask(returned):
    return ~torch.signbit(returned)


@contextmanager
def capture_forward_rng(api):
    # Observe the existing call's returned RNG metadata; preserve its arguments,
    # tensors, public API, and result. ATK executes one NPU call at a time.
    import flash_attn_npu.flash_attn_npu_interface as interface

    name = (
        "_wrapped_flash_attn_varlen_forward" if api == "varlen" else "_wrapped_flash_attn_forward"
    )
    original = getattr(interface, name)
    states = []

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        states.append(result[3].detach().cpu().clone())
        return result

    setattr(interface, name, observe)
    try:
        yield states
    finally:
        setattr(interface, name, original)


def regenerate_mask(spec, seed, offset):
    import torch_npu

    b, h, q, k = spec["batch"], spec["heads"], spec["max_q"], spec["max_k"]
    width = (k + 7) // 8 * 8
    count = b * h * q * width
    if count == 0:
        return torch.empty((b, h, q, k), dtype=torch.bool)
    state = torch.npu.get_rng_state()
    try:
        packed = torch_npu._npu_dropout_gen_mask(
            torch.empty(0, dtype=torch.float32, device="npu"),
            [count],
            spec["dropout_p"],
            int(seed),
            int(offset),
            parallel=False,
            sync=False,
        ).cpu()
    finally:
        torch.npu.set_rng_state(state)
    bits = ((packed.flatten()[:, None] >> torch.arange(8, dtype=torch.uint8)[None]) & 1).bool()
    return bits.flatten()[:count].reshape(b, h, q, width)[..., :k].contiguous()
