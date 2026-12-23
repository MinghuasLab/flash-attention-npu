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
    # Non-paged TND uses a per-sequence byte stride. A uniform prefix
    # naturally reduces to the ordinary dense layout.
    compact = spec["api"].startswith("varlen") and not spec.get("paged")
    rows = list(zip(spec["q_lengths"], spec["k_lengths"])) if compact else [(q, k)] * b
    count = sum(h * nq * ((nk + 7) // 8 * 8) for nq, nk in rows)
    if count == 0:
        return torch.zeros((b, h, q, k), dtype=torch.bool)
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
    flat = bits.flatten()
    if not compact:
        return flat[:count].reshape(b, h, q, width)[..., :k].contiguous()
    keep = torch.zeros((b, h, q, k), dtype=torch.bool)
    cursor = 0
    for i, (nq, nk) in enumerate(rows):
        stride = (nk + 7) // 8 * 8
        end = cursor + h * nq * stride
        keep[i, :, :nq, :nk] = flat[cursor:end].reshape(h, nq, stride)[..., :nk]
        cursor = end
    return keep


def validate_signed_mask(spec, expected, returned):
    """Check sign bits on live tokens only. A kept +0 is meaningful."""
    keep = decode_signed_mask(returned.detach().cpu())
    left, right = spec["window"]
    if spec["causal"]:
        right = 0
    for b, (nq, nk) in enumerate(zip(spec["q_lengths"], spec["k_lengths"])):
        center = torch.arange(nq)[:, None] + nk - nq
        cols = torch.arange(nk)[None, :]
        live = torch.ones((nq, nk), dtype=torch.bool)
        if left >= 0:
            live &= cols >= center - left
        if right >= 0:
            live &= cols <= center + right
        wrong = (keep[b, :, :nq, :nk] != expected[b, :, :nq, :nk]) & live
        if wrong.any():
            raise ValueError(
                f"Dropout mask disagrees with the forward RNG in batch {b} at {int(wrong.sum())} positions"
            )
