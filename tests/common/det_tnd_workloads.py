# Copyright (c) 2026, Minghua Shen.
"""Issue #532: public deterministic TND backward with large batches and MLA heads."""

import pytest
import torch

from tests.common.attention_ref import ref_flash_attention
from tests.common.test_utils import make_cu_seqlens, make_golden_attention_mask


# Both 512-sequence workloads pack 131475 KV tokens. Preserve the original
# short sequences and their positions because they change tile ownership.
# fmt: off
ENCODER_SHORT = {
    5: 149, 19: 117, 23: 136, 27: 137, 31: 126, 38: 271, 39: 173, 41: 8, 47: 63, 55: 75,
    64: 179, 66: 186, 68: 262, 70: 129, 71: 152, 90: 196, 94: 108, 102: 166, 109: 224, 121: 71,
    126: 274, 131: 142, 139: 173, 148: 80, 150: 161, 151: 267, 157: 178, 163: 131, 164: 102,
    180: 255, 194: 106, 198: 20, 200: 67, 206: 235, 213: 226, 215: 184, 217: 22, 222: 149,
    225: 67, 233: 73, 235: 264, 253: 220, 276: 31, 284: 38, 287: 84, 288: 91, 290: 17,
    302: 274, 306: 230, 310: 130, 321: 140, 325: 42, 330: 67, 350: 22, 365: 35, 367: 74, 375: 224,
    384: 31, 391: 109, 413: 101, 422: 27, 441: 195, 445: 251, 456: 179, 463: 188, 485: 122,
    493: 265, 497: 116, 503: 60, 504: 185, 509: 107,
}
CROSS_SHORT = {
    10: 195, 15: 224, 19: 120, 29: 142, 30: 167, 38: 270, 55: 271, 86: 247, 98: 111, 99: 244,
    104: 53, 105: 156, 109: 27, 115: 137, 116: 153, 119: 217, 121: 142, 125: 40, 128: 87,
    129: 171, 131: 90, 133: 150, 139: 176, 149: 88, 150: 170, 171: 228, 178: 38, 185: 126,
    188: 171, 192: 194, 219: 107, 230: 236, 240: 2, 247: 67, 257: 165, 261: 139, 268: 275,
    274: 273, 278: 229, 279: 35, 285: 159, 296: 231, 299: 79, 305: 251, 306: 273, 313: 164,
    316: 220, 323: 89, 328: 172, 329: 161, 330: 31, 333: 32, 336: 230, 353: 269, 366: 140,
    380: 264, 392: 243, 399: 64, 403: 22, 410: 172, 417: 91, 420: 27, 423: 57, 431: 178, 444: 210,
    454: 245, 459: 186, 467: 172, 469: 48, 474: 39, 478: 269, 479: 271, 485: 73, 486: 4,
    489: 258, 495: 135, 500: 5, 505: 24,
}
# fmt: on
ENCODER = tuple(ENCODER_SHORT.get(i, 276) for i in range(512))
CROSS_KV = tuple(CROSS_SHORT.get(i, 276) for i in range(512))
SHORT = (3,) * 512

FEATURE_CASES = pytest.mark.parametrize(
    "q_lengths,kv_lengths,hq,hkv,dqk,dv,dtype,scale,causal",
    [
        pytest.param(ENCODER, ENCODER, 8, 8, 128, 128, torch.bfloat16, 1.0, False, id="t5_encoder"),
        pytest.param(SHORT, SHORT, 16, 16, 128, 128, torch.bfloat16, 1.0, True, id="t5_decoder"),
        pytest.param(SHORT, CROSS_KV, 16, 16, 128, 128, torch.bfloat16, 1.0, False, id="t5_cross"),
        pytest.param(
            (256,),
            (256,),
            16,
            8,
            192,
            128,
            torch.bfloat16,
            128**-0.5,
            True,
            id="ops_fwd_MLA_02_adapted",
        ),
        pytest.param(
            (256,) * 4,
            (256,) * 4,
            16,
            8,
            192,
            128,
            torch.float16,
            192**-0.5,
            True,
            id="ops_fwd_MLA_03_adapted",
        ),
        pytest.param(
            (128, 128, 256),
            (128, 128, 256),
            8,
            4,
            192,
            128,
            torch.bfloat16,
            128**-0.5,
            True,
            id="ops_fwd_TND_01_adapted",
        ),
    ],
)


def check_gradients(
    flash_attn_varlen_func, q_lengths, kv_lengths, hq, hkv, dqk, dv, dtype, scale, causal
):
    def tensor(lengths, heads, width):
        return torch.empty(sum(lengths), heads, width, dtype=dtype).normal_(0, 0.5)

    q, k, v = tensor(q_lengths, hq, dqk), tensor(kv_lengths, hkv, dqk), tensor(kv_lengths, hkv, dv)
    dout = tensor(q_lengths, hq, dv)
    inputs = [x.npu().requires_grad_() for x in (q, k, v)]
    out = flash_attn_varlen_func(
        *inputs,
        cu_seqlens_q=make_cu_seqlens(q_lengths).npu(),
        cu_seqlens_k=make_cu_seqlens(kv_lengths).npu(),
        max_seqlen_q=max(q_lengths),
        max_seqlen_k=max(kv_lengths),
        softmax_scale=scale,
        causal=causal,
        deterministic=True,
    )
    if isinstance(out, tuple):
        out = out[0]
    upstream = dout.npu()
    first = torch.autograd.grad(out, inputs, upstream, retain_graph=True)
    for repeat in range(100):
        grads = torch.autograd.grad(out, inputs, upstream, retain_graph=repeat < 99)
        for name, grad, expected in zip(("dQ", "dK", "dV"), grads, first):
            assert torch.equal(grad.view(torch.int16), expected.view(torch.int16)), (
                name,
                repeat + 1,
            )

    # Compute the CPU FP64 reference one sequence at a time to bound peak memory.
    actual = [
        g.cpu().split(lengths) for g, lengths in zip(first, (q_lengths, kv_lengths, kv_lengths))
    ]
    error_sq = torch.zeros(3, dtype=torch.float64)
    ref_sq = torch.zeros_like(error_sq)
    for qi, ki, vi, di, grads in zip(
        q.split(q_lengths),
        k.split(kv_lengths),
        v.split(kv_lengths),
        dout.split(q_lengths),
        zip(*actual),
    ):
        xs = [x.unsqueeze(0).double().requires_grad_() for x in (qi, ki, vi)]
        mask, _, _ = make_golden_attention_mask(len(qi), len(ki), causal, -1, -1)
        ref, _ = ref_flash_attention(*xs, scale, mask, torch.float64, upcast=False)
        expected = torch.autograd.grad(ref, xs, di.unsqueeze(0).double())
        for i, (grad, target) in enumerate(zip(grads, expected)):
            error_sq[i] += (grad.double() - target.squeeze(0)).square().sum()
            ref_sq[i] += target.square().sum()
    for name, error, reference in zip(("dQ", "dK", "dV"), error_sq.sqrt(), ref_sq.sqrt()):
        assert error <= 0.01 * reference, (
            f"{name}: error norm {error} vs reference norm {reference}"
        )
