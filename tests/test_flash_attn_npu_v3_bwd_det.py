# Copyright (c) 2026, Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
# Modified by Minghua Shen, 2026.
"""
FlashAttention v3 (Ascend950) 确定性反向测试。

基础矩阵直接调用 _flash_attn_backward，TND 工作负载另行覆盖公开 autograd 接口：
- out / softmax_lse 由 torch 小算子参考前向（CPU fp32）算出再搬上 NPU；
- 直接调用 _flash_attn_backward(deterministic=det) 跑反向。

覆盖矩阵（每个 case 都跑 det=True / det=False 两遍）：
- layout: BSND、TND(varlen)
- 头型: MHA、GQA、MQA
- 因果: causal（右下对齐，支持 sq != sk）、non-causal
- 规模: small(<=512)、mid(1k~2k)、large(4k)、pack（多序列）、非对齐尾块

SWA 与普通用例共用 BSND_CASES / VARLEN_CASES 和现有测试入口。
window_size_left / window_size_right 同时传给参考前向、反向算子和标杆；
(-1, -1) 表示无限窗口，causal 为右下对齐。全掩码行使用 out=0、lse=+inf。

检查项（任一失败即断言失败）：
- golden: dq/dk/dv 与 fa_small_op_golden 对比（rtol=atol=1e-2）；
- det=True: 重复 REPEAT 次逐位一致 (torch.equal)；
- det=False: 首跑与第二次运行的 max|diff| 仅打印（非确定性允许，不做断言）；
- det vs nondet: 两种模式的梯度互相接近（同一容差）。

矩阵仅适用于 Ascend950；其他设备（如 Ascend910）整文件 skip。

用法（仓库根目录）:
  python -m pytest tests/test_flash_attn_npu_v3_bwd_det.py -v
  python -m pytest tests/test_flash_attn_npu_v3_bwd_det.py -k bsnd        # 只跑 BSND
  python -m pytest tests/test_flash_attn_npu_v3_bwd_det.py -k tnd         # 只跑 TND
  python -m pytest tests/test_flash_attn_npu_v3_bwd_det.py -k small       # 只跑小规模
  python -m pytest tests/test_flash_attn_npu_v3_bwd_det.py \
      -k "not large and not long and not eq and not pack8"                # 跳过大规模
"""

import os

from functools import partial
from itertools import accumulate

import pytest
import torch
import torch_npu

# 950 后端扩展在分机编译 (FLASH_ATTN_BUILD_NPU=910) 的 910 机器上不存在,
# 模块级 import 会在 collection 阶段报错, 故 import 前整文件跳过 (同 v2 模式)。
if "Ascend950" not in (torch_npu.npu.get_device_name() if torch_npu.npu.device_count() > 0 else ""):
    pytest.skip("flash_attn_npu_3 950 backward tests require Ascend950", allow_module_level=True)

from flash_attn_npu_3 import flash_attn_varlen_func
from flash_attn_npu_3.flash_attn_npu_interface_950 import _flash_attn_backward
from tests.common.attention_ref import ref_flash_attention
from tests.common.test_utils import make_cu_seqlens, make_golden_attention_mask
import tests.fa_small_op_golden as fa_small_op_golden
from tests.common.golden_cache import get_or_compute_golden, register_retry, retry_cached_value
from tests.fa_small_op_golden import (
    golden_bsnd_bwd_from_fwd,
    golden_tnd_bwd_from_fwd,
    make_window_atten_mask,
)

INPUT_LIMIT = 2.0
DTYPE = torch.bfloat16
DEVICE = "npu"
RTOL_GOLDEN = 1e-2
ATOL_GOLDEN = 1e-2
DROPOUT_P = 0.0
SOFTCAP = 0.0
GTYPE = torch.float64
REPEAT = 20  # det 模式逐位一致的重复次数

# (name, bsz, seqlen_q, seqlen_k, nheads_q, nheads_kv, headdim, causal, large, window_size_left, window_size_right)
BSND_CASES = [
    # ---- small ----
    ("bsnd_small_mha_causal", 1, 128, 128, 2, 2, 128, True, False, -1, -1),
    ("bsnd_small_mha_nc", 1, 128, 128, 2, 2, 128, False, False, -1, -1),
    ("bsnd_small_gqa_tail_causal", 2, 200, 300, 4, 2, 64, True, False, -1, -1),
    ("bsnd_small_mqa_tail_nc", 2, 300, 500, 4, 1, 64, False, False, -1, -1),
    ("bsnd_tiny_unaligned_causal", 2, 33, 77, 4, 4, 64, True, False, -1, -1),
    ("bsnd_mha_causal_same_tiles_unequal", 2, 173, 256, 2, 2, 128, True, False, -1, -1),
    # ---- mid ----
    ("bsnd_mid_mha_square_causal", 1, 1024, 1024, 8, 8, 128, True, False, -1, -1),
    ("bsnd_mid_mha_square_nc", 1, 1024, 1024, 8, 8, 128, False, False, -1, -1),
    ("bsnd_mid_mha_rect_causal", 2, 333, 777, 4, 4, 64, True, False, -1, -1),
    ("bsnd_mid_mha_rect_nc", 2, 777, 333, 4, 4, 64, False, False, -1, -1),
    ("bsnd_mid_gqa_square_causal", 1, 1024, 1024, 8, 2, 128, True, False, -1, -1),
    ("bsnd_mid_gqa_square_nc", 1, 1024, 1024, 8, 2, 128, False, False, -1, -1),
    ("bsnd_mid_mqa_causal", 2, 300, 500, 4, 1, 64, True, False, -1, -1),
    ("bsnd_mid_mqa_nc", 2, 300, 500, 4, 1, 64, False, False, -1, -1),
    ("bsnd_mid_gqa_rect_causal", 2, 500, 900, 6, 3, 128, True, False, -1, -1),
    ("bsnd_mid_gqa_rect_nc", 2, 500, 900, 6, 3, 128, False, False, -1, -1),
    ("bsnd_mid_mha_hd64_nc", 2, 777, 333, 6, 3, 64, False, False, -1, -1),
    # ---- long / large ----
    ("bsnd_long_mha_causal", 1, 2048, 2048, 8, 8, 128, True, True, -1, -1),
    ("bsnd_long_mha_nc", 1, 2048, 2048, 8, 8, 128, False, True, -1, -1),
    ("bsnd_long_gqa_causal", 1, 2048, 2048, 8, 2, 128, True, True, -1, -1),
    ("bsnd_large_mha_causal", 1, 4096, 4096, 4, 4, 128, True, True, -1, -1),
    ("bsnd_large_mha_nc", 1, 4096, 4096, 4, 4, 128, False, True, -1, -1),
    # SWA: same entry point and golden as the ordinary rows.
    ("bsnd_swa_zero", 1, 257, 257, 2, 2, 64, False, False, 0, 0),
    ("bsnd_swa_edges", 1, 193, 321, 4, 2, 64, False, False, 65, 129),
    ("bsnd_swa_causal_skipped_kv", 1, 129, 513, 2, 2, 64, True, False, 63, 129),
    ("bsnd_swa_v2_right", 2, 129, 513, 4, 2, 64, False, False, 0, 256),
    ("bsnd_swa_v2_bidir", 1, 113, 211, 4, 1, 128, False, False, 64, 128),
    ("bsnd_swa_v2_left", 1, 513, 1025, 2, 2, 64, False, False, 512, 0),
    ("bsnd_swa_v2_asymmetric", 1, 257, 1025, 4, 2, 64, False, False, 542, 647),
    ("bsnd_swa_v2_wide", 1, 513, 1537, 4, 1, 128, False, False, 826, 973),
    ("bsnd_swa_left_unbounded", 1, 257, 129, 4, 2, 64, False, False, -1, 1),
    ("bsnd_swa_right_unbounded", 1, 129, 513, 2, 2, 64, False, False, 64, -1),
    ("bsnd_swa_negative_right", 1, 129, 513, 4, 2, 64, False, False, 508, -256),
    ("bsnd_swa_overlong_right", 1, 129, 257, 4, 2, 64, False, False, 64, 864),
    ("bsnd_swa_causal_boundary", 1, 129, 513, 4, 2, 64, True, False, 127, 256),
    ("bsnd_swa_mqa", 1, 131, 259, 4, 1, 128, False, False, 17, 33),
]

# (name, cu_seqlens_q, cu_seqlens_k, nheads_q, nheads_kv, headdim, causal, large, window_size_left, window_size_right)
VARLEN_CASES = [
    # ---- small / ragged ----
    ("tnd_small_mha_causal", [0, 256, 640], [0, 256, 640], 4, 4, 128, True, False, -1, -1),
    ("tnd_small_mha_nc", [0, 256, 640], [0, 256, 640], 4, 4, 128, False, False, -1, -1),
    ("tnd_ragged_mqa_causal", [0, 100, 900], [0, 300, 1600], 4, 1, 64, True, False, -1, -1),
    ("tnd_ragged_mqa_nc", [0, 100, 900], [0, 300, 700], 4, 1, 64, False, False, -1, -1),
    ("tnd_ragged_mha_nc", [0, 100, 900], [0, 300, 700], 4, 4, 64, False, False, -1, -1),
    ("tnd_ragged_gqa_causal", [0, 512, 1536], [0, 768, 2048], 4, 2, 128, True, False, -1, -1),
    ("tnd_ragged_gqa_nc", [0, 512, 1536], [0, 768, 2048], 4, 2, 128, False, False, -1, -1),
    # ---- equal-length (left-up causal schedule) ----
    ("tnd_eq_mha_causal", [0, 2048, 4096], [0, 2048, 4096], 8, 8, 128, True, True, -1, -1),
    ("tnd_eq_mha_nc", [0, 2048, 4096], [0, 2048, 4096], 8, 8, 128, False, True, -1, -1),
    ("tnd_eq_gqa_causal", [0, 1024, 2048], [0, 1024, 2048], 8, 2, 128, True, True, -1, -1),
    ("tnd_eq_gqa_nc", [0, 1024, 2048], [0, 1024, 2048], 8, 2, 128, False, True, -1, -1),
    # ---- pack (multi-sequence) ----
    (
        "tnd_pack8_mha_causal",
        [0, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096],
        [0, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096],
        8,
        8,
        128,
        True,
        True,
        -1,
        -1,
    ),
    (
        "tnd_pack8_mha_nc",
        [0, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096],
        [0, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096],
        8,
        8,
        128,
        False,
        True,
        -1,
        -1,
    ),
    # ---- large single ----
    (
        "tnd_large4_mha_causal",
        [0, 2048, 4096, 6144, 8192],
        [0, 2048, 4096, 6144, 8192],
        4,
        4,
        128,
        True,
        True,
        -1,
        -1,
    ),
    ("tnd_large_mha_nc", [0, 4096], [0, 4096], 4, 4, 128, False, True, -1, -1),
    (
        "tnd_large4_gqa_causal",
        [0, 1024, 2048, 3072, 4096],
        [0, 1024, 2048, 3072, 4096],
        8,
        2,
        128,
        True,
        True,
        -1,
        -1,
    ),
    (
        "tnd_large4_mqa_causal",
        [0, 2048, 4096, 6144, 8192],
        [0, 2048, 4096, 6144, 8192],
        4,
        1,
        64,
        True,
        True,
        -1,
        -1,
    ),
    # SWA: same entry point and golden as the ordinary rows.
    ("tnd_swa_zero", [0, 257, 386], [0, 257, 386], 2, 2, 64, False, False, 0, 0),
    ("tnd_swa_edges", [0, 193, 324], [0, 321, 580], 4, 2, 64, False, False, 65, 129),
    ("tnd_swa_causal_skipped_kv", [0, 129, 194], [0, 513, 772], 2, 2, 64, True, False, 63, 129),
    ("tnd_swa_v2_right", [0, 129, 194], [0, 513, 770], 4, 2, 64, False, False, 0, 256),
    ("tnd_swa_v2_bidir", [0, 113, 178], [0, 211, 340], 4, 1, 128, False, False, 64, 128),
    ("tnd_swa_v2_left", [0, 513, 642], [0, 1025, 1282], 2, 2, 64, False, False, 512, 0),
    ("tnd_swa_v2_asymmetric", [0, 257, 388], [0, 1025, 1538], 4, 2, 64, False, False, 542, 647),
    ("tnd_swa_v2_wide", [0, 513, 770], [0, 1537, 2562], 4, 1, 128, False, False, 826, 973),
    ("tnd_swa_left_unbounded", [0, 257, 388], [0, 129, 388], 4, 2, 64, False, False, -1, 1),
    ("tnd_swa_right_unbounded", [0, 129, 386], [0, 513, 770], 2, 2, 64, False, False, 64, -1),
    ("tnd_swa_negative_right", [0, 129, 194], [0, 513, 770], 4, 2, 64, False, False, 508, -256),
    ("tnd_swa_overlong_right", [0, 129, 194], [0, 257, 386], 4, 2, 64, False, False, 64, 864),
    ("tnd_swa_causal_boundary", [0, 129, 194], [0, 513, 770], 4, 2, 64, True, False, 127, 256),
    ("tnd_swa_mqa", [0, 131, 196], [0, 259, 388], 4, 1, 128, False, False, 17, 33),
]


def _is_ascend950():
    name = torch_npu.npu.get_device_name() if torch_npu.npu.device_count() > 0 else ""
    return "Ascend950" in name


def rand_inputs(shape, seed):
    g = torch.Generator().manual_seed(seed)
    return (INPUT_LIMIT * (torch.rand(shape, generator=g) - 0.5)).to(DTYPE).to(DEVICE)


def torch_ref_fwd_bsnd(q, k, v, scale, causal, window_size_left, window_size_right):
    """torch 小算子参考前向（CPU fp32）。q:(B,Sq,Hq,D) k/v:(B,Sk,Hkv,D)。

    返回 out:(B,Sq,Hq,D) 同 q dtype, lse:(B,Hq,Sq) fp32（自然对数）。
    """
    qb = q.detach().cpu().permute(0, 2, 1, 3).float()
    kb = k.detach().cpu().permute(0, 2, 1, 3).float()
    vb = v.detach().cpu().permute(0, 2, 1, 3).float()
    hq, hkv = qb.shape[1], kb.shape[1]
    if hq != hkv:
        g = hq // hkv
        kb = kb.repeat_interleave(g, dim=1)
        vb = vb.repeat_interleave(g, dim=1)
    sq, sk = qb.shape[2], kb.shape[2]
    s = torch.matmul(qb, kb.transpose(-1, -2)) * scale
    mask = make_window_atten_mask(sq, sk, causal, window_size_left, window_size_right)
    if mask.dim() > 0:
        s = s.masked_fill(mask.bool(), float("-inf"))
    lse = torch.logsumexp(s, dim=-1)  # (B,Hq,Sq) fp32
    p = torch.softmax(s, dim=-1)
    o = torch.matmul(p, vb)  # (B,Hq,Sq,D)
    out = o.permute(0, 2, 1, 3).to(q.dtype)
    if mask.dim() > 0:
        fully_masked = mask.bool().all(dim=-1)
        out[:, fully_masked] = 0
        lse[:, :, fully_masked] = torch.inf
    return out.to(q.device), lse.to(q.device)


def torch_ref_fwd_tnd(q, k, v, cu_q, cu_k, scale, causal, window_size_left, window_size_right):
    """varlen 参考前向：逐 batch 切片复用 BSND 逻辑。

    返回 out:(total_q,Hq,D), lse:(Hq,total_q) fp32。
    """
    outs, lses = [], []
    for i in range(len(cu_q) - 1):
        qi = q[cu_q[i] : cu_q[i + 1]].unsqueeze(0)
        ki = k[cu_k[i] : cu_k[i + 1]].unsqueeze(0)
        vi = v[cu_k[i] : cu_k[i + 1]].unsqueeze(0)
        oi, li = torch_ref_fwd_bsnd(qi, ki, vi, scale, causal, window_size_left, window_size_right)
        outs.append(oi.squeeze(0))
        lses.append(li.squeeze(0))
    return torch.cat(outs, dim=0), torch.cat(lses, dim=1)


def run_bwd_bsnd(q, k, v, dout, out, lse, scale, causal, det, window_size_left, window_size_right):
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    _flash_attn_backward(
        dout,
        q,
        k,
        v,
        out,
        lse,
        None,
        None,
        None,
        None,
        None,
        None,
        dq,
        dk,
        dv,
        scale,
        causal,
        window_size_left,
        window_size_right,
        SOFTCAP,
        det,
        0,
    )
    torch.npu.synchronize()
    return dq, dk, dv


def run_bwd_varlen(
    q,
    k,
    v,
    dout,
    out,
    lse,
    cu_q_t,
    cu_k_t,
    max_sq,
    max_sk,
    scale,
    causal,
    det,
    window_size_left,
    window_size_right,
):
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    _flash_attn_backward(
        dout,
        q,
        k,
        v,
        out,
        lse,
        cu_q_t,
        cu_k_t,
        None,
        None,
        max_sq,
        max_sk,
        dq,
        dk,
        dv,
        scale,
        causal,
        window_size_left,
        window_size_right,
        SOFTCAP,
        det,
        0,
    )
    torch.npu.synchronize()
    return dq, dk, dv


def max_diff(a, b):
    return (a.float() - b.float()).abs().max().item()


def _cached_small_op_bwd(*, kind, inputs, metadata, compute_fn):
    """Cache fa_small_op_golden dq/dk/dv under CI GOLDEN_CACHE_MODE."""
    nodeid = os.environ.get("GOLDEN_CACHE_NODEID", f"v3-bwd-det-{kind}")
    api_name = os.environ.get("GOLDEN_CACHE_API_NAME", "_flash_attn_backward")

    def compute():
        dq, dk, dv = compute_fn()
        return {
            "dq": dq.detach().cpu(),
            "dk": dk.detach().cpu(),
            "dv": dv.detach().cpu(),
        }

    cache_args = dict(
        nodeid=nodeid,
        api_name=api_name,
        metadata={"version": 3, "kind": kind, **metadata},
        inputs=inputs,
        compute_fn=compute,
        expected_keys=("dq", "dk", "dv"),
        source_files=[fa_small_op_golden.__file__],
    )
    values, status = get_or_compute_golden(**cache_args, return_status=True)
    if status == "hit":
        register_retry(values, lambda: get_or_compute_golden(**cache_args, force_refresh=True))
    return values["dq"], values["dk"], values["dv"]


def _assert_close_vs_golden(name, tag, gname, got, gold):
    try:
        torch.testing.assert_close(
            got.cpu(),
            gold.cpu(),
            rtol=RTOL_GOLDEN,
            atol=ATOL_GOLDEN,
            msg=f"{name} [{tag}] {gname} vs golden",
        )
    except AssertionError:
        if not retry_cached_value(gold):
            raise
        print(f"[golden-cache] mismatch for {name} [{tag}] {gname}; recomputed golden and retrying")
        torch.testing.assert_close(
            got.cpu(),
            gold.cpu(),
            rtol=RTOL_GOLDEN,
            atol=ATOL_GOLDEN,
            msg=f"{name} [{tag}] {gname} vs golden (after refresh)",
        )


def _check_case(name, run_bwd, golden_fn):
    """golden 对齐 + det 逐位一致 + det/nd 互一致；不满足即断言失败。

    run_bwd(det) -> (dq,dk,dv); golden_fn() -> (dq,dk,dv)。
    """
    golden = golden_fn()
    grads = {"det": run_bwd(True), "nd": run_bwd(False)}

    for tag, grad in grads.items():
        for gname, got, gold in zip(("dq", "dk", "dv"), grad, golden):
            _assert_close_vs_golden(name, tag, gname, got, gold)

    for it in range(REPEAT):
        cur = run_bwd(True)
        for gname, a, b in zip(("dq", "dk", "dv"), cur, grads["det"]):
            assert torch.equal(a, b), (
                f"{name} [det] iter {it + 1}/{REPEAT}: {gname} 不一致, "
                f"max|diff|={max_diff(a, b):.6e}"
            )

    nd_again = run_bwd(False)
    d = max(max_diff(a, b) for a, b in zip(nd_again, grads["nd"]))
    print(f"[INFO] {name} [nd] 两次运行 max|diff|={d:.6e}")

    for gname, a, b in zip(("dq", "dk", "dv"), grads["det"], grads["nd"]):
        torch.testing.assert_close(
            a.cpu(),
            b.cpu(),
            rtol=RTOL_GOLDEN,
            atol=ATOL_GOLDEN,
            msg=f"{name}: det vs nondet {gname}",
        )

    print(f"[PASS] {name}: golden 一致 + {REPEAT} 次 det 逐位一致 + det/nondet 互相一致")


@pytest.mark.golden_api("_flash_attn_backward")
@pytest.mark.parametrize(
    "name, bsz, sq, sk, hq, hkv, hd, causal, large, window_size_left, window_size_right",
    BSND_CASES,
    ids=[c[0] for c in BSND_CASES],
)
@pytest.mark.skipif(not _is_ascend950(), reason="Ascend950 only")
def test_fa_bwd_det_bsnd(
    name, bsz, sq, sk, hq, hkv, hd, causal, large, window_size_left, window_size_right
):
    scale = hd ** (-0.5)
    q = rand_inputs((bsz, sq, hq, hd), 42)
    k = rand_inputs((bsz, sk, hkv, hd), 43)
    v = rand_inputs((bsz, sk, hkv, hd), 44)
    dout = rand_inputs((bsz, sq, hq, hd), 45)
    out, lse = torch_ref_fwd_bsnd(q, k, v, scale, causal, window_size_left, window_size_right)

    def run_bwd(det):
        return run_bwd_bsnd(
            q,
            k,
            v,
            dout,
            out,
            lse,
            scale,
            causal,
            det,
            window_size_left,
            window_size_right,
        )

    def golden_fn():
        return _cached_small_op_bwd(
            kind="bsnd-bwd-det",
            inputs={"q": q, "k": k, "v": v, "dout": dout, "lse": lse},
            metadata={
                "hq": hq,
                "hkv": hkv,
                "hd": hd,
                "causal": causal,
                "scale": scale,
                "softcap": SOFTCAP,
                "dropout_p": DROPOUT_P,
                "window_size_left": window_size_left,
                "window_size_right": window_size_right,
                "gtype": str(GTYPE),
            },
            compute_fn=lambda: golden_bsnd_bwd_from_fwd(
                q,
                k,
                v,
                dout,
                out,
                lse,
                hq,
                hkv,
                scale,
                SOFTCAP,
                DROPOUT_P,
                causal,
                window_size_left,
                window_size_right,
                gtype=GTYPE,
            ),
        )

    _check_case(name, run_bwd, golden_fn)


@pytest.mark.golden_api("_flash_attn_backward")
@pytest.mark.parametrize(
    "name, cu_q, cu_k, hq, hkv, hd, causal, large, window_size_left, window_size_right",
    VARLEN_CASES,
    ids=[c[0] for c in VARLEN_CASES],
)
@pytest.mark.skipif(not _is_ascend950(), reason="Ascend950 only")
def test_fa_bwd_det_varlen(
    name, cu_q, cu_k, hq, hkv, hd, causal, large, window_size_left, window_size_right
):
    scale = hd ** (-0.5)
    total_q, total_k = cu_q[-1], cu_k[-1]
    q = rand_inputs((total_q, hq, hd), 42)
    k = rand_inputs((total_k, hkv, hd), 43)
    v = rand_inputs((total_k, hkv, hd), 44)
    dout = rand_inputs((total_q, hq, hd), 45)
    cu_q_t = torch.tensor(cu_q, dtype=torch.int32, device=DEVICE)
    cu_k_t = torch.tensor(cu_k, dtype=torch.int32, device=DEVICE)
    max_sq = max(cu_q[i + 1] - cu_q[i] for i in range(len(cu_q) - 1))
    max_sk = max(cu_k[i + 1] - cu_k[i] for i in range(len(cu_k) - 1))
    out, lse = torch_ref_fwd_tnd(
        q, k, v, cu_q, cu_k, scale, causal, window_size_left, window_size_right
    )

    def run_bwd(det):
        return run_bwd_varlen(
            q,
            k,
            v,
            dout,
            out,
            lse,
            cu_q_t,
            cu_k_t,
            max_sq,
            max_sk,
            scale,
            causal,
            det,
            window_size_left,
            window_size_right,
        )

    def golden_fn():
        seqlens_q = [cu_q[i + 1] - cu_q[i] for i in range(len(cu_q) - 1)]
        seqlens_k = [cu_k[i + 1] - cu_k[i] for i in range(len(cu_k) - 1)]
        return _cached_small_op_bwd(
            kind="tnd-bwd-det",
            inputs={
                "q": q,
                "k": k,
                "v": v,
                "dout": dout,
                "lse": lse,
                "seqlens_q": seqlens_q,
                "seqlens_k": seqlens_k,
            },
            metadata={
                "hq": hq,
                "hkv": hkv,
                "hd": hd,
                "causal": causal,
                "scale": scale,
                "softcap": SOFTCAP,
                "dropout_p": DROPOUT_P,
                "window_size_left": window_size_left,
                "window_size_right": window_size_right,
                "gtype": str(GTYPE),
            },
            compute_fn=lambda: golden_tnd_bwd_from_fwd(
                q,
                k,
                v,
                dout,
                out,
                lse,
                hq,
                hkv,
                seqlens_q,
                seqlens_k,
                scale,
                SOFTCAP,
                DROPOUT_P,
                causal,
                window_size_left,
                window_size_right,
                gtype=GTYPE,
            ),
        )

    _check_case(name, run_bwd, golden_fn)


@pytest.mark.golden_api("_flash_attn_backward")
@pytest.mark.parametrize(
    "layout,lengths,hq,hkv,dim,causal,dtype,kv_lengths",
    [
        pytest.param(layout, lengths, hq, hkv, dim, causal, dtype, None, id=f"{layout}-{name}")
        for name, layouts, lengths, hq, hkv, dim, causal, dtype in [
            ("head-dense", ("bsnd", "tnd"), (512,) * 7, 16, 16, 128, False, torch.bfloat16),
            ("head-causal", ("bsnd", "tnd"), (512,) * 7, 16, 16, 128, True, torch.bfloat16),
            ("long-mha-causal", ("bsnd",), (8192,), 2, 2, 128, True, torch.bfloat16),
            ("long-mha-full", ("bsnd",), (8192,), 1, 1, 128, False, torch.bfloat16),
            ("long-gqa-full", ("bsnd",), (8192,), 2, 1, 128, False, torch.bfloat16),
            ("ragged-causal", ("tnd-long",), (8193, 8319), 2, 2, 128, True, torch.bfloat16),
            ("ragged-full", ("tnd-long",), (8319, 8193), 2, 1, 128, False, torch.bfloat16),
            ("gqa-fold", ("bsnd", "tnd"), (256,) * 2, 32, 16, 128, True, torch.bfloat16),
            ("gqa-columns", ("bsnd", "tnd-max-kv"), (1024,) * 7, 2, 1, 128, False, torch.bfloat16),
            ("balanced", ("bsnd",), (256,), 2, 1, 128, True, torch.bfloat16),
            ("balanced", ("tnd",), (1024, 512), 4, 4, 128, False, torch.bfloat16),
            ("ragged", ("tnd",), (1024, 512), 4, 4, 256, True, torch.bfloat16),
            ("padded", ("tnd",), (1024,) * 7, 1, 1, 128, False, torch.bfloat16),
            ("short-pair", ("tnd",), (512,), 32, 8, 128, False, torch.bfloat16),
            ("short-pair-1024", ("tnd",), (1024,), 32, 8, 128, False, torch.bfloat16),
            ("short-pair-causal", ("tnd",), (512,), 32, 8, 128, True, torch.bfloat16),
            ("wide-swizzle", ("bsnd", "tnd"), (4096,), 1, 1, 256, False, torch.bfloat16),
            ("wide-fp16", ("bsnd", "tnd"), (4096,), 1, 1, 256, False, torch.float16),
            ("batch-512", ("tnd",), (2, 3) * 256, 2, 2, 128, True, torch.bfloat16),
            ("three-token-head", ("tnd",), (3,) * 129, 4, 4, 128, True, torch.bfloat16),
            ("ragged-head", ("tnd",), (129, 143) * 65, 2, 2, 128, False, torch.bfloat16),
            ("mla", ("tnd",), (128, 256), 4, 2, (192, 128), True, torch.float16),
            ("mla-batch-129", ("tnd",), (256,) * 129, 4, 2, (192, 128), True, torch.float16),
            ("mla-single-batch", ("tnd",), (256,), 16, 8, (192, 128), True, torch.bfloat16),
            ("mla-columns", ("tnd",), (256,) * 4, 16, 8, (192, 128), True, torch.float16),
            ("small-fp16", ("tnd",), (512,), 4, 4, 128, False, torch.float16),
        ]
        for layout in layouts
    ]
    + [
        pytest.param(
            "tnd", (3,) * 129, 2, 2, 128, False, torch.bfloat16, (129,) * 129, id="tnd-short-cross"
        )
    ],
)
def test_det_column_gradients(layout, lengths, hq, hkv, dim, causal, dtype, kv_lengths):
    gen = torch.Generator().manual_seed(42)
    cu = list(accumulate(lengths, initial=0))
    kv_lengths = lengths if kv_lengths is None else kv_lengths
    cu_k = list(accumulate(kv_lengths, initial=0))
    qk_dim, v_dim = dim if isinstance(dim, tuple) else (dim, dim)
    scale = qk_dim**-0.5

    def inputs(tokens, heads, width):
        return (torch.rand((tokens, heads, width), generator=gen) * 2 - 1).to(dtype)

    q, k = inputs(cu[-1], hq, qk_dim), inputs(cu_k[-1], hkv, qk_dim)
    v, dout = inputs(cu_k[-1], hkv, v_dim), inputs(cu[-1], hq, v_dim)
    out, lse = torch_ref_fwd_tnd(q, k, v, cu, cu_k, scale, causal, -1, -1)
    expected = golden_tnd_bwd_from_fwd(
        q,
        k,
        v,
        dout,
        out,
        lse,
        hq,
        hkv,
        lengths,
        kv_lengths,
        scale,
        0.0,
        0.0,
        causal,
        -1,
        -1,
        gtype=torch.float64,
    )
    tensors = [x.npu() for x in (q, k, v, dout, out)]
    if layout != "bsnd":
        # A conservative KV bound selects the packed GQA column planner.
        max_kv = max(kv_lengths) + (128 if layout == "tnd-max-kv" else 0)
        # Conservative bounds exercise the long TND planner without a 32K-square CPU reference.
        max_q = max(lengths)
        if layout == "tnd-long":
            max_q = max_kv = 32768
        offsets = torch.tensor(cu, dtype=torch.int32, device="npu")
        run = partial(
            run_bwd_varlen,
            *tensors,
            lse.npu(),
            offsets,
            torch.tensor(cu_k, dtype=torch.int32, device="npu"),
            max_q,
            max_kv,
            scale,
            causal,
            True,
            -1,
            -1,
        )
    else:
        batch = len(lengths)
        dense = [x.unflatten(0, (batch, lengths[0])) for x in tensors]
        dense_lse = lse.unflatten(1, (batch, lengths[0])).transpose(0, 1).contiguous().npu()
        run = partial(run_bwd_bsnd, *dense, dense_lse, scale, causal, True, -1, -1)

    baseline = run()
    for name, grad, ref in zip(("dQ", "dK", "dV"), baseline, expected):
        actual = grad.cpu().reshape_as(ref)
        torch.testing.assert_close(actual, ref, rtol=1e-2, atol=1e-2)
        assert (actual.float() - ref.float()).norm() <= 0.01 * ref.float().norm(), name

    for i in range(100):
        for name, grad, first in zip(("dQ", "dK", "dV"), run(), baseline):
            assert torch.equal(grad.view(torch.int16), first.view(torch.int16)), (
                f"{name}, repeat {i + 1}"
            )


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


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.parametrize(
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
        pytest.param(
            SHORT + (3,),
            SHORT + (3,),
            2,
            2,
            128,
            128,
            torch.bfloat16,
            128**-0.5,
            True,
            id="short_mha_b513",
        ),
        pytest.param(
            (3,) * 1025,
            (3,) * 1025,
            2,
            2,
            128,
            128,
            torch.float16,
            128**-0.5,
            True,
            id="short_fp16_b1025",
        ),
        pytest.param(
            (128, 256, 128) * 171,
            (128, 256, 128) * 171,
            4,
            2,
            192,
            128,
            torch.bfloat16,
            128**-0.5,
            True,
            id="ragged_mla_b513",
        ),
        pytest.param(
            (1, 3, 129, 256) * 128 + (383,),
            (257, 5, 257, 384) * 128 + (384,),
            4,
            2,
            192,
            128,
            torch.float16,
            128**-0.5,
            True,
            id="ragged_mla_cross_b513",
        ),
        pytest.param(
            (257, 8, 257, 129) * 128 + (276,),
            (257, 8, 257, 129) * 128 + (276,),
            4,
            4,
            128,
            128,
            torch.bfloat16,
            1.0,
            False,
            id="encoder_b513",
        ),
        pytest.param(
            SHORT + (3,),
            SHORT + (257,),
            2,
            2,
            128,
            128,
            torch.bfloat16,
            128**-0.5,
            False,
            id="short_cross_b513",
        ),
        pytest.param(
            SHORT + (129,),
            SHORT + (129,),
            16,
            16,
            128,
            128,
            torch.bfloat16,
            128**-0.5,
            False,
            id="ragged_mha_b513",
        ),
        pytest.param(
            SHORT + (129,) + SHORT,
            (5,) * 512 + (257,) + (7,) * 511 + (131,),
            4,
            2,
            128,
            128,
            torch.float16,
            128**-0.5,
            True,
            id="ragged_gqa_b1025",
        ),
        # Unequal Q/KV lengths and non-causal GQA exercise grouped prefixes
        # with a partial last group instead of the per-core range schedule.
        pytest.param(
            SHORT + (129,),
            SHORT + (128,),
            16,
            16,
            128,
            128,
            torch.bfloat16,
            128**-0.5,
            False,
            id="grouped_mha_b513",
        ),
        pytest.param(
            SHORT + (129,) + SHORT,
            (5,) * 512 + (257,) + (7,) * 511 + (131,),
            4,
            2,
            128,
            128,
            torch.float16,
            128**-0.5,
            False,
            id="grouped_gqa_b1025",
        ),
    ],
)
def test_det_tnd_gradients(q_lengths, kv_lengths, hq, hkv, dqk, dv, dtype, scale, causal):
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
    if dqk > dv:
        # A zero upstream gradient after a nonzero backward must leave no stale slices.
        zeros = torch.autograd.grad(out, inputs, torch.zeros_like(upstream), retain_graph=True)
        for name, grad in zip(("dQ", "dK", "dV"), zeros):
            assert torch.count_nonzero(grad).item() == 0, name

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
