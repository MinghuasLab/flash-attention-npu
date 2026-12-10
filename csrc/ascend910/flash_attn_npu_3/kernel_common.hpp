/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 */

#ifndef KERNEL_COMMON
#define KERNEL_COMMON

#include "fused_task.h"
#include "tilingdata.h"

namespace KernelCommon {
constexpr uint32_t QK_READY_ID = 1;
constexpr uint32_t SOFTMAX_READY_ID = 2;
constexpr uint32_t PV_READY_ID = 3;
constexpr uint32_t PRE_LAUNCH = 2;
constexpr uint32_t N_SPLIT_HELPER = 2;
constexpr uint32_t MAX_KV_STACK_LEN = 512;
constexpr uint32_t Q_TILE_CEIL = fa_fused::Q_ROWS;
constexpr uint32_t WORKSPACE_BLOCK_SIZE_DB = Q_TILE_CEIL * MAX_KV_STACK_LEN;
constexpr uint32_t L1_MAX_SIZE = 524288;
constexpr uint32_t L1_MAX_N_NUM = 128;
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t COMP_TRIU_MASK_DIM_LEN = 2048;
constexpr uint32_t NUM_32 = 32;
constexpr uint32_t NUM_128 = 128;
constexpr uint32_t NUM_256 = 256;
constexpr int64_t WINDOW_SIZE_INT_MAX = 2147483647;
constexpr uint32_t L1_HEAD_DIM_SLICE = NUM_128;
// D=512 keeps the KV token tile equal to the L0 N tile (128) so that one
// KV chunk maps to exactly one L0C S tile. That lets the D=512 path reuse
// the same shared ping-pong cadence as the <=256 path instead of running
// a second, independent stage manager.
constexpr uint32_t L1_D512_KV_TILE = NUM_128;

template <typename T>
__aicore__ inline T AlignUp(T a, T b)
{
    return (b == 0) ? 0 : (a + b - 1) / b * b;
}

template <typename T>
__aicore__ inline T Max(T a, T b)
{
    return (a > b) ? a : b;
}

namespace FaiKenel {
constexpr uint32_t BLOCK_SIZE = 16;

enum class cvPipeLineType : uint32_t {
    FAI_COMMON_NORMAL = 0,
    FAI_COMMON_CHUNK_MASK = 1,
};

enum class MaskType : uint32_t {
    NO_MASK = 0,
    MASK_CAUSAL = 1,
    MASK_BAND = 2,
    // User-supplied tree mask (TND forward only). Runtime maskType comparisons in
    // the scheduler/kernel treat it exactly like NO_MASK for task enumeration
    // (full tile walk; never enters the causal == 1U / band == 2U fast paths and
    // is not MASK_SWA), while the MASK_TREE kernel specialization applies the
    // int8 [total_q, max_seqlen_k] device mask in the softmax epilogue.
    MASK_TREE = 3,
    MASK_SWA = 4
};

enum class inputLayout : uint32_t {
    BSND = 0,
    TND = 1,
    BNSD = 2
};
}; // namespace FaiKenel

struct FAIKernelParams {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR mask;
    GM_ADDR blockTables;
    GM_ADDR actualQseqlen;
    GM_ADDR actualKvseqlen;
    GM_ADDR o;
    GM_ADDR lse;
    GM_ADDR workSpace;
    FAInferTilingParams tiling;
    GM_ADDR kNew;
    GM_ADDR vNew;
    GM_ADDR seqUsedQ;
    GM_ADDR seqUsedKv;
    // BNSD only: the allocated KV sequence length (S_alloc = k.size(2)), i.e. the
    // KV head-plane stride in tokens. Unused (0) for BSND / TND.
    int64_t kvSeqlenAllocated;
    // MLA absorbed decode only: the latent (nope) query. nullptr selects the
    // regular non-MLA QK head dim.
    GM_ADDR qv;

    __aicore__ inline FAIKernelParams() {}

    __aicore__ inline FAIKernelParams(GM_ADDR q_, GM_ADDR k_, GM_ADDR v_, GM_ADDR mask_, GM_ADDR blockTables_,
                                      GM_ADDR actualQseqlen_, GM_ADDR actualKvseqlen_, GM_ADDR o_, GM_ADDR lse_,
                                      GM_ADDR workSpace_, FAInferTilingParams tiling_, GM_ADDR kNew_ = nullptr,
                                      GM_ADDR vNew_ = nullptr, GM_ADDR seqUsedQ_ = nullptr,
                                      GM_ADDR seqUsedKv_ = nullptr, int64_t kvSeqlenAllocated_ = 0,
                                      GM_ADDR qv_ = nullptr)
        : q(q_), k(k_), v(v_), mask(mask_), blockTables(blockTables_), actualQseqlen(actualQseqlen_),
          actualKvseqlen(actualKvseqlen_), o(o_), lse(lse_), workSpace(workSpace_), tiling(tiling_), kNew(kNew_),
          vNew(vNew_), seqUsedQ(seqUsedQ_), seqUsedKv(seqUsedKv_), kvSeqlenAllocated(kvSeqlenAllocated_), qv(qv_)
    {}
};

__aicore__ inline uint32_t GetQNBlockTile(uint32_t qSeqlen, uint32_t groupSize)
{
    uint32_t qNBlockTile = (qSeqlen != 0) ? (Q_TILE_CEIL / qSeqlen) / N_SPLIT_HELPER * N_SPLIT_HELPER : Q_TILE_CEIL;
    qNBlockTile = qNBlockTile < groupSize ? qNBlockTile : groupSize;
    qNBlockTile = qNBlockTile < 1 ? 1 : qNBlockTile;
    return qNBlockTile;
}

__aicore__ inline uint32_t GetQSBlockTile(uint32_t kvSeqlen)
{
    uint32_t qSBlockTile = Q_TILE_CEIL;
    return qSBlockTile;
}

__aicore__ inline uint32_t GetStackSeqTile(bool isNewBlock, uint32_t kvSIdx, uint32_t kvSIdxLocal,
                                           uint32_t kvLoopNumTotalNew, uint32_t kvSLoopNumTotalOld, int64_t noSkipKvS,
                                           uint32_t kvSeqlenOld, uint32_t kvNewSeqlen,
                                           uint32_t kvStackLen = MAX_KV_STACK_LEN)
{
    if (isNewBlock) {
        return (kvSIdxLocal + 1 > kvLoopNumTotalNew - 1U) ? (kvNewSeqlen - kvSIdxLocal * kvStackLen) : kvStackLen;
    }
    if (kvSIdx + 1 > kvSLoopNumTotalOld - 1U) {
        return AscendC::Std::min(noSkipKvS, (int64_t)kvSeqlenOld) - kvSIdx * kvStackLen;
    }
    return kvStackLen;
}

__aicore__ inline uint32_t GetKSBlockTile(uint32_t kvStackLen = MAX_KV_STACK_LEN)
{
    return kvStackLen;
}
} // namespace KernelCommon
#endif
