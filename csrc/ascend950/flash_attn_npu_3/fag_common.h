// Copyright (c) 2026, Minghua Shen.

// Host/device tiling ABI for the Ascend950 FlashAttention v3 backward path.
// Keep this structure POD-only.  It is copied byte-for-byte from a CPU tensor
// to device global memory and will be consumed by the future arch35 FAG
// kernel.

#ifndef FLASH_ATTN_NPU_ARCH35_V3_FAG_COMMON_H
#define FLASH_ATTN_NPU_ARCH35_V3_FAG_COMMON_H

#include "fag_tiling_abi.h"

#include "catlass/catlass.hpp"
// kernel_operator.h is for the ASC frontend only; host TUs get the GM_ADDR /
// __aicore__ vocabulary from this extension's host_compat.hpp instead.
#if defined(__CCE__)
#include "kernel_operator.h"
#endif

// Cores c, c + columns, ... own disjoint row intervals of KV column c.
// Divide the actual row count so ragged batches and an incomplete wave are safe.
CATLASS_DEVICE
inline void SplitQueryRows(uint32_t core, uint32_t cores, uint32_t columns, uint32_t& first, uint32_t& count)
{
    const uint32_t lane = core / columns;
    const uint32_t lanes = 1U + (cores - 1U - core % columns) / columns;
    const uint32_t begin = count * lane / lanes;
    first += begin;
    count = count * (lane + 1U) / lanes - begin;
}

struct FAGBlockInfo {
    uint64_t blockId = 0;
    uint64_t taskId = 0;
    uint32_t issueRound = 0;
    uint32_t issueLane = 0;

    uint32_t batchIdx = 0;
    uint32_t n2Idx = 0;
    uint32_t groupIdx = 0;
    uint32_t s1BlockIdx = 0;
    uint32_t s2BlockIdx = 0;

    uint32_t s1Start = 0;
    uint32_t s2Start = 0;
    uint32_t curBatchS1 = 0;
    uint32_t curBatchS2 = 0;
    uint32_t s1Extend = 0;
    uint32_t s2Extend = 0;
    uint32_t firstHalfRealS1 = 0;

    uint64_t totalS1Start = 0;
    uint64_t totalS2Start = 0;
    uint64_t qOffset = 0;
    uint64_t kOffset = 0;
    uint64_t vOffset = 0;
    uint64_t doutOffset = 0;

    // KV-group residency / local dk,dv accumulate control.
    // One AIC owns a full (batch, n2, s2Block) group so K/V stay in L1 and
    // dk/dv can accumulate in L0C until the last s1 of the group.
    bool loadKv = true;
    bool flushDkv = true;
    bool initDkv = true;
    // shortQ: first S2 tile may overwrite zeroed dq workspace (no atomic).
    bool atomicDq = true;
#ifdef FAG_BAND_SCHEDULE_KERNEL
    // Only partial BAND columns need FP32 atomic dK/dV stores. A data member
    // here would shift the deterministic fold state in other kernels.
    bool splitBandColumn = false;
#else
    static constexpr bool splitBandColumn = false;
#endif
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    bool atomicSharedKv = true;
    uint8_t waitStage = 0;
    uint8_t queryCacheSlot = 0;
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */

    // BN2S2 only: fold accumulator index of this task and, for every fold
    // buffer of the current column, the real (batch, n2, s2) column that the
    // private dk/dv region accumulates.  Dense schedules use buffer 0 only.
    uint32_t detParity = 0;
    uint32_t detBufNum = 1;
    uint32_t detFoldValid[2] = {0, 0};
    uint32_t detFoldN2[2] = {0, 0};
    uint64_t detFoldS2Start[2] = {0, 0};
    uint32_t detFoldS2Extend[2] = {0, 0};
};

// Device-kernel argument bundle. Keep it in this header together with the
// tiling ABI so the arch35 FAG host and device paths share one ABI definition.
struct FAGKernelParams {
    GM_ADDR dout;
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR out;
    GM_ADDR attenMask;
    GM_ADDR softmaxLse;
    GM_ADDR cuSeqQlen;
    GM_ADDR cuSeqKvlen;
    // Per-batch *used* lengths (seqused); nullptr when absent, cu arrays stay region.
    GM_ADDR seqUsedQ;
    GM_ADDR seqUsedKv;
    GM_ADDR dq;
    GM_ADDR dk;
    GM_ADDR dv;
    GM_ADDR workspace;
    GM_ADDR tiling;

    CATLASS_DEVICE
    FAGKernelParams() = default;

    CATLASS_DEVICE
    FAGKernelParams(GM_ADDR dout_, GM_ADDR q_, GM_ADDR k_, GM_ADDR v_, GM_ADDR out_, GM_ADDR attenMask_,
                    GM_ADDR softmaxLse_, GM_ADDR cuSeqQlen_, GM_ADDR cuSeqKvlen_, GM_ADDR seqUsedQ_, GM_ADDR seqUsedKv_,
                    GM_ADDR dq_, GM_ADDR dk_, GM_ADDR dv_, GM_ADDR workspace_, GM_ADDR tiling_)
        : dout(dout_), q(q_), k(k_), v(v_), out(out_), attenMask(attenMask_), softmaxLse(softmaxLse_),
          cuSeqQlen(cuSeqQlen_), cuSeqKvlen(cuSeqKvlen_), seqUsedQ(seqUsedQ_), seqUsedKv(seqUsedKv_), dq(dq_), dk(dk_),
          dv(dv_), workspace(workspace_), tiling(tiling_)
    {}
};

// Causal column owner. A square causal column of index i costs about
// (s2Blocks - i) query tiles, and the linear (b, n2, s2) round-robin puts
// every head's heaviest column on the same cores. Pair column i with its
// complement so the pair costs a constant, and stripe pairs across cores.
// Each column still has one owner, so L0C dk/dv residency is unchanged.
namespace FAGTiling950 {
CATLASS_DEVICE
inline uint32_t CausalColumnOwner(uint32_t coreNum, uint32_t kvHeadNum, uint32_t batchIdx, uint32_t n2Idx,
                                  uint32_t s2BlockIdx, uint32_t s2BlockNum, uint32_t pairStride)
{
    if (coreNum == 0) {
        return 0;
    }
    const uint32_t pairsPerHead = (s2BlockNum + 1) / 2;
    if (pairsPerHead == 0) {
        return 0;
    }
    // Complement stays inside this batch. The stripe stride is the widest
    // batch's pair count, so equal-length batches keep a dense head*pairs+pair
    // map and a shorter varlen batch does not reuse another head's slots.
    const uint32_t stride = pairStride == 0 ? pairsPerHead : pairStride;
    const uint32_t pair = (s2BlockIdx < pairsPerHead) ? s2BlockIdx : (s2BlockNum - 1 - s2BlockIdx);
    const uint32_t head = batchIdx * kvHeadNum + n2Idx;
    return (head * stride + pair) % coreNum;
}

// Pairing collapses two columns onto one core. Skip it when that would idle
// cores: short sequences (fewer than 8 KV tiles) and shapes whose pair count
// cannot fill the AIC grid stay on the linear kvGroupId map.
// For square TND tiles, smaller columns can also be paired when they fill the grid.
CATLASS_DEVICE
inline bool UseCausalColumnPair(uint32_t coreNum, uint32_t batchNum, uint32_t kvHeadNum, uint32_t s2BlockNum,
                                bool allowSmallPairs = false)
{
    if (coreNum == 0 || s2BlockNum < (allowSmallPairs ? 2U : 8U)) {
        return false;
    }
    const uint32_t pairsPerHead = (s2BlockNum + 1) / 2;
    return batchNum * kvHeadNum * pairsPerHead >= coreNum;
}
} // namespace FAGTiling950

#endif
