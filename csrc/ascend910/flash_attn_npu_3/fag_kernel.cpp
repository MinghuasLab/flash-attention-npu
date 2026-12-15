/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 */

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include <cstdio>

#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"

#include "../flash_attn_npu/fag_block.h"
#include "../flash_attn_npu/fag_kernel_common.hpp"
#include "fag_common/epilogue_fag_deterministic_add.hpp"
#include "../flash_attn_npu/fag_epilogue_sfmg.hpp"
#include "../flash_attn_npu/fag_epilogue_op.hpp"
#include "../flash_attn_npu/fag_epilogue_post.hpp"
#include "../flash_attn_npu/fag_epilogue_pre.hpp"
#include "fag_common/mmad_fag_sdp.hpp"
#include "fag_common/mmad_fag_dqkv.hpp"
#include <type_traits>
#include "fag_tiling.h"
#include "kernel_operator.h"

using namespace Catlass;
using namespace AscendC;

constexpr static uint32_t ADDR_ALIGN_SIZE = 512;
#ifdef FAG_KV_OWNER_PAIR
constexpr static bool PAIRED_KV = true;
#else
constexpr static bool PAIRED_KV = false;
#endif
#ifdef FAG_DENSE_PIPE
constexpr static bool DENSE_PIPE = true;
#else
constexpr static bool DENSE_PIPE = false;
#endif
constexpr static int64_t GM_DOUBLE_BUFFER = PAIRED_KV ? 3 : 2;
constexpr static int64_t GM_DTM_BUFFER = 3; // match FAGTiling::GM_DTM_BUFFER
constexpr static uint32_t DTYPE_FACTOR = 2; // T2=float，T1=fp16/bf16
constexpr static uint32_t S_SPLITT_SIZE = 256;
constexpr static uint32_t MMAD_BASE_SIZE = 128;
constexpr static int64_t C0_SIZE = 16;

struct IndexParams {
    int64_t bIdx;
    int64_t n2Idx;
    int64_t s2oIdx;
    int64_t gIdx;
    int64_t s1oIdx;
};

enum class DTemplateType {
    NonAligned = 0,
    Aligned64 = 1,
    Aligned128 = 2,
    Aligned192 = 3,
    Aligned256 = 4,
    Aligned512 = 5,
    Mla192Dv128 = 6, // MLA：qk headdim > v headdim（如 192/128，qk<=192、v<=128 桶）
    DTemplateBottom
};

template <class BlockMmad_, class BlockMmad2_, class BlockMmad3_, class EpilogueFAGPre_, class EpilogueFAGSfmg_,
          class EpilogueFAGSabVec_, class EpilogueFAGPost_, class EpilogueFAGDtmAdd_, const uint32_t INPUT_LAYOUT,
          const bool IS_ATTEN_MASK, const uint32_t IS_DTM,
          const DTemplateType DTEMPLATETYPE = DTemplateType::NonAligned, const bool USE_ACTUAL_OUT = false>
class FlashAttentionScoreGrad {
  public:
    using BlockMmad = BlockMmad_;
    static constexpr bool USE_MLA_CUBE_SLOTS = BlockMmad::ENABLE_MLA_ALIGNED192_L1_CACHE && IS_DTM == 0;
    using ArchTag = typename BlockMmad::ArchTag;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;

    // cube23 set
    using BlockMmad2 = BlockMmad2_;
    using LayoutA2 = typename BlockMmad2::LayoutA;
    using LayoutB2 = typename BlockMmad2::LayoutB;
    using LayoutC2 = typename BlockMmad2::LayoutC;

    using BlockMmad3 = BlockMmad3_;
    using LayoutA3 = typename BlockMmad3::LayoutA;
    using LayoutB3 = typename BlockMmad3::LayoutB;
    using LayoutC3 = typename BlockMmad3::LayoutC;

    using EpilogueFAGPre = EpilogueFAGPre_;
    using EpilogueFAGSfmg = EpilogueFAGSfmg_;
    using EpilogueFAGSabVec = EpilogueFAGSabVec_;
    using EpilogueFAGPost = EpilogueFAGPost_;
    using EpilogueFAGDtmAdd = EpilogueFAGDtmAdd_;

    AscendC::GlobalTensor<ElementA> queryGm;
    AscendC::GlobalTensor<ElementA> keyGm;
    AscendC::GlobalTensor<ElementA> valueGm;
    AscendC::GlobalTensor<ElementA> dxGm;

    AscendC::GlobalTensor<float> dqWorkSpaceGm, dkWorkSpaceGm, dvWorkSpaceGm, dqDtmWsGm, dkDtmWsGm, dvDtmWsGm;
    AscendC::GlobalTensor<float> mm1WorkspaceGm, mm2WorkspaceGm;
    AscendC::GlobalTensor<ElementA> dropWorkSpaceGm, mulWorkSpaceGm, dsLoWorkSpaceGm;

    __gm__ uint8_t* actual_seq_qlen_addr;
    __gm__ uint8_t* actual_seq_kvlen_addr;
    __gm__ uint8_t* seqUsedQAddr;
    __gm__ uint8_t* seqUsedKvAddr;
    bool hasSeqUsedQ;
    bool hasSeqUsedKv;

    constexpr static uint32_t ENABLE = 1;
    constexpr static int8_t OUTIDX = -1;
    constexpr static uint32_t INPUT_NUMS = 2;
    constexpr static int64_t TOTAL_SIZE = 189 * 1024;

    __aicore__ inline void Init(FAGKernelParams const& params, __gm__ FAGTilingData* fagTilingData)
    {
        queryGm.SetGlobalBuffer((__gm__ ElementA*)params.q);
        keyGm.SetGlobalBuffer((__gm__ ElementA*)params.k);
        valueGm.SetGlobalBuffer((__gm__ ElementA*)params.v);
        dxGm.SetGlobalBuffer((__gm__ ElementA*)params.dout);

        coreNum = fagTilingData->coreNum;
        cubeCoreNum = coreNum / 2;

        vecBlockNum = coreNum / 3;

        // shape info
        b = fagTilingData->batch;
        n2 = fagTilingData->kvHeadNum;
        g = fagTilingData->g;
        s1 = fagTilingData->qSeqlen;
        s2 = fagTilingData->kvSeqlen;
        d = fagTilingData->qkHeadDim;
        value_d = fagTilingData->vHeadDim;
        dAlign = (d + 15) / 16 * 16;
        value_dAlign = (value_d + 15) / 16 * 16;
        inputStrides.q = {fagTilingData->inputStrides.q.batch, fagTilingData->inputStrides.q.sequence,
                          fagTilingData->inputStrides.q.head};
        inputStrides.k = {fagTilingData->inputStrides.k.batch, fagTilingData->inputStrides.k.sequence,
                          fagTilingData->inputStrides.k.head};
        inputStrides.v = {fagTilingData->inputStrides.v.batch, fagTilingData->inputStrides.v.sequence,
                          fagTilingData->inputStrides.v.head};
        inputStrides.dout = {fagTilingData->inputStrides.dout.batch, fagTilingData->inputStrides.dout.sequence,
                             fagTilingData->inputStrides.dout.head};
        inputStrides.out = {fagTilingData->inputStrides.out.batch, fagTilingData->inputStrides.out.sequence,
                            fagTilingData->inputStrides.out.head};
        inputStrides.enabled = fagTilingData->inputStrides.enabled;
        if (inputStrides.enabled == 0) {
            inputStrides.q = {s1 * n2 * g * d, n2 * g * d, d};
            inputStrides.k = {s2 * n2 * d, n2 * d, d};
            inputStrides.v = {s2 * n2 * value_d, n2 * value_d, value_d};
            inputStrides.dout = {s1 * n2 * g * value_d, n2 * g * value_d, value_d};
            inputStrides.out = inputStrides.dout;
        }

        s1Token = fagTilingData->s1Token;
        s2Token = fagTilingData->s2Token;
        actualCalcS1Token = s1Token;
        actualCalcS2Token = s2Token;

        // split info
        s1Outer = fagTilingData->s1Outer;
        s1CvInner = fagTilingData->s1CvInner;
        s1CvTail = fagTilingData->s1CvTail;
        s2Outer = fagTilingData->s2Outer;
        s2CvInner = fagTilingData->s2CvInner;
        s2CvTail = s2 - (s2Outer - 1) * s2CvInner;
        // hi/lo 门控只看 tiling 值（最大序列长度）：TND 下 s1Outer/s2Outer 之后会按每个 batch 元素的实际长度重算，
        // 而 tiling 预留与 AIV 侧（dsLoOut）都基于最大长度，AIC 侧必须与它们一致。
        dsLoEnabledFlag = s1Outer == 1 && s2Outer == 1;
        cubeBaseMN = s1CvInner * s2CvInner;
        if constexpr (DTEMPLATETYPE == DTemplateType::Mla192Dv128) {
            l1CustomMm12 = fagTilingData->l1CustomMm12;
            mm1IsNZOut = fagTilingData->mm1IsNZOut;
        }
        shortTndTaskSchedule = fagTilingData->shortTndTaskSchedule && USE_MLA_CUBE_SLOTS;
        if (shortTndTaskSchedule) {
            raggedDenseTasks = fagTilingData->raggedDenseTasks;
        }
        if constexpr (IS_ATTEN_MASK != ENABLE && IS_DTM != ENABLE) {
            contiguousDenseSchedule = fagTilingData->contiguousDenseSchedule;
            if (contiguousDenseSchedule) {
                if constexpr (INPUT_LAYOUT == TND) {
                    raggedDenseTasks = fagTilingData->raggedDenseTasks;
                }
                cachedActualSeqQlen = s1;
                cachedActualSeqKvlen = s2;
            }
        }

        actual_seq_qlen_addr = params.cu_seq_qlen;
        actual_seq_kvlen_addr = params.cu_seq_kvlen;
        seqUsedQAddr = params.seqUsedQ;
        seqUsedKvAddr = params.seqUsedKv;
        hasSeqUsedQ = params.seqUsedQ != nullptr;
        hasSeqUsedKv = params.seqUsedKv != nullptr;
        shortHeadSchedule = INPUT_LAYOUT == TND && b == 1 && g == 1 && n2 >= 4 && n2 % cubeCoreNum == 0 && d == 192 &&
                            value_d == 128 && s1 > 0 && s1 <= 256 && s1 == s2 && s1CvInner == 128 &&
                            fagTilingData->maskType == 1 && !hasSeqUsedQ && !hasSeqUsedKv;
        shortOwnedWrite = shortHeadSchedule && s2Outer == 1 && fagTilingData->fullPackedTensors;
        independentHeadStreams = shortHeadSchedule && n2 == 2 * cubeCoreNum;

        // From tiling: cu[b - 1] would undercount after used-length tail trimming.
        int64_t sfmgOutputSize = static_cast<int64_t>(fagTilingData->sfmgNormalAxisSize) * 8;

        dqWorkSpaceGm.SetGlobalBuffer((__gm__ float*)params.workspace +
                                      fagTilingData->dqWorkSpaceOffset / sizeof(float));
        dkWorkSpaceGm.SetGlobalBuffer((__gm__ float*)params.workspace +
                                      fagTilingData->dkWorkSpaceOffset / sizeof(float));
        dvWorkSpaceGm.SetGlobalBuffer((__gm__ float*)params.workspace +
                                      fagTilingData->dvWorkSpaceOffset / sizeof(float));

        int64_t workspaceOffsets =
            (fagTilingData->sfmgPreBeginAddr + sfmgOutputSize * sizeof(float) + ADDR_ALIGN_SIZE) / ADDR_ALIGN_SIZE *
            ADDR_ALIGN_SIZE;

        // The paired kernel receives its three-slot score workspace through the unused ALiBi argument.
        uint32_t matmulWorkspaceSize = cubeBaseMN * sizeof(float);
        auto scoreWorkspace = PAIRED_KV ? params.alibi_slopes : params.workspace + workspaceOffsets;
        mm1WorkspaceGm.SetGlobalBuffer(
            (__gm__ float*)(scoreWorkspace + cCubeBlockIdx * matmulWorkspaceSize * GM_DOUBLE_BUFFER));
        mm2WorkspaceGm.SetGlobalBuffer((__gm__ float*)(scoreWorkspace +
                                                       cubeCoreNum * matmulWorkspaceSize * GM_DOUBLE_BUFFER +
                                                       cCubeBlockIdx * matmulWorkspaceSize * GM_DOUBLE_BUFFER));

        // drop workspace offset 和 mm2WorkspaceGm 地址相同
        dropWorkSpaceGm.SetGlobalBuffer((__gm__ ElementA*)(scoreWorkspace +
                                                           cubeCoreNum * matmulWorkspaceSize * GM_DOUBLE_BUFFER +
                                                           cCubeBlockIdx * matmulWorkspaceSize * GM_DOUBLE_BUFFER));

        // mul workspace offset 和 mm1WorkspaceGm 地址相同
        mulWorkSpaceGm.SetGlobalBuffer(
            (__gm__ ElementA*)(scoreWorkspace + cCubeBlockIdx * matmulWorkspaceSize * GM_DOUBLE_BUFFER));

        // ds 的 lo 分量（hi/lo 拆分）缓冲区，紧随 matmul 工作区之后（tiling 的 FillWorkSpaceTilingData 同步预留）：
        // 每个 cube core 两个 ping-pong 缓冲，单个缓冲 DsLoStride() 个元素（步长为 256 的倍数，512B 对齐）。
        // 整个 lo 区域的末尾（所有 cube core）：确定性部分和缓冲区从这之后开始，与 tiling 的顺序一致。
        // lo 区是否计入必须与 tiling（FillWorkSpaceTilingData）的 s1Outer==1 && s2Outer==1 判定完全一致，
        // 否则大 shape 下确定性部分和缓冲区的基址会越出工作区。
        workspaceOffsets += cubeCoreNum * matmulWorkspaceSize * INPUT_NUMS * GM_DOUBLE_BUFFER;
        if (DsLoEnabled()) {
            int64_t dsLoOffset = cCubeBlockIdx * DsLoStride() * GM_DOUBLE_BUFFER * sizeof(ElementA) + workspaceOffsets;
            dsLoWorkSpaceGm.SetGlobalBuffer((__gm__ ElementA*)(params.workspace + dsLoOffset));
            workspaceOffsets += cubeCoreNum * DsLoStride() * GM_DOUBLE_BUFFER * sizeof(ElementA);
        }

        if constexpr (IS_DTM == ENABLE) {
            uint64_t pseAlibiAddr = (workspaceOffsets + ADDR_ALIGN_SIZE - 1) / ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;
            workspaceOffsets = (pseAlibiAddr + ADDR_ALIGN_SIZE - 1) / ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;

            dqDtmWsGm.SetGlobalBuffer((__gm__ float*)(params.workspace + workspaceOffsets));
            workspaceOffsets = (workspaceOffsets + s1CvInner * dAlign * sizeof(float) * cubeCoreNum * GM_DTM_BUFFER +
                                ADDR_ALIGN_SIZE - 1) /
                               ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;

            dkDtmWsGm.SetGlobalBuffer((__gm__ float*)(params.workspace + workspaceOffsets));
            workspaceOffsets = (workspaceOffsets + s2CvInner * dAlign * sizeof(float) * cubeCoreNum * GM_DTM_BUFFER +
                                ADDR_ALIGN_SIZE - 1) /
                               ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;

            dvDtmWsGm.SetGlobalBuffer((__gm__ float*)(params.workspace + workspaceOffsets));
        }
    }
    // 仅当 S1、S2 各自落在单个 cube tile 内（小 shape）时启用 ds 的 hi/lo 拆分：
    // dq/dk 各多一次矩阵乘，精度从单 fp16 提升到约双 fp16，大 shape 不受影响。
    __aicore__ inline bool DsLoEnabled() const
    {
        if constexpr (PAIRED_KV || DTEMPLATETYPE == DTemplateType::Mla192Dv128 || USE_ACTUAL_OUT ||
                      AscendC::IsSameType<ElementA, float>::value) {
            return false;
        } else {
            // 与 AIV 侧 BlockEpilogue（dsLoOut）及 tiling 预留的判定保持一致。
            return dsLoEnabledFlag;
        }
    }

    // ds lo 单个 ping-pong 缓冲的元素数：s1 行 × align16(s2)，向上取整到 256（512B 对齐）。
    // tiling 与 AIV 侧（BlockEpilogue::DsLoStride）使用同一公式。
    __aicore__ inline int64_t DsLoStride() const
    {
        // 行步长与 hi 一致：align16(s2) * DTYPE_FACTOR 个 T1 元素（沿用 fp32 槽位布局，每个 fp32 位置放一个 fp16）。
        return (s1 * ((s2 + 15) / 16 * 16) * DTYPE_FACTOR + 255) / 256 * 256;
    }

    __aicore__ inline void GetSeqQlenKvlenByBidx(int64_t bIdx, int32_t& actualSeqQlen, int32_t& actualSeqKvlen)
    {
        // *Used* lengths (seqused-aware); task partitioning and window math follow.
        if (unlikely(bIdx == 0)) {
            actualSeqQlen =
                hasSeqUsedQ ? ((__gm__ int32_t*)seqUsedQAddr)[0] : ((__gm__ int32_t*)actual_seq_qlen_addr)[0];
            actualSeqKvlen =
                hasSeqUsedKv ? ((__gm__ int32_t*)seqUsedKvAddr)[0] : ((__gm__ int32_t*)actual_seq_kvlen_addr)[0];
        } else {
            actualSeqQlen = hasSeqUsedQ ? ((__gm__ int32_t*)seqUsedQAddr)[bIdx]
                                        : ((__gm__ int32_t*)actual_seq_qlen_addr)[bIdx] -
                                              ((__gm__ int32_t*)actual_seq_qlen_addr)[bIdx - 1];
            actualSeqKvlen = hasSeqUsedKv ? ((__gm__ int32_t*)seqUsedKvAddr)[bIdx]
                                          : ((__gm__ int32_t*)actual_seq_kvlen_addr)[bIdx] -
                                                ((__gm__ int32_t*)actual_seq_kvlen_addr)[bIdx - 1];
        }
        return;
    }

    __aicore__ inline void UpdateIndex()
    {
        s1oDimIdx = 0;
        if constexpr (IS_DTM == ENABLE) {
            if (gDimIdx < g - 1) {
                gDimIdx++;
            } else if (s2oCvDimIdx < s2Outer - 1) {
                gDimIdx = 0;
                s2oCvDimIdx++;
            } else if (n2DimIdx < n2 - 1) {
                gDimIdx = 0;
                s2oCvDimIdx = 0;
                n2DimIdx++;
            } else {
                gDimIdx = 0;
                s2oCvDimIdx = 0;
                n2DimIdx = 0;
                bDimIdx++;
                dqOutBase += n2 * g * s1Outer;
                kvOutBase += n2 * s2Outer;
            }
        } else {
            if (s2oCvDimIdx < s2Outer - 1) {
                s2oCvDimIdx++;
            } else if (gDimIdx < g - 1) {
                s2oCvDimIdx = 0;
                gDimIdx++;
            } else if (n2DimIdx < n2 - 1) {
                gDimIdx = 0;
                s2oCvDimIdx = 0;
                n2DimIdx++;
            } else {
                gDimIdx = 0;
                s2oCvDimIdx = 0;
                n2DimIdx = 0;
                bDimIdx++;
                dqOutBase += n2 * g * s1Outer;
                kvOutBase += n2 * s2Outer;
            }
        }
    }

    __aicore__ inline void GetContiguousDenseBlock(int64_t& baseIdx, DBParams& task)
    {
        const int64_t headsPerBatch = n2 * g;
        const int64_t total = raggedDenseTasks != 0 ? raggedDenseTasks : b * headsPerBatch * s1Outer * s2Outer;
        const int64_t tasksPerCore = (total + cubeCoreNum - 1) / cubeCoreNum;
        // Mix adjacent Q tiles instead of pinning Q0/Q1 to even/odd cores.
        // Keep complete heads together where possible without reducing core count.
        const bool balanceShortHeads = shortTndTaskSchedule && s1 <= 256;
        const int64_t first = balanceShortHeads ? total * cCubeBlockIdx / cubeCoreNum : cCubeBlockIdx * tasksPerCore;
        const int64_t end = balanceShortHeads ? total * (cCubeBlockIdx + 1) / cubeCoreNum : first + tasksPerCore;
        const int64_t index = first + contiguousTaskCursor;
        if (index >= end || index >= total) {
            task.blockId = -1;
            baseIdx = -1;
            return;
        }

        int64_t local = index;
        int64_t batchOffset = 0;
        if constexpr (INPUT_LAYOUT == TND) {
            if (raggedDenseTasks != 0) {
                // Each core traverses an increasing interval, so each sample's geometry is read once.
                if (contiguousTaskCursor == 0 || index >= raggedBatchBegin + headsPerBatch * s1Outer * s2Outer) {
                    if (contiguousTaskCursor != 0) {
                        raggedBatchBegin += headsPerBatch * s1Outer * s2Outer;
                        ++bDimIdx;
                    }
                    while (bDimIdx < b) {
                        GetSeqQlenKvlenByBidx(bDimIdx, cachedActualSeqQlen, cachedActualSeqKvlen);
                        s1Outer = (cachedActualSeqQlen + s1CvInner - 1) / s1CvInner;
                        s2Outer = (cachedActualSeqKvlen + s2CvInner - 1) / s2CvInner;
                        const int64_t batchTasks = headsPerBatch * s1Outer * s2Outer;
                        if (index < raggedBatchBegin + batchTasks) {
                            s1CvTail = cachedActualSeqQlen - (s1Outer - 1) * s1CvInner;
                            s2CvTail = cachedActualSeqKvlen - (s2Outer - 1) * s2CvInner;
                            break;
                        }
                        raggedBatchBegin += batchTasks;
                        ++bDimIdx;
                    }
                }
                batchOffset = bDimIdx;
                local -= raggedBatchBegin;
            }
        }
        const int64_t tilesPerHead = s1Outer * s2Outer;
        const int64_t head = local / tilesPerHead;
        task.bIdx = batchOffset + head / headsPerBatch;
        task.n2Idx = head / g % n2;
        task.gIdx = head % g;
        task.s1oIdx = shortTndTaskSchedule ? local % tilesPerHead % s1Outer : (local % tilesPerHead) / s2Outer;
        task.s2oIdx = shortTndTaskSchedule ? local % tilesPerHead / s1Outer : local % s2Outer;
        task.s1CvExtend = task.s1oIdx == s1Outer - 1 ? s1CvTail : s1CvInner;
        task.s2CvExtend = task.s2oIdx == s2Outer - 1 ? s2CvTail : s2CvInner;
        task.s1CvExtendAlign = (task.s1CvExtend + 15) / 16 * 16;
        task.s2CvExtendAlign = (task.s2CvExtend + 15) / 16 * 16;
        task.blockId = index;
        baseIdx = ++contiguousTaskCursor;
    }

    __aicore__ inline bool CalcValidBlock(int64_t& baseIdx, int64_t& startCoreId, DBParams& dbParam)
    {
        if (shortTndTaskSchedule) {
            GetContiguousDenseBlock(baseIdx, dbParam);
            if (dbParam.blockId != -1 && IS_ATTEN_MASK == ENABLE) {
                const int64_t right =
                    ((dbParam.s1oIdx + 1) * s1CvInner + cachedActualSeqKvlen - cachedActualSeqQlen + 63) / 64 * 64;
                const int64_t kvBegin = dbParam.s2oIdx * s2CvInner;
                if (right <= kvBegin) {
                    return false;
                }
                dbParam.s2CvExtend = AscendC::Std::min<int64_t>(dbParam.s2CvExtend, right - kvBegin);
                dbParam.s2CvExtendAlign = (dbParam.s2CvExtend + 15) / 16 * 16;
            }
            return true;
        }
        if constexpr (IS_ATTEN_MASK != ENABLE && IS_DTM != ENABLE) {
            if (contiguousDenseSchedule) {
                GetContiguousDenseBlock(baseIdx, dbParam);
                return true;
            }
        }
        if (shortHeadSchedule) {
            // Match CANN's contiguous per-AIV head ranges: AIV 2c and 2c+1
            // own adjacent heads, each traversing Q blocks in increasing order.
            const int64_t head = independentHeadStreams ? 2 * cCubeBlockIdx + shortTaskCursor % 2
                                                        : cCubeBlockIdx + (shortTaskCursor / s1Outer) * cubeCoreNum;
            if (head >= n2 || (independentHeadStreams && shortTaskCursor >= 2 * s1Outer)) {
                dbParam.blockId = -1;
                baseIdx = -1;
                return true;
            }
            cachedActualSeqQlen = s1;
            cachedActualSeqKvlen = s2;
            dbParam.bIdx = 0;
            dbParam.n2Idx = head;
            dbParam.gIdx = 0;
            dbParam.s2oIdx = 0;
            dbParam.s1oIdx = independentHeadStreams ? shortTaskCursor / 2 : shortTaskCursor % s1Outer;
            dbParam.blockId = head * s1Outer + dbParam.s1oIdx;
            dbParam.s1CvExtend = dbParam.s1oIdx == s1Outer - 1 ? s1CvTail : s1CvInner;
            const int64_t right = dbParam.s1oIdx * s1CvInner + dbParam.s1CvExtend;
            dbParam.s2CvExtend = right < s2 ? right : s2;
            dbParam.s1CvExtendAlign = (dbParam.s1CvExtend + 15) / 16 * 16;
            dbParam.s2CvExtendAlign = (dbParam.s2CvExtend + 15) / 16 * 16;
            ++shortTaskCursor;
            baseIdx = shortTaskCursor;
            return true;
        }
        if (bDimIdx >= b) { // 越界情形
            if (cCubeBlockIdx >= startCoreId) {
                dbParam.blockId = -1; // 没有数据需要处理
            }
            dbParam.blockIdArr[startCoreId] = -1;
            baseIdx = -1;
            return true;
        }
        int32_t actualSeqQlen = s1;
        int32_t actualSeqKvlen = s2;
        if constexpr (INPUT_LAYOUT == TND) {
            if (static_cast<uint32_t>(bDimIdx) != cachedBatch) {
                cachedBatch = static_cast<uint32_t>(bDimIdx);
                GetSeqQlenKvlenByBidx(bDimIdx, cachedActualSeqQlen, cachedActualSeqKvlen);
                if constexpr (IS_ATTEN_MASK == ENABLE) {
                    actualCalcS1Token = s1Token + cachedActualSeqQlen - cachedActualSeqKvlen;
                    actualCalcS2Token = s2Token - cachedActualSeqQlen + cachedActualSeqKvlen;
                }
                s1Outer = (cachedActualSeqQlen + s1CvInner - 1) / s1CvInner;
                s2Outer = (cachedActualSeqKvlen + s2CvInner - 1) / s2CvInner;
                s1CvTail = cachedActualSeqQlen - (s1Outer - 1) * s1CvInner;
                s2CvTail = cachedActualSeqKvlen - (s2Outer - 1) * s2CvInner;
            }
            actualSeqQlen = cachedActualSeqQlen;
            actualSeqKvlen = cachedActualSeqKvlen;
        }
        dqOutIdx = dqOutBase + (n2DimIdx * g + gDimIdx) * s1Outer + s1oDimIdx;
        kvOutIdx = kvOutBase + n2DimIdx * s2Outer + s2oCvDimIdx;

        // Unmasked tiles cover the whole Q range.
        constexpr bool USE_SPARSE_BOUNDS = IS_ATTEN_MASK == ENABLE || IS_DTM == ENABLE;
        const int64_t s1IdxUp = USE_SPARSE_BOUNDS ? s2oCvDimIdx * s2CvInner - actualCalcS2Token : 0;

        // s2token 保护: 1、sparse场景，基本块无效。2、s1==0 or s2==0 场景，无基本块。跳过
        if (s1IdxUp >= actualSeqQlen || actualSeqKvlen == 0) {
            // 当出现s2==0的空Tensor场景时，不进行基本块编号
            baseIdx += actualSeqKvlen ? (s1Outer - s1oDimIdx) : 0;
            UpdateIndex();
            return false;
        }

        int64_t s1oIdxUp = 0;
        int64_t s1oIdxDown = s1Outer - 1;
        if constexpr (USE_SPARSE_BOUNDS) {
            s1oIdxUp = s1IdxUp / s1CvInner;
            s1oIdxUp = s1oIdxUp > 0 ? s1oIdxUp : 0;
            int64_t s1IdxDown = (s2oCvDimIdx + 1) * s2CvInner + actualCalcS1Token;
            s1IdxDown = s1IdxDown > actualSeqQlen ? actualSeqQlen : s1IdxDown;
            s1oIdxDown = (s1IdxDown + s1CvInner - 1) / s1CvInner - 1;
        }

        // 当前s1方向没有有效基本块或者起始位置在preToken下方，跳过当前s1
        if (s1oIdxDown < s1oIdxUp || s1oDimIdx > s1oIdxDown) {
            baseIdx += (s1Outer - s1oDimIdx);
            UpdateIndex();
            return false;
        }
        // 起始在nextToken上方，跳到第一个有效块
        if (s1oDimIdx < s1oIdxUp) {
            baseIdx += s1oIdxUp - s1oDimIdx;
            dqOutIdx += s1oIdxUp - s1oDimIdx;
            s1oDimIdx = s1oIdxUp;
        }
        int64_t validNum = s1oIdxDown - s1oDimIdx + 1;
        if (cCubeBlockIdx >= startCoreId && cCubeBlockIdx - startCoreId < validNum) {
            dbParam.blockId = baseIdx + cCubeBlockIdx - startCoreId;
            dbParam.bIdx = bDimIdx;
            dbParam.n2Idx = n2DimIdx;
            dbParam.s2oIdx = s2oCvDimIdx;
            dbParam.gIdx = gDimIdx;
            dbParam.s1oIdx = s1oDimIdx + cCubeBlockIdx - startCoreId;
            dbParam.s1CvExtend = (dbParam.s1oIdx == s1Outer - 1) ? s1CvTail : s1CvInner;
            dbParam.s2CvExtend = (dbParam.s2oIdx == s2Outer - 1) ? s2CvTail : s2CvInner;
            if constexpr (USE_SPARSE_BOUNDS) {
                int64_t s2RightIdx = dbParam.s1oIdx * s1CvInner + dbParam.s1CvExtend + actualCalcS2Token;
                s2RightIdx = s2RightIdx > 0 ? s2RightIdx : 0;
                s2RightIdx = (s2RightIdx + 7) / 8 * 8;
                dbParam.s2CvExtend = s2RightIdx > (dbParam.s2oIdx * s2CvInner + dbParam.s2CvExtend)
                                         ? dbParam.s2CvExtend
                                         : s2RightIdx - dbParam.s2oIdx * s2CvInner;
                dbParam.s2CvExtend = dbParam.s2CvExtend > 0 ? dbParam.s2CvExtend : 0;
            }
            dbParam.s1CvExtendAlign = (dbParam.s1CvExtend + 15) / 16 * 16;
            dbParam.s2CvExtendAlign = (dbParam.s2CvExtend + 15) / 16 * 16;
        }

        // -----确定性计算，计算kvGroupId和dqGroupId
        if constexpr (IS_DTM == ENABLE) {
            int8_t kvGroupId = startCoreId;
            if (startCoreId > 0 && kvOutIdx == kvOutArr[startCoreId - 1] &&
                dbParam.kvGroupId[startCoreId - 1] != OUTIDX) {
                kvGroupId = dbParam.kvGroupId[startCoreId - 1];
            }
            uint32_t s2CvExtend = (s2oCvDimIdx == s2Outer - 1) ? s2CvTail : s2CvInner;

            for (int32_t i = startCoreId; i < cubeCoreNum; i++) {
                if (i - startCoreId >= validNum) {
                    break;
                }
                dqOutArr[i] = dqOutIdx + i - startCoreId;
                kvOutArr[i] = kvOutIdx;
                dbParam.blockIdArr[i] = baseIdx + i - startCoreId;
                dbParam.s1CvExtendArr[i] = (s1oDimIdx + i - startCoreId) == (s1Outer - 1) ? s1CvTail : s1CvInner;
                int64_t s2RightIdx =
                    (s1oDimIdx + i - startCoreId) * s1CvInner + dbParam.s1CvExtendArr[i] + actualCalcS2Token;
                s2RightIdx = s2RightIdx > 0 ? s2RightIdx : 0;
                s2RightIdx = (s2RightIdx + 7) / 8 * 8;
                dbParam.s2CvExtendArr[i] = s2RightIdx > (s2oCvDimIdx * s2CvInner + s2CvExtend)
                                               ? s2CvExtend
                                               : (s2RightIdx - s2oCvDimIdx * s2CvInner);
                dbParam.kvGroupId[i] = kvGroupId;
                dbParam.dqGroupId[i] = i;
                if (s2oCvDimIdx == 0) {
                    dbParam.dqGroupId[i] = OUTIDX;
                    continue;
                }

                for (int32_t j = 0; j < startCoreId; j++) {
                    if (dqOutArr[i] == dqOutArr[j]) {
                        dbParam.dqGroupId[i] = j;
                        break;
                    }
                }
            }
            if (s1oDimIdx == s1oIdxUp && gDimIdx == 0) {
                dbParam.kvGroupId[startCoreId] = OUTIDX;
            }
        }
        //-----------

        if (cubeCoreNum - startCoreId <= validNum) {
            baseIdx = baseIdx + cubeCoreNum - startCoreId;
            if ((s1oDimIdx + cubeCoreNum - startCoreId) < s1Outer) {
                s1oDimIdx = s1oDimIdx + cubeCoreNum - startCoreId;
            } else {
                UpdateIndex();
            }
            return true;
        } else {
            baseIdx += (s1Outer - s1oDimIdx);
            startCoreId += validNum;
            UpdateIndex();
            return false;
        }
    }

    __aicore__ inline int64_t InputOffset(const FagTensorStrides& strides, const DBParams& task, bool isQ)
    {
        int64_t token = isQ ? task.s1oIdx * s1CvInner : task.s2oIdx * s2CvInner;
        int64_t batchOffset = task.bIdx * strides.batch;
        if constexpr (INPUT_LAYOUT == TND) {
            batchOffset = 0;
            token += isQ ? task.qSequenceStart : task.kvSequenceStart;
        }
        const int64_t head = isQ ? task.n2Idx * g + task.gIdx : task.n2Idx;
        return batchOffset + token * strides.sequence + head * strides.head;
    }

#ifdef FAG_KV_OWNER_PAIR
    bool retainScoreSlots{false};
    bool reuseScoreSlots{false};
#else
    static constexpr bool retainScoreSlots = false;
    static constexpr bool reuseScoreSlots = false;
#endif
    __aicore__ inline void ComputeMM1(DBParams& dbParam)
    {
        pingpongIdx = dbParam.taskId % GM_DOUBLE_BUFFER;
        dbParam.actualS1Len = s1;
        dbParam.actualS2Len = s2;
        dbParam.s1Stride = 0;
        dbParam.s2Stride = 0;

        int64_t taskActualSeqQlen = cachedActualSeqQlen;
        int64_t taskActualSeqKvlen = cachedActualSeqKvlen;
        if constexpr (INPUT_LAYOUT == TND) {
            // Lengths from the batch-once cache; offsets read per task like the forward.
            // The first task of each core is computed only after CalcValidBlock has walked
            // through all batches, so the cache then belongs to the LAST batch, not the
            // task's batch. Fall back to the task's own lengths in that case.
            if (static_cast<uint32_t>(dbParam.bIdx) != cachedBatch) {
                int32_t qlen = 0;
                int32_t kvlen = 0;
                GetSeqQlenKvlenByBidx(dbParam.bIdx, qlen, kvlen);
                taskActualSeqQlen = qlen;
                taskActualSeqKvlen = kvlen;
            }
            dbParam.actualS1Len = taskActualSeqQlen;
            dbParam.actualS2Len = taskActualSeqKvlen;
            // Cube1 and the later dQ/dK/dV matmuls consume the same packed sequence starts.
            int64_t qStart = 0;
            int64_t kvStart = 0;
#ifdef FAG_KV_OWNER_PAIR
            qStart = dbParam.qSequenceStart;
            kvStart = dbParam.kvSequenceStart;
#else
            if (dbParam.bIdx > 0) {
                qStart = ((__gm__ int32_t*)actual_seq_qlen_addr)[dbParam.bIdx - 1];
                kvStart = ((__gm__ int32_t*)actual_seq_kvlen_addr)[dbParam.bIdx - 1];
            }
            dbParam.qSequenceStart = qStart;
            dbParam.kvSequenceStart = kvStart;
#endif
            dbParam.aTensorOffsetCv =
                (((qStart + dbParam.s1oIdx * s1CvInner) * n2 + dbParam.n2Idx) * g + dbParam.gIdx) * d;
            dbParam.bTensorOffsetCv = ((kvStart + dbParam.s2oIdx * s2CvInner) * n2 + dbParam.n2Idx) * d;
            dbParam.s1Stride = n2 * g * d;
            dbParam.s2Stride = n2 * d;
        } else {
            dbParam.aTensorOffsetCv =
                (((dbParam.bIdx * s1 + dbParam.s1oIdx * s1CvInner) * n2 + dbParam.n2Idx) * g + dbParam.gIdx) * d;
            dbParam.bTensorOffsetCv = ((dbParam.bIdx * s2 + dbParam.s2oIdx * s2CvInner) * n2 + dbParam.n2Idx) * d;
            dbParam.s1Stride = n2 * g * d;
            dbParam.s2Stride = n2 * d;
        }

#if defined(FAG_KV_OWNER_PAIR) || defined(FAG_DENSE_PIPE)
        // Store 512 consecutive tokens of each head together for FIX.
        if constexpr (DTEMPLATETYPE == DTemplateType::Aligned128 || DTEMPLATETYPE == DTemplateType::Aligned256) {
            const int64_t qRow = dbParam.aTensorOffsetCv / dbParam.s1Stride;
            const int64_t kRow = dbParam.bTensorOffsetCv / dbParam.s2Stride;
            dbParam.aTensorOffsetCv = ((qRow / 512 * n2 * g + dbParam.n2Idx * g + dbParam.gIdx) * 512 + qRow % 512) * d;
            dbParam.bTensorOffsetCv = ((kRow / 512 * n2 + dbParam.n2Idx) * 512 + kRow % 512) * d;
            dbParam.s1Stride = d;
            dbParam.s2Stride = d;
        }

#endif
#ifdef FAG_KV_OWNER_PAIR
        ComputeMM1Cube1Tscm(dbParam);
        return;
#else
        // D=128: Cube1 TSCM (DataCopy / Mmad / Fixpipe) for C0-aligned tiles.
        // D=192/256 require K-split L0C accumulation; keep them on Catlass
        // BlockMmad to avoid non-deterministic K-partial accumulation races.
        // D=64, small tiles, and NonAligned / MLA also use the Catlass fallback.
        if constexpr (DTEMPLATETYPE == DTemplateType::Aligned128) {
            // L1 A/B hold 512 rows. A larger tile falls back to Catlass.
            constexpr int32_t tscmMaxExtend = 512;
            bool tscmSafe = dbParam.s1CvExtend >= static_cast<int32_t>(C0_SIZE) &&
                            dbParam.s2CvExtend >= static_cast<int32_t>(C0_SIZE) &&
                            dbParam.s1CvExtend <= tscmMaxExtend && dbParam.s2CvExtend <= tscmMaxExtend;
            if constexpr (INPUT_LAYOUT == TND) {
                // Q-longer-than-K varlen batches can contain a fully masked causal
                // prefix. Use the fallback for this TND shape class because TSCM
                // can trigger a VEC/CUBE L0C conflict on these tasks.
                tscmSafe = tscmSafe && dbParam.s1CvExtend > C0_SIZE && taskActualSeqQlen <= taskActualSeqKvlen;
            }
            tscmSafe = tscmSafe && dbParam.s1CvExtend <= 512 && dbParam.s2CvExtend <= 512;
            if constexpr (INPUT_LAYOUT != TND && IS_ATTEN_MASK) {
                tscmSafe = tscmSafe && s1 <= s2;
            }
            if (tscmSafe) {
                ComputeMM1Cube1Tscm(dbParam);
                return;
            }
        }

#endif
        int64_t s1_size = dbParam.actualS1Len;

        // dy * v: align offsets to value_d.
        int64_t specify_for_v_aTensorOffsetCv = InputOffset(inputStrides.dout, dbParam, true);
        int64_t specify_for_v_bTensorOffsetCv = InputOffset(inputStrides.v, dbParam, false);
        int64_t specify_for_v_s1Stride = inputStrides.dout.sequence;
        int64_t specify_for_v_s2Stride = inputStrides.v.sequence;

        auto* slots = USE_MLA_CUBE_SLOTS ? &mlaCubeSlots : nullptr;

        // mm-dyv
        GemmCoord actualBlockShape1(dbParam.s1CvExtend, dbParam.s2CvExtend, value_d);
        LayoutA layoutA1{actualBlockShape1.m(), actualBlockShape1.k(), specify_for_v_s1Stride};
        LayoutB layoutB1{actualBlockShape1.k(), actualBlockShape1.n(),
                         specify_for_v_s2Stride}; // ColumnMajor shape=(d,s2)  stride=n2*g*d
        LayoutC layoutC1{actualBlockShape1.m(), actualBlockShape1.n(), dbParam.s2CvExtendAlign};

        {
            BlockMmad blockMmadDyV(resource);
            blockMmadDyV(dxGm[specify_for_v_aTensorOffsetCv], layoutA1, valueGm[specify_for_v_bTensorOffsetCv],
                         layoutB1, mm1WorkspaceGm[pingpongIdx * cubeBaseMN], layoutC1, actualBlockShape1, true,
                         !shortHeadSchedule && !USE_MLA_CUBE_SLOTS, mm1IsNZOut, slots);
        }

        // NZ calls leave free-slot events for the next GEMM to consume.
        if (!shortHeadSchedule && !USE_MLA_CUBE_SLOTS) {
            AscendC::PipeBarrier<PIPE_MTE3>();
        }

        // mm-qk
        GemmCoord actualBlockShape(dbParam.s1CvExtend, dbParam.s2CvExtend, d);
        LayoutA layoutA{actualBlockShape.m(), actualBlockShape.k(), inputStrides.q.sequence};
        LayoutB layoutB{actualBlockShape.k(), actualBlockShape.n(), inputStrides.k.sequence};
        LayoutC layoutC{actualBlockShape.m(), actualBlockShape.n(), dbParam.s2CvExtendAlign};
        BlockMmad blockMmadQk(resource);
        blockMmadQk(queryGm[InputOffset(inputStrides.q, dbParam, true)], layoutA,
                    keyGm[InputOffset(inputStrides.k, dbParam, false)], layoutB,
                    mm2WorkspaceGm[pingpongIdx * cubeBaseMN], layoutC, actualBlockShape,
                    !shortHeadSchedule && !USE_MLA_CUBE_SLOTS, true, mm1IsNZOut, slots);
    }

    __aicore__ inline void ComputeMMDqkv(DBParams& dbParam, int64_t nextBlockId)
    {
        auto* slots = USE_MLA_CUBE_SLOTS ? &mlaCubeSlots : nullptr;
        pingpongIdx = dbParam.taskId % GM_DOUBLE_BUFFER;
        const bool accumulateDq = !shortHeadSchedule;
        const bool accumulateKv = !shortHeadSchedule || dbParam.s1oIdx != 0;
        // Earlier Q blocks initialized only this causal K prefix. New K rows
        // must use ordinary stores when the pre-zero stage is omitted.
        const uint32_t atomicKvRows = shortOwnedWrite ? static_cast<uint32_t>(dbParam.s1oIdx * s1CvInner) : 0xffffffffU;
        int64_t dqOffset = 0;
        int64_t dqRopeOffset = 0;
        int64_t dkvOffset = 0;
        int64_t dkRopeOffset = 0;
        int64_t dvOffset = 0;
        // 默认ND
        dqOffset = dbParam.aTensorOffsetCv;
        dkvOffset = dbParam.bTensorOffsetCv;
        dvOffset = dbParam.bTensorOffsetCv / d * value_d;

        int64_t dqKc = dbParam.s1Stride;
        int64_t dkvKc = dbParam.s2Stride;
        int64_t dvKc = dbParam.s2Stride / d * value_d;
        int64_t s1_size = dbParam.actualS1Len;

        int64_t s2_size = dbParam.s2CvExtendAlign * DTYPE_FACTOR;
        const uint32_t nzColumnRows = mm1IsNZOut ? dbParam.s1CvExtendAlign * DTYPE_FACTOR : 0;
        int64_t dvOutMStride = dbParam.actualS2Len;

        // mm4 切分s1
        constexpr int32_t s1SliceSize = S_SPLITT_SIZE;
        int32_t s1SliceNum = (dbParam.s1CvExtend + s1SliceSize - 1) / s1SliceSize;
        int32_t s1SliceTail = dbParam.s1CvExtend - (s1SliceNum - 1) * s1SliceSize;

        // mm3 切分s2
        constexpr int32_t s2SliceSize = S_SPLITT_SIZE;
        int32_t s2SliceNum = (dbParam.s2CvExtend + s2SliceSize - 1) / s2SliceSize;
        int32_t s2SliceTail = dbParam.s2CvExtend - (s2SliceNum - 1) * s2SliceSize;

        // m是s1方向的循环
        uint32_t mSplitSize = MMAD_BASE_SIZE;
        uint32_t mLoops = (dbParam.s1CvExtend + mSplitSize - 1) / mSplitSize;
        uint32_t mTail = dbParam.s1CvExtend - (mLoops - 1) * mSplitSize;
        uint32_t subMSizeAct = mSplitSize;
        uint32_t subMSizeActAlign = CeilDiv(subMSizeAct, C0_SIZE) * C0_SIZE;

        // n 是s2方向的循环
        uint32_t nSplitSize = MMAD_BASE_SIZE;
        uint32_t nLoops = (dbParam.s2CvExtend + nSplitSize - 1) / nSplitSize;
        uint32_t nTail = dbParam.s2CvExtend - (nLoops - 1) * nSplitSize;
        uint32_t subNSizeAct = nSplitSize;
        uint32_t subNSizeActAlign = CeilDiv(subNSizeAct, C0_SIZE) * C0_SIZE;

        // d方向循环
        uint32_t dSplitSize = MMAD_BASE_SIZE;
        uint32_t dLoops = (d + dSplitSize - 1) / dSplitSize;
        uint32_t dTail = d - (dLoops - 1) * dSplitSize;
        uint32_t subDSizeAct = dSplitSize;
        uint32_t subDSizeActAlign = CeilDiv(subDSizeAct, C0_SIZE) * C0_SIZE;

        // value_d方向循环
        uint32_t valueDLoops = (value_d + dSplitSize - 1) / dSplitSize;
        uint32_t valueDTail = value_d - (valueDLoops - 1) * dSplitSize;
        uint32_t gmBaseBlockOffset = 0;

        // ///////////////////////////////////////////////////////////////
        // Matmul3 dq
        // ///////////////////////////////////////////////////////////////
        // // left [B, N2, G, S1, s2] right [B, N2, 1, S2, D] output [B, N2, G, S1, D]
        GemmCoord actualBlockShape1(dbParam.s1CvExtend, d, dbParam.s2CvExtend);
        LayoutA2 layoutA1{actualBlockShape1.m(), actualBlockShape1.k(), s2_size};
        LayoutB2 layoutB1{actualBlockShape1.k(), actualBlockShape1.n(), inputStrides.k.sequence};
        LayoutC2 layoutC1{actualBlockShape1.m(), actualBlockShape1.n(), dqKc};
        if constexpr (DTEMPLATETYPE == DTemplateType::Mla192Dv128) {
            {
                BlockMmad2 blockMmad2(resource);
                blockMmad2(mulWorkSpaceGm[pingpongIdx * cubeBaseMN * 2],
                           keyGm[InputOffset(inputStrides.k, dbParam, false)], dqWorkSpaceGm[dqOffset], layoutA1,
                           layoutB1, layoutC1, actualBlockShape1, accumulateDq, 0xffffffffU, true, false, nzColumnRows,
                           slots);
            }

            // NZ calls share the same physical slots and free-slot events.
            if (!USE_MLA_CUBE_SLOTS) {
                AscendC::PipeBarrier<PIPE_MTE3>();
            }

        } else {
            if (!blockMmad2Inited) {
                blockMmad2Persist.Init(resource, 0, 0);
                blockMmad2Inited = true;
            }
            // dq @ eventIdStart=0; causal atomic prefix applies to dk/dv only.
            blockMmad2Persist(mulWorkSpaceGm[pingpongIdx * cubeBaseMN * 2],
                              keyGm[InputOffset(inputStrides.k, dbParam, false)], dqWorkSpaceGm[dqOffset], layoutA1,
                              layoutB1, layoutC1, actualBlockShape1, accumulateDq, 0xffffffffU, true);
            if (DsLoEnabled()) {
                // dq += lo·K：lo 分量以原子累加方式叠到 hi 的结果上。
                blockMmad2Persist(dsLoWorkSpaceGm[pingpongIdx * DsLoStride()],
                                  keyGm[InputOffset(inputStrides.k, dbParam, false)], dqWorkSpaceGm[dqOffset], layoutA1,
                                  layoutB1, layoutC1, actualBlockShape1, true, 0xffffffffU, true);
            }

            // dk/dv share BlockMmad3 @ eventIdStart=4 (disjoint from sdp 0+).
            (void)nextBlockId;
            if (!blockMmad3Inited) {
                blockMmad3Persist.Init(resource, 0, 4);
                blockMmad3Inited = true;
            }
            // Matmul4 dk — sync=false; dv waits FIX_M after GM→L1B.
        }
        GemmCoord actualBlockShape2(dbParam.s2CvExtend, d, dbParam.s1CvExtend);
        LayoutA3 layoutA2{actualBlockShape2.m(), actualBlockShape2.k(),
                          s2_size}; // ColumnMajor origin shape=(s2,s1), stride=s2
        LayoutB3 layoutB2{actualBlockShape2.k(), actualBlockShape2.n(), inputStrides.q.sequence};
        LayoutC3 layoutC2{actualBlockShape2.m(), actualBlockShape2.n(), dkvKc};
        if constexpr (DTEMPLATETYPE == DTemplateType::Mla192Dv128) {
            BlockMmad3 blockMmad3(resource, 0, 4);
            blockMmad3(mulWorkSpaceGm[pingpongIdx * cubeBaseMN * 2],
                       queryGm[InputOffset(inputStrides.q, dbParam, true)], dkWorkSpaceGm[dkvOffset], layoutA2,
                       layoutB2, layoutC2, actualBlockShape2, accumulateKv, atomicKvRows, true, false, nzColumnRows,
                       slots);

            if (!USE_MLA_CUBE_SLOTS) {
                AscendC::PipeBarrier<PIPE_MTE3>();
            }

        } else {
            blockMmad3Persist(mulWorkSpaceGm[pingpongIdx * cubeBaseMN * 2],
                              queryGm[InputOffset(inputStrides.q, dbParam, true)], dkWorkSpaceGm[dkvOffset], layoutA2,
                              layoutB2, layoutC2, actualBlockShape2, accumulateKv, atomicKvRows, false);
            if (DsLoEnabled()) {
                // dk += lo^T·Q
                blockMmad3Persist(dsLoWorkSpaceGm[pingpongIdx * DsLoStride()],
                                  queryGm[InputOffset(inputStrides.q, dbParam, true)], dkWorkSpaceGm[dkvOffset],
                                  layoutA2, layoutB2, layoutC2, actualBlockShape2, true, atomicKvRows, false);
            }

            // Matmul5 dv
        }
        GemmCoord actualBlockShape3(dbParam.s2CvExtend, value_d, dbParam.s1CvExtend);
        LayoutA3 layoutA3{actualBlockShape3.m(), actualBlockShape3.k(), s2_size};
        LayoutB3 layoutB3{actualBlockShape3.k(), actualBlockShape3.n(), inputStrides.dout.sequence};
        LayoutC3 layoutC3{actualBlockShape3.m(), actualBlockShape3.n(), dvKc};
        if constexpr (DTEMPLATETYPE == DTemplateType::Mla192Dv128) {
            BlockMmad3 blockMmad3(resource, 0, 4);
            blockMmad3(dropWorkSpaceGm[pingpongIdx * cubeBaseMN * 2],
                       dxGm[InputOffset(inputStrides.dout, dbParam, true)], dvWorkSpaceGm[dvOffset], layoutA3, layoutB3,
                       layoutC3, actualBlockShape3, accumulateKv, atomicKvRows, true, false, nzColumnRows, slots);
        } else {
            // dv: sync=true so the last fixpipe drains before return.
            blockMmad3Persist(dropWorkSpaceGm[pingpongIdx * cubeBaseMN * 2],
                              dxGm[InputOffset(inputStrides.dout, dbParam, true)], dvWorkSpaceGm[dvOffset], layoutA3,
                              layoutB3, layoutC3, actualBlockShape3, accumulateKv, atomicKvRows, true);
        }
    }

    __aicore__ inline void DTMComputeMMDqkv(DBParams& dbParam, int64_t nextBlockId)
    {
        // MM1/P: DB_NUM pingpong; DTM partials: GM_DTM_BUFFER.
        pingpongIdx = dbParam.taskId % GM_DOUBLE_BUFFER;
        const uint32_t dtmPing = dbParam.taskId % GM_DTM_BUFFER;
        int64_t dqOffset = 0;
        int64_t dqRopeOffset = 0;
        int64_t dkvOffset = 0;
        int64_t dkRopeOffset = 0;
        int64_t dvOffset = 0;
        int64_t dqOrgN = 0;
        dqOffset = dbParam.aTensorOffsetCv;
        dkvOffset = dbParam.bTensorOffsetCv;
        dvOffset = dbParam.bTensorOffsetCv / d * value_d;

        int64_t dqKc = dbParam.s1Stride;
        int64_t dkvKc = dbParam.s2Stride;
        int64_t dvKc = dbParam.s2Stride / d * value_d;
        int64_t dqOutMStride = dbParam.actualS1Len;
        int64_t dkvOutMStride = dbParam.actualS2Len;
        int64_t dvOutMStride = dbParam.actualS2Len;
        if (dbParam.dqGroupId[cCubeBlockIdx] != OUTIDX) {
            dqOffset = dtmPing * cubeCoreNum * s1CvInner * dAlign + cCubeBlockIdx * s1CvInner * dAlign;
            dqKc = d;
            dqOutMStride = dbParam.s1CvExtend;
        }
        if (dbParam.kvGroupId[cCubeBlockIdx] != OUTIDX) {
            dkvOffset = dtmPing * cubeCoreNum * s2CvInner * dAlign + cCubeBlockIdx * s2CvInner * dAlign;
            dvOffset = dtmPing * cubeCoreNum * s2CvInner * value_dAlign + cCubeBlockIdx * s2CvInner * value_dAlign;
            dkvKc = d;
            dvKc = value_d;
            dkvOutMStride = dbParam.s2CvExtend;
            dvOutMStride = dbParam.s2CvExtend;
        }

        int64_t s1_size = dbParam.actualS1Len;
        int64_t s2_size = dbParam.s2CvExtendAlign * DTYPE_FACTOR;

        ///////////////////////////////////////////////////////////////
        // Matmul3 dq — sync=true; AIV DtmAdd reads after SyncAll.
        ///////////////////////////////////////////////////////////////
        // left [B, N2, G, S1, s2] right [B, N2, 1, S2, D] output [B, N2, G, S1, D]
        GemmCoord actualBlockShape1(dbParam.s1CvExtend, d, dbParam.s2CvExtend);
        LayoutA2 layoutA1{actualBlockShape1.m(), actualBlockShape1.k(), s2_size};
        LayoutB2 layoutB1{actualBlockShape1.k(), actualBlockShape1.n(), inputStrides.k.sequence};
        LayoutC2 layoutC1{actualBlockShape1.m(), actualBlockShape1.n(), dqKc};
        if (!blockMmad2Inited) {
            blockMmad2Persist.Init(resource, 0, 0);
            blockMmad2Inited = true;
        }
        if (dbParam.dqGroupId[cCubeBlockIdx] == OUTIDX) {
            blockMmad2Persist(mulWorkSpaceGm[pingpongIdx * cubeBaseMN * 2],
                              keyGm[InputOffset(inputStrides.k, dbParam, false)], dqWorkSpaceGm[dqOffset], layoutA1,
                              layoutB1, layoutC1, actualBlockShape1, false, 0xffffffffU, true);
        } else {
            blockMmad2Persist(mulWorkSpaceGm[pingpongIdx * cubeBaseMN * 2],
                              keyGm[InputOffset(inputStrides.k, dbParam, false)], dqDtmWsGm[dqOffset], layoutA1,
                              layoutB1, layoutC1, actualBlockShape1, false, 0xffffffffU, true);
        }
        if (DsLoEnabled()) {
            // dq += lo·K（部分和与直接写出落在同一目标上，lo 以累加方式叠到 hi 的结果上）。
            blockMmad2Persist(
                dsLoWorkSpaceGm[pingpongIdx * DsLoStride()], keyGm[InputOffset(inputStrides.k, dbParam, false)],
                dbParam.dqGroupId[cCubeBlockIdx] == OUTIDX ? dqWorkSpaceGm[dqOffset] : dqDtmWsGm[dqOffset], layoutA1,
                layoutB1, layoutC1, actualBlockShape1, true, 0xffffffffU, true);
        }

        if (!blockMmad3Inited) {
            blockMmad3Persist.Init(resource, 0, 4);
            blockMmad3Inited = true;
        }

        ///////////////////////////////////////////////////////////////
        // Matmul4 dk
        ///////////////////////////////////////////////////////////////
        // left [B, N2, G, S1, S2] right [B, N2, 1, S1, D] output [B, N2, G, S2, D]
        GemmCoord actualBlockShape2(dbParam.s2CvExtend, d, dbParam.s1CvExtend);
        LayoutA3 layoutA2{actualBlockShape2.m(), actualBlockShape2.k(), s2_size};
        LayoutB3 layoutB2{actualBlockShape2.k(), actualBlockShape2.n(), inputStrides.q.sequence};
        LayoutC3 layoutC2{actualBlockShape2.m(), actualBlockShape2.n(), dkvKc};
        if (dbParam.kvGroupId[cCubeBlockIdx] == OUTIDX) {
            blockMmad3Persist(mulWorkSpaceGm[pingpongIdx * cubeBaseMN * 2],
                              queryGm[InputOffset(inputStrides.q, dbParam, true)], dkWorkSpaceGm[dkvOffset], layoutA2,
                              layoutB2, layoutC2, actualBlockShape2, false, 0xffffffffU, true);
        } else {
            blockMmad3Persist(mulWorkSpaceGm[pingpongIdx * cubeBaseMN * 2],
                              queryGm[InputOffset(inputStrides.q, dbParam, true)], dkDtmWsGm[dkvOffset], layoutA2,
                              layoutB2, layoutC2, actualBlockShape2, false, 0xffffffffU, true);
        }
        if (DsLoEnabled()) {
            // dk += lo^T·Q
            blockMmad3Persist(
                dsLoWorkSpaceGm[pingpongIdx * DsLoStride()], queryGm[InputOffset(inputStrides.q, dbParam, true)],
                dbParam.kvGroupId[cCubeBlockIdx] == OUTIDX ? dkWorkSpaceGm[dkvOffset] : dkDtmWsGm[dkvOffset], layoutA2,
                layoutB2, layoutC2, actualBlockShape2, true, 0xffffffffU, true);
        }

        ///////////////////////////////////////////////////////////////
        // Matmul5 dv — sync=true before CrossCoreSetFlag.
        ///////////////////////////////////////////////////////////////
        // left [B, N2, G, S1, S2] right [B, N2, G, S1, D2] output [B, N2, 1, S2, D2]
        GemmCoord actualBlockShape3(dbParam.s2CvExtend, value_d, dbParam.s1CvExtend);
        LayoutA3 layoutA3{actualBlockShape3.m(), actualBlockShape3.k(), s2_size};
        LayoutB3 layoutB3{actualBlockShape3.k(), actualBlockShape3.n(), inputStrides.dout.sequence};
        LayoutC3 layoutC3{actualBlockShape3.m(), actualBlockShape3.n(), dvKc};
        if (dbParam.kvGroupId[cCubeBlockIdx] == OUTIDX) {
            blockMmad3Persist(dropWorkSpaceGm[pingpongIdx * cubeBaseMN * 2],
                              dxGm[InputOffset(inputStrides.dout, dbParam, true)], dvWorkSpaceGm[dvOffset], layoutA3,
                              layoutB3, layoutC3, actualBlockShape3, false, 0xffffffffU, true);
        } else {
            blockMmad3Persist(dropWorkSpaceGm[pingpongIdx * cubeBaseMN * 2],
                              dxGm[InputOffset(inputStrides.dout, dbParam, true)], dvDtmWsGm[dvOffset], layoutA3,
                              layoutB3, layoutC3, actualBlockShape3, false, 0xffffffffU, true);
        }
        (void)nextBlockId;
    }

#ifdef FAG_KV_OWNER_PAIR
    // The host limits the paired TND path to at most eight fully tiled sequences.
    int64_t batchPairs[8]{};
    int64_t firstPair[8]{};
    int64_t batchStart[8]{};
    int64_t batchTiles[8]{};
    int64_t activeBatch{0};

    __aicore__ inline int64_t BuildPairRanges()
    {
        int64_t total = 0;
        int64_t start = 0;
        for (int64_t i = 0; i < b; ++i) {
            const int64_t end = ((__gm__ int32_t*)actual_seq_qlen_addr)[i];
            const int64_t tiles = (end - start) / s2CvInner;
            // Split the cumulative pair count so rounding errors do not accumulate
            // on the same cores across sequences of different lengths.
            const int64_t count = n2 * g * tiles * tiles;
            const int64_t rotation = total % cubeCoreNum;
            const int64_t rank = (cCubeBlockIdx + cubeCoreNum - rotation) % cubeCoreNum;
            const int64_t extra = count % cubeCoreNum;
            firstPair[i] = rank * (count / cubeCoreNum) + (rank < extra ? rank : extra);
            total += count;
            batchPairs[i] = (total + cubeCoreNum - 1 - cCubeBlockIdx) / cubeCoreNum;
            batchStart[i] = start;
            batchTiles[i] = tiles;
            start = end;
        }
        return batchPairs[b - 1];
    }

    __aicore__ inline void OwnedPairTask(DBParams& task, int64_t pair, int64_t lane)
    {
        const int64_t pairsPerHead = s1Outer / 2;
        const int64_t localHead = pair / pairsPerHead;
        task.qSequenceStart = 0;
        task.kvSequenceStart = 0;
        if (INPUT_LAYOUT == TND && b > 1) {
            while (pair >= batchPairs[activeBatch])
                ++activeBatch;
            const int64_t local = firstPair[activeBatch] + pair - (activeBatch == 0 ? 0 : batchPairs[activeBatch - 1]);
            const int64_t tiles = batchTiles[activeBatch];
            const int64_t idx = local / tiles;
            task.bIdx = activeBatch;
            task.qSequenceStart = task.kvSequenceStart = batchStart[activeBatch];
            task.n2Idx = idx / tiles / g;
            task.gIdx = idx % g;
            task.s2oIdx = idx / g % tiles;
            task.s1oIdx = 2 * (local % tiles) + lane;
        } else if (UseHeadRanges()) {
            // Keep adjacent query heads of a KV tile together to reuse K across heads.
            const int64_t head = HeadStart(cCubeBlockIdx) + localHead;
            task.bIdx = 0;
            task.n2Idx = (head / g) % n2;
            task.s2oIdx = head / (g * n2);
            task.gIdx = head % g;
            task.s1oIdx = 2 * (pair % pairsPerHead) + lane;
        } else {
            // Stripe one batch across cores for L2 locality. Stagger atomic dQ writes.
            const int64_t index = cCubeBlockIdx + localHead * cubeCoreNum;
            const int64_t head = index / s2Outer;
            task.bIdx = head / (n2 * g);
            task.n2Idx = (head / g) % n2;
            task.s2oIdx = index % s2Outer;
            task.gIdx = head % g;
            task.s1oIdx = 2 * ((pair + cCubeBlockIdx) % pairsPerHead) + lane;
        }
        task.s1CvExtend = s1CvInner;
        task.s2CvExtend = s2CvInner;
        task.s1CvExtendAlign = s1CvInner;
        task.s2CvExtendAlign = s2CvInner;
        task.blockId = (((task.n2Idx * g + task.gIdx) * s2Outer + task.s2oIdx) * s1Outer + task.s1oIdx);
        task.taskId = 2 * pair + lane;
    }

    __aicore__ inline bool UseHeadRanges() const
    {
        // Stripe wide GQA groups across KV tiles to share Q across cores.
        return b == 1 && !(INPUT_LAYOUT == BSND && g == 16);
    }

    __aicore__ inline int64_t HeadStart(int64_t core) const
    {
        return core * n2 * s2Outer * g / cubeCoreNum;
    }

    __aicore__ inline int64_t OwnedPairCount()
    {
        if (INPUT_LAYOUT == TND && b > 1)
            return BuildPairRanges();
        const int64_t tasks = b * n2 * g * s2Outer;
        const int64_t heads = UseHeadRanges() ? HeadStart(cCubeBlockIdx + 1) - HeadStart(cCubeBlockIdx)
                                              : (tasks + cubeCoreNum - 1 - cCubeBlockIdx) / cubeCoreNum;
        return heads * (s1Outer / 2);
    }

    __aicore__ inline void ComputeOwnedDq(const DBParams& task, bool reuseK, bool sync)
    {
        constexpr uint32_t allRows = 0xffffffffU;
        const GemmCoord shape(task.s1CvExtend, d, task.s2CvExtend);
        const LayoutA2 a{shape.m(), shape.k(), task.s2CvExtendAlign * DTYPE_FACTOR};
        const LayoutB2 bLayout{shape.k(), shape.n(), inputStrides.k.sequence};
        const LayoutC2 c{shape.m(), shape.n(), task.s1Stride};
        blockMmad2Persist.ReuseRightL1(reuseK);
        blockMmad2Persist(mulWorkSpaceGm[(task.taskId % GM_DOUBLE_BUFFER) * cubeBaseMN * 2],
                          keyGm[InputOffset(inputStrides.k, task, false)], dqWorkSpaceGm[task.aTensorOffsetCv], a,
                          bLayout, c, shape, true, allRows, sync);
        ownedKBatch = task.bIdx;
        ownedKHead = task.n2Idx;
        ownedKTile = task.s2oIdx;
    }

    __aicore__ inline void ComputeOwnedKvPair(const DBParams& first)
    {
        constexpr uint32_t allRows = 0xffffffffU;
        const bool add = true; // KV tiles now have multiple producers. The vector prologue zeroes dK and dV.
        const bool batchL0A = d == 128 && first.s1CvExtend == 256 && first.s2CvExtend == 512;
        const GemmCoord shape(first.s2CvExtend, d, first.s1CvExtend * 2);
        const LayoutA3 a{shape.m(), shape.k(), first.s2CvExtendAlign * DTYPE_FACTOR};
        const LayoutB3 qLayout{shape.k(), shape.n(), inputStrides.q.sequence};
        const LayoutB3 doLayout{shape.k(), shape.n(), inputStrides.dout.sequence};
        const LayoutC3 c{shape.m(), shape.n(), first.s2Stride};
        const int64_t slot0 = first.taskId % GM_DOUBLE_BUFFER;
        const int64_t slot1 = (first.taskId + 1) % GM_DOUBLE_BUFFER;
        blockMmad3Persist.SetPairedA(mulWorkSpaceGm[slot1 * cubeBaseMN * 2]);
        blockMmad3Persist(mulWorkSpaceGm[slot0 * cubeBaseMN * 2], queryGm[InputOffset(inputStrides.q, first, true)],
                          dkWorkSpaceGm[first.bTensorOffsetCv], a, qLayout, c, shape, add, allRows, false, batchL0A);
        blockMmad3Persist.SetPairedA(dropWorkSpaceGm[slot1 * cubeBaseMN * 2]);
        blockMmad3Persist(dropWorkSpaceGm[slot0 * cubeBaseMN * 2], dxGm[InputOffset(inputStrides.dout, first, true)],
                          dvWorkSpaceGm[first.bTensorOffsetCv], a, doLayout, c, shape, add, allRows, true, batchL0A);
        blockMmad3Persist.ClearPairedA();
    }

    __aicore__ inline void RunOwnedCube()
    {
        blockMmad2Persist.Init(resource, 0, 0);
        blockMmad3Persist.Init(resource, 0, 4);
        const int64_t pairs = OwnedPairCount();
        OwnedPairTask(dbParams[0], 0, 0);
        ComputeMM1(dbParams[0]);
        AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C1_V1_FLAG[0]);
        for (int64_t pair = 0; pair < pairs; ++pair) {
            const int64_t slot0 = (2 * pair) % GM_DOUBLE_BUFFER;
            const int64_t slot1 = (2 * pair + 1) % GM_DOUBLE_BUFFER;
            // The third slot holds the first Q tile of the next pair.
            const int64_t nextSlot = (2 * pair + 2) % GM_DOUBLE_BUFFER;
            auto& first = dbParams[slot0];
            auto& second = dbParams[slot1];
            OwnedPairTask(second, pair, 1);
            retainScoreSlots = pair + 1 < pairs;
            ComputeMM1(second);
            AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C1_V1_FLAG[slot1]);
            if (pair + 1 < pairs) {
                auto& next = dbParams[nextSlot];
                OwnedPairTask(next, pair + 1, 0);
                reuseScoreSlots = true;
                retainScoreSlots = false;
                ComputeMM1(next);
                reuseScoreSlots = false;
                AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C1_V1_FLAG[nextSlot]);
            }
            // Leave the first dQ FIX write in flight. The second dQ drains it before dK/dV reuse L1/L0.
            AscendC::CrossCoreWaitFlag(SYNC_V1_C2_FLAG[slot0]);
            const bool reuseK = ownedKBatch == first.bIdx && ownedKHead == first.n2Idx && ownedKTile == first.s2oIdx;
            blockMmad2Persist.StageRight(queryGm[InputOffset(inputStrides.q, first, true)], false);
            ComputeOwnedDq(first, reuseK, false);
            AscendC::CrossCoreWaitFlag(SYNC_V1_C2_FLAG[slot1]);
            blockMmad2Persist.StageRight(dxGm[InputOffset(inputStrides.dout, first, true)], true);
            ComputeOwnedDq(second, true, true);
            ComputeOwnedKvPair(first);
        }
        blockMmad3Persist.Drain();
        AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C2_V1_FLAG[1]);
    }

    __aicore__ inline void RunOwnedVector(EpilogueFAGSabVec& epilogue)
    {
        const int64_t pairs = OwnedPairCount();
        for (int64_t pair = 0; pair < pairs; ++pair) {
            const int64_t slot0 = (2 * pair) % GM_DOUBLE_BUFFER;
            const int64_t slot1 = (2 * pair + 1) % GM_DOUBLE_BUFFER;
            OwnedPairTask(dbParams[0], pair, 0);
            OwnedPairTask(dbParams[1], pair, 1);
            AscendC::CrossCoreWaitFlag(SYNC_C1_V1_FLAG[slot0]);
            epilogue(dbParams[0]);
            AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(SYNC_V1_C2_FLAG[slot0]);
            AscendC::CrossCoreWaitFlag(SYNC_C1_V1_FLAG[slot1]);
            epilogue(dbParams[1]);
            AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(SYNC_V1_C2_FLAG[slot1]);
        }
        AscendC::CrossCoreWaitFlag(SYNC_C2_V1_FLAG[1]);
    }
#endif

    // Methods
    CATLASS_DEVICE
    FlashAttentionScoreGrad() {}

    CATLASS_DEVICE
    ~FlashAttentionScoreGrad() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(FAGKernelParams const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(FAGKernelParams const& params)
    {
        __gm__ FAGTilingData* fagTilingData = reinterpret_cast<__gm__ FAGTilingData*>(params.tiling);
        cCubeBlockIdx = AscendC::GetBlockIdx();
        cBlockIdx = cCubeBlockIdx * 2;
        Init(params, fagTilingData);
#ifdef FAG_KV_OWNER_PAIR
        RunOwnedCube();
#else
        if constexpr (USE_MLA_CUBE_SLOTS) {
            mlaCubeSlots.Initialize();
        }

        bool isFinish = false;
        int64_t startCoreId = 0;
        while (!isFinish) {
            isFinish = CalcValidBlock(blockStartIdx, startCoreId, dbParams[0]);
        }

        dbParams[0].taskId = 0;
        if (dbParams[0].blockId != -1) {
            ComputeMM1(dbParams[0]);
            AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C1_V1_FLAG[dbParams[0].taskId]);
        }

        int64_t taskId = 1;
        int8_t extraLoopNum = 1;
        if constexpr (IS_DTM == ENABLE) {
            // Depth 3: DtmAdd lags by 2 so cube partials land before reduce.
            extraLoopNum = 2;
        }
        event_t eventIdMte1ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE1_MTE2));
        while (extraLoopNum >= 0) {
            isFinish = false;
            startCoreId = 0;
            while (!isFinish) {
                isFinish = CalcValidBlock(blockStartIdx, startCoreId, dbParams[taskId % 3]);
            }
            dbParams[taskId % 3].taskId = taskId;
            if (dbParams[taskId % 3].blockId != -1) {
                ComputeMM1(dbParams[taskId % 3]);
                AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C1_V1_FLAG[dbParams[taskId % 3].taskId % 2]);
            }
            if (taskId > 0 && dbParams[(taskId - 1) % 3].blockId != -1) {
                if constexpr (IS_DTM != ENABLE) {
                    AscendC::CrossCoreWaitFlag(SYNC_V1_C2_FLAG[dbParams[(taskId - 1) % 3].taskId % 2]);
                    ComputeMMDqkv(dbParams[(taskId - 1) % 3], dbParams[(taskId) % 3].blockId);
                    if (dbParams[(taskId) % 3].blockId == -1) {
                        AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(
                            SYNC_C2_V1_FLAG[dbParams[(taskId - 1) % 3].taskId % 2]);
                    }
                }
            }

            // -----确定性计算-----
            if constexpr (IS_DTM == ENABLE) {
                if (taskId > 0 && dbParams[(taskId - 1) % 3].blockId != -1) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<int32_t>(eventIdMte1ToMte2));
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<int32_t>(eventIdMte1ToMte2));
                    CrossCoreWaitFlag(SYNC_V1_C2_FLAG[dbParams[(taskId - 1) % 3].taskId % 2]);
                    DTMComputeMMDqkv(dbParams[(taskId - 1) % 3], dbParams[(taskId) % 3].blockId);
                    CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C2_V1_FLAG[dbParams[(taskId - 1) % 3].taskId % 2]);
                }
                // For task n, AIV consumes Cube1's flag before SyncAll in
                // iteration n+1, and consumes Cube2's flag before SyncAll in
                // iteration n+2. AIC can only signal the corresponding flag
                // for task n+2 after that barrier, so two flag IDs suffice.
                // AIV starts reducing task n after the n+2 barrier, when AIC
                // can also write task n+2's partials. Those need three GM slots.
                if (taskId > 0) {
                    SyncAll();
                }
            }

            taskId++;
            if (blockStartIdx == -1) {
                extraLoopNum -= 1;
            }
        }
        if (blockMmad3Inited) {
            blockMmad3Persist.Drain();
        }
        if constexpr (USE_MLA_CUBE_SLOTS) {
            mlaCubeSlots.Finish();
        }
        // -----确定性计算，最后做一次全核同步，保证所有核的atomicAdd做完-----
        if constexpr (IS_DTM == ENABLE) {
            SyncAll();
        }
#endif
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(FAGKernelParams const& params)
    {
        cBlockIdx = AscendC::GetBlockIdx();
        cCubeBlockIdx = cBlockIdx / 2;
        cSubIdx = cBlockIdx % 2;

        __gm__ FAGTilingData* fagTilingData = reinterpret_cast<__gm__ FAGTilingData*>(params.tiling);
        Init(params, fagTilingData);

        if (!shortHeadSchedule && !shortTndTaskSchedule) {
            AscendC::TPipe pipePre;
            EpilogueFAGPre epilogueFagPre(resource, &pipePre, params.dq, params.dk, params.dv, params.drop_mask,
                                          params.workspace, params.tiling);
            epilogueFagPre();
            pipePre.Destroy();

            AscendC::TPipe pipeSoftmaxGrad;
            EpilogueFAGSfmg epilogueFagSfmg(resource, &pipeSoftmaxGrad, params.dout, params.out, params.cu_seq_qlen,
                                            params.workspace, params.tiling);
            epilogueFagSfmg();
            pipeSoftmaxGrad.Destroy();
            if constexpr (USE_ACTUAL_OUT) {
                // SFMG producers and attention tasks may own different rows.
                // Publish every AIV's dO*O reduction before any task reads it.
                AscendC::SyncAll();
            }
        } else if (!shortOwnedWrite) {
            AscendC::TPipe pipePre;
            EpilogueFAGPre epilogueFagPre(resource, &pipePre, params.dq, params.dk, params.dv, params.drop_mask,
                                          params.workspace, params.tiling);
            epilogueFagPre();
            pipePre.Destroy();
            // Padded storage keeps the original zero-before-atomic contract.
            AscendC::SyncAll();
        }

        // vector process
        int64_t taskId = 1;
        int8_t extraLoopNum = 1;
        AscendC::TPipe pipeVec;
        TBuf<> unifiedBuffer;
        EpilogueFAGSabVec epilogueFAGSabVec(
            resource, &pipeVec, params.q, params.k, params.v, params.dout, params.drop_mask, params.atten_mask,
            params.out, params.softmax_lse, params.cu_seq_qlen, params.cu_seq_kvlen, params.seqUsedQ, params.seqUsedKv,
            params.dq, params.dk, params.dv, params.alibi_slopes, params.workspace, params.tiling, unifiedBuffer);

        EpilogueFAGDtmAdd epilogueFAGDtmAdd(resource, params.cu_seq_qlen, params.cu_seq_kvlen, params.workspace,
                                            params.tiling, unifiedBuffer);

#ifdef FAG_KV_OWNER_PAIR
        AscendC::SyncAll();
        RunOwnedVector(epilogueFAGSabVec);
#else
        bool isFinish = false;
        int64_t startCoreId = 0;
        while (!isFinish) {
            isFinish = CalcValidBlock(blockStartIdx, startCoreId, dbParams[0]);
        }
        dbParams[0].taskId = 0;
        // Publish the pre-zero before any atomic task. Owned short writes skip it.
        if constexpr (INPUT_LAYOUT != TND) {
            AscendC::SyncAll();
        } else if (!shortOwnedWrite) {
            AscendC::SyncAll();
        }
        epilogueFAGSabVec.taskSfmgEnabled = shortHeadSchedule || shortTndTaskSchedule;
        epilogueFAGSabVec.singleAivTask = independentHeadStreams;
        if constexpr (IS_DTM == ENABLE) {
            extraLoopNum = 2;
        }
        while (extraLoopNum >= 0) {
            isFinish = false;
            startCoreId = 0;
            while (!isFinish) {
                isFinish = CalcValidBlock(blockStartIdx, startCoreId, dbParams[taskId % 3]);
            }

            dbParams[taskId % 3].taskId = taskId;
            if (taskId > 0 && dbParams[(taskId - 1) % 3].blockId != -1) {
                const bool ownsTask = !shortHeadSchedule || !independentHeadStreams ||
                                      dbParams[(taskId - 1) % 3].n2Idx == 2 * cCubeBlockIdx + cSubIdx;
                if ((shortHeadSchedule || shortTndTaskSchedule) && ownsTask) {
                    epilogueFAGSabVec.PrepareTaskSfmg(dbParams[(taskId - 1) % 3]);
                }
                AscendC::CrossCoreWaitFlag(SYNC_C1_V1_FLAG[dbParams[(taskId - 1) % 3].taskId % 2]);

                if (ownsTask) {
                    epilogueFAGSabVec(dbParams[(taskId - 1) % 3]);
                }
                AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(
                    SYNC_V1_C2_FLAG[dbParams[(taskId - 1) % 3].taskId % 2]);
                if constexpr (IS_DTM != ENABLE) {
                    if (dbParams[(taskId) % 3].blockId == -1) {
                        AscendC::CrossCoreWaitFlag(SYNC_C2_V1_FLAG[dbParams[(taskId - 1) % 3].taskId % 2]);
                    }
                }
            }

            if constexpr (IS_DTM == ENABLE) {
                if (taskId > 1 && dbParams[(taskId - 2) % 3].blockId != -1) {
                    CrossCoreWaitFlag(SYNC_C2_V1_FLAG[dbParams[(taskId - 2) % 3].taskId % 2]);
                }
                // Pair with AIC: barrier from taskId > 0 so Vec(0) completes
                // before MM1(2) reuses the % 2 MM1 workspace slot.
                if (taskId > 0) {
                    SyncAll();
                    if (taskId > 1) {
                        epilogueFAGDtmAdd(dbParams[(taskId - 2) % 3], dqWorkSpaceGm, dkWorkSpaceGm, dvWorkSpaceGm,
                                          dqDtmWsGm, dkDtmWsGm, dvDtmWsGm);
                    }
                }
            }
            taskId++;
            if (blockStartIdx == -1) {
                extraLoopNum -= 1;
            }
        }
#endif
        // Ensure tail cube writes finish before post.
        AscendC::SyncAll();
        pipeVec.Destroy();

        // post compute
        AscendC::TPipe pipePost;
        EpilogueFAGPost epilogueFagPost(resource, &pipePost, params.dq, params.dk, params.dv, params.workspace,
                                        params.tiling);
        epilogueFagPost();
        pipePost.Destroy();
    }

  private:
    Arch::Resource<ArchTag> resource;
    constexpr static uint64_t SYNC_MODE2 = 2;
    static constexpr uint64_t SYNC_V1_C2_FLAG[3] = {4, 5, 6};
    static constexpr uint64_t SYNC_C1_V1_FLAG[3] = {1, 2, 3};
    static constexpr uint64_t SYNC_C2_V1_FLAG[3] = {7, 8, 9};
    int64_t blockStartIdx = 0;
    bool shortHeadSchedule = false;
    bool shortOwnedWrite = false;
    bool independentHeadStreams = false;
    int64_t shortTaskCursor = 0;
    bool contiguousDenseSchedule = false;
    int64_t contiguousTaskCursor = 0;
    uint32_t raggedDenseTasks = 0;
    int64_t raggedBatchBegin = 0;
    DBParams dbParams[3];
    // base info
    int64_t bDimIdx{0};
    int64_t n2DimIdx{0};
    int64_t gDimIdx{0};
    int64_t s1oDimIdx{0};
    int64_t s2oCvDimIdx{0};

    // Batch-once per-batch cache; safe in MM1 because it runs before the next walk.
    uint32_t cachedBatch = 0xFFFFFFFFU;
    int32_t cachedActualSeqQlen = 0;
    int32_t cachedActualSeqKvlen = 0;

    // split info
    int64_t s1Outer;
    bool dsLoEnabledFlag = false; // hi/lo 拆分是否启用（Init 时按 tiling 的 s1Outer/s2Outer 固定）
    uint32_t s1CvInner;
    uint32_t s1CvTail;
    int64_t s2Outer;
    uint32_t s2CvInner;
    uint32_t s2CvTail;

    // org shape info
    FagInputStrides inputStrides;
    int64_t b;
    int64_t n2;
    int64_t g;
    int64_t s1;
    int64_t s2;
    int64_t d;
    int64_t value_d;
    int64_t dAlign;
    int64_t value_dAlign;

    uint32_t coreNum;
    uint32_t cubeCoreNum;
    uint32_t vecBlockNum;
    uint32_t cBlockIdx;
    uint32_t cCubeBlockIdx;
    uint32_t cSubIdx;

    int64_t dqOutBase{0};
    int64_t kvOutBase{0};
    int64_t dqOutIdx{0}; // bn2gs1o
    int64_t kvOutIdx{0}; // bn2s2o
    int64_t dqOutArr[24];
    int64_t kvOutArr[24];

    // optional control
    int64_t s1Token;
    int64_t s2Token;
    int64_t actualCalcS1Token;
    int64_t actualCalcS2Token;

    uint32_t pingpongIdx = 1;

    uint32_t cubeBaseMN;
    Catlass::Gemm::Block::FagMlaCubeSlots mlaCubeSlots;
    bool l1CustomMm12 = false;
    bool mm1IsNZOut = false;
    bool shortTndTaskSchedule = false;

    // Persistent dq / dk-dv mmads (Cube1 stays stack-local).
    BlockMmad2 blockMmad2Persist;
    bool blockMmad2Inited{false};
    BlockMmad3 blockMmad3Persist;
    bool blockMmad3Inited{false};

    int64_t ownedKBatch{-1};
    int64_t ownedKHead{-1};
    int64_t ownedKTile{-1};

#include "fag_common/cube1_compute_tscm.hpp"
};

// 基础模板
template <const DTemplateType DTEMPLATETYPE>
struct TypeSelector;

// d=64
template <>
struct TypeSelector<DTemplateType::Aligned64> {
    // cube1: A-tiled B-fullload (L1A ping-pong), matching D=256/128 strategy
    using DispatchPolicyCube1 = Catlass::Gemm::MmadAtlasA2FagSdp<2, 1, true>;
    using BlockTileShape = GemmShape<512, 512, 64>;
    using L1TileShapeCube1 = GemmShape<128, 512, 64>;
    using L0TileShapeCube1 = GemmShape<128, 256, 64>;

    // cube2: L1A K=256, L1A_STAGES=2.
    using DispatchPolicyCube2 = Catlass::Gemm::MmadAtlasA2FagdQKV<2, 1, true>;
    using BlockTileShapeCube2 = GemmShape<512, 64, 512>;
    using L1ATileShapeCube2 = GemmShape<128, 0, 256>;
    using L1BTileShapeCube2 = GemmShape<0, 64, 512>;
    using L0TileShapeCube2 = GemmShape<128, 64, 128>;
};

// d=128
template <>
struct TypeSelector<DTemplateType::Aligned128> {
    // cube1: A-tiled B-fullload (L1A ping-pong). D=128 MM1 takes the TSCM path;
    // this shape is the Catlass fallback if that early-return is off.
    using DispatchPolicyCube1 = Catlass::Gemm::MmadAtlasA2FagSdp<2, 1, true>;
    using BlockTileShape = GemmShape<512, 512, 128>;
    using L1TileShapeCube1 = GemmShape<128, 512, 128>;
    using L0TileShapeCube1 = GemmShape<128, 128, 128>;

    // cube2
    using DispatchPolicyCube2 = Catlass::Gemm::MmadAtlasA2FagdQKV<2, 1, true>;
    using BlockTileShapeCube2 = GemmShape<512, 128, 512>;
    using L1ATileShapeCube2 = GemmShape<128, 0, 256>;
    using L1BTileShapeCube2 = GemmShape<0, 128, 512>;
    using L0TileShapeCube2 = GemmShape<128, 128, 128>;
};

// d=192
template <>
struct TypeSelector<DTemplateType::Aligned192> {
    // MM1 uses the Catlass path (Cube1 TSCM is disabled for D > 128; see ComputeMM1).
    using DispatchPolicyCube1 = Catlass::Gemm::MmadAtlasA2FagSdp<2, 1, true>;
    using BlockTileShape = GemmShape<512, 512, 192>;
    using L1TileShapeCube1 = GemmShape<128, 512, 192>;
    using L0TileShapeCube1 = GemmShape<128, 128, 128>;
    static_assert(L1TileShapeCube1::M * L1TileShapeCube1::K * 2 * 2 +
                          L1TileShapeCube1::N * L1TileShapeCube1::K * 2 * 1 <=
                      512 * 1024,
                  "Aligned192 L1A ping-pong + B fullload must fit L1");

    // cube2: L1A K=256 (L1 tot 320KB).
    using DispatchPolicyCube2 = Catlass::Gemm::MmadAtlasA2FagdQKV<2, 1, true>;
    using BlockTileShapeCube2 = GemmShape<512, 192, 512>;
#if defined(FAG_DENSE_PIPE)
    using L1ATileShapeCube2 = GemmShape<64, 0, 256>;
#else
    using L1ATileShapeCube2 = GemmShape<128, 0, 256>;
#endif
    using L1BTileShapeCube2 = GemmShape<0, 192, 512>;
#if defined(FAG_DENSE_PIPE)
    using L0TileShapeCube2 = GemmShape<64, 192, 64>;
#else
    using L0TileShapeCube2 = GemmShape<128, 192, 64>;
#endif
};

// d=256
template <>
struct TypeSelector<DTemplateType::Aligned256> {
    // Same as Aligned192: Catlass Cube1 only (no TSCM K-split).
    using DispatchPolicyCube1 = Catlass::Gemm::MmadAtlasA2FagSdp<2, 1, true>;
    using BlockTileShape = GemmShape<512, 512, 256>;
    using L1TileShapeCube1 = GemmShape<128, 512, 256>;
    using L0TileShapeCube1 = GemmShape<128, 128, 128>;
    static_assert(L1TileShapeCube1::M * L1TileShapeCube1::K * 2 * 2 +
                          L1TileShapeCube1::N * L1TileShapeCube1::K * 2 * 1 <=
                      512 * 1024,
                  "Aligned256 L1A ping-pong + B fullload must fit L1");

    // cube2: L1A K=256 (L1 tot 384KB; align D64/128 dqkv K-tile).
    using DispatchPolicyCube2 = Catlass::Gemm::MmadAtlasA2FagdQKV<2, 1, true>;
    using BlockTileShapeCube2 = GemmShape<512, 256, 512>;
#if defined(FAG_DENSE_PIPE)
    using L1ATileShapeCube2 = GemmShape<128, 0, 512>;
#else
    using L1ATileShapeCube2 = GemmShape<128, 0, 256>;
#endif
    using L1BTileShapeCube2 = GemmShape<0, 256, 512>;
#if defined(FAG_DENSE_PIPE)
    using L0TileShapeCube2 = GemmShape<128, 128, 128>;
#else
    using L0TileShapeCube2 = GemmShape<128, 256, 64>;
#endif
};

// d=512
template <>
struct TypeSelector<DTemplateType::Aligned512> {
    // cube1：L1的N、K沿用256档，M从128加到256用满空闲L1
    using DispatchPolicyCube1 = Catlass::Gemm::MmadAtlasA2FagSdp<2, 1, true>;
    using BlockTileShape = GemmShape<512, 512, 512>;
    using L1TileShapeCube1 = GemmShape<256, 512, 256>;
    using L0TileShapeCube1 = GemmShape<128, 128, 128>;

    // cube2：沿用256档的L1/L0，kernel内按N=256切段
    using DispatchPolicyCube2 = Catlass::Gemm::MmadAtlasA2FagdQKV<2, 1, true>;
    using BlockTileShapeCube2 = GemmShape<512, 512, 512>;
    using L1ATileShapeCube2 = GemmShape<128, 0, 128>;
    using L1BTileShapeCube2 = GemmShape<0, 256, 512>;
    using L0TileShapeCube2 = GemmShape<128, 256, 64>;
};

// MLA 专用配置：Q/K head dimension 为 192，V/dOut head dimension 为 128。
// mm12 对齐参考实现 Aligned192 的 L1 搬运：B(K/V) 按 128 列分块填完整块
// 512x192 L1B（192KB），A(Q/dY) 的 4 个 128 行条带装入 4 个 L1A stage
// （192KB）并在 n 维复用；V/dY 的 actualK 仍为 128，L0 按 96+32 尾块处理。
// mm345：L1A(dS/P) 128x512 双缓冲，按 128(K) 分块搬运；L1B(K/Q/dY) 单份
// 512x192，按 128(K)x(128+64)(N) 分块装载，dV 的 actualN 仍为 128。
// L0 按 128x(128+64) 覆盖 N=192。L1A 的 M 不能超过 128：copyOut 以
// L1ATileShape::M x N 整块经 fixpipe 出 L0C，M=256、N=192 时 L0C 瓦片达
// 192 KiB，超过 128 KiB 的 L0C 容量。
template <>
struct TypeSelector<DTemplateType::Mla192Dv128> {
    // cube1
    using DispatchPolicyCube1 = Catlass::Gemm::MmadAtlasA2FagSdp<4, 1, true>;
    using BlockTileShape = GemmShape<512, 512, 192>;
    using L1TileShapeCube1 = GemmShape<128, 512, 192>;
    using L0TileShapeCube1 = GemmShape<128, 128, 96>;

    // cube2：L1A 双缓冲（dS/P M-tile 加载与 MMAD 重叠；128KB x 2 + 192KB
    // = 448KB <= 512KB L1）
    using DispatchPolicyCube2 = Catlass::Gemm::MmadAtlasA2FagdQKV<2, 1, true>;
    using BlockTileShapeCube2 = GemmShape<512, 192, 512>;
    using L1ATileShapeCube2 = GemmShape<128, 0, 512>;
    using L1BTileShapeCube2 = GemmShape<0, 192, 512>;
    using L0TileShapeCube2 = GemmShape<128, 192, 64>;
};

template <const DTemplateType DTEMPLATETYPE, typename DataType = half, const uint32_t INPUT_LAYOUT = BSND,
          const bool IS_ATTEN_MASK = 0, const bool IS_DROP = 0,
          const bool IS_DTM = 0, // 是否开启确定性计算
          const bool HAS_SOFTCAP = 0, const bool HAS_ALIBI = 0, const bool USE_ACTUAL_OUT = false>
CATLASS_GLOBAL void FAGGeneral(uint64_t fftsAddr, GM_ADDR dout, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out,
                               GM_ADDR drop_mask, GM_ADDR atten_mask, GM_ADDR softmax_lse, GM_ADDR cu_seq_qlen,
                               GM_ADDR cu_seq_kvlen, GM_ADDR seqUsedQ, GM_ADDR seqUsedKv, GM_ADDR dq_, GM_ADDR dk_,
                               GM_ADDR dv_, GM_ADDR alibi_slopes_, GM_ADDR workspace, GM_ADDR tiling,
                               GM_ADDR ptrDump = nullptr)
{
    // Set FFTS address
    AscendC::SetSyncBaseAddr(fftsAddr);

#if defined(ENABLE_ASCENDC_DUMP)
    AscendC::InitDump(false, ptrDump, ALL_DUMPSIZE);
#endif

    constexpr bool IS_MLA = DTEMPLATETYPE == DTemplateType::Mla192Dv128;
    using ArchTag = Arch::AtlasA2;

    // cube1
    using DispatchPolicyCube1 = typename TypeSelector<DTEMPLATETYPE>::DispatchPolicyCube1;
    using BlockTileShape = typename TypeSelector<DTEMPLATETYPE>::BlockTileShape;
    using L1TileShapeCube1 = typename TypeSelector<DTEMPLATETYPE>::L1TileShapeCube1;
    using L0TileShapeCube1 = typename TypeSelector<DTEMPLATETYPE>::L0TileShapeCube1;

    // cube2
    using DispatchPolicyCube2 = typename TypeSelector<DTEMPLATETYPE>::DispatchPolicyCube2;
    using BlockTileShapeCube2 = typename TypeSelector<DTEMPLATETYPE>::BlockTileShapeCube2;
    using L1ATileShapeCube2 = typename TypeSelector<DTEMPLATETYPE>::L1ATileShapeCube2;
    using L1BTileShapeCube2 = typename TypeSelector<DTEMPLATETYPE>::L1BTileShapeCube2;
    using L0TileShapeCube2 = typename TypeSelector<DTEMPLATETYPE>::L0TileShapeCube2;

    // cube3: 与 cube2 共用全部配置（含 L1 stages），MLA 等专用配置才能生效
    using DispatchPolicyCube3 =
        std::conditional_t<IS_MLA, DispatchPolicyCube2, Catlass::Gemm::MmadAtlasA2FagdQKV<2, 1, true>>;
    using BlockTileShapeCube3 = BlockTileShapeCube2;
    using L1ATileShapeCube3 = L1ATileShapeCube2;
    using L1BTileShapeCube3 = L1BTileShapeCube2;
    using L0TileShapeCube3 = L0TileShapeCube2;

    // Cube1 计算：左矩阵不转置，右矩阵转置。实现 (Q * K^T) 和 dP = dOut * V^T
    using ElementA1 = DataType; // q和dout
    using LayoutA1 = layout::RowMajor;
    using ElementB1 = DataType; // k和v
    using LayoutB1 = layout::ColumnMajor;
    using ElementC1 = float;
    using LayoutC1 = layout::RowMajor;
    using A1Type = Catlass::Gemm::GemmType<ElementA1, LayoutA1>;
    using B1Type = Catlass::Gemm::GemmType<ElementB1, LayoutB1>;
    using C1Type = Catlass::Gemm::GemmType<ElementC1, LayoutC1>;
    using BlockMmadFAGCube1 =
        Catlass::Gemm::Block::BlockMmadFagSdp<DispatchPolicyCube1, BlockTileShape, L1TileShapeCube1, L0TileShapeCube1,
                                              A1Type, B1Type, C1Type>;

    // Cube2 计算：左矩阵不转置，右矩阵不转置。实现 dQ = dS * K
    using ElementA2 = DataType; // ds
    using LayoutA2 = layout::RowMajor;
    using ElementB2 = DataType; // k
    using LayoutB2 = layout::RowMajor;
    using ElementC2 = float;
    using LayoutC2 = layout::RowMajor;

    using A2Type = Catlass::Gemm::GemmType<ElementA2, LayoutA2>;
    using B2Type = Catlass::Gemm::GemmType<ElementB2, LayoutB2>;
    using C2Type = Catlass::Gemm::GemmType<ElementC2, LayoutC2>;

    using BlockMmadFAGCube2 =
        Catlass::Gemm::Block::BlockMmadFAG<DispatchPolicyCube2, BlockTileShapeCube2, L1ATileShapeCube2,
                                           L1BTileShapeCube2, L0TileShapeCube2, A2Type, B2Type, C2Type>;

    // Cube3 计算：左矩阵转置，右矩阵不转置。 实现 dK = dS^T * Q 和 dV = P^T * dOut
    using ElementA3 = DataType; // ds和p
    using LayoutA3 = layout::ColumnMajor;
    using ElementB3 = DataType; // q和dout
    using LayoutB3 = layout::RowMajor;
    using ElementC3 = float;
    using LayoutC3 = layout::RowMajor;

    using A3Type = Catlass::Gemm::GemmType<ElementA3, LayoutA3>;
    using B3Type = Catlass::Gemm::GemmType<ElementB3, LayoutB3>;
    using C3Type = Catlass::Gemm::GemmType<ElementC3, LayoutC3>;

    using BlockMmadFAGCube3 =
        Catlass::Gemm::Block::BlockMmadFAG<DispatchPolicyCube3, BlockTileShapeCube3, L1ATileShapeCube3,
                                           L1BTileShapeCube3, L0TileShapeCube3, A3Type, B3Type, C3Type>;

    // Epilogue
    using ElementOutput = float;
    using LayoutOutput = layout::RowMajor;
    using OutputType = float;

    using ElementUpdate = float;
    using LayoutUpdate = layout::RowMajor;
    using UpdateType = Catlass::Gemm::GemmType<ElementUpdate, LayoutUpdate>;

    using ElementInput = float;
    using LayoutInput = layout::RowMajor;
    using InputType = DataType;

    // VEC_Pre ：dQ/dK/dV 的 workspace 清零。dV 按 vSize 切，等维时与 kvSize 相同。
    using EpilogueFAGPre =
        Catlass::Epilogue::Block::BlockEpilogue<Catlass::Epilogue::EpilogueAtlasA2FAGPre, InputType, FAGTilingData>;

    // VEC_Sfmg ：按 vHeadDim 计算 SoftmaxGrad(dOut, O)。等维时与 qkHeadDim 相同。
    using EpilogueFAGSfmg =
        Catlass::Epilogue::Block::BlockEpilogue<Catlass::Epilogue::EpilogueAtlasA2FAGSfmg<INPUT_LAYOUT>, InputType,
                                                FAGTilingData>;

    // VEC_Op：计算S = Mask(Q*K^T)，并完成重计算 P = Softmax(S)，再计算dS = P * Sub(dP, Sfmg)
    // qk>v 和垫成等宽的不等头都保留 SFMG 行和，不改写成 P·dP。
    // DS_HILO 与 FlashAttentionScoreGrad::DsLoEnabled 的启用条件一致（AIV 写 lo、AIC 读 lo 两侧必须同步）。
    constexpr bool DS_HILO = !PAIRED_KV && !IS_MLA && !USE_ACTUAL_OUT && !AscendC::IsSameType<InputType, float>::value;
    using EpilogueAtlasA2SameAbVec =
        Catlass::Epilogue::EpilogueAtlasA2SameAbVec<INPUT_LAYOUT, IS_DROP, IS_ATTEN_MASK, HAS_SOFTCAP, HAS_ALIBI,
                                                    IS_MLA || USE_ACTUAL_OUT, DS_HILO, PAIRED_KV, IS_MLA>;
    using EpilogueFAGSabVec =
        Catlass::Epilogue::Block::BlockEpilogue<EpilogueAtlasA2SameAbVec, OutputType, InputType, FAGTilingData>;

    // VEC_Post：dQ*scale 和 dK*scale，并搬运输出 dQ/dK/dV。dV 按 vSize 切。
    using EpilogueFAGPost =
        Catlass::Epilogue::Block::BlockEpilogue<Catlass::Epilogue::EpilogueAtlasA2FAGPost, InputType, FAGTilingData,
                                                std::bool_constant<IS_MLA || PAIRED_KV || DENSE_PIPE>>;

    // VEC_DeterministicAdd：确定性计算累加
    using EpilogueAtlasA2FAGDtmAdd = Catlass::Epilogue::EpilogueAtlasA2FAGDtmAdd<INPUT_LAYOUT>;
    using EpilogueFAGDtmAdd = Catlass::Epilogue::Block::BlockEpilogue<EpilogueAtlasA2FAGDtmAdd>;

    // Kernel level
    using FAGKernel = FlashAttentionScoreGrad<BlockMmadFAGCube1, BlockMmadFAGCube2, BlockMmadFAGCube3, EpilogueFAGPre,
                                              EpilogueFAGSfmg, EpilogueFAGSabVec, EpilogueFAGPost, EpilogueFAGDtmAdd,
                                              INPUT_LAYOUT, IS_ATTEN_MASK, IS_DTM, DTEMPLATETYPE, USE_ACTUAL_OUT>;
    FAGKernelParams params{
        dout,         q,        k,         v,   out, drop_mask, atten_mask,    softmax_lse, cu_seq_qlen,
        cu_seq_kvlen, seqUsedQ, seqUsedKv, dq_, dk_, dv_,       alibi_slopes_, workspace,   tiling};

    // call kernel
    FAGKernel flashAttn;
    flashAttn(params);
}
