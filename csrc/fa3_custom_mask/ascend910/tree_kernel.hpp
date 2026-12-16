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

#pragma once

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "../../ascend910/flash_attn_npu_3/fwd_resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "tree_softmax.hpp"
#include "../../ascend910/flash_attn_npu_3/rescale_o.hpp"
#include "../../ascend910/flash_attn_npu_3/init_outputs.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "../../ascend910/flash_attn_npu_3/pv_matmul.hpp"
#include "../../ascend910/flash_attn_npu_3/qk_matmul.hpp"
#include "../../ascend910/flash_attn_npu_3/combine_scale.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "../../ascend910/flash_attn_npu_3/fa_block.h"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#include "../../ascend910/flash_attn_npu_3/kernel_common.hpp"
#include "kernel_operator.h"
#include "../../ascend910/flash_attn_npu_3/tilingdata.h"
#include "tree_mask_split.h"

namespace Fa3Tree910 {
using namespace Catlass;
using namespace KernelCommon;

// Custom masks are TND-only, without causal/window masks or cache updates.
// The host and AICPU still produce the standard FA3 task and Split-KV tables.
template <class BlockMmadQK, class BlockMmadPV, class EpilogueOnlineSoftmax, class EpilogueRescaleO,
          bool PAGED_CACHE_FLAG, bool FLASH_DECODE_FLAG, class CombineScale>
class TreeInferKernel {
  public:
    bool hasSeqUsedQ = false;
    bool hasSeqUsedKv = false;
    using ArchTag = typename BlockMmadQK::ArchTag;
    using L1TileShape = typename BlockMmadQK::L1TileShape;
    using ElementQ = typename BlockMmadQK::ElementA;
    using LayoutQ = typename BlockMmadQK::LayoutA;
    using ElementK = typename BlockMmadQK::ElementB;
    using LayoutK = typename BlockMmadQK::LayoutB;
    using ElementS = typename BlockMmadQK::ElementC;
    using LayoutS = typename BlockMmadQK::LayoutC;

    using ElementP = typename BlockMmadPV::ElementA;
    using LayoutP = typename BlockMmadPV::LayoutA;
    using ElementV = typename BlockMmadPV::ElementB;
    using LayoutV = typename BlockMmadPV::LayoutB;

    using ElementO = typename EpilogueRescaleO::ElementOutput;
    using LayoutO = typename EpilogueRescaleO::LayoutOutput;

    using ElementOTmp = typename EpilogueRescaleO::ElementInput;
    using LayoutOTmp = typename EpilogueRescaleO::LayoutInput;

    using ElementLse = typename EpilogueRescaleO::ElementLse;
    using LayoutLse = typename EpilogueRescaleO::LayoutLse;

    using ElementUpdate = typename EpilogueRescaleO::ElementUpdate;
    using LayoutUpdate = typename EpilogueRescaleO::LayoutUpdate;

    static constexpr Epilogue::LseModeT LSE_MODE = EpilogueRescaleO::LSE_MODE;

    // An empty KV request has no softmax tiles. Initialize its output explicitly.
    using InitOutDispatchPolicy = Epilogue::EpilogueAtlasA2InitOutWhenZero<LSE_MODE>;
    using OTypeInit = Gemm::GemmType<ElementO, LayoutO>;
    using LseTypeInit = Gemm::GemmType<ElementLse, LayoutLse>;
    using EpilogueInitOut = Epilogue::Block::BlockEpilogue<InitOutDispatchPolicy, OTypeInit, LseTypeInit>;

    static constexpr uint32_t STACK_SLOTS = PRE_LAUNCH + 1;
    static constexpr uint32_t SCORE_SLOT_ELEMENTS = Q_TILE_CEIL * MAX_KV_STACK_LEN;

    struct DelayedPVTaskContext {
        uint64_t gmOffsetV;
        uint64_t gmOffsetO;
        uint64_t gmOffsetLse;
        // Delayed rescale must retain the producing task's split destination.
        uint64_t gmOffsetLseFD;
        uint64_t gmOffsetOFD;
        uint64_t blockBOffset;
        uint32_t rowNum;
        uint32_t qSeqlen;
        uint32_t qSBlockSize;
        uint32_t qNBlockSize;
        uint32_t kvSLoopNumTotal;
        uint32_t kvLength;
        int32_t qSBlockIdx;
        int32_t curQNBlockTile;
        bool isSplitKV;
        typename EpilogueRescaleO::TaskPlan rescaleTaskPlan;
    };
    struct StackDescriptor {
        uint32_t stackSeqTile;
        uint32_t kvSIdx;
        uint32_t slot;
        uint32_t taskStateSlot;
        bool firstStack;
        bool lastStack;
    };

    // Per-batch Q length: seqused_q when provided, else cu prefix diff.
    __aicore__ inline uint32_t QSeqLenOf(uint32_t bIdx, AscendC::GlobalTensor<int32_t>& gCuSeq,
                                         AscendC::GlobalTensor<int32_t>& gSeqUsed) const
    {
        if (hasSeqUsedQ) {
            return static_cast<uint32_t>(gSeqUsed.GetValue(bIdx));
        }
        return static_cast<uint32_t>(gCuSeq.GetValue(bIdx + 1) - gCuSeq.GetValue(bIdx));
    }

    // Per-batch KV length: seqused_k when provided, else cu prefix diff.
    __aicore__ inline uint32_t KvSeqLenOf(uint32_t bIdx, AscendC::GlobalTensor<int32_t>& gCuSeq,
                                          AscendC::GlobalTensor<int32_t>& gSeqUsed) const
    {
        if (hasSeqUsedKv) {
            return static_cast<uint32_t>(gSeqUsed.GetValue(bIdx));
        }
        return static_cast<uint32_t>(gCuSeq.GetValue(bIdx + 1) - gCuSeq.GetValue(bIdx));
    }

    struct GlobalTensorBundle {
        AscendC::GlobalTensor<ElementQ>& gQ;
        AscendC::GlobalTensor<ElementK>& gK;
        AscendC::GlobalTensor<ElementK>& gV;
        AscendC::GlobalTensor<int32_t>& gBlockTable;
        AscendC::GlobalTensor<int32_t>& gActualQseqlen;
        AscendC::GlobalTensor<int32_t>& gActualKvseqlen;
        AscendC::GlobalTensor<ElementO>& gO;
        AscendC::GlobalTensor<ElementLse>& gLse;
        AscendC::GlobalTensor<ElementLse>& gLseFD;
        AscendC::GlobalTensor<ElementLse>& gOFD;
        AscendC::GlobalTensor<ElementS>& gS;
        AscendC::GlobalTensor<ElementP>& gP;
        AscendC::GlobalTensor<ElementOTmp>& gOTmp;
        AscendC::GlobalTensor<ElementOTmp>& gOUpdate;
        AscendC::GlobalTensor<ElementQ>& gQv;
    };

    __aicore__ inline TreeInferKernel() {}

    __aicore__ inline void operator()(FAIKernelParams const& params, GM_ADDR packedMask,
                                      uint64_t maskStride, uint64_t packedStride)
    {
        hasSeqUsedQ = params.seqUsedQ != nullptr;
        hasSeqUsedKv = params.seqUsedKv != nullptr;
        __gm__ FAInferTilingData* fATilingData =
            reinterpret_cast<__gm__ FAInferTilingData*>(params.tiling.tilingDataAddr);
        mm1OutSize = fATilingData->mm1OutSize;
        smOnlineOutSize = fATilingData->smOnlineOutSize;
        mm2OutSize = fATilingData->mm2OutSize;
        batch = fATilingData->batch;
        qHeads = fATilingData->numHeads;
        kvHeads = fATilingData->kvHeads;
        embed = fATilingData->embeddingSize;
        embedV = fATilingData->embeddingSizeV;
        mlaAbsorbed = params.qv != nullptr;
        embedQK = mlaAbsorbed ? (embed + embedV) : embed;
        pagedBlockSize = fATilingData->blockSize;
        maxNumBlocksPerBatch = fATilingData->maxNumBlocksPerBatch;
        firstBatchTaskNum = fATilingData->firstBatchTaskNum;
        totalTaskNum = fATilingData->totalTaskNum;
        gTreeMask.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(params.mask));
        treeMaskStride = maskStride;
        usePackedMask = packedMask != nullptr;
        if (usePackedMask) {
            gTreeMaskPacked.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(packedMask));
            treeMaskPackedStride = packedStride;
        }
        scaleValue = params.tiling.scaleValue;
        softcapValue = params.tiling.softcapValue;
        maxQSeqlen = fATilingData->maxQSeqlen;
        kvSeqlenAllocated = params.kvSeqlenAllocated;

        // FD workspace sizing: reserve head of workspace for gLseFD/gOFD.
        uint64_t Lsesize = 0;
        uint64_t Losize = 0;
        if constexpr (FLASH_DECODE_FLAG) {
            Lsesize = fATilingData->splitLseTotalSize;
            Losize = fATilingData->splitOTotalSize;
        }

        AscendC::GlobalTensor<ElementQ> gQ;
        gQ.SetGlobalBuffer((__gm__ ElementQ*)params.q);
        AscendC::GlobalTensor<ElementQ> gQv;
        gQv.SetGlobalBuffer((__gm__ ElementQ*)params.qv);
        AscendC::GlobalTensor<ElementK> gK;
        gK.SetGlobalBuffer((__gm__ ElementK*)params.k);
        AscendC::GlobalTensor<ElementK> gV;
        gV.SetGlobalBuffer((__gm__ ElementK*)params.v);
        AscendC::GlobalTensor<int32_t> gBlockTable;
        gBlockTable.SetGlobalBuffer((__gm__ int32_t*)(params.blockTables));
        AscendC::GlobalTensor<int32_t> gActualQseqlen;
        gActualQseqlen.SetGlobalBuffer((__gm__ int32_t*)params.actualQseqlen);
        AscendC::GlobalTensor<int32_t> gActualKvseqlen;
        gActualKvseqlen.SetGlobalBuffer((__gm__ int32_t*)params.actualKvseqlen);
        AscendC::GlobalTensor<int32_t> gSeqUsedQ;
        gSeqUsedQ.SetGlobalBuffer((__gm__ int32_t*)params.seqUsedQ);
        AscendC::GlobalTensor<int32_t> gSeqUsedKv;
        gSeqUsedKv.SetGlobalBuffer((__gm__ int32_t*)params.seqUsedKv);
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        AscendC::GlobalTensor<ElementLse> gLse;
        gLse.SetGlobalBuffer((__gm__ ElementLse*)params.lse);

        AscendC::GlobalTensor<ElementLse> gLseFD;
        AscendC::GlobalTensor<ElementLse> gOFD;
        if constexpr (FLASH_DECODE_FLAG) {
            gLseFD.SetGlobalBuffer((__gm__ ElementLse*)(params.workSpace));
            gOFD.SetGlobalBuffer((__gm__ ElementLse*)(params.workSpace + Lsesize));
        }

        AscendC::GlobalTensor<ElementS> gS;
        gS.SetGlobalBuffer((__gm__ ElementS*)(params.workSpace + Lsesize + Losize));
        AscendC::GlobalTensor<ElementP> gP;
        gP.SetGlobalBuffer((__gm__ ElementP*)(params.workSpace + Lsesize + Losize + mm1OutSize));
        AscendC::GlobalTensor<ElementOTmp> gOTmp;
        gOTmp.SetGlobalBuffer(
            (__gm__ ElementOTmp*)(params.workSpace + Lsesize + Losize + mm1OutSize + smOnlineOutSize));
        AscendC::GlobalTensor<ElementOTmp> gOUpdate;
        gOUpdate.SetGlobalBuffer(
            (__gm__ ElementOTmp*)(params.workSpace + Lsesize + Losize + mm1OutSize + smOnlineOutSize + mm2OutSize));

        GlobalTensorBundle globalTensors{gQ, gK, gV, gBlockTable, gActualQseqlen, gActualKvseqlen, gO, gLse,
                                         gLseFD, gOFD, gS, gP, gOTmp, gOUpdate, gQv};

        // Token-major TND output, with independent token/head strides for paged K and V.
        strideQ = static_cast<uint64_t>(qHeads * embed);
        strideO = static_cast<uint64_t>(qHeads * embedV);
        strideK = PAGED_CACHE_FLAG ? params.tiling.keyTokenStride : static_cast<uint64_t>(kvHeads * embed);
        strideV = PAGED_CACHE_FLAG ? params.tiling.valueTokenStride : static_cast<uint64_t>(kvHeads * embedV);
        qHeadStride = static_cast<uint64_t>(embed);
        oHeadStride = static_cast<uint64_t>(embedV);
        strideQv = static_cast<uint64_t>(qHeads * embedV);
        qvHeadStride = static_cast<uint64_t>(embedV);
        kvHeadStrideK = PAGED_CACHE_FLAG ? params.tiling.keyHeadStride : static_cast<uint64_t>(embed);
        kvHeadStrideV = PAGED_CACHE_FLAG ? params.tiling.valueHeadStride : static_cast<uint64_t>(embedV);

        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();
#ifdef __DAV_C220_CUBE__
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID7);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);

        const bool headDimSplit = embedQK > NUM_256;
        groupSize = qHeads / kvHeads;
        const bool compactDecodeL1 =
            !FLASH_DECODE_FLAG && embed == 512U && embedV == 512U && maxQSeqlen * groupSize <= 64U;
        uint32_t kDynNum = NUM_256;
        uint32_t nDynNum = L1_D512_KV_TILE;
        uint32_t qL1DynNum = RoundUp(embedQK, FaiKenel::BLOCK_SIZE);
        uint32_t kPVDynNum = NUM_256;
        uint32_t vL1Stages = DOUBLE_BUFFER;
        uint32_t vSegLen = NUM_256;
        uint32_t vSliceWidth = L1_HEAD_DIM_SLICE;
        uint32_t qL1Rows = Q_TILE_CEIL;
        uint32_t pL1Rows = BlockMmadPV::L1TileShape::M;
        uint32_t pL1Stages = DOUBLE_BUFFER;
        if (!headDimSplit) {
            // Preserve the production <=256 layout.
            kDynNum = RoundUp(embed, NUM_128);
            kDynNum = kDynNum < NUM_256 ? NUM_256 : kDynNum;
            uint32_t maxQKPL1Size = L1_MAX_SIZE - embedV * kvStackLen * sizeof(ElementV);
            uint32_t maxQL1Size = Q_TILE_CEIL * kDynNum * sizeof(ElementQ);
            uint32_t maxNDynNum =
                ((maxQKPL1Size - maxQL1Size) / kDynNum / sizeof(ElementV) / DOUBLE_BUFFER) / NUM_32 * NUM_32;
            nDynNum = maxNDynNum < L1_MAX_N_NUM ? maxNDynNum : L1_MAX_N_NUM;
            nDynNum = L1_MAX_N_NUM % nDynNum != 0 ? RoundDown((nDynNum - 1), NUM_32) : nDynNum;
            qL1DynNum = kDynNum;
            kPVDynNum = nDynNum * kDynNum / BlockMmadPV::L1TileShape::M;
            vL1Stages = 1U;
            vSegLen = kvStackLen;
            vSliceWidth = embedV;
        } else if (compactDecodeL1) {
            qL1Rows = 64U;
            pL1Rows = 64U;
            pL1Stages = 1U;
            kPVDynNum = kvStackLen;
        }

        blockMmadQK.SetPingPongState(&pingPongState);
        blockMmadPV.SetPingPongState(&pingPongState);
        // MLA absorbed: QK K source is the latent cache (v), so QK pages
        // use the value page stride; rope tail stride set in SetMlaRopeK.
        keyPageStride = params.tiling.keyPageStride;
        blockMmadQK.SetPageStride(mlaAbsorbed ? params.tiling.valuePageStride : params.tiling.keyPageStride);
        blockMmadPV.SetPageStride(params.tiling.valuePageStride);

        uint32_t L1_QK_SIZE = qL1Rows * qL1DynNum * sizeof(ElementQ);
        uint32_t qkKPoolSize = nDynNum * kDynNum * sizeof(ElementK) * DOUBLE_BUFFER;
        uint32_t kPVPoolSize = pL1Rows * kPVDynNum * sizeof(ElementP) * pL1Stages;
        uint32_t vPoolSize = vL1Stages * vSegLen * vSliceWidth * sizeof(ElementV);
        uint32_t pBufOffset = compactDecodeL1 ? (L1_QK_SIZE + qkKPoolSize) : L1_QK_SIZE;
        uint32_t vBufOffset = pBufOffset + kPVPoolSize;
        uint32_t ndCopyL1Offset =
            compactDecodeL1 ? (vBufOffset + vPoolSize) : (L1_QK_SIZE + kPVPoolSize + vPoolSize);
        blockMmadQK.init(resource, nDynNum, kDynNum, qL1Rows, qL1DynNum, kvStackLen, 0, ndCopyL1Offset);
        if (compactDecodeL1) {
            blockMmadPV.initCompactDecode(resource, pL1Rows, kvStackLen, pBufOffset, vBufOffset);
        } else {
            blockMmadPV.init(resource, nDynNum, kPVDynNum, kvStackLen, L1_QK_SIZE, vL1Stages, vSegLen, vSliceWidth,
                             ndCopyL1Offset);
        }
#endif
#ifdef __DAV_C220_VEC__
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID7);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);

        epilogueOnlineSoftmax.init(resource, scaleValue, softcapValue);
        epilogueOnlineSoftmax.InitTreeMask(resource);
        epilogueRescaleO.init(resource);

        coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
#endif
        uint32_t softmaxPingPongFlag = 0;
        embedRound = RoundUp(embed, FaiKenel::BLOCK_SIZE);
        embedRoundV = RoundUp(embedV, FaiKenel::BLOCK_SIZE);
        groupSize = qHeads / kvHeads;
        // Fused non-paged tasks derive the head geometry per sequence.
        fusedTask = (fATilingData->fusedTask != 0U) && !PAGED_CACHE_FLAG && !FLASH_DECODE_FLAG;
        taskCoreNum = coreNum;
        totalQTokens = static_cast<uint32_t>(params.tiling.totalQTokens);

        StackDescriptor descriptors[STACK_SLOTS];
        DelayedPVTaskContext taskContexts[STACK_SLOTS];
        uint32_t issuedStackCount = 0;
        uint32_t taskStateSequence = 0;

        if constexpr (FLASH_DECODE_FLAG) {
            const bool idleCoreFD = (fATilingData->needCoreNum != 0U) && (coreIdx >= fATilingData->needCoreNum);
            if (!idleCoreFD) {
                uint32_t startBIdx = fATilingData->coreInfo[coreIdx].startBIdx;
                uint32_t startN1Idx = fATilingData->coreInfo[coreIdx].startN1Idx;
                uint32_t startS1Idx = fATilingData->coreInfo[coreIdx].startS1Idx;
                uint32_t startS2Idx = fATilingData->coreInfo[coreIdx].startS2Idx;
                uint32_t endBIdx = fATilingData->coreInfo[coreIdx].endBIdx;
                uint32_t endN1Idx = fATilingData->coreInfo[coreIdx].endN1Idx;
                uint32_t endS1Idx = fATilingData->coreInfo[coreIdx].endS1Idx;
                uint32_t endS2Idx = fATilingData->coreInfo[coreIdx].endS2Idx;
                uint64_t gmOffsetLseFD = fATilingData->coreInfo[coreIdx].firstSplitKVTaskLseOffset;
                uint64_t gmOffsetOFD = fATilingData->coreInfo[coreIdx].firstSplitKVTaskOOffset;

                // Keep the original tile boundaries, partial offsets and pipeline drain.
                // Only the tree kernel visits holes in the shared host/AICPU schedule.
                const auto batches = fa_tree_mask::IncludeEmptyBatches(fATilingData, coreIdx, startBIdx, endBIdx);
                for (uint32_t BIdx = batches.first; BIdx <= batches.last; BIdx++) {
                    const uint32_t qSeqlenCur = QSeqLenOf(BIdx, gActualQseqlen, gSeqUsedQ);
                    uint32_t kvSeqlenCur = static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx));
                    if ((BIdx < startBIdx || BIdx > endBIdx) && kvSeqlenCur != 0U) {
                        continue;
                    }

                    uint32_t curQNBlockTileTmp = GetQNBlockTile(qSeqlenCur, groupSize);
                    uint32_t qNBlockNumPerGroupTmp = CeilDiv(groupSize, curQNBlockTileTmp);
                    uint32_t curQNBlockNumTmp = qNBlockNumPerGroupTmp * kvHeads;
                    uint32_t curQSBlockTileTmp = GetQSBlockTile(kvSeqlenCur);
                    uint32_t curQSBlockNumTmp = CeilDiv(qSeqlenCur, curQSBlockTileTmp);
                    uint32_t curKSBlockNumTmp = CeilDiv(kvSeqlenCur, kvStackLen);

                    int32_t stN1IdxNow = (BIdx == startBIdx) ? (int32_t)startN1Idx : 0;
                    int32_t enN1IdxNow = (BIdx == endBIdx) ? (int32_t)endN1Idx : (int32_t)curQNBlockNumTmp - 1;

                    for (int32_t n1Idx = stN1IdxNow; n1Idx <= enN1IdxNow; n1Idx++) {
                        int32_t stS1IdxNow = (BIdx == startBIdx && n1Idx == stN1IdxNow) ? (int32_t)startS1Idx : 0;
                        int32_t enS1IdxNow = (BIdx == endBIdx && n1Idx == enN1IdxNow) ? (int32_t)endS1Idx
                                                                                      : (int32_t)curQSBlockNumTmp - 1;

                        for (int32_t s1Idx = stS1IdxNow; s1Idx <= enS1IdxNow; s1Idx++) {
                            int32_t stS2IdxNow = (BIdx == startBIdx && n1Idx == stN1IdxNow && s1Idx == stS1IdxNow)
                                                     ? (int32_t)startS2Idx
                                                     : 0;
                            int32_t enS2IdxNow = (BIdx == endBIdx && n1Idx == enN1IdxNow && s1Idx == enS1IdxNow)
                                                     ? (int32_t)endS2Idx
                                                     : (int32_t)curKSBlockNumTmp;
                            bool isSplitKV = (enS2IdxNow - stS2IdxNow) > 0 &&
                                             (enS2IdxNow - stS2IdxNow) < static_cast<int32_t>(curKSBlockNumTmp);
                            uint32_t pipelineDrain = 0;
                            if (BIdx == endBIdx && n1Idx == enN1IdxNow && s1Idx == enS1IdxNow) {
                                pipelineDrain = PRE_LAUNCH;
                            }

                            const uint32_t currentTaskStateSlot = taskStateSequence % STACK_SLOTS;
                            const bool hasTaskWork =
                                runMainLoop(coreIdx, BIdx, qSeqlenCur, kvSeqlenCur, (uint32_t)n1Idx, (uint32_t)s1Idx,
                                            isSplitKV, stS2IdxNow, enS2IdxNow, gmOffsetLseFD, gmOffsetOFD,
                                            globalTensors, descriptors, taskContexts, currentTaskStateSlot,
                                            issuedStackCount, pipelineDrain, softmaxPingPongFlag);
                            taskStateSequence += static_cast<uint32_t>(hasTaskWork);

                            if (isSplitKV) {
                                uint32_t qSBlockSizeTmp = (s1Idx == static_cast<int32_t>(curQSBlockNumTmp - 1U))
                                                              ? (qSeqlenCur - s1Idx * curQSBlockTileTmp)
                                                              : curQSBlockTileTmp;
                                uint32_t qNBlockIdxCurGroupTmp = n1Idx % qNBlockNumPerGroupTmp;
                                uint32_t qNBlockSizeTmp = (qNBlockIdxCurGroupTmp == (qNBlockNumPerGroupTmp - 1U))
                                                              ? (groupSize - qNBlockIdxCurGroupTmp * curQNBlockTileTmp)
                                                              : curQNBlockTileTmp;
                                gmOffsetLseFD += qSBlockSizeTmp * qNBlockSizeTmp;
                                gmOffsetOFD += qSBlockSizeTmp * qNBlockSizeTmp * embedV;
                            }
                        }
                    }
                }
            }
        } else {
            // Reuse the batch cursor across monotonically increasing tasks.
            uint32_t curBatchTmp = 0;
            uint32_t preTotalTaskNumTmp = 0;
            uint32_t curTotalTaskNumTmp = firstBatchTaskNum;
            uint32_t cachedBatch = 0xFFFFFFFFU;
            uint32_t curQNBlockNumCur = 0;
            uint32_t kvSeqlenCur = 0;
            // Resolve batch 0 Q length here since the firstBatchTaskNum seed skips the while advance for batch 0
            uint32_t qSeqlenCur = QSeqLenOf(0, gActualQseqlen, gSeqUsedQ);
            fa_fused::TaskShape fusedShape{};
            if (fusedTask) {
                // TND has one Q length per batch, so no geometry is published in
                // the tiling: build batch 0's shape here, the cachedBatch gate
                // below rebuilds it whenever the task cursor enters a new batch.
                fusedShape = fa_fused::MakeTaskShape(qSeqlenCur, qHeads, kvHeads, batch, taskCoreNum, false);
            }
            for (uint32_t taskIdx = coreIdx; taskIdx < totalTaskNum; taskIdx += uint32_t(coreNum)) {
                while (taskIdx >= curTotalTaskNumTmp) {
                    ++curBatchTmp;
                    preTotalTaskNumTmp = curTotalTaskNumTmp;
                    qSeqlenCur = QSeqLenOf(curBatchTmp, gActualQseqlen, gSeqUsedQ);

                    if (fusedTask) {
                        // Same rule the Host/AICPU used for firstBatchTaskNum: the
                        // task count of a batch follows from its own Q length.
                        curTotalTaskNumTmp +=
                            fa_fused::MakeTaskShape(qSeqlenCur, qHeads, kvHeads, batch, taskCoreNum, false)
                                .totalTasks;
                    } else {
                        // GetQSBlockTile is a constant independent of kvSeqlen so the kv
                        // length is resolved in the cachedBatch gate below, not here. If this
                        // function ever becomes kv dependent move the kv resolution back.
                        uint32_t curQNBlockTileTmp = GetQNBlockTile(qSeqlenCur, groupSize);
                        uint32_t qNBlockNumPerGroupTmp = CeilDiv(groupSize, curQNBlockTileTmp);
                        uint32_t curQNBlockNumTmp = qNBlockNumPerGroupTmp * kvHeads;
                        uint32_t curQSBlockTileTmp = GetQSBlockTile(kvSeqlenCur);
                        uint32_t curQSBlockNumTmp = CeilDiv(qSeqlenCur, curQSBlockTileTmp);
                        curTotalTaskNumTmp += curQNBlockNumTmp * curQSBlockNumTmp;
                    }
                }

                if (curBatchTmp != cachedBatch) {
                    kvSeqlenCur = static_cast<uint32_t>(gActualKvseqlen.GetValue(curBatchTmp));
                    if constexpr (!PAGED_CACHE_FLAG) {
                        kvSeqlenCur = KvSeqLenOf(curBatchTmp, gActualKvseqlen, gSeqUsedKv);
                    }
                    if (fusedTask) {
                        // The published geometry only ever covers a fixed Q length,
                        // so TND needs this batch's shape before mapping its tasks.
                        fusedShape =
                            fa_fused::MakeTaskShape(qSeqlenCur, qHeads, kvHeads, batch, taskCoreNum, false);
                    } else {
                        uint32_t curQNBlockTileCur = GetQNBlockTile(qSeqlenCur, groupSize);
                        uint32_t qNBlockNumPerGroupCur = CeilDiv(groupSize, curQNBlockTileCur);
                        curQNBlockNumCur = qNBlockNumPerGroupCur * kvHeads;
                    }
                    cachedBatch = curBatchTmp;
                }

                uint32_t taskIdxCurBatch = taskIdx - preTotalTaskNumTmp;

                uint32_t qSBlockIdxCur;
                uint32_t qNBlockIdxCur;
                uint32_t fusedHeadTile = 0;
                if (fusedTask) {
                    if (taskIdxCurBatch < fusedShape.normTasks) {
                        qSBlockIdxCur = taskIdxCurBatch / fusedShape.normHeadBlocks;
                        qNBlockIdxCur = taskIdxCurBatch % fusedShape.normHeadBlocks;
                        fusedHeadTile = fusedShape.normHeadTile;
                    } else {
                        qSBlockIdxCur = fusedShape.normQBlocks;
                        qNBlockIdxCur = taskIdxCurBatch - fusedShape.normTasks;
                        fusedHeadTile = fusedShape.tailHeadTile;
                    }
                } else {
                    qSBlockIdxCur = taskIdxCurBatch / curQNBlockNumCur;
                    qNBlockIdxCur = taskIdxCurBatch - qSBlockIdxCur * curQNBlockNumCur;
                }

                uint32_t pipelineDrain = 0;
                if (taskIdx + uint32_t(coreNum) >= totalTaskNum) {
                    pipelineDrain = PRE_LAUNCH;
                }

                const uint32_t currentTaskStateSlot = taskStateSequence % STACK_SLOTS;
                const bool hasTaskWork =
                    runMainLoop(coreIdx, curBatchTmp, qSeqlenCur, kvSeqlenCur, qNBlockIdxCur, qSBlockIdxCur, false, 0,
                                0, 0, 0, globalTensors, descriptors, taskContexts, currentTaskStateSlot,
                                issuedStackCount, pipelineDrain, softmaxPingPongFlag, fusedHeadTile);
                taskStateSequence += static_cast<uint32_t>(hasTaskWork);
            }
        }

#ifdef __DAV_C220_CUBE__
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID7);

        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
#endif
#ifdef __DAV_C220_VEC__
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
        epilogueOnlineSoftmax.ReleaseTreeMaskEvents();
#endif
        AscendC::PipeBarrier<PIPE_ALL>();

        if constexpr (FLASH_DECODE_FLAG) {
            AscendC::SyncAll();
#ifdef __DAV_C220_VEC__
            CombineScale combineScale;
            combineScale.init(resource);
            combineScale(qHeads, fATilingData->totalSplitNodeNum, embedV, fATilingData->splitInfo, gLseFD, gOFD, gO,
                         gActualQseqlen, true, maxQSeqlen,
                         (LSE_MODE == Epilogue::LseModeT::OUT_ONLY), gLse, totalQTokens);
#endif
        }
    }

    // Task -> head slice mapping for fused tasks whose tile is narrower than one
    // KV group: task `qNBlockIdx` is the subIdx-th slice of KV group kvNIdx, the
    // same numbering HeadBlocks uses (kvIdx = idx / numSub, subIdx = idx % numSub).
    __aicore__ __attribute__((noinline)) static void ResolveInGroupHeadSlice(uint32_t qNBlockIdx, uint32_t headTile,
                                                                             uint32_t groupSize, uint32_t& qNStartIdx,
                                                                             uint32_t& qNBlockSize, uint32_t& kvNIdx)
    {
        uint32_t numSubPerGroup = CeilDiv(groupSize, headTile);
        uint32_t subIdx = qNBlockIdx % numSubPerGroup;
        kvNIdx = qNBlockIdx / numSubPerGroup;
        qNStartIdx = kvNIdx * groupSize + subIdx * headTile;
        qNBlockSize = AscendC::Std::min(headTile, groupSize - subIdx * headTile);
    }

    __aicore__ inline bool runMainLoop(uint32_t coreIdx, uint32_t BIdx, uint32_t qSeqlen, uint32_t kvSeqlenCur,
                                       uint32_t qNBlockIdx, uint32_t qSBlockIdx, bool isSplitKV, int32_t stS2IdxNow,
                                       int32_t enS2IdxNow, uint64_t gmOffsetLseFD, uint64_t gmOffsetOFD,
                                       GlobalTensorBundle& globalTensors, StackDescriptor (&descriptors)[STACK_SLOTS],
                                       DelayedPVTaskContext (&taskContexts)[STACK_SLOTS],
                                       const uint32_t& currentTaskStateSlot, uint32_t& issuedStackCount,
                                       uint32_t pipelineDrain, uint32_t& softmaxPingPongFlag,
                                       uint32_t fusedHeadTile = 0U)
    {
        auto& gQ = globalTensors.gQ;
        auto& gK = globalTensors.gK;
        auto& gV = globalTensors.gV;
        auto& gBlockTable = globalTensors.gBlockTable;
        auto& gActualQseqlen = globalTensors.gActualQseqlen;
        auto& gActualKvseqlen = globalTensors.gActualKvseqlen;
        auto& gO = globalTensors.gO;
        auto& gLse = globalTensors.gLse;
        auto& gLseFD = globalTensors.gLseFD;
        auto& gOFD = globalTensors.gOFD;
        auto& gS = globalTensors.gS;
        auto& gP = globalTensors.gP;
        auto& gOTmp = globalTensors.gOTmp;
        auto& gOUpdate = globalTensors.gOUpdate;
        auto& gQv = globalTensors.gQv;

        const uint32_t kvSeqlen = kvSeqlenCur;
        const uint32_t prevQSeqlenSum = static_cast<uint32_t>(gActualQseqlen.GetValue(BIdx));
        uint32_t prevKvSeqlenSum = 0;
        if constexpr (!PAGED_CACHE_FLAG) {
            // A dense cache uses its allocated (not live) batch pitch. Packed
            // varlen K/V use the cumulative offsets provided by the caller.
            prevKvSeqlenSum = kvSeqlenAllocated != 0 ? static_cast<uint64_t>(BIdx) * kvSeqlenAllocated
                                                     : static_cast<uint64_t>(gActualKvseqlen.GetValue(BIdx));
        }
#ifdef __DAV_C220_CUBE__
        const uint64_t qBOffset = static_cast<uint64_t>(prevQSeqlenSum) * strideQ;
#endif
        const uint64_t oBOffset = static_cast<uint64_t>(prevQSeqlenSum) * strideO;
        uint64_t kBOffset = 0;
        uint64_t vBOffset = 0;
        uint64_t blockBOffset = 0;
        if constexpr (!PAGED_CACHE_FLAG) {
        kBOffset = static_cast<uint64_t>(prevKvSeqlenSum) * strideK;
        vBOffset = static_cast<uint64_t>(prevKvSeqlenSum) * strideV;
        } else {
            blockBOffset = static_cast<uint64_t>(BIdx) * static_cast<uint64_t>(maxNumBlocksPerBatch);
        }
        const uint64_t lseBOffset = prevQSeqlenSum;
        const uint32_t lseHeadStride = totalQTokens;

        uint32_t curQNBlockTile =
            fusedHeadTile != 0U ? fusedHeadTile : GetQNBlockTile(qSeqlen, groupSize);
        uint32_t qNBlockNumPerGroup = CeilDiv(groupSize, curQNBlockTile);
        uint32_t curQSBlockTile = GetQSBlockTile(kvSeqlen);
        uint32_t curQSBlockNum = CeilDiv(qSeqlen, curQSBlockTile);
        uint32_t curKSBlockNum = CeilDiv(kvSeqlen, kvStackLen);

        uint32_t kvNIdx;
        uint32_t qNStartIdx;
        uint32_t qNBlockSize;
        if (fusedHeadTile != 0U) {
            // Whole KV groups per task: the head slice may span several groups.
            qNStartIdx = qNBlockIdx * curQNBlockTile;
            kvNIdx = qNStartIdx / groupSize;
            qNBlockSize = AscendC::Std::min(curQNBlockTile, qHeads - qNStartIdx);
            if (groupSize != 1U && curQNBlockTile < groupSize) {
                // In-group slice (GQA with an odd group size). Kept out of line so
                // the MHA / whole-group path keeps the upstream instruction stream.
                ResolveInGroupHeadSlice(qNBlockIdx, curQNBlockTile, groupSize, qNStartIdx, qNBlockSize, kvNIdx);
            }
        } else {
            uint32_t qNBlockIdxCurGroup = qNBlockIdx % qNBlockNumPerGroup;
            kvNIdx = qNBlockIdx / qNBlockNumPerGroup;
            qNStartIdx = kvNIdx * groupSize + qNBlockIdxCurGroup * curQNBlockTile;
            qNBlockSize = (qNBlockIdxCurGroup == (qNBlockNumPerGroup - 1U))
                              ? (groupSize - qNBlockIdxCurGroup * curQNBlockTile)
                              : curQNBlockTile;
        }
        uint32_t lseTokenOffset = qSBlockIdx * curQSBlockTile;

#ifdef __DAV_C220_CUBE__
        uint64_t gmOffsetQ = qBOffset + static_cast<uint64_t>(qSBlockIdx * curQSBlockTile) * strideQ +
                             static_cast<uint64_t>(qNStartIdx) * qHeadStride;
        // MLA absorbed: latent query shares Q's token/head indexing but its
        // own pitch in the packed query.
        const uint64_t qvBOffset = static_cast<uint64_t>(prevQSeqlenSum) * strideQv;
        uint64_t gmOffsetQv = qvBOffset + static_cast<uint64_t>(qSBlockIdx * curQSBlockTile) * strideQv +
                              static_cast<uint64_t>(qNStartIdx) * qvHeadStride;
        uint64_t gmOffsetK = kBOffset + static_cast<uint64_t>(kvNIdx) * kvHeadStrideK;
#endif
        uint64_t gmOffsetV = vBOffset + static_cast<uint64_t>(kvNIdx) * kvHeadStrideV;
        uint64_t gmOffsetO = oBOffset + static_cast<uint64_t>(qSBlockIdx * curQSBlockTile) * strideO +
                             static_cast<uint64_t>(qNStartIdx) * oHeadStride;
        // head-major: base + head*headStride + qToken
        uint64_t gmOffsetLse =
            lseBOffset + static_cast<uint64_t>(qNStartIdx) * lseHeadStride + static_cast<uint64_t>(lseTokenOffset);

        uint32_t qSBlockSize =
            (qSBlockIdx == (curQSBlockNum - 1U)) ? (qSeqlen - qSBlockIdx * curQSBlockTile) : curQSBlockTile;
        uint32_t rowNum = qSBlockSize * qNBlockSize;
        // A fused task walks one KV group per segment; each segment is a plain
        // "heads of one KV head" tile, laid out contiguously in the QK/PV workspace.
        uint32_t segN = AscendC::Std::min(qNBlockSize, groupSize);
        uint32_t segNum = CeilDiv(qNBlockSize, segN);
        uint32_t segRows = qSBlockSize * segN;
        uint32_t segL1Stride = RoundUp(segRows, FaiKenel::BLOCK_SIZE) * embedRound;

        const uint32_t kvSLoopNumTotal = curKSBlockNum;
        uint32_t kvStart = 0;
        uint32_t kvEnd = kvSLoopNumTotal;
        if constexpr (FLASH_DECODE_FLAG) {
            kvStart = static_cast<uint32_t>(stS2IdxNow);
            kvEnd = AscendC::Std::min(static_cast<uint32_t>(enS2IdxNow), kvSLoopNumTotal);
        }

        uint32_t blockStackNum = (kvStackLen - 1 + pagedBlockSize) / pagedBlockSize;
        uint32_t stackSeqTile = kvStackLen;
        uint32_t stackSeqTilePad = kvStackLen;
        uint32_t taskStackCount = 0;
        const bool isEmptyTask = kvStart >= kvEnd;
        if (__builtin_expect(isEmptyTask, false)) {
#ifdef __DAV_C220_VEC__
            if (!isSplitKV) {
                // layoutOInit.shape(1) is the O token stride and also the source of
                // the init epilogue's embedV (shape(1) / qHeads): the contiguous
                // BSND output of every input layout is qHeads*embedV wide.
                LayoutO layoutOInit(qSeqlen, qHeads * embedV);
                LayoutLse layoutLseInit(qHeads, lseHeadStride);
                EpilogueInitOut epilogueInitOut(resource);
                epilogueInitOut(gO[gmOffsetO], gLse[gmOffsetLse], layoutOInit, layoutLseInit, qSBlockSize, qNBlockSize,
                                static_cast<uint32_t>(strideO), static_cast<uint32_t>(oHeadStride));
            }
#endif
            if (pipelineDrain == 0) {
                return false;
            }
            // A final empty task still drains the preceding tasks' delayed PV.
            kvStart = kvEnd;
        }

#ifdef __DAV_C220_CUBE__
        LayoutQ layoutQTemp(rowNum, embedQK);
        LayoutK layoutKTemp(strideK, stackSeqTile);
        LayoutK layoutKLatent(strideV, stackSeqTile);
        LayoutV layoutVTemp(stackSeqTile, strideV);
        if (!isEmptyTask) {
            blockMmadQK.resetBlockStart(kvStart, pagedBlockSize);
            if (mlaAbsorbed) {
                // Absorbed decode: the rope query/K go in as the secondary
                // sources and the latent ones through the primary operands.
                blockMmadQK.SetMlaLatentDim(embedV);
                blockMmadQK.SetMlaRopeQ(gQ[gmOffsetQ], static_cast<uint32_t>(qHeadStride),
                                        static_cast<uint32_t>(strideQ));
                blockMmadQK.SetMlaRopeK(gK[gmOffsetK], static_cast<uint32_t>(strideK), keyPageStride);
                blockMmadQK.loadQGM(gQv[gmOffsetQv], layoutQTemp, rowNum, qNBlockSize,
                                    static_cast<uint32_t>(qvHeadStride), static_cast<uint32_t>(strideQv));
            } else {
                for (uint32_t seg = 0; seg < segNum; ++seg) {
                    LayoutQ layoutSegmentQ(segRows, embed);
                    blockMmadQK.loadQGM(gQ[gmOffsetQ + static_cast<uint64_t>(seg * segN) * qHeadStride], layoutSegmentQ,
                                        segRows, segN, static_cast<uint32_t>(qHeadStride),
                                        static_cast<uint32_t>(strideQ), seg * segL1Stride, seg == 0, seg + 1 == segNum);
                }
            }
        }
#endif
#ifdef __DAV_C220_VEC__
        typename EpilogueOnlineSoftmax::TaskPlan softmaxTaskPlan{};
        typename EpilogueRescaleO::TaskPlan rescaleTaskPlan{};
#endif
        if (!isEmptyTask) {
#ifdef __DAV_C220_VEC__
            softmaxTaskPlan = EpilogueOnlineSoftmax::MakeTaskPlan(rowNum, qSBlockSize, qNBlockSize);
            rescaleTaskPlan = EpilogueRescaleO::MakeTaskPlan(rowNum, qSBlockSize, qNBlockSize, embedRoundV);
#endif
            taskContexts[currentTaskStateSlot] = DelayedPVTaskContext{gmOffsetV,
                                                                      gmOffsetO,
                                                                      gmOffsetLse,
                                                                      gmOffsetLseFD,
                                                                      gmOffsetOFD,
                                                                      blockBOffset,
                                                                      rowNum,
                                                                      qSeqlen,
                                                                      qSBlockSize,
                                                                      qNBlockSize,
                                                                      kvSLoopNumTotal,
                                                                      kvSeqlen,
                                                                      static_cast<int32_t>(qSBlockIdx),
                                                                      static_cast<int32_t>(curQNBlockTile),
                                                                      isSplitKV
#ifdef __DAV_C220_VEC__
                                                                      ,
                                                                      rescaleTaskPlan
#endif
            };
        }
#ifdef __DAV_C220_VEC__
        const uint64_t treeMaskTokenBase =
            static_cast<uint64_t>(prevQSeqlenSum) + static_cast<uint64_t>(qSBlockIdx) * curQSBlockTile;
#endif
        for (uint32_t kvSIdx = kvStart; kvSIdx < kvEnd + pipelineDrain; ++kvSIdx) {
            if (kvSIdx < kvEnd) {
                StackDescriptor& desc = descriptors[issuedStackCount % STACK_SLOTS];
                const uint32_t curStackTileMod = issuedStackCount % STACK_SLOTS;
                // Bound split tails by the fixed QK/PV workspace capacity.
                desc.stackSeqTile = AscendC::Std::min(kvStackLen, kvSeqlen - kvSIdx * kvStackLen);
                desc.slot = curStackTileMod;
#ifdef __DAV_C220_CUBE__
                desc.kvSIdx = kvSIdx;
#endif
                desc.taskStateSlot = currentTaskStateSlot;
                desc.firstStack = taskStackCount == 0;
                desc.lastStack = kvSIdx + 1 >= kvEnd;
                uint64_t gmOffsetS = static_cast<uint64_t>(coreIdx * WORKSPACE_BLOCK_SIZE_DB * STACK_SLOTS +
                                                           curStackTileMod * WORKSPACE_BLOCK_SIZE_DB);
                GemmCoord actualBlockShapeQK{rowNum, desc.stackSeqTile, embedQK};
                LayoutS layOutS(rowNum, desc.stackSeqTile, stackSeqTilePad);
#ifdef __DAV_C220_CUBE__
                // MLA absorbed: latent half of QK K is the value cache, so QK
                // source/layout/token stride are PV's; rope tail from rope K.
                AscendC::GlobalTensor<ElementK> gQKSrcLatent = mlaAbsorbed ? gV[gmOffsetV] : gK[gmOffsetK];
                LayoutK layoutQKSrc = mlaAbsorbed ? layoutKLatent : layoutKTemp;
                const uint32_t qkStrideKV = mlaAbsorbed ? static_cast<uint32_t>(strideV) : strideK;
                if constexpr (PAGED_CACHE_FLAG) {
                    blockMmadQK(gQ[gmOffsetQ], gQKSrcLatent, gS[gmOffsetS],
                                gBlockTable[blockBOffset], layoutQTemp, layoutQKSrc,
                                layOutS, actualBlockShapeQK, kvSIdx, kvSLoopNumTotal, pagedBlockSize, qkStrideKV,
                                false, gK[gmOffsetK], 0U, gBlockTable,
                                0U, static_cast<uint32_t>(blockBOffset));
                } else if (mlaAbsorbed) {
                    blockMmadQK(gQ[gmOffsetQ], gQKSrcLatent, gS[gmOffsetS], gBlockTable, layoutQTemp, layoutQKSrc,
                                layOutS, actualBlockShapeQK, kvSIdx, kvSLoopNumTotal, pagedBlockSize, qkStrideKV,
                                false, gK[gmOffsetK], 0U);
                } else if (segNum == 1U) {
                    // One head group per task: keep the upstream single-call
                    // instruction stream (the segment loop costs ~20% here).
                    blockMmadQK(gQ[gmOffsetQ], gK[gmOffsetK], gS[gmOffsetS], gBlockTable, layoutQTemp,
                                layoutKTemp, layOutS, actualBlockShapeQK, kvSIdx, kvSLoopNumTotal, pagedBlockSize,
                                strideK, false, gK[gmOffsetK], 0U);
                } else {
                    LayoutQ layoutSegmentQ(segRows, embed);
                    LayoutS layoutSegmentS(segRows, desc.stackSeqTile, stackSeqTilePad);
                    GemmCoord segmentShapeQK{segRows, desc.stackSeqTile, embed};
                    for (uint32_t seg = 0; seg < segNum; ++seg) {
                        uint64_t kHeadOffset = static_cast<uint64_t>(seg) * kvHeadStrideK;
                        blockMmadQK(gQ[gmOffsetQ + static_cast<uint64_t>(seg * segN) * qHeadStride],
                                    gK[gmOffsetK + kHeadOffset], gS[gmOffsetS + seg * segRows * stackSeqTilePad],
                                    gBlockTable, layoutSegmentQ, layoutKTemp, layoutSegmentS, segmentShapeQK,
                                    kvSIdx, kvSLoopNumTotal, pagedBlockSize, strideK, false,
                                    gK[gmOffsetK + kHeadOffset], 0U, AscendC::GlobalTensor<int32_t>(), 0, 0,
                                    seg * segL1Stride);
                    }
                }
                if (kvSIdx == kvEnd - 1) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
                }
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#endif
#ifdef __DAV_C220_VEC__
                LayoutP layOutP(rowNum, desc.stackSeqTile, stackSeqTilePad);
                uint64_t gmOffsetP = gmOffsetS;
                const uint32_t kvSStartIdx = kvSIdx * kvStackLen;
                epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], layOutP, layOutS, actualBlockShapeQK,
                                      softmaxTaskPlan, desc.firstStack, qSBlockSize, curStackTileMod,
                                      desc.taskStateSlot, qkReady, softmaxPingPongFlag, gTreeMask,
                                      treeMaskTokenBase, kvSStartIdx, treeMaskStride, gTreeMaskPacked,
                                      treeMaskPackedStride, usePackedMask, totalTaskNum, FLASH_DECODE_FLAG && isSplitKV);
                if constexpr (FLASH_DECODE_FLAG) {
                    if (isSplitKV && desc.lastStack && softmaxTaskPlan.rowActualThisSubBlock != 0U) {
                        epilogueOnlineSoftmax.NormalizeMaskedSplit(desc.taskStateSlot, kvSeqlenCur);
                    }
                }
                Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
            }
            if (issuedStackCount >= PRE_LAUNCH) {
                StackDescriptor& pvDesc = descriptors[(issuedStackCount - PRE_LAUNCH) % STACK_SLOTS];
                DelayedPVTaskContext& task = taskContexts[pvDesc.taskStateSlot];
                uint64_t gmOffsetOTmp = static_cast<uint64_t>(coreIdx * WORKSPACE_BLOCK_SIZE_DB * STACK_SLOTS +
                                                              pvDesc.slot * WORKSPACE_BLOCK_SIZE_DB);
                GemmCoord actualBlockShapePV{task.rowNum, embedV, pvDesc.stackSeqTile};
                LayoutOTmp layoutOTmp(task.rowNum, embedV, embedRoundV);
#ifdef __DAV_C220_CUBE__
                uint32_t kvSLoopNumTotal = task.kvSLoopNumTotal;
                LayoutP layoutPTemp(task.rowNum, pvDesc.stackSeqTile, stackSeqTilePad);
                uint64_t gmOffsetP =
                    coreIdx * WORKSPACE_BLOCK_SIZE_DB * STACK_SLOTS + pvDesc.slot * WORKSPACE_BLOCK_SIZE_DB;
                if constexpr (PAGED_CACHE_FLAG) {
                    // Delayed PV derives its page cursor from its own stack, not the current QK task.
                    blockMmadPV.resetBlockStart(pvDesc.kvSIdx, pagedBlockSize);
                    blockMmadPV(gP[gmOffsetP], gV[task.gmOffsetV], gOTmp[gmOffsetOTmp],
                                gBlockTable[task.blockBOffset], layoutPTemp,
                                layoutVTemp, layoutOTmp, actualBlockShapePV, pvDesc.kvSIdx, kvSLoopNumTotal,
                                pagedBlockSize, task.kvLength, strideV, blockStackNum, softmaxReady, false,
                                gV[task.gmOffsetV], 0U, gBlockTable,
                                0U, static_cast<uint32_t>(task.blockBOffset));
                } else if (task.qNBlockSize <= groupSize) {
                    // One head group per task: single PV call, same stream as before.
                    blockMmadPV(gP[gmOffsetP], gV[task.gmOffsetV], gOTmp[gmOffsetOTmp], gBlockTable, layoutPTemp,
                                layoutVTemp, layoutOTmp, actualBlockShapePV, pvDesc.kvSIdx, kvSLoopNumTotal,
                                pagedBlockSize, task.kvLength, strideV, blockStackNum, softmaxReady, false,
                                gV[task.gmOffsetV], 0U);
                } else {
                    // Fused task spanning several KV groups: one PV per group segment.
                    uint32_t pvSegN = AscendC::Std::min(task.qNBlockSize, groupSize);
                    uint32_t pvSegNum = CeilDiv(task.qNBlockSize, pvSegN);
                    uint32_t pvSegRows = task.qSBlockSize * pvSegN;
                    LayoutP layoutSegmentP(pvSegRows, pvDesc.stackSeqTile, stackSeqTilePad);
                    LayoutOTmp layoutSegmentO(pvSegRows, embedV, embedRoundV);
                    GemmCoord segmentShapePV{pvSegRows, embedV, pvDesc.stackSeqTile};
                    for (uint32_t seg = 0; seg < pvSegNum; ++seg) {
                        uint64_t vHeadOffset = static_cast<uint64_t>(seg) * kvHeadStrideV;
                        blockMmadPV(gP[gmOffsetP + seg * pvSegRows * stackSeqTilePad],
                                    gV[task.gmOffsetV + vHeadOffset],
                                    gOTmp[gmOffsetOTmp + seg * pvSegRows * embedRoundV], gBlockTable, layoutSegmentP,
                                    layoutVTemp, layoutSegmentO, segmentShapePV, pvDesc.kvSIdx, kvSLoopNumTotal,
                                    pagedBlockSize, task.kvLength, strideV, blockStackNum, softmaxReady,
                                    false, gV[task.gmOffsetV + vHeadOffset], 0U,
                                    AscendC::GlobalTensor<int32_t>(), 0, 0, seg == 0);
                    }
                }
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady);
#endif
#ifdef __DAV_C220_VEC__
                LayoutO layoutO(task.qSeqlen, qHeads * embedV);
                LayoutUpdate layoutUpdate(task.rowNum, embedV, embedRoundV);
                LayoutLse layoutLse(qHeads, totalQTokens);
                uint64_t gmOffsetUpdate = (uint64_t)(coreIdx * WORKSPACE_BLOCK_SIZE_DB);

                if constexpr (FLASH_DECODE_FLAG) {
                    LayoutLse layoutgmLse(task.qSBlockSize, task.qNBlockSize);
                    LayoutLse layoutgmLo(task.qSBlockSize, embedV * task.qNBlockSize);
                    typename EpilogueRescaleO::SplitKVParams splitParams;
                    splitParams.isSplitkv = task.isSplitKV;
                    splitParams.gCombineLse = gLseFD[task.gmOffsetLseFD];
                    splitParams.gCombineo = gOFD[task.gmOffsetOFD];
                    splitParams.layoutgmLse = &layoutgmLse;
                    splitParams.layoutgmLo = &layoutgmLo;

                    epilogueRescaleO(gO[task.gmOffsetO], gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate],
                                     gLse[task.gmOffsetLse], layoutO, layoutOTmp, layoutUpdate, layoutLse,
                                     actualBlockShapePV, task.rescaleTaskPlan, pvReady, task.qSBlockSize,
                                     task.qNBlockSize, pvDesc.firstStack, pvDesc.lastStack, pvDesc.slot,
                                     pvDesc.taskStateSlot, splitParams, 0, 0, 0, 0, 1, static_cast<uint32_t>(strideO),
                                     static_cast<uint32_t>(oHeadStride));
                } else {
                    epilogueRescaleO(
                        gO[task.gmOffsetO], gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate], gLse[task.gmOffsetLse],
                        layoutO, layoutOTmp, layoutUpdate, layoutLse, actualBlockShapePV, task.rescaleTaskPlan, pvReady,
                        task.qSBlockSize, task.qNBlockSize, pvDesc.firstStack, pvDesc.lastStack, pvDesc.slot,
                        pvDesc.taskStateSlot, typename EpilogueRescaleO::SplitKVParams(), 0,
                        static_cast<int32_t>(task.qSeqlen), task.qSeqlen, task.qSBlockIdx, task.curQNBlockTile,
                        static_cast<uint32_t>(strideO), static_cast<uint32_t>(oHeadStride));
                }
#endif
            }
            ++issuedStackCount;
            ++taskStackCount;
        }
        return !isEmptyTask;
    }

  private:
    uint64_t mm1OutSize;
    uint64_t smOnlineOutSize;
    uint64_t mm2OutSize;
    uint32_t batch;
    uint32_t qHeads;
    uint32_t kvHeads;
    uint32_t embed;
    uint32_t embedV;
    // MLA absorbed decode: QK runs over [latent(embedV) | rope(embed)].
    bool mlaAbsorbed = false;
    uint32_t embedQK = 0;
    uint32_t pagedBlockSize;
    uint32_t maxNumBlocksPerBatch;
    uint32_t firstBatchTaskNum;
    uint32_t totalTaskNum;
    float scaleValue;
    float softcapValue;
    uint32_t totalQTokens;
    uint32_t maxQSeqlen;
    static constexpr uint32_t kvStackLen = MAX_KV_STACK_LEN;
    AscendC::GlobalTensor<uint8_t> gTreeMask;
    uint64_t treeMaskStride = 0;
    AscendC::GlobalTensor<uint8_t> gTreeMaskPacked;
    uint64_t treeMaskPackedStride = 0;
    bool usePackedMask = false;
    // Non-paged dense cache pitch in tokens. Varlen KV uses cu_seqlens_k.
    int64_t kvSeqlenAllocated;

    uint64_t strideQ;
    uint64_t strideO;
    uint64_t strideK;
    uint64_t strideV;
    uint64_t qHeadStride;
    uint64_t oHeadStride;
    uint64_t strideQv; // MLA absorbed: token stride of the latent query
    uint64_t qvHeadStride;
    // MLA absorbed: rope K cache page stride; latent K uses value stride.
    uint64_t keyPageStride;
    uint64_t kvHeadStrideK;
    uint64_t kvHeadStrideV;
    uint32_t embedRound;
    uint32_t embedRoundV;
    uint32_t groupSize;
    // Grouped task geometry: a task may cover several KV groups (MHA tail packing
    // or whole groups per task) and is then executed as per-group segments.
    bool fusedTask = false;
    uint32_t taskCoreNum = 0;

    Arch::ForwardResource910<ArchTag> resource;
    Arch::CrossCoreFlag qkReady{QK_READY_ID};
    Arch::CrossCoreFlag softmaxReady{SOFTMAX_READY_ID};
    Arch::CrossCoreFlag pvReady{PV_READY_ID};
    Gemm::Block::BlockPingPongState pingPongState;

    BlockMmadQK blockMmadQK;
    BlockMmadPV blockMmadPV;
    EpilogueOnlineSoftmax epilogueOnlineSoftmax;
    EpilogueRescaleO epilogueRescaleO;
};

template <class DType, bool PagedCacheFlag, bool HAS_SOFTCAP>
__global__ __aicore__ void TreeInfer(uint64_t fftsAddr, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR blockTables,
                                     GM_ADDR o, GM_ADDR lse, GM_ADDR actualQseqlen, GM_ADDR actualKvseqlen,
                                     GM_ADDR workspace, FAInferTilingParams tiling, GM_ADDR seqUsedQ, GM_ADDR seqUsedKv,
                                     int64_t kvSeqlenAllocated, GM_ADDR qv, GM_ADDR mask, GM_ADDR packedMask,
                                     uint64_t maskStride, uint64_t packedStride)
{
    AscendC::SetSyncBaseAddr(fftsAddr);
    constexpr auto lseMode = Epilogue::LseModeT::OUT_ONLY;
    using ElementQ = DType;
    using LayoutQ = layout::RowMajor;
    using ElementK = DType;
    using LayoutK = layout::ColumnMajor;
    using ElementV = DType;
    using LayoutV = layout::RowMajor;
    using ElementS = float;
    using LayoutS = layout::RowMajor;
    using ElementP = DType;
    using LayoutP = layout::RowMajor;
    using ElementO = DType;
    using LayoutO = layout::RowMajor;
    using ElementLse = float;
    using LayoutLse = layout::RowMajor;
    using ElementMask = uint8_t;
    using LayoutMask = layout::RowMajor;
    using ElementOTmp = float;
    using LayoutOTmp = layout::RowMajor;
    using ElementUpdate = float;
    using LayoutUpdate = layout::RowMajor;

    using L1TileShapeQK = GemmShape<Q_TILE_CEIL, 128, 128>;
    using L0TileShapeQK = GemmShape<128, 128, 128>;
    using DispatchPolicyQK = Gemm::MmadAtlasA2FAIQKT<PagedCacheFlag, false, false>;
    using QType = Gemm::GemmType<ElementQ, LayoutQ>;
    using KType = Gemm::GemmType<ElementK, LayoutK>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using BlockMmadQK = Gemm::Block::BlockMmad<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, QType, KType, SType>;

    using DispatchPolicyOnlineSoftmax = Epilogue::EpilogueAtlasA2OnlineSoftmaxT<lseMode, float, HAS_SOFTCAP>;
    using PType = Gemm::GemmType<ElementP, LayoutP>;
    using maskType = Gemm::GemmType<ElementMask, LayoutMask>;
    using BaseSoftmax = Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType, maskType>;
    using EpilogueOnlineSoftmax = Epilogue::Block::TreeSoftmax910<BaseSoftmax, HAS_SOFTCAP>;

    using L1TileShapePV = GemmShape<128, 128, 256>;
    using L0TileShapePV = GemmShape<128, 128, 128>;
    using DispatchPolicyPV = Gemm::MmadAtlasA2FAIPVT<PagedCacheFlag, false>;
    using VType = Gemm::GemmType<ElementV, LayoutV>;
    using OTmpType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
    using BlockMmadPV = Gemm::Block::BlockMmad<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, PType, VType, OTmpType>;

    using DispatchPolicyRescaleO = Epilogue::EpilogueAtlasA2RescaleOT<lseMode, float>;
    using OType = Gemm::GemmType<ElementO, LayoutO>;
    using OUpdateType = Gemm::GemmType<ElementUpdate, LayoutUpdate>;
    using LseType = Gemm::GemmType<ElementLse, LayoutLse>;
    using EpilogueRescaleO =
        Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, OType, OTmpType, OUpdateType, LseType>;

    using SplitInfoType = splitNode[25];
    using CombineScale = Epilogue::Block::CombineScale<OType, LseType, SplitInfoType>;

    // Keep the shared launch tiling and AICPU metadata ABI untouched.
    FAIKernelParams params{q, k, v, mask, blockTables, actualQseqlen, actualKvseqlen, o, lse, workspace,
                           tiling, nullptr, nullptr, seqUsedQ, seqUsedKv, kvSeqlenAllocated, qv};
    if constexpr (PagedCacheFlag) {
        auto* data = reinterpret_cast<__gm__ FAInferTilingData*>(tiling.tilingDataAddr);
        if (data->flashDecodeFlag != 0U) {
            TreeInferKernel<BlockMmadQK, BlockMmadPV, EpilogueOnlineSoftmax, EpilogueRescaleO, true, true,
                            CombineScale> kernel;
            kernel(params, packedMask, maskStride, packedStride);
            return;
        }
    }
    TreeInferKernel<BlockMmadQK, BlockMmadPV, EpilogueOnlineSoftmax, EpilogueRescaleO, PagedCacheFlag, false,
                    CombineScale> kernel;
    kernel(params, packedMask, maskStride, packedStride);
}

} // namespace Fa3Tree910
