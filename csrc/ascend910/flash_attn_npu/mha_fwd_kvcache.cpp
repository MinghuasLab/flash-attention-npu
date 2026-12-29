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

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "fwd_resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "online_softmax.hpp"
#include "rescale_o.hpp"
#include "init_outputs.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "pv_matmul.hpp"
#include "qk_matmul.hpp"
#include "combine_scale.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "fa_block.h"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#include "kernel_common.hpp"
#include "kernel_operator.h"
#include "tilingdata.h"
#include "drop_mask_compact.h"
using namespace Catlass;
using namespace KernelCommon;

namespace SplitFuse {
template <class BlockMmadQK, class BlockMmadPV, class EpilogueOnlineSoftmax, class EpilogueRescaleO,
          bool PAGED_CACHE_FLAG, FaiKenel::MaskType MASK_TYPE = FaiKenel::MaskType::NO_MASK,
          FaiKenel::inputLayout INPUT_LAYOUT = FaiKenel::inputLayout::BSND, class CombineScale = void,
          bool FLASH_DECODE_FLAG = false>
class FAInferKernel {
  public:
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

    using ElementMask = typename EpilogueOnlineSoftmax::ElementMask;
    using LayoutMask = typename EpilogueOnlineSoftmax::LayoutMask;

    using ElementO = typename EpilogueRescaleO::ElementOutput;
    using LayoutO = typename EpilogueRescaleO::LayoutOutput;

    using ElementOTmp = typename EpilogueRescaleO::ElementInput;
    using LayoutOTmp = typename EpilogueRescaleO::LayoutInput;

    using ElementLse = typename EpilogueRescaleO::ElementLse;
    using LayoutLse = typename EpilogueRescaleO::LayoutLse;

    using ElementUpdate = typename EpilogueRescaleO::ElementUpdate;
    using LayoutUpdate = typename EpilogueRescaleO::LayoutUpdate;

    static constexpr Epilogue::LseModeT LSE_MODE = EpilogueRescaleO::LSE_MODE;

    // SWA empty-window tiles: init output (0) and lse (inf) without running attention.
    using InitOutDispatchPolicy = Epilogue::EpilogueAtlasA2InitOutWhenZero<LSE_MODE>;
    using OTypeInit = Gemm::GemmType<ElementO, LayoutO>;
    using LseTypeInit = Gemm::GemmType<ElementLse, LayoutLse>;
    using EpilogueInitOut = Epilogue::Block::BlockEpilogue<InitOutDispatchPolicy, OTypeInit, LseTypeInit>;

    static constexpr uint32_t STACK_SLOTS = PRE_LAUNCH + 1;
    static constexpr uint32_t MAX_STACK_BLOCKS = MAX_KV_STACK_LEN / 128;
    static constexpr uint32_t SCORE_SLOT_ELEMENTS = Q_TILE_CEIL * MAX_KV_STACK_LEN;

    struct StackDescriptor {
        uint64_t gmOffsetV;
        uint64_t gmOffsetVSrc;
        uint64_t pvCacheOffset;
        bool isAppendBlock;
        bool doCopyback;
        uint64_t gmOffsetO;
        uint64_t gmOffsetLse;
        // Delayed rescale must retain the producing task's split destination.
        uint64_t gmOffsetLseFD;
        uint64_t gmOffsetOFD;
        bool isSplitKV;
        uint64_t blockBOffset;
        uint32_t rowNum;
        uint32_t stackSeqTile;
        uint32_t qSeqlen;
        uint32_t qSBlockSize;
        uint32_t qNBlockSize;
        uint32_t kvSIdx;
        uint32_t kvSLoopNumTotal;
        uint32_t noSkipKvS;
        uint32_t slot;
        uint32_t taskStateSlot;
        uint32_t selectedKvCount;
        uint32_t fineSegmentBits;
        uint32_t selectedKvIndices[MAX_STACK_BLOCKS];
        bool firstStack;
        bool lastStack;
        int32_t invalidSuffixStartRow;
        int32_t invalidPrefixEndRow;
        int32_t qSBlockIdx;
        int32_t curQNBlockTile;
    };

    struct GlobalTensorBundle {
        AscendC::GlobalTensor<ElementQ>& gQ;
        AscendC::GlobalTensor<ElementK>& gK;
        AscendC::GlobalTensor<ElementK>& gV;
        AscendC::GlobalTensor<ElementMask>& gMask;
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
        AscendC::GlobalTensor<ElementP>& gPret;
        AscendC::GlobalTensor<ElementMask>& gDrop;
        AscendC::GlobalTensor<float>& gAlibiSlopes;
        AscendC::GlobalTensor<ElementK>& gKNew;
        AscendC::GlobalTensor<ElementK>& gVNew;
    };

    __aicore__ inline FAInferKernel() {}

    __aicore__ inline void operator()(FAIKernelParams const& params)
    {
        __gm__ FAInferTilingData* fATilingData = reinterpret_cast<__gm__ FAInferTilingData*>(params.tiling);
        mm1OutSize = fATilingData->mm1OutSize;
        smOnlineOutSize = fATilingData->smOnlineOutSize;
        mm2OutSize = fATilingData->mm2OutSize;
        batch = fATilingData->batch;
        qHeads = fATilingData->numHeads;
        kvHeads = fATilingData->kvHeads;
        embed = fATilingData->embeddingSize;
        embedV = fATilingData->embeddingSizeV;
        pagedBlockSize = fATilingData->blockSize;
        maxNumBlocksPerBatch = fATilingData->maxNumBlocksPerBatch;
        firstBatchTaskNum = fATilingData->firstBatchTaskNum;
        totalTaskNum = fATilingData->totalTaskNum;
        blockSize = fATilingData->blockSize;
        maskType = fATilingData->maskType;
        windowSizeLeft = fATilingData->windowSizeLeft;
        windowSizeRight = fATilingData->windowSizeRight;
        alibiSlopesBatchStride = fATilingData->alibiSlopesBatchStride;
        scaleValue = fATilingData->scaleValue;
        softcapValue = fATilingData->softcapValue;
        dropoutValue = fATilingData->dropoutValue;
        maxQSeqlen = fATilingData->maxQSeqlen;
        maxKvSeqlen = fATilingData->maxKvSeqlen;
        dropMaskCompactFlag = dropoutValue > 0.0f ? fATilingData->dropMaskCompact : 0U;
        dropMaskMetaDevice = fATilingData->dropMaskMetaDevice;
        cachedDropMetaBatch = 0xFFFFFFFFU;
        kvNewSeqlen = fATilingData->kvNewSeqlen;
        kvCacheSeqlen = fATilingData->kvCacheSeqlen;

        // FD workspace sizing: reserve head of workspace for gLseFD/gOFD.
        uint64_t Lsesize = 0;
        uint64_t Losize = 0;
        if constexpr (FLASH_DECODE_FLAG) {
            Lsesize = fATilingData->splitLseTotalSize;
            Losize = fATilingData->splitOTotalSize;
        }

        AscendC::GlobalTensor<ElementQ> gQ;
        gQ.SetGlobalBuffer((__gm__ ElementQ*)params.q);
        AscendC::GlobalTensor<ElementK> gK;
        gK.SetGlobalBuffer((__gm__ ElementK*)params.k);
        AscendC::GlobalTensor<ElementK> gV;
        gV.SetGlobalBuffer((__gm__ ElementK*)params.v);
        AscendC::GlobalTensor<ElementMask> gMask;
        gMask.SetGlobalBuffer((__gm__ ElementMask*)params.mask);
        AscendC::GlobalTensor<int32_t> gBlockTable;
        gBlockTable.SetGlobalBuffer((__gm__ int32_t*)(params.blockTables));
        AscendC::GlobalTensor<int32_t> gActualQseqlen;
        gActualQseqlen.SetGlobalBuffer((__gm__ int32_t*)params.actualQseqlen);
        AscendC::GlobalTensor<int32_t> gActualKvseqlen;
        gActualKvseqlen.SetGlobalBuffer((__gm__ int32_t*)params.actualKvseqlen);
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        AscendC::GlobalTensor<ElementLse> gLse;
        gLse.SetGlobalBuffer((__gm__ ElementLse*)params.lse);
        AscendC::GlobalTensor<float> gAlibiSlopes;
        gAlibiSlopes.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.alibiSlopes));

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

        AscendC::GlobalTensor<ElementP> gPret;
        gPret.SetGlobalBuffer((__gm__ ElementP*)(fATilingData->pDevice));
        AscendC::GlobalTensor<ElementMask> gDrop;
        gDrop.SetGlobalBuffer((__gm__ ElementMask*)(fATilingData->dropMaskDevice));

        // Append-KV newkv tensors (nullptr when kvNewSeqlen == 0).
        AscendC::GlobalTensor<ElementK> gKNew;
        gKNew.SetGlobalBuffer((__gm__ ElementK*)params.kNew);
        AscendC::GlobalTensor<ElementK> gVNew;
        gVNew.SetGlobalBuffer((__gm__ ElementK*)params.vNew);
        // Append-KV per-batch cache-batch indices / left padding (GM params).

        GlobalTensorBundle globalTensors{
            gQ,   gK, gV, gMask, gBlockTable, gActualQseqlen, gActualKvseqlen, gO,           gLse,  gLseFD,
            gOFD, gS, gP, gOTmp, gOUpdate,    gPret,          gDrop,           gAlibiSlopes, gKNew, gVNew};

        kvSeqlenAllocated = static_cast<uint64_t>(params.kvSeqlenAllocated);
        // Fixed attention passes no length array; KV-cache passes per-batch
        // lengths, including for a dense cache without append or paging.
        hasActualKvSeqlen = params.actualKvseqlen != nullptr;
        // Q/K/V keep the input-layout strides: BNSD (B,H,S,D) reads its head planes
        // in place (token stride = head dim, head plane = S_alloc wide for KV), while
        // BSND/TND are token-major.
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::BNSD) {
            strideQ = static_cast<uint64_t>(embed);
            strideK = static_cast<uint64_t>(embed);
            strideV = static_cast<uint64_t>(embedV);
            qHeadStride = static_cast<uint64_t>(maxQSeqlen) * embed;
            kvHeadStrideK = kvSeqlenAllocated * embed;
            kvHeadStrideV = kvSeqlenAllocated * embedV;
        } else {
            strideQ = static_cast<uint64_t>(qHeads * embed);
            strideK = static_cast<uint64_t>(kvHeads * embed);
            strideV = static_cast<uint64_t>(kvHeads * embedV);
            qHeadStride = static_cast<uint64_t>(embed);
            kvHeadStrideK = static_cast<uint64_t>(embed);
            kvHeadStrideV = static_cast<uint64_t>(embedV);
        }
        // O is written as contiguous BSND (b, s, h, dv) regardless of the input
        // layout: the token stride is qHeads*embedV and the head stride is embedV.
        strideO = static_cast<uint64_t>(qHeads * embedV);
        oHeadStride = static_cast<uint64_t>(embedV);
        stridePret = static_cast<uint64_t>(maxQSeqlen * maxKvSeqlen);
        strideDrop = static_cast<uint64_t>(maxQSeqlen * CeilDiv(maxKvSeqlen, 8));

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

        uint32_t kDynNum = RoundUp(embed, NUM_128);
        kDynNum = kDynNum < NUM_256 ? NUM_256 : kDynNum;
        uint32_t maxQKPL1Size = L1_MAX_SIZE - embedV * MAX_KV_STACK_LEN * sizeof(ElementV);
        uint32_t maxQL1Size = Q_TILE_CEIL * kDynNum * sizeof(ElementQ);
        uint32_t maxNDynNum =
            ((maxQKPL1Size - maxQL1Size) / kDynNum / sizeof(ElementV) / DOUBLE_BUFFER) / NUM_32 * NUM_32;

        uint32_t nDynNum = maxNDynNum < L1_MAX_N_NUM ? maxNDynNum : L1_MAX_N_NUM;
        nDynNum = L1_MAX_N_NUM % nDynNum != 0 ? RoundDown((nDynNum - 1), NUM_32) : nDynNum;

        uint32_t L1_QK_SIZE = BlockMmadQK::L1TileShape::M * kDynNum * sizeof(ElementQ);
        blockMmadQK.SetPingPongState(&pingPongState);
        blockMmadPV.SetPingPongState(&pingPongState);
        uint32_t kPVDynNum = nDynNum * kDynNum / BlockMmadPV::L1TileShape::M;
        // Append-KV QK writeback staging (ND copy of the new-K sub-tile), placed after
        // the QK/PV shared K/P region and the PV V region (the K and P tiles share one
        // L1 region across the QK/PV phases, so it must not be counted twice).
        uint32_t ndCopyL1Offset = L1_QK_SIZE + nDynNum * kDynNum * sizeof(ElementK) * DOUBLE_BUFFER +
                                  embedV * MAX_KV_STACK_LEN * sizeof(ElementV);
        blockMmadQK.init(resource, nDynNum, kDynNum, MAX_KV_STACK_LEN, 0, ndCopyL1Offset);
        blockMmadPV.init(resource, nDynNum, kPVDynNum, MAX_KV_STACK_LEN, L1_QK_SIZE);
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

        epilogueOnlineSoftmax.init(resource, scaleValue, softcapValue, gPret, stridePret, gDrop, strideDrop,
                                   maxKvSeqlen, gAlibiSlopes);
        epilogueRescaleO.init(resource, dropoutValue);

        coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
#endif
        uint32_t softmaxPingPongFlag = 0;
        embedRound = RoundUp(embed, FaiKenel::BLOCK_SIZE);
        embedRoundV = RoundUp(embedV, FaiKenel::BLOCK_SIZE);
        groupSize = qHeads / kvHeads;
        fusedTask = fATilingData->fusedTask != 0U && !PAGED_CACHE_FLAG && kvNewSeqlen == 0U && !FLASH_DECODE_FLAG;
        taskCoreNum = fATilingData->shapeCoreNum != 0U ? fATilingData->shapeCoreNum : coreNum;

        totalQTokens = 0;
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
            totalQTokens = static_cast<uint32_t>(gActualQseqlen.GetValue(batch));
        }

        StackDescriptor descriptors[STACK_SLOTS];
        uint32_t issuedStackCount = 0;
        uint32_t taskStateSequence = 0;

        if constexpr (FLASH_DECODE_FLAG) {
            const bool idleCoreFD = (fATilingData->needCoreNum != 0U) && (coreIdx >= fATilingData->needCoreNum);
            // Idle cores must still participate in the combine synchronization below.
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

                for (uint32_t BIdx = startBIdx; BIdx <= endBIdx; BIdx++) {
                    uint32_t qSeqlenCur = maxQSeqlen;
                    uint32_t kvSeqlenCur = maxKvSeqlen;
                    if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
                        uint32_t prevQSeqlenSum = static_cast<uint32_t>(gActualQseqlen.GetValue(BIdx));
                        qSeqlenCur = static_cast<uint32_t>(gActualQseqlen.GetValue(BIdx + 1)) - prevQSeqlenSum;
                        if constexpr (!PAGED_CACHE_FLAG) {
                            uint32_t prevKvSeqlenSum = static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx));
                            kvSeqlenCur = static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx + 1)) - prevKvSeqlenSum;
                        } else {
                            kvSeqlenCur = static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx)) + kvNewSeqlen;
                        }
                    } else if (PAGED_CACHE_FLAG) {
                        kvSeqlenCur = static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx));
                    }

                    uint32_t curQNBlockTileTmp = GetQNBlockTile(qSeqlenCur, groupSize);
                    uint32_t qNBlockNumPerGroupTmp = CeilDiv(groupSize, curQNBlockTileTmp);
                    uint32_t curQNBlockNumTmp = qNBlockNumPerGroupTmp * kvHeads;
                    uint32_t curQSBlockTileTmp = GetQSBlockTile(kvSeqlenCur);
                    uint32_t curQSBlockNumTmp = CeilDiv(qSeqlenCur, curQSBlockTileTmp);
                    uint32_t curKSBlockNumTmp = CeilDiv(kvSeqlenCur, MAX_KV_STACK_LEN);
                    if (kvNewSeqlen != 0U) {
                        curKSBlockNumTmp =
                            CeilDiv(static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx)), MAX_KV_STACK_LEN) +
                            CeilDiv(kvNewSeqlen, MAX_KV_STACK_LEN);
                    }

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
                                runMainLoop(coreIdx, BIdx, (uint32_t)n1Idx, (uint32_t)s1Idx, isSplitKV, stS2IdxNow,
                                            enS2IdxNow, gmOffsetLseFD, gmOffsetOFD, globalTensors, descriptors,
                                            currentTaskStateSlot, issuedStackCount, pipelineDrain, softmaxPingPongFlag);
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
            fa_fused::TaskShape fusedShape{};
            if (fusedTask && INPUT_LAYOUT != FaiKenel::inputLayout::TND) {
                // Geometry precomputed by Host/AICPU and carried in the tiling:
                // the core only loads 8 scalars instead of running HeadTile /
                // MakeTaskShape (gcd + divides + loops) in every core.
                fusedShape.normQBlocks = fATilingData->fusedNormQBlocks;
                fusedShape.normHeadTile = fATilingData->fusedNormHeadTile;
                fusedShape.normHeadBlocks = fATilingData->fusedNormHeadBlocks;
                fusedShape.normTasks = fATilingData->fusedNormTasks;
                fusedShape.tailRows = fATilingData->fusedTailRows;
                fusedShape.tailHeadTile = fATilingData->fusedTailHeadTile;
                fusedShape.tailHeadBlocks = fATilingData->fusedTailHeadBlocks;
                fusedShape.totalTasks = fATilingData->fusedTotalTasks;
                if (fusedShape.totalTasks == 0U) { // tiling without the precomputed shape
                    fusedShape = fa_fused::MakeTaskShape(maxQSeqlen, qHeads, kvHeads, batch, taskCoreNum, true);
                }
            }
            for (uint32_t taskIdx = coreIdx; taskIdx < totalTaskNum; taskIdx += uint32_t(coreNum)) {
                while (taskIdx >= curTotalTaskNumTmp) {
                    ++curBatchTmp;
                    preTotalTaskNumTmp = curTotalTaskNumTmp;
                    uint32_t qSeqlenTmp = maxQSeqlen;
                    uint32_t kvSeqlenTmp = maxKvSeqlen;
                    if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
                        uint32_t prevQSeqlenSumTmp = static_cast<uint32_t>(gActualQseqlen.GetValue(curBatchTmp));
                        qSeqlenTmp =
                            static_cast<uint32_t>(gActualQseqlen.GetValue(curBatchTmp + 1)) - prevQSeqlenSumTmp;
                        if constexpr (!PAGED_CACHE_FLAG) {
                            uint32_t prevKvSeqlenSumTmp = static_cast<uint32_t>(gActualKvseqlen.GetValue(curBatchTmp));
                            kvSeqlenTmp =
                                static_cast<uint32_t>(gActualKvseqlen.GetValue(curBatchTmp + 1)) - prevKvSeqlenSumTmp;
                        }
                    }

                    if (fusedTask) {
                        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
                            curTotalTaskNumTmp +=
                                fa_fused::MakeTaskShape(qSeqlenTmp, qHeads, kvHeads, batch, taskCoreNum, false)
                                    .totalTasks;
                        } else {
                            curTotalTaskNumTmp += fusedShape.totalTasks;
                        }
                    } else {
                        uint32_t curQNBlockTileTmp = GetQNBlockTile(qSeqlenTmp, groupSize);
                        uint32_t qNBlockNumPerGroupTmp = CeilDiv(groupSize, curQNBlockTileTmp);
                        uint32_t curQNBlockNumTmp = qNBlockNumPerGroupTmp * kvHeads;
                        uint32_t curQSBlockTileTmp = GetQSBlockTile(kvSeqlenTmp);
                        uint32_t curQSBlockNumTmp = CeilDiv(qSeqlenTmp, curQSBlockTileTmp);
                        curTotalTaskNumTmp += curQNBlockNumTmp * curQSBlockNumTmp;
                    }
                }

                if (curBatchTmp != cachedBatch) {
                    uint32_t qSeqlenCur = fATilingData->maxQSeqlen;
                    if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
                        uint32_t prevQSeqlenSumCur = static_cast<uint32_t>(gActualQseqlen.GetValue(curBatchTmp));
                        qSeqlenCur =
                            static_cast<uint32_t>(gActualQseqlen.GetValue(curBatchTmp + 1)) - prevQSeqlenSumCur;
                    }
                    if (fusedTask) {
                        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
                            fusedShape =
                                fa_fused::MakeTaskShape(qSeqlenCur, qHeads, kvHeads, batch, taskCoreNum, false);
                        }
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
                const bool hasTaskWork = runMainLoop(
                    coreIdx, curBatchTmp, qNBlockIdxCur, qSBlockIdxCur, false, 0, 0, 0, 0, globalTensors, descriptors,
                    currentTaskStateSlot, issuedStackCount, pipelineDrain, softmaxPingPongFlag, fusedHeadTile);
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
#endif
        AscendC::PipeBarrier<PIPE_ALL>();

        if constexpr (FLASH_DECODE_FLAG) {
            AscendC::SyncAll();
#ifdef __DAV_C220_VEC__
            CombineScale combineScale;
            combineScale.init(resource);
            combineScale(qHeads, fATilingData->totalSplitNodeNum, embedV, fATilingData->splitInfo, gLseFD, gOFD, gO,
                         gActualQseqlen, INPUT_LAYOUT == FaiKenel::inputLayout::TND, maxQSeqlen,
                         (LSE_MODE == Epilogue::LseModeT::OUT_ONLY), gLse, totalQTokens);
#endif
        }
    }

    __aicore__ inline bool runMainLoop(uint32_t coreIdx, uint32_t BIdx, uint32_t qNBlockIdx, uint32_t qSBlockIdx,
                                       bool isSplitKV, int32_t stS2IdxNow, int32_t enS2IdxNow, uint64_t gmOffsetLseFD,
                                       uint64_t gmOffsetOFD, GlobalTensorBundle& globalTensors,
                                       StackDescriptor (&descriptors)[STACK_SLOTS],
                                       const uint32_t& currentTaskStateSlot, uint32_t& issuedStackCount,
                                       uint32_t pipelineDrain, uint32_t& softmaxPingPongFlag,
                                       uint32_t fusedHeadTile = 0)
    {
        auto& gQ = globalTensors.gQ;
        auto& gK = globalTensors.gK;
        auto& gV = globalTensors.gV;
        auto& gMask = globalTensors.gMask;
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
        auto& gPret = globalTensors.gPret;
        auto& gDrop = globalTensors.gDrop;
        auto& gKNew = globalTensors.gKNew;
        auto& gVNew = globalTensors.gVNew;

        const bool appendKVFlag = (kvNewSeqlen != 0U);
        uint32_t qSeqlen = maxQSeqlen;
        // total S = old + new
        // TODO: modify to constexpr, change appendKVFlag to template param
        uint32_t kvSeqlenOld;
        if (hasActualKvSeqlen) {
            kvSeqlenOld = static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx));
        } else {
            kvSeqlenOld = maxKvSeqlen;
        }
        uint32_t kvSeqlen = kvSeqlenOld + (appendKVFlag ? kvNewSeqlen : 0U);
        uint32_t prevQSeqlenSum = 0;
        uint64_t prevKvSeqlenSum = 0;

        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
            prevQSeqlenSum = static_cast<uint32_t>(gActualQseqlen.GetValue(BIdx));
            qSeqlen = static_cast<uint32_t>(gActualQseqlen.GetValue(BIdx + 1)) - prevQSeqlenSum;
            if constexpr (!PAGED_CACHE_FLAG) {
                // gActualKvseqlen holds prefix sums; append uses the capacity-aligned
                // per-batch cache layout, so the offset is kvCacheSeqlen-stepped.
                kvSeqlen = static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx + 1)) -
                           static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx));
                kvSeqlenOld = kvSeqlen;
                prevKvSeqlenSum =
                    appendKVFlag ? BIdx * kvCacheSeqlen : static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx));
            }
        } else {
            // BSND: Q/O/LSE per-batch storage step is maxQSeqlen.
            prevQSeqlenSum = BIdx * maxQSeqlen;
            if constexpr (!PAGED_CACHE_FLAG) {
                if (appendKVFlag) {
                    // Capacity-aligned cache: cache batch occupies [BIdx * kvCacheSeqlen, ...).
                    prevKvSeqlenSum = BIdx * kvCacheSeqlen;
                } else {
                    // Dense KV-cache lengths bound attention, not its storage.
                    // Ordinary fixed attention has no length array and retains
                    // the shape-derived BSND stride.
                    prevKvSeqlenSum =
                        static_cast<uint64_t>(BIdx) * (hasActualKvSeqlen ? kvSeqlenAllocated : maxKvSeqlen);
                }
            }
        }

        // TND non-paged read the per-batch old length from prefix sums; re-add new.
        if (appendKVFlag) {
            kvSeqlen = kvSeqlenOld + kvNewSeqlen;
        }

        uint64_t qBOffset = static_cast<uint64_t>(prevQSeqlenSum) * strideQ;
        uint64_t kBOffset = 0;
        uint64_t vBOffset = 0;
        uint64_t blockBOffset = 0;
        if constexpr (!PAGED_CACHE_FLAG) {
            kBOffset = static_cast<uint64_t>(prevKvSeqlenSum) * strideK;
            vBOffset = static_cast<uint64_t>(prevKvSeqlenSum) * strideV;
        } else {
            blockBOffset = static_cast<uint64_t>(BIdx) * static_cast<uint64_t>(maxNumBlocksPerBatch);
        }
        uint64_t oBOffset = static_cast<uint64_t>(prevQSeqlenSum) * strideO;
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::BNSD) {
            // BNSD QKV batches are S_alloc-aligned head planes: the batch base advances
            // by the whole plane, never by prevQSeqlenSum/prevKvSeqlenSum * token stride
            // (strideQ == embed here, so the BSND formula would be off by qHeads).
            // O is untouched here: it is contiguous BSND and uses the formula above.
            qBOffset = static_cast<uint64_t>(BIdx) * qHeads * qHeadStride;
            if constexpr (!PAGED_CACHE_FLAG) {
                kBOffset = static_cast<uint64_t>(BIdx) * kvHeads * kvHeadStrideK;
                vBOffset = static_cast<uint64_t>(BIdx) * kvHeads * kvHeadStrideV;
            }
        }
        // LSE output is head-major (BNS for BSND, NT for TND). The batch base and the
        // per-head stride depend on layout:
        //   TND  -> {num_heads, total_q}:  batch folded into global token, head stride = totalQTokens
        //   BSND -> {batch, num_heads, seqlen_q}: batch base = prevQSeqlenSum*qHeads, head stride = maxQSeqlen
        uint64_t lseBOffset;
        uint32_t lseHeadStride;
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
            lseBOffset = static_cast<uint64_t>(prevQSeqlenSum);
            lseHeadStride = totalQTokens;
        } else {
            lseBOffset = static_cast<uint64_t>(prevQSeqlenSum) * qHeads;
            lseHeadStride = maxQSeqlen;
        }

        uint32_t curQNBlockTile = fusedHeadTile != 0U ? fusedHeadTile : GetQNBlockTile(qSeqlen, groupSize);
        uint32_t curQSBlockTile = GetQSBlockTile(kvSeqlen);
        uint32_t curQSBlockNum = CeilDiv(qSeqlen, curQSBlockTile);
        uint32_t curKSBlockNum = CeilDiv(kvSeqlen, MAX_KV_STACK_LEN);
        if (appendKVFlag) {
            curKSBlockNum = CeilDiv(kvSeqlenOld, MAX_KV_STACK_LEN) + CeilDiv(kvNewSeqlen, MAX_KV_STACK_LEN);
        }

        uint32_t kvNIdx;
        uint32_t qNStartIdx;
        uint32_t qNBlockSize;
        if (fusedHeadTile != 0U) {
            // Whole KV groups per task: the head slice may span several groups.
            qNStartIdx = qNBlockIdx * curQNBlockTile;
            kvNIdx = qNStartIdx / groupSize;
            qNBlockSize = AscendC::Std::min(curQNBlockTile, qHeads - qNStartIdx);
            if (curQNBlockTile < groupSize && groupSize % curQNBlockTile != 0U) {
                // In-group slice (odd GQA group): task `qNBlockIdx` is a slice of KV
                // group `kvNIdx`, the same numbering fa_fused::HeadBlocks uses.
                // Inlined on purpose - a call here cost 25~45% on causal MHA/GQA.
                uint32_t qNBlockNumPerGroup = CeilDiv(groupSize, curQNBlockTile);
                uint32_t qNBlockIdxCurGroup = qNBlockIdx % qNBlockNumPerGroup;
                kvNIdx = qNBlockIdx / qNBlockNumPerGroup;
                qNStartIdx = kvNIdx * groupSize + qNBlockIdxCurGroup * curQNBlockTile;
                qNBlockSize = AscendC::Std::min(curQNBlockTile, groupSize - qNBlockIdxCurGroup * curQNBlockTile);
            }
        } else {
            uint32_t qNBlockNumPerGroup = CeilDiv(groupSize, curQNBlockTile);
            uint32_t qNBlockIdxCurGroup = qNBlockIdx % qNBlockNumPerGroup;
            kvNIdx = qNBlockIdx / qNBlockNumPerGroup;
            qNStartIdx = kvNIdx * groupSize + qNBlockIdxCurGroup * curQNBlockTile;
            qNBlockSize = AscendC::Std::min(curQNBlockTile, groupSize - qNBlockIdxCurGroup * curQNBlockTile);
        }
        uint32_t lseTokenOffset = qSBlockIdx * curQSBlockTile;

        uint64_t gmOffsetQ = qBOffset + static_cast<uint64_t>(qSBlockIdx * curQSBlockTile) * strideQ +
                             static_cast<uint64_t>(qNStartIdx) * qHeadStride;
        uint64_t gmOffsetK = kBOffset + static_cast<uint64_t>(kvNIdx) * kvHeadStrideK;
        uint64_t gmOffsetV = vBOffset + static_cast<uint64_t>(kvNIdx) * kvHeadStrideV;
        // newkv are (b, s_new, h_k, d); batch b starts at b * kvNewSeqlen tokens.
        uint64_t gmOffsetKNew =
            appendKVFlag ? static_cast<uint64_t>(BIdx) * kvNewSeqlen * strideK + static_cast<uint64_t>(kvNIdx * embed)
                         : 0;
        uint64_t gmOffsetVNew =
            appendKVFlag ? static_cast<uint64_t>(BIdx) * kvNewSeqlen * strideV + static_cast<uint64_t>(kvNIdx * embedV)
                         : 0;
        uint64_t gmOffsetO = oBOffset + static_cast<uint64_t>(qSBlockIdx * curQSBlockTile) * strideO +
                             static_cast<uint64_t>(qNStartIdx) * oHeadStride;
        // head-major: base + head*headStride + qToken
        uint64_t gmOffsetLse =
            lseBOffset + static_cast<uint64_t>(qNStartIdx) * lseHeadStride + static_cast<uint64_t>(lseTokenOffset);

        uint64_t gmOffsetPret = static_cast<uint64_t>(BIdx * qHeads + qNStartIdx) * stridePret +
                                static_cast<uint64_t>(qSBlockIdx * curQSBlockTile) * maxKvSeqlen;
        uint32_t dropRowBytes = static_cast<uint32_t>(CeilDiv(maxKvSeqlen, 8));
        uint64_t dropHeadStride = strideDrop;
        uint64_t dropSampleBase = static_cast<uint64_t>(BIdx * qHeads) * strideDrop;
        if (dropMaskCompactFlag != 0U) {
            if (BIdx != cachedDropMetaBatch) {
                __gm__ const DropMaskBatchMeta* metaPtr =
                    reinterpret_cast<__gm__ const DropMaskBatchMeta*>(dropMaskMetaDevice);
                cachedDropMetaBatch = BIdx;
                cachedDropMetaBase = metaPtr[BIdx].baseBytes;
                cachedDropMetaRowBytes = metaPtr[BIdx].rowBytes;
            }
            dropRowBytes = cachedDropMetaRowBytes;
            dropHeadStride = static_cast<uint64_t>(qSeqlen) * dropRowBytes;
            dropSampleBase = cachedDropMetaBase;
        }
        uint64_t gmOffsetDrop = dropSampleBase + static_cast<uint64_t>(qNStartIdx) * dropHeadStride +
                                static_cast<uint64_t>(qSBlockIdx * curQSBlockTile) * dropRowBytes;

        uint32_t qSBlockSize =
            (qSBlockIdx == (curQSBlockNum - 1U)) ? (qSeqlen - qSBlockIdx * curQSBlockTile) : curQSBlockTile;
        uint32_t rowNum = qSBlockSize * qNBlockSize;
        uint32_t segN = AscendC::Std::min(qNBlockSize, groupSize);
        uint32_t segNum = CeilDiv(qNBlockSize, segN);
        uint32_t segRows = qSBlockSize * segN;
        uint32_t segL1Stride = RoundUp(segRows, FaiKenel::BLOCK_SIZE) * embedRound;

        uint32_t noSkipKvS = kvSeqlen;
        uint32_t kvSLoopNumTotal = 0;
        uint32_t kvStart = 0;
        int64_t windowSizeLeftStartLen = 0;
        int64_t windowSizeLeftEndLen = 0;
        int64_t windowSizeRightStartLen = 0;
        int64_t windowSizeRightEndLen = 0;
        bool notPreMask = true;
        bool notNextMask = true;
        int32_t invalidSuffixStartRow = 0;     // 0 disables suffix clearing.
        int32_t invalidPrefixEndRow = qSeqlen; // qSeqlen disables prefix clearing.
        bool startsWithMaskTile = false;
        bool startsWithMaskThenNomaskFlag = false;
        // Host dispatch and the metadata producer select the same mask family.
        // Keep finite-window clipping out of full/causal kernel instantiations;
        // the signed 64-bit window bounds remain intact in the SWA family.
        if constexpr (MASK_TYPE == FaiKenel::MaskType::MASK_CAUSAL) {
            int64_t diffS = static_cast<int64_t>(kvSeqlen) - static_cast<int64_t>(qSeqlen);
            int64_t causalKvEnd = static_cast<int64_t>((qSBlockIdx + 1U) * curQSBlockTile) + diffS;
            causalKvEnd = causalKvEnd < 0 ? 0 : causalKvEnd;
            noSkipKvS = AscendC::Std::min(causalKvEnd, static_cast<int64_t>(kvSeqlen));
            kvSLoopNumTotal = CeilDiv(noSkipKvS, MAX_KV_STACK_LEN);
            invalidPrefixEndRow = qSeqlen > kvSeqlen ? static_cast<int32_t>(qSeqlen - kvSeqlen) : invalidPrefixEndRow;
        } else if constexpr (MASK_TYPE == FaiKenel::MaskType::MASK_SWA) {
            // Apply the API's bottom-right window to the actual sequence.
            // Do arithmetic in signed 64-bit before clipping or converting to
            // block indices; declared ragged bounds can be much larger than Q/K.
            const int64_t qLength = static_cast<int64_t>(qSeqlen);
            const int64_t kvLength = static_cast<int64_t>(kvSeqlen);
            const int64_t seqDiff = kvLength - qLength;
            const int64_t qBlockBase = static_cast<int64_t>(qSBlockIdx) * curQSBlockTile;
            notPreMask = windowSizeLeft < 0 || windowSizeLeft >= kvLength - 1;
            notNextMask = windowSizeRight < 0 || windowSizeRight >= qLength - 1;
            if (!notPreMask) {
                const int64_t leftOrigin = seqDiff - windowSizeLeft;
                windowSizeLeftStartLen = qBlockBase + leftOrigin;
                windowSizeLeftEndLen = windowSizeLeftStartLen + qSBlockSize;
                const int64_t firstKey =
                    AscendC::Std::min(kvLength, AscendC::Std::max(int64_t{0}, windowSizeLeftStartLen));
                kvStart = static_cast<uint32_t>(firstKey) / MAX_KV_STACK_LEN;
                if (windowSizeLeftEndLen > kvLength) {
                    invalidSuffixStartRow = static_cast<int32_t>(
                        AscendC::Std::min(qLength, AscendC::Std::max(int64_t{0}, kvLength - leftOrigin)));
                }
            }
            if (!notNextMask) {
                const int64_t rightOrigin = seqDiff + windowSizeRight;
                windowSizeRightStartLen = qBlockBase + rightOrigin;
                // Exclusive upper bound: the inclusive end of the last row + 1.
                windowSizeRightEndLen = windowSizeRightStartLen + qSBlockSize;
                const int64_t endKey =
                    AscendC::Std::min(kvLength, AscendC::Std::max(int64_t{0}, windowSizeRightEndLen));
                noSkipKvS = static_cast<uint32_t>(endKey);
                if (windowSizeRightStartLen < 0) {
                    invalidPrefixEndRow =
                        static_cast<int32_t>(AscendC::Std::min(qLength, AscendC::Std::max(int64_t{0}, -rightOrigin)));
                }
            }
            kvSLoopNumTotal = CeilDiv(noSkipKvS, MAX_KV_STACK_LEN);
        } else {
            noSkipKvS = kvSeqlen;
            kvSLoopNumTotal = CeilDiv(noSkipKvS, MAX_KV_STACK_LEN);
        }

        // Match FA GPU split-KV: n_block_min/max = split ∩ window (do not overwrite SWA).
        uint32_t winKvStart = kvStart;
        uint32_t winKvEnd = kvSLoopNumTotal;
        uint32_t kvEnd = winKvEnd;

        // Append-KV phase split: [0, kvStartOld) reads the cache,
        // [kvStartOld, kvEnd) reads newkv and writes it back to the cache
        // (writeback must run even for fully-masked tiles).
        uint32_t kvStartOld = 0;
        uint32_t kvLoopNumTotalNew = 0;
        uint32_t kvSLoopNumTotalOld = kvSLoopNumTotal;
        if (appendKVFlag) {
            kvSLoopNumTotalOld =
                CeilDiv(AscendC::Std::max((int64_t)0, AscendC::Std::min(static_cast<int64_t>(noSkipKvS),
                                                                        static_cast<int64_t>(kvSeqlenOld))),
                        (int64_t)MAX_KV_STACK_LEN);
            // Phase indices count the old blocks actually issued after causal
            // clipping. The logical new-KV origin remains kvSeqlenOld below.
            // Using ceil(oldLength / tile) here skips new blocks when the
            // writeback owner's Q tile has a fully masked old-KV prefix.
            kvStartOld = kvSLoopNumTotalOld;
            kvLoopNumTotalNew = CeilDiv(kvNewSeqlen, MAX_KV_STACK_LEN);
            kvSLoopNumTotal = kvSLoopNumTotalOld + kvLoopNumTotalNew;
            kvEnd = kvSLoopNumTotal;
            // winKvEnd must be the per-phase total (v3 captures it after
            // the append update) so the FD fdEnd fallback covers old+new.
            winKvEnd = kvSLoopNumTotal;
        }

        // FD cap runs AFTER the append update (v3 order): the coreInfo S2
        // slice is final and must not be overridden by append's kvEnd.
        if constexpr (FLASH_DECODE_FLAG) {
            uint32_t fdStart = static_cast<uint32_t>(stS2IdxNow);
            uint32_t fdEnd =
                (enS2IdxNow == static_cast<int32_t>(curKSBlockNum)) ? winKvEnd : static_cast<uint32_t>(enS2IdxNow);
            kvStart = AscendC::Std::max(fdStart, winKvStart);
            kvEnd = AscendC::Std::min(fdEnd, winKvEnd);
            if constexpr (MASK_TYPE == FaiKenel::MaskType::MASK_CAUSAL) {
                // A split sees no keys until the causal window reaches its first logical key.
                // Appended KV starts at the actual cache length, even for a partial last page.
                if (qSeqlen > 1U && isSplitKV && kvStart != 0U && kvStart < kvEnd) {
                    const uint32_t firstKey = appendKVFlag && kvStart >= kvStartOld
                                                  ? kvSeqlenOld + (kvStart - kvStartOld) * MAX_KV_STACK_LEN
                                                  : kvStart * MAX_KV_STACK_LEN;
                    const uint32_t remaining = kvSeqlen - firstKey;
                    if (__builtin_expect(remaining < qSeqlen, false)) {
                        invalidPrefixEndRow = static_cast<int32_t>(qSeqlen - remaining);
                    }
                }
            }
        }

        int32_t stackSeqCount = 0;
        uint32_t preKVNum = PRE_LAUNCH;
        uint32_t blockStackNum = (MAX_KV_STACK_LEN - 1 + pagedBlockSize) / pagedBlockSize;
        uint32_t stackSeqTile = MAX_KV_STACK_LEN;
        uint32_t stackSeqTilePad = MAX_KV_STACK_LEN;
        uint32_t taskStackCount = 0;

        const bool isEmptyTask = kvStart >= kvEnd;
        if (__builtin_expect(isEmptyTask, false)) {
#ifdef __DAV_C220_VEC__
            if (!isSplitKV) {
                // layoutOInit.shape(1) is the O token stride (the dst row gap source):
                // qHeads*embedV for the contiguous BSND output of every input layout.
                LayoutO layoutOInit(qSeqlen, qHeads * embedV);
                LayoutLse layoutLseInit(qHeads, lseHeadStride);
                EpilogueInitOut epilogueInitOut(resource);
                epilogueInitOut(gO[gmOffsetO], gLse[gmOffsetLse], layoutOInit, layoutLseInit, qSBlockSize, qNBlockSize,
                                embedV, oHeadStride);
            }
#endif
            if (pipelineDrain == 0) {
                return false;
            }
            // A final empty task still drains the preceding tasks' delayed PV.
            kvStart = kvEnd;
        }

#ifdef __DAV_C220_VEC__
        int64_t qKSeqDiff = static_cast<int64_t>(kvSeqlen) - static_cast<int64_t>(qSeqlen);
        // ALiBi uses the same signed bottom-right alignment as the window.
        int64_t qSBlockBaseIdx = qSBlockIdx * curQSBlockTile;
        int64_t qNBlockBaseIdx = qNStartIdx;
        int64_t slopesBatchOffset = static_cast<int64_t>(BIdx) * alibiSlopesBatchStride;
#endif
#ifdef __DAV_C220_CUBE__
        LayoutQ layoutQTemp(rowNum, embed);
        LayoutK layoutKTemp(strideK, stackSeqTile);
        LayoutV layoutVTemp(stackSeqTile, strideV);
        if (!isEmptyTask) {
            blockMmadQK.resetBlockStart(kvStart, pagedBlockSize);
            for (uint32_t seg = 0; seg < segNum; ++seg) {
                LayoutQ layoutSegmentQ(segRows, embed);
                blockMmadQK.loadQGM(gQ[gmOffsetQ + static_cast<uint64_t>(seg * segN) * qHeadStride], layoutSegmentQ,
                                    segRows, segN, static_cast<int64_t>(qHeadStride), static_cast<uint32_t>(strideQ),
                                    seg * segL1Stride, seg == 0, seg + 1 == segNum);
            }
        }
#endif
        for (uint32_t kvSIdx = kvStart; kvSIdx < kvEnd + pipelineDrain; kvSIdx++) {
            if (kvSIdx < kvEnd) {
                const bool isAppendBlock = appendKVFlag && (kvSIdx >= kvStartOld);
                const bool doCopyback = isAppendBlock && (qSBlockIdx == (BIdx % curQSBlockNum));
                const uint32_t kvSIdxLocal = isAppendBlock ? kvSIdx - kvStartOld : kvSIdx;
                auto gQKSrc = isAppendBlock ? gKNew : gK;
                const uint64_t qkSrcOffset = isAppendBlock ? gmOffsetKNew : gmOffsetK;
                const uint64_t qkCacheOffset =
                    doCopyback ? static_cast<uint64_t>(kvSeqlenOld) + kvSIdxLocal * MAX_KV_STACK_LEN : 0;
                const uint32_t curStackTileMod = issuedStackCount % STACK_SLOTS;
                StackDescriptor& desc = descriptors[curStackTileMod];
                // Bound split tails by the fixed QK/PV workspace capacity.
                desc.stackSeqTile = AscendC::Std::min(
                    MAX_KV_STACK_LEN, GetStackSeqTile(isAppendBlock, kvSIdx, kvSIdxLocal, kvLoopNumTotalNew,
                                                      kvSLoopNumTotalOld, noSkipKvS, kvSeqlenOld, kvNewSeqlen));

                desc.gmOffsetV = gmOffsetV;
                // Delayed PV retains this stack's source, cache destination and writeback owner.
                desc.gmOffsetVSrc = isAppendBlock ? gmOffsetVNew : gmOffsetV;
                desc.pvCacheOffset = qkCacheOffset;
                desc.isAppendBlock = isAppendBlock;
                desc.doCopyback = doCopyback;
                desc.gmOffsetO = gmOffsetO;
                desc.gmOffsetLse = gmOffsetLse;
                desc.gmOffsetLseFD = gmOffsetLseFD;
                desc.gmOffsetOFD = gmOffsetOFD;
                desc.isSplitKV = isSplitKV;
                desc.blockBOffset = blockBOffset;
                desc.rowNum = rowNum;
                desc.qSeqlen = qSeqlen;
                desc.qSBlockSize = qSBlockSize;
                desc.qNBlockSize = qNBlockSize;
                desc.kvSIdx = kvSIdxLocal;
                desc.kvSLoopNumTotal = kvSLoopNumTotal;
                desc.noSkipKvS = noSkipKvS;
                desc.slot = curStackTileMod;
                desc.taskStateSlot = currentTaskStateSlot;
                desc.firstStack = taskStackCount == 0;
                desc.lastStack = kvSIdx + 1 >= kvEnd;
                desc.invalidSuffixStartRow = invalidSuffixStartRow;
                desc.invalidPrefixEndRow = invalidPrefixEndRow;
                desc.qSBlockIdx = qSBlockIdx;
                desc.curQNBlockTile = curQNBlockTile;
                uint64_t gmOffsetS = static_cast<uint64_t>(coreIdx * WORKSPACE_BLOCK_SIZE_DB * STACK_SLOTS +
                                                           curStackTileMod * WORKSPACE_BLOCK_SIZE_DB);
                GemmCoord actualBlockShapeQK{rowNum, desc.stackSeqTile, embed};
                LayoutS layOutS(rowNum, desc.stackSeqTile, stackSeqTilePad);
#ifdef __DAV_C220_CUBE__
                // Newkv blocks read the contiguous k_new tensor and write back
                // into the cache (page-addressed when paged); old blocks read
                // the cache via the page table.
                if constexpr (PAGED_CACHE_FLAG) {
                    blockMmadQK(gQ[gmOffsetQ], gQKSrc[qkSrcOffset], gS[gmOffsetS],
                                isAppendBlock ? gBlockTable : gBlockTable[blockBOffset], layoutQTemp, layoutKTemp,
                                layOutS, actualBlockShapeQK, kvSIdxLocal, kvSLoopNumTotal, pagedBlockSize, strideK,
                                doCopyback, gK[gmOffsetK], qkCacheOffset, gBlockTable,
                                isAppendBlock ? pagedBlockSize : 0U, static_cast<uint32_t>(blockBOffset));
                } else {
                    // A group shares K. Keep its GEMM intact, concatenate the
                    // groups' score rows without padding in the workspace.
                    LayoutQ layoutSegmentQ(segRows, embed);
                    LayoutS layoutSegmentS(segRows, desc.stackSeqTile, stackSeqTilePad);
                    GemmCoord segmentShapeQK{segRows, desc.stackSeqTile, embed};
                    for (uint32_t seg = 0; seg < segNum; ++seg) {
                        uint64_t kHeadOffset = static_cast<uint64_t>(seg) * kvHeadStrideK;
                        blockMmadQK(gQ[gmOffsetQ + static_cast<uint64_t>(seg * segN) * qHeadStride],
                                    gQKSrc[qkSrcOffset + kHeadOffset], gS[gmOffsetS + seg * segRows * stackSeqTilePad],
                                    gBlockTable, layoutSegmentQ, layoutKTemp, layoutSegmentS, segmentShapeQK,
                                    kvSIdxLocal, kvSLoopNumTotal, pagedBlockSize, strideK, doCopyback,
                                    gK[gmOffsetK + kHeadOffset], qkCacheOffset, AscendC::GlobalTensor<int32_t>(), 0, 0,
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
                LayoutMask layOutMask(COMP_TRIU_MASK_DIM_LEN, COMP_TRIU_MASK_DIM_LEN);
                uint64_t gmOffsetP = gmOffsetS;
                uint32_t kvSStartIdx =
                    isAppendBlock ? kvSeqlenOld + kvSIdxLocal * MAX_KV_STACK_LEN : kvSIdx * MAX_KV_STACK_LEN;
                uint32_t kvSEndIdx = kvSStartIdx + desc.stackSeqTile;
                epilogueOnlineSoftmax.set_gmOffsetPret(gmOffsetPret + kvSStartIdx);
                epilogueOnlineSoftmax.set_dropMaskLayout(dropHeadStride, dropRowBytes);
                epilogueOnlineSoftmax.set_gmOffsetDrop(gmOffsetDrop + kvSStartIdx / 8);
                if constexpr (MASK_TYPE == FaiKenel::MaskType::MASK_CAUSAL) {
                    int64_t triUp = static_cast<int64_t>(noSkipKvS) - static_cast<int64_t>(qSBlockSize);
                    uint32_t triDown = static_cast<uint32_t>(noSkipKvS);
                    bool doTriUMask = triUp < static_cast<int64_t>(kvSEndIdx - 1U);
                    if (doTriUMask) {
                        if constexpr (FLASH_DECODE_FLAG) {
                            epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gMask, layOutP, layOutS, layOutMask,
                                                  actualBlockShapeQK, desc.firstStack, qSBlockSize, qNBlockSize,
                                                  curStackTileMod, desc.taskStateSlot, qkReady, softmaxPingPongFlag,
                                                  triUp, triDown, kvSStartIdx, kvSEndIdx, isSplitKV, qSBlockBaseIdx,
                                                  qNBlockBaseIdx, qKSeqDiff, slopesBatchOffset);
                        } else {
                            epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gMask, layOutP, layOutS, layOutMask,
                                                  actualBlockShapeQK, desc.firstStack, qSBlockSize, qNBlockSize,
                                                  curStackTileMod, desc.taskStateSlot, qkReady, softmaxPingPongFlag,
                                                  triUp, triDown, kvSStartIdx, kvSEndIdx, false, qSBlockBaseIdx,
                                                  qNBlockBaseIdx, qKSeqDiff, slopesBatchOffset);
                        }
                    } else {
                        uint32_t lastNoMaskTile;
                        if (triUp + 1U == kvSeqlen) {
                            lastNoMaskTile = kvSLoopNumTotal - 1U;
                        } else if (triUp + 1U == kvSeqlenOld) {
                            lastNoMaskTile = kvStartOld - 1U;
                        } else if (triUp + 1U < kvSeqlenOld) {
                            lastNoMaskTile = (triUp + 1U) / MAX_KV_STACK_LEN - 1U;
                        } else {
                            lastNoMaskTile = kvStartOld + (triUp + 1U - kvSeqlenOld) / MAX_KV_STACK_LEN - 1U;
                        }
                        int32_t lastNoMaskStackId;
                        if constexpr (FLASH_DECODE_FLAG) {
                            lastNoMaskStackId = (int32_t)lastNoMaskTile - (int32_t)kvStart;
                            epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], layOutP, layOutS, actualBlockShapeQK,
                                                  desc.firstStack, (stackSeqCount == lastNoMaskStackId), qSBlockSize,
                                                  qNBlockSize, curStackTileMod, desc.taskStateSlot, qkReady,
                                                  softmaxPingPongFlag, isSplitKV, false, false, kvSStartIdx,
                                                  qSBlockBaseIdx, qNBlockBaseIdx, qKSeqDiff, slopesBatchOffset);
                        } else {
                            epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], layOutP, layOutS, actualBlockShapeQK,
                                                  desc.firstStack, (stackSeqCount == lastNoMaskTile), qSBlockSize,
                                                  qNBlockSize, curStackTileMod, desc.taskStateSlot, qkReady,
                                                  softmaxPingPongFlag, false, false, false, kvSStartIdx, qSBlockBaseIdx,
                                                  qNBlockBaseIdx, qKSeqDiff, slopesBatchOffset);
                        }
                    }
                } else if constexpr (MASK_TYPE == FaiKenel::MaskType::MASK_SWA) {
                    // StartLen can be negative when Sq>>Sk; compare in int64 so
                    // it is not promoted against uint32 kvSStartIdx/kvSEndIdx.
                    int64_t kvStartI = static_cast<int64_t>(kvSStartIdx);
                    int64_t kvEndI = static_cast<int64_t>(kvSEndIdx);
                    bool doTriUPreMask =
                        (maskType != 2 || notPreMask)
                            ? false
                            : (windowSizeLeftStartLen >= kvStartI && windowSizeLeftStartLen < kvEndI) ||
                                  (windowSizeLeftEndLen > kvStartI && windowSizeLeftEndLen <= kvEndI) ||
                                  (windowSizeLeftStartLen <= kvStartI && windowSizeLeftEndLen >= kvEndI);
                    bool doTriUNextMask =
                        (maskType != 2 || notNextMask)
                            ? false
                            : (windowSizeRightStartLen >= kvStartI && windowSizeRightStartLen < kvEndI) ||
                                  (windowSizeRightEndLen > kvStartI && windowSizeRightEndLen <= kvEndI) ||
                                  (windowSizeRightStartLen <= kvStartI && windowSizeRightEndLen >= kvEndI);
                    bool doTriUMask = (doTriUPreMask || doTriUNextMask);
                    if (doTriUMask) {
                        startsWithMaskTile = true;
                        startsWithMaskThenNomaskFlag = true;
                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gMask, layOutP, layOutS, layOutMask,
                                              actualBlockShapeQK, desc.firstStack, qSBlockSize, qNBlockSize,
                                              curStackTileMod, desc.taskStateSlot, qkReady, softmaxPingPongFlag,
                                              kvSStartIdx, doTriUPreMask, doTriUNextMask, windowSizeLeftStartLen,
                                              windowSizeLeftEndLen, windowSizeRightStartLen, windowSizeRightEndLen,
                                              FLASH_DECODE_FLAG && isSplitKV, qSBlockBaseIdx, qNBlockBaseIdx, qKSeqDiff,
                                              slopesBatchOffset);
                    } else {
                        bool isLastNoMaskStackTile =
                            notNextMask || (windowSizeRightStartLen >= kvSeqlen) || (windowSizeRightStartLen < 0);
                        uint32_t kvSeqlenLimit = isLastNoMaskStackTile ? kvSeqlen : windowSizeRightStartLen;
                        uint32_t alignedKvSeqlenLimit = isLastNoMaskStackTile
                                                            ? RoundUp(kvSeqlenLimit, MAX_KV_STACK_LEN)
                                                            : RoundDown(kvSeqlenLimit, MAX_KV_STACK_LEN);
                        uint32_t noMaskStackSeqNum =
                            (alignedKvSeqlenLimit - kvStart * MAX_KV_STACK_LEN) / MAX_KV_STACK_LEN;
                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], layOutP, layOutS, actualBlockShapeQK,
                                              desc.firstStack, (stackSeqCount == noMaskStackSeqNum - 1), qSBlockSize,
                                              qNBlockSize, curStackTileMod, desc.taskStateSlot, qkReady,
                                              softmaxPingPongFlag, FLASH_DECODE_FLAG && isSplitKV, startsWithMaskTile,
                                              startsWithMaskThenNomaskFlag, kvSStartIdx, qSBlockBaseIdx, qNBlockBaseIdx,
                                              qKSeqDiff, slopesBatchOffset);
                        startsWithMaskTile = false;
                    }
                } else {
                    if constexpr (FLASH_DECODE_FLAG) {
                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], layOutP, layOutS, actualBlockShapeQK,
                                              desc.firstStack, 0, qSBlockSize, qNBlockSize, curStackTileMod,
                                              desc.taskStateSlot, qkReady, softmaxPingPongFlag, isSplitKV, false, false,
                                              kvSStartIdx, qSBlockBaseIdx, qNBlockBaseIdx, qKSeqDiff,
                                              slopesBatchOffset);
                    } else {
                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], layOutP, layOutS, actualBlockShapeQK,
                                              desc.firstStack, 0, qSBlockSize, qNBlockSize, curStackTileMod,
                                              desc.taskStateSlot, qkReady, softmaxPingPongFlag, false, false, false,
                                              kvSStartIdx, qSBlockBaseIdx, qNBlockBaseIdx, qKSeqDiff,
                                              slopesBatchOffset);
                    }
                }
                Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
            }
            if (issuedStackCount >= PRE_LAUNCH) {
                StackDescriptor& pvDesc = descriptors[(issuedStackCount - PRE_LAUNCH) % STACK_SLOTS];
                uint64_t gmOffsetOTmp = static_cast<uint64_t>(coreIdx * WORKSPACE_BLOCK_SIZE_DB * STACK_SLOTS +
                                                              pvDesc.slot * WORKSPACE_BLOCK_SIZE_DB);
                GemmCoord actualBlockShapePV{pvDesc.rowNum, embedV, pvDesc.stackSeqTile};
                LayoutOTmp layoutOTmp(pvDesc.rowNum, embedV, embedRoundV);
#ifdef __DAV_C220_CUBE__
                auto gPVSrc = pvDesc.isAppendBlock ? gVNew : gV;
                LayoutP layoutPTemp(pvDesc.rowNum, pvDesc.stackSeqTile, stackSeqTilePad);
                uint64_t gmOffsetP =
                    coreIdx * WORKSPACE_BLOCK_SIZE_DB * STACK_SLOTS + pvDesc.slot * WORKSPACE_BLOCK_SIZE_DB;
                if constexpr (PAGED_CACHE_FLAG) {
                    // Delayed PV derives its page cursor from its own stack, not the current QK task.
                    blockMmadPV.resetBlockStart(pvDesc.kvSIdx, pagedBlockSize);
                    blockMmadPV(gP[gmOffsetP], gPVSrc[pvDesc.gmOffsetVSrc], gOTmp[gmOffsetOTmp],
                                pvDesc.isAppendBlock ? gBlockTable : gBlockTable[pvDesc.blockBOffset], layoutPTemp,
                                layoutVTemp, layoutOTmp, actualBlockShapePV, pvDesc.kvSIdx, pvDesc.kvSLoopNumTotal,
                                pagedBlockSize, pvDesc.noSkipKvS, strideV, blockStackNum, softmaxReady,
                                pvDesc.doCopyback, gV[pvDesc.gmOffsetV], pvDesc.pvCacheOffset, gBlockTable,
                                pvDesc.isAppendBlock ? pagedBlockSize : 0U, static_cast<uint32_t>(pvDesc.blockBOffset));
                } else {
                    // Delayed PV derives segment geometry from its own task.
                    uint32_t pvSegN = AscendC::Std::min(pvDesc.qNBlockSize, groupSize);
                    uint32_t pvSegNum = CeilDiv(pvDesc.qNBlockSize, pvSegN);
                    uint32_t pvSegRows = pvDesc.qSBlockSize * pvSegN;
                    LayoutP layoutSegmentP(pvSegRows, pvDesc.stackSeqTile, stackSeqTilePad);
                    LayoutOTmp layoutSegmentO(pvSegRows, embedV, embedRoundV);
                    GemmCoord segmentShapePV{pvSegRows, embedV, pvDesc.stackSeqTile};
                    for (uint32_t seg = 0; seg < pvSegNum; ++seg) {
                        uint64_t vHeadOffset = static_cast<uint64_t>(seg) * kvHeadStrideV;
                        blockMmadPV(gP[gmOffsetP + seg * pvSegRows * stackSeqTilePad],
                                    gPVSrc[pvDesc.gmOffsetVSrc + vHeadOffset],
                                    gOTmp[gmOffsetOTmp + seg * pvSegRows * embedRoundV], gBlockTable, layoutSegmentP,
                                    layoutVTemp, layoutSegmentO, segmentShapePV, pvDesc.kvSIdx, pvDesc.kvSLoopNumTotal,
                                    pagedBlockSize, pvDesc.noSkipKvS, strideV, blockStackNum, softmaxReady,
                                    pvDesc.doCopyback, gV[pvDesc.gmOffsetV + vHeadOffset], pvDesc.pvCacheOffset,
                                    AscendC::GlobalTensor<int32_t>(), 0, 0, seg == 0);
                    }
                }
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady);
#endif
#ifdef __DAV_C220_VEC__
                LayoutO layoutO(pvDesc.qSeqlen, qHeads * embedV);
                LayoutUpdate layoutUpdate(pvDesc.rowNum, embed, embedRound);
                // Head-major LSE: (num_heads, headStride). stride(0)=headStride is
                // maxQSeqlen (BSND) or totalQTokens (TND) — the correct per-layout head
                // stride, so rescale_o.hpp's gLse[qNIdx * layoutLse.stride(0)] lands right.
                LayoutLse layoutLse(qHeads, (INPUT_LAYOUT == FaiKenel::inputLayout::TND) ? totalQTokens : maxQSeqlen);
                uint64_t gmOffsetUpdate = (uint64_t)(coreIdx * WORKSPACE_BLOCK_SIZE_DB);

                if constexpr (FLASH_DECODE_FLAG) {
                    LayoutLse layoutgmLse(pvDesc.qSBlockSize, pvDesc.qNBlockSize);
                    LayoutLse layoutgmLo(pvDesc.qSBlockSize, embed * pvDesc.qNBlockSize);
                    typename EpilogueRescaleO::SplitKVParams splitParams;
                    splitParams.isSplitkv = pvDesc.isSplitKV;
                    splitParams.gCombineLse = gLseFD[pvDesc.gmOffsetLseFD];
                    splitParams.gCombineo = gOFD[pvDesc.gmOffsetOFD];
                    splitParams.layoutgmLse = &layoutgmLse;
                    splitParams.layoutgmLo = &layoutgmLo;

                    epilogueRescaleO(gO[pvDesc.gmOffsetO], gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate],
                                     gLse[pvDesc.gmOffsetLse], layoutO, layoutOTmp, layoutUpdate, layoutLse,
                                     actualBlockShapePV, pvReady, pvDesc.qSBlockSize, pvDesc.qNBlockSize, oHeadStride,
                                     pvDesc.firstStack, pvDesc.lastStack, pvDesc.slot, pvDesc.taskStateSlot,
                                     splitParams, pvDesc.invalidSuffixStartRow, pvDesc.invalidPrefixEndRow,
                                     pvDesc.qSeqlen, pvDesc.qSBlockIdx, pvDesc.curQNBlockTile);
                } else {
                    epilogueRescaleO(
                        gO[pvDesc.gmOffsetO], gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate], gLse[pvDesc.gmOffsetLse],
                        layoutO, layoutOTmp, layoutUpdate, layoutLse, actualBlockShapePV, pvReady, pvDesc.qSBlockSize,
                        pvDesc.qNBlockSize, oHeadStride, pvDesc.firstStack, pvDesc.lastStack, pvDesc.slot,
                        pvDesc.taskStateSlot, typename EpilogueRescaleO::SplitKVParams(), pvDesc.invalidSuffixStartRow,
                        pvDesc.invalidPrefixEndRow, pvDesc.qSeqlen, pvDesc.qSBlockIdx, pvDesc.curQNBlockTile);
                }
#endif
            }
            stackSeqCount++;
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
    uint32_t pagedBlockSize;
    uint32_t maxNumBlocksPerBatch;
    uint32_t firstBatchTaskNum;
    uint32_t totalTaskNum;
    uint32_t blockSize;
    uint32_t maskType;
    int64_t windowSizeLeft;
    int64_t windowSizeRight;
    float scaleValue;
    float softcapValue;
    float dropoutValue;
    uint32_t totalQTokens;
    int64_t alibiSlopesBatchStride;
    uint32_t maxQSeqlen;
    uint32_t maxKvSeqlen;
    // Append-KV: per-batch new length (0 = disabled) and cache capacity.
    uint32_t kvNewSeqlen;
    uint32_t kvCacheSeqlen;

    uint64_t strideQ;
    uint64_t strideO;
    uint64_t strideK;
    uint64_t strideV;
    // Per-layout Q/K/V head-plane strides (BNSD: S_alloc-aligned planes;
    // BSND/TND: embed). O is always contiguous BSND (oHeadStride = embedV).
    uint64_t qHeadStride;
    uint64_t oHeadStride;
    uint64_t kvHeadStrideK;
    uint64_t kvHeadStrideV;
    // Dense cache capacity; also the BNSD KV head-plane width S_alloc.
    uint64_t kvSeqlenAllocated;
    bool hasActualKvSeqlen;
    uint64_t stridePret;
    uint64_t strideDrop;
    uint32_t dropMaskCompactFlag;
    __gm__ uint8_t* dropMaskMetaDevice;
    uint32_t cachedDropMetaBatch;
    uint64_t cachedDropMetaBase;
    uint32_t cachedDropMetaRowBytes;
    uint32_t embedRound;
    uint32_t embedRoundV;
    uint32_t groupSize;
    bool fusedTask;
    uint32_t taskCoreNum;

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
} // namespace SplitFuse

namespace SplitFuse {
template <typename InputDtypeQ = half, typename InputDtypeKv = half, typename IntermCalcPrec = float,
          bool PagedCacheFlag = false, FaiKenel::MaskType maskCategory = FaiKenel::MaskType::NO_MASK,
          FaiKenel::inputLayout inLayout = FaiKenel::inputLayout::TND,
          Epilogue::LseModeT lseMode = Epilogue::LseModeT::NONE, bool HAS_SOFTCAP = false, bool RETURN_SOFTMAX = false,
          bool HAS_DROPOUT = false, bool HAS_ALIBI = false>
__global__ __aicore__ void FAInfer(uint64_t fftsAddr, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask,
                                   GM_ADDR blockTables, GM_ADDR o, GM_ADDR lse, GM_ADDR actualQseqlen,
                                   GM_ADDR actualKvseqlen, GM_ADDR workspace, GM_ADDR tiling, GM_ADDR alibiSlopes,
                                   GM_ADDR kNew, GM_ADDR vNew, int64_t kvSeqlenAllocated)
{
    AscendC::SetSyncBaseAddr(fftsAddr);

    using ArchTag = Arch::AtlasA2;
    using ElementQ = InputDtypeQ;
    using LayoutQ = layout::RowMajor;
    using ElementK = InputDtypeKv;
    using LayoutK = layout::ColumnMajor;
    using ElementV = InputDtypeKv;
    using LayoutV = layout::RowMajor;
    using ElementS = IntermCalcPrec;
    using LayoutS = layout::RowMajor;
    using ElementP = InputDtypeQ;
    using LayoutP = layout::RowMajor;
    using ElementO = InputDtypeQ;
    using LayoutO = layout::RowMajor;
    using ElementLse = float;
    using LayoutLse = layout::RowMajor;
    using ElementMask = uint8_t;
    using LayoutMask = layout::RowMajor;
    using ElementOTmp = IntermCalcPrec;
    using LayoutOTmp = layout::RowMajor;
    using ElementUpdate = IntermCalcPrec;
    using LayoutUpdate = layout::RowMajor;

    using L1TileShapeQK = GemmShape<Q_TILE_CEIL, 128, 128>;
    using L0TileShapeQK = GemmShape<128, 128, 128>;
    // Only BNSD can push the fused Q head pitch (maxQSeqlen * embed) past the
    // uint16_t Nd2NzParams::srcDValue limit; BSND / TND carry head_size there
    // (<= 256), so their QK block keeps the plain single-copy load.
    using DispatchPolicyQK = Gemm::MmadAtlasA2FAIQKT<PagedCacheFlag, true, inLayout == FaiKenel::inputLayout::BNSD>;
    using QType = Gemm::GemmType<ElementQ, LayoutQ>;
    using KType = Gemm::GemmType<ElementK, LayoutK>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using BlockMmadQK = Gemm::Block::BlockMmad<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, QType, KType, SType>;

    using DispatchPolicyOnlineSoftmax = Epilogue::EpilogueAtlasA2OnlineSoftmaxT<lseMode, IntermCalcPrec, HAS_SOFTCAP,
                                                                                RETURN_SOFTMAX, HAS_DROPOUT, HAS_ALIBI>;
    using PType = Gemm::GemmType<ElementP, LayoutP>;
    using maskType = Gemm::GemmType<ElementMask, LayoutMask>;
    using EpilogueOnlineSoftmax = Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType, maskType>;

    using L1TileShapePV = GemmShape<128, 128, 256>;
    using L0TileShapePV = GemmShape<128, 128, 128>;
    using DispatchPolicyPV = Gemm::MmadAtlasA2FAIPVT<PagedCacheFlag, true>;
    using VType = Gemm::GemmType<ElementV, LayoutV>;
    using OTmpType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
    using BlockMmadPV = Gemm::Block::BlockMmad<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, PType, VType, OTmpType>;

    using DispatchPolicyRescaleO = Epilogue::EpilogueAtlasA2RescaleOT<lseMode, IntermCalcPrec, HAS_DROPOUT>;
    using OType = Gemm::GemmType<ElementO, LayoutO>;
    using OUpdateType = Gemm::GemmType<ElementUpdate, LayoutUpdate>;
    using LseType = Gemm::GemmType<ElementLse, LayoutLse>;
    using EpilogueRescaleO =
        Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, OType, OTmpType, OUpdateType, LseType>;

    using SplitInfoType = splitNode[25];
    using CombineScale =
        Epilogue::Block::CombineScale<OType, LseType, SplitInfoType, maskCategory == FaiKenel::MaskType::MASK_CAUSAL>;
    FAIKernelParams params{q,   k,         v,      mask,        blockTables, actualQseqlen, actualKvseqlen,   o,
                           lse, workspace, tiling, alibiSlopes, kNew,        vNew,          kvSeqlenAllocated};
    // AICPU metadata can select FlashDecode on device; dispatch once before entering the specialized kernel.
    if constexpr (PagedCacheFlag) {
        if (reinterpret_cast<__gm__ FAInferTilingData*>(tiling)->flashDecodeFlag != 0U) {
            using FAInferKernelType = FAInferKernel<BlockMmadQK, BlockMmadPV, EpilogueOnlineSoftmax, EpilogueRescaleO,
                                                    PagedCacheFlag, maskCategory, inLayout, CombineScale, true>;
            FAInferKernelType flashAttnInfer;
            flashAttnInfer(params);
            return;
        }
    }
    using FAInferKernelType = FAInferKernel<BlockMmadQK, BlockMmadPV, EpilogueOnlineSoftmax, EpilogueRescaleO,
                                            PagedCacheFlag, maskCategory, inLayout, CombineScale, false>;
    FAInferKernelType flashAttnInfer;
    flashAttnInfer(params);
}
} // namespace SplitFuse
