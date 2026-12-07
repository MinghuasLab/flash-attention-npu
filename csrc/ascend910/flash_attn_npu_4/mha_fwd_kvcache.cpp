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
#include "../flash_attn_npu/fwd_resource.hpp"
#include "tilingdata.h"
using namespace Catlass;
using namespace KernelCommon;

namespace SplitFuse {
template <class BlockMmadQK, class BlockMmadPV, class EpilogueOnlineSoftmax, class EpilogueRescaleO,
          bool PAGED_CACHE_FLAG, FaiKenel::MaskType MASK_TYPE = FaiKenel::MaskType::NO_MASK,
          FaiKenel::inputLayout INPUT_LAYOUT = FaiKenel::inputLayout::BSND, class CombineScale = void>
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

    struct DelayedPVTaskContext {
        uint32_t rowNum;
        uint32_t qSBlockSize;
        uint32_t qNBlockSize;
#ifdef __DAV_C220_CUBE__
        uint64_t gmOffsetV;
        uint64_t gmOffsetVNew;
        uint64_t blockBOffset;
        uint32_t kvSLoopNumTotal;
        uint32_t noSkipKvS;
#endif
#ifdef __DAV_C220_VEC__
        uint64_t gmOffsetO;
        uint64_t gmOffsetLse;
        uint64_t gmOffsetLseFD;
        uint64_t gmOffsetOFD;
        uint32_t qSeqlen;
        int32_t invalidSuffixStartRow;
        int32_t invalidPrefixEndRow;
        int32_t qSBlockIdx;
        int32_t curQNBlockTile;
        bool isSplitKV;
        bool applySink;
        uint32_t qNStartIdx;
#endif
    };

    // Tile state lives in the pipeline ring. Invariant offsets belong to the producing Q task.
    static_assert(STACK_SLOTS <= 256 && MAX_KV_STACK_LEN <= UINT16_MAX);
    struct StackDescriptor {
#ifdef __DAV_C220_CUBE__
        uint64_t pvCacheOffset;
        uint32_t kvSIdx;
#endif
        uint16_t stackSeqTile;
        uint8_t taskStateSlot;
#ifdef __DAV_C220_CUBE__
        bool isAppendBlock;
        bool doCopyback;
#endif
#ifdef __DAV_C220_VEC__
        bool firstStack;
        bool lastStack;
#endif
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
        AscendC::GlobalTensor<int32_t>& gSeqUsedQ;
        AscendC::GlobalTensor<int32_t>& gSeqUsedKv;
        // FA4 has no append-KV API. Alias these to K/V so the shared scheduler
        // stays source-compatible while kvNewSeqlen remains zero.
        AscendC::GlobalTensor<ElementK>& gKNew;
        AscendC::GlobalTensor<ElementK>& gVNew;
        AscendC::GlobalTensor<ElementQ>& gQv;
    };

    struct BatchInfo {
        uint32_t qSeqlen;
        uint32_t kvSeqlenOld;
        uint64_t qTokenOffset;
        uint64_t kvTokenOffset;
    };

    __aicore__ inline void ReadQBatchInfo(uint32_t bIdx, GlobalTensorBundle& tensors, BatchInfo& batchInfo) const
    {
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
            batchInfo.qTokenOffset = static_cast<uint32_t>(tensors.gActualQseqlen.GetValue(bIdx));
            batchInfo.qSeqlen = hasSeqUsedQ ? static_cast<uint32_t>(tensors.gSeqUsedQ.GetValue(bIdx))
                                            : static_cast<uint32_t>(tensors.gActualQseqlen.GetValue(bIdx + 1)) -
                                                  static_cast<uint32_t>(batchInfo.qTokenOffset);
        } else {
            batchInfo.qTokenOffset = static_cast<uint64_t>(bIdx) * maxQSeqlen;
            batchInfo.qSeqlen = maxQSeqlen;
        }
    }

    __aicore__ inline void ReadKvBatchInfo(uint32_t bIdx, GlobalTensorBundle& tensors, BatchInfo& batchInfo) const
    {
        batchInfo.kvTokenOffset = 0;
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND && !PAGED_CACHE_FLAG) {
            const uint32_t kvPrefix = static_cast<uint32_t>(tensors.gActualKvseqlen.GetValue(bIdx));
            batchInfo.kvSeqlenOld = hasSeqUsedKv
                                        ? static_cast<uint32_t>(tensors.gSeqUsedKv.GetValue(bIdx))
                                        : static_cast<uint32_t>(tensors.gActualKvseqlen.GetValue(bIdx + 1)) - kvPrefix;
            batchInfo.kvTokenOffset = kvPrefix;
        } else {
            batchInfo.kvSeqlenOld = static_cast<uint32_t>(tensors.gActualKvseqlen.GetValue(bIdx));
            if constexpr (!PAGED_CACHE_FLAG && INPUT_LAYOUT != FaiKenel::inputLayout::BNSD) {
                batchInfo.kvTokenOffset =
                    static_cast<uint64_t>(bIdx) * static_cast<uint32_t>(tensors.gActualKvseqlen.GetValue(0));
            }
        }
    }

    bool hasSeqUsedQ = false;
    bool hasSeqUsedKv = false;
    bool hasSink = false;
    AscendC::GlobalTensor<bfloat16_t> gSink;

    __aicore__ inline FAInferKernel() {}

    __aicore__ inline void operator()(FAIKernelParams const& params)
    {
        __gm__ FAInferStaticTilingData* fATilingData = reinterpret_cast<__gm__ FAInferStaticTilingData*>(params.tiling);
        __gm__ FAInferRuntimeData* fARuntimeData = reinterpret_cast<__gm__ FAInferRuntimeData*>(params.runtime);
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
        pagedBlockSize = fARuntimeData->blockSize;
        // Metadata may infer capacity from the used KV length. The page
        // table can reserve more pages or be a view with a larger stride.
        blockTableStride = params.blockTableStride;
        maxNumBlocksPerBatch = static_cast<uint32_t>(blockTableStride);
        firstBatchTaskNum = fATilingData->firstBatchTaskNum;
        totalTaskNum = fATilingData->totalTaskNum;
        blockSize = fARuntimeData->blockSize;
        maskType = fARuntimeData->maskType;
        windowSizeLeft = fARuntimeData->windowSizeLeft;
        windowSizeRight = fARuntimeData->windowSizeRight;
        scaleValue = fARuntimeData->scaleValue;
        softcapValue = fARuntimeData->softcapValue;
        maxQSeqlen = fATilingData->maxQSeqlen;
        const uint32_t maxKvSeqlen = fATilingData->maxKvSeqlen;
        // BNSD only: allocated per-head KV plane length (k.size(2)); 0 otherwise.
        kvSeqlenAllocated = static_cast<uint32_t>(params.kvSeqlenAllocated);
        flashDecodeFlag = fATilingData->flashDecodeFlag;
        // Reusable scheduler metadata may still raise flashDecodeFlag for a
        // SWA shape (q<=16, long KV). Split-KV combine of the fully-masked
        // prefix tiles is wrong, so local/SWA never runs FD.
        if (maskType == static_cast<uint32_t>(FaiKenel::MaskType::MASK_BAND)) {
            flashDecodeFlag = 0U;
        }

        // FD workspace sizing: reserve head of workspace for gLseFD/gOFD.
        uint64_t Lsesize = 0;
        uint64_t Losize = 0;
        if (flashDecodeFlag != 0U) {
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
        AscendC::GlobalTensor<ElementMask> gMask;
        gMask.SetGlobalBuffer((__gm__ ElementMask*)params.mask);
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
        hasSeqUsedQ = params.seqUsedQ != nullptr;
        hasSeqUsedKv = params.seqUsedKv != nullptr;
        hasSink = params.sink != nullptr;
        if (hasSink) {
            gSink.SetGlobalBuffer((__gm__ bfloat16_t*)params.sink);
        }
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        AscendC::GlobalTensor<ElementLse> gLse;
        gLse.SetGlobalBuffer((__gm__ ElementLse*)params.lse);

        AscendC::GlobalTensor<ElementLse> gLseFD;
        AscendC::GlobalTensor<ElementLse> gOFD;
        if (flashDecodeFlag != 0U) {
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

        GlobalTensorBundle globalTensors{
            gQ,   gK, gV, gMask, gBlockTable, gActualQseqlen, gActualKvseqlen, gO, gLse, gLseFD,
            gOFD, gS, gP, gOTmp, gOUpdate,    gSeqUsedQ,      gSeqUsedKv,      gK, gV,   gQv};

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

        // D>256: Q resident + K/P shared 2-stage (256-wide slices) + V 2-stage
        // (128-wide slices) = 384 KB of the 512 KB L1 budget.
        const bool headDimSplit = embedQK > NUM_256;
        // 256-wide slice (dSliceNum 4 -> 2). kPVDyn follows kDyn because the
        // K/P region is shared, and vSegLen follows the PV K chunk.
        uint32_t kDynNum = NUM_256;
        uint32_t nDynNum = NUM_128;
        uint32_t qL1DynNum = RoundUp(embedQK, FaiKenel::BLOCK_SIZE);
        uint32_t kPVDynNum = NUM_256;
        uint32_t vL1Stages = DOUBLE_BUFFER;
        uint32_t vSegLen = NUM_256;
        uint32_t vSliceWidth = NUM_128;
        if (!headDimSplit) {
            // Preserve the production <=256 layout byte for byte.
            kDynNum = RoundUp(embed, NUM_128);
            kDynNum = kDynNum < NUM_256 ? NUM_256 : kDynNum;
            uint32_t maxQKPL1Size = L1_MAX_SIZE - embedV * MAX_KV_STACK_LEN * sizeof(ElementV);
            uint32_t maxQL1Size = Q_TILE_CEIL * kDynNum * sizeof(ElementQ);
            uint32_t maxNDynNum =
                ((maxQKPL1Size - maxQL1Size) / kDynNum / sizeof(ElementV) / DOUBLE_BUFFER) / NUM_32 * NUM_32;
            nDynNum = maxNDynNum < L1_MAX_N_NUM ? maxNDynNum : L1_MAX_N_NUM;
            nDynNum = L1_MAX_N_NUM % nDynNum != 0 ? RoundDown((nDynNum - 1), NUM_32) : nDynNum;
            qL1DynNum = kDynNum;
            kPVDynNum = nDynNum * kDynNum / BlockMmadPV::L1TileShape::M;
            vL1Stages = 1U;
            vSegLen = MAX_KV_STACK_LEN;
            vSliceWidth = embedV;
        }

        uint32_t L1_QK_SIZE = BlockMmadQK::L1TileShape::M * qL1DynNum * sizeof(ElementQ);
        blockMmadQK.SetPingPongState(&pingPongState);
        blockMmadPV.SetPingPongState(&pingPongState);
        // MLA absorbed: QK K source is the latent cache (v), so QK pages
        // use the value page stride; rope tail stride set in SetMlaRopeK.
        keyPageStride = fARuntimeData->keyPageStride;
        blockMmadQK.SetPageStride(mlaAbsorbed ? fARuntimeData->valuePageStride : fARuntimeData->keyPageStride);
        blockMmadPV.SetPageStride(fARuntimeData->valuePageStride);
        blockMmadQK.init(resource, nDynNum, kDynNum, MAX_KV_STACK_LEN, 0, qL1DynNum);
        blockMmadPV.init(resource, nDynNum, kPVDynNum, MAX_KV_STACK_LEN, L1_QK_SIZE, vL1Stages, vSegLen, vSliceWidth);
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

        // The v4 running-max freeze costs accuracy once a Q block spans
        // several KV stacks; single-stack shapes keep the cheaper path.
        const bool exactMaxNeeded = (embed > NUM_256) && (maxKvSeqlen > MAX_KV_STACK_LEN);
        const float rescaleThreshold = exactMaxNeeded ? 0.0f : 4.0f;
        epilogueOnlineSoftmax.init(resource, scaleValue, softcapValue, rescaleThreshold);
        epilogueRescaleO.init(resource);

        coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
#endif
        uint32_t softmaxPingPongFlag = 0;
        // Addressing is derived from the (compile-time) input layout.
        //   BSND / TND: Q/K are (..., S, H*D) row-major; the sequence step is
        //     H*D (= strideQ/strideK/strideV) and the head step is D.
        //   BNSD: Q/K are (B, H, S, D) with one contiguous plane per head; the
        //     sequence step is D and the head step is the per-head plane size
        //     (maxQSeqlen * D for Q, kvSeqlenAllocated * D for K/V).
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::BNSD) {
            strideQ = static_cast<uint64_t>(embed);
            qHeadStride = static_cast<uint64_t>(maxQSeqlen) * embed;
            strideQv = static_cast<uint64_t>(embedV);
            qvHeadStride = static_cast<uint64_t>(maxQSeqlen) * embedV;
            strideK = PAGED_CACHE_FLAG ? fARuntimeData->keyTokenStride : static_cast<uint64_t>(embed);
            strideV = PAGED_CACHE_FLAG ? fARuntimeData->valueTokenStride : static_cast<uint64_t>(embedV);
            kvHeadStrideK =
                PAGED_CACHE_FLAG ? fARuntimeData->keyHeadStride : static_cast<uint64_t>(kvSeqlenAllocated) * embed;
            kvHeadStrideV =
                PAGED_CACHE_FLAG ? fARuntimeData->valueHeadStride : static_cast<uint64_t>(kvSeqlenAllocated) * embedV;
        } else {
            strideQ = static_cast<uint64_t>(qHeads * embed);
            qHeadStride = static_cast<uint64_t>(embed);
            strideQv = static_cast<uint64_t>(qHeads * embedV);
            qvHeadStride = static_cast<uint64_t>(embedV);
            strideK = PAGED_CACHE_FLAG ? fARuntimeData->keyTokenStride : static_cast<uint64_t>(kvHeads * embed);
            strideV = PAGED_CACHE_FLAG ? fARuntimeData->valueTokenStride : static_cast<uint64_t>(kvHeads * embedV);
            kvHeadStrideK = PAGED_CACHE_FLAG ? fARuntimeData->keyHeadStride : static_cast<uint64_t>(embed);
            kvHeadStrideV = PAGED_CACHE_FLAG ? fARuntimeData->valueHeadStride : static_cast<uint64_t>(embedV);
        }
        // Q/K/V are read with the input layout's strides (BNSD stays zero-copy), but
        // O is always addressed with BSND semantics so the returned tensor is a
        // contiguous (B, S, H, D) block regardless of the input layout. The head
        // plane is D wide and the token (row) stride is H*D in BSND.
        strideO = static_cast<uint64_t>(qHeads * embedV);
        oHeadStride = static_cast<uint64_t>(embedV);
        oRowStride = static_cast<uint64_t>(qHeads * embedV);
        embedRound = RoundUp(embed, FaiKenel::BLOCK_SIZE);
        embedRoundV = RoundUp(embedV, FaiKenel::BLOCK_SIZE);
        groupSize = qHeads / kvHeads;
        fusedTask = (fATilingData->fusedTask != 0U) && !PAGED_CACHE_FLAG && (flashDecodeFlag == 0U);

        totalQTokens = 0;
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
            // LSE is (num_heads, q.size(0)). Host passes that length; it may
            // exceed cu_seqlens_q[-1] when the packed tail is unused.
            totalQTokens = static_cast<uint32_t>(fARuntimeData->totalQTokens);
        }

        StackDescriptor descriptors[STACK_SLOTS];
        DelayedPVTaskContext taskContexts[STACK_SLOTS];
        uint32_t issuedStackCount = 0;
        uint32_t taskStateSequence = 0;

        const bool idleCoreFD =
            (flashDecodeFlag != 0U) && (fATilingData->needCoreNum != 0U) && (coreIdx >= fATilingData->needCoreNum);
        if (flashDecodeFlag != 0U && !idleCoreFD) {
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
                BatchInfo batchInfo;
                ReadQBatchInfo(BIdx, globalTensors, batchInfo);
                ReadKvBatchInfo(BIdx, globalTensors, batchInfo);
                const uint32_t qSeqlenCur = batchInfo.qSeqlen;
                const uint32_t kvSeqlenCur = batchInfo.kvSeqlenOld + kvNewSeqlen;

                uint32_t curQNBlockTileTmp = GetQNBlockTile(qSeqlenCur, groupSize);
                uint32_t qNBlockNumPerGroupTmp = CeilDiv(groupSize, curQNBlockTileTmp);
                uint32_t curQNBlockNumTmp = qNBlockNumPerGroupTmp * kvHeads;
                uint32_t curQSBlockTileTmp = GetQSBlockTile(kvSeqlenCur);
                uint32_t curQSBlockNumTmp = CeilDiv(qSeqlenCur, curQSBlockTileTmp);
                uint32_t curKSBlockNumTmp = CeilDiv(kvSeqlenCur, MAX_KV_STACK_LEN);

                int32_t stN1IdxNow = (BIdx == startBIdx) ? (int32_t)startN1Idx : 0;
                int32_t enN1IdxNow = (BIdx == endBIdx) ? (int32_t)endN1Idx : (int32_t)curQNBlockNumTmp - 1;

                for (int32_t n1Idx = stN1IdxNow; n1Idx <= enN1IdxNow; n1Idx++) {
                    int32_t stS1IdxNow = (BIdx == startBIdx && n1Idx == stN1IdxNow) ? (int32_t)startS1Idx : 0;
                    int32_t enS1IdxNow =
                        (BIdx == endBIdx && n1Idx == enN1IdxNow) ? (int32_t)endS1Idx : (int32_t)curQSBlockNumTmp - 1;

                    for (int32_t s1Idx = stS1IdxNow; s1Idx <= enS1IdxNow; s1Idx++) {
                        int32_t stS2IdxNow =
                            (BIdx == startBIdx && n1Idx == stN1IdxNow && s1Idx == stS1IdxNow) ? (int32_t)startS2Idx : 0;
                        int32_t enS2IdxNow = (BIdx == endBIdx && n1Idx == enN1IdxNow && s1Idx == enS1IdxNow)
                                                 ? (int32_t)endS2Idx
                                                 : (int32_t)curKSBlockNumTmp;
                        bool isSplitKV = (enS2IdxNow - stS2IdxNow) > 0 &&
                                         (enS2IdxNow - stS2IdxNow) < static_cast<int32_t>(curKSBlockNumTmp);

                        // Only the last task on this core drains the delayed PV stack;
                        // the others hand their tail over to the next task so the QK/PV
                        // pipeline never restarts (same rule as v3).
                        uint32_t pipelineDrain = 0;
                        if (BIdx == endBIdx && n1Idx == enN1IdxNow && s1Idx == enS1IdxNow) {
                            pipelineDrain = PRE_LAUNCH;
                        }

                        const uint32_t currentTaskStateSlot = taskStateSequence % STACK_SLOTS;
                        const bool hasTaskWork = runMainLoop(
                            coreIdx, BIdx, batchInfo, (uint32_t)n1Idx, (uint32_t)s1Idx, isSplitKV, stS2IdxNow,
                            enS2IdxNow, gmOffsetLseFD, gmOffsetOFD, globalTensors, descriptors, taskContexts,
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
        } else if (flashDecodeFlag == 0U && coreIdx < totalTaskNum) {
            uint32_t curBatchTmp = 0;
            uint32_t preTotalTaskNumTmp = 0;
            uint32_t curTotalTaskNumTmp = firstBatchTaskNum;
            BatchInfo batchInfo;
            fa_forward::BatchStart offsets{fa_forward::UNKNOWN_TOKEN_OFFSET};
            if (coreIdx < fa_forward::MAX_CORE_STARTS) {
                const auto& start = fATilingData->coreStarts[coreIdx];
                if (start.endTask > coreIdx) {
                    curBatchTmp = start.batch;
                    preTotalTaskNumTmp = start.beginTask;
                    curTotalTaskNumTmp = start.endTask;
                    batchInfo.qSeqlen = start.qSeqlen;
                    offsets.qTokenOffset = start.offsets.qTokenOffset;
                    if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND && !PAGED_CACHE_FLAG) {
                        offsets.kvTokenOffset = start.offsets.kvTokenOffset;
                        offsets.kvSeqlen = start.offsets.kvSeqlen;
                    }
                }
            }
            uint32_t cachedBatch = 0xFFFFFFFFU;
            uint32_t curQNBlockNumCur = 0;
            if (offsets.qTokenOffset == fa_forward::UNKNOWN_TOKEN_OFFSET) {
                ReadQBatchInfo(curBatchTmp, globalTensors, batchInfo);
            } else {
                batchInfo.qTokenOffset = offsets.qTokenOffset;
            }
            fa_fused::TaskShape fusedShape{};
            if (fusedTask) {
                if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
                    fusedShape = fa_fused::MakeTaskShape(batchInfo.qSeqlen, qHeads, kvHeads, batch, coreNum, false);
                } else {
                    fusedShape.normQBlocks = fATilingData->fusedNormQBlocks;
                    fusedShape.normHeadTile = fATilingData->fusedNormHeadTile;
                    fusedShape.normHeadBlocks = fATilingData->fusedNormHeadBlocks;
                    fusedShape.normTasks = fATilingData->fusedNormTasks;
                    fusedShape.tailRows = fATilingData->fusedTailRows;
                    fusedShape.tailHeadTile = fATilingData->fusedTailHeadTile;
                    fusedShape.tailHeadBlocks = fATilingData->fusedTailHeadBlocks;
                    fusedShape.totalTasks = fATilingData->fusedTotalTasks;
                    if (fusedShape.totalTasks == 0U) {
                        fusedShape = fa_fused::MakeTaskShape(maxQSeqlen, qHeads, kvHeads, batch, coreNum, true);
                    }
                }
            }
            for (uint32_t taskIdx = coreIdx; taskIdx < totalTaskNum; taskIdx += uint32_t(coreNum)) {
                while (taskIdx >= curTotalTaskNumTmp) {
                    ++curBatchTmp;
                    preTotalTaskNumTmp = curTotalTaskNumTmp;
                    ReadQBatchInfo(curBatchTmp, globalTensors, batchInfo);
                    offsets.kvTokenOffset = fa_forward::UNKNOWN_TOKEN_OFFSET;

                    if (fusedTask) {
                        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
                            fusedShape =
                                fa_fused::MakeTaskShape(batchInfo.qSeqlen, qHeads, kvHeads, batch, coreNum, false);
                        }
                        curTotalTaskNumTmp += fusedShape.totalTasks;
                    } else {
                        uint32_t curQNBlockTileTmp = GetQNBlockTile(batchInfo.qSeqlen, groupSize);
                        uint32_t qNBlockNumPerGroupTmp = CeilDiv(groupSize, curQNBlockTileTmp);
                        uint32_t curQNBlockNumTmp = qNBlockNumPerGroupTmp * kvHeads;
                        uint32_t curQSBlockNumTmp = CeilDiv(batchInfo.qSeqlen, Q_TILE_CEIL);
                        curTotalTaskNumTmp += curQNBlockNumTmp * curQSBlockNumTmp;
                    }
                }

                if (curBatchTmp != cachedBatch) {
                    if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND && !PAGED_CACHE_FLAG) {
                        if (offsets.kvTokenOffset != fa_forward::UNKNOWN_TOKEN_OFFSET && kvNewSeqlen == 0U) {
                            batchInfo.kvTokenOffset = offsets.kvTokenOffset;
                            batchInfo.kvSeqlenOld = offsets.kvSeqlen;
                        } else {
                            ReadKvBatchInfo(curBatchTmp, globalTensors, batchInfo);
                        }
                    } else {
                        ReadKvBatchInfo(curBatchTmp, globalTensors, batchInfo);
                    }
                    if (!fusedTask) {
                        uint32_t curQNBlockTileCur = GetQNBlockTile(batchInfo.qSeqlen, groupSize);
                        curQNBlockNumCur = CeilDiv(groupSize, curQNBlockTileCur) * kvHeads;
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
                    runMainLoop(coreIdx, curBatchTmp, batchInfo, qNBlockIdxCur, qSBlockIdxCur, false, 0, 0, 0, 0,
                                globalTensors, descriptors, taskContexts, currentTaskStateSlot, issuedStackCount,
                                pipelineDrain, softmaxPingPongFlag, fusedHeadTile);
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

        if (flashDecodeFlag != 0U) {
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

    __aicore__ inline bool runMainLoop(uint32_t coreIdx, uint32_t BIdx, const BatchInfo& batchInfo, uint32_t qNBlockIdx,
                                       uint32_t qSBlockIdx, bool isSplitKV, int32_t stS2IdxNow, int32_t enS2IdxNow,
                                       uint64_t gmOffsetLseFD, uint64_t gmOffsetOFD, GlobalTensorBundle& globalTensors,
                                       StackDescriptor (&descriptors)[STACK_SLOTS],
                                       DelayedPVTaskContext (&taskContexts)[STACK_SLOTS],
                                       const uint32_t& currentTaskStateSlot, uint32_t& issuedStackCount,
                                       uint32_t pipelineDrain, uint32_t& softmaxPingPongFlag,
                                       uint32_t fusedHeadTile = 0U)
    {
        auto& gQ = globalTensors.gQ;
        auto& gK = globalTensors.gK;
        auto& gV = globalTensors.gV;
        auto& gMask = globalTensors.gMask;
        auto& gBlockTable = globalTensors.gBlockTable;
        auto& gO = globalTensors.gO;
        auto& gLse = globalTensors.gLse;
        auto& gLseFD = globalTensors.gLseFD;
        auto& gOFD = globalTensors.gOFD;
        auto& gS = globalTensors.gS;
        auto& gP = globalTensors.gP;
        auto& gOTmp = globalTensors.gOTmp;
        auto& gOUpdate = globalTensors.gOUpdate;
        auto& gKNew = globalTensors.gKNew;
        auto& gVNew = globalTensors.gVNew;
        auto& gQv = globalTensors.gQv;

        const bool appendKVFlag = kvNewSeqlen != 0U;
        const uint32_t qSeqlen = batchInfo.qSeqlen;
        const uint32_t kvSeqlenOld = batchInfo.kvSeqlenOld;
        const uint32_t kvSeqlen = kvSeqlenOld + kvNewSeqlen;
        const uint64_t prevQSeqlenSum = batchInfo.qTokenOffset;
        const uint64_t prevKvSeqlenSum = batchInfo.kvTokenOffset;

        uint64_t qBOffset = 0;
        uint64_t kBOffset = 0;
        uint64_t vBOffset = 0;
        uint64_t blockBOffset = 0;
        uint64_t oBOffset = 0;
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::BNSD) {
            // BNSD: each batch is a fixed set of qHeads / kvHeads planes; the batch
            // base is the plane size times the head count (no dependence on the
            // per-batch used sequence lengths). O is not affected: it is written as
            // contiguous BSND and uses the formula below.
            qBOffset = static_cast<uint64_t>(BIdx) * qHeads * qHeadStride;
            if constexpr (!PAGED_CACHE_FLAG) {
                kBOffset = static_cast<uint64_t>(BIdx) * kvHeads * kvHeadStrideK;
                vBOffset = static_cast<uint64_t>(BIdx) * kvHeads * kvHeadStrideV;
            } else {
                blockBOffset = static_cast<uint64_t>(BIdx) * blockTableStride;
            }
        } else {
            qBOffset = static_cast<uint64_t>(prevQSeqlenSum) * strideQ;
            if constexpr (!PAGED_CACHE_FLAG) {
                kBOffset = static_cast<uint64_t>(prevKvSeqlenSum) * strideK;
                vBOffset = static_cast<uint64_t>(prevKvSeqlenSum) * strideV;
            } else {
                blockBOffset = static_cast<uint64_t>(BIdx) * blockTableStride;
            }
        }
        // O is always contiguous BSND: one batch is prevQSeqlenSum rows of strideO.
        oBOffset = static_cast<uint64_t>(prevQSeqlenSum) * strideO;
        // LSE flat offset depends on the output layout the host allocates:
        //   BSND -> (batch, num_heads, seqlen) batch-major: head stride = maxQSeqlen,
        //           each batch occupies prevQSeqlenSum * qHeads elements.
        //   BNSD -> same as BSND: LSE is host-allocated as (batch, num_heads, seqlen)
        //           and the per-batch Q base step is maxQSeqlen.
        //   TND  -> (num_heads, total_q) head-major: head stride = totalQTokens,
        //           per-batch tokens are concatenated along the fast dim, so the
        //           per-batch offset is just prevQSeqlenSum (not scaled by qHeads).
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
        uint32_t qNBlockNumPerGroup = CeilDiv(groupSize, curQNBlockTile);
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
            qNStartIdx = qNBlockIdx * curQNBlockTile;
            kvNIdx = qNStartIdx / groupSize;
            qNBlockSize = AscendC::Std::min(curQNBlockTile, qHeads - qNStartIdx);
            if (groupSize != 1U && curQNBlockTile < groupSize) {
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

        uint64_t gmOffsetQ = qBOffset + static_cast<uint64_t>(qSBlockIdx * curQSBlockTile) * strideQ +
                             static_cast<uint64_t>(qNStartIdx) * qHeadStride;
        // MLA absorbed: latent query shares Q's token/head indexing but its
        // own pitch; BNSD batch base adds qHeads, BSND/TND use token stride.
        uint64_t qvBOffset;
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::BNSD) {
            qvBOffset = static_cast<uint64_t>(BIdx) * qHeads * qvHeadStride;
        } else {
            qvBOffset = static_cast<uint64_t>(prevQSeqlenSum) * strideQv;
        }
        uint64_t gmOffsetQv = qvBOffset + static_cast<uint64_t>(qSBlockIdx * curQSBlockTile) * strideQv +
                              static_cast<uint64_t>(qNStartIdx) * qvHeadStride;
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
        uint64_t gmOffsetLse =
            lseBOffset + static_cast<uint64_t>(qNStartIdx) * lseHeadStride + static_cast<uint64_t>(lseTokenOffset);

        uint32_t qSBlockSize =
            (qSBlockIdx == (curQSBlockNum - 1U)) ? (qSeqlen - qSBlockIdx * curQSBlockTile) : curQSBlockTile;
        uint32_t rowNum = qSBlockSize * qNBlockSize;
        uint32_t segN = AscendC::Std::min(qNBlockSize, groupSize);
        uint32_t segNum = CeilDiv(qNBlockSize, segN);
        uint32_t segRows = qSBlockSize * segN;
        uint32_t segL1Stride = RoundUp(segRows, FaiKenel::BLOCK_SIZE) * embedRound;

#ifdef __DAV_C220_CUBE__
        // Issue Q before the scalar window calculations; consume the MTE2 event before QK.
        const bool preloadedQ = rowNum != 0U && !mlaAbsorbed;
        if (preloadedQ) {
            for (uint32_t seg = 0; seg < segNum; ++seg) {
                LayoutQ layoutSegmentQ(segRows, embed, static_cast<uint32_t>(qHeadStride));
                blockMmadQK.template loadQGM<false>(gQ[gmOffsetQ + static_cast<uint64_t>(seg * segN) * qHeadStride],
                                                    layoutSegmentQ, segRows, segN, static_cast<uint32_t>(strideQ),
                                                    seg * segL1Stride, seg == 0, seg + 1 == segNum);
            }
        }
#endif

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
        if (maskType == 1U) {
            int64_t diffS = static_cast<int64_t>(kvSeqlen) - static_cast<int64_t>(qSeqlen);
            int64_t causalKvEnd = static_cast<int64_t>((qSBlockIdx + 1U) * curQSBlockTile) + diffS;
            causalKvEnd = causalKvEnd < 0 ? 0 : causalKvEnd;
            noSkipKvS = AscendC::Std::min(causalKvEnd, static_cast<int64_t>(kvSeqlen));
            kvSLoopNumTotal = CeilDiv(noSkipKvS, MAX_KV_STACK_LEN);
            invalidPrefixEndRow = qSeqlen > kvSeqlen ? static_cast<int32_t>(qSeqlen - kvSeqlen) : invalidPrefixEndRow;
        } else if (maskType == 2U) {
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
            kvStartOld = CeilDiv(kvSeqlenOld, MAX_KV_STACK_LEN);
            kvSLoopNumTotalOld =
                CeilDiv(AscendC::Std::max((int64_t)0, AscendC::Std::min(static_cast<int64_t>(noSkipKvS),
                                                                        static_cast<int64_t>(kvSeqlenOld))),
                        (int64_t)MAX_KV_STACK_LEN);
            kvLoopNumTotalNew = CeilDiv(kvNewSeqlen, MAX_KV_STACK_LEN);
            kvSLoopNumTotal = kvSLoopNumTotalOld + kvLoopNumTotalNew;
            kvEnd = kvSLoopNumTotal;
            // winKvEnd must be the per-phase total (v3 captures it after
            // the append update) so the FD fdEnd fallback covers old+new.
            winKvEnd = kvSLoopNumTotal;
        }

        // FD cap runs AFTER the append update (v3 order): the coreInfo S2
        // slice is final and must not be overridden by append's kvEnd.
        if (flashDecodeFlag != 0U) {
            uint32_t fdStart = static_cast<uint32_t>(stS2IdxNow);
            uint32_t fdEnd =
                (enS2IdxNow == static_cast<int32_t>(curKSBlockNum)) ? winKvEnd : static_cast<uint32_t>(enS2IdxNow);
            kvStart = AscendC::Std::max(fdStart, winKvStart);
            kvEnd = AscendC::Std::min(fdEnd, winKvEnd);
        }

        int32_t stackSeqCount = 0;
        uint32_t preKVNum = PRE_LAUNCH;
        uint32_t blockStackNum = (MAX_KV_STACK_LEN - 1 + pagedBlockSize) / pagedBlockSize;
        uint32_t stackSeqTile = MAX_KV_STACK_LEN;
        uint32_t stackSeqTilePad = MAX_KV_STACK_LEN;
        uint32_t taskStackCount = 0;

        // Keep issuedStackCount across tasks: the two delayed PV stacks of the
        // previous task are consumed by this task's loop, so a task with only one
        // or two KV stacks never pays a full pipeline drain. The last task on the
        // core flushes the ring via pipelineDrain.

        const bool taskOwnsSink = hasSink && (stS2IdxNow == 0);
        const bool isEmptyTask = kvStart >= kvEnd;
        if (__builtin_expect(isEmptyTask, false)) {
#ifdef __DAV_C220_CUBE__
            if (preloadedQ) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
            }
#endif
#ifdef __DAV_C220_VEC__
            if (!isSplitKV) {
                LayoutO layoutOInit(qSeqlen, static_cast<uint32_t>(oRowStride));
                LayoutLse layoutLseInit(qHeads, lseHeadStride);
                EpilogueInitOut epilogueInitOut(resource);
                epilogueInitOut(gO[gmOffsetO], gLse[gmOffsetLse], layoutOInit, layoutLseInit, qSBlockSize, qNBlockSize,
                                embedV, static_cast<uint32_t>(oHeadStride));
                if (taskOwnsSink) {
                    // gLse is the full BNS/NT buffer. lseBOffset is the batch base;
                    // head and token offsets are applied inside the overwrite.
                    epilogueRescaleO.OverwriteEmptyTaskLse(gLse[lseBOffset], lseHeadStride, qSBlockIdx * curQSBlockTile,
                                                           qSBlockSize, qNBlockSize, qNStartIdx, gSink);
                }
            } else if (taskOwnsSink) {
                epilogueRescaleO.OverwriteEmptySplitLse(gLseFD[gmOffsetLseFD], qSBlockSize, qNBlockSize, qNStartIdx,
                                                        gSink);
            }
#endif
            if (pipelineDrain == 0) {
                return false;
            }
            // A final empty task still drains the preceding tasks' delayed PV.
            kvStart = kvEnd;
        }

#ifdef __DAV_C220_CUBE__
        // layoutQTemp carries the per-head plane pitch as its row stride (used by
        // the Nd2Nz load as the source row distance): embed for BSND / TND,
        // maxQSeqlen * embed for BNSD. The token stride (distance between Q
        // token groups) is strideQ (qHeads * embed for BSND / TND, embed for BNSD).
        LayoutQ layoutQTemp(rowNum, embedQK, static_cast<uint32_t>(qHeadStride));
        LayoutK layoutKTemp(strideK, stackSeqTile);
        LayoutK layoutKLatent(strideV, stackSeqTile);
        LayoutV layoutVTemp(stackSeqTile, strideV);
        if (!isEmptyTask) {
            blockMmadQK.resetBlockStart(kvStart, pagedBlockSize);
            if (preloadedQ) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
            }
            if (mlaAbsorbed) {
                // Absorbed decode: the rope query/K go in as the secondary
                // sources and the latent ones through the primary operands.
                blockMmadQK.SetMlaLatentDim(embedV);
                blockMmadQK.SetMlaLatentQ(static_cast<uint32_t>(qvHeadStride), static_cast<uint32_t>(strideQv));
                blockMmadQK.SetMlaRopeQ(gQ[gmOffsetQ], static_cast<uint32_t>(qHeadStride),
                                        static_cast<uint32_t>(strideQ));
                blockMmadQK.SetMlaRopeK(gK[gmOffsetK], static_cast<uint32_t>(strideK), keyPageStride);
                blockMmadQK.loadQGM(gQv[gmOffsetQv], layoutQTemp, rowNum, qNBlockSize, static_cast<uint32_t>(strideQv));
            }
        }
#endif
#ifdef __DAV_C220_VEC__
        // Causal mask bounds are task invariants: hoist them out of the per-tile
        // loop so each KV tile only compares against the cached values.
        int64_t causalTriUp = 0;
        uint32_t causalTriDown = 0;
        uint32_t causalLastNoMaskTile = 0;
        if constexpr (MASK_TYPE == FaiKenel::MaskType::MASK_CAUSAL) {
            causalTriUp = static_cast<int64_t>(noSkipKvS) - static_cast<int64_t>(qSBlockSize);
            causalTriDown = static_cast<uint32_t>(noSkipKvS);
            if (causalTriUp + 1U == kvSeqlen) {
                causalLastNoMaskTile = kvSLoopNumTotal - 1U;
            } else if (causalTriUp + 1U == kvSeqlenOld) {
                causalLastNoMaskTile = kvStartOld - 1U;
            } else if (causalTriUp + 1U < kvSeqlenOld) {
                causalLastNoMaskTile = (causalTriUp + 1U) / MAX_KV_STACK_LEN - 1U;
            } else {
                causalLastNoMaskTile = kvStartOld + (causalTriUp + 1U - kvSeqlenOld) / MAX_KV_STACK_LEN - 1U;
            }
        }
#endif
        if (!isEmptyTask) {
            DelayedPVTaskContext& taskCtx = taskContexts[currentTaskStateSlot];
            taskCtx.rowNum = rowNum;
            taskCtx.qSBlockSize = qSBlockSize;
            taskCtx.qNBlockSize = qNBlockSize;
#ifdef __DAV_C220_CUBE__
            taskCtx.gmOffsetV = gmOffsetV;
            taskCtx.gmOffsetVNew = gmOffsetVNew;
            taskCtx.blockBOffset = blockBOffset;
            taskCtx.kvSLoopNumTotal = kvSLoopNumTotal;
            taskCtx.noSkipKvS = noSkipKvS;
#endif
#ifdef __DAV_C220_VEC__
            taskCtx.gmOffsetO = gmOffsetO;
            taskCtx.gmOffsetLse = gmOffsetLse;
            taskCtx.gmOffsetLseFD = gmOffsetLseFD;
            taskCtx.gmOffsetOFD = gmOffsetOFD;
            taskCtx.qSeqlen = qSeqlen;
            taskCtx.invalidSuffixStartRow = invalidSuffixStartRow;
            taskCtx.invalidPrefixEndRow = invalidPrefixEndRow;
            taskCtx.qSBlockIdx = static_cast<int32_t>(qSBlockIdx);
            taskCtx.curQNBlockTile = static_cast<int32_t>(curQNBlockTile);
            taskCtx.isSplitKV = isSplitKV;
            taskCtx.applySink = taskOwnsSink;
            taskCtx.qNStartIdx = qNStartIdx;
#endif
        }
        for (uint32_t kvSIdx = kvStart; kvSIdx < kvEnd + pipelineDrain; kvSIdx++) {
            if (kvSIdx < kvEnd) {
                const bool isAppendBlock = appendKVFlag && (kvSIdx >= kvStartOld);
                const uint32_t kvSIdxLocal = isAppendBlock ? kvSIdx - kvStartOld : kvSIdx;
                const uint32_t curStackTileMod = issuedStackCount % STACK_SLOTS;
                StackDescriptor& desc = descriptors[curStackTileMod];
                // Bound split tails by the fixed QK/PV workspace capacity.
                desc.stackSeqTile = AscendC::Std::min(
                    MAX_KV_STACK_LEN, GetStackSeqTile(isAppendBlock, kvSIdx, kvSIdxLocal, kvLoopNumTotalNew,
                                                      kvSLoopNumTotalOld, noSkipKvS, kvSeqlenOld, kvNewSeqlen));
                desc.taskStateSlot = currentTaskStateSlot;
#ifdef __DAV_C220_CUBE__
                const bool doCopyback = isAppendBlock && (qSBlockIdx == (BIdx % curQSBlockNum));
                auto gQKSrc = isAppendBlock ? gKNew : gK;
                const uint64_t qkSrcOffset = isAppendBlock ? gmOffsetKNew : gmOffsetK;
                const uint64_t qkCacheOffset =
                    doCopyback ? static_cast<uint64_t>(kvSeqlenOld) + kvSIdxLocal * MAX_KV_STACK_LEN : 0;
                // Delayed PV retains this stack's source, cache destination and writeback owner.
                desc.pvCacheOffset = qkCacheOffset;
                desc.isAppendBlock = isAppendBlock;
                desc.doCopyback = doCopyback;
                desc.kvSIdx = kvSIdxLocal;
#endif
#ifdef __DAV_C220_VEC__
                desc.firstStack = taskStackCount == 0;
                desc.lastStack = kvSIdx + 1 >= kvEnd;
#endif
                uint64_t gmOffsetS = static_cast<uint64_t>(coreIdx * WORKSPACE_BLOCK_SIZE_DB * STACK_SLOTS +
                                                           curStackTileMod * WORKSPACE_BLOCK_SIZE_DB);
                GemmCoord actualBlockShapeQK{rowNum, desc.stackSeqTile, embedQK};
                LayoutS layOutS(rowNum, desc.stackSeqTile, stackSeqTilePad);
#ifdef __DAV_C220_CUBE__
                // MLA absorbed: latent half of QK K is the value cache, so QK
                // source/layout/token stride are PV's; rope tail from rope K.
                AscendC::GlobalTensor<ElementK> gQKSrcLatent = mlaAbsorbed ? gV[gmOffsetV] : gQKSrc[qkSrcOffset];
                LayoutK layoutQKSrc = mlaAbsorbed ? layoutKLatent : layoutKTemp;
                const uint32_t qkStrideKV = mlaAbsorbed ? static_cast<uint32_t>(strideV) : strideK;
                // Newkv blocks read the contiguous k_new tensor and write back
                // into the cache (page-addressed when paged); old blocks read
                // the cache via the page table.
                if constexpr (PAGED_CACHE_FLAG) {
                    blockMmadQK(gQ[gmOffsetQ], gQKSrcLatent, gS[gmOffsetS],
                                isAppendBlock ? gBlockTable : gBlockTable[blockBOffset], layoutQTemp, layoutQKSrc,
                                layOutS, actualBlockShapeQK, kvSIdxLocal, kvSLoopNumTotal, pagedBlockSize, qkStrideKV,
                                doCopyback, gK[gmOffsetK], qkCacheOffset, gBlockTable,
                                isAppendBlock ? pagedBlockSize : 0U, static_cast<uint32_t>(blockBOffset));
                } else {
                    if (mlaAbsorbed) {
                        blockMmadQK(gQ[gmOffsetQ], gQKSrcLatent, gS[gmOffsetS], gBlockTable, layoutQTemp, layoutQKSrc,
                                    layOutS, actualBlockShapeQK, kvSIdxLocal, kvSLoopNumTotal, pagedBlockSize,
                                    qkStrideKV, doCopyback, gK[gmOffsetK], qkCacheOffset);
                    } else if (segNum == 1U) {
                        blockMmadQK(gQ[gmOffsetQ], gQKSrc[qkSrcOffset], gS[gmOffsetS], gBlockTable, layoutQTemp,
                                    layoutKTemp, layOutS, actualBlockShapeQK, kvSIdxLocal, kvSLoopNumTotal,
                                    pagedBlockSize, strideK, doCopyback, gK[gmOffsetK], qkCacheOffset);
                    } else {
                        LayoutQ layoutSegmentQ(segRows, embed, static_cast<uint32_t>(qHeadStride));
                        LayoutS layoutSegmentS(segRows, desc.stackSeqTile, stackSeqTilePad);
                        GemmCoord segmentShapeQK{segRows, desc.stackSeqTile, embed};
                        for (uint32_t seg = 0; seg < segNum; ++seg) {
                            uint64_t kHeadOffset = static_cast<uint64_t>(seg) * kvHeadStrideK;
                            blockMmadQK(gQ[gmOffsetQ + static_cast<uint64_t>(seg * segN) * qHeadStride],
                                        gQKSrc[qkSrcOffset + kHeadOffset],
                                        gS[gmOffsetS + seg * segRows * stackSeqTilePad], gBlockTable, layoutSegmentQ,
                                        layoutKTemp, layoutSegmentS, segmentShapeQK, kvSIdxLocal, kvSLoopNumTotal,
                                        pagedBlockSize, strideK, doCopyback, gK[gmOffsetK + kHeadOffset], qkCacheOffset,
                                        AscendC::GlobalTensor<int32_t>(), 0, 0, seg * segL1Stride);
                        }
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
                if constexpr (MASK_TYPE == FaiKenel::MaskType::MASK_CAUSAL) {
                    const int64_t triUp = causalTriUp;
                    const uint32_t triDown = causalTriDown;
                    bool doTriUMask = triUp < static_cast<int64_t>(kvSEndIdx - 1U);
                    // A single call site per branch: the softmax body is fully
                    // inlined, so duplicating the call for the flash-decode flag
                    // doubles the per-tile instruction footprint (icache pressure).
                    const bool isFlashDecode = (flashDecodeFlag != 0U);
                    if (doTriUMask) {
                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gMask, layOutP, layOutS, layOutMask,
                                              actualBlockShapeQK, desc.firstStack, qSBlockSize, qNBlockSize,
                                              curStackTileMod, desc.taskStateSlot, qkReady, softmaxPingPongFlag, triUp,
                                              triDown, kvSStartIdx, kvSEndIdx, isFlashDecode ? isSplitKV : false);
                    } else {
                        const uint32_t lastNoMaskTile = causalLastNoMaskTile;
                        const int32_t lastNoMaskStackId =
                            isFlashDecode ? ((int32_t)lastNoMaskTile - (int32_t)kvStart) : (int32_t)lastNoMaskTile;
                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], layOutP, layOutS, actualBlockShapeQK,
                                              desc.firstStack, (stackSeqCount == lastNoMaskStackId), qSBlockSize,
                                              qNBlockSize, curStackTileMod, desc.taskStateSlot, qkReady,
                                              softmaxPingPongFlag, isFlashDecode ? isSplitKV : false, false, false);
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
                                              (flashDecodeFlag != 0U) ? isSplitKV : false);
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
                                              softmaxPingPongFlag, (flashDecodeFlag != 0U) ? isSplitKV : false,
                                              startsWithMaskTile, startsWithMaskThenNomaskFlag);
                        startsWithMaskTile = false;
                    }
                } else {
                    epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], layOutP, layOutS, actualBlockShapeQK,
                                          desc.firstStack, 0, qSBlockSize, qNBlockSize, curStackTileMod,
                                          desc.taskStateSlot, qkReady, softmaxPingPongFlag,
                                          (flashDecodeFlag != 0U) ? isSplitKV : false, false, false);
                }
                Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
            }
            if (issuedStackCount >= PRE_LAUNCH) {
                const uint32_t pvSlot = (issuedStackCount - PRE_LAUNCH) % STACK_SLOTS;
                StackDescriptor& pvDesc = descriptors[pvSlot];
                DelayedPVTaskContext& task = taskContexts[pvDesc.taskStateSlot];
                uint64_t gmOffsetOTmp = static_cast<uint64_t>(coreIdx * WORKSPACE_BLOCK_SIZE_DB * STACK_SLOTS +
                                                              pvSlot * WORKSPACE_BLOCK_SIZE_DB);
                GemmCoord actualBlockShapePV{task.rowNum, embedV, pvDesc.stackSeqTile};
                LayoutOTmp layoutOTmp(task.rowNum, embedV, embedRoundV);
#ifdef __DAV_C220_CUBE__
                auto gPVSrc = pvDesc.isAppendBlock ? gVNew : gV;
                const uint64_t gmOffsetVSrc = pvDesc.isAppendBlock ? task.gmOffsetVNew : task.gmOffsetV;
                LayoutP layoutPTemp(task.rowNum, pvDesc.stackSeqTile, stackSeqTilePad);
                uint64_t gmOffsetP = coreIdx * WORKSPACE_BLOCK_SIZE_DB * STACK_SLOTS + pvSlot * WORKSPACE_BLOCK_SIZE_DB;
                if constexpr (PAGED_CACHE_FLAG) {
                    // Delayed PV derives its page cursor from its own stack, not the current QK task.
                    blockMmadPV.resetBlockStart(pvDesc.kvSIdx, pagedBlockSize);
                    blockMmadPV(gP[gmOffsetP], gPVSrc[gmOffsetVSrc], gOTmp[gmOffsetOTmp],
                                pvDesc.isAppendBlock ? gBlockTable : gBlockTable[task.blockBOffset], layoutPTemp,
                                layoutVTemp, layoutOTmp, actualBlockShapePV, pvDesc.kvSIdx, task.kvSLoopNumTotal,
                                pagedBlockSize, task.noSkipKvS, strideV, blockStackNum, softmaxReady, pvDesc.doCopyback,
                                gV[task.gmOffsetV], pvDesc.pvCacheOffset, gBlockTable,
                                pvDesc.isAppendBlock ? pagedBlockSize : 0U, static_cast<uint32_t>(task.blockBOffset));
                } else if (task.qNBlockSize <= groupSize) {
                    blockMmadPV(gP[gmOffsetP], gPVSrc[gmOffsetVSrc], gOTmp[gmOffsetOTmp], gBlockTable, layoutPTemp,
                                layoutVTemp, layoutOTmp, actualBlockShapePV, pvDesc.kvSIdx, task.kvSLoopNumTotal,
                                pagedBlockSize, task.noSkipKvS, strideV, blockStackNum, softmaxReady, pvDesc.doCopyback,
                                gV[task.gmOffsetV], pvDesc.pvCacheOffset);
                } else {
                    uint32_t pvSegN = AscendC::Std::min(task.qNBlockSize, groupSize);
                    uint32_t pvSegNum = CeilDiv(task.qNBlockSize, pvSegN);
                    uint32_t pvSegRows = task.qSBlockSize * pvSegN;
                    LayoutP layoutSegmentP(pvSegRows, pvDesc.stackSeqTile, stackSeqTilePad);
                    LayoutOTmp layoutSegmentO(pvSegRows, embedV, embedRoundV);
                    GemmCoord segmentShapePV{pvSegRows, embedV, pvDesc.stackSeqTile};
                    for (uint32_t seg = 0; seg < pvSegNum; ++seg) {
                        uint64_t vHeadOffset = static_cast<uint64_t>(seg) * kvHeadStrideV;
                        blockMmadPV(gP[gmOffsetP + seg * pvSegRows * stackSeqTilePad],
                                    gPVSrc[gmOffsetVSrc + vHeadOffset],
                                    gOTmp[gmOffsetOTmp + seg * pvSegRows * embedRoundV], gBlockTable, layoutSegmentP,
                                    layoutVTemp, layoutSegmentO, segmentShapePV, pvDesc.kvSIdx, task.kvSLoopNumTotal,
                                    pagedBlockSize, task.noSkipKvS, strideV, blockStackNum, softmaxReady,
                                    pvDesc.doCopyback, gV[task.gmOffsetV + vHeadOffset], pvDesc.pvCacheOffset,
                                    AscendC::GlobalTensor<int32_t>(), 0, 0, seg == 0);
                    }
                }
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady);
#endif
#ifdef __DAV_C220_VEC__
                LayoutO layoutO(task.qSeqlen, static_cast<uint32_t>(oRowStride));
                LayoutUpdate layoutUpdate(task.rowNum, embedV, embedRoundV);
                // Head-major LSE: (num_heads, headStride). stride(0)=headStride is
                // maxQSeqlen (BSND) or totalQTokens (TND) — the correct per-layout head
                // stride, so rescale_o.hpp's gLse[qNIdx * layoutLse.stride(0)] lands right.
                LayoutLse layoutLse(qHeads, (INPUT_LAYOUT == FaiKenel::inputLayout::TND) ? totalQTokens : maxQSeqlen);
                uint64_t gmOffsetUpdate = (uint64_t)(coreIdx * WORKSPACE_BLOCK_SIZE_DB);

                if (flashDecodeFlag != 0U) {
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
                                     actualBlockShapePV, pvReady, task.qSBlockSize, task.qNBlockSize, pvDesc.firstStack,
                                     pvDesc.lastStack, pvSlot, pvDesc.taskStateSlot, static_cast<uint32_t>(oHeadStride),
                                     splitParams, 0, 0, 0, 0, 1, hasSink, task.applySink && pvDesc.lastStack,
                                     task.qNStartIdx, gSink);
                } else {
                    epilogueRescaleO(gO[task.gmOffsetO], gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate],
                                     gLse[task.gmOffsetLse], layoutO, layoutOTmp, layoutUpdate, layoutLse,
                                     actualBlockShapePV, pvReady, task.qSBlockSize, task.qNBlockSize, pvDesc.firstStack,
                                     pvDesc.lastStack, pvSlot, pvDesc.taskStateSlot, static_cast<uint32_t>(oHeadStride),
                                     typename EpilogueRescaleO::SplitKVParams(), task.invalidSuffixStartRow,
                                     task.invalidPrefixEndRow, task.qSeqlen, task.qSBlockIdx, task.curQNBlockTile,
                                     hasSink, task.applySink && pvDesc.lastStack, task.qNStartIdx, gSink);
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
    // MLA absorbed decode: QK runs over [latent(embedV) | rope(embed)].
    bool mlaAbsorbed = false;
    uint32_t embedQK = 0;
    uint32_t pagedBlockSize;
    uint64_t blockTableStride;
    uint32_t maxNumBlocksPerBatch;
    uint32_t firstBatchTaskNum;
    uint32_t totalTaskNum;
    uint32_t blockSize;
    uint32_t maskType;
    int64_t windowSizeLeft;
    int64_t windowSizeRight;
    float scaleValue;
    float softcapValue;
    uint32_t totalQTokens;
    uint32_t maxQSeqlen;
    // BNSD only: allocated per-head KV plane length (k.size(2)); 0 otherwise.
    uint32_t kvSeqlenAllocated;
    uint32_t flashDecodeFlag;
    static constexpr uint32_t kvNewSeqlen = 0;
    static constexpr uint32_t kvCacheSeqlen = 0;

    // Sequence-step strides (row pitch of the sequence dim).
    uint64_t strideQ;
    uint64_t strideO;
    uint64_t strideK;
    uint64_t strideV;
    // Per-head plane pitches (layout dependent).
    uint64_t qHeadStride;
    uint64_t oHeadStride;
    // MLA absorbed: packed pitch of the latent query.
    uint64_t strideQv;
    uint64_t qvHeadStride;
    // MLA absorbed: rope K cache page stride; latent K uses value stride.
    uint64_t keyPageStride;
    uint64_t kvHeadStrideK;
    uint64_t kvHeadStrideV;
    // Output row pitch: qHeads * embedV (contiguous BSND for every input layout).
    uint64_t oRowStride;
    uint32_t embedRound;
    uint32_t embedRoundV;
    uint32_t groupSize;
    bool fusedTask = false;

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
          Epilogue::LseModeT lseMode = Epilogue::LseModeT::NONE, bool HAS_SOFTCAP = false>
__global__ __aicore__ void FAInfer(uint64_t fftsAddr, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask,
                                   GM_ADDR blockTables, GM_ADDR o, GM_ADDR lse, GM_ADDR actualQseqlen,
                                   GM_ADDR actualKvseqlen, GM_ADDR workspace, GM_ADDR tiling, GM_ADDR runtime,
                                   uint64_t blockTableStride, GM_ADDR seqUsedQ, GM_ADDR seqUsedKv,
                                   int64_t kvSeqlenAllocated, GM_ADDR sink, GM_ADDR qv = nullptr)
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
    using DispatchPolicyQK = Gemm::MmadAtlasA2FAIQKT<PagedCacheFlag, false, inLayout == FaiKenel::inputLayout::BNSD>;
    using QType = Gemm::GemmType<ElementQ, LayoutQ>;
    using KType = Gemm::GemmType<ElementK, LayoutK>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using BlockMmadQK = Gemm::Block::BlockMmad<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, QType, KType, SType>;

    using DispatchPolicyOnlineSoftmax = Epilogue::EpilogueAtlasA2OnlineSoftmaxT<lseMode, IntermCalcPrec, HAS_SOFTCAP>;
    using PType = Gemm::GemmType<ElementP, LayoutP>;
    using maskType = Gemm::GemmType<ElementMask, LayoutMask>;
    using EpilogueOnlineSoftmax = Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType, maskType>;

    using L1TileShapePV = GemmShape<128, 128, 256>;
    using L0TileShapePV = GemmShape<128, 128, 128>;
    using DispatchPolicyPV = Gemm::MmadAtlasA2FAIPVT<PagedCacheFlag, false>;
    using VType = Gemm::GemmType<ElementV, LayoutV>;
    using OTmpType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
    using BlockMmadPV = Gemm::Block::BlockMmad<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, PType, VType, OTmpType>;

    using DispatchPolicyRescaleO = Epilogue::EpilogueAtlasA2RescaleOT<lseMode, IntermCalcPrec>;
    using OType = Gemm::GemmType<ElementO, LayoutO>;
    using OUpdateType = Gemm::GemmType<ElementUpdate, LayoutUpdate>;
    using LseType = Gemm::GemmType<ElementLse, LayoutLse>;
    using EpilogueRescaleO =
        Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, OType, OTmpType, OUpdateType, LseType>;

    using SplitInfoType = splitNode[25];
    using CombineScale = Epilogue::Block::CombineScale<OType, LseType, SplitInfoType>;
    using FAInferKernelType = FAInferKernel<BlockMmadQK, BlockMmadPV, EpilogueOnlineSoftmax, EpilogueRescaleO,
                                            PagedCacheFlag, maskCategory, inLayout, CombineScale>;

    FAIKernelParams params{
        q,    k,         v,      mask,    blockTables,      actualQseqlen, actualKvseqlen, o,
        lse,  workspace, tiling, runtime, blockTableStride, seqUsedQ,      seqUsedKv,      kvSeqlenAllocated,
        sink, qv};
    FAInferKernelType flashAttnInfer;
    flashAttnInfer(params);
}
} // namespace SplitFuse
