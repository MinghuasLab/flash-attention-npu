/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 */

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/layout/layout.hpp"

#define GEMM_BLOCK_BLOCK_MMAD_FLASH_ATTENTION_QK_HPP
#define GEMM_BLOCK_BLOCK_MMAD_FLASH_ATTENTION_QK_DN_HPP
#define GEMM_BLOCK_BLOCK_MMAD_FLASH_ATTENTION_PV_HPP
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"

#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "fwd_resource.hpp"
#include "fwd_resource_plan.h"
#define EPILOGUE_BLOCK_BLOCK_EPILOGUE_FLASH_ATTENTION_SOFTMAX_HIGH_PREC_HPP
#define EPILOGUE_BLOCK_BLOCK_EPILOGUE_FLASH_ATTENTION_RESCALE_O_HPP
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"

#include "tla/tensor.hpp"
#include "tla/layout.hpp"

#include "kernel_common.hpp"
#include "fa_block.h"
#include "rescale_o.hpp"
#include "online_softmax.hpp"
#include "init_outputs.hpp"
#include "qk_matmul.hpp"
#include "qk_matmul_DN.hpp"
#include "pv_matmul.hpp"
#include "tilingdata.h"
#include "fd_combine.hpp"
#include "fused_task.h"

using namespace Catlass;
using namespace tla;

static constexpr uint32_t PRE_LAUNCH = 2;
static constexpr uint32_t MAX_CROSS_CORE_BUF_STAGES = PRE_LAUNCH + 1;
static constexpr uint32_t UB_S_OTMP_BUF_STAGES = 2;
static constexpr uint32_t UB_S_BUF_STAGES = 2;
// One descriptor per in-flight kv tile: tile i is described when its QK is
// issued and consumed PRE_LAUNCH steps later, possibly inside a later task.
static constexpr uint32_t PV_DESC_SLOTS = PRE_LAUNCH + 2;

template <class BlockMmadQK, class EpilogueOnlineSoftmax, class BlockMmadPV, class EpilogueRescaleO, Format qFormat,
          Format kvFormat, CacheMode kvcacheType, PageShape kvcacheShape, MaskCategory maskCategory,
          CacheLayout cacheLayout, bool IsDN, bool LseMode>
class FAIKernel950 {
  public:
    using ArchTag = typename BlockMmadQK::ArchTag;

    using ElementQ = std::conditional_t<IsDN, typename BlockMmadQK::ElementB, typename BlockMmadQK::ElementA>;
    using ElementK = std::conditional_t<IsDN, typename BlockMmadQK::ElementA, typename BlockMmadQK::ElementB>;
    using ElementS = typename EpilogueOnlineSoftmax::ElementInput;
    using ElementP = typename BlockMmadPV::ElementA;
    using ElementV = typename BlockMmadPV::ElementB;
    using ElementOTmp = typename BlockMmadPV::ElementC;
    using ElementO = typename BlockMmadQK::ElementA;

    using LayoutQ = std::conditional_t<IsDN, layout::ColumnMajor, layout::RowMajor>;
    using LayoutK = std::conditional_t<IsDN, layout::RowMajor, layout::ColumnMajor>;
    using LayoutS = layout::RowMajor;
    using LayoutP = layout::RowMajor;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;

    uint32_t otmpStages_ = 2U;
    bool hasSeqUsedQ = false;
    bool hasSeqUsedKv = false;

    __aicore__ inline FAIKernel950() {}

    // Per-task parameters that survive until the task's delayed PV / rescale
    // completes, split by core type so Cube and Vector only store fields they read.
    struct PvTaskDesc {
#ifdef __DAV_CUBE__
        uint64_t gmOffsetV;
        uint64_t blockBOffset;
        uint32_t kShapeRow;
        uint32_t vShapeCol;
        uint32_t kvNumTokens;
        uint32_t rowNum;
        uint32_t rowNumRound;
        uint32_t segmentRows;
        uint32_t segmentCount;
        int64_t vHeadStride;
#endif
#ifdef __DAV_VEC__
        uint64_t gmOffsetO;
        uint64_t lseOffset;
        uint32_t strideO;
        uint32_t oHeadStride;
        uint32_t lseHeadStride;
        uint32_t rowNum;
        uint32_t kvSLoopCount;
        uint32_t qSBlockSize;
        uint32_t qNBlockSize;
        uint32_t statsSlot;
        uint32_t fullyMaskedRowsPerHead;
        uint32_t partialId;
        int32_t delStartRow;
        int32_t delEndRow;
        uint32_t qSeqlen;
        uint32_t qSTileStart;
        bool writePartial;
#endif
    };

    // Lightweight per-tile descriptor (12 bytes per slot); pipelineTileSeq is
    // identical to pvIssued when consumed in FIFO order.
    struct PvTileDesc {
        uint32_t kvSTileSizeAct;
#ifdef __DAV_CUBE__
        uint32_t kvSTileIdx;
#endif
#ifdef __DAV_VEC__
        uint32_t relIdx;
#endif
        uint32_t taskSlot;
    };

    // *Used* lengths from seqused when provided; cu stays the region layout.
    __aicore__ inline int64_t GetQSeqLen(uint32_t bIdx, uint32_t maxQSeqlen, AscendC::GlobalTensor<int32_t>& gQSeq,
                                         AscendC::GlobalTensor<int32_t>& gSeqUsedQ) const
    {
        if constexpr (qFormat == Format::TND) {
            if (hasSeqUsedQ) {
                return static_cast<int64_t>(gSeqUsedQ.GetValue(bIdx));
            }
            return static_cast<int64_t>(gQSeq.GetValue(bIdx + 1) - gQSeq.GetValue(bIdx));
        }
        return static_cast<int64_t>(maxQSeqlen);
    }

    __aicore__ inline int64_t GetKvSeqLen(uint32_t bIdx, AscendC::GlobalTensor<int32_t>& gKvSeq,
                                          AscendC::GlobalTensor<int32_t>& gSeqUsedKv) const
    {
        if constexpr (kvFormat == Format::BNSD) {
            // BNSD KV is indexed per (batch, head) with the allocated plane length;
            // never use the TND cumulative-length differencing.
            if (hasSeqUsedKv) {
                return static_cast<int64_t>(gSeqUsedKv.GetValue(bIdx));
            }
            return static_cast<int64_t>(gKvSeq.GetValue(bIdx));
        } else if constexpr (kvFormat == Format::TND) {
            if (hasSeqUsedKv) {
                return static_cast<int64_t>(gSeqUsedKv.GetValue(bIdx));
            }
            if constexpr (kvcacheType == CacheMode::normalCache) {
                return static_cast<int64_t>(gKvSeq.GetValue(bIdx + 1) - gKvSeq.GetValue(bIdx));
            }
            return static_cast<int64_t>(gKvSeq.GetValue(bIdx));
        } else {
            return static_cast<int64_t>(gKvSeq.GetValue(bIdx));
        }
    }

    __aicore__ inline void operator()(FAIKernelParams const& params)
    {
        __gm__ const FAInferStaticTilingData* faiTilingData =
            reinterpret_cast<__gm__ const FAInferStaticTilingData*>(params.tiling);
        __gm__ const FAInferRuntimeData* runtimeTilingData =
            reinterpret_cast<__gm__ const FAInferRuntimeData*>(params.runtimeTiling);
        AscendC::GlobalTensor<ElementQ> gQ;
        gQ.SetGlobalBuffer((__gm__ ElementQ*)params.q);
        AscendC::GlobalTensor<ElementK> gK;
        gK.SetGlobalBuffer((__gm__ ElementK*)params.k);
        AscendC::GlobalTensor<ElementK> gV;
        gV.SetGlobalBuffer((__gm__ ElementK*)params.v);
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
        AscendC::GlobalTensor<int32_t> gBlockTable;
        gBlockTable.SetGlobalBuffer((__gm__ int32_t*)(params.blockTables));
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        AscendC::GlobalTensor<float> gLse;
        gLse.SetGlobalBuffer((__gm__ float*)params.lse);
        AscendC::GlobalTensor<float> gPartialLse;
        AscendC::GlobalTensor<float> gPartialO;
        const uint64_t tailSplitWord = faiTilingData->fdTailSplit;
        tailSplitFlag_ = static_cast<uint32_t>(tailSplitWord >> 32) != 0U && runtimeTilingData->allowFlashDecode != 0U;
        headTaskNum_ = tailSplitFlag_ != 0U ? static_cast<uint32_t>(tailSplitWord & 0xFFFFFFFFULL) : 0U;
        flashDecodeFlag_ =
            faiTilingData->flashDecodeFlag != 0U && runtimeTilingData->allowFlashDecode != 0U && tailSplitFlag_ == 0U;
        if (flashDecodeFlag_ != 0U || tailSplitFlag_ != 0U) {
            gPartialLse.SetGlobalBuffer((__gm__ float*)(params.workSpace + faiTilingData->fdPartialLseOffset));
            gPartialO.SetGlobalBuffer((__gm__ float*)(params.workSpace + faiTilingData->fdPartialOOffset));
        }
        //tiling data

        batch_ = faiTilingData->batch;
        // Packed TND LSE is laid out as [H, total packed Q tokens] and the total
        // is cu_seqlens_q[batch], i.e. fixed for the whole launch. Read that GM
        // scalar once here: doing it per task put a scalar GM load on the AIV
        // critical path of every QK/PV tile.
#ifdef __DAV_VEC__
        if constexpr (qFormat == Format::TND) {
            lseHeadStrideTnd_ = static_cast<uint32_t>(gActualQseqlen.GetValue(batch_));
        }
#endif
        qHeads_ = faiTilingData->numHeads;
        kvHeads_ = faiTilingData->kvHeads;
        embed_ = faiTilingData->embeddingSize;
        embedV_ = faiTilingData->embeddingSizeV;
        firstBatchTaskNum_ = faiTilingData->firstBatchTaskNum;
        totalTaskNum_ = faiTilingData->totalTaskNum;
        scaleValue_ = runtimeTilingData->scaleValue;
        softcapValue_ = runtimeTilingData->softcapValue;
        // base tile info
        qBaseTile_ = faiTilingData->qBaseTile;
        kvBaseTile_ = faiTilingData->kvBaseTile;
        // whether actual seqlen is provided
        actSeqAval_ = faiTilingData->actSeqAval;
        taskOrderMode_ = faiTilingData->taskOrderMode;
        // aligned seqlen q & kv
        qSeqlenAligned_ = faiTilingData->qSeqlenAligned;
        kvSeqlenAligned_ = faiTilingData->kvSeqlenAligned;
        maxNumBlocksPerBatch_ = runtimeTilingData->maxNumBlocksPerBatch;
        blockSize_ = runtimeTilingData->blockSize;
        numBlocks_ = runtimeTilingData->numBlocks;
        qkL1TileM_ = faiTilingData->qkL1TileM;
        qkL1TileN_ = faiTilingData->qkL1TileN;
        qkL1TileKLeft_ = faiTilingData->qkL1TileKLeft;
        qkL1TileKRight_ = faiTilingData->qkL1TileKRight;
        pvL1TileM_ = faiTilingData->pvL1TileM;
        pvL1TileN_ = faiTilingData->pvL1TileN;
        pvL1TileKLeft_ = faiTilingData->pvL1TileKLeft;
        pvL1TileKRight_ = faiTilingData->pvL1TileKRight;
        qL1BufNum_ = faiTilingData->qL1BufNum;
        kL1BufNum_ = faiTilingData->kL1BufNum;
        vL1BufNum_ = faiTilingData->vL1BufNum;
        pL1BufNum_ = faiTilingData->pL1BufNum;
        windowSizeLeft_ = runtimeTilingData->windowSizeLeft;
        windowSizeRight_ = runtimeTilingData->windowSizeRight;
        fdCombineTaskNum_ = faiTilingData->fdCombineTaskNum;
        fdRowCapacity_ = faiTilingData->fdRowCapacity;
        fdLseSubStride_ = faiTilingData->fdLseSubStride;

        const uint32_t qSlotBytes = qkL1TileM_ * qkL1TileKLeft_ * sizeof(ElementQ);
        const uint32_t kSlotBytes = qkL1TileKRight_ * qkL1TileN_ * sizeof(ElementK);
        const uint32_t pSlotBytes = pvL1TileM_ * pvL1TileKLeft_ * sizeof(ElementP);
        const uint32_t vSlotBytes = pvL1TileN_ * pvL1TileKRight_ * sizeof(ElementV);
        const uint32_t kBytes = kSlotBytes * kL1BufNum_;
        const uint32_t pBytes = pSlotBytes * pL1BufNum_;
        const uint32_t vBytes = vSlotBytes * vL1BufNum_;
        // Use the same effective count for Cube and Vector, including legacy one-slot metadata.
        qL1BufNum_ = qL1BufNum_ == 2U && 2U * qSlotBytes + kBytes + pBytes + vBytes <= ArchTag::L1_SIZE ? 2U : 1U;
        const auto l1Plan = fa950_plan::MakeL1Plan(qSlotBytes, qL1BufNum_, kSlotBytes, kL1BufNum_, pSlotBytes,
                                                   pL1BufNum_, vSlotBytes, vL1BufNum_, ArchTag::L1_SIZE);
        const auto ubPlan = fa950_plan::KernelUbPlan(embedV_, qBaseTile_);
        otmpStages_ = ubPlan.otmpStages;
        const uint32_t ubSRoundTile = 128;

        Gemm::Block::BlockMmadQKTileHelper qkL1TileHelper(qkL1TileM_, qkL1TileN_, qkL1TileKLeft_, qkL1TileKRight_,
                                                          qL1BufNum_, kL1BufNum_);
        Gemm::Block::BlockMmadPVTileHelper pvL1TileHelper(pvL1TileM_, pvL1TileN_, pvL1TileKLeft_, pvL1TileKRight_,
                                                          pL1BufNum_, vL1BufNum_);

        qkL0ATotalStages_ = CeilDiv(Q_M_TILE_MAX, BlockMmadQK::L0_TILE_M) * CeilDiv(embed_, BlockMmadQK::L0_TILE_K);
        qkL0BTotalStages_ = CeilDiv(kvBaseTile_, BlockMmadQK::L0_TILE_N) * CeilDiv(embed_, BlockMmadQK::L0_TILE_K);
        pvL0ATotalStages_ =
            CeilDiv(Q_M_TILE_MAX, BlockMmadPV::L0_TILE_M) * CeilDiv(kvBaseTile_, BlockMmadPV::L0_TILE_K);
        pvL0BTotalStages_ = CeilDiv(kvBaseTile_, BlockMmadPV::L0_TILE_K) * CeilDiv(embedV_, BlockMmadPV::L0_TILE_N);

        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();
        // The tail schedule is planned on the Host for a fixed core count: the
        // round-robin head ends exactly on a task boundary and every planned
        // slice has a core to run it. If the launched grid disagrees, keep the
        // plain round-robin launch instead of leaving planned partials
        // unwritten (this also covers a hand-written tiling blob).
        if (tailSplitFlag_ != 0U && ((headTaskNum_ % coreNum) != 0U || faiTilingData->fdActiveCoreNum > coreNum)) {
            tailSplitFlag_ = 0U;
            flashDecodeFlag_ = 0U;
        }

        InitSyncFlags<4, 4, 4>();
#ifdef __DAV_CUBE__
        coreIdx = AscendC::GetBlockIdx();
        BlockMmadQK blockMmadQK(resource, qkL1TileHelper, l1Plan);
        BlockMmadPV blockMmadPV(resource, pvL1TileHelper, l1Plan);
        blockMmadQK.SetPageStride(params.storage.keyPageStride);
        blockMmadPV.SetPageStride(params.storage.valuePageStride);
#endif

        // Launch-invariant tiling scalars. The task loop below cannot rely on the
        // compiler hoisting these reads: GM stores through gQ/gK/gV/gO may alias
        // the tiling buffer, so every textual read would stay a scalar GM load on
        // the AIV critical path (once per task, and again per batch advance).
        const uint32_t maxQSeqlen = faiTilingData->maxQSeqlen;
        const int64_t kvSeqlenAllocated = params.kvSeqlenAllocated;
        const bool d512 = fa950_plan::IsD512(embed_, embedV_) && qBaseTile_ == Q_M_TILE_MAX;
#ifdef __DAV_VEC__
        coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        // The skip producer and consumer must agree, including on D512.
        const bool trackRescale = flashDecodeFlag_ == 0U && faiTilingData->maxKvSeqlen > 4096U;
        // Only freeze the online max when the output epilogue tracks rescale skips.
        const bool useRescaleThreshold = trackRescale && !d512;
        EpilogueOnlineSoftmax epilogueOnlineSoftmax(resource, ubPlan, scaleValue_, softcapValue_, useRescaleThreshold,
                                                    trackRescale);
        EpilogueRescaleO epilogueRescaleO(resource, ubPlan, trackRescale);
        Epilogue::Block::InitOutputs950<ArchTag, ElementO> initOutputs(resource, ubPlan);
#endif

        int64_t strideQ = 0;
        int64_t strideO = 0;
        int64_t strideK = 0;
        int64_t strideV = 0;
        // Per-head element distances. For BSND the head plane is D wide and the
        // token stride is H*D; for BNSD each head plane is S_alloc*D wide and
        // the token stride is D.
        int64_t qHeadStride = 0;
        int64_t oHeadStride = 0;
        int64_t kvHeadStrideK = 0;
        int64_t kvHeadStrideV = 0;
        int64_t kvNumTokens = 0;
#ifdef __DAV_CUBE__
        if constexpr (cacheLayout != CacheLayout::nd) {
            if constexpr (kvFormat == Format::TND && kvcacheType == CacheMode::normalCache) {
                kvNumTokens = gActualKvseqlen.GetValue(batch_);
            } else {
                kvNumTokens = gActualKvseqlen.GetValue(batch_ - 1);
            }
        }
#endif
        // int64_t kvNumTokens = gActualKvseqlen.GetValue(batch_ - 1); // used for TND_NZ

        if constexpr (qFormat == Format::BNSD) {
            strideQ = embed_;
            qHeadStride = static_cast<int64_t>(maxQSeqlen) * embed_;
        } else {
            strideQ = qHeads_ * embed_;
            qHeadStride = embed_;
        }
        // Q/K/V are read with the input layout's strides (BNSD stays zero-copy),
        // but O is always addressed with BSND semantics so the returned tensor is
        // a contiguous (B, S, H, D) block regardless of the input layout. The
        // head plane is D wide and the token stride is H*D in BSND.
        strideO = qHeads_ * embedV_;
        oHeadStride = embedV_;
        kvHeadStrideK = embed_;
        kvHeadStrideV = embedV_;
        if constexpr (cacheLayout == CacheLayout::nd) {
            if constexpr (kvFormat == Format::BNSD) {
                strideK = embed_;
                strideV = embedV_;
                kvHeadStrideK = static_cast<int64_t>(kvSeqlenAllocated) * embed_;
                kvHeadStrideV = static_cast<int64_t>(kvSeqlenAllocated) * embedV_;
            } else {
                strideK = kvHeads_ * embed_;
                strideV = kvHeads_ * embedV_;
            }
        } else {
            strideK = 16;
            strideV = 16;
        }

        if constexpr (kvcacheType == CacheMode::pagedCache && cacheLayout == CacheLayout::nd) {
            strideK = params.storage.keyTokenStride;
            strideV = params.storage.valueTokenStride;
            kvHeadStrideK = params.storage.keyHeadStride;
            kvHeadStrideV = params.storage.valueHeadStride;
        }

        uint32_t groupSize = qHeads_ / kvHeads_;
        // Exact D512 (Dq=Dk=Dv=512): single-slot Q/K/V L1, LO128/GO512 UB plan,
        // positional causal/SWA mask and four-piece PV delivery. Every branch
        // below keys on the tiling fields, which Host and AICPU write jointly.
        int64_t qBOffset = 0;
        int64_t kBOffset = 0;
        int64_t vBOffset = 0;
        int64_t oBOffset = 0;
        int64_t blockBOffset = 0;
        uint32_t preTotalTaskNum = 0;
        uint32_t curBatch = 0;
        uint32_t cachedBatch = 0xFFFFFFFFU;
        // Used lengths drive task counts; physical (region) lengths drive offsets.
        int64_t qSeqlen = GetQSeqLen(curBatch, maxQSeqlen, gActualQseqlen, gSeqUsedQ);
        int64_t kvSeqlen = 0;
        uint32_t curTotalTaskNum = firstBatchTaskNum_;
        uint32_t uniformTasks = static_cast<uint32_t>(faiTilingData->uniformBatchTaskCount);
        uint32_t headGroupBudget = faiTilingData->headGroupBudget;
        // Host and AICPU build the split schedule and the combine list over these
        // base tasks, so the split and unsplit launches must enumerate them with
        // the same call: one base task is one unit the split schedule may cut.
        auto buildTaskShape = [&](uint32_t qLen) __aicore__ -> fa950_task::Shape {
            return fa950_task::DecodeShape(qLen, groupSize, kvHeads_, qBaseTile_, headGroupBudget, faiTilingData->batch,
                                           coreNum, qFormat != Format::TND, faiTilingData->maxKvSeqlen <= kvBaseTile_);
        };
        auto taskShape = buildTaskShape(static_cast<uint32_t>(qSeqlen));
        uint32_t taskBegin = coreIdx;
        uint32_t taskEnd = totalTaskNum_;
        uint32_t taskStep = coreNum;
        int32_t fdBaseTaskStart = -1;
        int32_t fdBaseTaskEnd = -1;
        int32_t fdFirstKvTileStart = -1;
        int32_t fdLastKvTileEnd = -1;
        if (tailSplitFlag_ != 0U) {
            // The head keeps plain round-robin (taskBegin = coreIdx, taskStep =
            // coreNum) over the first headTaskNum base tasks; every core then
            // appends its sliced remainder task before the combine pass.
            taskEnd = headTaskNum_;
        }
        if (flashDecodeFlag_ != 0U) {
            // Split ranges and partial outputs are indexed by the FD base
            // tasks. Empty batches can leave only a few active heads even
            // when the normal forward schedule merges different KV groups.
            uniformTasks = 0U;
            curTotalTaskNum = taskShape.totalTasks;
            taskBegin = 0U;
            taskEnd = 0U;
            taskStep = 1U;
            if (coreIdx < faiTilingData->fdActiveCoreNum) {
                fdBaseTaskStart = faiTilingData->fdDecodeSchedules[coreIdx].baseTaskStart;
                fdBaseTaskEnd = faiTilingData->fdDecodeSchedules[coreIdx].baseTaskEnd;
                fdFirstKvTileStart = faiTilingData->fdDecodeSchedules[coreIdx].firstKvTileStart;
                fdLastKvTileEnd = faiTilingData->fdDecodeSchedules[coreIdx].lastKvTileEnd;
                taskBegin = static_cast<uint32_t>(fdBaseTaskStart);
                taskEnd = static_cast<uint32_t>(fdBaseTaskEnd);
            }
        } else if (IsDN && (qFormat == Format::BSND || qFormat == Format::TND) &&
                   kvcacheType == CacheMode::normalCache && taskOrderMode_ == fa950_task::TASK_ORDER_CONTIGUOUS &&
                   uniformTasks != 0U && tailSplitFlag_ == 0U) {
            // Equal per-core ranges over the uniform task list; batch lookup resolves each range's first (batch, task).
            taskBegin = static_cast<uint64_t>(totalTaskNum_) * coreIdx / coreNum;
            taskEnd = static_cast<uint64_t>(totalTaskNum_) * (coreIdx + 1U) / coreNum;
            taskStep = 1U;
        } else if (coreIdx < faiTilingData->coreStartNum) {
            const __gm__ CoreStartInfo& cs = faiTilingData->coreStarts[coreIdx];
            curBatch = cs.startBatch;
            preTotalTaskNum = cs.preTotalTaskNum;
            qSeqlen = static_cast<int64_t>(cs.qSeqlen);
            taskShape = fa950_task::DecodeShape(static_cast<uint32_t>(qSeqlen), groupSize, kvHeads_, qBaseTile_,
                                                headGroupBudget, faiTilingData->batch, coreNum, qFormat != Format::TND,
                                                faiTilingData->maxKvSeqlen <= kvBaseTile_);
            curTotalTaskNum = preTotalTaskNum + taskShape.totalTasks;
            const uint32_t offsetMask = runtimeTilingData->coreStartOffsetMask;
            int64_t qStart;
            if constexpr (qFormat == Format::TND) {
                qStart = (offsetMask & CORE_START_Q_OFFSET_VALID) != 0U ? static_cast<int64_t>(cs.qTokenOffset)
                                                                        : gActualQseqlen.GetValue(curBatch);
            } else {
                qStart = static_cast<int64_t>(curBatch) * maxQSeqlen;
            }
            if constexpr (qFormat == Format::BNSD) {
                qBOffset = static_cast<int64_t>(curBatch) * qHeads_ * qHeadStride;
            } else {
                qBOffset = qStart * strideQ;
            }
            oBOffset = qStart * strideO;
            if constexpr (kvcacheType == CacheMode::normalCache) {
                if constexpr (kvFormat == Format::BNSD) {
                    kBOffset = static_cast<int64_t>(curBatch) * kvHeads_ * kvHeadStrideK;
                    vBOffset = static_cast<int64_t>(curBatch) * kvHeads_ * kvHeadStrideV;
                } else {
                    int64_t kStart;
                    if constexpr (kvFormat == Format::TND) {
                        kStart = (offsetMask & CORE_START_K_OFFSET_VALID) != 0U ? static_cast<int64_t>(cs.kTokenOffset)
                                                                                : gActualKvseqlen.GetValue(curBatch);
                    } else {
                        kStart = static_cast<int64_t>(curBatch) * kvSeqlenAllocated;
                    }
                    kBOffset = kStart * strideK;
                    vBOffset = kStart * strideV;
                }
            }
            blockBOffset = static_cast<int64_t>(curBatch) * maxNumBlocksPerBatch_;
            kvSeqlen =
                hasSeqUsedKv ? GetKvSeqLen(curBatch, gActualKvseqlen, gSeqUsedKv) : static_cast<int64_t>(cs.kvSeqlen);
            cachedBatch = curBatch;
        } else {
            qSeqlen = GetQSeqLen(curBatch, maxQSeqlen, gActualQseqlen, gSeqUsedQ);
            taskShape = buildTaskShape(static_cast<uint32_t>(qSeqlen));
        }
        // Cross-task pipelining state
        uint32_t tileIssued = 0U;
        uint32_t pvIssued = 0U;
        uint32_t taskSeq = 0U;
        PvTaskDesc pvTasks[PV_DESC_SLOTS];
        PvTileDesc pvTiles[PV_DESC_SLOTS];
        // L0 A/B stage counters in exact issue order
        uint64_t l0AStagesIssued = 0U;
        uint64_t l0BStagesIssued = 0U;
        fa950_task::Task task{};
        uint32_t headOffset = 0U;
        // Tail-only schedule: each core runs exactly one extra sliced task after
        // finishing its round-robin head.
        bool tailLaunched = false;
        for (uint32_t taskIdx = taskBegin; taskIdx < taskEnd;) {
            if (headOffset == 0U) {
                while (taskIdx >= curTotalTaskNum) {
                    if (uniformTasks != 0U) {
                        curBatch = taskIdx / uniformTasks;
                        preTotalTaskNum = curBatch * uniformTasks;
                    } else {
                        ++curBatch;
                        preTotalTaskNum = curTotalTaskNum;
                    }
                    const int64_t nextQ = GetQSeqLen(curBatch, maxQSeqlen, gActualQseqlen, gSeqUsedQ);
                    if (nextQ != qSeqlen) {
                        qSeqlen = nextQ;
                        taskShape = buildTaskShape(static_cast<uint32_t>(qSeqlen));
                    }
                    curTotalTaskNum = preTotalTaskNum + taskShape.totalTasks;
                }
                if (curBatch != cachedBatch) {
                    // Storage offsets follow the packed prefix or the allocated batch stride.
                    // Used lengths determine the attention region, including in paged caches.
                    int64_t qStart;
                    if constexpr (qFormat == Format::TND) {
                        qStart = gActualQseqlen.GetValue(curBatch);
                    } else {
                        qStart = static_cast<int64_t>(curBatch) * maxQSeqlen;
                    }
                    if constexpr (qFormat == Format::BNSD) {
                        qBOffset = static_cast<int64_t>(curBatch) * qHeads_ * qHeadStride;
                    } else {
                        qBOffset = qStart * strideQ;
                    }
                    oBOffset = qStart * strideO;
                    if constexpr (kvcacheType == CacheMode::normalCache) {
                        if constexpr (kvFormat == Format::BNSD) {
                            kBOffset = static_cast<int64_t>(curBatch) * kvHeads_ * kvHeadStrideK;
                            vBOffset = static_cast<int64_t>(curBatch) * kvHeads_ * kvHeadStrideV;
                        } else {
                            int64_t kStart;
                            if constexpr (kvFormat == Format::TND) {
                                kStart = gActualKvseqlen.GetValue(curBatch);
                            } else {
                                kStart = static_cast<int64_t>(curBatch) * kvSeqlenAllocated;
                            }
                            kBOffset = kStart * strideK;
                            vBOffset = kStart * strideV;
                        }
                    }
                    blockBOffset = static_cast<int64_t>(curBatch) * maxNumBlocksPerBatch_;
                    kvSeqlen = GetKvSeqLen(curBatch, gActualKvseqlen, gSeqUsedKv);
                    cachedBatch = curBatch;
                }
                const uint32_t orderMode = taskOrderMode_;
                task = fa950_task::Decode(taskShape, taskIdx - preTotalTaskNum, groupSize, kvHeads_, orderMode, coreNum,
                                          curBatch);
            }
            const uint32_t qSTileIdx = task.qTileIndex;
            const uint32_t qNStartIdx = task.firstHead + headOffset;
            const uint32_t kvHeadIdx = qNStartIdx / groupSize;

            int64_t gmOffsetQ = 0;
            int64_t gmOffsetK = 0;
            int64_t gmOffsetV = 0;
            int64_t gmOffsetO = 0;
            int64_t qSOffset = qSTileIdx * qBaseTile_;
            const uint32_t qSBlockSize = AscendC::Std::min(qBaseTile_, static_cast<uint32_t>(qSeqlen - qSOffset));
            const uint32_t headsRemaining = task.heads - headOffset;
            // DN fuseTask: merge several whole KV-head groups into one pipeline
            // unit to fill the 32-row FixPipe width. Paged caches keep the legacy
            // single-KV-head unit because fused segments need dense per-head strides.
            uint32_t qNBlockSize = task.heads;
            uint32_t dnSegHeads = 0U;
            if constexpr (IsDN) {
                if constexpr (kvcacheType == CacheMode::normalCache) {
                    dnSegHeads = AscendC::Std::min(headsRemaining, groupSize);
                    const uint32_t rowBudget = 64U / AscendC::Std::max(1U, qSBlockSize);
                    const uint32_t segCap = AscendC::Std::max(1U, rowBudget / dnSegHeads);
                    const uint32_t segWant = AscendC::Std::max(1U, (32U + dnSegHeads - 1U) / dnSegHeads);
                    constexpr bool kDnFuseOn = true;
                    const uint32_t segs = kDnFuseOn ? AscendC::Std::min(segCap, segWant) : 1U;
                    // Never cut a KV-head group in half: leave a sub-group tail to
                    // the next pipeline unit (which then runs one segment).
                    const uint32_t wholeGroups = headsRemaining / dnSegHeads;
                    const uint32_t usableGroups = AscendC::Std::min(segs, wholeGroups);
                    qNBlockSize = usableGroups * dnSegHeads;
                } else {
                    qNBlockSize = AscendC::Std::min(headsRemaining, groupSize);
                }
            }
            const bool lastUnit = headOffset + qNBlockSize == task.heads;
            // Tasks owning several KV heads run one serial segment per KV head.
            // All segments share the single Q tile loaded for the task; only the
            // P rows and the O/LSE rows differ, so the epilogue still runs once
            // per KV tile over every merged row.
            uint32_t segmentCount = 1U;
            uint32_t segmentHeads = qNBlockSize;
            if constexpr (IsDN) {
                if (dnSegHeads != 0U && qNBlockSize > dnSegHeads) {
                    segmentCount = qNBlockSize / dnSegHeads;
                    segmentHeads = dnSegHeads;
                }
            } else {
                if (qNBlockSize > groupSize) {
                    segmentCount = qNBlockSize / groupSize;
                    segmentHeads = qNBlockSize / segmentCount;
                }
            }
            const uint32_t segmentRows = qSBlockSize * segmentHeads;
            uint32_t rowNum = qSBlockSize * qNBlockSize;
#ifdef __DAV_CUBE__
            gmOffsetQ = qBOffset + qSOffset * strideQ + qNStartIdx * qHeadStride;
            // Issue Q GM->L1 MTE2 as early as possible so its HBM latency overlaps
            // with K/V offset setup, causal/SWA window bounds, and PvTaskDesc setup.
            uint32_t qShapeCol = strideQ;
            auto gmQLayoutTla = tla::MakeLayout<ElementQ, LayoutQ>(qBaseTile_, qShapeCol);
            auto gmQLayoutTlaDN = tla::MakeLayout<ElementQ, LayoutQ>(qShapeCol, qBaseTile_);
            auto gmQTensorTla = tla::MakeTensor(gQ[gmOffsetQ], gmQLayoutTla, Arch::PositionGM{});
            auto gmQTensorTlaDN = tla::MakeTensor(gQ[gmOffsetQ], gmQLayoutTlaDN, Arch::PositionGM{});
            const Gemm::Block::QueryL1Slot qSlot{taskSeq & (qL1BufNum_ - 1U)};
            GemmCoord actualBlockShapeQ{rowNum, embed_, 0};
            if constexpr (IsDN) {
                blockMmadQK.loadQGM(gmQTensorTlaDN, actualBlockShapeQ, qSBlockSize, qNBlockSize, qHeadStride, qSlot);
            } else if (segmentCount == 1U) {
                blockMmadQK.template loadQGM<false>(gmQTensorTla, actualBlockShapeQ, qSBlockSize, qNBlockSize,
                                                    qHeadStride, qSlot);
            } else {
                // One Q tile per KV head, each segment owning a 16-row padded
                // L1 slice. The whole task's Q is issued here, once per task.
                for (uint32_t seg = 0U; seg < segmentCount; ++seg) {
                    auto gmSegmentQ = tla::MakeTensor(gQ[gmOffsetQ + seg * segmentHeads * qHeadStride], gmQLayoutTla,
                                                      Arch::PositionGM{});
                    GemmCoord segmentShape{segmentRows, embed_, 0};
                    blockMmadQK.template loadQGM<true>(gmSegmentQ, segmentShape, qSBlockSize, segmentHeads, qHeadStride,
                                                       qSlot, seg * RoundUp(segmentRows, 16U) * RoundUp(embed_, 16U),
                                                       seg == 0U, seg + 1U == segmentCount);
                }
            }
#endif
#ifdef __DAV_VEC__
            gmOffsetO = oBOffset + qSOffset * strideO + qNStartIdx * oHeadStride;
            uint32_t lseHeadStride = maxQSeqlen;
            uint64_t lseOffset = static_cast<uint64_t>(qBOffset / strideQ) * qHeads_ +
                                 static_cast<uint64_t>(qNStartIdx) * lseHeadStride + qSOffset;
            if constexpr (qFormat == Format::BNSD) {
                // LSE is packed as (B, H, maxQSeqlen); the batch index cannot be
                // recovered from qBOffset/strideQ in BNSD, so use curBatch.
                lseHeadStride = maxQSeqlen;
                lseOffset = static_cast<uint64_t>(curBatch) * qHeads_ * lseHeadStride +
                            static_cast<uint64_t>(qNStartIdx) * lseHeadStride + qSOffset;
            } else if constexpr (qFormat == Format::TND) {
                // LSE is [H, total packed Q tokens]. Use the last cu_seqlens_q
                // entry on device, just like the packed Q/O offsets above. The
                // launch storage hint is not reliable for this LSE stride, and
                // the value is launch-invariant, so it was read once in Init.
                lseHeadStride = lseHeadStrideTnd_;
                lseOffset = static_cast<uint64_t>(qNStartIdx) * lseHeadStride +
                            static_cast<uint64_t>(qBOffset / strideQ + qSOffset);
            }
#endif
            int64_t kvSOffset = 0;
            int64_t kHeadStrideL1 = 0;
            int64_t vHeadStrideL1 = 0;
            if constexpr (kvcacheType == CacheMode::pagedCache && kvcacheShape == PageShape::BnNBsD) {
                strideK = embed_;
                strideV = embedV_;
                gmOffsetK = static_cast<uint64_t>(kvHeadIdx) * embed_ * blockSize_;
                gmOffsetV = static_cast<uint64_t>(kvHeadIdx) * embedV_ * blockSize_;
                kHeadStrideL1 = static_cast<int64_t>(embed_) * blockSize_;
                vHeadStrideL1 = static_cast<int64_t>(embedV_) * blockSize_;
            } else if (cacheLayout == CacheLayout::nd) {
                gmOffsetK = kBOffset + static_cast<uint64_t>(kvHeadIdx) * kvHeadStrideK;
                gmOffsetV = vBOffset + static_cast<uint64_t>(kvHeadIdx) * kvHeadStrideV;
                kHeadStrideL1 = kvHeadStrideK;
                vHeadStrideL1 = kvHeadStrideV;
            } else {
                gmOffsetK = kBOffset + static_cast<uint64_t>(kvHeadIdx * embed_) * kvNumTokens;
                gmOffsetV = vBOffset + static_cast<uint64_t>(kvHeadIdx * embedV_) * kvNumTokens;
                kHeadStrideL1 = static_cast<int64_t>(embed_) * kvNumTokens;
                vHeadStrideL1 = static_cast<int64_t>(embedV_) * kvNumTokens;
            }
            const int64_t vHeadStride = vHeadStrideL1;
#ifdef __DAV_VEC__
            // Always published (0 == no segmentation): the epilogue object is
            // reused across tasks, so a stale count would corrupt later tasks.
            epilogueOnlineSoftmax.SetSegmentRows(segmentCount > 1U ? segmentRows : 0U);
#endif
            uint32_t rowNumRound = 0;
            if constexpr (IsDN) {
                rowNumRound = RoundUp(rowNum, 32U);
            } else {
                rowNumRound = RoundUp(rowNum, 16U);
            }
            uint32_t qkRowNumRound = rowNumRound;
            uint32_t kvSTileSizeAct = kvBaseTile_;

            uint32_t kvStart = 0;
            uint32_t noSkipKvS = static_cast<uint32_t>(kvSeqlen);
            uint32_t kvSLoopNum = 0;
            int64_t windowSizeLeftStartLen = 0;
            int64_t windowSizeLeftEndLen = 0;
            int64_t windowSizeRightStartLen = 0;
            int64_t windowSizeRightEndLen = 0;
            bool notPreMask = true;
            bool notNextMask = true;
            int32_t delStartRow = 0;
            int32_t delEndRow = static_cast<int32_t>(qSeqlen);
            const int32_t qSTileStart = static_cast<int32_t>(qSTileIdx * qBaseTile_);
            if constexpr (maskCategory == MaskCategory::MASK_CAUSAL) {
                int64_t causalKvEnd;
                if (d512) {
                    // Bottom-right aligned center of the tile's last row; use
                    // the actual tile rows so tail tiles do not over-extend.
                    causalKvEnd = static_cast<int64_t>(qSTileIdx) * qBaseTile_ + qSBlockSize + kvSeqlen - qSeqlen;
                } else {
                    causalKvEnd = static_cast<int64_t>(qSTileIdx + 1U) * qBaseTile_ + kvSeqlen - qSeqlen;
                }
                if (causalKvEnd < 0) {
                    causalKvEnd = 0;
                }
                noSkipKvS = AscendC::Std::min((uint32_t)kvSeqlen, (uint32_t)causalKvEnd);
                kvSLoopNum = static_cast<uint32_t>(CeilDiv(noSkipKvS, static_cast<int64_t>(kvBaseTile_)));
            } else if constexpr (maskCategory == MaskCategory::MASK_SWA) {
                // Use the actual ragged lengths and signed bounds before clipping.
                // Negative windows are unlimited; Q and K have different bounds.
                const int64_t qLength = static_cast<int64_t>(qSeqlen);
                const int64_t kvLength = static_cast<int64_t>(kvSeqlen);
                const int64_t seqDiff = kvLength - qLength;
                const int64_t qBlockBase = static_cast<int64_t>(qSTileIdx) * qBaseTile_;
                notPreMask = windowSizeLeft_ < 0 || windowSizeLeft_ >= kvLength - 1;
                notNextMask = windowSizeRight_ < 0 || windowSizeRight_ >= qLength - 1;
                if (!notPreMask) {
                    const int64_t leftOrigin = seqDiff - windowSizeLeft_;
                    windowSizeLeftStartLen = qBlockBase + leftOrigin;
                    windowSizeLeftEndLen = windowSizeLeftStartLen + qSBlockSize;
                    const int64_t firstKey =
                        AscendC::Std::min(kvLength, AscendC::Std::max(int64_t{0}, windowSizeLeftStartLen));
                    kvStart = static_cast<uint32_t>(firstKey) / kvBaseTile_;
                    if (windowSizeLeftEndLen > kvLength) {
                        delStartRow = static_cast<int32_t>(
                            AscendC::Std::min(qLength, AscendC::Std::max(int64_t{0}, kvLength - leftOrigin)));
                    }
                }
                if (!notNextMask) {
                    const int64_t rightOrigin = seqDiff + windowSizeRight_;
                    windowSizeRightStartLen = qBlockBase + rightOrigin;
                    // Exclusive upper bound for the last Q row in this tile.
                    windowSizeRightEndLen = windowSizeRightStartLen + qSBlockSize;
                    const int64_t endKey =
                        AscendC::Std::min(kvLength, AscendC::Std::max(int64_t{0}, windowSizeRightEndLen));
                    noSkipKvS = static_cast<uint32_t>(endKey);
                    if (windowSizeRightStartLen < 0) {
                        delEndRow = static_cast<int32_t>(
                            AscendC::Std::min(qLength, AscendC::Std::max(int64_t{0}, -rightOrigin)));
                    }
                }
                kvSLoopNum = static_cast<uint32_t>(CeilDiv(noSkipKvS, static_cast<int64_t>(kvBaseTile_)));
            } else {
                kvSLoopNum = static_cast<uint32_t>(CeilDiv(noSkipKvS, static_cast<int64_t>(kvBaseTile_)));
            }

            uint32_t fullyMaskedRowsPerHead = 0;
            if constexpr (maskCategory == MaskCategory::MASK_CAUSAL) {
                fullyMaskedRowsPerHead = noSkipKvS < qSBlockSize ? qSBlockSize - noSkipKvS : 0;
            }

            bool emptySpan = (kvSLoopNum == 0);
            if constexpr (maskCategory == MaskCategory::MASK_SWA) {
                emptySpan = emptySpan || (kvStart >= kvSLoopNum);
            }
            // An empty span still has to retire the PV/rescale work left pending by
            // earlier tasks: initOutputs reuses the same epilogue UB, L1 P and O-tmp
            // stages. Such a task runs only the drain iterations of the loop below
            // and initializes its O/LSE afterwards.
            uint32_t kvSplitStart = 0U;
            uint32_t kvSplitEnd = 0U;
            bool writePartial = false;
            uint32_t partialId = 0U;
            if (!emptySpan) {
                kvSplitStart = kvStart;
                kvSplitEnd = kvSLoopNum;
                if (flashDecodeFlag_ != 0U || fdBaseTaskStart >= 0) {
                    if (taskIdx == static_cast<uint32_t>(fdBaseTaskStart)) {
                        kvSplitStart = static_cast<uint32_t>(fdFirstKvTileStart);
                    }
                    if (taskIdx + 1U == static_cast<uint32_t>(fdBaseTaskEnd)) {
                        kvSplitEnd = static_cast<uint32_t>(fdLastKvTileEnd);
                    }
                    kvSplitEnd = AscendC::Std::min(kvSplitEnd, kvSLoopNum);
                    kvSplitStart = AscendC::Std::min(kvSplitStart, kvSplitEnd);
                    for (uint32_t combineIdx = 0; combineIdx < fdCombineTaskNum_; ++combineIdx) {
                        const __gm__ FdCombineSchedule& combineSched = faiTilingData->fdCombineSchedules[combineIdx];
                        if (combineSched.baseTask == static_cast<int32_t>(taskIdx)) {
                            writePartial = true;
                            partialId = static_cast<uint32_t>(combineSched.partialStart +
                                                              static_cast<int32_t>(coreIdx) - combineSched.firstCore);
                            break;
                        }
                    }
                }
            }
            const uint32_t kvSLoopCount = kvSplitEnd - kvSplitStart;
#ifdef __DAV_CUBE__
            if (kvSLoopCount == 0U) {
                // Q load was hoisted before kvSLoopCount; release its slot free event
                // so subsequent tasks or ReleaseSyncFlags never stall.
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(qSlot.FreeEvent());
            }
            uint32_t kShapeCol = strideK;
            uint32_t vShapeCol = strideV;
            uint32_t kShapeRow = 0;
            if constexpr (kvcacheType == CacheMode::pagedCache) {
                kShapeRow = numBlocks_ * blockSize_;
            } else {
                kShapeRow = kvSeqlen;
            }
            auto gmKLayoutTla = tla::MakeLayout<ElementK, LayoutK>(kShapeCol, kShapeRow);
            auto gmKLayoutTlaDN = tla::MakeLayout<ElementK, LayoutK>(kShapeRow, kShapeCol);
            auto gmKTensorTla = tla::MakeTensor(gK[gmOffsetK], gmKLayoutTla, Arch::PositionGM{});
            auto gmKTensorTlaDN = tla::MakeTensor(gK[gmOffsetK], gmKLayoutTlaDN, Arch::PositionGM{});
#endif
            const uint32_t taskStatsSlot = taskSeq % fa950_stats::STATS_TASK_STAGES;
            const uint32_t taskDescSlot = taskSeq % PV_DESC_SLOTS;
            if (kvSLoopCount != 0U) {
                PvTaskDesc& pvTask = pvTasks[taskDescSlot];
#ifdef __DAV_CUBE__
                pvTask.gmOffsetV = static_cast<uint64_t>(gmOffsetV);
                pvTask.blockBOffset = static_cast<uint64_t>(blockBOffset);
                pvTask.kShapeRow = kShapeRow;
                pvTask.vShapeCol = vShapeCol;
                pvTask.kvNumTokens = kvNumTokens;
                pvTask.rowNum = rowNum;
                pvTask.rowNumRound = rowNumRound;
                pvTask.segmentRows = segmentRows;
                pvTask.segmentCount = segmentCount;
                pvTask.vHeadStride = vHeadStride;
#endif
#ifdef __DAV_VEC__
                pvTask.gmOffsetO = static_cast<uint64_t>(gmOffsetO);
                pvTask.lseOffset = lseOffset;
                pvTask.strideO = static_cast<uint32_t>(strideO);
                pvTask.oHeadStride = static_cast<uint32_t>(oHeadStride);
                pvTask.lseHeadStride = lseHeadStride;
                pvTask.rowNum = rowNum;
                pvTask.kvSLoopCount = kvSLoopCount;
                pvTask.qSBlockSize = qSBlockSize;
                pvTask.qNBlockSize = qNBlockSize;
                pvTask.statsSlot = taskStatsSlot;
                pvTask.fullyMaskedRowsPerHead = fullyMaskedRowsPerHead;
                pvTask.partialId = partialId;
                pvTask.delStartRow = delStartRow;
                pvTask.delEndRow = delEndRow;
                pvTask.qSeqlen = static_cast<uint32_t>(qSeqlen);
                pvTask.qSTileStart = static_cast<uint32_t>(qSTileStart);
                pvTask.writePartial = writePartial;
#endif
            }
            // Only the last task flushes the delayed PV queue
            const bool lastTaskOnCore = lastUnit && taskIdx + taskStep >= taskEnd;
            const bool flushPvQueue = lastTaskOnCore || emptySpan;
            const uint32_t kvLoopEnd = kvSLoopCount + (flushPvQueue ? PV_DESC_SLOTS : 0U);
            for (uint32_t kvSTileRelIdx = 0; kvSTileRelIdx < kvLoopEnd; ++kvSTileRelIdx) {
                const bool inDrain = (kvSTileRelIdx >= kvSLoopCount);
                const uint32_t pipelineTileSeq = tileIssued;
                if (!inDrain) {
                    const uint32_t kvSTileIdx = kvSplitStart + kvSTileRelIdx;
                    if (kvSTileIdx == kvSLoopNum - 1) {
                        kvSTileSizeAct = noSkipKvS - kvSTileIdx * kvBaseTile_;
                    } else {
                        kvSTileSizeAct = kvBaseTile_;
                    }
                    GemmCoord actualBlockShapeQK{rowNum, kvSTileSizeAct, embed_};
                    uint32_t ubSBufId = pipelineTileSeq % UB_S_OTMP_BUF_STAGES;
                    int64_t stride = 64;
                    auto ubSLayoutTla =
                        tla::MakeLayout<ElementS, LayoutS>(qkRowNumRound, RoundUp(kvSTileSizeAct, ubSRoundTile));
                    auto ubSLayoutTlaDN = tla::MakeLayout<ElementS, LayoutS>(RoundUp(kvSTileSizeAct, 16), 64);
                    auto ubSCur =
                        resource.ubBuf.template GetBufferByByte<ElementS>(ubPlan.s + ubPlan.sBytes * ubSBufId);
                    auto ubSTensorTla = tla::MakeTensor(ubSCur, ubSLayoutTla, Arch::PositionUB{});
                    auto ubSTensorTlaDN = tla::MakeTensor(ubSCur, ubSLayoutTlaDN, Arch::PositionUB{});
                    uint32_t qkReadyFlagId = ubSBufId;
                    Arch::CrossCoreFlag qkReadyFlag(qkReadyFlagId);
                    // Snapshot only per-tile fields; per-task constants live in pvTasks[taskDescSlot].
                    PvTileDesc& pvTile = pvTiles[tileIssued % PV_DESC_SLOTS];
                    pvTile.kvSTileSizeAct = kvSTileSizeAct;
#ifdef __DAV_CUBE__
                    pvTile.kvSTileIdx = kvSTileIdx;
#endif
#ifdef __DAV_VEC__
                    pvTile.relIdx = kvSTileRelIdx;
#endif
                    pvTile.taskSlot = taskDescSlot;
#ifdef __DAV_CUBE__
                    uint64_t prefixSumL0AStages = l0AStagesIssued;
                    uint64_t prefixSumL0BStages = l0BStagesIssued;
                    if constexpr (IsDN && kvcacheType == CacheMode::normalCache) {
                        if (segmentCount > 1U) {
                            blockMmadQK.template operator()<true>(
                                gmKTensorTlaDN, ubSTensorTlaDN, gBlockTable[blockBOffset], actualBlockShapeQK,
                                blockSize_, kvSTileIdx, pipelineTileSeq, 0, kvHeads_, kvNumTokens, kvBaseTile_, 0, 0, 0,
                                qSBlockSize, segmentHeads, qkReadyFlag, prefixSumL0AStages, prefixSumL0BStages, qSlot,
                                segmentCount, segmentRows, kHeadStrideL1, qkL0ATotalStages_, qkL0BTotalStages_);
                        } else {
                            blockMmadQK(gmKTensorTlaDN, ubSTensorTlaDN, gBlockTable[blockBOffset], actualBlockShapeQK,
                                        blockSize_, kvSTileIdx, pipelineTileSeq, 0, kvHeads_, kvNumTokens, kvBaseTile_,
                                        0, 0, 0, qSBlockSize, qNBlockSize, qkReadyFlag, prefixSumL0AStages,
                                        prefixSumL0BStages, qSlot);
                        }
                    } else if constexpr (IsDN) {
                        blockMmadQK(gmKTensorTlaDN, ubSTensorTlaDN, gBlockTable[blockBOffset], actualBlockShapeQK,
                                    blockSize_, kvSTileIdx, pipelineTileSeq, 0, kvHeads_, kvNumTokens, kvBaseTile_, 0,
                                    0, 0, qSBlockSize, qNBlockSize, qkReadyFlag, prefixSumL0AStages, prefixSumL0BStages,
                                    qSlot);
                    } else if (segmentCount == 1U) {
                        blockMmadQK.template operator()<false>(
                            gmKTensorTla, ubSTensorTla, gBlockTable[blockBOffset], actualBlockShapeQK, blockSize_,
                            kvSTileIdx, pipelineTileSeq, 0, kvHeads_, kvNumTokens, kvBaseTile_, 0, 0, 0, qSBlockSize,
                            qNBlockSize, qkReadyFlag, prefixSumL0AStages, prefixSumL0BStages, qSlot);
                    } else {
                        for (uint32_t seg = 0U; seg < segmentCount; ++seg) {
                            GemmCoord segmentShape{segmentRows, kvSTileSizeAct, embed_};
                            auto gmSegmentK =
                                tla::MakeTensor(gK[gmOffsetK + seg * kHeadStrideL1], gmKLayoutTla, Arch::PositionGM{});
                            blockMmadQK.template operator()<true>(
                                gmSegmentK, ubSTensorTla, gBlockTable[blockBOffset], segmentShape, blockSize_,
                                kvSTileIdx, pipelineTileSeq, 0, kvHeads_, kvNumTokens, kvBaseTile_, 0, 0, 0,
                                qSBlockSize, segmentHeads, qkReadyFlag, prefixSumL0AStages + seg * qkL0ATotalStages_,
                                prefixSumL0BStages + seg * qkL0BTotalStages_, qSlot,
                                seg * RoundUp(segmentRows, 16U) * RoundUp(embed_, 16U), seg * segmentRows, rowNum,
                                seg == 0U, seg + 1U == segmentCount);
                        }
                    }
                    if (kvSTileRelIdx == kvSLoopCount - 1U) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(qSlot.FreeEvent());
                    }
                    l0AStagesIssued += qkL0ATotalStages_ * segmentCount;
                    l0BStagesIssued += qkL0BTotalStages_ * segmentCount;
#endif
                    uint32_t l1PBufId = pipelineTileSeq % pL1BufNum_;
                    uint32_t softmaxReadyFlagId = l1PBufId + UB_S_OTMP_BUF_STAGES;
                    Arch::CrossCoreFlag softmaxReadyFlag(softmaxReadyFlagId);
                    auto l1PLayoutTla = tla::MakeLayout<ElementP, Catlass::layout::zN>(rowNum, kvSTileSizeAct);
                    auto l1PTensorTla =
                        tla::MakeTensor(resource.l1Buf.template GetBufferByByte<ElementP>(l1Plan.off[2][l1PBufId]),
                                        l1PLayoutTla, Arch::PositionL1{});
#ifdef __DAV_VEC__
                    // The previous task's final lse rescale may still read the
                    // other slot; give this task its own row statistics.
                    epilogueOnlineSoftmax.SetStatsSlot(taskStatsSlot);
                    if constexpr (maskCategory == MaskCategory::MASK_CAUSAL) {
                        // Bottom-right aligned position of the tile's first Q row.
                        const int32_t qTileCenterStart = static_cast<int32_t>(qSTileStart + kvSeqlen - qSeqlen);
                        const uint32_t kvSStartIdx = kvSTileIdx * kvBaseTile_;
                        const uint32_t kvSEndIdx = kvSStartIdx + kvSTileSizeAct;
                        if (qTileCenterStart < static_cast<int32_t>(kvSEndIdx - 1)) {
                            if constexpr (IsDN) {
                                epilogueOnlineSoftmax.RunCausalDn(l1PTensorTla, actualBlockShapeQK,
                                                                  (kvSTileRelIdx == 0), ubSBufId, l1PBufId, qkReadyFlag,
                                                                  softmaxReadyFlag, qSBlockSize, qNBlockSize,
                                                                  qTileCenterStart, kvSStartIdx);
                            } else if (d512) {
                                epilogueOnlineSoftmax.template RunPositionalD512<false>(
                                    l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId, l1PBufId,
                                    qkReadyFlag, softmaxReadyFlag, qTileCenterStart, kvSStartIdx, qSBlockSize,
                                    qNBlockSize);
                            } else {
                                epilogueOnlineSoftmax.template operator()<false>(
                                    l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId, l1PBufId,
                                    qkReadyFlag, softmaxReadyFlag, qTileCenterStart, kvSStartIdx, qSBlockSize,
                                    qNBlockSize);
                            }

                        } else {
                            if constexpr (IsDN) {
                                epilogueOnlineSoftmax.RunNonCausalDn(
                                    l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId, l1PBufId,
                                    qkReadyFlag, softmaxReadyFlag, qSBlockSize, qNBlockSize);
                            } else {
                                epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId,
                                                      l1PBufId, qkReadyFlag, softmaxReadyFlag, qSBlockSize,
                                                      qNBlockSize);
                            }
                        }
                    } else if constexpr (maskCategory == MaskCategory::MASK_SWA) {
                        int64_t kvSStartIdxI = static_cast<int64_t>(kvSTileIdx) * kvBaseTile_;
                        int64_t kvSEndIdxI = kvSStartIdxI + kvSTileSizeAct;
                        bool needsLeftMask =
                            notPreMask
                                ? false
                                : (windowSizeLeftStartLen >= kvSStartIdxI && windowSizeLeftStartLen < kvSEndIdxI) ||
                                      (windowSizeLeftEndLen > kvSStartIdxI && windowSizeLeftEndLen <= kvSEndIdxI) ||
                                      (windowSizeLeftStartLen <= kvSStartIdxI && windowSizeLeftEndLen >= kvSEndIdxI);
                        bool needsRightMask =
                            notNextMask
                                ? false
                                : (windowSizeRightStartLen >= kvSStartIdxI && windowSizeRightStartLen < kvSEndIdxI) ||
                                      (windowSizeRightEndLen > kvSStartIdxI && windowSizeRightEndLen <= kvSEndIdxI) ||
                                      (windowSizeRightStartLen <= kvSStartIdxI && windowSizeRightEndLen >= kvSEndIdxI);
                        if (needsLeftMask || needsRightMask) {
                            // Clamp unlimited windows to the actual KV and Q lengths.
                            const int32_t left = static_cast<int32_t>(
                                windowSizeLeft_ < 0
                                    ? kvSeqlen - 1
                                    : AscendC::Std::min(windowSizeLeft_, static_cast<int64_t>(kvSeqlen - 1)));
                            const int32_t right = static_cast<int32_t>(
                                windowSizeRight_ < 0
                                    ? qSeqlen - 1
                                    : AscendC::Std::min(windowSizeRight_, static_cast<int64_t>(qSeqlen - 1)));
                            if (d512) {
                                epilogueOnlineSoftmax.template RunPositionalD512<true>(
                                    l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId, l1PBufId,
                                    qkReadyFlag, softmaxReadyFlag,
                                    static_cast<int32_t>(qSTileStart + kvSeqlen - qSeqlen),
                                    static_cast<uint32_t>(kvSStartIdxI), qSBlockSize, qNBlockSize,
                                    static_cast<int32_t>(left), static_cast<int32_t>(right));
                            } else {
                                epilogueOnlineSoftmax.template operator()<true>(
                                    l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId, l1PBufId,
                                    qkReadyFlag, softmaxReadyFlag,
                                    static_cast<int32_t>(qSTileStart + kvSeqlen - qSeqlen),
                                    static_cast<uint32_t>(kvSStartIdxI), qSBlockSize, qNBlockSize, left, right);
                            }

                        } else {
                            epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId,
                                                  l1PBufId, qkReadyFlag, softmaxReadyFlag, qSBlockSize, qNBlockSize);
                        }
                    } else {
                        if constexpr (IsDN) {
                            epilogueOnlineSoftmax.RunNonCausalDn(l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0),
                                                                 ubSBufId, l1PBufId, qkReadyFlag, softmaxReadyFlag,
                                                                 qSBlockSize, qNBlockSize);
                        } else {
                            epilogueOnlineSoftmax(l1PTensorTla, actualBlockShapeQK, (kvSTileRelIdx == 0), ubSBufId,
                                                  l1PBufId, qkReadyFlag, softmaxReadyFlag, qSBlockSize, qNBlockSize);
                        }
                    }
#endif
                    ++tileIssued;
                }
                if (pvIssued < tileIssued && (inDrain || pvIssued + PRE_LAUNCH < tileIssued)) {
                    // Tile issued PRE_LAUNCH tiles ago (possibly by an earlier task).
                    const PvTileDesc& pvTile = pvTiles[pvIssued % PV_DESC_SLOTS];
                    const PvTaskDesc& pvTask = pvTasks[pvTile.taskSlot];
                    const uint32_t pipelineTileSeqNow = pvIssued;
                    GemmCoord actualBlockShapePV{pvTask.rowNum, embedV_, pvTile.kvSTileSizeAct};
                    uint32_t ubOTmpBufId = pipelineTileSeqNow % otmpStages_;
                    uint32_t pvReadyFlagId = ubOTmpBufId + UB_S_OTMP_BUF_STAGES + pL1BufNum_;
#ifdef __DAV_CUBE__
                    uint32_t l1PBufId = pipelineTileSeqNow % pL1BufNum_;
                    // D512 LO stores one 128-column piece per FixPipe round.
                    auto ubOTmpLayoutTla = tla::MakeLayout<ElementOTmp, LayoutOTmp>(
                        pvTask.rowNumRound, d512 ? 128U : EpilogueRescaleO::OtmpCols(ubPlan.goBytes, embedV_));
                    auto ubOTmpTensorTla = tla::MakeTensor(
                        resource.ubBuf.template GetBufferByByte<ElementOTmp>(ubPlan.lo + ubPlan.loBytes * ubOTmpBufId),
                        ubOTmpLayoutTla, Arch::PositionUB{});
                    uint32_t softmaxReadyFlagId = l1PBufId + UB_S_OTMP_BUF_STAGES;
                    Arch::CrossCoreFlag softmaxReadyFlag(softmaxReadyFlagId);
                    Arch::CrossCoreFlag pvReadyFlag(pvReadyFlagId);
                    auto gmVLayoutTlaNow = tla::MakeLayout<ElementV, LayoutV>(pvTask.kShapeRow, pvTask.vShapeCol);
                    auto gmVTensorTlaNow = tla::MakeTensor(gV[pvTask.gmOffsetV], gmVLayoutTlaNow, Arch::PositionGM{});
                    if constexpr (IsDN && kvcacheType == CacheMode::normalCache) {
                        if (pvTask.segmentCount > 1U) {
                            blockMmadPV.template operator()<false, true>(
                                gmVTensorTlaNow, ubOTmpTensorTla, gBlockTable[pvTask.blockBOffset], actualBlockShapePV,
                                blockSize_, pvTile.kvSTileIdx, pipelineTileSeqNow, 0, kvHeads_, pvTask.kvNumTokens,
                                kvBaseTile_, 0, 0, 0, softmaxReadyFlag, pvReadyFlag, l0AStagesIssued, l0BStagesIssued,
                                d512, 0U, 0U, pvTask.rowNum, true, true, 0U, pvTask.segmentCount, pvTask.segmentRows,
                                pvTask.vHeadStride, pvL0ATotalStages_, pvL0BTotalStages_);
                            l0AStagesIssued += pvL0ATotalStages_ * pvTask.segmentCount;
                            l0BStagesIssued += pvL0BTotalStages_ * pvTask.segmentCount;
                        } else {
                            blockMmadPV.template operator()<false>(
                                gmVTensorTlaNow, ubOTmpTensorTla, gBlockTable[pvTask.blockBOffset], actualBlockShapePV,
                                blockSize_, pvTile.kvSTileIdx, pipelineTileSeqNow, 0, kvHeads_, pvTask.kvNumTokens,
                                kvBaseTile_, 0, 0, 0, softmaxReadyFlag, pvReadyFlag, l0AStagesIssued, l0BStagesIssued,
                                d512);
                            l0AStagesIssued += pvL0ATotalStages_;
                            l0BStagesIssued += pvL0BTotalStages_;
                        }
                    } else if (pvTask.segmentCount == 1U) {
                        blockMmadPV.template operator()<false>(
                            gmVTensorTlaNow, ubOTmpTensorTla, gBlockTable[pvTask.blockBOffset], actualBlockShapePV,
                            blockSize_, pvTile.kvSTileIdx, pipelineTileSeqNow, 0, kvHeads_, pvTask.kvNumTokens,
                            kvBaseTile_, 0, 0, 0, softmaxReadyFlag, pvReadyFlag, l0AStagesIssued, l0BStagesIssued,
                            d512);
                        l0AStagesIssued += pvL0ATotalStages_;
                        l0BStagesIssued += pvL0BTotalStages_;
                    } else {
                        // One PV per KV head: each segment starts a new 16-row
                        // slice of the P tile and lands on its own O rows.
                        for (uint32_t seg = 0U; seg < pvTask.segmentCount; ++seg) {
                            auto gmSegmentV = tla::MakeTensor(gV[pvTask.gmOffsetV + seg * pvTask.vHeadStride],
                                                              gmVLayoutTlaNow, Arch::PositionGM{});
                            GemmCoord segmentShape{pvTask.segmentRows, embedV_, pvTile.kvSTileSizeAct};
                            blockMmadPV.template operator()<true>(
                                gmSegmentV, ubOTmpTensorTla, gBlockTable[pvTask.blockBOffset], segmentShape, blockSize_,
                                pvTile.kvSTileIdx, pipelineTileSeqNow, 0, kvHeads_, pvTask.kvNumTokens, kvBaseTile_, 0,
                                0, 0, softmaxReadyFlag, pvReadyFlag, l0AStagesIssued, l0BStagesIssued, false,
                                seg * RoundUp(pvTask.segmentRows, 16U) * RoundUp(pvTile.kvSTileSizeAct, 16U),
                                seg * pvTask.segmentRows, pvTask.rowNum, seg == 0U, seg + 1U == pvTask.segmentCount,
                                seg, pvTask.segmentCount);
                            l0AStagesIssued += pvL0ATotalStages_;
                            l0BStagesIssued += pvL0BTotalStages_;
                        }
                    }
#endif
#ifdef __DAV_VEC__
                    const uint32_t kvSTileRelIdxNow = pvTile.relIdx;
                    Arch::CrossCoreFlag pvReadyFlag(pvReadyFlagId);
                    uint32_t curTileMod = pipelineTileSeqNow % (PRE_LAUNCH + 1);
                    // Read the statistics slot of the task that owns this tile.
                    epilogueRescaleO.SetStatsSlot(pvTask.statsSlot);
                    uint32_t fmRowsPerHead = pvTask.fullyMaskedRowsPerHead;
                    int32_t swaDelStartRow = 0;
                    int32_t swaDelEndRow = 0;
                    uint32_t swaQSeqlen = 0;
                    uint32_t swaQSTileStart = 0;
                    if constexpr (maskCategory == MaskCategory::MASK_SWA) {
                        fmRowsPerHead = 0U;
                        swaDelStartRow = pvTask.delStartRow;
                        swaDelEndRow = pvTask.delEndRow;
                        swaQSeqlen = pvTask.qSeqlen;
                        swaQSTileStart = pvTask.qSTileStart;
                    }
                    auto gmOLayoutTlaNow = tla::MakeLayout<ElementO, LayoutO>(qBaseTile_, pvTask.strideO);
                    auto gmOTensorTlaNow = tla::MakeTensor(gO[pvTask.gmOffsetO], gmOLayoutTlaNow, Arch::PositionGM{});
                    // One instantiation for both paths: CheckDm is a runtime flag so
                    // the task loop keeps a single inlined rescale body (code size /
                    // icache). FD bypasses the scalar Dm reduction, D512 consumes four
                    // 128-column LO pieces while keeping its planned UB pitch.
                    epilogueRescaleO.template operator()<LseMode>(
                        gmOTensorTlaNow, gLse[pvTask.lseOffset], actualBlockShapePV, curTileMod, pipelineTileSeqNow,
                        (kvSTileRelIdxNow == 0), (kvSTileRelIdxNow == pvTask.kvSLoopCount - 1), pvReadyFlag, IsDN,
                        fmRowsPerHead, pvTask.qSBlockSize, pvTask.qNBlockSize, pvTask.lseHeadStride, pvTask.strideO,
                        pvTask.oHeadStride, swaDelStartRow, swaDelEndRow, swaQSeqlen, swaQSTileStart, gPartialO,
                        gPartialLse, pvTask.writePartial && !IsDN, pvTask.partialId, fdRowCapacity_, fdLseSubStride_,
                        1.0f, d512, flashDecodeFlag_ == 0U && fdBaseTaskStart < 0);

#endif
                    ++pvIssued;
                }
            }
            if (emptySpan) {
                // Every pending consumer is retired by the drain iterations above,
                // so it is safe to hand the epilogue UB to initOutputs now.
#ifdef __DAV_VEC__
                initOutputs.template operator()<LseMode>(gO[gmOffsetO], gLse[lseOffset], qSBlockSize, qNBlockSize,
                                                         lseHeadStride, embedV_, static_cast<uint32_t>(strideO),
                                                         static_cast<uint32_t>(oHeadStride));
#endif
            }
            // Only tasks that issued softmax work consume a statistics slot.
            if (kvSLoopCount != 0U) {
                ++taskSeq;
            }
            if (lastUnit) {
                headOffset = 0U;
                taskIdx += taskStep;
                if (tailSplitFlag_ != 0U && !tailLaunched && taskIdx >= taskEnd &&
                    coreIdx < faiTilingData->fdActiveCoreNum) {
                    // Switch to this core's slice of the remainder task. The
                    // slice is a one-task schedule, so the partial range and
                    // the writePartial/partialId lookup above work unchanged;
                    // only the task range comes from fdDecodeSchedules.
                    const __gm__ FdDecodeSchedule& tailSchedule = faiTilingData->fdDecodeSchedules[coreIdx];
                    fdBaseTaskStart = tailSchedule.baseTaskStart;
                    fdBaseTaskEnd = tailSchedule.baseTaskEnd;
                    fdFirstKvTileStart = tailSchedule.firstKvTileStart;
                    fdLastKvTileEnd = tailSchedule.lastKvTileEnd;
                    taskIdx = static_cast<uint32_t>(fdBaseTaskStart);
                    taskEnd = static_cast<uint32_t>(fdBaseTaskEnd);
                    taskStep = 1U;
                    tailLaunched = true;
                }
            } else {
                headOffset += qNBlockSize;
            }
        }
        ReleaseSyncFlags<4, 4, 4>();
        constexpr bool packedQ = qFormat == Format::TND;
        if constexpr (!IsDN && maskCategory != MaskCategory::MASK_SWA) {
            if (flashDecodeFlag_ != 0U || tailSplitFlag_ != 0U) {
                // All launched AIC/AIV blocks join after their partial DMAs
                // complete. Reuse the main kernel's UB only after this barrier.
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SyncAll<false>();
#ifdef __DAV_VEC__
                FlashDecodeCombine950<ElementO, LseMode, 0, !packedQ> combine(resource);
                combine(params);
#endif
            }
        }
    }

    template <uint32_t QK_SM_MODE, uint32_t PV_RE_MODE, uint32_t SM_PV_MODE>
    __aicore__ inline void InitSyncFlags()
    {
#ifdef __DAV_CUBE__
        // same core sync between pipes
        // Query
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        if (qL1BufNum_ == 2U) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(Gemm::Block::QueryL1Slot::PONG_EVENT);
        }
        // Key
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        // Value
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        // L0A
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        // L0B
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        // L0C
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
        // cross core sync
        if constexpr (SM_PV_MODE == 4U) {
            AscendC::CrossCoreSetFlag<SM_PV_MODE, PIPE_MTE1>(2);
            AscendC::CrossCoreSetFlag<SM_PV_MODE, PIPE_MTE1>(18);
            AscendC::CrossCoreSetFlag<SM_PV_MODE, PIPE_MTE1>(3);
            AscendC::CrossCoreSetFlag<SM_PV_MODE, PIPE_MTE1>(19);
            AscendC::CrossCoreSetFlag<SM_PV_MODE, PIPE_MTE1>(4);
            AscendC::CrossCoreSetFlag<SM_PV_MODE, PIPE_MTE1>(20);
        }
#endif
#ifdef __DAV_VEC__
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        // mask2index
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        // softmax
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        // rescale
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID7);

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        if constexpr (QK_SM_MODE == 4U) {
            AscendC::CrossCoreSetFlag<QK_SM_MODE, PIPE_V>(0);
            AscendC::CrossCoreSetFlag<QK_SM_MODE, PIPE_V>(1);
        }
        if constexpr (PV_RE_MODE == 4U) {
            AscendC::CrossCoreSetFlag<PV_RE_MODE, PIPE_V>(5);
            if (otmpStages_ == 2U) {
                AscendC::CrossCoreSetFlag<PV_RE_MODE, PIPE_V>(6);
            }
        }
#endif
    }

    template <uint32_t QK_SM_MODE, uint32_t PV_RE_MODE, uint32_t SM_PV_MODE>
    __aicore__ inline void ReleaseSyncFlags()
    {
#ifdef __DAV_CUBE__
        // same core sync between pipes
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        if (qL1BufNum_ == 2U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(Gemm::Block::QueryL1Slot::PONG_EVENT);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID3);
        if constexpr (QK_SM_MODE == 4U) {
            AscendC::CrossCoreWaitFlag<QK_SM_MODE, PIPE_FIX>(0);
            AscendC::CrossCoreWaitFlag<QK_SM_MODE, PIPE_FIX>(1);
            AscendC::CrossCoreWaitFlag<QK_SM_MODE, PIPE_FIX>(16);
            AscendC::CrossCoreWaitFlag<QK_SM_MODE, PIPE_FIX>(17);
        }
        if constexpr (PV_RE_MODE == 4U) {
            AscendC::CrossCoreWaitFlag<PV_RE_MODE, PIPE_FIX>(5);
            AscendC::CrossCoreWaitFlag<PV_RE_MODE, PIPE_FIX>(21);
            if (otmpStages_ == 2U) {
                AscendC::CrossCoreWaitFlag<PV_RE_MODE, PIPE_FIX>(6);
                AscendC::CrossCoreWaitFlag<PV_RE_MODE, PIPE_FIX>(22);
            }
        }
#endif
#ifdef __DAV_VEC__
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        if constexpr (SM_PV_MODE == 4U) {
            AscendC::CrossCoreWaitFlag<SM_PV_MODE, PIPE_MTE3>(2);
            AscendC::CrossCoreWaitFlag<SM_PV_MODE, PIPE_MTE3>(3);
            AscendC::CrossCoreWaitFlag<SM_PV_MODE, PIPE_MTE3>(4);
        }
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline uint64_t CalcCrossqkpvPrefixSumL0ABStages(uint32_t KvSTileIdx, uint32_t singleqkL0Stages,
                                                                uint32_t singlepvL0Stages, uint32_t kvSLoopNum,
                                                                bool isCurPhaseqk)
    {
        uint64_t prefixSumStages;
        if (isCurPhaseqk) {
            prefixSumStages = (KvSTileIdx <= PRE_LAUNCH)
                                  ? KvSTileIdx * singleqkL0Stages
                                  : KvSTileIdx * singleqkL0Stages + (KvSTileIdx - PRE_LAUNCH) * singlepvL0Stages;
        } else {
            prefixSumStages = (KvSTileIdx + PRE_LAUNCH < kvSLoopNum)
                                  ? (KvSTileIdx + 1 + PRE_LAUNCH) * singleqkL0Stages + KvSTileIdx * singlepvL0Stages
                                  : kvSLoopNum * singleqkL0Stages + KvSTileIdx * singlepvL0Stages;
        }
        return prefixSumStages;
    }

  private:
    Arch::ForwardResource950 resource;

    uint32_t batch_;
    uint32_t lseHeadStrideTnd_ = 0U;
    uint32_t qHeads_;
    uint32_t kvHeads_;
    uint32_t embed_;
    uint32_t embedV_;
    uint32_t firstBatchTaskNum_;
    uint32_t totalTaskNum_;
    float scaleValue_;
    float softcapValue_;
    uint32_t maxNumBlocksPerBatch_;
    uint32_t blockSize_;
    uint32_t numBlocks_;
    uint32_t flashDecodeFlag_;
    // Set for the tail-only schedule: the head keeps round-robin and only the
    // remainder base tasks are sliced. flashDecodeFlag_ stays 0 in that mode so
    // every full-FlashDecode path keeps its meaning, but the partial/combine
    // plumbing (workspace, combine pass) is shared.
    uint32_t tailSplitFlag_;
    // Number of base tasks handled by the plain round-robin head when
    // tailSplitFlag_ is set (low 32 bits of the packed fdTailSplit word).
    uint32_t headTaskNum_;
    uint32_t fdCombineTaskNum_;
    uint32_t fdRowCapacity_;
    uint32_t fdLseSubStride_;

    uint32_t qBaseTile_;
    uint32_t kvBaseTile_;
    uint32_t actSeqAval_;
    uint32_t taskOrderMode_ = 0U;

    int64_t qSeqlenAligned_;
    int64_t kvSeqlenAligned_;

    uint32_t qkL1TileM_;
    uint32_t qkL1TileN_;
    uint32_t qkL1TileKLeft_;
    uint32_t qkL1TileKRight_;
    uint32_t pvL1TileM_;
    uint32_t pvL1TileN_;
    uint32_t pvL1TileKLeft_;
    uint32_t pvL1TileKRight_;
    uint32_t qL1BufNum_;
    uint32_t kL1BufNum_;
    uint32_t vL1BufNum_;
    uint32_t pL1BufNum_;

    int64_t windowSizeLeft_ = 0;
    int64_t windowSizeRight_ = 0;

    uint32_t qkL0ATotalStages_;
    uint32_t qkL0BTotalStages_;
    uint32_t pvL0ATotalStages_;
    uint32_t pvL0BTotalStages_;
};

template <class InDtype, class SMDtype, Format qFormat, Format kvFormat, CacheMode kvcacheType, PageShape kvcacheShape,
          MaskCategory maskCategory, CacheLayout cacheLayout, bool LseMode, bool HasSoftcap, uint32_t ColBlocks>
__aicore__ inline void RunFAInfer(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask, GM_ADDR blockTables, GM_ADDR o,
                                  GM_ADDR lse, GM_ADDR actualQseqlen, GM_ADDR actualKvseqlen, GM_ADDR seqUsedQ,
                                  GM_ADDR seqUsedKv, GM_ADDR workspace, GM_ADDR tiling, GM_ADDR runtimeTiling,
                                  int64_t kvSeqlenAllocated, FwdStorageParams storage)
{
    using ArchTag = Arch::Ascend950;
    using ElementQ = InDtype;
    using ElementK = InDtype;
    using ElementV = InDtype;
    using ElementS = SMDtype;
    static_assert(std::is_same_v<SMDtype, float>);
    using ElementP = InDtype;
    using ElementO = InDtype;
    using ElementOTmp = float;
    using ElementMask = uint8_t;
    // layout tags
    using LayoutQ = layout::RowMajor;
    using LayoutK = layout::ColumnMajor;
    // S is rowMajor on UB(dst)
    using LayoutS = layout::RowMajor;
    // P is actually zN on UB(src), since there is no nd2nz in MTE1
    // To cater to the existing TileCopy class, a dummy rowMajor is used
    using LayoutPDummy = layout::zN;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    // OTmp is rowMajor on UB(dst)
    using LayoutOTmp = layout::RowMajor;
    // mask
    using LayoutMask = layout::RowMajor;
    // 处理单个tile内Q和K的matmul
    using L1TileShapeQK = Shape<Int<Q_BLK>, Int<128>, Int<128>>;
    using L0TileShapeQK = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyQK =
        Gemm::MmadFlashAttentionQK<ArchTag, (bool)kvcacheType, (bool)cacheLayout, (bool)kvcacheShape, false>;
    using TileCopyQK = Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementQ, LayoutQ, ElementK, LayoutK, ElementS,
                                                         LayoutS, void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using BlockMmadQK = Gemm::Block::BlockMmadTla<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, ElementQ, ElementK,
                                                  ElementS, void, TileCopyQK>;
    // Epilogue Block模块，实现Flash Attention Infer中当前S基块的softmax
    using DispatchPolicyOnlineSoftmax = Epilogue::EpilogueFAOnlineSoftmaxT<HasSoftcap>;
    using TileCopySoftmax = Epilogue::Tile::TileCopySoftmax<ArchTag, ElementMask, ElementP, LayoutMask, LayoutPDummy>;
    using PType = Gemm::GemmType<ElementP, LayoutPDummy>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using MaskType = Gemm::GemmType<ElementMask, LayoutMask>;
    using EpilogueOnlineSoftmax =
        Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType, MaskType, TileCopySoftmax>;
    // 处理单个tile内P和Value的matmul
    using L1TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyPV =
        Gemm::MmadFlashAttentionPV<ArchTag, (bool)kvcacheType, (bool)cacheLayout, (bool)kvcacheShape, false>;
    using TileCopyPV =
        Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementP, LayoutPDummy, ElementV, LayoutV, ElementOTmp, LayoutOTmp,
                                          void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using BlockMmadPV = Gemm::Block::BlockMmadTla<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, ElementP, ElementV,
                                                  ElementOTmp, void, TileCopyPV>;
    // rescale O
    using DispatchPolicyRescaleO = Epilogue::EpilogueFARescaleOBlk<ColBlocks>;
    using TileCopyRescaleO = Epilogue::Tile::TileCopyRescaleO<ArchTag, ElementO, LayoutO, LayoutOTmp>;
    using EpilogueRescaleO = Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, ElementO, ElementOTmp, ElementS,
                                                            ElementV, TileCopyRescaleO, Arch::PositionL0C>;

    using Kernel = FAIKernel950<BlockMmadQK, EpilogueOnlineSoftmax, BlockMmadPV, EpilogueRescaleO, qFormat, kvFormat,
                                kvcacheType, kvcacheShape, maskCategory, cacheLayout, false, LseMode>;
    FAIKernelParams params{q,         k, v,   mask,      blockTables, actualQseqlen, actualKvseqlen,    seqUsedQ,
                           seqUsedKv, o, lse, workspace, tiling,      runtimeTiling, kvSeqlenAllocated, storage};
    Kernel faInfer;
    faInfer(params);
}

template <class InDtype, class SMDtype, Format qFormat, Format kvFormat, CacheMode kvcacheType, PageShape kvcacheShape,
          MaskCategory maskCategory, CacheLayout cacheLayout, bool LseMode, bool HasSoftcap, uint32_t ColBlocks>
__aicore__ inline void RunFAInferDn(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask, GM_ADDR blockTables, GM_ADDR o,
                                    GM_ADDR lse, GM_ADDR actualQseqlen, GM_ADDR actualKvseqlen, GM_ADDR seqUsedQ,
                                    GM_ADDR seqUsedKv, GM_ADDR workspace, GM_ADDR tiling, GM_ADDR runtimeTiling,
                                    int64_t kvSeqlenAllocated, FwdStorageParams storage)
{
    using ArchTag = Arch::Ascend950;
    using ElementQ = InDtype;
    using ElementK = InDtype;
    using ElementV = InDtype;
    using ElementS = SMDtype;
    static_assert(std::is_same_v<SMDtype, float>);
    using ElementP = InDtype;
    using ElementO = InDtype;
    using ElementOTmp = float;
    using ElementMask = uint8_t;
    using LayoutK = layout::RowMajor;
    using LayoutQ = layout::ColumnMajor;
    using LayoutS = layout::RowMajor;
    using LayoutPDummy = layout::zN;
    using LayoutV = layout::RowMajor;
    using LayoutO = layout::RowMajor;
    using LayoutOTmp = layout::RowMajor;
    using LayoutMask = layout::RowMajor;
    using L1TileShapeQK = Shape<Int<128>, Int<Q_BLK>, Int<128>>;
    using L0TileShapeQK = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyQK =
        Gemm::MmadFlashAttentionQK<ArchTag, (bool)kvcacheType, (bool)cacheLayout, (bool)kvcacheShape, true>;
    using TileCopyQK = Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementK, LayoutK, ElementQ, LayoutQ, ElementS,
                                                         LayoutS, void, Gemm::Tile::CopyL0CToUBMode::SPLIT_N>;
    using BlockMmadQK = Gemm::Block::BlockMmadTla<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, ElementK, ElementQ,
                                                  ElementS, void, TileCopyQK>;
    // Epilogue Block模块，实现Flash Attention Infer中当前S基块的softmax
    using DispatchPolicyOnlineSoftmax = Epilogue::EpilogueFAOnlineSoftmaxT<HasSoftcap>;
    using TileCopySoftmax = Epilogue::Tile::TileCopySoftmax<ArchTag, ElementMask, ElementP, LayoutMask, LayoutPDummy>;
    using PType = Gemm::GemmType<ElementP, LayoutPDummy>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using MaskType = Gemm::GemmType<ElementMask, LayoutMask>;
    using EpilogueOnlineSoftmax =
        Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType, MaskType, TileCopySoftmax>;
    // 处理单个tile内P和Value的matmul
    using L1TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using L0TileShapePV = Shape<Int<128>, Int<128>, Int<128>>;
    using DispatchPolicyPV =
        Gemm::MmadFlashAttentionPV<ArchTag, (bool)kvcacheType, (bool)cacheLayout, (bool)kvcacheShape, true>;
    using TileCopyPV =
        Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, ElementP, LayoutPDummy, ElementV, LayoutV, ElementOTmp, LayoutOTmp,
                                          void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using BlockMmadPV = Gemm::Block::BlockMmadTla<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, ElementP, ElementV,
                                                  ElementOTmp, void, TileCopyPV>;
    // rescale O
    using DispatchPolicyRescaleO = Epilogue::EpilogueFARescaleOBlk<ColBlocks>;
    using TileCopyRescaleO = Epilogue::Tile::TileCopyRescaleO<ArchTag, ElementO, LayoutO, LayoutOTmp>;
    using EpilogueRescaleO = Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, ElementO, ElementOTmp, ElementS,
                                                            ElementV, TileCopyRescaleO, Arch::PositionL0C>;

    using Kernel = FAIKernel950<BlockMmadQK, EpilogueOnlineSoftmax, BlockMmadPV, EpilogueRescaleO, qFormat, kvFormat,
                                kvcacheType, kvcacheShape, maskCategory, cacheLayout, true, LseMode>;
    FAIKernelParams params{q,         k, v,   mask,      blockTables, actualQseqlen, actualKvseqlen,    seqUsedQ,
                           seqUsedKv, o, lse, workspace, tiling,      runtimeTiling, kvSeqlenAllocated, storage};
    Kernel faInfer;
    faInfer(params);
}

template <class InDtype, class SMDtype, Format qFormat, Format kvFormat, CacheMode kvcacheType, PageShape kvcacheShape,
          MaskCategory maskCategory, CacheLayout cacheLayout, bool LseMode, bool HasSoftcap, uint32_t ColBlocks>
CATLASS_GLOBAL void FAInfer(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask, GM_ADDR blockTables, GM_ADDR o, GM_ADDR lse,
                            GM_ADDR actualQseqlen, GM_ADDR actualKvseqlen, GM_ADDR seqUsedQ, GM_ADDR seqUsedKv,
                            GM_ADDR workspace, GM_ADDR tiling, GM_ADDR runtimeTiling, int64_t kvSeqlenAllocated,
                            FwdStorageParams storage)
{
    RunFAInfer<InDtype, SMDtype, qFormat, kvFormat, kvcacheType, kvcacheShape, maskCategory, cacheLayout, LseMode,
               HasSoftcap, ColBlocks>(q, k, v, mask, blockTables, o, lse, actualQseqlen, actualKvseqlen, seqUsedQ,
                                      seqUsedKv, workspace, tiling, runtimeTiling, kvSeqlenAllocated, storage);
}

template <class InDtype, class SMDtype, Format qFormat, Format kvFormat, CacheMode kvcacheType, PageShape kvcacheShape,
          MaskCategory maskCategory, CacheLayout cacheLayout, bool LseMode, bool HasSoftcap, uint32_t ColBlocks>
CATLASS_GLOBAL void FAInferDn(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask, GM_ADDR blockTables, GM_ADDR o,
                              GM_ADDR lse, GM_ADDR actualQseqlen, GM_ADDR actualKvseqlen, GM_ADDR seqUsedQ,
                              GM_ADDR seqUsedKv, GM_ADDR workspace, GM_ADDR tiling, GM_ADDR runtimeTiling,
                              int64_t kvSeqlenAllocated, FwdStorageParams storage)
{
    // Same gate as the kernel body: a split schedule is only usable when the
    // host reserved the partial workspace for this launch.
    __gm__ FAInferStaticTilingData* tilingData = reinterpret_cast<__gm__ FAInferStaticTilingData*>(tiling);
    __gm__ FAInferRuntimeData* runtimeData = reinterpret_cast<__gm__ FAInferRuntimeData*>(runtimeTiling);
    if (tilingData->flashDecodeFlag != 0U && runtimeData->allowFlashDecode != 0U) {
        RunFAInfer<InDtype, SMDtype, qFormat, kvFormat, kvcacheType, kvcacheShape, maskCategory, cacheLayout, LseMode,
                   HasSoftcap, ColBlocks>(q, k, v, mask, blockTables, o, lse, actualQseqlen, actualKvseqlen, seqUsedQ,
                                          seqUsedKv, workspace, tiling, runtimeTiling, kvSeqlenAllocated, storage);
        return;
    }
    RunFAInferDn<InDtype, SMDtype, qFormat, kvFormat, kvcacheType, kvcacheShape, maskCategory, cacheLayout, LseMode,
                 HasSoftcap, ColBlocks>(q, k, v, mask, blockTables, o, lse, actualQseqlen, actualKvseqlen, seqUsedQ,
                                        seqUsedKv, workspace, tiling, runtimeTiling, kvSeqlenAllocated, storage);
}
