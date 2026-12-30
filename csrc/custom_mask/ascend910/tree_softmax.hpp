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

#include "../../ascend910/flash_attn_npu_3/online_softmax.hpp"

// CANN 9.0 renamed the tensor-scalar comparison API from CompareScalar to Compares.
#ifndef FA3_MASK_COMPARES_API
#define FA3_MASK_COMPARES_API 0
#endif

#if FA3_MASK_COMPARES_API
#define FA3_TREE_COMPARE_SCALAR AscendC::Compares
#else
#define FA3_TREE_COMPARE_SCALAR AscendC::CompareScalar
#endif

namespace Catlass::Epilogue::Block {

// A separate epilogue only for custom TND masks. The upstream epilogue still
// owns scaling, softcap, online reductions and the ping-pong transfers.
template <class Core, bool HAS_SOFTCAP_>
class TreeSoftmax910 {
  public:
    using TaskPlan = typename Core::TaskPlan;
    using ElementInput = typename Core::ElementInput;
    using ElementOutput = typename Core::ElementOutput;
    using LayoutInput = typename Core::LayoutInput;
    using LayoutOutput = typename Core::LayoutOutput;
    using BufferSyncMode = typename Core::BufferSyncMode;

    __aicore__ inline TreeSoftmax910() {}

    __aicore__ inline static TaskPlan MakeTaskPlan(uint32_t rows, uint32_t qRows, uint32_t heads)
    {
        return Core::MakeTaskPlan(rows, qRows, heads);
    }

    template <class Resource>
    __aicore__ inline void init(Resource& resource, float scale, float softcap)
    {
        core_.init(resource, scale, softcap);

        // Alias the same S, temporary vector and per-slot max/sum buffers bound in
        // BlockEpilogue::init and rescale_o.hpp. No additional UB is allocated.
        // The public TASK_GM/GL offsets are *not* the offsets used by init().
        constexpr uint32_t temp = 10 * Core::UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t stats = temp + 9 * Core::UB_UINT8_VECTOR_SIZE;
        constexpr uint32_t maxOffset = stats + 2 * Core::REPEAT_SIZE_IN_BYTE;
        constexpr uint32_t sumOffset = stats + 5 * Core::REPEAT_SIZE_IN_BYTE;
        static_assert(Core::TASK_STATE_SLOTS * FLOAT_VECTOR_SIZE * sizeof(float) == sumOffset - maxOffset,
                      "softmax slot size must match the upstream rescale layout");
        lsUbTensor = resource.ubBuf.template GetBufferByByte<float>(0);
        tvUbTensor = resource.ubBuf.template GetBufferByByte<float>(temp);
        gmUbTensor = resource.ubBuf.template GetBufferByByte<float>(maxOffset);
        glUbTensor = resource.ubBuf.template GetBufferByByte<float>(sumOffset);
    }

    __aicore__ inline void ReleaseTreeMaskEvents()
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
        AscendC::PipeBarrier<PIPE_V>();
    }

    template <class Resource>
    __aicore__ inline void InitTreeMask(Resource& resource)
    {
        treeMaskUbTensor8 = resource.ubBuf.template GetBufferByByte<uint8_t>(CAUSAL_KEEP_UB_OFFSET);
        treeCastUbTensor = resource.ubBuf.template GetBufferByByte<half>(CAUSAL_KEEP_UB_OFFSET + 3072U);
        treeBitsUbTensor =
            resource.ubBuf.template GetBufferByByte<uint8_t>(CAUSAL_KEEP_UB_OFFSET + TREE_BITS_UB_OFFSET);
        treeSelectUbTensor = resource.ubBuf.template GetBufferByByte<float>(SELECT_SCALAR_UB_OFFSET);
        AscendC::Duplicate(treeSelectUbTensor, TREE_MASK_VALUE, FLOAT_BLOCK_SIZE);
        InitTreeMaskEvents();
    }

    __aicore__ inline void NormalizeMaskedSplit(uint32_t taskStateSlot, uint32_t kvSeqlen)
    {
        // For a fully masked split, P is all ones and adding log(sum) to
        // TREE_MASK_VALUE rounds back to that sentinel. CombineScale therefore
        // weights it by zero if any split is visible, or one if all are masked.
        // In the latter case each split must contribute sum(V_split) / KV.
        const uint32_t offset = taskStateSlot * FLOAT_VECTOR_SIZE;
        auto denom = glUbTensor[offset];
        // The packed prefetch ring can reuse treeBitsUbTensor. Keep both the
        // scalar and the predicate in separate blocks of vector scratch.
        auto visible = tvUbTensor.template ReinterpretCast<uint8_t>()[FLOAT_BLOCK_SIZE * sizeof(float)];
        FA3_TREE_COMPARE_SCALAR<float, uint8_t, false>(visible, gmUbTensor[offset], TREE_MASK_VALUE,
                                                       AscendC::CMPMODE::GT, AscendC::MASK_PLACEHOLDER, 1,
                                                       AscendC::UnaryRepeatParams{});
        AscendC::Duplicate(tvUbTensor, static_cast<float>(static_cast<int64_t>(kvSeqlen)), FLOAT_BLOCK_SIZE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetCmpMask(tvUbTensor);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(denom, visible, denom, static_cast<uint8_t>(1), AscendC::BinaryRepeatParams{});
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementOutput> gOutput,
                                      AscendC::GlobalTensor<ElementInput> gInput, const LayoutOutput& layoutOutput,
                                      const LayoutInput& layoutInput, GemmCoord actualBlockShape,
                                      const TaskPlan& taskPlan, uint32_t isFirstStackTile, uint32_t qSBlockSize,
                                      uint32_t curStackTileMod, uint32_t taskStateSlot, Arch::CrossCoreFlag qkReady,
                                      uint32_t& softmaxPingPongFlag, AscendC::GlobalTensor<uint8_t> gMask,
                                      uint64_t maskTokenBase, uint32_t maskColBase, uint64_t maskRowStride,
                                      AscendC::GlobalTensor<uint8_t> gMaskPacked, uint64_t packedMaskRowStride,
                                      bool usePackedMask, uint32_t totalTaskNum, bool isSplitKV)
    {
        uint32_t columnNum = actualBlockShape.n();
        uint32_t columnNumRound = RoundUp(columnNum, BLOCK_SIZE);
        uint32_t columnNumPad = layoutInput.stride(0);
        const uint32_t rowActualThisSubBlock = taskPlan.rowActualThisSubBlock;
        const uint32_t rowOffsetThisSubBlock = taskPlan.rowOffsetThisSubBlock;

        uint32_t maxRowNumPerLoop = MAX_UB_S_ELEM_NUM / columnNumRound;
        uint32_t rowNumTile = RoundDown(maxRowNumPerLoop, FLOAT_BLOCK_SIZE);
        rowNumTile = AscendC::Std::min(rowNumTile, FLOAT_VECTOR_SIZE);
        uint32_t rowLoopNum = CeilDiv(rowActualThisSubBlock, rowNumTile);
        uint32_t preLoad = 1;

        if (rowActualThisSubBlock == 0) {
            Arch::CrossCoreWaitFlag(qkReady);
            return;
        }
        for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowLoopNum + preLoad; rowLoopIdx++) {
            if (rowLoopIdx < rowLoopNum) {
                uint32_t pingpongFlag = softmaxPingPongFlag % 2;
                uint32_t rowOffsetCurLoop = rowLoopIdx * rowNumTile;
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                uint32_t rowNumCurLoop =
                    (rowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;
                if (rowLoopIdx == 0) {
                    Arch::CrossCoreWaitFlag(qkReady);
                }
                int64_t offsetInput = layoutInput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gInputCurLoop = gInput[offsetInput];
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pingpongFlag);
                core_.CopySGmToUb(gInputCurLoop, (pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound,
                                  columnNumPad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
            }
            if (rowLoopIdx >= preLoad) {
                uint32_t delayedRowLoopIdx = rowLoopIdx - preLoad;
                uint32_t pingpongFlag = (softmaxPingPongFlag - 1) % 2;
                uint32_t rowOffsetCurLoop = delayedRowLoopIdx * rowNumTile;
                uint32_t rowNumCurLoop =
                    (delayedRowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
                core_.ScaleS((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                if constexpr (HAS_SOFTCAP_) {
                    core_.ApplySoftcap((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                }
                ApplyTreeMask(gMask, pingpongFlag * MAX_UB_S_ELEM_NUM, rowNumCurLoop, columnNum, columnNumRound,
                              rowOffsetThisSubBlock + rowOffsetCurLoop, qSBlockSize, maskTokenBase, maskColBase,
                              maskRowStride, gMaskPacked, packedMaskRowStride, usePackedMask, totalTaskNum);
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                int64_t offsetOutput = layoutOutput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gOutputCurLoop = gOutput[offsetOutput];
                auto layoutOutputCurLoop = layoutOutput.GetTileLayout(MatrixCoord(rowNumCurLoop, columnNum));
                core_.SubCoreCompute(gOutputCurLoop, layoutOutputCurLoop, rowOffsetCurLoop, isFirstStackTile, 0,
                                     (delayedRowLoopIdx == 0), (delayedRowLoopIdx == rowLoopNum - 1), columnNumRound,
                                     pingpongFlag, curStackTileMod, taskStateSlot, isSplitKV, BufferSyncMode::NoMask);
            }
            if (rowLoopIdx < rowLoopNum) {
                softmaxPingPongFlag++;
            }
        }
    }

  private:
    static constexpr uint32_t FLOAT_BLOCK_SIZE = Core::FLOAT_BLOCK_SIZE;
    static constexpr uint32_t FLOAT_VECTOR_SIZE = Core::FLOAT_VECTOR_SIZE;
    static constexpr uint32_t BLOCK_SIZE = Core::BLOCK_SIZE;
    static constexpr uint32_t MAX_UB_S_ELEM_NUM = Core::MAX_UB_S_ELEM_NUM;
    static constexpr uint32_t CAUSAL_KEEP_UB_OFFSET = Core::CAUSAL_KEEP_UB_OFFSET;
    static constexpr uint32_t SELECT_SCALAR_UB_OFFSET = Core::SELECT_SCALAR_UB_OFFSET;
    static constexpr uint32_t TREE_STAGE_RING_DEPTH = 3U;
    static constexpr uint32_t TREE_STAGE_RING_HALVES[TREE_STAGE_RING_DEPTH] = {0U, 512U, 1024U};
    static constexpr uint32_t TREE_PACKED_STAGE_RING_HALVES[TREE_STAGE_RING_DEPTH] = {0U, 768U, 1536U};
    static constexpr uint32_t TREE_STAGE_RING_EVENT[TREE_STAGE_RING_DEPTH] = {5U, 6U, 7U};
    static constexpr uint32_t TREE_BITS_UB_OFFSET = 4096;
    static constexpr float TREE_MASK_VALUE = -3.0e38f;

    __aicore__ inline void InitTreeMaskEvents()
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void TreeMaskStageChunk(AscendC::GlobalTensor<uint8_t>& gMask, uint32_t& rIssue,
                                              uint32_t& tokenIssue, uint32_t& ringIssue, uint32_t rowNumCurLoop,
                                              uint32_t rowsPerChunk, uint32_t qSBlockSize, uint64_t maskTokenBase,
                                              uint32_t maskColBase, uint64_t maskRowStride, uint32_t copyBytes,
                                              uint32_t copyBlocks, uint32_t dstStrideBlocks,
                                              const uint32_t* stageSlotHalves)
    {
        if (rIssue >= rowNumCurLoop) {
            return;
        }
        const uint32_t chunkRows =
            AscendC::Std::min(AscendC::Std::min(rowsPerChunk, rowNumCurLoop - rIssue), qSBlockSize - tokenIssue);
        const uint64_t srcOffset = (maskTokenBase + tokenIssue) * maskRowStride + maskColBase;
        const uint32_t eventId = TREE_STAGE_RING_EVENT[ringIssue];
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventId);
        AscendC::DataCopy(treeMaskUbTensor8[stageSlotHalves[ringIssue] * 2U], gMask[srcOffset],
                          AscendC::DataCopyParams(static_cast<uint16_t>(chunkRows), static_cast<uint16_t>(copyBlocks),
                                                  static_cast<uint16_t>((maskRowStride - copyBytes) / 32U),
                                                  static_cast<uint16_t>(dstStrideBlocks)));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventId);
        rIssue += chunkRows;
        tokenIssue += chunkRows;
        if (tokenIssue >= qSBlockSize) {
            tokenIssue = 0;
        }
        ringIssue = (ringIssue + 1U) % TREE_STAGE_RING_DEPTH;
    }

    __aicore__ inline void ApplyTreeMask(AscendC::GlobalTensor<uint8_t>& gMask, uint32_t sUbOffset,
                                         uint32_t rowNumCurLoop, uint32_t columnNum, uint32_t columnNumRound,
                                         uint32_t rowOffset, uint32_t qSBlockSize, uint64_t maskTokenBase,
                                         uint32_t maskColBase, uint64_t maskRowStride,
                                         AscendC::GlobalTensor<uint8_t>& gMaskPacked, uint64_t packedMaskRowStride,
                                         bool usePackedMask, uint32_t totalTaskNum = 0xFFFFFFFFU)
    {
        const bool packedTile = usePackedMask && ((maskColBase & 7U) == 0U);
        const uint64_t stageRowStride = packedTile ? packedMaskRowStride : maskRowStride;
        const uint32_t stageColBase = packedTile ? (maskColBase / 8U) : maskColBase;
        const uint32_t copyBytes = packedTile ? (RoundUp(columnNumRound, 256U) / 8U) : RoundUp(columnNumRound, 32U);
        // A replay can supply a longer KV sequence. Never stage a partial
        // mask tile: the vector operations below consume the full tile.
        if (static_cast<uint64_t>(stageColBase) + copyBytes > stageRowStride) {
            AscendC::Duplicate(lsUbTensor[sUbOffset], TREE_MASK_VALUE, rowNumCurLoop * columnNumRound);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        const uint32_t copyBlocks = copyBytes / 32U;
        const bool widePackedStage = packedTile && (copyBytes <= 64U) && (qSBlockSize <= 32U) && (totalTaskNum <= 4U);
        const uint32_t stagePitch = widePackedStage ? RoundUp(copyBytes, 128U) : copyBytes;
        const uint32_t dstStrideBlocks = (stagePitch - copyBytes) / 32U;
        const uint32_t* stageSlotHalves = widePackedStage ? TREE_PACKED_STAGE_RING_HALVES : TREE_STAGE_RING_HALVES;
        const uint32_t rowsPerChunk = widePackedStage
                                          ? AscendC::Std::min(AscendC::Std::max(1U, 1536U / stagePitch), 16U)
                                          : AscendC::Std::min(AscendC::Std::max(1U, 1024U / copyBytes), 2U);
        constexpr uint32_t TREE_BITS_SLOT_STRIDE = 64U;
        const uint32_t compareRepeats = (columnNumRound + 127U) / 128U;
        uint32_t rIssue = 0;
        uint32_t rConsume = 0;
        uint32_t tokenIssue = rowOffset % qSBlockSize;
        uint32_t tokenConsume = tokenIssue;
        uint32_t ringIssue = 0;
        uint32_t ringConsume = 0;
        AscendC::SetCmpMask(treeSelectUbTensor);
        AscendC::PipeBarrier<PIPE_V>();
        if (packedTile) {
            AscendC::SetMaskCount();
            AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(columnNumRound);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::GlobalTensor<uint8_t>& stageGM = packedTile ? gMaskPacked : gMask;
        TreeMaskStageChunk(stageGM, rIssue, tokenIssue, ringIssue, rowNumCurLoop, rowsPerChunk, qSBlockSize,
                           maskTokenBase, stageColBase, stageRowStride, copyBytes, copyBlocks, dstStrideBlocks,
                           stageSlotHalves);
        TreeMaskStageChunk(stageGM, rIssue, tokenIssue, ringIssue, rowNumCurLoop, rowsPerChunk, qSBlockSize,
                           maskTokenBase, stageColBase, stageRowStride, copyBytes, copyBlocks, dstStrideBlocks,
                           stageSlotHalves);
        TreeMaskStageChunk(stageGM, rIssue, tokenIssue, ringIssue, rowNumCurLoop, rowsPerChunk, qSBlockSize,
                           maskTokenBase, stageColBase, stageRowStride, copyBytes, copyBlocks, dstStrideBlocks,
                           stageSlotHalves);
        while (rConsume < rowNumCurLoop) {
            const uint32_t chunkRows = AscendC::Std::min(AscendC::Std::min(rowsPerChunk, rowNumCurLoop - rConsume),
                                                         qSBlockSize - tokenConsume);
            const uint32_t eventId = TREE_STAGE_RING_EVENT[ringConsume];
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventId);
            const auto staging = treeMaskUbTensor8[stageSlotHalves[ringConsume] * 2U];

            if (packedTile) {
                for (uint32_t i = 0; i < chunkRows; ++i) {
                    const uint32_t offset = sUbOffset + (rConsume + i) * columnNumRound;
                    AscendC::Select(lsUbTensor[offset], staging[i * stagePitch], lsUbTensor[offset],
                                    static_cast<uint8_t>(1), AscendC::BinaryRepeatParams{});
                }
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::SetMaskCount();
                AscendC::SetVectorMask<half, AscendC::MaskMode::COUNTER>(columnNumRound);
                for (uint32_t i = 0; i < chunkRows; ++i) {
                    AscendC::Cast<half, uint8_t>(treeCastUbTensor, staging[i * copyBytes],
                                                 AscendC::RoundMode::CAST_NONE, columnNumRound);
                    FA3_TREE_COMPARE_SCALAR<half, uint8_t, false>(
                        treeBitsUbTensor[i * TREE_BITS_SLOT_STRIDE], treeCastUbTensor, static_cast<half>(0),
                        AscendC::CMPMODE::EQ, AscendC::MASK_PLACEHOLDER, static_cast<uint8_t>(compareRepeats),
                        AscendC::UnaryRepeatParams{});
                }
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::SetMaskCount();
                AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(columnNumRound);
                for (uint32_t i = 0; i < chunkRows; ++i) {
                    const uint32_t offset = sUbOffset + rConsume * columnNumRound + i * columnNumRound;
                    AscendC::Select(lsUbTensor[offset], treeBitsUbTensor[i * TREE_BITS_SLOT_STRIDE], lsUbTensor[offset],
                                    static_cast<uint8_t>(1), AscendC::BinaryRepeatParams{});
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventId);
            AscendC::PipeBarrier<PIPE_V>();
            rConsume += chunkRows;
            tokenConsume += chunkRows;
            if (tokenConsume >= qSBlockSize) {
                tokenConsume = 0;
            }
            ringConsume = (ringConsume + 1U) % TREE_STAGE_RING_DEPTH;
            TreeMaskStageChunk(stageGM, rIssue, tokenIssue, ringIssue, rowNumCurLoop, rowsPerChunk, qSBlockSize,
                               maskTokenBase, stageColBase, stageRowStride, copyBytes, copyBlocks, dstStrideBlocks,
                               stageSlotHalves);
        }
        AscendC::SetMaskNorm();
        AscendC::ResetMask();
        AscendC::PipeBarrier<PIPE_V>();
    }

    Core core_;
    AscendC::LocalTensor<uint8_t> treeMaskUbTensor8;
    AscendC::LocalTensor<half> treeCastUbTensor;
    AscendC::LocalTensor<uint8_t> treeBitsUbTensor;
    AscendC::LocalTensor<float> treeSelectUbTensor;
    AscendC::LocalTensor<float> lsUbTensor;
    AscendC::LocalTensor<float> gmUbTensor;
    AscendC::LocalTensor<float> tvUbTensor;
    AscendC::LocalTensor<float> glUbTensor;
};

} // namespace Catlass::Epilogue::Block

#undef FA3_TREE_COMPARE_SCALAR
