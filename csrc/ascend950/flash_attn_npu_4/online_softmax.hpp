/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 */

#ifndef EPILOGUE_BLOCK_BLOCK_EPILOGUE_FLASH_ATTENTION_SOFTMAX_HIGH_PREC_HPP_T
#define EPILOGUE_BLOCK_BLOCK_EPILOGUE_FLASH_ATTENTION_SOFTMAX_HIGH_PREC_HPP_T

#include <limits>

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "fa_block.h"
#include "fwd_resource_plan.h"
#include "kernel_common.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"

namespace Catlass::Epilogue::Block {

template <class OutputType_, class LayoutS_, class MaskType_, class TileCopy_, bool HAS_SOFTCAP_>
class BlockEpilogue<EpilogueFAOnlineSoftmaxT<HAS_SOFTCAP_>, OutputType_, Gemm::GemmType<float, LayoutS_>, MaskType_,
                    TileCopy_> {
  public:
    using DispatchPolicy = EpilogueFAOnlineSoftmaxT<HAS_SOFTCAP_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementOutput = typename OutputType_::Element;
    using ElementInput = float;
    using ElementMask = typename MaskType_::Element;
    using TileCopy = TileCopy_;

    using LayoutOutput = typename OutputType_::Layout;
    using LayoutInput = LayoutS_;
    using LayoutMask = typename MaskType_::Layout;

    using CopyGmToUbMask = typename TileCopy::CopyGmToUbMask;

    static constexpr uint32_t BLOCK_SIZE_IN_BYTE = 32;
    static constexpr uint32_t REPEAT_SIZE_IN_BYTE = 256;
    static constexpr uint32_t FLOAT_BLOCK_SIZE = 8;
    static constexpr uint32_t FLOAT_VECTOR_SIZE = 64;
    static constexpr uint32_t HALF_VECTOR_SIZE = 128;
    static constexpr uint32_t BLOCK_SIZE = 16;
    static constexpr uint32_t UB_UINT8_VECTOR_SIZE = 1024;
    static constexpr uint32_t UB_UINT8_BLOCK_SIZE = 32768;
    static constexpr uint32_t VECTOR_SIZE = 128;
    static constexpr uint32_t MAX_UB_S_ELEM_NUM = 8192;
    static constexpr uint32_t MAX_UB_P_ELEM_NUM = 8320;
    static constexpr uint32_t DM_UB_GLOBAL_ELEM_NUM = 64;
    // Per in-flight tile: one 32B block holding min(dm) of that tile.  dm[r] is
    // exp(lastMax[r] - nowMax[r]) in (0, 1], so min(dm) == 1 exactly when the
    // delayed rescale degenerates into go += lo.  Reducing here (where dm is
    // already in a register) keeps the reduction off the rescale critical path.
    static constexpr uint32_t SKIP_UB_SLOT_ELEM_NUM = 8;
    static constexpr uint32_t ELE_NUM_PER_C0 = 16;

    static constexpr uint32_t REDUCE_UB_SIZE = 1024;
    static constexpr uint32_t ROW_OPS_SPEC_MASK_32 = 32;
    static constexpr uint32_t ROW_OPS_SPEC_MASK_8 = 8;
    static constexpr uint32_t ROW_OPS_SPEC_MASK_4 = 4;
    static constexpr uint32_t ROW_OPS_SPEC_MASK_2 = 2;
    static constexpr uint32_t MAX_ROW_NUM_SUB_CORE = 256;
    static constexpr int64_t UB_FLOAT_LINE_SIZE = 64;

    static constexpr uint32_t SPLIT_COL_IDX_2 = 2;
    static constexpr uint32_t SPLIT_COL_IDX_3 = 3;
    static constexpr ElementInput MIN_VALUE = -std::numeric_limits<float>::max();
    static constexpr uint32_t HALF_REP_SIZE = 128;
    static constexpr uint32_t FLOAT_REP_SIZE = 64;
    static constexpr uint32_t BLOCK_REP_SIZE = 8;
    static constexpr uint32_t REPEAT_STRIDE = 1;
    static constexpr uint32_t C0_NUM_PER_FRACTAL = 16;
    static constexpr uint32_t SM_ROW_MAX_ELEM_NUM = 64;
    static constexpr uint32_t SM_COL_MAX_ELEM_NUM = 256;

    __aicore__ inline BlockEpilogue(Arch::Resource<ArchTag>& resource, float scaleValue_, float softcapValue_,
                                    bool useRescaleThreshold = true, bool trackMin = true)
        : useRescaleThreshold_(useRescaleThreshold), trackRescale(trackMin)
    {
        // Allocate UB space
        constexpr uint32_t LS_UB_TENSOR_OFFSET = 0;
        constexpr uint32_t LP_UB_TENSOR_OFFSET = 2 * UB_UINT8_BLOCK_SIZE;

        constexpr uint32_t LM_UB_TENSOR_OFFSET = 7 * UB_UINT8_BLOCK_SIZE;
        // lm/gm/gl are per-task row statistics: with cross-task pipelining a
        // later task may already be filling its slot while the delayed rescale
        // of an earlier tile still reads the previous one.
        constexpr uint32_t GM_UB_TENSOR_OFFSET = LM_UB_TENSOR_OFFSET + fa950_stats::STATS_BYTES;
        constexpr uint32_t DM_UB_TENSOR_OFFSET = GM_UB_TENSOR_OFFSET + fa950_stats::STATS_BYTES;
        constexpr uint32_t SKIP_UB_TENSOR_OFFSET = DM_UB_TENSOR_OFFSET + 3 * 64 * sizeof(float);
        constexpr uint32_t LL_UB_TENSOR_OFFSET = SKIP_UB_TENSOR_OFFSET + 3 * SKIP_UB_SLOT_ELEM_NUM * sizeof(float);
        constexpr uint32_t GL_UB_TENSOR_OFFSET = LL_UB_TENSOR_OFFSET + 64 * sizeof(float);

        subBlockIdx_ = AscendC::GetSubBlockIdx();

        scaleValue = static_cast<ElementInput>(scaleValue_);
        softcapValue = static_cast<ElementInput>(softcapValue_);

        lsUbTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(LS_UB_TENSOR_OFFSET);
        lpUbTensor = resource.ubBuf.template GetBufferByByte<ElementOutput>(LP_UB_TENSOR_OFFSET);
        gmUbTensor = resource.ubBuf.template GetBufferByByte<float>(0);
        glUbTensor = resource.ubBuf.template GetBufferByByte<float>(0);
        dmUbTensor = resource.ubBuf.template GetBufferByByte<float>(DM_UB_TENSOR_OFFSET);
        lmUbTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(0);
        llUbTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(LL_UB_TENSOR_OFFSET);
        skipUbTensor = resource.ubBuf.template GetBufferByByte<float>(SKIP_UB_TENSOR_OFFSET);
        // Slots keep their own element size (lm is ElementInput, gm/gl float),
        // so their byte pitches differ; store absolute byte offsets.
        for (uint32_t i = 0; i < fa950_stats::STATS_TASK_STAGES; ++i) {
            lmSlotByteOff_[i] = LM_UB_TENSOR_OFFSET + i * fa950_stats::STATS_SLOT_ELEM_NUM * sizeof(ElementInput);
            gmSlotByteOff_[i] = GM_UB_TENSOR_OFFSET + i * fa950_stats::STATS_SLOT_BYTES;
            glSlotByteOff_[i] = GL_UB_TENSOR_OFFSET + i * fa950_stats::STATS_SLOT_BYTES;
        }
        SetStatsSlot(0U);
    }

    __aicore__ inline ~BlockEpilogue() {}

    template <class Resource>
    __aicore__ inline BlockEpilogue(Resource& resource, const fa950_plan::UbPlan& ub, float scale, float softcap,
                                    bool useRescaleThreshold, bool trackMin = true)
        : useRescaleThreshold_(useRescaleThreshold), trackRescale(trackMin)
    {
        subBlockIdx_ = AscendC::GetSubBlockIdx();
        scaleValue = scale;
        softcapValue = softcap;
        pStages_ = ub.pStages;
        lsUbTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(ub.s);
        lpUbTensor = resource.ubBuf.template GetBufferByByte<ElementOutput>(ub.p);
        dmUbTensor = resource.ubBuf.template GetBufferByByte<float>(ub.dm);
        llUbTensor = resource.ubBuf.template GetBufferByByte<float>(ub.ll);
        // The resource-aware plan reserves only one statistics slot inside
        // its packed layout. Keep the other in-flight tasks in its UB tail,
        // selected through byte offsets from the UB base (see the member docs).
        lmUbTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(0);
        gmUbTensor = resource.ubBuf.template GetBufferByByte<float>(0);
        glUbTensor = resource.ubBuf.template GetBufferByByte<float>(0);
        lmSlotByteOff_[0] = ub.lm;
        gmSlotByteOff_[0] = ub.gm;
        glSlotByteOff_[0] = ub.gl;
        for (uint32_t i = 1; i < fa950_stats::STATS_TASK_STAGES; ++i) {
            uint32_t off = ub.total + (i - 1U) * 3U * fa950_stats::STATS_SLOT_BYTES;
            lmSlotByteOff_[i] = off;
            gmSlotByteOff_[i] = off + fa950_stats::STATS_SLOT_BYTES;
            glSlotByteOff_[i] = off + 2U * fa950_stats::STATS_SLOT_BYTES;
        }
        SetStatsSlot(0U);
        // Share the UB tail with rescale: the three extra task statistics slots
        // precede the three per-tile min(dm) slots.
        skipUbTensor = resource.ubBuf.template GetBufferByByte<float>(
            ub.total + (fa950_stats::STATS_TASK_STAGES - 1U) * 3U * fa950_stats::STATS_SLOT_BYTES);
    }

    // Use the statistics of the task that owns the current tile. Only the byte
    // offsets move: the UB layout keeps slot 0 in the packed plan and slots
    // 1..3 in the tail.
    __aicore__ inline void SetStatsSlot(uint32_t slot)
    {
        lmByteOff_ = lmSlotByteOff_[slot];
        gmByteOff_ = gmSlotByteOff_[slot];
        glByteOff_ = glSlotByteOff_[slot];
    }

    uint32_t segmentRows_ = 0U;
    __aicore__ inline void SetSegmentRows(uint32_t rows)
    {
        segmentRows_ = rows;
    }

    template <class TensorDst, class TensorSrc>
    __aicore__ inline void CopyPUbToPL1(TensorDst const& dstTensor, TensorSrc const& srcTensor, uint32_t m)
    {
        if (segmentRows_ != 0U) {
            const uint32_t rowStart = tla::get<0>(dstTensor.coord());
            const uint32_t cols = tla::get<1>(srcTensor.originShape());
            const uint32_t colBlocks = (cols + 15U) / 16U;
            const uint32_t srcPitch = tla::get<1, 1>(srcTensor.stride());
            const uint32_t paddedRows = RoundUp(segmentRows_, 16U);
            uint32_t copied = 0U;
            while (copied < m) {
                const uint32_t row = rowStart + copied;
                const uint32_t segment = row / segmentRows_;
                const uint32_t inSegment = row % segmentRows_;
                const uint32_t count = AscendC::Std::min(m - copied, segmentRows_ - inSegment);
                AscendC::DataCopyParams params;
                params.blockCount = colBlocks;
                params.blockLen = count;
                params.srcStride = srcPitch / 16U - count + 1U;
                params.dstStride = paddedRows - count;
                // P is zN: each row in a 16-column stripe occupies 32 bytes.
                AscendC::DataCopy(dstTensor.data()[segment * paddedRows * colBlocks * 16U + inSegment * 16U],
                                  srcTensor.data()[copied * 16U], params);
                copied += count;
            }
            return;
        }
        const uint32_t blockCount = tla::get<1, 1>(srcTensor.shape());
        const uint32_t blockLen = tla::get<0, 0>(srcTensor.shape()) * tla::get<0, 1>(srcTensor.shape());
        const uint32_t dstOuterStrideCol = tla::get<1, 1>(dstTensor.stride());

        AscendC::DataCopyParams repeatParams;

        repeatParams.blockCount = blockCount;
        repeatParams.blockLen = m;
        repeatParams.srcStride = tla::get<1, 1>(srcTensor.stride()) / ELE_NUM_PER_C0 - m + 1;
        repeatParams.dstStride = tla::get<1, 1>(dstTensor.stride()) / ELE_NUM_PER_C0 - m;

        auto dstOffset = dstTensor.layout()(dstTensor.coord());
        auto srcOffset = srcTensor.layout()(srcTensor.coord());

        AscendC::DataCopy(dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], repeatParams);
    }

    template <uint32_t MODE, pipe_t PIPE>
    __aicore__ inline void SetCrossCoreSync(Arch::CrossCoreFlag& crossCoreFlag)
    {
        // in mode 4, AIC set for 2 AIVs seperately
        if constexpr (MODE == 4U) {
            Arch::CrossCoreSetFlag<MODE, PIPE>(crossCoreFlag);
        }
    }

    template <uint32_t MODE, pipe_t PIPE>
    __aicore__ inline void WaitCrossCoreSync(Arch::CrossCoreFlag& crossCoreFlag)
    {
        // in mode 4, AIC wait for 2 AIVs seperately
        if constexpr (MODE == 4U) {
            Arch::CrossCoreWaitFlag<MODE, PIPE>(crossCoreFlag);
        }
    }

    template <class TensorP>
    __aicore__ inline void operator()(TensorP& l1PTensorTla, GemmCoord actualBlockShape, uint32_t isFirstKvSTile,
                                      uint32_t ubSBufId, uint32_t l1PBufId, Arch::CrossCoreFlag qkReadyFlag,
                                      Arch::CrossCoreFlag softmaxReadyFlag, uint32_t qSBlockSize, uint32_t qNBlockSize)
    {
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();
        uint32_t totalRows = qSBlockSize * qNBlockSize;
        uint32_t splitRows = (totalRows + 8U - 1U) / 8U * 8U / subBlockNum;
        uint32_t firstSubBlockRows = splitRows < totalRows ? splitRows : totalRows;
        uint32_t rowStart = subBlockIdx == 0U ? 0U : firstSubBlockRows;
        uint32_t m = subBlockIdx == 0U ? firstSubBlockRows : (totalRows > splitRows ? totalRows - splitRows : 0U);
        if (m == 0) {
            WaitCrossCoreSync<4, PIPE_V>(qkReadyFlag);
            SetCrossCoreSync<4, PIPE_V>(qkReadyFlag);
            WaitCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);
            SetCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);
            return;
        }
        uint32_t n = actualBlockShape.n();
        uint16_t mRound = RoundUp(m, C0_NUM_PER_FRACTAL);
        uint16_t nRound = RoundUp(n, ELE_NUM_PER_C0);
        uint32_t blockStride = mRound + 1;
        constexpr int16_t vlSize = static_cast<int16_t>(AscendC::GetVecLen() / sizeof(ElementInput));
        int16_t nLoops = AscendC::CeilDivision(n, vlSize) - 1;
        uint32_t tailN = (n - 1) % vlSize + 1;
        int16_t mLoops = AscendC::CeilDivision(m, vlSize) - 1;
        uint32_t tailM = (m - 1) % vlSize + 1;
        uint32_t nPadding = (tailN + BLOCK_SIZE_IN_BYTE - 1) / BLOCK_SIZE_IN_BYTE * BLOCK_SIZE_IN_BYTE;
        // D512 keeps one P UB slot with a fixed copy event; the legacy path
        // rotates P with the Score slot. Score slots keep rotating either way.
        uint32_t pSlot = pStages_ == 1U ? 0U : ubSBufId;
        uint32_t pCopyEventId = pStages_ == 1U ? 3U : ubSBufId + 2U;
        __ubuf__ ElementOutput* pAddr = (__ubuf__ ElementOutput*)lpUbTensor[pSlot * MAX_UB_P_ELEM_NUM].GetPhyAddr();
        __ubuf__ ElementInput* sAddr = (__ubuf__ ElementInput*)lsUbTensor[ubSBufId * MAX_UB_S_ELEM_NUM].GetPhyAddr();
        __ubuf__ float* lastMaxAddr = (__ubuf__ float*)GmAddr();
        __ubuf__ float* lastMaxStartAddr = (__ubuf__ float*)GmAddr();
        __ubuf__ float* lastSumAddr = (__ubuf__ float*)GlAddr();
        __ubuf__ ElementInput* nowMaxAddr = (__ubuf__ float*)LmAddr();
        __ubuf__ ElementInput* nowMaxStartAddr = (__ubuf__ float*)LmAddr();
        __ubuf__ ElementInput* nowSumAddr = (__ubuf__ float*)llUbTensor.GetPhyAddr();
        __ubuf__ float* expSkipUbAddr = (__ubuf__ float*)skipUbTensor[l1PBufId * SKIP_UB_SLOT_ELEM_NUM].GetPhyAddr();
        __ubuf__ float* expMaxUbAddr = (__ubuf__ float*)dmUbTensor[l1PBufId * DM_UB_GLOBAL_ELEM_NUM].GetPhyAddr();
        // wait QK Fixpipe finsh
        WaitCrossCoreSync<4, PIPE_V>(qkReadyFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(pCopyEventId);
        if (isFirstKvSTile) {
            if (n > 64) {
                ComputeScaleAndMax<ElementInput, ElementOutput, false>(
                    sAddr, lastMaxAddr, lastMaxStartAddr, lastMaxStartAddr, pAddr, lastSumAddr, m, nLoops, tailN,
                    nPadding, scaleValue, softcapValue, 128, blockStride, nRound);
            } else {
                ComputeScaleAndMax64<ElementInput, ElementOutput, false>(
                    sAddr, lastMaxAddr, lastMaxStartAddr, lastMaxStartAddr, pAddr, lastSumAddr, m, nLoops, tailN,
                    nPadding, scaleValue, softcapValue, 128, blockStride, nRound);
            }
        } else {
            if (n > 64) {
                ComputeScaleAndMax<ElementInput, ElementOutput, true>(
                    sAddr, nowMaxAddr, nowMaxStartAddr, lastMaxStartAddr, pAddr, nowSumAddr, m, nLoops, tailN, nPadding,
                    scaleValue, softcapValue, 128, blockStride, nRound, useRescaleThreshold_);
            } else {
                ComputeScaleAndMax64<ElementInput, ElementOutput, true>(
                    sAddr, nowMaxAddr, nowMaxStartAddr, lastMaxStartAddr, pAddr, nowSumAddr, m, nLoops, tailN, nPadding,
                    scaleValue, softcapValue, 128, blockStride, nRound, useRescaleThreshold_);
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ubSBufId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ubSBufId);
        SetCrossCoreSync<4, PIPE_V>(qkReadyFlag);

        auto ubPLayoutTla = tla::MakeLayout<ElementOutput, LayoutOutput>(mRound, nRound);
        auto ubPTensorTla = tla::MakeTensor(lpUbTensor[pSlot * MAX_UB_P_ELEM_NUM], ubPLayoutTla, Arch::PositionUB{});
        auto ubPTensorTlaTile = GetTile(ubPTensorTla, tla::MakeCoord(0, 0), tla::MakeShape(m, n));
        auto l1PTensorTlaTile = GetTile(l1PTensorTla, tla::MakeCoord(rowStart, 0), tla::MakeShape(m, n));
        WaitCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);

        CopyPUbToPL1(l1PTensorTlaTile, ubPTensorTlaTile, m);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(pCopyEventId);
        // crossCoreSync after PIPE_MTE1 move
        SetCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);
        if (!isFirstKvSTile) {
            UpdateExpSumAndExpMax<ElementInput>(lastSumAddr, expMaxUbAddr, lastMaxAddr, nowSumAddr, nowMaxAddr, mLoops,
                                                tailM, expSkipUbAddr, trackRescale);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    // D512 positional causal/SWA visibility: Q/K positions are compared in
    // registers, so no mask GM read and no mask UB handle exist on this path.
    // qTileCenterStart is the bottom-right aligned center of the tile's first
    // logical row; kvSStartIdx is this KV tile's first column. qRow advances
    // with wraparound at qSBlockSize so merged GQA tail heads reuse the same
    // per-token center sequence. Window bounds are normalized to the effective
    // lengths by the caller. This operator only runs with a single-slot P plan.
    template <bool IsSwa = false, class TensorP>
    __aicore__ inline void RunPositionalD512(TensorP& l1PTensorTla, GemmCoord actualBlockShape, uint32_t isFirstKvSTile,
                                             uint32_t ubSBufId, uint32_t l1PBufId, Arch::CrossCoreFlag qkReadyFlag,
                                             Arch::CrossCoreFlag softmaxReadyFlag, int32_t qTileCenterStart,
                                             uint32_t kvSStartIdx, uint32_t qSBlockSize, uint32_t qNBlockSize,
                                             int32_t windowLeft = 0, int32_t windowRight = 0)
    {
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();
        uint32_t totalRows = qSBlockSize * qNBlockSize;
        uint32_t splitRows = (totalRows + 8U - 1U) / 8U * 8U / subBlockNum;
        uint32_t firstSubBlockRows = splitRows < totalRows ? splitRows : totalRows;
        uint32_t rowStart = subBlockIdx == 0U ? 0U : firstSubBlockRows;
        uint32_t m = subBlockIdx == 0U ? firstSubBlockRows : (totalRows > splitRows ? totalRows - splitRows : 0U);
        if (m == 0) {
            WaitCrossCoreSync<4, PIPE_V>(qkReadyFlag);
            SetCrossCoreSync<4, PIPE_V>(qkReadyFlag);
            WaitCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);
            SetCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);
            return;
        }
        uint32_t n = actualBlockShape.n();
        uint16_t mRound = RoundUp(m, C0_NUM_PER_FRACTAL);
        uint16_t nRound = RoundUp(n, ELE_NUM_PER_C0);
        uint32_t blockStride = mRound + 1;
        constexpr int16_t vlSize = static_cast<int16_t>(AscendC::GetVecLen() / sizeof(ElementInput));
        uint32_t tailN = (n - 1) % vlSize + 1;
        int16_t mLoops = AscendC::CeilDivision(m, vlSize) - 1;
        uint32_t tailM = (m - 1) % vlSize + 1;

        // Single P UB slot with a fixed copy event, decoupled from the
        // rotating Score slot (D512 plan).
        constexpr uint32_t P_SLOT = 0U;
        constexpr uint32_t P_COPY_EVENT = 3U;
        __ubuf__ ElementOutput* pAddr = (__ubuf__ ElementOutput*)lpUbTensor[P_SLOT * MAX_UB_P_ELEM_NUM].GetPhyAddr();
        __ubuf__ ElementInput* sAddr = (__ubuf__ ElementInput*)lsUbTensor[ubSBufId * MAX_UB_S_ELEM_NUM].GetPhyAddr();
        __ubuf__ float* lastMaxAddr = (__ubuf__ float*)GmAddr();
        __ubuf__ float* lastMaxStartAddr = (__ubuf__ float*)GmAddr();
        __ubuf__ float* lastSumAddr = (__ubuf__ float*)GlAddr();
        __ubuf__ ElementInput* nowMaxAddr = (__ubuf__ float*)LmAddr();
        __ubuf__ ElementInput* nowSumAddr = (__ubuf__ float*)llUbTensor.GetPhyAddr();
        __ubuf__ float* expSkipUbAddr = (__ubuf__ float*)skipUbTensor[l1PBufId * SKIP_UB_SLOT_ELEM_NUM].GetPhyAddr();
        __ubuf__ float* expMaxUbAddr = (__ubuf__ float*)dmUbTensor[l1PBufId * DM_UB_GLOBAL_ELEM_NUM].GetPhyAddr();
        WaitCrossCoreSync<4, PIPE_V>(qkReadyFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(P_COPY_EVENT);
        if (isFirstKvSTile) {
            if (n > 64) {
                ComputeScaleAndMaxPositions<ElementInput, ElementOutput, false, IsSwa>(
                    sAddr, lastMaxAddr, lastMaxStartAddr, pAddr, lastSumAddr, m, tailN, scaleValue, softcapValue,
                    blockStride, qTileCenterStart, kvSStartIdx, rowStart % qSBlockSize, qSBlockSize, windowLeft,
                    windowRight);
            } else {
                ComputeScaleAndMaxPositions64<ElementInput, ElementOutput, false, IsSwa>(
                    sAddr, lastMaxAddr, lastMaxStartAddr, pAddr, lastSumAddr, m, tailN, scaleValue, softcapValue,
                    blockStride, qTileCenterStart, kvSStartIdx, rowStart % qSBlockSize, qSBlockSize, windowLeft,
                    windowRight);
            }
        } else {
            if (n > 64) {
                ComputeScaleAndMaxPositions<ElementInput, ElementOutput, true, IsSwa>(
                    sAddr, nowMaxAddr, lastMaxStartAddr, pAddr, nowSumAddr, m, tailN, scaleValue, softcapValue,
                    blockStride, qTileCenterStart, kvSStartIdx, rowStart % qSBlockSize, qSBlockSize, windowLeft,
                    windowRight);
            } else {
                ComputeScaleAndMaxPositions64<ElementInput, ElementOutput, true, IsSwa>(
                    sAddr, nowMaxAddr, lastMaxStartAddr, pAddr, nowSumAddr, m, tailN, scaleValue, softcapValue,
                    blockStride, qTileCenterStart, kvSStartIdx, rowStart % qSBlockSize, qSBlockSize, windowLeft,
                    windowRight);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ubSBufId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ubSBufId);
        SetCrossCoreSync<4, PIPE_V>(qkReadyFlag);

        auto ubPLayoutTla = tla::MakeLayout<ElementOutput, LayoutOutput>(mRound, nRound);
        auto ubPTensorTla = tla::MakeTensor(lpUbTensor[P_SLOT * MAX_UB_P_ELEM_NUM], ubPLayoutTla, Arch::PositionUB{});
        auto ubPTensorTlaTile = GetTile(ubPTensorTla, tla::MakeCoord(0, 0), tla::MakeShape(m, n));
        auto l1PTensorTlaTile = GetTile(l1PTensorTla, tla::MakeCoord(rowStart, 0), tla::MakeShape(m, n));
        WaitCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);

        CopyPUbToPL1(l1PTensorTlaTile, ubPTensorTlaTile, m);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(P_COPY_EVENT);
        // crossCoreSync after PIPE_MTE1 move
        SetCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);
        if (!isFirstKvSTile) {
            UpdateExpSumAndExpMax<ElementInput>(lastSumAddr, expMaxUbAddr, lastMaxAddr, nowSumAddr, nowMaxAddr, mLoops,
                                                tailM, expSkipUbAddr, trackRescale);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    template <bool IsCausal, class TensorP>
    __aicore__ inline void RunDn(TensorP& l1PTensorTla, GemmCoord actualBlockShape, uint32_t isFirstKvSTile,
                                 uint32_t ubSBufId, uint32_t l1PBufId, Arch::CrossCoreFlag qkReadyFlag,
                                 Arch::CrossCoreFlag softmaxReadyFlag, uint32_t qSBlockSize, uint32_t qNBlockSize,
                                 int32_t qTileCenterStart, uint32_t kvSStartIdx)
    {
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();
        uint32_t totalRows = qSBlockSize * qNBlockSize;
        uint32_t splitRows = (totalRows + 32U - 1U) / 32U * 32U / subBlockNum;
        uint32_t firstSubBlockRows = splitRows < totalRows ? splitRows : totalRows;
        uint32_t rowStart = subBlockIdx == 0U ? 0U : firstSubBlockRows;
        uint32_t n = subBlockIdx == 0U ? firstSubBlockRows : (totalRows > splitRows ? totalRows - splitRows : 0U);
        if (n == 0) {
            WaitCrossCoreSync<4, PIPE_V>(qkReadyFlag);
            SetCrossCoreSync<4, PIPE_V>(qkReadyFlag);
            WaitCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);
            SetCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);
            return;
        }
        uint32_t m = actualBlockShape.n();
        uint16_t mRound = RoundUp(m, C0_NUM_PER_FRACTAL);
        uint16_t nRound = RoundUp(n, ELE_NUM_PER_C0);
        uint32_t blockStride = mRound / 2 + 1;
        constexpr int16_t vlSize = static_cast<int16_t>(AscendC::GetVecLen() / sizeof(ElementInput));
        int16_t nLoops = AscendC::CeilDivision(n, vlSize) - 1;
        uint32_t tailN = (n - 1) % vlSize + 1;
        int16_t mLoops = AscendC::CeilDivision(m, vlSize) - 1;
        uint32_t tailM = (m - 1) % vlSize + 1;
        uint32_t nPadding = (tailN + BLOCK_SIZE_IN_BYTE - 1) / BLOCK_SIZE_IN_BYTE * BLOCK_SIZE_IN_BYTE;
        __ubuf__ ElementOutput* pAddr = (__ubuf__ ElementOutput*)lpUbTensor[ubSBufId * MAX_UB_P_ELEM_NUM].GetPhyAddr();
        __ubuf__ ElementInput* sAddr = (__ubuf__ ElementInput*)lsUbTensor[ubSBufId * MAX_UB_S_ELEM_NUM].GetPhyAddr();
        __ubuf__ float* lastMaxAddr = (__ubuf__ float*)GmAddr();
        __ubuf__ float* lastMaxStartAddr = (__ubuf__ float*)GmAddr();
        __ubuf__ float* lastSumAddr = (__ubuf__ float*)GlAddr();
        __ubuf__ ElementInput* nowMaxAddr = (__ubuf__ float*)LmAddr();
        __ubuf__ ElementInput* nowMaxStartAddr = (__ubuf__ float*)LmAddr();
        __ubuf__ ElementInput* nowSumAddr = (__ubuf__ float*)llUbTensor.GetPhyAddr();
        __ubuf__ float* expSkipUbAddr = (__ubuf__ float*)skipUbTensor[l1PBufId * SKIP_UB_SLOT_ELEM_NUM].GetPhyAddr();
        __ubuf__ float* expMaxUbAddr = (__ubuf__ float*)dmUbTensor[l1PBufId * DM_UB_GLOBAL_ELEM_NUM].GetPhyAddr();
        // wait QK Fixpipe finsh
        WaitCrossCoreSync<4, PIPE_V>(qkReadyFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ubSBufId + 2);

        const float dnThreshold = useRescaleThreshold_ && n >= SM_ROW_MAX_ELEM_NUM ? rescaleThreshold : 0.0f;
        // Full KV tiles need no runtime partition division or tail dispatch.
        if (m == 128U) {
            if (isFirstKvSTile) {
                ComputeScaleAndMaxDn<ElementInput, ElementOutput, false, MAligendTileNum::Four, IsCausal>(
                    sAddr, lastMaxAddr, lastMaxStartAddr, pAddr, lastSumAddr, 128, 128, tailN, 32, scaleValue,
                    softcapValue, 64, 65, nRound, expMaxUbAddr, lastSumAddr, dnThreshold, expSkipUbAddr, trackRescale,
                    qTileCenterStart, kvSStartIdx, rowStart, qSBlockSize);
            } else {
                ComputeScaleAndMaxDn<ElementInput, ElementOutput, true, MAligendTileNum::Four, IsCausal>(
                    sAddr, nowMaxAddr, lastMaxAddr, pAddr, nowSumAddr, 128, 128, tailN, 32, scaleValue, softcapValue,
                    64, 65, nRound, expMaxUbAddr, lastSumAddr, dnThreshold, expSkipUbAddr, trackRescale,
                    qTileCenterStart, kvSStartIdx, rowStart, qSBlockSize);
            }
        } else if constexpr (IsCausal) {
            // Causal path: always use the single-loop Four instantiation. The
            // q-position clamp masks padding rows (kvIdx > valid tail), so the
            // whole mRound range is covered by the first loop.
            const uint32_t mFirstTile = mRound / 4;
            if (isFirstKvSTile) {
                ComputeScaleAndMaxDn<ElementInput, ElementOutput, false, MAligendTileNum::Four, true>(
                    sAddr, lastMaxAddr, lastMaxStartAddr, pAddr, lastSumAddr, mRound, m, tailN, mFirstTile,
                    scaleValue, softcapValue, 64, blockStride, nRound, expMaxUbAddr, lastSumAddr, dnThreshold,
                    expSkipUbAddr, trackRescale, qTileCenterStart, kvSStartIdx, rowStart, qSBlockSize);
            } else {
                ComputeScaleAndMaxDn<ElementInput, ElementOutput, true, MAligendTileNum::Four, true>(
                    sAddr, nowMaxAddr, lastMaxAddr, pAddr, nowSumAddr, mRound, m, tailN, mFirstTile, scaleValue,
                    softcapValue, 64, blockStride, nRound, expMaxUbAddr, lastSumAddr, dnThreshold, expSkipUbAddr,
                    trackRescale, qTileCenterStart, kvSStartIdx, rowStart, qSBlockSize);
            }
        } else {
            uint32_t mAligendTile = mRound / 4;
            uint32_t mFirstTile = m % mAligendTile;
            uint32_t mAligned16TileNum = m / mAligendTile;
            if (mAligned16TileNum == 4) {
                mFirstTile = mAligendTile;
            }
            if (isFirstKvSTile) {
                if (mAligned16TileNum == 0) {
                    ComputeScaleAndMaxDn<ElementInput, ElementOutput, false, MAligendTileNum::Zero, IsCausal>(
                        sAddr, lastMaxAddr, lastMaxStartAddr, pAddr, lastSumAddr, mRound, m, tailN, mFirstTile,
                        scaleValue, softcapValue, 64, blockStride, nRound, expMaxUbAddr, lastSumAddr, dnThreshold,
                        expSkipUbAddr, trackRescale, qTileCenterStart, kvSStartIdx, rowStart, qSBlockSize);
                } else if (mAligned16TileNum == 1) {
                    ComputeScaleAndMaxDn<ElementInput, ElementOutput, false, MAligendTileNum::One, IsCausal>(
                        sAddr, lastMaxAddr, lastMaxStartAddr, pAddr, lastSumAddr, mRound, m, tailN, mFirstTile,
                        scaleValue, softcapValue, 64, blockStride, nRound, expMaxUbAddr, lastSumAddr, dnThreshold,
                        expSkipUbAddr, trackRescale, qTileCenterStart, kvSStartIdx, rowStart, qSBlockSize);
                } else if (mAligned16TileNum == 2) {
                    ComputeScaleAndMaxDn<ElementInput, ElementOutput, false, MAligendTileNum::Two, IsCausal>(
                        sAddr, lastMaxAddr, lastMaxStartAddr, pAddr, lastSumAddr, mRound, m, tailN, mFirstTile,
                        scaleValue, softcapValue, 64, blockStride, nRound, expMaxUbAddr, lastSumAddr, dnThreshold,
                        expSkipUbAddr, trackRescale, qTileCenterStart, kvSStartIdx, rowStart, qSBlockSize);
                } else if (mAligned16TileNum == 3) {
                    ComputeScaleAndMaxDn<ElementInput, ElementOutput, false, MAligendTileNum::Three, IsCausal>(
                        sAddr, lastMaxAddr, lastMaxStartAddr, pAddr, lastSumAddr, mRound, m, tailN, mFirstTile,
                        scaleValue, softcapValue, 64, blockStride, nRound, expMaxUbAddr, lastSumAddr, dnThreshold,
                        expSkipUbAddr, trackRescale, qTileCenterStart, kvSStartIdx, rowStart, qSBlockSize);
                } else {
                    ComputeScaleAndMaxDn<ElementInput, ElementOutput, false, MAligendTileNum::Four, IsCausal>(
                        sAddr, lastMaxAddr, lastMaxStartAddr, pAddr, lastSumAddr, mRound, m, tailN, mFirstTile,
                        scaleValue, softcapValue, 64, blockStride, nRound, expMaxUbAddr, lastSumAddr, dnThreshold,
                        expSkipUbAddr, trackRescale, qTileCenterStart, kvSStartIdx, rowStart, qSBlockSize);
                }
            } else {
                if (mAligned16TileNum == 0) {
                    ComputeScaleAndMaxDn<ElementInput, ElementOutput, true, MAligendTileNum::Zero, IsCausal>(
                        sAddr, nowMaxAddr, lastMaxAddr, pAddr, nowSumAddr, mRound, m, tailN, mFirstTile, scaleValue,
                        softcapValue, 64, blockStride, nRound, expMaxUbAddr, lastSumAddr, dnThreshold, expSkipUbAddr,
                        trackRescale, qTileCenterStart, kvSStartIdx, rowStart, qSBlockSize);
                } else if (mAligned16TileNum == 1) {
                    ComputeScaleAndMaxDn<ElementInput, ElementOutput, true, MAligendTileNum::One, IsCausal>(
                        sAddr, nowMaxAddr, lastMaxAddr, pAddr, nowSumAddr, mRound, m, tailN, mFirstTile, scaleValue,
                        softcapValue, 64, blockStride, nRound, expMaxUbAddr, lastSumAddr, dnThreshold, expSkipUbAddr,
                        trackRescale, qTileCenterStart, kvSStartIdx, rowStart, qSBlockSize);
                } else if (mAligned16TileNum == 2) {
                    ComputeScaleAndMaxDn<ElementInput, ElementOutput, true, MAligendTileNum::Two, IsCausal>(
                        sAddr, nowMaxAddr, lastMaxAddr, pAddr, nowSumAddr, mRound, m, tailN, mFirstTile, scaleValue,
                        softcapValue, 64, blockStride, nRound, expMaxUbAddr, lastSumAddr, dnThreshold, expSkipUbAddr,
                        trackRescale, qTileCenterStart, kvSStartIdx, rowStart, qSBlockSize);
                } else if (mAligned16TileNum == 3) {
                    ComputeScaleAndMaxDn<ElementInput, ElementOutput, true, MAligendTileNum::Three, IsCausal>(
                        sAddr, nowMaxAddr, lastMaxAddr, pAddr, nowSumAddr, mRound, m, tailN, mFirstTile, scaleValue,
                        softcapValue, 64, blockStride, nRound, expMaxUbAddr, lastSumAddr, dnThreshold, expSkipUbAddr,
                        trackRescale, qTileCenterStart, kvSStartIdx, rowStart, qSBlockSize);
                } else {
                    ComputeScaleAndMaxDn<ElementInput, ElementOutput, true, MAligendTileNum::Four, IsCausal>(
                        sAddr, nowMaxAddr, lastMaxAddr, pAddr, nowSumAddr, mRound, m, tailN, mFirstTile, scaleValue,
                        softcapValue, 64, blockStride, nRound, expMaxUbAddr, lastSumAddr, dnThreshold, expSkipUbAddr,
                        trackRescale, qTileCenterStart, kvSStartIdx, rowStart, qSBlockSize);
                }
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ubSBufId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ubSBufId);
        SetCrossCoreSync<4, PIPE_V>(qkReadyFlag);

        auto ubPLayoutTla = tla::MakeLayout<ElementOutput, LayoutOutput>(mRound, nRound);
        auto ubPTensorTla = tla::MakeTensor(lpUbTensor[ubSBufId * MAX_UB_S_ELEM_NUM], ubPLayoutTla, Arch::PositionUB{});
        auto ubPTensorTlaTile = GetTile(ubPTensorTla, tla::MakeCoord(0, 0), tla::MakeShape(m, n));
        auto l1PTensorTlaTile = GetTile(l1PTensorTla, tla::MakeCoord(rowStart, 0), tla::MakeShape(m, n));
        WaitCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);

        AscendC::DataCopyParams dataCopyParams;
        dataCopyParams.blockCount = nRound / 16; // 分两次搬运
        dataCopyParams.blockLen = mRound / 2;
        dataCopyParams.srcStride = 1;
        dataCopyParams.dstStride = mRound / 2;
        DataCopy(l1PTensorTla.data()[mRound * rowStart], lpUbTensor[ubSBufId * MAX_UB_P_ELEM_NUM], dataCopyParams);
        DataCopy(l1PTensorTla.data()[mRound * 8 + mRound * rowStart],
                 lpUbTensor[ubSBufId * MAX_UB_P_ELEM_NUM + blockStride * 64], dataCopyParams);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ubSBufId + 2);
        // crossCoreSync after PIPE_MTE1 move
        SetCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);
    }

    template <class TensorP>
    __aicore__ inline void RunNonCausalDn(TensorP& l1PTensorTla, GemmCoord actualBlockShape, uint32_t isFirstKvSTile,
                                          uint32_t ubSBufId, uint32_t l1PBufId, Arch::CrossCoreFlag qkReadyFlag,
                                          Arch::CrossCoreFlag softmaxReadyFlag, uint32_t qSBlockSize,
                                          uint32_t qNBlockSize)
    {
        RunDn<false>(l1PTensorTla, actualBlockShape, isFirstKvSTile, ubSBufId, l1PBufId, qkReadyFlag,
                     softmaxReadyFlag, qSBlockSize, qNBlockSize, 0, 0);
    }

    template <class TensorP>
    __aicore__ inline void RunCausalDn(TensorP& l1PTensorTla, GemmCoord actualBlockShape, uint32_t isFirstKvSTile,
                                       uint32_t ubSBufId, uint32_t l1PBufId, Arch::CrossCoreFlag qkReadyFlag,
                                       Arch::CrossCoreFlag softmaxReadyFlag, uint32_t qSBlockSize,
                                       uint32_t qNBlockSize, int32_t qTileCenterStart, uint32_t kvSStartIdx)
    {
        RunDn<true>(l1PTensorTla, actualBlockShape, isFirstKvSTile, ubSBufId, l1PBufId, qkReadyFlag,
                    softmaxReadyFlag, qSBlockSize, qNBlockSize, qTileCenterStart, kvSStartIdx);
    }

    // Standard-width causal/SWA path: generate visibility from Q/K positions
    // in UB rather than staging a triangular matrix from GM.
    template <bool IsSwa = false, class TensorP>
    __aicore__ inline void operator()(TensorP& l1PTensorTla, GemmCoord actualBlockShape, uint32_t isFirstKvSTile,
                                      uint32_t ubSBufId, uint32_t l1PBufId, Arch::CrossCoreFlag qkReadyFlag,
                                      Arch::CrossCoreFlag softmaxReadyFlag, int32_t qTileCenterStart,
                                      uint32_t kvSStartIdx, uint32_t qSBlockSize, uint32_t qNBlockSize,
                                      uint32_t windowLeft = 0U, uint32_t windowRight = 0U)
    {
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();
        uint32_t totalRows = qSBlockSize * qNBlockSize;
        uint32_t splitRows = (totalRows + 8U - 1U) / 8U * 8U / subBlockNum;
        uint32_t firstSubBlockRows = splitRows < totalRows ? splitRows : totalRows;
        uint32_t rowStart = subBlockIdx == 0U ? 0U : firstSubBlockRows;
        uint32_t m = subBlockIdx == 0U ? firstSubBlockRows : (totalRows > splitRows ? totalRows - splitRows : 0U);
        if (m == 0) {
            WaitCrossCoreSync<4, PIPE_V>(qkReadyFlag);
            SetCrossCoreSync<4, PIPE_V>(qkReadyFlag);
            WaitCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);
            SetCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);
            return;
        }
        uint32_t n = actualBlockShape.n();
        uint16_t mRound = RoundUp(m, C0_NUM_PER_FRACTAL);
        uint16_t nRound = RoundUp(n, ELE_NUM_PER_C0);
        uint32_t blockStride = mRound + 1;
        constexpr int16_t vlSize = static_cast<int16_t>(AscendC::GetVecLen() / sizeof(ElementInput));
        int16_t nLoops = AscendC::CeilDivision(n, vlSize) - 1;
        uint32_t tailN = (n - 1) % vlSize + 1;
        int16_t mLoops = AscendC::CeilDivision(m, vlSize) - 1;
        uint32_t tailM = (m - 1) % vlSize + 1;
        uint32_t nPadding = (tailN + BLOCK_SIZE_IN_BYTE - 1) / BLOCK_SIZE_IN_BYTE * BLOCK_SIZE_IN_BYTE;

        __ubuf__ ElementOutput* pAddr = (__ubuf__ ElementOutput*)lpUbTensor[ubSBufId * MAX_UB_P_ELEM_NUM].GetPhyAddr();
        __ubuf__ ElementInput* sAddr = (__ubuf__ ElementInput*)lsUbTensor[ubSBufId * MAX_UB_S_ELEM_NUM].GetPhyAddr();
        __ubuf__ float* lastMaxAddr = (__ubuf__ float*)GmAddr();
        __ubuf__ float* lastMaxStartAddr = (__ubuf__ float*)GmAddr();
        __ubuf__ float* lastSumAddr = (__ubuf__ float*)GlAddr();
        __ubuf__ ElementInput* nowMaxAddr = (__ubuf__ float*)LmAddr();
        __ubuf__ ElementInput* nowMaxStartAddr = (__ubuf__ float*)LmAddr();
        __ubuf__ ElementInput* nowSumAddr = (__ubuf__ float*)llUbTensor.GetPhyAddr();
        __ubuf__ float* expSkipUbAddr = (__ubuf__ float*)skipUbTensor[l1PBufId * SKIP_UB_SLOT_ELEM_NUM].GetPhyAddr();
        __ubuf__ float* expMaxUbAddr = (__ubuf__ float*)dmUbTensor[l1PBufId * DM_UB_GLOBAL_ELEM_NUM].GetPhyAddr();
        // Row r of a head sees KV columns j <= qTileCenterStart + r; advance the
        // per-head row index so fused GQA segments wrap exactly like the mask did.
        uint32_t qRow = rowStart % qSBlockSize;
        // Match the unmasked online path: partial AIV tiles rescale directly.
        const float positionalThreshold = useRescaleThreshold_ && m >= SM_ROW_MAX_ELEM_NUM ? rescaleThreshold : 0.0f;

        // wait QK Fixpipe finsh
        WaitCrossCoreSync<4, PIPE_V>(qkReadyFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ubSBufId + 2);
        if (isFirstKvSTile) {
            if (n > 64) {
                ComputeScaleAndMaxCausalPos<ElementInput, ElementOutput, false, IsSwa>(
                    sAddr, lastMaxAddr, lastMaxStartAddr, lastMaxStartAddr, pAddr, lastSumAddr, m, nLoops, tailN,
                    nPadding, scaleValue, softcapValue, 128, blockStride, nRound, positionalThreshold, qTileCenterStart,
                    kvSStartIdx, qRow, qSBlockSize, windowLeft, windowRight);
            } else {
                ComputeScaleAndMaxCausalPos64<ElementInput, ElementOutput, false, IsSwa>(
                    sAddr, lastMaxAddr, lastMaxStartAddr, lastMaxStartAddr, pAddr, lastSumAddr, m, nLoops, tailN,
                    nPadding, scaleValue, softcapValue, 128, blockStride, nRound, positionalThreshold, qTileCenterStart,
                    kvSStartIdx, qRow, qSBlockSize, windowLeft, windowRight);
            }
        } else {
            if (n > 64) {
                ComputeScaleAndMaxCausalPos<ElementInput, ElementOutput, true, IsSwa>(
                    sAddr, nowMaxAddr, nowMaxStartAddr, lastMaxStartAddr, pAddr, nowSumAddr, m, nLoops, tailN, nPadding,
                    scaleValue, softcapValue, 128, blockStride, nRound, positionalThreshold, qTileCenterStart,
                    kvSStartIdx, qRow, qSBlockSize, windowLeft, windowRight);
            } else {
                ComputeScaleAndMaxCausalPos64<ElementInput, ElementOutput, true, IsSwa>(
                    sAddr, nowMaxAddr, nowMaxStartAddr, lastMaxStartAddr, pAddr, nowSumAddr, m, nLoops, tailN, nPadding,
                    scaleValue, softcapValue, 128, blockStride, nRound, positionalThreshold, qTileCenterStart,
                    kvSStartIdx, qRow, qSBlockSize, windowLeft, windowRight);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ubSBufId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ubSBufId);
        SetCrossCoreSync<4, PIPE_V>(qkReadyFlag);

        auto ubPLayoutTla = tla::MakeLayout<ElementOutput, LayoutOutput>(mRound, nRound);
        auto ubPTensorTla = tla::MakeTensor(lpUbTensor[ubSBufId * MAX_UB_P_ELEM_NUM], ubPLayoutTla, Arch::PositionUB{});
        auto ubPTensorTlaTile = GetTile(ubPTensorTla, tla::MakeCoord(0, 0), tla::MakeShape(m, n));
        auto l1PTensorTlaTile = GetTile(l1PTensorTla, tla::MakeCoord(rowStart, 0), tla::MakeShape(m, n));
        WaitCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);

        CopyPUbToPL1(l1PTensorTlaTile, ubPTensorTlaTile, m);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ubSBufId + 2);
        // crossCoreSync after PIPE_MTE1 move
        SetCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);
        if (!isFirstKvSTile) {
            UpdateExpSumAndExpMax<ElementInput>(lastSumAddr, expMaxUbAddr, lastMaxAddr, nowSumAddr, nowMaxAddr, mLoops,
                                                tailM, expSkipUbAddr, trackRescale);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

  private:
    ElementInput scaleValue;
    // Full AIV tiles can bypass O rescaling and use the FA4 frozen baseline.
    // Partial tiles use standard online max, matching their direct rescale.
    // Keep the fixed threshold inside VF instead of passing a scalar argument.
    static constexpr float rescaleThreshold = 4.0f;
    bool useRescaleThreshold_{true};
    ElementInput softcapValue;
    bool trackRescale{true};
    AscendC::LocalTensor<ElementInput> lsUbTensor;
    AscendC::LocalTensor<ElementOutput> lpUbTensor;
    AscendC::LocalTensor<float> gmUbTensor;
    AscendC::LocalTensor<float> glUbTensor;
    AscendC::LocalTensor<float> dmUbTensor;
    AscendC::LocalTensor<ElementInput> lmUbTensor;
    AscendC::LocalTensor<ElementInput> llUbTensor;
    // Byte offsets of the per-task statistics slots relative to the UB base of
    // each group. Keeping plain offsets (instead of an array of LocalTensor
    // objects) lets SetStatsSlot stay three integer stores: selecting a slot by
    // copying whole tensors made the AIV scalar path re-materialise three 96 B
    // descriptors per KV tile, which showed up as a forward-kernel regression.
    uint32_t lmSlotByteOff_[fa950_stats::STATS_TASK_STAGES];
    uint32_t gmSlotByteOff_[fa950_stats::STATS_TASK_STAGES];
    uint32_t glSlotByteOff_[fa950_stats::STATS_TASK_STAGES];
    uint32_t lmByteOff_ = 0U;
    uint32_t gmByteOff_ = 0U;
    uint32_t glByteOff_ = 0U;

    __aicore__ inline uint64_t LmAddr()
    {
        return lmUbTensor.GetPhyAddr() + lmByteOff_;
    }
    __aicore__ inline uint64_t GmAddr()
    {
        return gmUbTensor.GetPhyAddr() + gmByteOff_;
    }
    __aicore__ inline uint64_t GlAddr()
    {
        return glUbTensor.GetPhyAddr() + glByteOff_;
    }
    AscendC::LocalTensor<float> skipUbTensor;
    uint32_t subBlockIdx_;
    uint32_t pStages_ = fa950_plan::SCORE_STAGES;

    enum class MAligendTileNum {
        Zero = 0,
        One = 1,
        Two = 2,
        Three = 3,
        Four = 4
    };

    // Position-based causal softmax. qRow is the per-head row offset of this AIV;
    // advancing it with wraparound preserves fused GQA without a mask tensor.
    template <typename ElementS, typename ElementP, bool isUpdate, bool IsSwa>
    __simd_vf__ static inline void ComputeScaleAndMaxPositions(
        __ubuf__ ElementS* srcUb, __ubuf__ ElementS* newMaxUb, __ubuf__ ElementS* LastMaxUbStart,
        __ubuf__ ElementP* expUb, __ubuf__ ElementS* expSumUb, uint16_t m, uint32_t tailN, ElementInput dScale,
        ElementInput dSoftcap, uint32_t blockStride, int32_t qTileCenterStart, uint32_t kvSStartIdx, uint32_t qRow,
        uint32_t qSBlockSize, int32_t windowLeft, int32_t windowRight)
    {
        using namespace AscendC::MicroAPI;
        constexpr uint16_t S2BaseSize = 128;
        __ubuf__ ElementS* newMaxUbStart = newMaxUb;
        RegTensor<float> minVreg;
        RegTensor<float> srcVreg;
        RegTensor<float> srcVreg_unroll;
        RegTensor<float> srcVreg_mask;
        RegTensor<float> srcVreg_mask_unroll;
        RegTensor<float> srcVreg_unroll_new;
        RegTensor<float> maxSrcVreg;
        RegTensor<float> maxTmpVreg;
        RegTensor<float> maxBrcVreg;
        RegTensor<float> expEvenVreg;
        RegTensor<float> expOddVreg;
        RegTensor<float> expSumVreg;
        RegTensor<float> softcapVreg;
        UnalignRegForStore maxUreg;
        UnalignRegForStore expSumUreg;

        RegTensor<bfloat16_t> vreg_exp_even_bf16;
        RegTensor<bfloat16_t> vreg_exp_odd_bf16;
        RegTensor<bfloat16_t> vreg_exp_bf16;

        RegTensor<half> vreg_exp_even_f16;
        RegTensor<half> vreg_exp_odd_f16;
        RegTensor<half> vreg_exp_f16;

        MaskReg pregCompare;
        MaskReg pregCompare_unroll;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailN = UpdateMask<float>(tailN);
        MaskReg preg_all_b16 = CreateMask<half, MaskPattern::ALL>();

        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        RegTensor<int32_t> kvIndexVreg;
        Arange(kvIndexVreg, static_cast<int32_t>(kvSStartIdx));
        RegTensor<int32_t> kvIndexUnrollVreg;
        Adds(kvIndexUnrollVreg, kvIndexVreg, static_cast<int32_t>(FLOAT_REP_SIZE), pregFull);
        Duplicate(minVreg, MIN_VALUE);
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign(srcVreg, srcUb + i * S2BaseSize);
            LoadAlign(srcVreg_unroll, srcUb + i * S2BaseSize + FLOAT_REP_SIZE);

            Muls(srcVreg, srcVreg, dScale, pregFull);
            Muls(srcVreg_unroll, srcVreg_unroll, dScale, pregTailN);
            if constexpr (HAS_SOFTCAP_) {
                ApplySoftcap(srcVreg, softcapVreg, pregFull, dSoftcap);
                ApplySoftcap(srcVreg_unroll, softcapVreg, pregTailN, dSoftcap);
            }
            const int32_t qPosition = qTileCenterStart + static_cast<int32_t>(qRow);
            if constexpr (IsSwa) {
                // Inclusive [qPosition-left, qPosition+right], with out-of-window
                // negative distances wrapping above the unsigned window width.
                // Bounds are clamped to actual sequence lengths, matching FP8.
                RegTensor<uint32_t> distanceVreg;
                const uint32_t offset = static_cast<uint32_t>(windowLeft) - static_cast<uint32_t>(qPosition);
                const uint32_t width = static_cast<uint32_t>(windowLeft) + static_cast<uint32_t>(windowRight);
                Adds(distanceVreg, (RegTensor<uint32_t>&)kvIndexVreg, offset, pregFull);
                Compares<uint32_t, AscendC::CMPMODE::LE>(pregCompare, distanceVreg, width, pregFull);
                Adds(distanceVreg, (RegTensor<uint32_t>&)kvIndexUnrollVreg, offset, pregFull);
                Compares<uint32_t, AscendC::CMPMODE::LE>(pregCompare_unroll, distanceVreg, width, pregFull);
            } else {
                Compares<int32_t, AscendC::CMPMODE::LE>(pregCompare, kvIndexVreg, qPosition, pregFull);
                Compares<int32_t, AscendC::CMPMODE::LE>(pregCompare_unroll, kvIndexUnrollVreg, qPosition, pregFull);
            }
            if (++qRow == qSBlockSize) {
                qRow = 0;
            }
            Select(srcVreg_mask, srcVreg, minVreg, pregCompare);
            Select(srcVreg_mask_unroll, srcVreg_unroll, minVreg, pregCompare_unroll);

            Select(srcVreg_unroll_new, srcVreg_mask_unroll, minVreg, pregTailN);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(srcUb + i * S2BaseSize, srcVreg_mask, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(srcUb + i * S2BaseSize + FLOAT_REP_SIZE, srcVreg_unroll_new,
                                                        pregFull);
            Max(maxTmpVreg, srcVreg_mask, srcVreg_unroll_new, pregFull);
            Reduce<AscendC::MicroAPI::ReduceType::MAX, float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                maxSrcVreg, maxTmpVreg, pregFull);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxSrcVreg, maxUreg, 1);
        }
        StoreUnAlignPost<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxUreg, 0);
        if constexpr (isUpdate) {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            LoadAlign(maxSrcVreg, newMaxUbStart);
            LoadAlign(maxTmpVreg, LastMaxUbStart);
            Max(maxSrcVreg, maxSrcVreg, maxTmpVreg, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(newMaxUbStart, maxSrcVreg, pregFull);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(maxBrcVreg, newMaxUbStart + i);
            LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B32>(srcVreg, srcVreg_unroll,
                                                                           srcUb + i * S2BaseSize);
            ExpSub(expEvenVreg, srcVreg, maxBrcVreg, pregFull);
            ExpSub(expOddVreg, srcVreg_unroll, maxBrcVreg, pregFull);

            Add(expSumVreg, expEvenVreg, expOddVreg, pregFull);
            Reduce<AscendC::MicroAPI::ReduceType::SUM, float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                expSumVreg, expSumVreg, pregFull);
            StoreUnAlign<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)expSumUb),
                                                                                  expSumVreg, expSumUreg, 1);

            if constexpr (AscendC::IsSameType<ElementP, bfloat16_t>::value) {
                Cast<bfloat16_t, float, castTraitZero>(vreg_exp_even_bf16, expEvenVreg, pregFull);
                Cast<bfloat16_t, float, castTraitOne>(vreg_exp_odd_bf16, expOddVreg, pregFull);
                Or((RegTensor<uint16_t>&)vreg_exp_bf16, (RegTensor<uint16_t>&)vreg_exp_even_bf16,
                   (RegTensor<uint16_t>&)vreg_exp_odd_bf16, preg_all_b16);
                StoreAlign<bfloat16_t, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    ((__ubuf__ bfloat16_t*&)expUb), vreg_exp_bf16, blockStride, 1, preg_all_b16);
            } else {
                Cast<half, float, castTraitZero>(vreg_exp_even_f16, expEvenVreg, pregFull);
                Cast<half, float, castTraitOne>(vreg_exp_odd_f16, expOddVreg, pregFull);
                Or((RegTensor<uint16_t>&)vreg_exp_f16, (RegTensor<uint16_t>&)vreg_exp_even_f16,
                   (RegTensor<uint16_t>&)vreg_exp_odd_f16, preg_all_b16);
                StoreAlign<half, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ half*&)expUb), vreg_exp_f16,
                                                                             blockStride, 1, preg_all_b16);
            }
        }
        StoreUnAlignPost<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)expSumUb),
                                                                                  expSumUreg, 0);
    }

    template <typename ElementS, typename ElementP, bool isUpdate, bool IsSwa>
    __simd_vf__ static inline void ComputeScaleAndMaxPositions64(
        __ubuf__ ElementS* srcUb, __ubuf__ ElementS* newMaxUb, __ubuf__ ElementS* LastMaxUbStart,
        __ubuf__ ElementP* expUb, __ubuf__ ElementS* expSumUb, uint16_t m, uint32_t tailN, ElementInput dScale,
        ElementInput dSoftcap, uint32_t blockStride, int32_t qTileCenterStart, uint32_t kvSStartIdx, uint32_t qRow,
        uint32_t qSBlockSize, int32_t windowLeft, int32_t windowRight)
    {
        using namespace AscendC::MicroAPI;
        constexpr uint16_t S2BaseSize = 128;
        __ubuf__ ElementS* newMaxUbStart = newMaxUb;
        RegTensor<float> minVreg;
        RegTensor<float> srcVreg;
        RegTensor<float> srcVreg_unroll;
        RegTensor<float> srcVreg_unroll_new;
        RegTensor<float> maxSrcVreg;
        RegTensor<float> maxTmpVreg;
        RegTensor<float> maxBrcVreg;
        RegTensor<float> expEvenVreg;
        RegTensor<float> expOddVreg;
        RegTensor<float> expSumVreg;
        RegTensor<float> softcapVreg;
        UnalignRegForStore maxUreg;
        UnalignRegForStore expSumUreg;

        RegTensor<float> srcVreg_mask;

        RegTensor<bfloat16_t> vreg_exp_even_bf16;
        RegTensor<bfloat16_t> vreg_exp_odd_bf16;
        RegTensor<bfloat16_t> vreg_exp_bf16;

        RegTensor<half> vreg_exp_even_f16;
        RegTensor<half> vreg_exp_odd_f16;
        RegTensor<half> vreg_exp_f16;

        MaskReg pregCompare;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailN = UpdateMask<float>(tailN);
        MaskReg preg_all_b16 = CreateMask<uint16_t, MaskPattern::ALL>();

        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        RegTensor<int32_t> kvIndexVreg;
        Arange(kvIndexVreg, static_cast<int32_t>(kvSStartIdx));
        Duplicate(minVreg, MIN_VALUE);
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign(srcVreg, srcUb + i * S2BaseSize);
            Muls(srcVreg, srcVreg, dScale, pregTailN);
            if constexpr (HAS_SOFTCAP_) {
                ApplySoftcap(srcVreg, softcapVreg, pregTailN, dSoftcap);
            }
            const int32_t qPosition = qTileCenterStart + static_cast<int32_t>(qRow);
            if constexpr (IsSwa) {
                // Inclusive [qPosition-left, qPosition+right], with out-of-window
                // negative distances wrapping above the unsigned window width.
                // Bounds are clamped to actual sequence lengths, matching FP8.
                RegTensor<uint32_t> distanceVreg;
                const uint32_t offset = static_cast<uint32_t>(windowLeft) - static_cast<uint32_t>(qPosition);
                const uint32_t width = static_cast<uint32_t>(windowLeft) + static_cast<uint32_t>(windowRight);
                Adds(distanceVreg, (RegTensor<uint32_t>&)kvIndexVreg, offset, pregFull);
                Compares<uint32_t, AscendC::CMPMODE::LE>(pregCompare, distanceVreg, width, pregFull);
            } else {
                Compares<int32_t, AscendC::CMPMODE::LE>(pregCompare, kvIndexVreg, qPosition, pregFull);
            }
            if (++qRow == qSBlockSize) {
                qRow = 0;
            }
            Select(srcVreg_mask, srcVreg, minVreg, pregCompare);
            Select(srcVreg_unroll_new, srcVreg_mask, minVreg, pregTailN);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(srcUb + i * S2BaseSize, srcVreg_unroll_new, pregFull);
            Reduce<AscendC::MicroAPI::ReduceType::MAX, float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                maxSrcVreg, srcVreg_unroll_new, pregFull);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxSrcVreg, maxUreg, 1);
        }
        StoreUnAlignPost<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxUreg, 0);
        if constexpr (isUpdate) {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            LoadAlign(maxSrcVreg, newMaxUbStart);
            LoadAlign(maxTmpVreg, LastMaxUbStart);
            Max(maxSrcVreg, maxSrcVreg, maxTmpVreg, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(newMaxUbStart, maxSrcVreg, pregFull);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(maxBrcVreg, newMaxUbStart + i);
            LoadAlign(srcVreg, srcUb + i * S2BaseSize);
            ExpSub(expEvenVreg, srcVreg, maxBrcVreg, pregFull);
            Reduce<AscendC::MicroAPI::ReduceType::SUM, float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                expSumVreg, expEvenVreg, pregFull);
            StoreUnAlign<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)expSumUb),
                                                                                  expSumVreg, expSumUreg, 1);

            if constexpr (AscendC::IsSameType<ElementP, bfloat16_t>::value) {
                Cast<bfloat16_t, float, castTraitZero>(vreg_exp_bf16, expEvenVreg, pregFull);
                DeInterleave(vreg_exp_even_bf16, vreg_exp_odd_bf16, vreg_exp_bf16, vreg_exp_bf16);
                StoreAlign<bfloat16_t, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    ((__ubuf__ bfloat16_t*&)expUb), vreg_exp_even_bf16, blockStride, 1, preg_all_b16);
            } else {
                Cast<half, float, castTraitZero>(vreg_exp_f16, expEvenVreg, pregFull);
                DeInterleave(vreg_exp_even_f16, vreg_exp_odd_f16, vreg_exp_f16, vreg_exp_f16);
                StoreAlign<half, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    ((__ubuf__ half*&)expUb), vreg_exp_even_f16, blockStride, 1, preg_all_b16);
            }
        }
        StoreUnAlignPost<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)expSumUb),
                                                                                  expSumUreg, 0);
    }

    template <typename Reg, typename Mask>
    __simd_callee__ static inline void ApplySoftcap(Reg& srcVreg, Reg& softcapVreg, Mask& maskVreg, float softcapValue)
    {
        using namespace AscendC::MicroAPI;
        Mins(srcVreg, srcVreg, 17.6f, maskVreg);
        Exp(srcVreg, srcVreg, maskVreg);
        Adds(softcapVreg, srcVreg, -1.0f, maskVreg);
        Muls(softcapVreg, softcapVreg, softcapValue, maskVreg);
        Adds(srcVreg, srcVreg, 1.0f, maskVreg);
        Div(srcVreg, softcapVreg, srcVreg, maskVreg);
    }

    template <typename ElementS, typename ElementP, bool isUpdate>
    __simd_vf__ static inline void
    ComputeScaleAndMax(__ubuf__ ElementS* srcUb, __ubuf__ ElementS* newMaxUb, __ubuf__ ElementS* newMaxUbStart,
                       __ubuf__ ElementS* LastMaxUbStart, __ubuf__ ElementP* expUb, __ubuf__ ElementS* expSumUb,
                       uint16_t m, uint16_t nLoops, uint32_t tailN, uint32_t nPadding, ElementInput dScale,
                       ElementInput dSoftcap, uint16_t S2BaseSize, uint32_t blockStride, uint32_t repeatStride,
                       bool useRescaleThreshold = true)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> minVreg;
        RegTensor<float> srcVreg;
        RegTensor<float> srcVreg_unroll;
        RegTensor<float> srcVreg_unroll_new;
        RegTensor<float> maxSrcVreg;
        RegTensor<float> maxTmpVreg;
        RegTensor<float> maxBrcVreg;
        RegTensor<float> expEvenVreg;
        RegTensor<float> expOddVreg;
        RegTensor<float> expSumVreg;
        RegTensor<float> softcapVreg;
        UnalignRegForStore maxUreg;
        UnalignRegForStore expSumUreg;

        RegTensor<bfloat16_t> vreg_exp_even_bf16;
        RegTensor<bfloat16_t> vreg_exp_odd_bf16;
        RegTensor<bfloat16_t> vreg_exp_bf16;

        RegTensor<half> vreg_exp_even_f16;
        RegTensor<half> vreg_exp_odd_f16;
        RegTensor<half> vreg_exp_f16;

        MaskReg pregCompare;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailN = UpdateMask<float>(tailN);
        MaskReg preg_all_b16 = CreateMask<uint16_t, MaskPattern::ALL>();

        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        Duplicate(minVreg, MIN_VALUE);
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign(srcVreg, srcUb + i * S2BaseSize);
            LoadAlign(srcVreg_unroll, srcUb + i * S2BaseSize + FLOAT_REP_SIZE);
            Muls(srcVreg, srcVreg, dScale, pregFull);
            Muls(srcVreg_unroll, srcVreg_unroll, dScale, pregTailN);
            if constexpr (HAS_SOFTCAP_) {
                ApplySoftcap(srcVreg, softcapVreg, pregFull, dSoftcap);
                ApplySoftcap(srcVreg_unroll, softcapVreg, pregTailN, dSoftcap);
            }
            Select(srcVreg_unroll_new, srcVreg_unroll, minVreg, pregTailN);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(srcUb + i * S2BaseSize, srcVreg, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(srcUb + i * S2BaseSize + FLOAT_REP_SIZE, srcVreg_unroll_new,
                                                        pregFull);
            Max(maxTmpVreg, srcVreg, srcVreg_unroll_new, pregFull);
            // [0, 1, 2, 4, 5, .., 63] -> reduce -> [63, 0, 0, .., 0]
            Reduce<AscendC::MicroAPI::ReduceType::MAX, float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                maxSrcVreg, maxTmpVreg, pregFull);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxSrcVreg, maxUreg, 1);
        }
        StoreUnAlignPost<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxUreg, 0);
        if constexpr (isUpdate) {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            LoadAlign(maxSrcVreg, newMaxUbStart);
            LoadAlign(maxTmpVreg, LastMaxUbStart);
            if (useRescaleThreshold && m >= SM_ROW_MAX_ELEM_NUM) {
                Adds(maxSrcVreg, maxSrcVreg, -rescaleThreshold, pregFull);
            }
            Max(maxSrcVreg, maxSrcVreg, maxTmpVreg, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(newMaxUbStart, maxSrcVreg, pregFull);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(maxBrcVreg, newMaxUbStart + i);
            LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B32>(srcVreg, srcVreg_unroll,
                                                                           srcUb + i * S2BaseSize);
            ExpSub(expEvenVreg, srcVreg, maxBrcVreg, pregFull);
            ExpSub(expOddVreg, srcVreg_unroll, maxBrcVreg, pregFull);
            Add(expSumVreg, expEvenVreg, expOddVreg, pregFull);
            Reduce<AscendC::MicroAPI::ReduceType::SUM, float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                expSumVreg, expSumVreg, pregFull);
            StoreUnAlign<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)expSumUb),
                                                                                  expSumVreg, expSumUreg, 1);

            if constexpr (AscendC::IsSameType<ElementP, bfloat16_t>::value) {
                Cast<bfloat16_t, float, castTraitZero>(vreg_exp_even_bf16, expEvenVreg, pregFull);
                Cast<bfloat16_t, float, castTraitOne>(vreg_exp_odd_bf16, expOddVreg, pregFull);
                Or((RegTensor<uint16_t>&)vreg_exp_bf16, (RegTensor<uint16_t>&)vreg_exp_even_bf16,
                   (RegTensor<uint16_t>&)vreg_exp_odd_bf16, preg_all_b16);
                StoreAlign<bfloat16_t, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    ((__ubuf__ bfloat16_t*&)expUb), vreg_exp_bf16, blockStride, 1, preg_all_b16);
            } else {
                Cast<half, float, castTraitZero>(vreg_exp_even_f16, expEvenVreg, pregFull);
                Cast<half, float, castTraitOne>(vreg_exp_odd_f16, expOddVreg, pregFull);
                Or((RegTensor<uint16_t>&)vreg_exp_f16, (RegTensor<uint16_t>&)vreg_exp_even_f16,
                   (RegTensor<uint16_t>&)vreg_exp_odd_f16, preg_all_b16);
                StoreAlign<half, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ half*&)expUb), vreg_exp_f16,
                                                                             blockStride, 1, preg_all_b16);
            }
        }
        StoreUnAlignPost<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)expSumUb),
                                                                                  expSumUreg, 0);
    }

    template <typename ElementS, typename ElementP, bool isUpdate>
    __simd_vf__ static inline void
    ComputeScaleAndMax64(__ubuf__ ElementS* srcUb, __ubuf__ ElementS* newMaxUb, __ubuf__ ElementS* newMaxUbStart,
                         __ubuf__ ElementS* LastMaxUbStart, __ubuf__ ElementP* expUb, __ubuf__ ElementS* expSumUb,
                         uint16_t m, uint16_t nLoops, uint32_t tailN, uint32_t nPadding, ElementInput dScale,
                         ElementInput dSoftcap, uint16_t S2BaseSize, uint32_t blockStride, uint32_t repeatStride,
                         bool useRescaleThreshold = true)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> minVreg;
        RegTensor<float> srcVreg;
        RegTensor<float> srcVreg_unroll;
        RegTensor<float> srcVreg_unroll_new;
        RegTensor<float> maxSrcVreg;
        RegTensor<float> maxTmpVreg;
        RegTensor<float> maxBrcVreg;
        RegTensor<float> expEvenVreg;
        RegTensor<float> expOddVreg;
        RegTensor<float> expSumVreg;
        RegTensor<float> softcapVreg;
        UnalignRegForStore maxUreg;
        UnalignRegForStore expSumUreg;

        RegTensor<bfloat16_t> vreg_exp_even_bf16;
        RegTensor<bfloat16_t> vreg_exp_odd_bf16;
        RegTensor<bfloat16_t> vreg_exp_bf16;

        RegTensor<half> vreg_exp_even_f16;
        RegTensor<half> vreg_exp_odd_f16;
        RegTensor<half> vreg_exp_f16;

        MaskReg pregCompare;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailN = UpdateMask<float>(tailN);
        MaskReg preg_all_b16 = CreateMask<uint16_t, MaskPattern::ALL>();

        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        Duplicate(minVreg, MIN_VALUE);
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign(srcVreg, srcUb + i * S2BaseSize);
            Muls(srcVreg, srcVreg, dScale, pregTailN);
            if constexpr (HAS_SOFTCAP_) {
                ApplySoftcap(srcVreg, softcapVreg, pregTailN, dSoftcap);
            }
            Select(srcVreg_unroll_new, srcVreg, minVreg, pregTailN);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(srcUb + i * S2BaseSize, srcVreg_unroll_new, pregFull);
            Reduce<AscendC::MicroAPI::ReduceType::MAX, float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                maxSrcVreg, srcVreg_unroll_new, pregFull);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxSrcVreg, maxUreg, 1);
        }
        StoreUnAlignPost<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxUreg, 0);
        if constexpr (isUpdate) {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            LoadAlign(maxSrcVreg, newMaxUbStart);
            LoadAlign(maxTmpVreg, LastMaxUbStart);
            if (useRescaleThreshold && m >= SM_ROW_MAX_ELEM_NUM) {
                Adds(maxSrcVreg, maxSrcVreg, -rescaleThreshold, pregFull);
            }
            Max(maxSrcVreg, maxSrcVreg, maxTmpVreg, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(newMaxUbStart, maxSrcVreg, pregFull);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(maxBrcVreg, newMaxUbStart + i);
            LoadAlign(srcVreg, srcUb + i * S2BaseSize);
            ExpSub(expEvenVreg, srcVreg, maxBrcVreg, pregFull);
            Reduce<AscendC::MicroAPI::ReduceType::SUM, float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                expSumVreg, expEvenVreg, pregFull);
            StoreUnAlign<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)expSumUb),
                                                                                  expSumVreg, expSumUreg, 1);

            if constexpr (AscendC::IsSameType<ElementP, bfloat16_t>::value) {
                Cast<bfloat16_t, float, castTraitZero>(vreg_exp_bf16, expEvenVreg, pregFull);
                DeInterleave(vreg_exp_even_bf16, vreg_exp_odd_bf16, vreg_exp_bf16, vreg_exp_bf16);
                StoreAlign<bfloat16_t, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    ((__ubuf__ bfloat16_t*&)expUb), vreg_exp_even_bf16, blockStride, 1, preg_all_b16);
            } else {
                Cast<half, float, castTraitZero>(vreg_exp_f16, expEvenVreg, pregFull);
                DeInterleave(vreg_exp_even_f16, vreg_exp_odd_f16, vreg_exp_f16, vreg_exp_f16);
                StoreAlign<half, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    ((__ubuf__ half*&)expUb), vreg_exp_even_f16, blockStride, 1, preg_all_b16);
            }
        }
        StoreUnAlignPost<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)expSumUb),
                                                                                  expSumUreg, 0);
    }

    // Causal/SWA softmax without a mask tensor: row r keeps KV columns
    // qPosition(r) - windowLeft <= j <= qPosition(r) + windowRight.
    template <typename ElementS, typename ElementP, bool isUpdate, bool IsSwa = false>
    __simd_vf__ static inline void
    ComputeScaleAndMaxCausalPos(__ubuf__ ElementS* srcUb, __ubuf__ ElementS* newMaxUb, __ubuf__ ElementS* newMaxUbStart,
                                __ubuf__ ElementS* LastMaxUbStart, __ubuf__ ElementP* expUb,
                                __ubuf__ ElementS* expSumUb, uint16_t m, uint16_t nLoops, uint32_t tailN,
                                uint32_t nPadding, ElementInput dScale, ElementInput dSoftcap, uint16_t S2BaseSize,
                                uint32_t blockStride, uint32_t repeatStride, float rescaleThreshold,
                                int32_t qTileCenterStart, uint32_t kvSStartIdx, uint32_t qRow, uint32_t qSBlockSize,
                                uint32_t windowLeft = 0U, uint32_t windowRight = 0U)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> minVreg;
        RegTensor<float> srcVreg;
        RegTensor<float> srcVreg_unroll;
        RegTensor<float> srcVreg_mask;
        RegTensor<float> srcVreg_mask_unroll;
        RegTensor<float> srcVreg_unroll_new;
        RegTensor<float> maxSrcVreg;
        RegTensor<float> maxTmpVreg;
        RegTensor<float> maxBrcVreg;
        RegTensor<float> expEvenVreg;
        RegTensor<float> expOddVreg;
        RegTensor<float> expSumVreg;
        RegTensor<float> softcapVreg;
        UnalignRegForStore maxUreg;
        UnalignRegForStore expSumUreg;

        RegTensor<int32_t> kvIndexVreg;
        RegTensor<int32_t> kvIndexUnrollVreg;
        RegTensor<uint32_t> distanceVreg;

        RegTensor<bfloat16_t> vreg_exp_even_bf16;
        RegTensor<bfloat16_t> vreg_exp_odd_bf16;
        RegTensor<bfloat16_t> vreg_exp_bf16;

        RegTensor<half> vreg_exp_even_f16;
        RegTensor<half> vreg_exp_odd_f16;
        RegTensor<half> vreg_exp_f16;

        MaskReg pregCompare;
        MaskReg pregCompare_unroll;
        MaskReg pregFull1 = CreateMask<uint8_t, MaskPattern::ALL>();
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailN = UpdateMask<float>(tailN);
        // MaskReg preg_all_b16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg preg_all_b16 = CreateMask<half, MaskPattern::ALL>();

        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        Duplicate(minVreg, MIN_VALUE);
        // KV column indices of the two 64-lane halves, biased by the tile origin.
        Arange(kvIndexVreg, static_cast<int32_t>(kvSStartIdx));
        Adds(kvIndexUnrollVreg, kvIndexVreg, static_cast<int32_t>(FLOAT_REP_SIZE), pregFull);
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign(srcVreg, srcUb + i * S2BaseSize);
            LoadAlign(srcVreg_unroll, srcUb + i * S2BaseSize + FLOAT_REP_SIZE);

            Muls(srcVreg, srcVreg, dScale, pregFull);
            Muls(srcVreg_unroll, srcVreg_unroll, dScale, pregTailN);
            if constexpr (HAS_SOFTCAP_) {
                ApplySoftcap(srcVreg, softcapVreg, pregFull, dSoftcap);
                ApplySoftcap(srcVreg_unroll, softcapVreg, pregTailN, dSoftcap);
            }
            // Visibility from absolute positions. For SWA the distance
            // (j - qPosition + windowLeft) is compared unsigned against the
            // inclusive window width: out-of-window negative distances wrap far
            // above the width and are masked without a second predicate.
            const int32_t qPosition = qTileCenterStart + static_cast<int32_t>(qRow);
            if constexpr (IsSwa) {
                const uint32_t offset = windowLeft - static_cast<uint32_t>(qPosition);
                const uint32_t width = windowLeft + windowRight;
                Adds(distanceVreg, (RegTensor<uint32_t>&)kvIndexVreg, offset, pregFull);
                Compares<uint32_t, AscendC::CMPMODE::LE>(pregCompare, distanceVreg, width, pregFull);
                Adds(distanceVreg, (RegTensor<uint32_t>&)kvIndexUnrollVreg, offset, pregFull);
                Compares<uint32_t, AscendC::CMPMODE::LE>(pregCompare_unroll, distanceVreg, width, pregFull);
            } else {
                // Causal predicate: absolute KV column <= q position of this row.
                Compares<int32_t, AscendC::CMPMODE::LE>(pregCompare, kvIndexVreg, qPosition, pregFull);
                Compares<int32_t, AscendC::CMPMODE::LE>(pregCompare_unroll, kvIndexUnrollVreg, qPosition, pregFull);
            }
            if (++qRow == qSBlockSize) {
                qRow = 0;
            }
            Select(srcVreg_mask, srcVreg, minVreg, pregCompare);
            Select(srcVreg_mask_unroll, srcVreg_unroll, minVreg, pregCompare_unroll);

            Select(srcVreg_unroll_new, srcVreg_mask_unroll, minVreg, pregTailN);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(srcUb + i * S2BaseSize, srcVreg_mask, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(srcUb + i * S2BaseSize + FLOAT_REP_SIZE, srcVreg_unroll_new,
                                                        pregFull);
            Max(maxTmpVreg, srcVreg_mask, srcVreg_unroll_new, pregFull);
            Reduce<AscendC::MicroAPI::ReduceType::MAX, float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                maxSrcVreg, maxTmpVreg, pregFull);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxSrcVreg, maxUreg, 1);
        }
        StoreUnAlignPost<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxUreg, 0);
        if constexpr (isUpdate) {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            LoadAlign(maxSrcVreg, newMaxUbStart);
            LoadAlign(maxTmpVreg, LastMaxUbStart);
            Adds(maxSrcVreg, maxSrcVreg, -rescaleThreshold, pregFull);
            Max(maxSrcVreg, maxSrcVreg, maxTmpVreg, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(newMaxUbStart, maxSrcVreg, pregFull);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(maxBrcVreg, newMaxUbStart + i);
            LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B32>(srcVreg, srcVreg_unroll,
                                                                           srcUb + i * S2BaseSize);
            ExpSub(expEvenVreg, srcVreg, maxBrcVreg, pregFull);
            ExpSub(expOddVreg, srcVreg_unroll, maxBrcVreg, pregFull);

            Add(expSumVreg, expEvenVreg, expOddVreg, pregFull);
            Reduce<AscendC::MicroAPI::ReduceType::SUM, float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                expSumVreg, expSumVreg, pregFull);
            StoreUnAlign<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)expSumUb),
                                                                                  expSumVreg, expSumUreg, 1);

            if constexpr (AscendC::IsSameType<ElementP, bfloat16_t>::value) {
                Cast<bfloat16_t, float, castTraitZero>(vreg_exp_even_bf16, expEvenVreg, pregFull);
                Cast<bfloat16_t, float, castTraitOne>(vreg_exp_odd_bf16, expOddVreg, pregFull);
                Or((RegTensor<uint16_t>&)vreg_exp_bf16, (RegTensor<uint16_t>&)vreg_exp_even_bf16,
                   (RegTensor<uint16_t>&)vreg_exp_odd_bf16, preg_all_b16);
                StoreAlign<bfloat16_t, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    ((__ubuf__ bfloat16_t*&)expUb), vreg_exp_bf16, blockStride, 1, preg_all_b16);
            } else {
                Cast<half, float, castTraitZero>(vreg_exp_even_f16, expEvenVreg, pregFull);
                Cast<half, float, castTraitOne>(vreg_exp_odd_f16, expOddVreg, pregFull);
                Or((RegTensor<uint16_t>&)vreg_exp_f16, (RegTensor<uint16_t>&)vreg_exp_even_f16,
                   (RegTensor<uint16_t>&)vreg_exp_odd_f16, preg_all_b16);
                StoreAlign<half, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ half*&)expUb), vreg_exp_f16,
                                                                             blockStride, 1, preg_all_b16);
            }
        }
        StoreUnAlignPost<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)expSumUb),
                                                                                  expSumUreg, 0);
    }

    // Single-vector (n <= 64) variant of the position-based causal/SWA softmax.
    template <typename ElementS, typename ElementP, bool isUpdate, bool IsSwa = false>
    __simd_vf__ static inline void
    ComputeScaleAndMaxCausalPos64(__ubuf__ ElementS* srcUb, __ubuf__ ElementS* newMaxUb,
                                  __ubuf__ ElementS* newMaxUbStart, __ubuf__ ElementS* LastMaxUbStart,
                                  __ubuf__ ElementP* expUb, __ubuf__ ElementS* expSumUb, uint16_t m, uint16_t nLoops,
                                  uint32_t tailN, uint32_t nPadding, ElementInput dScale, ElementInput dSoftcap,
                                  uint16_t S2BaseSize, uint32_t blockStride, uint32_t repeatStride,
                                  float rescaleThreshold, int32_t qTileCenterStart, uint32_t kvSStartIdx, uint32_t qRow,
                                  uint32_t qSBlockSize, uint32_t windowLeft = 0U, uint32_t windowRight = 0U)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> minVreg;
        RegTensor<float> srcVreg;
        RegTensor<float> srcVreg_unroll;
        RegTensor<float> srcVreg_unroll_new;
        RegTensor<float> maxSrcVreg;
        RegTensor<float> maxTmpVreg;
        RegTensor<float> maxBrcVreg;
        RegTensor<float> expEvenVreg;
        RegTensor<float> expOddVreg;
        RegTensor<float> expSumVreg;
        RegTensor<float> softcapVreg;
        UnalignRegForStore maxUreg;
        UnalignRegForStore expSumUreg;

        RegTensor<float> srcVreg_mask;
        RegTensor<int32_t> kvIndexVreg;

        RegTensor<bfloat16_t> vreg_exp_even_bf16;
        RegTensor<bfloat16_t> vreg_exp_odd_bf16;
        RegTensor<bfloat16_t> vreg_exp_bf16;

        RegTensor<half> vreg_exp_even_f16;
        RegTensor<half> vreg_exp_odd_f16;
        RegTensor<half> vreg_exp_f16;

        MaskReg pregCompare;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailN = UpdateMask<float>(tailN);
        MaskReg preg_all_b16 = CreateMask<uint16_t, MaskPattern::ALL>();

        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        Duplicate(minVreg, MIN_VALUE);
        Arange(kvIndexVreg, static_cast<int32_t>(kvSStartIdx));
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign(srcVreg, srcUb + i * S2BaseSize);
            Muls(srcVreg, srcVreg, dScale, pregTailN);
            if constexpr (HAS_SOFTCAP_) {
                ApplySoftcap(srcVreg, softcapVreg, pregTailN, dSoftcap);
            }
            const int32_t qPosition = qTileCenterStart + static_cast<int32_t>(qRow);
            if constexpr (IsSwa) {
                RegTensor<uint32_t> distanceVreg;
                const uint32_t offset = windowLeft - static_cast<uint32_t>(qPosition);
                const uint32_t width = windowLeft + windowRight;
                Adds(distanceVreg, (RegTensor<uint32_t>&)kvIndexVreg, offset, pregFull);
                Compares<uint32_t, AscendC::CMPMODE::LE>(pregCompare, distanceVreg, width, pregFull);
            } else {
                Compares<int32_t, AscendC::CMPMODE::LE>(pregCompare, kvIndexVreg, qPosition, pregFull);
            }
            if (++qRow == qSBlockSize) {
                qRow = 0;
            }
            Select(srcVreg_mask, srcVreg, minVreg, pregCompare);
            Select(srcVreg_unroll_new, srcVreg_mask, minVreg, pregTailN);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(srcUb + i * S2BaseSize, srcVreg_unroll_new, pregFull);
            Reduce<AscendC::MicroAPI::ReduceType::MAX, float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                maxSrcVreg, srcVreg_unroll_new, pregFull);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxSrcVreg, maxUreg, 1);
        }
        StoreUnAlignPost<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxUreg, 0);
        if constexpr (isUpdate) {
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            LoadAlign(maxSrcVreg, newMaxUbStart);
            LoadAlign(maxTmpVreg, LastMaxUbStart);
            if (m >= SM_ROW_MAX_ELEM_NUM) {
                Adds(maxSrcVreg, maxSrcVreg, -rescaleThreshold, pregFull);
            }
            Max(maxSrcVreg, maxSrcVreg, maxTmpVreg, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(newMaxUbStart, maxSrcVreg, pregFull);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(maxBrcVreg, newMaxUbStart + i);
            LoadAlign(srcVreg, srcUb + i * S2BaseSize);
            ExpSub(expEvenVreg, srcVreg, maxBrcVreg, pregFull);
            Reduce<AscendC::MicroAPI::ReduceType::SUM, float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                expSumVreg, expEvenVreg, pregFull);
            StoreUnAlign<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)expSumUb),
                                                                                  expSumVreg, expSumUreg, 1);

            if constexpr (AscendC::IsSameType<ElementP, bfloat16_t>::value) {
                Cast<bfloat16_t, float, castTraitZero>(vreg_exp_bf16, expEvenVreg, pregFull);
                DeInterleave(vreg_exp_even_bf16, vreg_exp_odd_bf16, vreg_exp_bf16, vreg_exp_bf16);
                StoreAlign<bfloat16_t, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    ((__ubuf__ bfloat16_t*&)expUb), vreg_exp_even_bf16, blockStride, 1, preg_all_b16);
            } else {
                Cast<half, float, castTraitZero>(vreg_exp_f16, expEvenVreg, pregFull);
                DeInterleave(vreg_exp_even_f16, vreg_exp_odd_f16, vreg_exp_f16, vreg_exp_f16);
                StoreAlign<half, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    ((__ubuf__ half*&)expUb), vreg_exp_even_f16, blockStride, 1, preg_all_b16);
            }
        }
        StoreUnAlignPost<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(((__ubuf__ float*&)expSumUb),
                                                                                  expSumUreg, 0);
    }

    template <bool HAS_SOFTCAP>
    __simd_callee__ static inline void ApplyCausalScaleMaskDn(AscendC::Reg::RegTensor<float>& srcVreg,
                                                               AscendC::Reg::RegTensor<int32_t>& qPosVreg,
                                                               AscendC::Reg::RegTensor<float>& minMaskVreg,
                                                               AscendC::Reg::MaskReg& pregFull,
                                                               AscendC::Reg::MaskReg& pregTailN, float dScale,
                                                               float dSoftcap,
                                                               AscendC::Reg::RegTensor<float>& softcapVreg, int32_t kvIdx)
    {
        using namespace AscendC::MicroAPI;
        MaskReg pregCompare;
        Muls(srcVreg, srcVreg, dScale, pregTailN);
        if constexpr (HAS_SOFTCAP) {
            ApplySoftcap(srcVreg, softcapVreg, pregTailN, dSoftcap);
        }
        Compares<int32_t, AscendC::CMPMODE::GE>(pregCompare, qPosVreg, kvIdx, pregFull);
        Select(srcVreg, srcVreg, minMaskVreg, pregCompare);
        Select(srcVreg, srcVreg, minMaskVreg, pregTailN);
    }

    template <typename ElementS, typename ElementP, bool isUpdate, MAligendTileNum mTileNum, bool IsCausal = false>
    __simd_vf__ static inline void
    ComputeScaleAndMaxDn(__ubuf__ ElementS* srcUb, __ubuf__ ElementS* newMaxUb, __ubuf__ ElementS* LastMaxUbStart,
                         __ubuf__ ElementP* expUb, __ubuf__ ElementS* expSumUb, uint16_t mRound, uint16_t m,
                         uint32_t tailN, uint32_t mFirstTile, ElementInput dScale, ElementInput dSoftcap,
                         uint16_t S2BaseSize, uint32_t blockStride, uint32_t repeatStride, __ubuf__ float* expMaxUb,
                         __ubuf__ ElementS* lastExpSumUb, float rescaleThreshold, __ubuf__ float* skipUb, bool trackMin,
                         int32_t qTileCenterStart = 0, uint32_t kvSStartIdx = 0, uint32_t rowStart = 0,
                         uint32_t qSBlockSize = 1)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> src0Vreg;
        RegTensor<float> src1Vreg;
        RegTensor<float> src2Vreg;
        RegTensor<float> src3Vreg;
        RegTensor<float> src4Vreg;

        RegTensor<float> src0Fp32Vreg;
        RegTensor<float> src1Fp32Vreg;
        RegTensor<float> src2Fp32Vreg;
        RegTensor<float> src3Fp32Vreg;
        RegTensor<float> src4Fp32Vreg;

        RegTensor<float> exp0Fp32Vreg;
        RegTensor<float> exp1Fp32Vreg;
        RegTensor<float> exp2Fp32Vreg;
        RegTensor<float> exp3Fp32Vreg;
        RegTensor<float> exp4Fp32Vreg;

        RegTensor<float> max0Vreg;
        RegTensor<float> max1Vreg;
        RegTensor<float> max2Vreg;
        RegTensor<float> max3Vreg;

        RegTensor<float> expMaxVreg;
        RegTensor<float> minDmVreg;
        RegTensor<float> updateExpSumVreg;

        RegTensor<float> sum0Vreg;
        RegTensor<float> sum1Vreg;
        RegTensor<float> sum2Vreg;
        RegTensor<float> sum3Vreg;
        RegTensor<float> lastExpSumVreg;
        RegTensor<float> softcapVreg;
        RegTensor<int32_t> qPosVreg;
        RegTensor<float> minMaskVreg;

        RegTensor<half> vreg_x_exp_even_f16;
        RegTensor<half> vreg_x_exp_odd_f16;
        RegTensor<half> vreg_x_exp_f16_packa;
        RegTensor<half> vreg_x_exp_f16_pack;
        RegTensor<half> vreg_x_exp_even_f16_1;
        RegTensor<half> vreg_x_exp_odd_f16_1;
        RegTensor<half> vreg_x_exp_f16_1_pack;
        RegTensor<half> vreg_x_exp_f16_1_packa;

        RegTensor<bfloat16_t> vreg_x_exp_even_bf16;
        RegTensor<bfloat16_t> vreg_x_exp_odd_bf16;
        RegTensor<bfloat16_t> vreg_x_exp_bf16_packa;
        RegTensor<bfloat16_t> vreg_x_exp_bf16_pack;
        RegTensor<bfloat16_t> vreg_x_exp_even_bf16_1;
        RegTensor<bfloat16_t> vreg_x_exp_odd_bf16_1;
        RegTensor<bfloat16_t> vreg_x_exp_bf16_1_pack;
        RegTensor<bfloat16_t> vreg_x_exp_bf16_1_packa;

        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg_all_b16 = CreateMask<uint16_t, MaskPattern::ALL>();
        MaskReg pregTailN = UpdateMask<float>(tailN);
        uint32_t sreg_1 = 1U;
        MaskReg pregOne = UpdateMask<float>(sreg_1);
        uint32_t sreg_92 = (uint32_t)128ULL;
        MaskReg preg_136 = UpdateMask<uint16_t>(sreg_92);
        std::conditional_t<AscendC::IsSameType<ElementP, bfloat16_t>::value, __ubuf__ bfloat16_t*, __ubuf__ half*>
            x_exp_1 = expUb + (mRound * 4);
        __ubuf__ float* srcUb0 = srcUb;
        __ubuf__ float* srcUb1 = srcUb0 + S2BaseSize;
        __ubuf__ float* srcUb2 = srcUb0 + S2BaseSize * 2;
        __ubuf__ float* srcUb3 = srcUb0 + S2BaseSize * 3;
        __ubuf__ float* srcUb4 = srcUb0 + S2BaseSize * (m / 4) * 4;
        Duplicate(max0Vreg, MIN_VALUE);
        Duplicate(max1Vreg, MIN_VALUE);
        Duplicate(max2Vreg, MIN_VALUE);
        Duplicate(max3Vreg, MIN_VALUE);
        if constexpr (IsCausal) {
            // Lane = Q row, scalar KV index. Build per-lane q positions once,
            // then scale/softcap/causal-mask each valid KV row in-register.
            RegTensor<int32_t> divisorVreg;
            RegTensor<int32_t> quotientVreg;
            RegTensor<int32_t> productVreg;
            RegTensor<int32_t> kvEndVreg;
            Duplicate(minMaskVreg, MIN_VALUE);
            Duplicate(divisorVreg, static_cast<int32_t>(qSBlockSize));
            Arange(qPosVreg, static_cast<int32_t>(rowStart));
            Div(quotientVreg, qPosVreg, divisorVreg, pregFull);
            Mul(productVreg, quotientVreg, divisorVreg, pregFull);
            Sub(qPosVreg, qPosVreg, productVreg, pregFull);
            Adds(qPosVreg, qPosVreg, qTileCenterStart, pregFull);
            Duplicate(kvEndVreg, static_cast<int32_t>(kvSStartIdx + static_cast<uint32_t>(m) - 1U));
            Min(qPosVreg, qPosVreg, kvEndVreg, pregFull);
            for (uint16_t r = 0; r < m; r++) {
                LoadAlign(src0Vreg, srcUb + r * S2BaseSize);
                ApplyCausalScaleMaskDn<HAS_SOFTCAP_>(src0Vreg, qPosVreg, minMaskVreg, pregFull, pregTailN, dScale,
                                                    dSoftcap, softcapVreg,
                                                    static_cast<int32_t>(kvSStartIdx + r));
                Max(max0Vreg, max0Vreg, src0Vreg, pregTailN);
            }
        } else {
            for (uint16_t i = 0; i < m / 4; i++) {
                LoadAlign(src0Vreg, srcUb0 + i * S2BaseSize * 4);
                LoadAlign(src1Vreg, srcUb1 + i * S2BaseSize * 4);
                LoadAlign(src2Vreg, srcUb2 + i * S2BaseSize * 4);
                LoadAlign(src3Vreg, srcUb3 + i * S2BaseSize * 4);
                Max(max0Vreg, max0Vreg, src0Vreg, pregTailN);
                Max(max1Vreg, max1Vreg, src1Vreg, pregTailN);
                Max(max2Vreg, max2Vreg, src2Vreg, pregTailN);
                Max(max3Vreg, max3Vreg, src3Vreg, pregTailN);
            }
            Max(max0Vreg, max0Vreg, max2Vreg, pregTailN);
            Max(max1Vreg, max1Vreg, max3Vreg, pregTailN);
            Max(max0Vreg, max0Vreg, max1Vreg, pregTailN);
            for (uint16_t i = 0; i < m % 4; i++) {
                LoadAlign(src4Vreg, srcUb4 + i * S2BaseSize);
                Max(max0Vreg, max0Vreg, src4Vreg, pregTailN);
            }
            Muls(max0Vreg, max0Vreg, dScale, pregTailN);
            if constexpr (HAS_SOFTCAP_) {
                ApplySoftcap(max0Vreg, softcapVreg, pregTailN, dSoftcap);
            }
        }

        if constexpr (isUpdate) {
            LoadAlign(max1Vreg, LastMaxUbStart);
            LoadAlign(lastExpSumVreg, lastExpSumUb);
            Adds(max0Vreg, max0Vreg, -rescaleThreshold, pregTailN);
            Max(max0Vreg, max0Vreg, max1Vreg, pregTailN);
            FusedExpSub(expMaxVreg, max1Vreg, max0Vreg, pregTailN);
            Mul(updateExpSumVreg, expMaxVreg, lastExpSumVreg, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb, expMaxVreg, pregTailN);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(LastMaxUbStart, max0Vreg, pregTailN);
            // Same contract as UpdateExpSumAndExpMax: hand the delayed rescale
            // the per-tile min(dm) so it can skip the rescale when it is 1.
            if (trackMin) {
                ReduceMin(minDmVreg, expMaxVreg, pregTailN);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(skipUb, minDmVreg, pregOne);
            }
        }

        StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM_B32>((__ubuf__ float*&)newMaxUb, max0Vreg, pregFull);

        Duplicate<float, AscendC::MicroAPI::MaskMergeMode::ZEROING, float>(sum0Vreg, 0, pregFull);
        Duplicate<float, AscendC::MicroAPI::MaskMergeMode::ZEROING, float>(sum1Vreg, 0, pregFull);
        Duplicate<float, AscendC::MicroAPI::MaskMergeMode::ZEROING, float>(sum2Vreg, 0, pregFull);
        Duplicate<float, AscendC::MicroAPI::MaskMergeMode::ZEROING, float>(sum3Vreg, 0, pregFull);

        for (uint16_t i = 0; i < mFirstTile; i++) {
            LoadAlign(src0Fp32Vreg, srcUb + i * S2BaseSize);
            LoadAlign(src1Fp32Vreg, srcUb + mRound * S2BaseSize / 4 + i * S2BaseSize);
            LoadAlign(src2Fp32Vreg, srcUb + mRound * S2BaseSize / 2 + i * S2BaseSize);
            LoadAlign(src3Fp32Vreg, srcUb + mRound * S2BaseSize / 2 + mRound * S2BaseSize / 4 + i * S2BaseSize);

            if constexpr (IsCausal) {
                uint16_t tileQuarter = mRound / 4;
                ApplyCausalScaleMaskDn<HAS_SOFTCAP_>(src0Fp32Vreg, qPosVreg, minMaskVreg, pregFull, pregTailN,
                                                    dScale, dSoftcap, softcapVreg,
                                                    static_cast<int32_t>(kvSStartIdx + i));
                ApplyCausalScaleMaskDn<HAS_SOFTCAP_>(src1Fp32Vreg, qPosVreg, minMaskVreg, pregFull, pregTailN,
                                                    dScale, dSoftcap, softcapVreg,
                                                    static_cast<int32_t>(kvSStartIdx + tileQuarter + i));
                ApplyCausalScaleMaskDn<HAS_SOFTCAP_>(src2Fp32Vreg, qPosVreg, minMaskVreg, pregFull, pregTailN,
                                                    dScale, dSoftcap, softcapVreg,
                                                    static_cast<int32_t>(kvSStartIdx + mRound / 2 + i));
                ApplyCausalScaleMaskDn<HAS_SOFTCAP_>(
                    src3Fp32Vreg, qPosVreg, minMaskVreg, pregFull, pregTailN, dScale, dSoftcap, softcapVreg,
                    static_cast<int32_t>(kvSStartIdx + mRound / 2 + tileQuarter + i));
            } else {
                Muls(src0Fp32Vreg, src0Fp32Vreg, dScale, pregTailN);
                Muls(src1Fp32Vreg, src1Fp32Vreg, dScale, pregTailN);
                Muls(src2Fp32Vreg, src2Fp32Vreg, dScale, pregTailN);
                Muls(src3Fp32Vreg, src3Fp32Vreg, dScale, pregTailN);

                if constexpr (HAS_SOFTCAP_) {
                    ApplySoftcap(src0Fp32Vreg, softcapVreg, pregTailN, dSoftcap);
                    ApplySoftcap(src1Fp32Vreg, softcapVreg, pregTailN, dSoftcap);
                    ApplySoftcap(src2Fp32Vreg, softcapVreg, pregTailN, dSoftcap);
                    ApplySoftcap(src3Fp32Vreg, softcapVreg, pregTailN, dSoftcap);
                }
            }

            FusedExpSub(exp0Fp32Vreg, src0Fp32Vreg, max0Vreg, pregTailN);
            FusedExpSub(exp1Fp32Vreg, src1Fp32Vreg, max0Vreg, pregTailN);
            FusedExpSub(exp2Fp32Vreg, src2Fp32Vreg, max0Vreg, pregTailN);
            FusedExpSub(exp3Fp32Vreg, src3Fp32Vreg, max0Vreg, pregTailN);

            if constexpr (AscendC::IsSameType<ElementP, bfloat16_t>::value) {
                Cast<bfloat16_t, float, castTraitZero>(vreg_x_exp_even_bf16, exp0Fp32Vreg, pregFull);
                Cast<bfloat16_t, float, castTraitZero>(vreg_x_exp_odd_bf16, exp2Fp32Vreg, pregFull);
                DeInterleave(vreg_x_exp_bf16_pack, vreg_x_exp_bf16_packa, vreg_x_exp_even_bf16, vreg_x_exp_odd_bf16);
                Cast<bfloat16_t, float, castTraitZero>(vreg_x_exp_even_bf16_1, exp1Fp32Vreg, pregFull);
                Cast<bfloat16_t, float, castTraitZero>(vreg_x_exp_odd_bf16_1, exp3Fp32Vreg, pregFull);
                DeInterleave(vreg_x_exp_bf16_1_pack, vreg_x_exp_bf16_1_packa, vreg_x_exp_even_bf16_1,
                             vreg_x_exp_odd_bf16_1);
                StoreAlign<bfloat16_t, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    ((__ubuf__ bfloat16_t*&)expUb), vreg_x_exp_bf16_pack, blockStride, 1, preg_136);

                if constexpr (mTileNum >= MAligendTileNum::Zero) {
                    Add(sum0Vreg, exp0Fp32Vreg, sum0Vreg, pregTailN);
                }
                if constexpr (mTileNum >= MAligendTileNum::Two) {
                    Add(sum2Vreg, exp2Fp32Vreg, sum2Vreg, pregTailN);
                }
                StoreAlign<bfloat16_t, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    ((__ubuf__ bfloat16_t*&)x_exp_1), vreg_x_exp_bf16_1_pack, blockStride, 1, preg_136);
                if constexpr (mTileNum >= MAligendTileNum::One) {
                    Add(sum1Vreg, exp1Fp32Vreg, sum1Vreg, pregTailN);
                }
                if constexpr (mTileNum >= MAligendTileNum::Three) {
                    Add(sum3Vreg, exp3Fp32Vreg, sum3Vreg, pregTailN);
                }
            } else {
                Cast<half, float, castTraitZero>(vreg_x_exp_even_f16, exp0Fp32Vreg, pregFull);
                Cast<half, float, castTraitZero>(vreg_x_exp_odd_f16, exp2Fp32Vreg, pregFull);
                DeInterleave(vreg_x_exp_f16_pack, vreg_x_exp_f16_packa, vreg_x_exp_even_f16, vreg_x_exp_odd_f16);
                Cast<half, float, castTraitZero>(vreg_x_exp_even_f16_1, exp1Fp32Vreg, pregFull);
                Cast<half, float, castTraitZero>(vreg_x_exp_odd_f16_1, exp3Fp32Vreg, pregFull);
                DeInterleave(vreg_x_exp_f16_1_pack, vreg_x_exp_f16_1_packa, vreg_x_exp_even_f16_1,
                             vreg_x_exp_odd_f16_1);
                StoreAlign<half, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    ((__ubuf__ half*&)expUb), vreg_x_exp_f16_pack, blockStride, 1, preg_136);

                if constexpr (mTileNum >= MAligendTileNum::Zero) {
                    Add(sum0Vreg, exp0Fp32Vreg, sum0Vreg, pregTailN);
                }
                if constexpr (mTileNum >= MAligendTileNum::Two) {
                    Add(sum2Vreg, exp2Fp32Vreg, sum2Vreg, pregTailN);
                }
                StoreAlign<half, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                           AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    ((__ubuf__ half*&)x_exp_1), vreg_x_exp_f16_1_pack, blockStride, 1, preg_136);
                if constexpr (mTileNum >= MAligendTileNum::One) {
                    Add(sum1Vreg, exp1Fp32Vreg, sum1Vreg, pregTailN);
                }
                if constexpr (mTileNum >= MAligendTileNum::Three) {
                    Add(sum3Vreg, exp3Fp32Vreg, sum3Vreg, pregTailN);
                }
            }
        }
        if constexpr (mTileNum < MAligendTileNum::Four) {
            for (uint16_t i = mFirstTile; i < mRound / 4; i++) {
                LoadAlign(src0Fp32Vreg, srcUb + i * S2BaseSize);
                LoadAlign(src1Fp32Vreg, srcUb + mRound * S2BaseSize / 4 + i * S2BaseSize);
                LoadAlign(src2Fp32Vreg, srcUb + mRound * S2BaseSize / 2 + i * S2BaseSize);
                LoadAlign(src3Fp32Vreg, srcUb + mRound * S2BaseSize / 2 + mRound * S2BaseSize / 4 + i * S2BaseSize);

                Muls(src0Fp32Vreg, src0Fp32Vreg, dScale, pregTailN);
                Muls(src1Fp32Vreg, src1Fp32Vreg, dScale, pregTailN);
                Muls(src2Fp32Vreg, src2Fp32Vreg, dScale, pregTailN);
                Muls(src3Fp32Vreg, src3Fp32Vreg, dScale, pregTailN);

                if constexpr (HAS_SOFTCAP_) {
                    ApplySoftcap(src0Fp32Vreg, softcapVreg, pregTailN, dSoftcap);
                    ApplySoftcap(src1Fp32Vreg, softcapVreg, pregTailN, dSoftcap);
                    ApplySoftcap(src2Fp32Vreg, softcapVreg, pregTailN, dSoftcap);
                    ApplySoftcap(src3Fp32Vreg, softcapVreg, pregTailN, dSoftcap);
                }

                FusedExpSub(exp0Fp32Vreg, src0Fp32Vreg, max0Vreg, pregTailN);
                FusedExpSub(exp1Fp32Vreg, src1Fp32Vreg, max0Vreg, pregTailN);
                FusedExpSub(exp2Fp32Vreg, src2Fp32Vreg, max0Vreg, pregTailN);
                FusedExpSub(exp3Fp32Vreg, src3Fp32Vreg, max0Vreg, pregTailN);

                if constexpr (AscendC::IsSameType<ElementP, bfloat16_t>::value) {
                    Cast<bfloat16_t, float, castTraitZero>(vreg_x_exp_even_bf16, exp0Fp32Vreg, pregFull);
                    Cast<bfloat16_t, float, castTraitZero>(vreg_x_exp_odd_bf16, exp2Fp32Vreg, pregFull);
                    DeInterleave(vreg_x_exp_bf16_pack, vreg_x_exp_bf16_packa, vreg_x_exp_even_bf16,
                                 vreg_x_exp_odd_bf16);
                    Cast<bfloat16_t, float, castTraitZero>(vreg_x_exp_even_bf16_1, exp1Fp32Vreg, pregFull);
                    Cast<bfloat16_t, float, castTraitZero>(vreg_x_exp_odd_bf16_1, exp3Fp32Vreg, pregFull);
                    DeInterleave(vreg_x_exp_bf16_1_pack, vreg_x_exp_bf16_1_packa, vreg_x_exp_even_bf16_1,
                                 vreg_x_exp_odd_bf16_1);
                    StoreAlign<bfloat16_t, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                               AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                        ((__ubuf__ bfloat16_t*&)expUb), vreg_x_exp_bf16_pack, blockStride, 1, preg_136);

                    if constexpr (mTileNum > MAligendTileNum::Zero) {
                        Add(sum0Vreg, exp0Fp32Vreg, sum0Vreg, pregTailN);
                    }
                    if constexpr (mTileNum > MAligendTileNum::Two) {
                        Add(sum2Vreg, exp2Fp32Vreg, sum2Vreg, pregTailN);
                    }
                    StoreAlign<bfloat16_t, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                               AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                        ((__ubuf__ bfloat16_t*&)x_exp_1), vreg_x_exp_bf16_1_pack, blockStride, 1, preg_136);
                    if constexpr (mTileNum > MAligendTileNum::One) {
                        Add(sum1Vreg, exp1Fp32Vreg, sum1Vreg, pregTailN);
                    }
                } else {
                    Cast<half, float, castTraitZero>(vreg_x_exp_even_f16, exp0Fp32Vreg, pregFull);
                    Cast<half, float, castTraitZero>(vreg_x_exp_odd_f16, exp2Fp32Vreg, pregFull);
                    DeInterleave(vreg_x_exp_f16_pack, vreg_x_exp_f16_packa, vreg_x_exp_even_f16, vreg_x_exp_odd_f16);
                    Cast<half, float, castTraitZero>(vreg_x_exp_even_f16_1, exp1Fp32Vreg, pregFull);
                    Cast<half, float, castTraitZero>(vreg_x_exp_odd_f16_1, exp3Fp32Vreg, pregFull);
                    DeInterleave(vreg_x_exp_f16_1_pack, vreg_x_exp_f16_1_packa, vreg_x_exp_even_f16_1,
                                 vreg_x_exp_odd_f16_1);
                    StoreAlign<half, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                               AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                        ((__ubuf__ half*&)expUb), vreg_x_exp_f16_pack, blockStride, 1, preg_136);

                    if constexpr (mTileNum > MAligendTileNum::Zero) {
                        Add(sum0Vreg, exp0Fp32Vreg, sum0Vreg, pregTailN);
                    }
                    if constexpr (mTileNum > MAligendTileNum::Two) {
                        Add(sum2Vreg, exp2Fp32Vreg, sum2Vreg, pregTailN);
                    }
                    StoreAlign<half, AscendC::MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                               AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                        ((__ubuf__ half*&)x_exp_1), vreg_x_exp_f16_1_pack, blockStride, 1, preg_136);
                    if constexpr (mTileNum > MAligendTileNum::One) {
                        Add(sum1Vreg, exp1Fp32Vreg, sum1Vreg, pregTailN);
                    }
                }
            }
        }
        Add(sum0Vreg, sum0Vreg, sum2Vreg, pregFull);
        Add(sum1Vreg, sum1Vreg, sum3Vreg, pregFull);
        Add(sum0Vreg, sum0Vreg, sum1Vreg, pregFull);
        if constexpr (isUpdate) {
            Add(updateExpSumVreg, updateExpSumVreg, sum0Vreg, pregFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(lastExpSumUb, updateExpSumVreg, pregFull);
        }
        StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM_B32>((__ubuf__ float*&)expSumUb, sum0Vreg, pregFull);
    }

    template <typename ElementS>
    __simd_vf__ static inline void CastExpSumAndExpMax(__ubuf__ float* sumUb, __ubuf__ float* maxUb,
                                                       __ubuf__ ElementS* expSumUb, __ubuf__ ElementS* nowMaxUb,
                                                       uint16_t mLoops, uint32_t tailM)
    {
        using namespace AscendC::MicroAPI;

        constexpr static CastTrait castTrait = {
            RegLayout::ZERO,
            SatMode::UNKNOWN,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::UNKNOWN,
        };

        RegTensor<ElementS> nowMaxVreg0;
        RegTensor<ElementS> nowMaxVreg1;
        RegTensor<ElementS> nowMaxTmpVreg;
        RegTensor<float> nowMaxFloatVreg;
        RegTensor<ElementS> brcExpSumVreg0;
        RegTensor<ElementS> brcExpSumVreg1;
        RegTensor<ElementS> brcExpSumTmpVreg;
        RegTensor<float> brcExpSumFloatVreg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailM = UpdateMask<float>(tailM);
        MaskReg pregNowMaxFull = CreateMask<ElementS, MaskPattern::ALL>();
        for (int16_t i = 0; i < mLoops; ++i) {
            LoadAlign(nowMaxTmpVreg, nowMaxUb + i * FLOAT_REP_SIZE);
            Interleave(nowMaxVreg0, nowMaxVreg1, nowMaxTmpVreg, nowMaxTmpVreg);
            Cast<float, ElementS, castTrait>(nowMaxFloatVreg, nowMaxVreg0, pregNowMaxFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(maxUb + i * FLOAT_REP_SIZE, nowMaxFloatVreg, pregFull);

            LoadAlign(brcExpSumTmpVreg, expSumUb + i * FLOAT_REP_SIZE);
            Interleave(brcExpSumVreg0, brcExpSumVreg1, brcExpSumTmpVreg, brcExpSumTmpVreg);
            Cast<float, ElementS, castTrait>(brcExpSumFloatVreg, brcExpSumVreg0, pregNowMaxFull);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb + i * FLOAT_REP_SIZE, brcExpSumFloatVreg, pregFull);
        }
        LoadAlign(nowMaxTmpVreg, nowMaxUb + mLoops * FLOAT_REP_SIZE);
        Interleave(nowMaxVreg0, nowMaxVreg1, nowMaxTmpVreg, nowMaxTmpVreg);
        Cast<float, ElementS, castTrait>(nowMaxFloatVreg, nowMaxVreg0, pregNowMaxFull);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(maxUb + mLoops * FLOAT_REP_SIZE, nowMaxFloatVreg, pregTailM);

        LoadAlign(brcExpSumTmpVreg, expSumUb + mLoops * FLOAT_REP_SIZE);
        Interleave(brcExpSumVreg0, brcExpSumVreg1, brcExpSumTmpVreg, brcExpSumTmpVreg);
        Cast<float, ElementS, castTrait>(brcExpSumFloatVreg, brcExpSumVreg0, pregNowMaxFull);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb + mLoops * FLOAT_REP_SIZE, brcExpSumFloatVreg, pregTailM);
    }

    template <typename ElementS>
    __simd_vf__ static inline void UpdateExpSumAndExpMax(__ubuf__ float* sumUb, __ubuf__ float* expMaxUb,
                                                         __ubuf__ float* maxUb, __ubuf__ ElementS* expSumUb,
                                                         __ubuf__ ElementS* nowMaxUb, uint16_t mLoops, uint32_t tailM,
                                                         __ubuf__ float* skipUb, bool trackMin)
    {
        using namespace AscendC::MicroAPI;

        constexpr static CastTrait castTrait = {
            RegLayout::ZERO,
            SatMode::UNKNOWN,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::UNKNOWN,
        };

        RegTensor<ElementS> nowMaxVreg0;
        RegTensor<ElementS> nowMaxVreg1;
        RegTensor<ElementS> nowMaxTmpVreg;
        RegTensor<float> nowMaxFloatVreg;
        RegTensor<float> lastMaxVreg;
        RegTensor<float> expMaxVreg;
        RegTensor<float> lastExpSumVreg;
        RegTensor<ElementS> brcExpSumVreg0;
        RegTensor<ElementS> brcExpSumVreg1;
        RegTensor<ElementS> brcExpSumTmpVreg;
        RegTensor<float> brcExpSumFloatVreg;
        RegTensor<float> updateExpSumVreg;
        RegTensor<float> minDmVreg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailM = UpdateMask<float>(tailM);
        uint32_t sreg_1 = 1U;
        MaskReg pregOne = UpdateMask<float>(sreg_1);
        MaskReg pregNowMaxFull = CreateMask<ElementS, MaskPattern::ALL>();
        LoadAlign(lastMaxVreg, maxUb);
        LoadAlign(nowMaxTmpVreg, nowMaxUb);
        FusedExpSub(expMaxVreg, lastMaxVreg, nowMaxTmpVreg, pregFull);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb, expMaxVreg, pregFull);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(maxUb, nowMaxTmpVreg, pregFull);
        // dm is still live in a register: reduce it now and hand the delayed
        // rescale a single scalar instead of making it re-reduce dm later.
        if (trackMin) {
            ReduceMin(minDmVreg, expMaxVreg, pregTailM);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(skipUb, minDmVreg, pregOne);
        }

        LoadAlign(lastExpSumVreg, sumUb);
        LoadAlign(brcExpSumTmpVreg, expSumUb);
        Mul(updateExpSumVreg, expMaxVreg, lastExpSumVreg, pregFull);
        Add(updateExpSumVreg, updateExpSumVreg, brcExpSumTmpVreg, pregFull);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, updateExpSumVreg, pregFull);
    }
};
} // namespace Catlass::Epilogue::Block

#endif // EPILOGUE_BLOCK_BLOCK_EPILOGUE_FLASH_ATTENTION_SOFTMAX_HIGH_PREC_HPP_T
