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

#ifndef EPILOGUE_BLOCK_BLOCK_EPILOGUE_FLASH_ATTENTION_RESCALE_O_HPP_T
#define EPILOGUE_BLOCK_BLOCK_EPILOGUE_FLASH_ATTENTION_RESCALE_O_HPP_T

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include <limits>
#include <type_traits>
#include "kernel_common.hpp"
#include "fa_block.h"
#include "fwd_resource_plan.h"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"

namespace Catlass::Epilogue::Block {

template <class ElementO_, class ElementOTmp_, class ElementS_, class ElementKV_, class TileCopy_,
          class OTmpSrcPos_ // the src TPosition of pv res, viable configurations: GM/L0C
          >
class BlockEpilogue<EpilogueFARescaleO, ElementO_, ElementOTmp_, ElementS_, ElementKV_, TileCopy_, OTmpSrcPos_> {
  public:
    using DispatchPolicy = EpilogueFARescaleO;
    using ElementKV = ElementKV_;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementO = ElementO_;
    using ElementOTmp = ElementOTmp_;
    using SMDtype = ElementS_;
    using TileCopy = TileCopy_;
    using OTmpSrcPos = OTmpSrcPos_;

    using CopyUbToGmO = typename TileCopy::CopyUbToGmO;

    static constexpr bool FULL_QUANT_FP8 = std::is_same_v<ElementKV, float8_e4m3_t>;
    static constexpr uint32_t UB_OTMP_BUF_STAGES = FULL_QUANT_FP8 ? 1 : 2;
    static constexpr float P_SCALE_RECIPROCAL = 1.0f / 256.0f;
    static constexpr uint32_t UB_UINT8_BLOCK_SIZE = 32768;
    static constexpr uint32_t DM_UB_GLOBAL_ELEM_NUM = 64;
    static constexpr uint32_t RESCALE_ROW_MAX_ELEM_NUM = 64;
    static constexpr uint32_t RESCALE_COL_MAX_ELEM_NUM = 128;
    static constexpr uint32_t FLOAT_BLOCK_SIZE = 8;
    static constexpr uint32_t VECTOR_SIZE = 128;
    // Must match online_softmax.hpp: one 32B block per in-flight tile holding
    // min(dm) of that tile, written by the online softmax that produces dm.
    static constexpr uint32_t SKIP_UB_SLOT_ELEM_NUM = 8;

    __aicore__ inline BlockEpilogue(Arch::Resource<ArchTag>& resource, bool enableRescaleSkip_ = false)
    {
        enableRescaleSkip = enableRescaleSkip_;
        constexpr uint32_t LO_UB_TENSOR_OFFSET = 4 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t GO_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t LM_UB_TENSOR_OFFSET = 7 * UB_UINT8_BLOCK_SIZE;
        // Must match online_softmax.hpp: lm/gm/gl hold one slot per in-flight
        // task so a delayed rescale reads the statistics of its own task.
        constexpr uint32_t GM_UB_TENSOR_OFFSET = LM_UB_TENSOR_OFFSET + fa950_stats::STATS_BYTES;
        constexpr uint32_t DM_UB_TENSOR_OFFSET = GM_UB_TENSOR_OFFSET + fa950_stats::STATS_BYTES;
        constexpr uint32_t SKIP_UB_TENSOR_OFFSET = DM_UB_TENSOR_OFFSET + 3 * 64 * sizeof(float);
        constexpr uint32_t LL_UB_TENSOR_OFFSET = SKIP_UB_TENSOR_OFFSET + 3 * SKIP_UB_SLOT_ELEM_NUM * sizeof(float);
        constexpr uint32_t GL_UB_TENSOR_OFFSET = LL_UB_TENSOR_OFFSET + 64 * sizeof(float);
        static_assert(GL_UB_TENSOR_OFFSET + fa950_stats::STATS_BYTES <= ArchTag::UB_SIZE,
                      "rescale UB layout exceeds UB");

        for (uint32_t i = 0; i < UB_OTMP_BUF_STAGES; i++) {
            loUbTensor[i] =
                resource.ubBuf.template GetBufferByByte<ElementOTmp>(LO_UB_TENSOR_OFFSET + i * UB_UINT8_BLOCK_SIZE);
        }
        goUbTensor32 = resource.ubBuf.template GetBufferByByte<ElementOTmp>(GO_UB_TENSOR_OFFSET);
        goUbTensor16 = resource.ubBuf.template GetBufferByByte<ElementO>(GO_UB_TENSOR_OFFSET);
        glUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(0);
        lmUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(0);
        gmUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(0);
        dmUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(DM_UB_TENSOR_OFFSET);
        skipUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(SKIP_UB_TENSOR_OFFSET);
        for (uint32_t i = 0; i < fa950_stats::STATS_TASK_STAGES; ++i) {
            lmSlotByteOff_[i] = LM_UB_TENSOR_OFFSET + i * fa950_stats::STATS_SLOT_BYTES;
            gmSlotByteOff_[i] = GM_UB_TENSOR_OFFSET + i * fa950_stats::STATS_SLOT_BYTES;
            glSlotByteOff_[i] = GL_UB_TENSOR_OFFSET + i * fa950_stats::STATS_SLOT_BYTES;
        }
        SetStatsSlot(0U);
    }
    __aicore__ static constexpr uint32_t OtmpCols(uint32_t loBytes, uint32_t dv)
    {
        const uint32_t planCols = loBytes / (64U * sizeof(float));
        const uint32_t colAligned64 = RoundUp(dv, 64U);
        return colAligned64 < planCols ? colAligned64 : planCols;
    }

    __aicore__ inline BlockEpilogue(Arch::Resource<ArchTag>& resource, const UBufTileHelper& ub)
    {
        for (uint32_t i = 0; i < UB_OTMP_BUF_STAGES; ++i) {
            loUbTensor[i] =
                resource.ubBuf.template GetBufferByByte<ElementOTmp>(ub.loStartOffset + ub.loBufferBytes * i);
        }
        goUbTensor32 = resource.ubBuf.template GetBufferByByte<ElementOTmp>(ub.goStartOffset);
        goUbTensor16 = resource.ubBuf.template GetBufferByByte<ElementO>(ub.goStartOffset);
        lmUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(0);
        gmUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(0);
        dmUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(ub.dmStartOffset);
        // The FP8 path (the only user of this ctor) never enables the rescale
        // skip, so no dedicated scratch is carved out of its UB budget.
        skipUbTensor32 = dmUbTensor32;
        glUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(0);
        for (uint32_t i = 0; i < fa950_stats::STATS_TASK_STAGES; ++i) {
            lmSlotByteOff_[i] = ub.lmStartOffset + i * fa950_stats::STATS_SLOT_BYTES;
            gmSlotByteOff_[i] = ub.gmStartOffset + i * fa950_stats::STATS_SLOT_BYTES;
            glSlotByteOff_[i] = ub.glStartOffset + i * fa950_stats::STATS_SLOT_BYTES;
        }
        SetStatsSlot(0U);
    }

    // Read the row statistics belonging to the tile's task. Only byte offsets
    // move: selecting a slot must not copy whole LocalTensor descriptors, which
    // is what made the AIV scalar path dominate the forward kernel.
    __aicore__ inline void SetStatsSlot(uint32_t slot)
    {
        lmByteOff_ = lmSlotByteOff_[slot];
        gmByteOff_ = gmSlotByteOff_[slot];
        glByteOff_ = glSlotByteOff_[slot];
    }

    __aicore__ inline void SetTaskSink(uint32_t qNStartIdx, uint32_t qNBlockSize, bool applySink)
    {
        qNStartIdx_ = qNStartIdx;
        qNBlockSize_ = qNBlockSize;
        applySink_ = hasSink_ && applySink;
    }

    // Fold per-head learnable_sink into the task's final FP32 row statistics
    // once at epilogue finalize time (matching FA4 finalize-time sink):
    //   mNew = max(m, s),  lNew = l * exp(m - mNew) + exp(s - mNew)
    //   glDiv = l + exp(s - m)  (stored in LM scratch for O = GO / glDiv)
    // Online softmax tiles stay identical to the no-sink path so P keeps its
    // full [0, 1] dynamic range in BF16/FP16 with no subnormal loss.
    __simd_vf__ static inline void ApplySinkVF(__ubuf__ float* gmUb, __ubuf__ float* glUb, __ubuf__ float* lmUb,
                                               uint32_t rowCount)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> mReg, lReg, sReg;
        RegTensor<float> mNew, corr, expSink, lNew;
        RegTensor<float> diff, diffClamped, expDiff, glDiv;
        RegTensor<float> oneReg, infReg;
        uint32_t remaining = rowCount;
        MaskReg mask =
            rowCount == RESCALE_ROW_MAX_ELEM_NUM ? CreateMask<float, MaskPattern::ALL>() : UpdateMask<float>(remaining);
        LoadAlign<float, LoadDist::DIST_NORM>(mReg, gmUb);
        LoadAlign<float, LoadDist::DIST_NORM>(lReg, glUb);
        LoadAlign<float, LoadDist::DIST_NORM>(sReg, lmUb);

        Duplicate(oneReg, 1.0f);
        Duplicate(infReg, std::numeric_limits<float>::infinity());

        MaskReg emptyMask;
        Compares<float, AscendC::CMPMODE::LE>(emptyMask, mReg, -1.0e37f, mask);

        Max(mNew, mReg, sReg, mask);
        ExpSub(corr, mReg, mNew, mask);
        ExpSub(expSink, sReg, mNew, mask);
        Mul(lNew, lReg, corr, mask);
        Add(lNew, lNew, expSink, mask);
        Select(mNew, sReg, mNew, emptyMask);
        Select(lNew, oneReg, lNew, emptyMask);

        Sub(diff, sReg, mReg, mask);
        MaskReg hugeMask;
        Compares<float, AscendC::CMPMODE::GT>(hugeMask, diff, 87.0f, mask);
        Mins(diffClamped, diff, 87.0f, mask);
        Exp(expDiff, diffClamped, mask);
        Add(glDiv, lReg, expDiff, mask);
        Select(glDiv, infReg, glDiv, hugeMask);
        Select(glDiv, infReg, glDiv, emptyMask);

        StoreAlign<float, StoreDist::DIST_NORM_B32>(gmUb, mNew, mask);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(glUb, lNew, mask);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(lmUb, glDiv, mask);
    }

    __aicore__ inline void ApplySinkAtFinalize(uint32_t rowStart, uint32_t rowCount, uint32_t qSBlockSize)
    {
        auto lmSlot = lmUbTensor32[lmByteOff_ / sizeof(float)];
        if (qNBlockSize_ == 1U) {
            float sinkVal = gSink_.GetValue(qNStartIdx_);
            AscendC::Duplicate(lmSlot, sinkVal, RESCALE_ROW_MAX_ELEM_NUM);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            uint32_t groupRow = rowStart;
            uint32_t ubIdx = 0U;
            uint32_t remaining = rowCount;
            while (remaining > 0U) {
                uint32_t headOff = groupRow / qSBlockSize;
                uint32_t localS = groupRow % qSBlockSize;
                uint32_t count = qSBlockSize - localS;
                count = count < remaining ? count : remaining;
                float sinkVal = gSink_.GetValue(qNStartIdx_ + headOff);
                for (uint32_t r = 0U; r < count; ++r) {
                    lmSlot.SetValue(ubIdx + r, sinkVal);
                }
                groupRow += count;
                ubIdx += count;
                remaining -= count;
            }
            for (uint32_t r = rowCount; r < RESCALE_ROW_MAX_ELEM_NUM; ++r) {
                lmSlot.SetValue(r, 0.0f);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
        }
        ApplySinkVF((__ubuf__ float*)GmAddr(), (__ubuf__ float*)GlAddr(), (__ubuf__ float*)LmAddr(), rowCount);
        AscendC::PipeBarrier<PIPE_V>();
    }

    template <class Resource>
    __aicore__ inline BlockEpilogue(Resource& resource, const fa950_plan::UbPlan& ub, bool enableRescaleSkip_ = false,
                                    GM_ADDR sink = nullptr)
    {
        enableRescaleSkip = enableRescaleSkip_;
        if (sink != nullptr) {
            gSink_.SetGlobalBuffer((__gm__ float*)sink);
            hasSink_ = true;
        }
        // The three per-tile skip slots follow the extra task statistics in
        // the UB tail, at the same offset used by online softmax.
        skipUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(
            ub.total + (fa950_stats::STATS_TASK_STAGES - 1U) * 3U * fa950_stats::STATS_SLOT_BYTES);
        otmpStages_ = ub.otmpStages;
        loRowBytes_ = ub.goBytes;
        for (uint32_t i = 0; i < otmpStages_; ++i) {
            loUbTensor[i] = resource.ubBuf.template GetBufferByByte<ElementOTmp>(ub.lo + ub.loBytes * i);
        }
        goUbTensor32 = resource.ubBuf.template GetBufferByByte<ElementOTmp>(ub.go);
        goUbTensor16 = resource.ubBuf.template GetBufferByByte<ElementO>(ub.go);
        lmUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(0);
        gmUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(0);
        dmUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(ub.dm);
        glUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(0);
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
        if (ub.lseBytes != 0U) {
            lseOutUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(ub.lse);
            hasLseScratch_ = true;
        }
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

    // Clear O rows whose absolute Q-token index falls outside the SWA-valid
    // range [delEndRow, delStartRow).  Logical UB rows are S/N combined:
    //   localS = groupRow % qSBlockSize, absQ = qSTileStart + localS
    // so each head replica of the same token is cleared together when qN>1.
    __aicore__ inline void ZeroInvalidSwaRows(uint32_t rowNumCurSubCore, uint32_t embedRound,
                                              uint32_t rowOffsetCurSubCore, uint32_t qSBlockSize, int32_t delStartRow,
                                              int32_t delEndRow, uint32_t qSeqlen, uint32_t qSTileStart)
    {
        if (qSeqlen == 0U || qSBlockSize == 0U) {
            return;
        }
        if (delStartRow == 0 && delEndRow == static_cast<int32_t>(qSeqlen)) {
            return;
        }
        for (uint32_t i = 0; i < rowNumCurSubCore; ++i) {
            const uint32_t groupRow = rowOffsetCurSubCore + i;
            const uint32_t localS = groupRow % qSBlockSize;
            const int32_t absQ = static_cast<int32_t>(qSTileStart + localS);
            const bool clearTail = (delStartRow != 0) && (absQ >= delStartRow);
            const bool clearHead = (delEndRow != static_cast<int32_t>(qSeqlen)) && (absQ < delEndRow);
            if (clearTail || clearHead) {
                AscendC::Duplicate(goUbTensor16[i * embedRound], static_cast<ElementO>(0), embedRound);
            }
        }
    }

    // Mirror ZeroInvalidSwaRows for LSE: invalid tokens get +inf (host/emptySpan
    // convention), written into the Brcb-expanded LSE scratch (goUbTensor32).
    __aicore__ inline void InvalidSwaLseRows(uint32_t rowStart, uint32_t rowCount, uint32_t qSBlockSize,
                                             int32_t delStartRow, int32_t delEndRow, uint32_t qSeqlen,
                                             uint32_t qSTileStart)
    {
        if (qSeqlen == 0U || qSBlockSize == 0U || rowCount == 0U) {
            return;
        }
        if (delStartRow == 0 && delEndRow == static_cast<int32_t>(qSeqlen)) {
            return;
        }
        for (uint32_t i = 0; i < rowCount; ++i) {
            const uint32_t groupRow = rowStart + i;
            const uint32_t localS = groupRow % qSBlockSize;
            const int32_t absQ = static_cast<int32_t>(qSTileStart + localS);
            const bool clearTail = (delStartRow != 0) && (absQ >= delStartRow);
            const bool clearHead = (delEndRow != static_cast<int32_t>(qSeqlen)) && (absQ < delEndRow);
            if (clearTail || clearHead) {
                AscendC::Duplicate(goUbTensor32[i * FLOAT_BLOCK_SIZE], std::numeric_limits<float>::infinity(),
                                   FLOAT_BLOCK_SIZE);
            }
        }
    }

    template <uint32_t ColBlocks, bool HeadDimAligned64, bool CastOutput>
    __aicore__ inline void FinalizeOutput(__ubuf__ ElementOTmp* go, __ubuf__ ElementOTmp* previousGo,
                                          __ubuf__ ElementOTmp* lo, __ubuf__ ElementOTmp* dm, __ubuf__ ElementOTmp* gl,
                                          uint32_t rows, uint32_t cols, uint32_t stride, uint32_t tailCols, bool first,
                                          bool skipRescale)
    {
        if (first) {
            DivFuncLastAndFirstGeneric<ElementOTmp, ColBlocks, HeadDimAligned64, CastOutput>(
                go, lo, gl, rows, cols, stride, tailCols, vDequantScale_);
        } else if (skipRescale) {
            AddDivFuncLastNotFirst<ElementOTmp, ColBlocks, HeadDimAligned64, CastOutput>(go, previousGo, lo, gl, rows,
                                                                                         cols, stride, tailCols);
        } else {
            RescaleFuncLastNotFirstGeneric<ElementOTmp, ColBlocks, HeadDimAligned64, CastOutput>(
                go, previousGo, lo, dm, gl, rows, cols, stride, tailCols, vDequantScale_);
        }
    }

    template <uint32_t ColBlocks, bool HeadDimAligned64, class TensorDst>
    __aicore__ inline void
    SubCoreCompute(TensorDst& gOTensorTlaTile, uint32_t colStride, uint32_t curTileMod, uint32_t ubOTmpBufId,
                   bool isFirstKvSTile, bool isLastKvSTile, Arch::CrossCoreFlag pvReadyFlag, uint32_t zeroRowCount,
                   uint32_t tailCols, bool skipOutput = false, uint32_t rowOffsetCurSubCore = 0,
                   uint32_t qSBlockSize = 1, int32_t delStartRow = 0, int32_t delEndRow = 0, uint32_t qSeqlen = 0,
                   uint32_t qSTileStart = 0, AscendC::GlobalTensor<float> gPartialO = {},
                   AscendC::GlobalTensor<float> gPartialLse = {}, bool writePartial = false, uint32_t partialId = 0,
                   uint32_t fdRowCapacity = 0, uint32_t fdLseSubStride = 0, bool checkDm = true)
    {
        uint32_t rowNumCurSubCore = tla::get<0>(gOTensorTlaTile.shape());
        uint32_t colNumCurSubCore = tla::get<1>(gOTensorTlaTile.shape());

        __ubuf__ ElementOTmp* goUb = (__ubuf__ ElementOTmp*)goUbTensor32.GetPhyAddr();
        __ubuf__ ElementOTmp* loUb = (__ubuf__ ElementOTmp*)loUbTensor[ubOTmpBufId].GetPhyAddr();
        __ubuf__ ElementOTmp* glUb = (__ubuf__ ElementOTmp*)GlAddr();
        __ubuf__ ElementOTmp* dmUb =
            (__ubuf__ ElementOTmp*)dmUbTensor32[curTileMod * DM_UB_GLOBAL_ELEM_NUM].GetPhyAddr();

        // Retain the first PV in its OTmp slot instead of copying it into GO.
        // The next rescale reads it straight from that slot as the running O,
        // and releases the slot together with its own pv flag.
        if constexpr (!FULL_QUANT_FP8) {
            if (otmpStages_ == 2U && isFirstKvSTile && !isLastKvSTile && zeroRowCount == 0U) {
                heldFirstBuf_ = static_cast<int32_t>(ubOTmpBufId);
                return;
            }
        }
        __ubuf__ ElementOTmp* previousGoUb = goUb;
        Arch::CrossCoreFlag heldFlag(0);
        if (heldFirstBuf_ >= 0) {
            // Same per-slot flag the PV side signalled when it finished the
            // retained tile; consume it now and re-set it after the update.
            heldFlag = Arch::CrossCoreFlag(static_cast<Arch::FlagID>(
                static_cast<int32_t>(pvReadyFlag.id) + heldFirstBuf_ - static_cast<int32_t>(ubOTmpBufId)));
            WaitCrossCoreSync<4, PIPE_V>(heldFlag);
            previousGoUb = (__ubuf__ ElementOTmp*)loUbTensor[heldFirstBuf_].GetPhyAddr();
        }
        WaitCrossCoreSync<4, PIPE_V>(pvReadyFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        const bool castFinalOutput = !FULL_QUANT_FP8 && !writePartial && isLastKvSTile;
        if (isLastKvSTile) {
            bool skip = false;
            if (checkDm) {
                skip = !FULL_QUANT_FP8 && !isFirstKvSTile && enableRescaleSkip && rowNumCurSubCore >= 64U &&
                       DmAllOne(curTileMod);
            }
            __ubuf__ ElementOTmp* glDivUb = glUb;
            if constexpr (!FULL_QUANT_FP8) {
                if (applySink_) {
                    ApplySinkAtFinalize(rowOffsetCurSubCore, rowNumCurSubCore, qSBlockSize);
                    glDivUb = (__ubuf__ ElementOTmp*)LmAddr();
                }
            }
            if (castFinalOutput) {
                FinalizeOutput<ColBlocks, HeadDimAligned64, true>(goUb, previousGoUb, loUb, dmUb, glDivUb,
                                                                  rowNumCurSubCore, colNumCurSubCore, colStride,
                                                                  tailCols, isFirstKvSTile, skip);
            } else {
                FinalizeOutput<ColBlocks, HeadDimAligned64, false>(goUb, previousGoUb, loUb, dmUb, glDivUb,
                                                                   rowNumCurSubCore, colNumCurSubCore, colStride,
                                                                   tailCols, isFirstKvSTile, skip);
            }
        } else if (isFirstKvSTile) {
            AscendC::DataCopy(goUbTensor32, loUbTensor[ubOTmpBufId], rowNumCurSubCore * colStride);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            if constexpr (FULL_QUANT_FP8) {
                RescaleFuncGeneric<ElementOTmp, ColBlocks, HeadDimAligned64>(
                    goUb, previousGoUb, loUb, dmUb, rowNumCurSubCore, colNumCurSubCore, colStride, tailCols);
            } else {
                bool skip = false;
                if (checkDm) {
                    if (enableRescaleSkip && rowNumCurSubCore >= 64U) {
                        skip = DmAllOne(curTileMod);
                    }
                }
                if (skip) {
                    AddFunc<ElementOTmp, ColBlocks, HeadDimAligned64>(goUb, previousGoUb, loUb, rowNumCurSubCore,
                                                                      colNumCurSubCore, colStride, tailCols);
                } else {
                    RescaleFuncGeneric<ElementOTmp, ColBlocks, HeadDimAligned64>(
                        goUb, previousGoUb, loUb, dmUb, rowNumCurSubCore, colNumCurSubCore, colStride, tailCols);
                }
            }
        }
        if (zeroRowCount > 0) {
            AscendC::PipeBarrier<PIPE_V>();
            if (castFinalOutput) {
                AscendC::Duplicate(goUbTensor16, static_cast<ElementO>(0), zeroRowCount * colStride);
            } else {
                AscendC::Duplicate(goUbTensor32, static_cast<ElementOTmp>(0), zeroRowCount * colStride);
            }
        }
        if (heldFirstBuf_ >= 0) {
            // Both OTmp slots have been read by the update above.
            SetCrossCoreSync<4, PIPE_V>(heldFlag);
            heldFirstBuf_ = -1;
        }
        // release lo buf
        SetCrossCoreSync<4, PIPE_V>(pvReadyFlag);
        if (isLastKvSTile) {
            AscendC::PipeBarrier<PIPE_V>();
            if (writePartial) {
                ComputeLse((__ubuf__ float*)GlAddr(), (__ubuf__ float*)GmAddr(), (__ubuf__ float*)LmAddr(),
                           rowNumCurSubCore);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                const uint64_t partialORow =
                    (static_cast<uint64_t>(partialId) * fdRowCapacity + rowOffsetCurSubCore) * colNumCurSubCore;
                // Keep normalized partial O in FP32 through the combine.
                // UB rows use colStride floats; GM rows are packed head_dim.
                const uint32_t srcStride = (colStride - RoundUp(colNumCurSubCore, FLOAT_BLOCK_SIZE)) / FLOAT_BLOCK_SIZE;
                AscendC::DataCopyPad(gPartialO[partialORow], goUbTensor32,
                                     AscendC::DataCopyExtParams(rowNumCurSubCore,
                                                                static_cast<uint32_t>(colNumCurSubCore * sizeof(float)),
                                                                srcStride, 0, 0));
                const uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
                const uint64_t partialLseRow = (static_cast<uint64_t>(partialId) * 2U + subBlockIdx) * fdLseSubStride;
                AscendC::DataCopyPad(
                    gPartialLse[partialLseRow], lmUbTensor32[lmByteOff_ / sizeof(float)],
                    AscendC::DataCopyExtParams(1, static_cast<uint32_t>(rowNumCurSubCore * sizeof(float)), 0, 0, 0));
                // LM is also the next base task's online-softmax max buffer.
                // Protect this DMA read before returning to that softmax;
                // waiting only at the next SubCoreCompute is too late.
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            } else {
                if constexpr (FULL_QUANT_FP8) {
                    if (std::is_same<ElementO, bfloat16_t>::value) {
                        AscendC::Cast(goUbTensor16, goUbTensor32, AscendC::RoundMode::CAST_RINT,
                                      rowNumCurSubCore * colStride);
                    } else {
                        AscendC::Cast(goUbTensor16, goUbTensor32, AscendC::RoundMode::CAST_NONE,
                                      rowNumCurSubCore * colStride);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }
                ZeroInvalidSwaRows(rowNumCurSubCore, colStride, rowOffsetCurSubCore, qSBlockSize, delStartRow,
                                   delEndRow, qSeqlen, qSTileStart);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                auto ubOLayoutTla = tla::MakeLayout(tla::MakeShape(rowNumCurSubCore, colNumCurSubCore),
                                                    tla::MakeStride(colStride, tla::Int<1>{}));
                auto ubOTensorTla = tla::MakeTensor(goUbTensor16, ubOLayoutTla, Arch::PositionUB{});
                if (!skipOutput) {
                    copyUbToGmO(gOTensorTlaTile, ubOTensorTla);
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
    }

    // D512 first-piece copy: LO rows use loCols stride, GO rows goStride.
    template <typename T>
    __simd_vf__ static inline void CopyPieceD512(__ubuf__ T* goUb, __ubuf__ T* loUb, uint32_t row, uint32_t goStride,
                                                 uint32_t loCols)
    {
        using namespace AscendC::MicroAPI;
        const uint32_t VL_ELEM_NUM = 64;
        RegTensor<float> lo0;
        RegTensor<float> lo1;
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        for (uint32_t i = 0; i < row; ++i) {
            LoadAlign<T, LoadDist::DIST_NORM>(lo0, loUb + i * loCols);
            LoadAlign<T, LoadDist::DIST_NORM>(lo1, loUb + i * loCols + VL_ELEM_NUM);
            StoreAlign<T, StoreDist::DIST_NORM_B32>(goUb + i * goStride, lo0, full);
            StoreAlign<T, StoreDist::DIST_NORM_B32>(goUb + i * goStride + VL_ELEM_NUM, lo1, full);
        }
    }

    // D512 piece update: GO[:, piece] = dm * GO[:, piece] + LO.
    template <typename T, bool SkipRescale = false>
    __simd_vf__ static inline void RescalePieceD512(__ubuf__ T* goUb, __ubuf__ T* loUb, __ubuf__ T* dmUb, uint32_t row,
                                                    uint32_t goStride, uint32_t loCols)
    {
        using namespace AscendC::MicroAPI;
        const uint32_t VL_ELEM_NUM = 64;
        RegTensor<float> dm, go0, go1, lo0, lo1, mul0, mul1, out0, out1;
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        for (uint32_t i = 0; i < row; ++i) {
            if constexpr (!SkipRescale) {
                LoadAlign<T, LoadDist::DIST_BRC_B32>(dm, dmUb + i);
            }
            __ubuf__ T* go = goUb + i * goStride;
            __ubuf__ T* lo = loUb + i * loCols;
            LoadAlign<T, LoadDist::DIST_NORM>(go0, go);
            LoadAlign<T, LoadDist::DIST_NORM>(go1, go + VL_ELEM_NUM);
            LoadAlign<T, LoadDist::DIST_NORM>(lo0, lo);
            LoadAlign<T, LoadDist::DIST_NORM>(lo1, lo + VL_ELEM_NUM);
            if constexpr (SkipRescale) {
                mul0 = go0;
                mul1 = go1;
            } else {
                Mul(mul0, go0, dm, full);
                Mul(mul1, go1, dm, full);
            }
            Add(out0, mul0, lo0, full);
            Add(out1, mul1, lo1, full);
            StoreAlign<T, StoreDist::DIST_NORM_B32>(go, out0, full);
            StoreAlign<T, StoreDist::DIST_NORM_B32>(go + VL_ELEM_NUM, out1, full);
        }
    }

    // D512 final normalization over all 512 columns: GO = GO / GL. Runs only
    // after every column piece completed its FP32 update, so it never aliases
    // a live LO piece.
    template <typename T>
    __simd_vf__ static inline void NormalizeD512(__ubuf__ T* goUb, __ubuf__ T* glUb, uint32_t row, uint32_t goStride)
    {
        using namespace AscendC::MicroAPI;
        const uint32_t VL_ELEM_NUM = 64;
        const uint32_t COLS_PER_ROW = 512;
        RegTensor<float> gl, val, out;
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        for (uint32_t i = 0; i < row; ++i) {
            LoadAlign<T, LoadDist::DIST_BRC_B32>(gl, glUb + i);
            __ubuf__ T* go = goUb + i * goStride;
            for (uint32_t c = 0; c < COLS_PER_ROW; c += VL_ELEM_NUM) {
                LoadAlign<T, LoadDist::DIST_NORM>(val, go + c);
                Div(out, val, gl, full);
                StoreAlign<T, StoreDist::DIST_NORM_B32>(go + c, out, full);
            }
        }
    }

    // D512 PV consumption: four 128-column pieces land in the single LO slot.
    // Each piece completes one ready/free round with the AIC; zero-row AIVs
    // still finish all four rounds. The GO FP32 accumulator is updated piece
    // by piece; normalization, whole-block cast and the existing output/LSE
    // paths run once after the last piece.
    template <class TensorDst>
    __aicore__ inline void
    SubCoreComputeD512(TensorDst& gOTensorTlaTile, uint32_t rowNumCurSubCore, uint32_t colNumCurSubCore,
                       uint32_t colStride, uint32_t curTileMod, bool isFirstKvSTile, bool isLastKvSTile,
                       Arch::CrossCoreFlag pvReadyFlag, uint32_t zeroRowCount, bool groupedOutput,
                       uint32_t rowOffsetCurSubCore, uint32_t qSBlockSize, int32_t delStartRow, int32_t delEndRow,
                       uint32_t qSeqlen, uint32_t qSTileStart, AscendC::GlobalTensor<float> gPartialO,
                       AscendC::GlobalTensor<float> gPartialLse, bool writePartial, uint32_t partialId,
                       uint32_t fdRowCapacity, uint32_t fdLseSubStride, bool checkDm = true)
    {
        constexpr uint32_t PIECES = 4U;
        constexpr uint32_t LO_COLS = 128U;
        __ubuf__ ElementOTmp* goUb = (__ubuf__ ElementOTmp*)goUbTensor32.GetPhyAddr();
        __ubuf__ ElementOTmp* loUb = (__ubuf__ ElementOTmp*)loUbTensor[0].GetPhyAddr();
        __ubuf__ ElementOTmp* glUb = (__ubuf__ ElementOTmp*)GlAddr();
        __ubuf__ ElementOTmp* dmUb =
            (__ubuf__ ElementOTmp*)dmUbTensor32[curTileMod * DM_UB_GLOBAL_ELEM_NUM].GetPhyAddr();

        bool skipRescale = false;
        for (uint32_t piece = 0U; piece < PIECES; ++piece) {
            WaitCrossCoreSync<4, PIPE_V>(pvReadyFlag);
            if (piece == 0U) {
                // GO is reusable only after the previous output DMA read it.
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                // The V->S scalar read costs more than the saved vector multiply
                // for short decode tiles. Keep conditional rescale for full
                // AIV tiles; multiplying by dm=1 is equivalent on short tiles.
                if (checkDm) {
                    if (!isFirstKvSTile && rowNumCurSubCore >= 64U && enableRescaleSkip) {
                        skipRescale = DmAllOne(curTileMod);
                    }
                }
            }
            if (rowNumCurSubCore > 0U) {
                if (isFirstKvSTile) {
                    CopyPieceD512<ElementOTmp>(goUb + piece * LO_COLS, loUb, rowNumCurSubCore, colStride, LO_COLS);
                } else if (skipRescale) {
                    RescalePieceD512<ElementOTmp, true>(goUb + piece * LO_COLS, loUb, dmUb, rowNumCurSubCore, colStride,
                                                        LO_COLS);
                } else {
                    RescalePieceD512<ElementOTmp>(goUb + piece * LO_COLS, loUb, dmUb, rowNumCurSubCore, colStride,
                                                  LO_COLS);
                }
            }
            SetCrossCoreSync<4, PIPE_V>(pvReadyFlag);
        }
        if (!isLastKvSTile) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            return;
        }
        if (rowNumCurSubCore == 0U) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            return;
        }
        // All 512 columns hold their final FP32 accumulator now: normalize
        // once with the task's final GL (or sink-adjusted divisor), then reuse
        // the established cast, masked-row zeroing and output paths.
        __ubuf__ ElementOTmp* glDivUb = glUb;
        if constexpr (!FULL_QUANT_FP8) {
            if (applySink_) {
                ApplySinkAtFinalize(rowOffsetCurSubCore, rowNumCurSubCore, qSBlockSize);
                glDivUb = (__ubuf__ ElementOTmp*)LmAddr();
            }
        }
        NormalizeD512<ElementOTmp>(goUb, glDivUb, rowNumCurSubCore, colStride);
        AscendC::PipeBarrier<PIPE_V>();
        if (zeroRowCount > 0U) {
            AscendC::Duplicate(goUbTensor32, static_cast<ElementOTmp>(0), zeroRowCount * colStride);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (writePartial) {
            ComputeLse((__ubuf__ float*)GlAddr(), (__ubuf__ float*)GmAddr(), (__ubuf__ float*)LmAddr(),
                       rowNumCurSubCore);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            const uint64_t partialORow =
                (static_cast<uint64_t>(partialId) * fdRowCapacity + rowOffsetCurSubCore) * colNumCurSubCore;
            // Keep normalized partial O in FP32 through the combine.
            const uint32_t srcStride = (colStride - RoundUp(colNumCurSubCore, FLOAT_BLOCK_SIZE)) / FLOAT_BLOCK_SIZE;
            AscendC::DataCopyPad(gPartialO[partialORow], goUbTensor32,
                                 AscendC::DataCopyExtParams(rowNumCurSubCore,
                                                            static_cast<uint32_t>(colNumCurSubCore * sizeof(float)),
                                                            srcStride, 0, 0));
            const uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
            const uint64_t partialLseRow = (static_cast<uint64_t>(partialId) * 2U + subBlockIdx) * fdLseSubStride;
            AscendC::DataCopyPad(
                gPartialLse[partialLseRow], lmUbTensor32[lmByteOff_ / sizeof(float)],
                AscendC::DataCopyExtParams(1, static_cast<uint32_t>(rowNumCurSubCore * sizeof(float)), 0, 0, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        } else {
            if (std::is_same<ElementO, bfloat16_t>::value) {
                AscendC::Cast(goUbTensor16, goUbTensor32, AscendC::RoundMode::CAST_RINT, rowNumCurSubCore * colStride);
            } else {
                AscendC::Cast(goUbTensor16, goUbTensor32, AscendC::RoundMode::CAST_NONE, rowNumCurSubCore * colStride);
            }
            AscendC::PipeBarrier<PIPE_V>();
            ZeroInvalidSwaRows(rowNumCurSubCore, colStride, rowOffsetCurSubCore, qSBlockSize, delStartRow, delEndRow,
                               qSeqlen, qSTileStart);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            auto ubOLayoutTla = tla::MakeLayout(tla::MakeShape(rowNumCurSubCore, colNumCurSubCore),
                                                tla::MakeStride(colStride, tla::Int<1>{}));
            auto ubOTensorTla = tla::MakeTensor(goUbTensor16, ubOLayoutTla, Arch::PositionUB{});
            if (!groupedOutput) {
                copyUbToGmO(gOTensorTlaTile, ubOTensorTla);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
    }

    template <class TensorDst>
    __aicore__ inline void ScatterGroupedOutput(TensorDst& gOTensor, uint32_t qSBlockSize, uint32_t rowStart,
                                                uint32_t rowCount, uint32_t embedV, uint32_t outputStride,
                                                uint32_t oHeadStride, uint32_t colStride,
                                                uint32_t fullyMaskedRowsPerHead)
    {
        auto gO = gOTensor.data();
        // zero fully-masked Q rows in UB (causal Sq>Sk).
        if (fullyMaskedRowsPerHead != 0U) {
            uint32_t groupRow = rowStart;
            uint32_t ubRowOffset = 0U;
            uint32_t remainingRows = rowCount;
            while (remainingRows > 0U) {
                uint32_t localS = groupRow % qSBlockSize;
                uint32_t rowsThisHead = qSBlockSize - localS;
                rowsThisHead = rowsThisHead < remainingRows ? rowsThisHead : remainingRows;
                if (fullyMaskedRowsPerHead > localS) {
                    uint32_t maskedRows = fullyMaskedRowsPerHead - localS;
                    maskedRows = maskedRows < rowsThisHead ? maskedRows : rowsThisHead;
                    AscendC::Duplicate(goUbTensor16[ubRowOffset * colStride], static_cast<ElementO>(0),
                                       maskedRows * colStride);
                }
                groupRow += rowsThisHead;
                ubRowOffset += rowsThisHead;
                remainingRows -= rowsThisHead;
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        }
        // scatter O rows to per-head GM addresses.
        // DataCopyPad advances the UB source of each block by RoundUp(blockLen, 32B) bytes,
        // so the source row gap has to be measured against that 32B-aligned block length
        // instead of embedV (colStride itself is block aligned: RoundUp(dv, 64)).
        constexpr uint32_t ELE_NUM_PER_C0 = 32U / sizeof(ElementO);
        const uint32_t alignedEmbedV = RoundUp(embedV, ELE_NUM_PER_C0);
        const uint32_t srcRowGap = colStride > alignedEmbedV ? (colStride - alignedEmbedV) / ELE_NUM_PER_C0 : 0U;
        uint32_t groupRow = rowStart;
        uint32_t ubRowOffset = 0U;
        uint32_t remainingRows = rowCount;
        while (remainingRows > 0U) {
            uint32_t head = groupRow / qSBlockSize;
            uint32_t localS = groupRow % qSBlockSize;
            uint32_t rowsThisHead = qSBlockSize - localS;
            rowsThisHead = rowsThisHead < remainingRows ? rowsThisHead : remainingRows;
            AscendC::DataCopyPad(gO[head * oHeadStride + localS * outputStride], goUbTensor16[ubRowOffset * colStride],
                                 AscendC::DataCopyExtParams(rowsThisHead, embedV * sizeof(ElementO), srcRowGap,
                                                            (outputStride - embedV) * sizeof(ElementO), 0));
            groupRow += rowsThisHead;
            ubRowOffset += rowsThisHead;
            remainingRows -= rowsThisHead;
        }
    }

    // LSE has at most one float vector (64 elements) per sub-core.  Keep the
    // elementwise log(sum) + max in registers, then materialize it in LM for
    // Brcb and the existing block-aligned GM store path.
    __simd_vf__ static inline void ComputeLse(__ubuf__ float* glUb, __ubuf__ float* gmUb, __ubuf__ float* lmUb,
                                              uint32_t rowCount)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> sumReg;
        RegTensor<float> maxReg;
        RegTensor<float> lseReg;
        MaskReg mask =
            rowCount == FLOAT_VECTOR_SIZE ? CreateMask<float, MaskPattern::ALL>() : UpdateMask<float>(rowCount);
        LoadAlign<float, LoadDist::DIST_NORM>(sumReg, glUb);
        LoadAlign<float, LoadDist::DIST_NORM>(maxReg, gmUb);
        if constexpr (FULL_QUANT_FP8) {
            Muls(sumReg, sumReg, P_SCALE_RECIPROCAL, mask);
        }
        AscendC::Reg::Ln<float>(lseReg, sumReg, mask);
        AscendC::Reg::Add<float>(lseReg, lseReg, maxReg, mask);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(lmUb, lseReg, mask);
    }

    // Keep LSE behind the final O GM write.  goUbTensor32 is free after the
    // EVENT_ID4 wait, so it is a dedicated LSE expansion scratch and never
    // aliases OnlineSoftmax's maskUb on the following task.
    __aicore__ inline void WriteGroupedLse(AscendC::GlobalTensor<float> gLse, uint32_t qSBlockSize,
                                           uint32_t qNBlockSize, uint32_t lseHeadStride, bool isDN,
                                           uint32_t fullyMaskedRowsPerHead, int32_t delStartRow = 0,
                                           int32_t delEndRow = 0, uint32_t qSeqlen = 0, uint32_t qSTileStart = 0)
    {
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();
        uint32_t groupRows = qSBlockSize * qNBlockSize;
        uint32_t rowAlign = isDN ? 32U : 8U;
        uint32_t splitRows = (groupRows + rowAlign - 1U) / rowAlign * rowAlign / subBlockNum;
        uint32_t firstSubBlockRows = splitRows < groupRows ? splitRows : groupRows;
        uint32_t rowStart = subBlockIdx == 0U ? 0U : firstSubBlockRows;
        uint32_t rowCount =
            subBlockIdx == 0U ? firstSubBlockRows : (groupRows > splitRows ? groupRows - splitRows : 0U);
        if (rowCount == 0U) {
            return;
        }
        const bool noMaskedInfOverride =
            hasSink_ || (fullyMaskedRowsPerHead == 0U &&
                         (qSeqlen == 0U || (delStartRow == 0 && delEndRow == static_cast<int32_t>(qSeqlen))));
        if (hasLseScratch_ && qNBlockSize == 1U && noMaskedInfOverride) {
            // The dedicated 256-byte scratch keeps LSE independent of the
            // preceding O DMA: no wait for MTE3_V(4) and no GO aliasing.
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
            ComputeLse((__ubuf__ float*)GlAddr(), (__ubuf__ float*)GmAddr(),
                       (__ubuf__ float*)lseOutUbTensor32.GetPhyAddr(), rowCount);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::DataCopyPad(gLse[rowStart], lseOutUbTensor32,
                                 AscendC::DataCopyExtParams(1, rowCount * sizeof(float), 0, 0, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
            return;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::PipeBarrier<PIPE_V>();
        if (qNBlockSize == 1U && noMaskedInfOverride) {
            // A single head's LSE rows are contiguous in GM. Use the output
            // scratch protected by MTE3_V(4), not LM, which the next softmax
            // may overwrite before this DMA completes.
            ComputeLse((__ubuf__ float*)GlAddr(), (__ubuf__ float*)GmAddr(), (__ubuf__ float*)goUbTensor32.GetPhyAddr(),
                       rowCount);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::DataCopyPad(gLse[rowStart], goUbTensor32,
                                 AscendC::DataCopyExtParams(1, rowCount * sizeof(float), 0, 0, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            return;
        }
        ComputeLse((__ubuf__ float*)GlAddr(), (__ubuf__ float*)GmAddr(), (__ubuf__ float*)LmAddr(), rowCount);
        AscendC::PipeBarrier<PIPE_V>();
        // Brcb expands each scalar LSE into one contiguous 32-byte block.
        // That block-aligned source is required by DataCopyPad for its 4-byte
        // strided GM stores.
        AscendC::Brcb(goUbTensor32.template ReinterpretCast<uint32_t>(),
                      lmUbTensor32[lmByteOff_ / sizeof(float)].template ReinterpretCast<uint32_t>(),
                      CeilDiv(rowCount, FLOAT_BLOCK_SIZE), AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        if (!hasSink_ && fullyMaskedRowsPerHead != 0U) {
            if (qNBlockSize == 1U) {
                uint32_t firstLocalS = rowStart % qSBlockSize;
                if (firstLocalS < fullyMaskedRowsPerHead) {
                    uint32_t maskedRows = fullyMaskedRowsPerHead - firstLocalS;
                    maskedRows = maskedRows < rowCount ? maskedRows : rowCount;
                    AscendC::Duplicate(goUbTensor32, std::numeric_limits<float>::infinity(),
                                       maskedRows * FLOAT_BLOCK_SIZE);
                }
            } else {
                uint32_t groupRow = rowStart;
                uint32_t ubRowOffset = 0U;
                uint32_t remainingRows = rowCount;
                while (remainingRows > 0U) {
                    uint32_t localS = groupRow % qSBlockSize;
                    uint32_t rowsThisHead = qSBlockSize - localS;
                    rowsThisHead = rowsThisHead < remainingRows ? rowsThisHead : remainingRows;
                    if (fullyMaskedRowsPerHead > localS) {
                        uint32_t maskedRows = fullyMaskedRowsPerHead - localS;
                        maskedRows = maskedRows < rowsThisHead ? maskedRows : rowsThisHead;
                        AscendC::Duplicate(goUbTensor32[ubRowOffset * FLOAT_BLOCK_SIZE],
                                           std::numeric_limits<float>::infinity(), maskedRows * FLOAT_BLOCK_SIZE);
                    }
                    groupRow += rowsThisHead;
                    ubRowOffset += rowsThisHead;
                    remainingRows -= rowsThisHead;
                }
            }
        }
        if (!hasSink_) {
            InvalidSwaLseRows(rowStart, rowCount, qSBlockSize, delStartRow, delEndRow, qSeqlen, qSTileStart);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        if (qNBlockSize == 1U) {
            AscendC::DataCopyPad(gLse[rowStart], goUbTensor32,
                                 AscendC::DataCopyExtParams(rowCount, sizeof(float), 0, 0, 0));
        } else {
            uint32_t groupRow = rowStart;
            uint32_t ubRowOffset = 0U;
            uint32_t remainingRows = rowCount;
            while (remainingRows > 0U) {
                uint32_t head = groupRow / qSBlockSize;
                uint32_t localS = groupRow % qSBlockSize;
                uint32_t rowsThisHead = qSBlockSize - localS;
                rowsThisHead = rowsThisHead < remainingRows ? rowsThisHead : remainingRows;
                AscendC::DataCopyPad(gLse[head * lseHeadStride + localS], goUbTensor32[ubRowOffset * FLOAT_BLOCK_SIZE],
                                     AscendC::DataCopyExtParams(rowsThisHead, sizeof(float), 0, 0, 0));
                groupRow += rowsThisHead;
                ubRowOffset += rowsThisHead;
                remainingRows -= rowsThisHead;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
    }

    // `previousGoUb` is where the running O of the previous kv tile lives: the
    // GO buffer itself, or the retained first-PV OTmp slot.
    template <typename T, uint32_t ColBlocks, bool HeadDimAligned64 = true>
    __simd_vf__ static inline void RescaleFuncGeneric(__ubuf__ T* goUb, __ubuf__ T* previousGoUb, __ubuf__ T* loUb,
                                                      __ubuf__ T* dmUb, uint32_t row, uint32_t col, uint32_t rowStride,
                                                      uint32_t tailCols)
    {
        using namespace AscendC::MicroAPI;
        const uint32_t VL_ELEM_NUM = 64;
        RegTensor<float> dm, go0, go1, go2, go3, lo0, lo1, lo2, lo3;
        RegTensor<float> mul0, mul1, mul2, mul3, out0, out1, out2, out3;
        MaskReg p0 = CreateMask<float, MaskPattern::ALL>();
        MaskReg p1 = CreateMask<float, MaskPattern::ALL>();
        MaskReg p2 = CreateMask<float, MaskPattern::ALL>();
        MaskReg p3 = CreateMask<float, MaskPattern::ALL>();
        if constexpr (ColBlocks == 64) {
            p0 = UpdateMask<float>(tailCols);
        } else if constexpr (ColBlocks == 128) {
            p1 = UpdateMask<float>(tailCols);
        } else if constexpr (ColBlocks == 192) {
            p2 = UpdateMask<float>(tailCols);
        } else {
            p3 = UpdateMask<float>(tailCols);
        }

        for (uint32_t i = 0; i < row; ++i) {
            LoadAlign<T, LoadDist::DIST_BRC_B32>(dm, dmUb + i);
            __ubuf__ T* go;
            __ubuf__ T* previousGo;
            __ubuf__ T* lo;
            if constexpr (HeadDimAligned64) {
                go = goUb + i * ColBlocks;
                previousGo = previousGoUb + i * ColBlocks;
                lo = loUb + i * ColBlocks;
            } else {
                go = goUb + i * rowStride;
                previousGo = previousGoUb + i * rowStride;
                lo = loUb + i * rowStride;
            }
            LoadAlign<T, LoadDist::DIST_NORM>(go0, previousGo);
            LoadAlign<T, LoadDist::DIST_NORM>(lo0, lo);
            if constexpr (ColBlocks >= 128) {
                LoadAlign<T, LoadDist::DIST_NORM>(go1, previousGo + VL_ELEM_NUM);
                LoadAlign<T, LoadDist::DIST_NORM>(lo1, lo + VL_ELEM_NUM);
            }
            if constexpr (ColBlocks >= 192) {
                LoadAlign<T, LoadDist::DIST_NORM>(go2, previousGo + VL_ELEM_NUM * 2);
                LoadAlign<T, LoadDist::DIST_NORM>(lo2, lo + VL_ELEM_NUM * 2);
            }
            if constexpr (ColBlocks >= 256) {
                LoadAlign<T, LoadDist::DIST_NORM>(go3, previousGo + VL_ELEM_NUM * 3);
                LoadAlign<T, LoadDist::DIST_NORM>(lo3, lo + VL_ELEM_NUM * 3);
            }

            Mul(mul0, go0, dm, p0);
            if constexpr (ColBlocks >= 128) {
                Mul(mul1, go1, dm, p1);
            }
            if constexpr (ColBlocks >= 192) {
                Mul(mul2, go2, dm, p2);
            }
            if constexpr (ColBlocks >= 256) {
                Mul(mul3, go3, dm, p3);
            }

            Add(out0, mul0, lo0, p0);
            if constexpr (ColBlocks >= 128) {
                Add(out1, mul1, lo1, p1);
            }
            if constexpr (ColBlocks >= 192) {
                Add(out2, mul2, lo2, p2);
            }
            if constexpr (ColBlocks >= 256) {
                Add(out3, mul3, lo3, p3);
            }

            StoreAlign<T, StoreDist::DIST_NORM_B32>(go, out0, p0);
            if constexpr (ColBlocks >= 128) {
                StoreAlign<T, StoreDist::DIST_NORM_B32>(go + VL_ELEM_NUM, out1, p1);
            }
            if constexpr (ColBlocks >= 192) {
                StoreAlign<T, StoreDist::DIST_NORM_B32>(go + VL_ELEM_NUM * 2, out2, p2);
            }
            if constexpr (ColBlocks >= 256) {
                StoreAlign<T, StoreDist::DIST_NORM_B32>(go + VL_ELEM_NUM * 3, out3, p3);
            }
        }
    }

    template <class Stored, class Register, class Mask>
    __simd_callee__ static inline void StoreOutput(__ubuf__ Stored* dst, Register& value, Mask mask)
    {
        using namespace AscendC::MicroAPI;
        if constexpr (std::is_same_v<Stored, float>) {
            StoreAlign<float, StoreDist::DIST_NORM_B32>(dst, value, mask);
        } else {
            // On 950, FP32 -> FP16 CAST_NONE and FP32 -> BF16 CAST_RINT both use RINT.
            static constexpr CastTrait trait = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                                AscendC::RoundMode::CAST_RINT};
            RegTensor<Stored> packed;
            Cast<Stored, float, trait>(packed, value, mask);
            StoreAlign<Stored, StoreDist::DIST_PACK_B32>(dst, packed, mask);
        }
    }

    template <typename T, uint32_t ColBlocks, bool HeadDimAligned64, bool CastOutput>
    __simd_vf__ static inline void RescaleFuncLastNotFirstGeneric(__ubuf__ T* goUb, __ubuf__ T* previousGoUb,
                                                                  __ubuf__ T* loUb, __ubuf__ T* dmUb, __ubuf__ T* glUb,
                                                                  uint32_t row, uint32_t col, uint32_t rowStride,
                                                                  uint32_t tailCols, float vDequantScale)
    {
        using namespace AscendC::MicroAPI;
        const uint32_t VL_ELEM_NUM = 64;

        RegTensor<float> dmVreg;
        RegTensor<float> glVreg;
        RegTensor<float> goPreVreg0;
        RegTensor<float> goPreVreg1;
        RegTensor<float> goPreVreg2;
        RegTensor<float> goPreVreg3;
        RegTensor<float> loVreg0;
        RegTensor<float> loVreg1;
        RegTensor<float> loVreg2;
        RegTensor<float> loVreg3;
        RegTensor<float> mulVreg0;
        RegTensor<float> mulVreg1;
        RegTensor<float> mulVreg2;
        RegTensor<float> mulVreg3;
        RegTensor<float> goCurVreg0;
        RegTensor<float> goCurVreg1;
        RegTensor<float> goCurVreg2;
        RegTensor<float> goCurVreg3;
        RegTensor<float> divVreg0;
        RegTensor<float> divVreg1;
        RegTensor<float> divVreg2;
        RegTensor<float> divVreg3;

        MaskReg preg0 = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg1 = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg2 = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg3 = CreateMask<float, MaskPattern::ALL>();
        if constexpr (ColBlocks == 64) {
            preg0 = UpdateMask<float>(tailCols);
        } else if constexpr (ColBlocks == 128) {
            preg1 = UpdateMask<float>(tailCols);
        } else if constexpr (ColBlocks == 192) {
            preg2 = UpdateMask<float>(tailCols);
        } else {
            preg3 = UpdateMask<float>(tailCols);
        }

        for (uint32_t i = 0; i < row; ++i) {
            LoadAlign<T, LoadDist::DIST_BRC_B32>(dmVreg, dmUb + i);
            LoadAlign<T, LoadDist::DIST_BRC_B32>(glVreg, glUb + i);

            __ubuf__ T* goRow;
            __ubuf__ T* previousGoRow;
            __ubuf__ T* loRow;
            if constexpr (HeadDimAligned64) {
                goRow = goUb + i * ColBlocks;
                previousGoRow = previousGoUb + i * ColBlocks;
                loRow = loUb + i * ColBlocks;
            } else {
                goRow = goUb + i * rowStride;
                previousGoRow = previousGoUb + i * rowStride;
                loRow = loUb + i * rowStride;
            }
            LoadAlign<T, LoadDist::DIST_NORM>(goPreVreg0, previousGoRow);
            LoadAlign<T, LoadDist::DIST_NORM>(loVreg0, loRow);
            if constexpr (ColBlocks >= 128) {
                LoadAlign<T, LoadDist::DIST_NORM>(goPreVreg1, previousGoRow + VL_ELEM_NUM);
                LoadAlign<T, LoadDist::DIST_NORM>(loVreg1, loRow + VL_ELEM_NUM);
            }
            if constexpr (ColBlocks >= 192) {
                LoadAlign<T, LoadDist::DIST_NORM>(goPreVreg2, previousGoRow + VL_ELEM_NUM * 2);
                LoadAlign<T, LoadDist::DIST_NORM>(loVreg2, loRow + VL_ELEM_NUM * 2);
            }
            if constexpr (ColBlocks >= 256) {
                LoadAlign<T, LoadDist::DIST_NORM>(goPreVreg3, previousGoRow + VL_ELEM_NUM * 3);
                LoadAlign<T, LoadDist::DIST_NORM>(loVreg3, loRow + VL_ELEM_NUM * 3);
            }

            Mul(mulVreg0, goPreVreg0, dmVreg, preg0);
            if constexpr (ColBlocks >= 128) {
                Mul(mulVreg1, goPreVreg1, dmVreg, preg1);
            }
            if constexpr (ColBlocks >= 192) {
                Mul(mulVreg2, goPreVreg2, dmVreg, preg2);
            }
            if constexpr (ColBlocks >= 256) {
                Mul(mulVreg3, goPreVreg3, dmVreg, preg3);
            }

            Add(goCurVreg0, mulVreg0, loVreg0, preg0);
            if constexpr (ColBlocks >= 128) {
                Add(goCurVreg1, mulVreg1, loVreg1, preg1);
            }
            if constexpr (ColBlocks >= 192) {
                Add(goCurVreg2, mulVreg2, loVreg2, preg2);
            }
            if constexpr (ColBlocks >= 256) {
                Add(goCurVreg3, mulVreg3, loVreg3, preg3);
            }

            Div(divVreg0, goCurVreg0, glVreg, preg0);
            if constexpr (ColBlocks >= 128) {
                Div(divVreg1, goCurVreg1, glVreg, preg1);
            }
            if constexpr (ColBlocks >= 192) {
                Div(divVreg2, goCurVreg2, glVreg, preg2);
            }
            if constexpr (ColBlocks >= 256) {
                Div(divVreg3, goCurVreg3, glVreg, preg3);
            }

            if constexpr (FULL_QUANT_FP8) {
                Muls(divVreg0, divVreg0, vDequantScale, preg0);
                if constexpr (ColBlocks >= 128) {
                    Muls(divVreg1, divVreg1, vDequantScale, preg1);
                }
                if constexpr (ColBlocks >= 192) {
                    Muls(divVreg2, divVreg2, vDequantScale, preg2);
                }
                if constexpr (ColBlocks >= 256) {
                    Muls(divVreg3, divVreg3, vDequantScale, preg3);
                }
            }

            // Read all FP32 lanes before writing packed output into the same UB.
            using Stored = std::conditional_t<CastOutput, ElementO, T>;
            auto dst = reinterpret_cast<__ubuf__ Stored*>(goUb) + i * (HeadDimAligned64 ? ColBlocks : rowStride);
            StoreOutput(dst, divVreg0, preg0);
            if constexpr (ColBlocks >= 128) {
                StoreOutput(dst + VL_ELEM_NUM, divVreg1, preg1);
            }
            if constexpr (ColBlocks >= 192) {
                StoreOutput(dst + VL_ELEM_NUM * 2, divVreg2, preg2);
            }
            if constexpr (ColBlocks >= 256) {
                StoreOutput(dst + VL_ELEM_NUM * 3, divVreg3, preg3);
            }
        }
    }

    template <typename T, uint32_t ColBlocks, bool HeadDimAligned64, bool CastOutput>
    __simd_vf__ static inline void DivFuncLastAndFirstGeneric(__ubuf__ T* goUb, __ubuf__ T* loUb, __ubuf__ T* glUb,
                                                              uint32_t row, uint32_t col, uint32_t rowStride,
                                                              uint32_t tailCols, float vDequantScale = 1.0f)
    {
        using namespace AscendC::MicroAPI;
        const uint32_t VL_ELEM_NUM = 64;
        RegTensor<float> gl, in0, in1, in2, in3, out0, out1, out2, out3;
        MaskReg p0 = CreateMask<float, MaskPattern::ALL>();
        MaskReg p1 = CreateMask<float, MaskPattern::ALL>();
        MaskReg p2 = CreateMask<float, MaskPattern::ALL>();
        MaskReg p3 = CreateMask<float, MaskPattern::ALL>();
        if constexpr (ColBlocks == 64) {
            p0 = UpdateMask<float>(tailCols);
        } else if constexpr (ColBlocks == 128) {
            p1 = UpdateMask<float>(tailCols);
        } else if constexpr (ColBlocks == 192) {
            p2 = UpdateMask<float>(tailCols);
        } else {
            p3 = UpdateMask<float>(tailCols);
        }
        for (uint32_t i = 0; i < row; ++i) {
            LoadAlign<T, LoadDist::DIST_BRC_B32>(gl, glUb + i);
            __ubuf__ T* lo;
            if constexpr (HeadDimAligned64) {
                lo = loUb + i * ColBlocks;
            } else {
                lo = loUb + i * rowStride;
            }
            LoadAlign<T, LoadDist::DIST_NORM>(in0, lo);
            if constexpr (ColBlocks >= 128) {
                LoadAlign<T, LoadDist::DIST_NORM>(in1, lo + VL_ELEM_NUM);
            }
            if constexpr (ColBlocks >= 192) {
                LoadAlign<T, LoadDist::DIST_NORM>(in2, lo + VL_ELEM_NUM * 2);
            }
            if constexpr (ColBlocks >= 256) {
                LoadAlign<T, LoadDist::DIST_NORM>(in3, lo + VL_ELEM_NUM * 3);
            }

            Div(out0, in0, gl, p0);
            if constexpr (ColBlocks >= 128) {
                Div(out1, in1, gl, p1);
            }
            if constexpr (ColBlocks >= 192) {
                Div(out2, in2, gl, p2);
            }
            if constexpr (ColBlocks >= 256) {
                Div(out3, in3, gl, p3);
            }
            if constexpr (FULL_QUANT_FP8) {
                Muls(out0, out0, vDequantScale, p0);
                if constexpr (ColBlocks >= 128) {
                    Muls(out1, out1, vDequantScale, p1);
                }
                if constexpr (ColBlocks >= 192) {
                    Muls(out2, out2, vDequantScale, p2);
                }
                if constexpr (ColBlocks >= 256) {
                    Muls(out3, out3, vDequantScale, p3);
                }
            }

            // Load every FP32 lane of this row before writing the packed output.
            using Stored = std::conditional_t<CastOutput, ElementO, T>;
            auto dst = reinterpret_cast<__ubuf__ Stored*>(goUb) + i * (HeadDimAligned64 ? ColBlocks : rowStride);
            StoreOutput(dst, out0, p0);
            if constexpr (ColBlocks >= 128) {
                StoreOutput(dst + VL_ELEM_NUM, out1, p1);
            }
            if constexpr (ColBlocks >= 192) {
                StoreOutput(dst + VL_ELEM_NUM * 2, out2, p2);
            }
            if constexpr (ColBlocks >= 256) {
                StoreOutput(dst + VL_ELEM_NUM * 3, out3, p3);
            }
        }
    }

    template <bool LseMode, class TensorDst>
    __aicore__ inline void
    operator()(TensorDst& gOTensor, AscendC::GlobalTensor<float> gLse, GemmCoord actualOriShape, uint32_t curTileMod,
               uint32_t gatheredKvSTileIdx, bool isFirstKvSTile, bool isLastKvSTile, Arch::CrossCoreFlag pvReadyFlag,
               bool isDN, uint32_t fullyMaskedRowsPerHead, uint32_t qSBlockSize, uint32_t qNBlockSize,
               uint32_t lseHeadStride, uint32_t outputStride, uint32_t oHeadStride, int32_t delStartRow = 0,
               int32_t delEndRow = 0, uint32_t qSeqlen = 0, uint32_t qSTileStart = 0,
               AscendC::GlobalTensor<float> gPartialO = {}, AscendC::GlobalTensor<float> gPartialLse = {},
               bool writePartial = false, uint32_t partialId = 0, uint32_t fdRowCapacity = 0,
               uint32_t fdLseSubStride = 0, float vDequantScale = 1.0f, bool d512Mode = false, bool checkDm = true)
    {
        if constexpr (FULL_QUANT_FP8) {
            vDequantScale_ = vDequantScale;
        }
        uint32_t rowNumOri = actualOriShape[0];
        uint32_t colNumOri = actualOriShape[1];
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();

        uint32_t groupRows = qSBlockSize * qNBlockSize;
        uint32_t rowAlign = isDN ? 32U : 8U;
        uint32_t splitRows = (groupRows + rowAlign - 1U) / rowAlign * rowAlign / subBlockNum;
        uint32_t firstSubBlockRows = splitRows < groupRows ? splitRows : groupRows;
        uint32_t rowOffsetCurSubCore = subBlockIdx == 0U ? 0U : firstSubBlockRows;
        uint32_t rowNumCurSubCore =
            subBlockIdx == 0U ? firstSubBlockRows : (groupRows > splitRows ? groupRows - splitRows : 0U);
        uint32_t colNumCurSubCore = colNumOri;
        // Row stride of the FP32 LO/GO buffers; see OtmpCols().
        uint32_t colStrideCurSubCore = loRowBytes_ != 0U ? OtmpCols(loRowBytes_, colNumOri) : RoundUp(colNumOri, 16U);
        uint32_t zeroRowCount = 0;
        if (qNBlockSize == 1U && rowOffsetCurSubCore < fullyMaskedRowsPerHead) {
            uint32_t remainingRows = fullyMaskedRowsPerHead - rowOffsetCurSubCore;
            zeroRowCount = remainingRows < rowNumCurSubCore ? remainingRows : rowNumCurSubCore;
        }

        // For qN>1 the final GM addresses are not affine in logical M.  The
        // tile below supplies only shape to SubCoreCompute; final output uses
        // ScatterGroupedOutput after the per-AIV computation finishes.
        auto gOTensorTlaTile = GetTile(gOTensor, tla::MakeCoord(qNBlockSize == 1U ? rowOffsetCurSubCore : 0U, 0),
                                       tla::MakeShape(rowNumCurSubCore, colNumCurSubCore));
        uint32_t ubOTmpBufId = gatheredKvSTileIdx % otmpStages_;
        uint32_t vlElemNum = AscendC::GetVecLen() / sizeof(ElementOTmp);
        const uint32_t colBlocks =
            colNumCurSubCore <= vlElemNum
                ? 64U
                : (colNumCurSubCore <= 2U * vlElemNum ? 128U : (colNumCurSubCore <= 3U * vlElemNum ? 192U : 256U));
        bool headdimAligned64 = (colStrideCurSubCore == colBlocks);
        if (d512Mode) {
            SubCoreComputeD512(gOTensorTlaTile, rowNumCurSubCore, colNumCurSubCore, colStrideCurSubCore, curTileMod,
                               isFirstKvSTile, isLastKvSTile, pvReadyFlag, zeroRowCount, qNBlockSize > 1U,
                               rowOffsetCurSubCore, qSBlockSize, delStartRow, delEndRow, qSeqlen, qSTileStart,
                               gPartialO, gPartialLse, writePartial, partialId, fdRowCapacity, fdLseSubStride, checkDm);
        } else if (rowNumCurSubCore > 0) {
            if (colNumCurSubCore <= vlElemNum) {
                if (headdimAligned64) {
                    SubCoreCompute<64, true>(gOTensorTlaTile, colStrideCurSubCore, curTileMod, ubOTmpBufId,
                                             isFirstKvSTile, isLastKvSTile, pvReadyFlag, zeroRowCount, colNumCurSubCore,
                                             qNBlockSize > 1U, rowOffsetCurSubCore, qSBlockSize, delStartRow, delEndRow,
                                             qSeqlen, qSTileStart, gPartialO, gPartialLse, writePartial, partialId,
                                             fdRowCapacity, fdLseSubStride, checkDm);
                } else {
                    SubCoreCompute<64, false>(gOTensorTlaTile, colStrideCurSubCore, curTileMod, ubOTmpBufId,
                                              isFirstKvSTile, isLastKvSTile, pvReadyFlag, zeroRowCount,
                                              colNumCurSubCore, qNBlockSize > 1U, rowOffsetCurSubCore, qSBlockSize,
                                              delStartRow, delEndRow, qSeqlen, qSTileStart, gPartialO, gPartialLse,
                                              writePartial, partialId, fdRowCapacity, fdLseSubStride, checkDm);
                }
            } else if (colNumCurSubCore <= 2 * vlElemNum) {
                if (headdimAligned64) {
                    SubCoreCompute<128, true>(
                        gOTensorTlaTile, colStrideCurSubCore, curTileMod, ubOTmpBufId, isFirstKvSTile, isLastKvSTile,
                        pvReadyFlag, zeroRowCount, colNumCurSubCore - vlElemNum, qNBlockSize > 1U, rowOffsetCurSubCore,
                        qSBlockSize, delStartRow, delEndRow, qSeqlen, qSTileStart, gPartialO, gPartialLse, writePartial,
                        partialId, fdRowCapacity, fdLseSubStride, checkDm);
                } else {
                    SubCoreCompute<128, false>(
                        gOTensorTlaTile, colStrideCurSubCore, curTileMod, ubOTmpBufId, isFirstKvSTile, isLastKvSTile,
                        pvReadyFlag, zeroRowCount, colNumCurSubCore - vlElemNum, qNBlockSize > 1U, rowOffsetCurSubCore,
                        qSBlockSize, delStartRow, delEndRow, qSeqlen, qSTileStart, gPartialO, gPartialLse, writePartial,
                        partialId, fdRowCapacity, fdLseSubStride, checkDm);
                }
            } else if (colNumCurSubCore <= 3 * vlElemNum) {
                if (headdimAligned64) {
                    SubCoreCompute<192, true>(
                        gOTensorTlaTile, colStrideCurSubCore, curTileMod, ubOTmpBufId, isFirstKvSTile, isLastKvSTile,
                        pvReadyFlag, zeroRowCount, colNumCurSubCore - 2 * vlElemNum, qNBlockSize > 1U,
                        rowOffsetCurSubCore, qSBlockSize, delStartRow, delEndRow, qSeqlen, qSTileStart, gPartialO,
                        gPartialLse, writePartial, partialId, fdRowCapacity, fdLseSubStride, checkDm);
                } else {
                    SubCoreCompute<192, false>(
                        gOTensorTlaTile, colStrideCurSubCore, curTileMod, ubOTmpBufId, isFirstKvSTile, isLastKvSTile,
                        pvReadyFlag, zeroRowCount, colNumCurSubCore - 2 * vlElemNum, qNBlockSize > 1U,
                        rowOffsetCurSubCore, qSBlockSize, delStartRow, delEndRow, qSeqlen, qSTileStart, gPartialO,
                        gPartialLse, writePartial, partialId, fdRowCapacity, fdLseSubStride, checkDm);
                }
            } else {
                if (headdimAligned64) {
                    SubCoreCompute<256, true>(
                        gOTensorTlaTile, colStrideCurSubCore, curTileMod, ubOTmpBufId, isFirstKvSTile, isLastKvSTile,
                        pvReadyFlag, zeroRowCount, colNumCurSubCore - 3 * vlElemNum, qNBlockSize > 1U,
                        rowOffsetCurSubCore, qSBlockSize, delStartRow, delEndRow, qSeqlen, qSTileStart, gPartialO,
                        gPartialLse, writePartial, partialId, fdRowCapacity, fdLseSubStride, checkDm);
                } else {
                    SubCoreCompute<256, false>(
                        gOTensorTlaTile, colStrideCurSubCore, curTileMod, ubOTmpBufId, isFirstKvSTile, isLastKvSTile,
                        pvReadyFlag, zeroRowCount, colNumCurSubCore - 3 * vlElemNum, qNBlockSize > 1U,
                        rowOffsetCurSubCore, qSBlockSize, delStartRow, delEndRow, qSeqlen, qSTileStart, gPartialO,
                        gPartialLse, writePartial, partialId, fdRowCapacity, fdLseSubStride, checkDm);
                }
            }
        } else {
            Arch::CrossCoreWaitFlag<4, PIPE_V>(pvReadyFlag);
            Arch::CrossCoreSetFlag<4, PIPE_V>(pvReadyFlag);
        }
        if (!writePartial && qNBlockSize > 1U && rowNumCurSubCore > 0U && isLastKvSTile) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            ScatterGroupedOutput(gOTensor, qSBlockSize, rowOffsetCurSubCore, rowNumCurSubCore, colNumOri, outputStride,
                                 oHeadStride, colStrideCurSubCore, fullyMaskedRowsPerHead);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        }
        if constexpr (LseMode) {
            if constexpr (std::is_same_v<SMDtype, float>) {
                if (!writePartial && rowNumCurSubCore > 0U && isLastKvSTile) {
                    WriteGroupedLse(gLse, qSBlockSize, qNBlockSize, lseHeadStride, isDN, fullyMaskedRowsPerHead,
                                    delStartRow, delEndRow, qSeqlen, qSTileStart);
                }
            }
        }
    }

    // min(dm) was reduced by online softmax; consume its per-tile scalar
    // instead of reducing dm on the delayed rescale path.
    __aicore__ inline bool DmAllOne(uint32_t tileMod)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID7);
        return skipUbTensor32[tileMod * SKIP_UB_SLOT_ELEM_NUM].GetValue(0) >= 1.0f;
    }

    template <typename T, uint32_t ColBlocks, bool HeadDimAligned64 = true>
    __simd_vf__ static inline void AddFunc(__ubuf__ T* goUb, __ubuf__ T* previousGoUb, __ubuf__ T* loUb, uint32_t row,
                                           uint32_t col, uint32_t rowStride, uint32_t tailCols)
    {
        using namespace AscendC::MicroAPI;
        const uint32_t VL_ELEM_NUM = 64;
        RegTensor<float> go0, go1, go2, go3, lo0, lo1, lo2, lo3;
        RegTensor<float> out0, out1, out2, out3;
        MaskReg p0 = CreateMask<float, MaskPattern::ALL>();
        MaskReg p1 = CreateMask<float, MaskPattern::ALL>();
        MaskReg p2 = CreateMask<float, MaskPattern::ALL>();
        MaskReg p3 = CreateMask<float, MaskPattern::ALL>();
        if constexpr (ColBlocks == 64) {
            p0 = UpdateMask<float>(tailCols);
        } else if constexpr (ColBlocks == 128) {
            p1 = UpdateMask<float>(tailCols);
        } else if constexpr (ColBlocks == 192) {
            p2 = UpdateMask<float>(tailCols);
        } else {
            p3 = UpdateMask<float>(tailCols);
        }

        for (uint32_t i = 0; i < row; ++i) {
            __ubuf__ T* go;
            __ubuf__ T* previousGo;
            __ubuf__ T* lo;
            if constexpr (HeadDimAligned64) {
                go = goUb + i * ColBlocks;
                previousGo = previousGoUb + i * ColBlocks;
                lo = loUb + i * ColBlocks;
            } else {
                go = goUb + i * rowStride;
                previousGo = previousGoUb + i * rowStride;
                lo = loUb + i * rowStride;
            }
            LoadAlign<T, LoadDist::DIST_NORM>(go0, previousGo);
            LoadAlign<T, LoadDist::DIST_NORM>(lo0, lo);
            if constexpr (ColBlocks >= 128) {
                LoadAlign<T, LoadDist::DIST_NORM>(go1, previousGo + VL_ELEM_NUM);
                LoadAlign<T, LoadDist::DIST_NORM>(lo1, lo + VL_ELEM_NUM);
            }
            if constexpr (ColBlocks >= 192) {
                LoadAlign<T, LoadDist::DIST_NORM>(go2, previousGo + VL_ELEM_NUM * 2);
                LoadAlign<T, LoadDist::DIST_NORM>(lo2, lo + VL_ELEM_NUM * 2);
            }
            if constexpr (ColBlocks >= 256) {
                LoadAlign<T, LoadDist::DIST_NORM>(go3, previousGo + VL_ELEM_NUM * 3);
                LoadAlign<T, LoadDist::DIST_NORM>(lo3, lo + VL_ELEM_NUM * 3);
            }

            Add(out0, go0, lo0, p0);
            if constexpr (ColBlocks >= 128) {
                Add(out1, go1, lo1, p1);
            }
            if constexpr (ColBlocks >= 192) {
                Add(out2, go2, lo2, p2);
            }
            if constexpr (ColBlocks >= 256) {
                Add(out3, go3, lo3, p3);
            }

            StoreAlign<T, StoreDist::DIST_NORM_B32>(go, out0, p0);
            if constexpr (ColBlocks >= 128) {
                StoreAlign<T, StoreDist::DIST_NORM_B32>(go + VL_ELEM_NUM, out1, p1);
            }
            if constexpr (ColBlocks >= 192) {
                StoreAlign<T, StoreDist::DIST_NORM_B32>(go + VL_ELEM_NUM * 2, out2, p2);
            }
            if constexpr (ColBlocks >= 256) {
                StoreAlign<T, StoreDist::DIST_NORM_B32>(go + VL_ELEM_NUM * 3, out3, p3);
            }
        }
    }

    // Skip variant of RescaleFuncLastNotFirst: go = (go + lo) / gl.
    template <typename T, uint32_t ColBlocks, bool HeadDimAligned64, bool CastOutput>
    __simd_vf__ static inline void AddDivFuncLastNotFirst(__ubuf__ T* goUb, __ubuf__ T* previousGoUb, __ubuf__ T* loUb,
                                                          __ubuf__ T* glUb, uint32_t row, uint32_t col,
                                                          uint32_t rowStride, uint32_t tailCols)
    {
        using namespace AscendC::MicroAPI;
        const uint32_t VL_ELEM_NUM = 64;
        RegTensor<float> gl, go0, go1, go2, go3, lo0, lo1, lo2, lo3;
        RegTensor<float> sum0, sum1, sum2, sum3, out0, out1, out2, out3;
        MaskReg p0 = CreateMask<float, MaskPattern::ALL>();
        MaskReg p1 = CreateMask<float, MaskPattern::ALL>();
        MaskReg p2 = CreateMask<float, MaskPattern::ALL>();
        MaskReg p3 = CreateMask<float, MaskPattern::ALL>();
        if constexpr (ColBlocks == 64) {
            p0 = UpdateMask<float>(tailCols);
        } else if constexpr (ColBlocks == 128) {
            p1 = UpdateMask<float>(tailCols);
        } else if constexpr (ColBlocks == 192) {
            p2 = UpdateMask<float>(tailCols);
        } else {
            p3 = UpdateMask<float>(tailCols);
        }

        for (uint32_t i = 0; i < row; ++i) {
            LoadAlign<T, LoadDist::DIST_BRC_B32>(gl, glUb + i);
            __ubuf__ T* go;
            __ubuf__ T* lo;
            if constexpr (HeadDimAligned64) {
                go = previousGoUb + i * ColBlocks;
                lo = loUb + i * ColBlocks;
            } else {
                go = previousGoUb + i * rowStride;
                lo = loUb + i * rowStride;
            }
            LoadAlign<T, LoadDist::DIST_NORM>(go0, go);
            LoadAlign<T, LoadDist::DIST_NORM>(lo0, lo);
            if constexpr (ColBlocks >= 128) {
                LoadAlign<T, LoadDist::DIST_NORM>(go1, go + VL_ELEM_NUM);
                LoadAlign<T, LoadDist::DIST_NORM>(lo1, lo + VL_ELEM_NUM);
            }
            if constexpr (ColBlocks >= 192) {
                LoadAlign<T, LoadDist::DIST_NORM>(go2, go + VL_ELEM_NUM * 2);
                LoadAlign<T, LoadDist::DIST_NORM>(lo2, lo + VL_ELEM_NUM * 2);
            }
            if constexpr (ColBlocks >= 256) {
                LoadAlign<T, LoadDist::DIST_NORM>(go3, go + VL_ELEM_NUM * 3);
                LoadAlign<T, LoadDist::DIST_NORM>(lo3, lo + VL_ELEM_NUM * 3);
            }

            Add(sum0, go0, lo0, p0);
            if constexpr (ColBlocks >= 128) {
                Add(sum1, go1, lo1, p1);
            }
            if constexpr (ColBlocks >= 192) {
                Add(sum2, go2, lo2, p2);
            }
            if constexpr (ColBlocks >= 256) {
                Add(sum3, go3, lo3, p3);
            }

            Div(out0, sum0, gl, p0);
            if constexpr (ColBlocks >= 128) {
                Div(out1, sum1, gl, p1);
            }
            if constexpr (ColBlocks >= 192) {
                Div(out2, sum2, gl, p2);
            }
            if constexpr (ColBlocks >= 256) {
                Div(out3, sum3, gl, p3);
            }

            // Load every FP32 lane of this row before writing the packed output.
            using Stored = std::conditional_t<CastOutput, ElementO, T>;
            auto dst = reinterpret_cast<__ubuf__ Stored*>(goUb) + i * (HeadDimAligned64 ? ColBlocks : rowStride);
            StoreOutput(dst, out0, p0);
            if constexpr (ColBlocks >= 128) {
                StoreOutput(dst + VL_ELEM_NUM, out1, p1);
            }
            if constexpr (ColBlocks >= 192) {
                StoreOutput(dst + VL_ELEM_NUM * 2, out2, p2);
            }
            if constexpr (ColBlocks >= 256) {
                StoreOutput(dst + VL_ELEM_NUM * 3, out3, p3);
            }
        }
    }

  private:
    uint32_t otmpStages_ = UB_OTMP_BUF_STAGES;
    // Bytes per LO/GO buffer of the active plan (0: legacy FP8 fixed layout).
    uint32_t loRowBytes_ = 0U;
    bool enableRescaleSkip{false};
    float vDequantScale_ = 1.0f;
    bool hasLseScratch_ = false;
    bool hasSink_ = false;
    bool applySink_ = false;
    uint32_t qNStartIdx_ = 0U;
    uint32_t qNBlockSize_ = 1U;
    AscendC::GlobalTensor<float> gSink_;
    // OTmp slot of the retained first PV, or -1 when nothing is held.
    int32_t heldFirstBuf_ = -1;
    AscendC::LocalTensor<ElementOTmp> loUbTensor[UB_OTMP_BUF_STAGES];
    AscendC::LocalTensor<SMDtype> dmUbTensor16;
    AscendC::LocalTensor<SMDtype> glUbTensor16;
    AscendC::LocalTensor<float> dmUbTensor32;
    AscendC::LocalTensor<float> glUbTensor32;
    AscendC::LocalTensor<float> lmUbTensor32;
    AscendC::LocalTensor<float> gmUbTensor32;
    AscendC::LocalTensor<float> lseOutUbTensor32;
    // Per-task statistics slots as byte offsets from the UB base (see
    // online_softmax.hpp): three stores replace three 96 B descriptor copies.
    uint32_t lmSlotByteOff_[fa950_stats::STATS_TASK_STAGES];
    uint32_t gmSlotByteOff_[fa950_stats::STATS_TASK_STAGES];
    uint32_t glSlotByteOff_[fa950_stats::STATS_TASK_STAGES];
    uint32_t lmByteOff_ = 0U;
    uint32_t gmByteOff_ = 0U;
    uint32_t glByteOff_ = 0U;

    __aicore__ inline uint64_t LmAddr()
    {
        return lmUbTensor32.GetPhyAddr() + lmByteOff_;
    }
    __aicore__ inline uint64_t GmAddr()
    {
        return gmUbTensor32.GetPhyAddr() + gmByteOff_;
    }
    __aicore__ inline uint64_t GlAddr()
    {
        return glUbTensor32.GetPhyAddr() + glByteOff_;
    }
    AscendC::LocalTensor<float> skipUbTensor32;
    AscendC::LocalTensor<ElementO> goUbTensor16;
    AscendC::LocalTensor<ElementOTmp> goUbTensor32;

    CopyUbToGmO copyUbToGmO;
};
} // namespace Catlass::Epilogue::Block
#endif // EPILOGUE_BLOCK_BLOCK_EPILOGUE_FLASH_ATTENTION_RESCALE_O_HPP_T
