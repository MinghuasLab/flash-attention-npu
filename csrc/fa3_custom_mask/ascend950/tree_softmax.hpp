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

#pragma once

#include <limits>

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "../../ascend950/flash_attn_npu_3/fa_block.h"
#include "../../ascend950/flash_attn_npu_3/fwd_resource_plan.h"
#include "../../ascend950/flash_attn_npu_3/kernel_common.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"

namespace Catlass::Epilogue::Block {

// The QK/PV pipeline supplies the same UbPlan and per-task statistics slots
// as the normal epilogue. Only this type consumes custom mask rows.
template <class OutputType_, class MaskType_, class TileCopy_, bool HAS_SOFTCAP_>
class TreeSoftmax {
  public:
    using ElementOutput = typename OutputType_::Element;
    using ElementInput = float;
    using ElementMask = typename MaskType_::Element;
    using TileCopy = TileCopy_;

    using LayoutOutput = typename OutputType_::Layout;
    using LayoutMask = typename MaskType_::Layout;

    using CopyGmToUbMask = typename TileCopy::CopyGmToUbMask;

    static constexpr uint32_t BLOCK_SIZE_IN_BYTE = 32;
    static constexpr uint32_t MAX_UB_S_ELEM_NUM = 8192;
    static constexpr uint32_t MAX_UB_P_ELEM_NUM = 8320;
    static constexpr uint32_t DM_UB_GLOBAL_ELEM_NUM = 64;
    static constexpr uint32_t ELE_NUM_PER_C0 = 16;

    static constexpr ElementInput MIN_VALUE = -std::numeric_limits<float>::max();
    static constexpr uint32_t FLOAT_REP_SIZE = 64;
    static constexpr uint32_t C0_NUM_PER_FRACTAL = 16;

    template <class Resource>
    __aicore__ inline TreeSoftmax(Resource& resource, const fa950_plan::UbPlan& ub, float scale, float softcap)
    {
        scaleValue = scale;
        softcapValue = softcap;
        lsUbTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(ub.s);
        lpUbTensor = resource.ubBuf.template GetBufferByByte<ElementOutput>(ub.p);
        lmUbTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(0);
        gmUbTensor = resource.ubBuf.template GetBufferByByte<float>(0);
        dmUbTensor = resource.ubBuf.template GetBufferByByte<float>(ub.dm);
        llUbTensor = resource.ubBuf.template GetBufferByByte<float>(ub.ll);
        glUbTensor = resource.ubBuf.template GetBufferByByte<float>(0);
        maskUbTensor = resource.ubBuf.template GetBufferByByte<ElementMask>(ub.mask);
        for (uint32_t i = 0; i < fa950_plan::STATS_TASK_STAGES; ++i) {
            lmSlotByteOff_[i] = ub.lm + i * fa950_plan::STATS_SLOT_ELEM_NUM * sizeof(ElementInput);
            gmSlotByteOff_[i] = ub.gm + i * fa950_plan::STATS_SLOT_ELEM_NUM * sizeof(float);
            glSlotByteOff_[i] = ub.gl + i * fa950_plan::STATS_SLOT_ELEM_NUM * sizeof(float);
        }
        SetStatsSlot(0U);
    }

    // Cross-task pipelining: the row statistics of task n must survive while
    // task n+1 overwrites the other slot with its own online softmax state.
    // Only byte offsets move here; the tensors themselves stay at the UB base.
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

    template <class TensorP>
    __aicore__ inline void operator()(TensorP& l1PTensorTla, GemmCoord actualBlockShape, uint32_t isFirstKvSTile,
                                      uint32_t ubSBufId, uint32_t l1PBufId, Arch::CrossCoreFlag qkReadyFlag,
                                      Arch::CrossCoreFlag softmaxReadyFlag, uint32_t qSBlockSize, uint32_t kvSStartIdx,
                                      uint32_t kvSEndIdx, uint64_t maskTokenBase, __gm__ uint8_t* treeMaskGm,
                                      __gm__ uint8_t* packedMaskGm, uint64_t treeMaskRowStride,
                                      uint64_t packedMaskRowStride)
    {
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();
        uint32_t totalRows = actualBlockShape.m();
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

        const bool usePacked = packedMaskGm != nullptr;
        const uint32_t rowStride =
            usePacked ? static_cast<uint32_t>(packedMaskRowStride) : static_cast<uint32_t>(treeMaskRowStride);
        const uint32_t colOffset = usePacked ? (kvSStartIdx / 8U) : kvSStartIdx;
        const uint32_t alignedColOffset = usePacked ? (colOffset & ~31U) : colOffset;
        const uint32_t packedWordShift = usePacked ? ((colOffset & 31U) / 8U) : 0U;
        const uint32_t tileRowBytes = usePacked ? 32U : 128U;
        const bool tileInBounds = alignedColOffset < rowStride && (rowStride - alignedColOffset) >= tileRowBytes;

        __ubuf__ ElementOutput* pAddr = (__ubuf__ ElementOutput*)lpUbTensor[ubSBufId * MAX_UB_P_ELEM_NUM].GetPhyAddr();
        __ubuf__ ElementInput* sAddr = (__ubuf__ ElementInput*)lsUbTensor[ubSBufId * MAX_UB_S_ELEM_NUM].GetPhyAddr();
        __ubuf__ float* lastMaxAddr = (__ubuf__ float*)GmAddr();
        __ubuf__ float* lastMaxStartAddr = (__ubuf__ float*)GmAddr();
        __ubuf__ float* lastSumAddr = (__ubuf__ float*)GlAddr();
        __ubuf__ ElementInput* nowMaxAddr = (__ubuf__ ElementInput*)LmAddr();
        __ubuf__ ElementInput* nowMaxStartAddr = (__ubuf__ ElementInput*)LmAddr();
        __ubuf__ ElementInput* nowSumAddr = (__ubuf__ ElementInput*)llUbTensor.GetPhyAddr();
        __ubuf__ float* expMaxUbAddr = (__ubuf__ float*)dmUbTensor[l1PBufId * DM_UB_GLOBAL_ELEM_NUM].GetPhyAddr();
        __ubuf__ ElementMask* maskUbAddr = (__ubuf__ ElementMask*)maskUbTensor.GetPhyAddr();

        AscendC::GlobalTensor<uint8_t> gMask;
        gMask.SetGlobalBuffer(usePacked ? packedMaskGm : treeMaskGm);

        CopyGmToUbMask copyGmToUbMask;
        auto ubMaskLayoutTla = tla::MakeLayout<ElementMask, LayoutMask>(m, 128U);
        auto ubMaskTensorTla = tla::MakeTensor(maskUbTensor, ubMaskLayoutTla, Arch::PositionUB{});
        auto gmMaskLayoutTla = tla::MakeLayout<ElementMask, LayoutMask>(maskTokenBase + rowStart + m, rowStride);
        auto gmMaskTensorTla = tla::MakeTensor(gMask, gmMaskLayoutTla, Arch::PositionGM{});

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(4);
        uint32_t groupRow = rowStart;
        uint32_t ubRowOffset = 0U;
        uint32_t remainingRows = m;
        while (remainingRows > 0U) {
            uint32_t localS = groupRow % qSBlockSize;
            uint32_t rowsThisHead = qSBlockSize - localS;
            rowsThisHead = rowsThisHead < remainingRows ? rowsThisHead : remainingRows;
            if (tileInBounds) {
                auto gmMaskTile = GetTile(gmMaskTensorTla, tla::MakeCoord(maskTokenBase + localS, alignedColOffset),
                                          tla::MakeShape(rowsThisHead, tileRowBytes));
                auto ubMaskTile = GetTile(ubMaskTensorTla, tla::MakeCoord(ubRowOffset, usePacked ? 64 : 0),
                                          tla::MakeShape(rowsThisHead, tileRowBytes));
                copyGmToUbMask(ubMaskTile, gmMaskTile);
            } else {
                AscendC::Duplicate(maskUbTensor[ubRowOffset * 128U], static_cast<uint8_t>(usePacked ? 0U : 1U),
                                   rowsThisHead * 128U);
            }
            groupRow += rowsThisHead;
            ubRowOffset += rowsThisHead;
            remainingRows -= rowsThisHead;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4);

        WaitCrossCoreSync<4, PIPE_V>(qkReadyFlag);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
        if (!usePacked) {
            ConvertTreeMaskToPackedKeep(maskUbAddr, m);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            ExtractPackedTreeMaskToPredicates(maskUbAddr, m, 64U + packedWordShift * 8U);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ubSBufId + 2);
        if (isFirstKvSTile) {
            if (n > 64) {
                ComputeScaleAndMaxMask<ElementInput, ElementOutput, false>(
                    sAddr, lastMaxAddr, lastMaxStartAddr, lastMaxStartAddr, pAddr, lastSumAddr, maskUbAddr, m, nLoops,
                    tailN, nPadding, scaleValue, softcapValue, 128, blockStride, nRound);
            } else {
                ComputeScaleAndMaxMask64<ElementInput, ElementOutput, false>(
                    sAddr, lastMaxAddr, lastMaxStartAddr, lastMaxStartAddr, pAddr, lastSumAddr, maskUbAddr, m, nLoops,
                    tailN, nPadding, scaleValue, softcapValue, 128, blockStride, nRound);
            }
        } else {
            if (n > 64) {
                ComputeScaleAndMaxMask<ElementInput, ElementOutput, true>(
                    sAddr, nowMaxAddr, nowMaxStartAddr, lastMaxStartAddr, pAddr, nowSumAddr, maskUbAddr, m, nLoops,
                    tailN, nPadding, scaleValue, softcapValue, 128, blockStride, nRound);
            } else {
                ComputeScaleAndMaxMask64<ElementInput, ElementOutput, true>(
                    sAddr, nowMaxAddr, nowMaxStartAddr, lastMaxStartAddr, pAddr, nowSumAddr, maskUbAddr, m, nLoops,
                    tailN, nPadding, scaleValue, softcapValue, 128, blockStride, nRound);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ubSBufId);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ubSBufId);
        SetCrossCoreSync<4, PIPE_V>(qkReadyFlag);

        auto ubPLayoutTla = tla::MakeLayout<ElementOutput, LayoutOutput>(mRound, nRound);
        auto ubPTensorTla = tla::MakeTensor(lpUbTensor[ubSBufId * MAX_UB_P_ELEM_NUM], ubPLayoutTla, Arch::PositionUB{});
        auto ubPTensorTlaTile = GetTile(ubPTensorTla, tla::MakeCoord(0, 0), tla::MakeShape(m, n));
        auto l1PTensorTlaTile = GetTile(l1PTensorTla, tla::MakeCoord(rowStart, 0), tla::MakeShape(m, n));
        WaitCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);

        CopyPUbToPL1(l1PTensorTlaTile, ubPTensorTlaTile, m);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ubSBufId + 2);
        SetCrossCoreSync<4, PIPE_MTE3>(softmaxReadyFlag);
        if (!isFirstKvSTile) {
            UpdateExpSumAndExpMax<ElementInput>(lastSumAddr, expMaxUbAddr, lastMaxAddr, nowSumAddr, nowMaxAddr, mLoops,
                                                tailM);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

  private:
    ElementInput scaleValue;
    ElementInput softcapValue;
    AscendC::LocalTensor<ElementInput> lsUbTensor;
    AscendC::LocalTensor<ElementOutput> lpUbTensor;
    AscendC::LocalTensor<ElementMask> maskUbTensor;
    AscendC::LocalTensor<float> gmUbTensor;
    AscendC::LocalTensor<float> glUbTensor;
    AscendC::LocalTensor<float> dmUbTensor;
    AscendC::LocalTensor<ElementInput> lmUbTensor;
    AscendC::LocalTensor<ElementInput> llUbTensor;
    // Per-task statistics slots as byte offsets from the UB base tensors.
    uint32_t lmSlotByteOff_[fa950_plan::STATS_TASK_STAGES];
    uint32_t gmSlotByteOff_[fa950_plan::STATS_TASK_STAGES];
    uint32_t glSlotByteOff_[fa950_plan::STATS_TASK_STAGES];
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

    __simd_vf__ static inline void ConvertTreeMaskToPackedKeep(__ubuf__ ElementMask* maskUb, uint16_t m)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<uint8_t> rawMask;
        RegTensor<uint8_t> rawMaskHi;
        MaskReg pregAll = CreateMask<uint8_t, MaskPattern::ALL>();
        MaskReg pregKeep;
        MaskReg pregKeepHi;
        for (uint16_t i = 0; i < m; ++i) {
            __ubuf__ uint8_t* row = reinterpret_cast<__ubuf__ uint8_t*>(maskUb + i * 128);
            LoadAlign(rawMaskHi, row + 64);
            Compares<uint8_t, AscendC::CMPMODE::EQ>(pregKeepHi, rawMaskHi, static_cast<uint8_t>(0), pregAll);
            StoreAlign<uint8_t, MaskDist::DIST_NORM>(row + 32, pregKeepHi);
            LoadAlign(rawMask, row);
            Compares<uint8_t, AscendC::CMPMODE::EQ>(pregKeep, rawMask, static_cast<uint8_t>(0), pregAll);
            StoreAlign<uint8_t, MaskDist::DIST_NORM>(row, pregKeep);
        }
    }

    __simd_vf__ static inline void ExtractPackedTreeMaskToPredicates(__ubuf__ ElementMask* maskUb, uint16_t m,
                                                                     uint32_t srcByteOffset)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<uint8_t> vLo;
        RegTensor<uint8_t> vHi;
        uint32_t predBytes = 8;
        MaskReg preg8 = UpdateMask<uint8_t>(predBytes);
        for (uint16_t i = 0; i < m; ++i) {
            __ubuf__ uint8_t* row = reinterpret_cast<__ubuf__ uint8_t*>(maskUb + i * 128);
            __ubuf__ uint8_t* src = row + srcByteOffset;
            UnalignRegForLoad uregLo;
            UnalignRegForLoad uregHi;
            LoadUnAlignPre(uregLo, src);
            LoadUnAlign(vLo, uregLo, src);
            LoadUnAlignPre(uregHi, src + 8);
            LoadUnAlign(vHi, uregHi, src + 8);
            StoreAlign<uint8_t, StoreDist::DIST_NORM>(row, vLo, preg8);
            StoreAlign<uint8_t, StoreDist::DIST_NORM>(row + 32, vHi, preg8);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }

    template <typename ElementS, typename ElementP, bool isUpdate>
    __simd_vf__ static inline void
    ComputeScaleAndMaxMask(__ubuf__ ElementS* srcUb, __ubuf__ ElementS* newMaxUb, __ubuf__ ElementS* newMaxUbStart,
                           __ubuf__ ElementS* LastMaxUbStart, __ubuf__ ElementP* expUb, __ubuf__ ElementS* expSumUb,
                           __ubuf__ ElementMask* maskUb, uint16_t m, uint16_t nLoops, uint32_t tailN, uint32_t nPadding,
                           ElementInput dScale, ElementInput dSoftcap, uint16_t S2BaseSize, uint32_t blockStride,
                           uint32_t repeatStride)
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

        Duplicate(minVreg, MIN_VALUE);
        RegTensor<float> paddingVreg;
        Duplicate(paddingVreg, -std::numeric_limits<float>::infinity());
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign(srcVreg, srcUb + i * S2BaseSize);
            LoadAlign(srcVreg_unroll, srcUb + i * S2BaseSize + FLOAT_REP_SIZE);

            Muls(srcVreg, srcVreg, dScale, pregFull);
            Muls(srcVreg_unroll, srcVreg_unroll, dScale, pregTailN);
            if constexpr (HAS_SOFTCAP_) {
                ApplySoftcap(srcVreg, softcapVreg, pregFull, dSoftcap);
                ApplySoftcap(srcVreg_unroll, softcapVreg, pregTailN, dSoftcap);
            }
            // Blocked live tokens use MIN_VALUE. Padding contributes no mass,
            // even when every live token in the row is blocked.
            LoadAlign<uint8_t, MaskDist::DIST_US>(pregCompare, maskUb + i * 128);
            MaskUnPack(pregCompare, pregCompare);
            LoadAlign<uint8_t, MaskDist::DIST_US>(pregCompare_unroll, maskUb + i * 128 + 32);
            MaskUnPack(pregCompare_unroll, pregCompare_unroll);
            Select(srcVreg_mask, srcVreg, minVreg, pregCompare);
            Select(srcVreg_mask_unroll, srcVreg_unroll, minVreg, pregCompare_unroll);

            Select(srcVreg_unroll_new, srcVreg_mask_unroll, paddingVreg, pregTailN);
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

    template <typename ElementS, typename ElementP, bool isUpdate>
    __simd_vf__ static inline void
    ComputeScaleAndMaxMask64(__ubuf__ ElementS* srcUb, __ubuf__ ElementS* newMaxUb, __ubuf__ ElementS* newMaxUbStart,
                             __ubuf__ ElementS* LastMaxUbStart, __ubuf__ ElementP* expUb, __ubuf__ ElementS* expSumUb,
                             __ubuf__ ElementMask* maskUb, uint16_t m, uint16_t nLoops, uint32_t tailN,
                             uint32_t nPadding, ElementInput dScale, ElementInput dSoftcap, uint16_t S2BaseSize,
                             uint32_t blockStride, uint32_t repeatStride)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> minVreg;
        RegTensor<float> srcVreg;
        RegTensor<float> srcVreg_unroll_new;
        RegTensor<float> maxSrcVreg;
        RegTensor<float> maxTmpVreg;
        RegTensor<float> maxBrcVreg;
        RegTensor<float> expEvenVreg;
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


        Duplicate(minVreg, MIN_VALUE);
        RegTensor<float> paddingVreg;
        Duplicate(paddingVreg, -std::numeric_limits<float>::infinity());
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign(srcVreg, srcUb + i * S2BaseSize);
            Muls(srcVreg, srcVreg, dScale, pregTailN);
            if constexpr (HAS_SOFTCAP_) {
                ApplySoftcap(srcVreg, softcapVreg, pregTailN, dSoftcap);
            }
            LoadAlign<uint8_t, MaskDist::DIST_US>(pregCompare, maskUb + i * 128);
            MaskUnPack(pregCompare, pregCompare);
            Select(srcVreg_mask, srcVreg, minVreg, pregCompare);
            Select(srcVreg_unroll_new, srcVreg_mask, paddingVreg, pregTailN);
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

    template <typename ElementS>
    __simd_vf__ static inline void UpdateExpSumAndExpMax(__ubuf__ float* sumUb, __ubuf__ float* expMaxUb,
                                                         __ubuf__ float* maxUb, __ubuf__ ElementS* expSumUb,
                                                         __ubuf__ ElementS* nowMaxUb, uint16_t mLoops, uint32_t tailM)
    {
        using namespace AscendC::MicroAPI;

        RegTensor<ElementS> nowMaxTmpVreg;
        RegTensor<float> lastMaxVreg;
        RegTensor<float> expMaxVreg;
        RegTensor<float> lastExpSumVreg;
        RegTensor<ElementS> brcExpSumTmpVreg;
        RegTensor<float> updateExpSumVreg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        LoadAlign(lastMaxVreg, maxUb);
        LoadAlign(nowMaxTmpVreg, nowMaxUb);
        FusedExpSub(expMaxVreg, lastMaxVreg, nowMaxTmpVreg, pregFull);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb, expMaxVreg, pregFull);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(maxUb, nowMaxTmpVreg, pregFull);

        LoadAlign(lastExpSumVreg, sumUb);
        LoadAlign(brcExpSumTmpVreg, expSumUb);
        Mul(updateExpSumVreg, expMaxVreg, lastExpSumVreg, pregFull);
        Add(updateExpSumVreg, updateExpSumVreg, brcExpSumTmpVreg, pregFull);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, updateExpSumVreg, pregFull);
    }
};
} // namespace Catlass::Epilogue::Block
