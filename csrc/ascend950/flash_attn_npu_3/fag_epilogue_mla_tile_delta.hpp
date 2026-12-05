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
#ifndef FAG_EPILOGUE_MLA_TILE_DELTA_HPP
#define FAG_EPILOGUE_MLA_TILE_DELTA_HPP

#include "catlass/arch/resource.hpp"
#include "fag_block.h"

namespace Catlass::Epilogue::Block {

template <class DataType>
class FagMlaTileDelta {
  public:
    CATLASS_DEVICE void Init(GM_ADDR dout, GM_ADDR out)
    {
        doutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(dout));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(out));
    }

    CATLASS_DEVICE void SetBuffers(uint32_t slot, AscendC::LocalTensor<DataType> dout,
                                   AscendC::LocalTensor<DataType> out)
    {
        doutUb_[slot] = dout;
        outUb_[slot] = out;
    }

    CATLASS_DEVICE void Prefetch(uint32_t slot, uint32_t rows, uint64_t doutOffset, uint64_t outOffset,
                                 uint64_t doutStride, uint64_t outStride, event_t slotReady)
    {
        const AscendC::DataCopyPadExtParams<DataType> pad{false, 0, 0, 0};
        const AscendC::DataCopyExtParams doCopy{static_cast<uint16_t>(rows), 128U * sizeof(DataType),
                                                static_cast<int64_t>((doutStride - 128U) * sizeof(DataType)), 0, 0};
        const AscendC::DataCopyExtParams outCopy{static_cast<uint16_t>(rows), 128U * sizeof(DataType),
                                                 static_cast<int64_t>((outStride - 128U) * sizeof(DataType)), 0, 0};
        AscendC::DataCopyPad(doutUb_[slot], doutGm_[doutOffset], doCopy, pad);
        AscendC::DataCopyPad(outUb_[slot], outGm_[outOffset], outCopy, pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slotReady);
    }

    CATLASS_DEVICE void Compute(uint32_t slot, uint32_t rows, AscendC::LocalTensor<float> delta, event_t slotFree,
                                event_t slotReady)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slotReady);
        SoftmaxGradFrontVF(reinterpret_cast<__ubuf__ DataType*>(doutUb_[slot].GetPhyAddr()),
                           reinterpret_cast<__ubuf__ DataType*>(outUb_[slot].GetPhyAddr()),
                           reinterpret_cast<__ubuf__ float*>(delta.GetPhyAddr()), rows, 128U, 128U);
        // Publish delta and finish the operand reads before V1 overwrites P.
        // This is a handoff for one slot, not a pipeline-wide barrier.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slotFree);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slotFree);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slotReady);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slotReady);
    }

  private:
    __simd_vf__ inline static void SoftmaxGradFrontVF(__ubuf__ DataType* dout, __ubuf__ DataType* out,
                                                      __ubuf__ float* delta, uint32_t rows, uint32_t realD,
                                                      uint32_t rowStride)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<DataType> doutPacked0, outPacked0;
        RegTensor<DataType> doutPacked1, outPacked1;
        RegTensor<float> doutEven, doutOdd, outEven, outOdd;
        RegTensor<float> productEven, productOdd, productSum;
        RegTensor<float> reduced0, reduced1, reduced;
        UnalignReg storeState;
        MaskReg packedMask = CreateMask<DataType, MaskPattern::ALL>();
        MaskReg fullFp32Mask = CreateMask<float, MaskPattern::ALL>();
        constexpr static CastTrait b16ToFp32Even = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                    AscendC::RoundMode::UNKNOWN};
        constexpr static CastTrait b16ToFp32Odd = {RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                   AscendC::RoundMode::UNKNOWN};

        for (uint16_t row = 0; row < static_cast<uint16_t>(rows); ++row) {
            const uint32_t firstValid = realD < 128U ? realD : 128U;
            uint32_t firstPairs = (firstValid + 1U) / 2U;
            uint32_t firstOdd = firstValid / 2U;
            MaskReg firstPairMask = UpdateMask<float>(firstPairs);
            MaskReg firstOddMask = UpdateMask<float>(firstOdd);

            LoadAlign(doutPacked0, dout + row * rowStride);
            LoadAlign(outPacked0, out + row * rowStride);
            Cast<float, DataType, b16ToFp32Even>(doutEven, doutPacked0, packedMask);
            Cast<float, DataType, b16ToFp32Odd>(doutOdd, doutPacked0, packedMask);
            Cast<float, DataType, b16ToFp32Even>(outEven, outPacked0, packedMask);
            Cast<float, DataType, b16ToFp32Odd>(outOdd, outPacked0, packedMask);
            Mul(productEven, doutEven, outEven, firstPairMask);
            Mul(productOdd, doutOdd, outOdd, firstOddMask);
            Add(productSum, productEven, productOdd, firstPairMask);
            Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(reduced0, productSum, firstPairMask);

            Duplicate(reduced1, 0.0F);
            if (realD > 128U) {
                const uint32_t secondValid = realD - 128U;
                uint32_t secondPairs = (secondValid + 1U) / 2U;
                uint32_t secondOdd = secondValid / 2U;
                MaskReg secondPairMask = UpdateMask<float>(secondPairs);
                MaskReg secondOddMask = UpdateMask<float>(secondOdd);
                LoadAlign(doutPacked1, dout + row * rowStride + 128U);
                LoadAlign(outPacked1, out + row * rowStride + 128U);
                Cast<float, DataType, b16ToFp32Even>(doutEven, doutPacked1, packedMask);
                Cast<float, DataType, b16ToFp32Odd>(doutOdd, doutPacked1, packedMask);
                Cast<float, DataType, b16ToFp32Even>(outEven, outPacked1, packedMask);
                Cast<float, DataType, b16ToFp32Odd>(outOdd, outPacked1, packedMask);
                Mul(productEven, doutEven, outEven, secondPairMask);
                Mul(productOdd, doutOdd, outOdd, secondOddMask);
                Add(productSum, productEven, productOdd, secondPairMask);
                Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(reduced1, productSum, secondPairMask);
            }
            Add(reduced, reduced0, reduced1, fullFp32Mask);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(delta, reduced, storeState, 1);
        }
        StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(delta, storeState, 0);
    }

    AscendC::GlobalTensor<DataType> doutGm_, outGm_;
    AscendC::LocalTensor<DataType> doutUb_[2], outUb_[2];
};
} // namespace Catlass::Epilogue::Block
#endif
