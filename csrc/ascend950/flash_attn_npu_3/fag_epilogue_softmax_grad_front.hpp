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
#ifndef FLASH_ATTN_NPU_ASCEND950_V3_FAG_EPILOGUE_SOFTMAX_GRAD_FRONT_HPP
#define FLASH_ATTN_NPU_ASCEND950_V3_FAG_EPILOGUE_SOFTMAX_GRAD_FRONT_HPP

#include "catlass/arch/resource.hpp"
#include "fag_common.h"
#include "fag_ub_layout.hpp"

namespace Catlass::Epilogue::Block {

template <typename DataType, class ArchTag, class TilingData>
class FagSoftmaxGradFront {
  public:
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    template <bool OverlapDelta = false>
#endif
    CATLASS_DEVICE void Init(Catlass::Arch::Resource<ArchTag>& resource, GM_ADDR dout, GM_ADDR out, GM_ADDR workspace,
                             GM_ADDR tiling)
    {
        tiling_ = reinterpret_cast<const __gm__ TilingData*>(tiling);
        doutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(dout));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(out));
        deltaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + tiling_->deltaOffset));

        const uint32_t tileRows = GetTileRows(tiling_->vHeadDim);
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        const uint32_t maxAlignedD = OverlapDelta ? 128U : GetMaxAlignedD(tiling_->vHeadDim);
#else
        const uint32_t maxAlignedD = GetMaxAlignedD(tiling_->vHeadDim);
#endif
        const uint32_t doutBytes = tileRows * maxAlignedD * sizeof(DataType);
        const uint32_t slotBytes = 2U * doutBytes + tileRows * sizeof(float);
        for (uint32_t slot = 0; slot < 2U; ++slot) {
            uint32_t slotOffset = slot * slotBytes;
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
            if constexpr (OverlapDelta) {
                // The first cube tiles write S and dP. Delta uses the rest of each pipeline half.
                const auto slots = FagUbLayout::MakePipelineSlots(128, false, false);
                slotOffset = slot * slots.halfBytes + slots.attenMask;
            }
#endif
            doutUb_[slot] = resource.ubBuf.template GetBufferByByte<DataType>(slotOffset);
            outUb_[slot] = resource.ubBuf.template GetBufferByByte<DataType>(slotOffset + doutBytes);
            deltaUb_[slot] = resource.ubBuf.template GetBufferByByte<float>(slotOffset + 2U * doutBytes);
        }
    }

#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    // Each AIV owns one half of a query tile. The caller reserves a FP32
    // staging slice and a separate persistent 64-row delta tile in its UB.
    template <uint32_t Dim, uint32_t rows>
    CATLASS_DEVICE void FillOwnedRows(uint32_t batch, uint32_t head, uint64_t token, uint32_t count,
                                      AscendC::LocalTensor<float> scratch, AscendC::LocalTensor<float> delta,
                                      event_t reuse, event_t loaded, event_t readDone, event_t written)
    {
        static_assert(Dim == 128 || Dim == 256);
        static_assert(rows > 0 && 64 % rows == 0);
        auto dy = scratch.template ReinterpretCast<DataType>();
        auto y = dy[rows * Dim];
        const auto& ds = tiling_->inputStrides.dout;
        const auto& os = tiling_->inputStrides.out;
        const uint64_t dyBase = batch * ds.batch + head * ds.head + token * ds.sequence;
        const uint64_t yBase = batch * os.batch + head * os.head + token * os.sequence;
        AscendC::DataCopyExtParams dyCopy{rows, Dim * sizeof(DataType), int64_t((ds.sequence - Dim) * sizeof(DataType)),
                                          0, 0};
        AscendC::DataCopyExtParams yCopy{rows, Dim * sizeof(DataType), int64_t((os.sequence - Dim) * sizeof(DataType)),
                                         0, 0};
        AscendC::DataCopyPadExtParams<DataType> pad{false, 0, 0, 0};
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(reuse);
        for (uint32_t offset = 0; offset < count; offset += rows) {
            const uint32_t valid = count - offset < rows ? count - offset : rows;
            dyCopy.blockCount = yCopy.blockCount = valid;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(readDone);
            AscendC::DataCopyPad(dy, doutGm_[dyBase + offset * ds.sequence], dyCopy, pad);
            AscendC::DataCopyPad(y, outGm_[yBase + offset * os.sequence], yCopy, pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loaded);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loaded);
            SoftmaxGradFrontVF<Dim == 256>(reinterpret_cast<__ubuf__ DataType*>(dy.GetPhyAddr()),
                                           reinterpret_cast<__ubuf__ DataType*>(y.GetPhyAddr()),
                                           reinterpret_cast<__ubuf__ float*>(delta[offset].GetPhyAddr()), valid, Dim,
                                           Dim);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(readDone);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(written);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(written);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(reuse);
    }
#endif

    CATLASS_DEVICE void operator()(uint32_t vectorCoreId, uint32_t vectorCoreNum, event_t mte3ToMte2Ping,
                                   event_t mte3ToMte2Pong, event_t mte2ToVPing, event_t mte2ToVPong,
                                   event_t vToMte3Ping, event_t vToMte3Pong)
    {
        const uint32_t tileRows = GetTileRows(tiling_->vHeadDim);
        const uint32_t realD = static_cast<uint32_t>(tiling_->vHeadDim);
        // Actual UB row pitch: DataCopyPad packs rows tightly (dstStride = 0),
        // aligning each row only to 32B, i.e. RoundUp(realD, 16) elements.
        // Do NOT use GetMaxAlignedD() here; that is the slot allocation pitch.
        const uint32_t alignedD = (realD + 15U) / 16U * 16U;
        const uint64_t totalRows = tiling_->totalQ * tiling_->qHeadNum;
        if (vectorCoreNum == 0U)
            return;
        const uint64_t perCore = (totalRows + vectorCoreNum - 1U) / vectorCoreNum;
        const uint64_t rangeBegin = static_cast<uint64_t>(vectorCoreId) * perCore;
        if (rangeBegin >= totalRows)
            return;
        const uint64_t rangeCount = totalRows - rangeBegin < perCore ? totalRows - rangeBegin : perCore;

#ifdef FAG_DENSE_BSND_KERNEL
        const bool isTnd = tiling_->layout == static_cast<uint32_t>(FAGTiling950::Layout::TND);
        const uint64_t plane = isTnd ? tiling_->totalQ : tiling_->qSeqlen;
        const uint64_t heads = tiling_->qHeadNum;
        const FagTensorStrides doStrides{tiling_->inputStrides.dout.batch, tiling_->inputStrides.dout.sequence,
                                         tiling_->inputStrides.dout.head};
        const FagTensorStrides outStrides{tiling_->inputStrides.out.batch, tiling_->inputStrides.out.sequence,
                                          tiling_->inputStrides.out.head};
#endif
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(mte3ToMte2Ping);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(mte3ToMte2Pong);
        uint64_t done = 0;
        uint32_t pingPongIdx = 0;
        while (done < rangeCount) {
            const uint32_t slot = pingPongIdx;
            const event_t mte3ToMte2Event = slot == 0U ? mte3ToMte2Ping : mte3ToMte2Pong;
            const event_t mte2ToVEvent = slot == 0U ? mte2ToVPing : mte2ToVPong;
            const event_t vToMte3Event = slot == 0U ? vToMte3Ping : vToMte3Pong;
            const uint64_t remaining = rangeCount - done;
            uint32_t rows = static_cast<uint32_t>(remaining < tileRows ? remaining : tileRows);
            const uint64_t rowBegin = rangeBegin + done;
            // Iterate BNS (or N,T for packed input), stopping at a head-plane boundary.
#ifdef FAG_DENSE_BSND_KERNEL
            const uint64_t token = rowBegin % plane;
            const uint64_t head = rowBegin / plane % heads;
            const uint64_t batch = isTnd ? 0 : rowBegin / plane / heads;
            rows = rows < plane - token ? rows : static_cast<uint32_t>(plane - token);
#else
            const bool isTnd = tiling_->layout == static_cast<uint32_t>(FAGTiling950::Layout::TND);
            const uint64_t plane = isTnd ? tiling_->totalQ : tiling_->qSeqlen;
            const uint64_t token = rowBegin % plane;
            const uint64_t head = rowBegin / plane % tiling_->qHeadNum;
            const uint64_t batch = isTnd ? 0 : rowBegin / plane / tiling_->qHeadNum;
            rows = rows < plane - token ? rows : static_cast<uint32_t>(plane - token);
            const FagTensorStrides doStrides{tiling_->inputStrides.dout.batch, tiling_->inputStrides.dout.sequence,
                                             tiling_->inputStrides.dout.head};
            const FagTensorStrides outStrides{tiling_->inputStrides.out.batch, tiling_->inputStrides.out.sequence,
                                              tiling_->inputStrides.out.head};
#endif
            const uint64_t doOffset = batch * doStrides.batch + token * doStrides.sequence + head * doStrides.head;
            const uint64_t outOffset = batch * outStrides.batch + token * outStrides.sequence + head * outStrides.head;
            AscendC::DataCopyExtParams doCopy{
                static_cast<uint16_t>(rows), static_cast<uint32_t>(realD * sizeof(DataType)),
                static_cast<int64_t>((doStrides.sequence - realD) * sizeof(DataType)), 0, 0};
            AscendC::DataCopyExtParams outCopy{
                static_cast<uint16_t>(rows), static_cast<uint32_t>(realD * sizeof(DataType)),
                static_cast<int64_t>((outStrides.sequence - realD) * sizeof(DataType)), 0, 0};
            AscendC::DataCopyPadExtParams<DataType> padParams{false, 0, 0, 0};
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mte3ToMte2Event);
            AscendC::DataCopyPad(doutUb_[slot], doutGm_[doOffset], doCopy, padParams);
            AscendC::DataCopyPad(outUb_[slot], outGm_[outOffset], outCopy, padParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(mte2ToVEvent);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(mte2ToVEvent);

            if (realD > 256U) {
                const uint32_t fullChunkCount = realD / 128U;
                const uint32_t tailElements = realD % 128U;
                if (tailElements == 0U) {
                    SoftmaxGradFrontLargeD<false>(reinterpret_cast<__ubuf__ DataType*>(doutUb_[slot].GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ DataType*>(outUb_[slot].GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ float*>(deltaUb_[slot].GetPhyAddr()), rows,
                                                  fullChunkCount, 0U, alignedD);
                } else {
                    SoftmaxGradFrontLargeD<true>(reinterpret_cast<__ubuf__ DataType*>(doutUb_[slot].GetPhyAddr()),
                                                 reinterpret_cast<__ubuf__ DataType*>(outUb_[slot].GetPhyAddr()),
                                                 reinterpret_cast<__ubuf__ float*>(deltaUb_[slot].GetPhyAddr()), rows,
                                                 fullChunkCount, tailElements, alignedD);
                }
            } else {
                if (realD > 128U) {
                    SoftmaxGradFrontVF<true>(reinterpret_cast<__ubuf__ DataType*>(doutUb_[slot].GetPhyAddr()),
                                             reinterpret_cast<__ubuf__ DataType*>(outUb_[slot].GetPhyAddr()),
                                             reinterpret_cast<__ubuf__ float*>(deltaUb_[slot].GetPhyAddr()), rows,
                                             realD, alignedD);
                } else {
                    SoftmaxGradFrontVF<false>(reinterpret_cast<__ubuf__ DataType*>(doutUb_[slot].GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ DataType*>(outUb_[slot].GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ float*>(deltaUb_[slot].GetPhyAddr()), rows,
                                              realD, alignedD);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event);
            AscendC::DataCopyExtParams outputParams{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPad(deltaGm_[rowBegin], deltaUb_[slot], outputParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(mte3ToMte2Event);
            done += rows;
            pingPongIdx = 1U - pingPongIdx;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mte3ToMte2Ping);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mte3ToMte2Pong);
    }

  private:
    CATLASS_DEVICE static uint32_t GetTileRows(uint64_t vHeadDim)
    {
        // Two slots must fit alongside the existing delta pipeline. D>256 uses
        // half the rows; D<=256 keeps the original 64-row allocation.
        // Shared with the host UB budget check (fag_ub_layout.hpp).
        return FagUbLayout::DeltaTileRows(vHeadDim);
    }

    CATLASS_DEVICE static uint32_t GetMaxAlignedD(uint64_t vHeadDim)
    {
        return FagUbLayout::DeltaAlignedD(vHeadDim);
    }

    template <bool HAS_SECOND_CHUNK>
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
            uint32_t firstValid = realD;
            if constexpr (HAS_SECOND_CHUNK) {
                firstValid = 128U;
            }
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
            if constexpr (HAS_SECOND_CHUNK) {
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

    // D>256 variant: accumulate full 128-column chunks and an optional tail.
    template <bool HAS_TAIL>
    __simd_vf__ inline static void SoftmaxGradFrontLargeD(__ubuf__ DataType* dout, __ubuf__ DataType* out,
                                                          __ubuf__ float* delta, uint32_t rows, uint32_t fullChunkCount,
                                                          uint32_t tailElements, uint32_t rowStride)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<DataType> doutPacked;
        RegTensor<DataType> outPacked;
        RegTensor<float> doutEven;
        RegTensor<float> doutOdd;
        RegTensor<float> outEven;
        RegTensor<float> outOdd;
        RegTensor<float> productEven;
        RegTensor<float> productOdd;
        RegTensor<float> productSum;
        RegTensor<float> chunkReduced;
        RegTensor<float> reduced;
        UnalignReg storeState;
        MaskReg packedMask = CreateMask<DataType, MaskPattern::ALL>();
        MaskReg fullFp32Mask = CreateMask<float, MaskPattern::ALL>();
        constexpr static CastTrait b16ToFp32Even = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                    AscendC::RoundMode::UNKNOWN};
        constexpr static CastTrait b16ToFp32Odd = {RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                   AscendC::RoundMode::UNKNOWN};

        for (uint16_t row = 0; row < static_cast<uint16_t>(rows); ++row) {
            Duplicate(reduced, 0.0F);
            for (uint32_t chunk = 0; chunk < fullChunkCount; ++chunk) {
                const uint32_t dOff = chunk * 128U;
                uint32_t pairs = (128U + 1U) / 2U;
                uint32_t odd = 128U / 2U;
                MaskReg pairMask = UpdateMask<float>(pairs);
                MaskReg oddMask = UpdateMask<float>(odd);

                LoadAlign(doutPacked, dout + row * rowStride + dOff);
                LoadAlign(outPacked, out + row * rowStride + dOff);
                Cast<float, DataType, b16ToFp32Even>(doutEven, doutPacked, packedMask);
                Cast<float, DataType, b16ToFp32Odd>(doutOdd, doutPacked, packedMask);
                Cast<float, DataType, b16ToFp32Even>(outEven, outPacked, packedMask);
                Cast<float, DataType, b16ToFp32Odd>(outOdd, outPacked, packedMask);
                Mul(productEven, doutEven, outEven, pairMask);
                Mul(productOdd, doutOdd, outOdd, oddMask);
                Add(productSum, productEven, productOdd, pairMask);
                Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(chunkReduced, productSum, pairMask);
                Add(reduced, reduced, chunkReduced, fullFp32Mask);
            }
            if constexpr (HAS_TAIL) {
                const uint32_t tailOffset = fullChunkCount * 128U;
                // UpdateMask takes uint32_t& and decrements it; must stay non-const.
                uint32_t pairs = (tailElements + 1U) / 2U;
                uint32_t odd = tailElements / 2U;
                MaskReg pairMask = UpdateMask<float>(pairs);
                MaskReg oddMask = UpdateMask<float>(odd);
                LoadAlign(doutPacked, dout + row * rowStride + tailOffset);
                LoadAlign(outPacked, out + row * rowStride + tailOffset);
                Cast<float, DataType, b16ToFp32Even>(doutEven, doutPacked, packedMask);
                Cast<float, DataType, b16ToFp32Odd>(doutOdd, doutPacked, packedMask);
                Cast<float, DataType, b16ToFp32Even>(outEven, outPacked, packedMask);
                Cast<float, DataType, b16ToFp32Odd>(outOdd, outPacked, packedMask);
                Mul(productEven, doutEven, outEven, pairMask);
                Mul(productOdd, doutOdd, outOdd, oddMask);
                Add(productSum, productEven, productOdd, pairMask);
                Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(chunkReduced, productSum, pairMask);
                Add(reduced, reduced, chunkReduced, fullFp32Mask);
            }
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(delta, reduced, storeState, 1);
        }
        StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(delta, storeState, 0);
    }

    const __gm__ TilingData* tiling_ = nullptr;
    AscendC::GlobalTensor<DataType> doutGm_;
    AscendC::GlobalTensor<DataType> outGm_;
    AscendC::GlobalTensor<float> deltaGm_;
    AscendC::LocalTensor<DataType> doutUb_[2];
    AscendC::LocalTensor<DataType> outUb_[2];
    AscendC::LocalTensor<float> deltaUb_[2];
};

} // namespace Catlass::Epilogue::Block

#endif
