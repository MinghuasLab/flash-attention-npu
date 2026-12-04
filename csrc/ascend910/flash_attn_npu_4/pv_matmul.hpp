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

#ifndef CATLASS_GEMM_BLOCK_MMAD_PV_HPP_T
#define CATLASS_GEMM_BLOCK_MMAD_PV_HPP_T

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "fa_block.h"
#include "copy_l1_to_l0.hpp"

namespace Catlass::Gemm::Block {

template <bool PAGED_CACHE_FLAG_, bool ENABLE_UNIT_FLAG_, class L1TileShape_, class L0TileShape_, class AType_,
          class BType_, class CType_, class BiasType_, class TileCopy_, class TileMmad_>
struct BlockMmad<MmadAtlasA2FAIPVT<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_>, L1TileShape_, L0TileShape_, AType_, BType_,
                 CType_, BiasType_, TileCopy_, TileMmad_> {
  public:
    // Type Aliases
    using DispatchPolicy = MmadAtlasA2FAIPVT<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using ElementA = typename AType_::Element;
    using LayoutA = typename AType_::Layout;
    using ElementB = typename BType_::Element;
    using LayoutB = typename BType_::Layout;
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using TileMmad = TileMmad_;
    using CopyGmToL1A = typename TileCopy_::CopyGmToL1A;
    using CopyGmToL1B = typename TileCopy_::CopyGmToL1B;
    using CopyL1ToL0A = typename TileCopy_::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy_::CopyL1ToL0B;
    using CopyL0CToGm = typename TileCopy_::CopyL0CToGm;
    using ElementAccumulator =
        typename Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;
    using LayoutAInL1 = typename CopyL1ToL0A::LayoutSrc;
    using LayoutBInL1 = typename CopyL1ToL0B::LayoutSrc;
    using LayoutAInL0 = typename CopyL1ToL0A::LayoutDst;
    using LayoutBInL0 = typename CopyL1ToL0B::LayoutDst;
    using LayoutCInL0 = layout::zN;

    using L1AAlignHelper = Gemm::helper::L1AlignHelper<ElementA, LayoutA>;
    using L1BAlignHelper = Gemm::helper::L1AlignHelper<ElementB, LayoutB>;

    static constexpr uint32_t STAGES = DispatchPolicy::STAGES;
    static constexpr uint32_t L1A_SIZE = L1TileShape::M * L1TileShape::K * sizeof(ElementA);
    static constexpr uint32_t L1B_SIZE = L1TileShape::N * L1TileShape::K * sizeof(ElementB);
    static constexpr uint32_t L0A_SIZE = ArchTag::L0A_SIZE;
    static constexpr uint32_t L0B_SIZE = ArchTag::L0B_SIZE;
    static constexpr uint32_t L0C_SIZE = ArchTag::L0C_SIZE;
    static constexpr uint32_t L0A_PINGPONG_BUF_SIZE = L0A_SIZE / STAGES;
    static constexpr uint32_t L0B_PINGPONG_BUF_SIZE = L0B_SIZE / STAGES;
    static constexpr uint32_t L0C_PINGPONG_BUF_SIZE = L0C_SIZE / STAGES;
    static constexpr uint32_t BLOCK_SIZE = 16;
    static constexpr uint32_t EMBED_SPLIT_SIZE = 128;
    static constexpr uint32_t UNIT_BLOCK_STACK_NUM = 4;
    static constexpr uint32_t KV_BASE_BLOCK = 512;
    static constexpr uint32_t KV_SPLIT_SIZE = 128;
    static constexpr uint32_t LOAB_BLOCK = 1;
    static constexpr uint32_t COORD_DIM0 = 0;
    static constexpr uint32_t COORD_DIM1 = 1;
    static constexpr uint32_t COORD_DIM2 = 2;

    static_assert(std::is_same_v<LayoutC, layout::RowMajor>, "LayoutC only support RowMajor yet!");

    __aicore__ inline BlockMmad() {}

    __aicore__ inline ~BlockMmad() {}

    __aicore__ inline void SetPingPongState(BlockPingPongState* state)
    {
        pingPongState = state;
    }

    __aicore__ inline void SetPageStride(uint64_t stride)
    {
        pageStride = stride;
    }

    template <AscendC::TPosition Position, uint32_t PoolBytes, class Element>
    __aicore__ static inline AscendC::LocalTensor<Element> MakeBufTensor(const uint32_t offset)
    {
        AscendC::TBuffAddr addr{};
        addr.dataLen = PoolBytes - offset;
        addr.bufferAddr = offset;
        addr.bufferHandle = nullptr;
        addr.logicPos = static_cast<uint8_t>(Position);
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
        addr.absAddr = AscendC::GetBaseAddrCpu(static_cast<int8_t>(Position)) + offset;
#endif
        AscendC::LocalTensor<Element> tensor;
        tensor.SetAddr(addr);
        return tensor;
    }

    __aicore__ inline AscendC::LocalTensor<ElementA> GetL1ATensor(uint32_t bufId, uint32_t elemOffset = 0U) const
    {
        return MakeBufTensor<AscendC::TPosition::A1, ArchTag::L1_SIZE, ElementA>(
            l1ABaseByteOffset + l1ABufStrideBytes * bufId + elemOffset * sizeof(ElementA));
    }
    __aicore__ inline AscendC::LocalTensor<ElementB> GetL1BTensor(uint32_t elemOffset = 0U) const
    {
        return MakeBufTensor<AscendC::TPosition::A1, ArchTag::L1_SIZE, ElementB>(
            l1BBaseByteOffset + elemOffset * sizeof(ElementB));
    }
    __aicore__ inline AscendC::LocalTensor<ElementB> GetL1VTensor(uint32_t bufId, uint32_t elemOffset = 0U) const
    {
        return MakeBufTensor<AscendC::TPosition::A1, ArchTag::L1_SIZE, ElementB>(
            l1BBaseByteOffset + l1VBufStrideBytes * bufId + elemOffset * sizeof(ElementB));
    }
    __aicore__ inline AscendC::LocalTensor<ElementA> GetL0ATensor(uint32_t bufId) const
    {
        return MakeBufTensor<AscendC::TPosition::A2, ArchTag::L0A_SIZE, ElementA>(L0A_PINGPONG_BUF_SIZE * bufId);
    }
    __aicore__ inline AscendC::LocalTensor<ElementB> GetL0BTensor(uint32_t bufId) const
    {
        return MakeBufTensor<AscendC::TPosition::B2, ArchTag::L0B_SIZE, ElementB>(L0B_PINGPONG_BUF_SIZE * bufId);
    }
    __aicore__ inline AscendC::LocalTensor<ElementAccumulator> GetL0CTensor(uint32_t bufId) const
    {
        return MakeBufTensor<AscendC::TPosition::CO1, ArchTag::L0C_SIZE, ElementAccumulator>(
            L0C_PINGPONG_BUF_SIZE * bufId);
    }

    template <class Resource>
    __aicore__ inline void init(Resource& resource, uint32_t nDyn, uint32_t kDyn,
                                uint32_t KVStackLen = 512, uint32_t l1BufAddrStart = 0, uint32_t vL1Stages = 0,
                                uint32_t vSegLen = 0, uint32_t vSliceWidth = 0)
    {
        (void)resource;
        maxKVStackLen = KVStackLen;
        l1ABaseByteOffset = l1BufAddrStart;
        l1ABufStrideBytes = L1TileShape::M * kDyn * sizeof(ElementA);
        l1BBaseByteOffset = l1BufAddrStart + l1ABufStrideBytes * STAGES;
        l1VStages = (vL1Stages == 0U) ? 1U : vL1Stages;
        l1VSegLen = (vSegLen == 0U) ? KVStackLen : vSegLen;
        l1VSliceWidth = vSliceWidth;
        l1VBufStrideBytes = l1VSegLen * l1VSliceWidth * sizeof(ElementB);
        l1NDynamic = nDyn;
        l1KDynamic = kDyn;
    }

    __aicore__ inline void resetBlockStart(uint32_t kvStart, uint32_t pagedBlockSize)
    {
        blockStartOffset = kvStart * maxKVStackLen % pagedBlockSize;
    }

    __aicore__ inline void getBlockShape(GemmCoord& actualShape, uint32_t& nowLen)
    {
        actualShape[COORD_DIM2] = nowLen;
    }

    __aicore__ inline void getKVOffset(uint64_t& kOffset, uint32_t nIdx, uint32_t& strideKV)
    {
        kOffset = static_cast<uint64_t>(nIdx) * maxKVStackLen * strideKV;
    }

    __aicore__ inline void getKVOffset(AscendC::GlobalTensor<int32_t>& gBlockTable, uint64_t& kOffset,
                                       uint32_t blockStartOffset, uint32_t nowNIdx, uint32_t& strideKV,
                                       uint32_t& blockSize)
    {
        uint32_t blockTableId = gBlockTable.GetValue(nowNIdx);
        kOffset = static_cast<uint64_t>(blockTableId) * pageStride +
                  static_cast<uint64_t>(blockStartOffset) * strideKV;
    }

    __aicore__ inline void setBlockParam(uint32_t stackSeqTile, uint32_t& blockStart, uint32_t& blockEnd,
                                         uint32_t& curBlockTotalNum, uint32_t blockSize)
    {
        if (stackSeqTile >= blockStart && blockSize != 0) {
            blockEnd =
                ((stackSeqTile - blockStart) % blockSize == 0) ? blockSize : (stackSeqTile - blockStart) % blockSize;
            curBlockTotalNum = (((stackSeqTile - blockStart) + blockSize - 1) / blockSize) + 1;
        } else {
            blockStart = stackSeqTile;
            blockEnd = stackSeqTile + blockStartOffset;
            curBlockTotalNum = 1;
        }
    }

    __aicore__ inline void updateBlockOffset(uint32_t nowLen, uint32_t& curBlockIdx, uint32_t blockSize)
    {
        if (blockStartOffset + nowLen == blockSize) {
            blockStartOffset = 0;
        } else {
            blockStartOffset += nowLen;
        }
        curBlockIdx++;
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementA> gA, AscendC::GlobalTensor<ElementB> gB,
                                      AscendC::GlobalTensor<ElementC> gC, AscendC::GlobalTensor<int32_t> gBlockTable,
                                      LayoutA layoutA, LayoutB layoutB, LayoutC layoutC, GemmCoord actualOriShape,
                                      uint32_t& nIdx, uint32_t& nLoop, uint32_t& blockSize, uint32_t kvSeqlen,
                                      uint32_t strideKV, uint32_t blockStackNum, Arch::CrossCoreFlag softmaxFlag,
                                      bool = false,
                                      AscendC::GlobalTensor<ElementB> = AscendC::GlobalTensor<ElementB>(),
                                      uint64_t = 0,
                                      AscendC::GlobalTensor<int32_t> = AscendC::GlobalTensor<int32_t>(), uint32_t = 0,
                                      uint32_t = 0)
    {
        uint32_t rowNum = actualOriShape[COORD_DIM0];
        uint32_t embed = actualOriShape[COORD_DIM1];
        uint32_t stackSeqTile = actualOriShape[COORD_DIM2];

        if (embed > EMBED_SPLIT_SIZE * 2U) {
            headDimSplitPV(gA, gB, gC, gBlockTable, layoutA, layoutB, layoutC, actualOriShape, nIdx, blockSize,
                           strideKV, softmaxFlag);
            return;
        }

        GemmCoord actualShape{rowNum, embed, 0};
        uint64_t gBOffset = 0;

        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(stackSeqTile, embed);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        if constexpr (PAGED_CACHE_FLAG_) {
            uint32_t curBlockIdx = 0;
            uint32_t blockStart = blockSize - blockStartOffset;
            uint32_t blockEnd = 0;
            uint32_t curBlockTotalNum = 0;
            setBlockParam(stackSeqTile, blockStart, blockEnd, curBlockTotalNum, blockSize);
            while (curBlockIdx < curBlockTotalNum) {
                uint32_t nowLen = (curBlockIdx < (curBlockTotalNum - 1)) ? (blockSize - blockStartOffset)
                                                                         : (blockEnd - blockStartOffset);
                uint32_t nowNIdx = nIdx * maxKVStackLen / blockSize + curBlockIdx;
                getBlockShape(actualShape, nowLen);
                getKVOffset(gBlockTable, gBOffset, blockStartOffset, nowNIdx, strideKV, blockSize);
                auto layoutBTile = layoutB.GetTileLayout(MakeCoord(actualShape.k(), actualShape.n()));
                uint32_t curBlockSize = (curBlockIdx > 0) ? ((curBlockIdx - 1) * blockSize + blockStart) : 0;
                MatrixCoord l1BTileCoord{curBlockSize, 0};
                auto l1BTile = GetL1BTensor(layoutBInL1.GetOffset(l1BTileCoord));
                copyGmToL1B(l1BTile, gB[gBOffset], layoutBInL1, layoutBTile);
                updateBlockOffset(nowLen, curBlockIdx, blockSize);
            }
        } else {
            getBlockShape(actualShape, stackSeqTile);
            getKVOffset(gBOffset, nIdx, strideKV);
            auto layoutBTile = layoutB.GetTileLayout(MakeCoord(actualShape.k(), actualShape.n()));
            copyGmToL1B(GetL1BTensor(), gB[gBOffset], layoutBInL1, layoutBTile);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

        uint32_t mL1Loop = CeilDiv(rowNum, L1TileShape::M);
        uint32_t kL1Loop = CeilDiv(stackSeqTile, l1KDynamic);
        uint32_t nL1Loop = CeilDiv(embed, L0TileShape::N);

        for (uint32_t nL1Idx = 0; nL1Idx < nL1Loop; nL1Idx++) {
            uint32_t nL1Actual = (nL1Idx < nL1Loop - 1U) ? L0TileShape::N : (embed - nL1Idx * L0TileShape::N);
            for (uint32_t mL1Idx = 0; mL1Idx < mL1Loop; mL1Idx++) {
                uint32_t mL1Actual = (mL1Idx < mL1Loop - 1U) ? L1TileShape::M : (rowNum - mL1Idx * L1TileShape::M);
                l0CPingPongFlag = pingPongState->l0CPingPongFlag;
                pingPongState->l0CPingPongFlag = 1U - pingPongState->l0CPingPongFlag;
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
                for (uint32_t kL1Idx = 0; kL1Idx < kL1Loop; kL1Idx++) {
                    uint32_t kL1Actual = (kL1Idx < kL1Loop - 1U) ? l1KDynamic : (stackSeqTile - kL1Idx * l1KDynamic);
                    l1PPingPongFlag = pingPongState->l1PingPongFlag;
                    pingPongState->l1PingPongFlag = 1U - pingPongState->l1PingPongFlag;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1PPingPongFlag);
                    MatrixCoord gmATileCoord{mL1Idx * L1TileShape::M, kL1Idx * l1KDynamic};
                    auto gmTileA = gA[layoutA.GetOffset(gmATileCoord)];
                    auto layoutTileA = layoutA.GetTileLayout(MakeCoord(mL1Actual, kL1Actual));
                    LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(mL1Actual, kL1Actual);
                    // Overlap scalar address/layout setup with the preceding softmax.
                    if (nL1Idx == 0U && mL1Idx == 0U && kL1Idx == 0U) {
                        Arch::CrossCoreWaitFlag(softmaxFlag);
                    }
                    copyGmToL1A(GetL1ATensor(l1PPingPongFlag), gmTileA, layoutAInL1, layoutTileA);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1PPingPongFlag);

                    uint32_t kL0Loop = CeilDiv(kL1Actual, L0TileShape::K);
                    for (uint32_t kL0Idx = 0; kL0Idx < kL0Loop; kL0Idx++) {
                        uint32_t kL0Actual =
                            (kL0Idx < kL0Loop - 1U) ? L0TileShape::K : (kL1Actual - kL0Idx * L0TileShape::K);
                        LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL1Actual, kL0Actual);
                        MatrixCoord l1ATileCoord{0, kL0Idx * L0TileShape::K};
                        auto l1ATile = GetL1ATensor(l1PPingPongFlag, layoutAInL1.GetOffset(l1ATileCoord));

                        l0ABPingPongFlag = pingPongState->l0ABPingPongFlag;
                        pingPongState->l0ABPingPongFlag = 1U - pingPongState->l0ABPingPongFlag;

                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        if (kL0Idx == 0U) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1PPingPongFlag);
                        }
                        copyL1ToL0A(GetL0ATensor(l0ABPingPongFlag), l1ATile, layoutAInL0, layoutAInL1);
                        if (kL0Idx == kL0Loop - 1U) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1PPingPongFlag);
                        }

                        LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0Actual, nL1Actual);
                        MatrixCoord l1BTileCoord{kL1Idx * l1KDynamic + kL0Idx * L0TileShape::K,
                                                 L0TileShape::N * nL1Idx};
                        auto l1BTile = GetL1BTensor(layoutBInL1.GetOffset(l1BTileCoord));

                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                        copyL1ToL0B(GetL0BTensor(l0ABPingPongFlag), l1BTile, layoutBInL0, layoutBInL1);

                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        bool initMmad = (kL1Idx == 0U) && (kL0Idx == 0U);
                        uint32_t mL0Align = (mL1Actual + BLOCK_SIZE - 1U) / BLOCK_SIZE * BLOCK_SIZE;
                        tileMmad(GetL0CTensor(l0CPingPongFlag), GetL0ATensor(l0ABPingPongFlag), GetL0BTensor(l0ABPingPongFlag),
                                 mL0Align, nL1Actual, kL0Actual, initMmad);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                MatrixCoord gmCTileCoord{mL1Idx * L0TileShape::M, L0TileShape::N * nL1Idx};
                LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(mL1Actual, nL1Actual));
                auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL1Actual, nL1Actual));
                copyL0CToGm(gC[layoutC.GetOffset(gmCTileCoord)], GetL0CTensor(l0CPingPongFlag), layoutCTile, layoutInL0C);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
    }

    // Stage one (KV chunk, head-dim slice) tile of V into the V pool.
    __aicore__ inline void copyVHeadDimSliceToL1(AscendC::GlobalTensor<ElementB> gB,
                                                 AscendC::GlobalTensor<int32_t> gBlockTable, LayoutB layoutB,
                                                 uint32_t nIdx, uint32_t blockSize, uint32_t strideKV,
                                                 uint32_t kChunkIdx, uint32_t kChunkLen, uint32_t nSliceIdx,
                                                 uint32_t nSliceLen, uint32_t stage)
    {
        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kChunkLen, nSliceLen);
        if constexpr (PAGED_CACHE_FLAG_) {
            const uint32_t rowBase = nIdx * maxKVStackLen + kChunkIdx * l1KDynamic;
            uint32_t pageIdx = rowBase / blockSize;
            uint32_t pageOff = rowBase % blockSize;
            uint32_t dstRow = 0U;
            while (dstRow < kChunkLen) {
                const uint32_t segLen = AscendC::Std::min(kChunkLen - dstRow, blockSize - pageOff);
                const uint32_t blockTableId = gBlockTable.GetValue(pageIdx);
                    const uint64_t gOffset = static_cast<uint64_t>(blockTableId) * pageStride +
                                             static_cast<uint64_t>(pageOff) * strideKV + nSliceIdx * l1VSliceWidth;
                auto layoutBTile = layoutB.GetTileLayout(MakeCoord(segLen, nSliceLen));
                MatrixCoord l1BTileCoord{dstRow, 0};
                auto l1BTile = GetL1VTensor(stage, layoutBInL1.GetOffset(l1BTileCoord));
                copyGmToL1B(l1BTile, gB[gOffset], layoutBInL1, layoutBTile);
                dstRow += segLen;
                ++pageIdx;
                pageOff = 0U;
            }
        } else {
            const uint64_t gOffset = static_cast<uint64_t>(nIdx) * maxKVStackLen * strideKV +
                                     static_cast<uint64_t>(kChunkIdx) * l1KDynamic * strideKV +
                                     static_cast<uint64_t>(nSliceIdx) * l1VSliceWidth;
            auto layoutBTile = layoutB.GetTileLayout(MakeCoord(kChunkLen, nSliceLen));
            copyGmToL1B(GetL1VTensor(stage), gB[gOffset], layoutBInL1, layoutBTile);
        }
    }

    __aicore__ inline __attribute__((noinline)) void
    headDimSplitPV(AscendC::GlobalTensor<ElementA> gA, AscendC::GlobalTensor<ElementB> gB,
                   AscendC::GlobalTensor<ElementC> gC, AscendC::GlobalTensor<int32_t> gBlockTable, LayoutA layoutA,
                   LayoutB layoutB, LayoutC layoutC, GemmCoord actualOriShape, uint32_t nIdx, uint32_t blockSize,
                   uint32_t strideKV, Arch::CrossCoreFlag softmaxFlag)
    {
        const uint32_t rowNum = actualOriShape[COORD_DIM0];
        const uint32_t embed = actualOriShape[COORD_DIM1];
        const uint32_t stackSeqTile = actualOriShape[COORD_DIM2];
        const uint32_t mL1Loop = CeilDiv(rowNum, L1TileShape::M);
        const uint32_t kL1Loop = CeilDiv(stackSeqTile, l1KDynamic);
        const uint32_t nL1Loop = CeilDiv(embed, L0TileShape::N);

        Arch::CrossCoreWaitFlag(softmaxFlag);

        // D>256 has many inner L1 tiles. Shared QK/PV ping-pong desynchronizes
        // event 0/1 across those extra loops; keep the pre-pipeline local cadence.
        for (uint32_t nL1Idx = 0; nL1Idx < nL1Loop; ++nL1Idx) {
            const uint32_t nL1Actual = (nL1Idx < nL1Loop - 1U) ? L0TileShape::N : (embed - nL1Idx * L0TileShape::N);
            for (uint32_t mL1Idx = 0; mL1Idx < mL1Loop; ++mL1Idx) {
                const uint32_t mL1Actual =
                    (mL1Idx < mL1Loop - 1U) ? L1TileShape::M : (rowNum - mL1Idx * L1TileShape::M);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);

                for (uint32_t kL1Idx = 0; kL1Idx < kL1Loop; ++kL1Idx) {
                    const uint32_t kL1Actual =
                        (kL1Idx < kL1Loop - 1U) ? l1KDynamic : (stackSeqTile - kL1Idx * l1KDynamic);
                    const uint32_t vStage = kL1Idx % l1VStages;

                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1PPingPongFlag);
                    LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(mL1Actual, kL1Actual);
                    MatrixCoord gmATileCoord{mL1Idx * L1TileShape::M, kL1Idx * l1KDynamic};
                    auto gmTileA = gA[layoutA.GetOffset(gmATileCoord)];
                    auto layoutTileA = layoutA.GetTileLayout(MakeCoord(mL1Actual, kL1Actual));
                    copyGmToL1A(GetL1ATensor(l1PPingPongFlag), gmTileA, layoutAInL1, layoutTileA);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1PPingPongFlag);

                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(5U + vStage);
                    copyVHeadDimSliceToL1(gB, gBlockTable, layoutB, nIdx, blockSize, strideKV, kL1Idx, kL1Actual,
                                          nL1Idx, nL1Actual, vStage);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(5U + vStage);

                    const uint32_t kL0Loop = CeilDiv(kL1Actual, L0TileShape::K);
                    for (uint32_t kL0Idx = 0; kL0Idx < kL0Loop; ++kL0Idx) {
                        const uint32_t kL0Actual =
                            (kL0Idx < kL0Loop - 1U) ? L0TileShape::K : (kL1Actual - kL0Idx * L0TileShape::K);

                        LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL1Actual, kL0Actual);
                        MatrixCoord l1ATileCoord{0, kL0Idx * L0TileShape::K};
                        auto l1ATile = GetL1ATensor(l1PPingPongFlag, layoutAInL1.GetOffset(l1ATileCoord));
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        if (kL0Idx == 0U) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1PPingPongFlag);
                        }
                        copyL1ToL0A(GetL0ATensor(l0ABPingPongFlag), l1ATile, layoutAInL0, layoutAInL1);
                        if (kL0Idx == kL0Loop - 1U) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1PPingPongFlag);
                        }

                        LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0Actual, nL1Actual);
                        MatrixCoord l1BTileCoord{kL0Idx * L0TileShape::K, 0};
                        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kL1Actual, nL1Actual);
                        auto l1BTile = GetL1VTensor(vStage, layoutBInL1.GetOffset(l1BTileCoord));
                        if (kL0Idx == 0U) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(5U + vStage);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                        copyL1ToL0B(GetL0BTensor(l0ABPingPongFlag), l1BTile, layoutBInL0, layoutBInL1);
                        if (kL0Idx == kL0Loop - 1U) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(5U + vStage);
                        }

                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        const uint32_t mL0Align = RoundUp(mL1Actual, BLOCK_SIZE);
                        tileMmad(GetL0CTensor(l0CPingPongFlag), GetL0ATensor(l0ABPingPongFlag), GetL0BTensor(l0ABPingPongFlag),
                                 mL0Align, nL1Actual, kL0Actual, (kL1Idx == 0U && kL0Idx == 0U));
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                        l0ABPingPongFlag = 1U - l0ABPingPongFlag;
                    }
                    l1PPingPongFlag = 1U - l1PPingPongFlag;
                }

                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                MatrixCoord gmCTileCoord{mL1Idx * L0TileShape::M, L0TileShape::N * nL1Idx};
                LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(mL1Actual, nL1Actual));
                auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL1Actual, nL1Actual));
                copyL0CToGm(gC[layoutC.GetOffset(gmCTileCoord)], GetL0CTensor(l0CPingPongFlag), layoutCTile, layoutInL0C);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
                l0CPingPongFlag = 1U - l0CPingPongFlag;
            }
        }
    }

  protected:
    uint32_t l1ABaseByteOffset = 0;
    uint32_t l1ABufStrideBytes = 0;
    uint32_t l1BBaseByteOffset = 0;
    uint32_t l1VBufStrideBytes = 0;

    TileMmad tileMmad;
    CopyGmToL1A copyGmToL1A;
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToGm copyL0CToGm;

    BlockPingPongState* pingPongState = nullptr;
    uint32_t l1PPingPongFlag = 0;
    uint32_t l0CPingPongFlag = 0;
    uint32_t l0ABPingPongFlag = 0;

    uint32_t l1MDynamic = 0;
    uint32_t l1NDynamic = 0;
    uint32_t l1KDynamic = 0;

    uint32_t l1VStages = 1U;
    uint32_t l1VSegLen = 0U;
    uint32_t l1VSliceWidth = 0U;

    uint32_t blockStartOffset = 0;
    uint32_t maxKVStackLen = 0;
    uint64_t pageStride = 0;
};

} // namespace Catlass::Gemm::Block

#endif
