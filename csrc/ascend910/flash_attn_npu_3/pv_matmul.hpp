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

#include "../flash_attn_npu/fwd_resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "fa_block.h"
#include "kernel_common.hpp"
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
        return Arch::StatelessTensorBuffer910<Position, PoolBytes>{}.template GetBufferByByte<Element>(offset);
    }

    __aicore__ inline AscendC::LocalTensor<ElementA> GetL1ATensor(uint32_t bufId, uint32_t elemOffset = 0U) const
    {
        return MakeBufTensor<AscendC::TPosition::A1, ArchTag::L1_SIZE, ElementA>(
            l1ABaseByteOffset + l1ABufStrideBytes * bufId + elemOffset * sizeof(ElementA));
    }
    __aicore__ inline AscendC::LocalTensor<ElementB> GetL1BTensor(uint32_t bufId, uint32_t elemOffset = 0U) const
    {
        return MakeBufTensor<AscendC::TPosition::A1, ArchTag::L1_SIZE, ElementB>(
            l1BBaseByteOffset + l1BBufStrideBytes * bufId + elemOffset * sizeof(ElementB));
    }
    __aicore__ inline AscendC::LocalTensor<ElementB> GetNdCopyTensor(uint32_t elemOffset = 0U) const
    {
        return MakeBufTensor<AscendC::TPosition::A1, ArchTag::L1_SIZE, ElementB>(ndCopyBufByteOffset +
                                                                                 elemOffset * sizeof(ElementB));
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
        return MakeBufTensor<AscendC::TPosition::CO1, ArchTag::L0C_SIZE, ElementAccumulator>(L0C_PINGPONG_BUF_SIZE *
                                                                                             bufId);
    }

    template <class Resource>
    __aicore__ inline void init(Resource& resource, uint32_t nDyn, uint32_t kDyn, uint32_t KVStackLen = 512,
                                uint32_t l1BufAddrStart = 0, uint32_t vStages = 1U, uint32_t vSegLen = 0U,
                                uint32_t vSliceWidth = 0U, uint32_t ndCopyBufAddr = 0U)
    {
        (void)resource;
        maxKVStackLen = KVStackLen;
        const uint32_t vPitch = (vSegLen != 0U && vSliceWidth != 0U) ? vSegLen * vSliceWidth * sizeof(ElementB) : 0U;
        l1ABaseByteOffset = l1BufAddrStart;
        l1ABufStrideBytes = L1TileShape::M * kDyn * sizeof(ElementA);
        l1BBaseByteOffset = l1BufAddrStart + l1ABufStrideBytes * STAGES;
        l1BBufStrideBytes = vPitch;
        ndCopyBufByteOffset = ndCopyBufAddr;
        l1NDynamic = nDyn;
        l1KDynamic = kDyn;
        l1VStages = (vStages == 0U) ? 1U : vStages;
        l1VSegLen = (vSegLen == 0U) ? KVStackLen : vSegLen;
        l1VSliceWidth = vSliceWidth;
    }

    template <class Resource>
    __aicore__ inline void initCompactDecode(Resource& resource, uint32_t pRows, uint32_t stackLen, uint32_t pBufAddr,
                                             uint32_t vBufAddr)
    {
        (void)resource;
        (void)pRows;
        compactDecodePV = true;
        maxKVStackLen = stackLen;
        l1NDynamic = stackLen;
        l1KDynamic = L0TileShape::K * 2U;
        l1VStages = STAGES;
        l1VSegLen = l1KDynamic;
        l1VSliceWidth = L1TileShape::N;
        l1ABaseByteOffset = pBufAddr;
        l1ABufStrideBytes = 0U;
        l1BBaseByteOffset = vBufAddr;
        l1BBufStrideBytes = l1VSegLen * l1VSliceWidth * sizeof(ElementB);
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
        kOffset = nIdx * maxKVStackLen * strideKV;
    }

    __aicore__ inline void getKVOffset(AscendC::GlobalTensor<int32_t>& gBlockTable, uint64_t& kOffset,
                                       uint32_t blockStartOffset, uint32_t nowNIdx, uint32_t& strideKV,
                                       uint32_t& blockSize)
    {
        uint32_t blockTableId = gBlockTable.GetValue(nowNIdx);
        kOffset = static_cast<uint64_t>(blockTableId) * pageStride + static_cast<uint64_t>(blockStartOffset) * strideKV;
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
                                      bool doCopyback = false,
                                      AscendC::GlobalTensor<ElementB> gBCache = AscendC::GlobalTensor<ElementB>(),
                                      uint64_t cacheRowBase = 0,
                                      AscendC::GlobalTensor<int32_t> gCacheTable = AscendC::GlobalTensor<int32_t>(),
                                      uint32_t cachePageSize = 0, uint32_t cacheTableBase = 0, bool firstSegment = true)
    {
        (void)doCopyback;
        (void)gBCache;
        (void)cacheRowBase;
        (void)gCacheTable;
        (void)cachePageSize;
        (void)cacheTableBase;
        // Append-KV writeback state, consumed by the writeback below.
        appendDoCopyback = doCopyback;
        appendGBCache = gBCache;
        appendCacheRowBase = cacheRowBase;
        appendGCacheTable = gCacheTable;
        appendCachePageSize = cachePageSize;
        appendCacheTableBase = cacheTableBase;
        uint32_t rowNum = actualOriShape[COORD_DIM0];
        uint32_t embed = actualOriShape[COORD_DIM1];
        uint32_t stackSeqTile = actualOriShape[COORD_DIM2];
        if (embed > EMBED_SPLIT_SIZE * 2U) {
            headDimSplitPV(gA, gB, gC, gBlockTable, layoutA, layoutB, layoutC, actualOriShape, nIdx, nLoop, blockSize,
                           kvSeqlen, strideKV, blockStackNum, softmaxFlag, doCopyback, gBCache, cacheRowBase,
                           gCacheTable, cachePageSize, cacheTableBase, firstSegment);
            return;
        }
        GemmCoord actualShape{rowNum, embed, 0};
        uint64_t gBOffset = 0;

        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(stackSeqTile, embed);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        if constexpr (PAGED_CACHE_FLAG_) {
            if (appendCachePageSize != 0U) {
                // Newkv phase: contiguous source (not page-table addressed);
                // the writeback below is page-aware.
                getBlockShape(actualShape, stackSeqTile);
                getKVOffset(gBOffset, nIdx, strideKV);
                auto layoutBTile = layoutB.GetTileLayout(MakeCoord(actualShape.k(), actualShape.n()));
                copyGmToL1B(GetL1BTensor(0), gB[gBOffset], layoutBInL1, layoutBTile);
            } else {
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
                    auto l1BTile = GetL1BTensor(0, layoutBInL1.GetOffset(l1BTileCoord));
                    copyGmToL1B(l1BTile, gB[gBOffset], layoutBInL1, layoutBTile);
                    updateBlockOffset(nowLen, curBlockIdx, blockSize);
                }
            }
        } else {
            getBlockShape(actualShape, stackSeqTile);
            getKVOffset(gBOffset, nIdx, strideKV);
            auto layoutBTile = layoutB.GetTileLayout(MakeCoord(actualShape.k(), actualShape.n()));
            copyGmToL1B(GetL1BTensor(0), gB[gBOffset], layoutBInL1, layoutBTile);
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
                    pingPongState->l1PingPongFlag = 1 - pingPongState->l1PingPongFlag;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1PPingPongFlag);
                    MatrixCoord gmATileCoord{mL1Idx * L1TileShape::M, kL1Idx * l1KDynamic};
                    auto gmTileA = gA[layoutA.GetOffset(gmATileCoord)];
                    auto layoutTileA = layoutA.GetTileLayout(MakeCoord(mL1Actual, kL1Actual));
                    LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(mL1Actual, kL1Actual);
                    // Delay P-ready until the first GM -> L1 load to overlap scalar setup.
                    if (firstSegment && nL1Idx == 0U && mL1Idx == 0U && kL1Idx == 0U) {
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
                        pingPongState->l0ABPingPongFlag = 1 - pingPongState->l0ABPingPongFlag;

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
                        auto l1BTile = GetL1BTensor(0, layoutBInL1.GetOffset(l1BTileCoord));

                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                        copyL1ToL0B(GetL0BTensor(l0ABPingPongFlag), l1BTile, layoutBInL0, layoutBInL1);

                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        bool initMmad = (kL1Idx == 0U) && (kL0Idx == 0U);
                        uint32_t mL0Align = (mL1Actual + BLOCK_SIZE - 1U) / BLOCK_SIZE * BLOCK_SIZE;
                        tileMmad(GetL0CTensor(l0CPingPongFlag), GetL0ATensor(l0ABPingPongFlag),
                                 GetL0BTensor(l0ABPingPongFlag), mL0Align, nL1Actual, kL0Actual, initMmad);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                MatrixCoord gmCTileCoord{mL1Idx * L0TileShape::M, L0TileShape::N * nL1Idx};
                LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(mL1Actual, nL1Actual));
                auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL1Actual, nL1Actual));
                copyL0CToGm(gC[layoutC.GetOffset(gmCTileCoord)], GetL0CTensor(l0CPingPongFlag), layoutCTile,
                            layoutInL0C);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
            }
        }
        if (appendDoCopyback) {
            // Write the staged new-V block back to the cache at row appendCacheRowBase
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyParams ndLoadParams(stackSeqTile, embed / BLOCK_SIZE,
                                                 strideKV / BLOCK_SIZE - embed / BLOCK_SIZE, 0);
            AscendC::DataCopy(GetL1BTensor(0), gB[gBOffset], ndLoadParams);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (appendCachePageSize == 0U) {
                AscendC::DataCopyParams ndStoreParams(stackSeqTile, embed / BLOCK_SIZE, 0,
                                                      strideKV / BLOCK_SIZE - embed / BLOCK_SIZE);
                AscendC::DataCopy(appendGBCache[appendCacheRowBase * strideKV], GetL1BTensor(0), ndStoreParams);
            } else {
                uint32_t segSrc = 0;
                while (segSrc < stackSeqTile) {
                    const uint32_t segRow = static_cast<uint32_t>(appendCacheRowBase) + segSrc;
                    const uint32_t pageIdx = appendCacheTableBase + segRow / appendCachePageSize;
                    const uint32_t pageOff = segRow % appendCachePageSize;
                    const uint32_t segLen = AscendC::Std::min(stackSeqTile - segSrc, appendCachePageSize - pageOff);
                    const uint32_t pageId = static_cast<uint32_t>(appendGCacheTable.GetValue(pageIdx));
                    AscendC::DataCopyParams ndStoreParams(segLen, embed / BLOCK_SIZE, 0,
                                                          strideKV / BLOCK_SIZE - embed / BLOCK_SIZE);
                    AscendC::DataCopy(appendGBCache[static_cast<uint64_t>(pageId) * pageStride +
                                                    static_cast<uint64_t>(pageOff) * strideKV],
                                      GetL1BTensor(0, segSrc * embed), ndStoreParams);
                    segSrc += segLen;
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
    }

    // D=512 SplitFuse PV: V is streamed as 128-column head-dim slices.
    // Each V slice stage holds 256 tokens; the L0 path consumes it as two
    // 128-token K sub-blocks, keeping every MMAD within L0B/L0C limits.
    __aicore__ inline void copyVHeadDimSliceToL1(AscendC::GlobalTensor<ElementB> gB,
                                                 AscendC::GlobalTensor<int32_t> gBlockTable, LayoutB layoutB,
                                                 uint32_t nIdx, uint32_t blockSize, uint32_t strideKV,
                                                 uint32_t kChunkIdx, uint32_t kChunkLen, uint32_t nSliceIdx,
                                                 uint32_t nSliceLen, uint32_t stage)
    {
        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kChunkLen, nSliceLen);
        if constexpr (PAGED_CACHE_FLAG_) {
            if (appendCachePageSize == 0U) {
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
                    auto l1BTile = GetL1BTensor(stage, layoutBInL1.GetOffset(l1BTileCoord));
                    copyGmToL1B(l1BTile, gB[gOffset], layoutBInL1, layoutBTile);
                    dstRow += segLen;
                    ++pageIdx;
                    pageOff = 0U;
                }
                return;
            }
        }
        const uint32_t gOffset =
            nIdx * maxKVStackLen * strideKV + kChunkIdx * l1KDynamic * strideKV + nSliceIdx * l1VSliceWidth;
        auto layoutBTile = layoutB.GetTileLayout(MakeCoord(kChunkLen, nSliceLen));
        copyGmToL1B(GetL1BTensor(stage), gB[gOffset], layoutBInL1, layoutBTile);
    }

    __aicore__ inline void writebackVHeadDimSlice(AscendC::GlobalTensor<ElementB> gB, uint32_t nIdx, uint32_t kChunkIdx,
                                                  uint32_t kChunkLen, uint32_t nSliceIdx, uint32_t nSliceLen,
                                                  uint32_t strideKV)
    {
        if (!appendDoCopyback) {
            return;
        }
        const uint64_t srcRow = static_cast<uint64_t>(nIdx) * maxKVStackLen + kChunkIdx * l1KDynamic;
        const uint32_t srcCol = nSliceIdx * l1VSliceWidth;
        AscendC::DataCopyParams ndLoadParams(kChunkLen, nSliceLen / BLOCK_SIZE,
                                             strideKV / BLOCK_SIZE - nSliceLen / BLOCK_SIZE, 0);
        AscendC::DataCopy(GetNdCopyTensor(), gB[srcRow * strideKV + srcCol], ndLoadParams);
        AscendC::PipeBarrier<PIPE_ALL>();

        const uint64_t cacheRow = appendCacheRowBase + kChunkIdx * l1KDynamic;
        if (appendCachePageSize == 0U) {
            AscendC::DataCopyParams ndStoreParams(kChunkLen, nSliceLen / BLOCK_SIZE, 0,
                                                  strideKV / BLOCK_SIZE - nSliceLen / BLOCK_SIZE);
            AscendC::DataCopy(appendGBCache[cacheRow * strideKV + srcCol], GetNdCopyTensor(), ndStoreParams);
        } else {
            uint32_t segSrc = 0U;
            while (segSrc < kChunkLen) {
                const uint64_t segRow = cacheRow + segSrc;
                const uint32_t pageIdx = appendCacheTableBase + segRow / appendCachePageSize;
                const uint32_t pageOff = segRow % appendCachePageSize;
                const uint32_t segLen = AscendC::Std::min(kChunkLen - segSrc, appendCachePageSize - pageOff);
                const uint32_t pageId = static_cast<uint32_t>(appendGCacheTable.GetValue(pageIdx));
                AscendC::DataCopyParams ndStoreParams(segLen, nSliceLen / BLOCK_SIZE, 0,
                                                      strideKV / BLOCK_SIZE - nSliceLen / BLOCK_SIZE);
                AscendC::DataCopy(appendGBCache[static_cast<uint64_t>(pageId) * pageStride +
                                                static_cast<uint64_t>(pageOff) * strideKV + srcCol],
                                  GetNdCopyTensor(segSrc * nSliceLen), ndStoreParams);
                segSrc += segLen;
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline __attribute__((noinline)) void
    headDimSplitPV(AscendC::GlobalTensor<ElementA> gA, AscendC::GlobalTensor<ElementB> gB,
                   AscendC::GlobalTensor<ElementC> gC, AscendC::GlobalTensor<int32_t> gBlockTable, LayoutA layoutA,
                   LayoutB layoutB, LayoutC layoutC, GemmCoord actualOriShape, uint32_t& nIdx, uint32_t& nLoop,
                   uint32_t& blockSize, uint32_t kvSeqlen, uint32_t strideKV, uint32_t blockStackNum,
                   Arch::CrossCoreFlag softmaxFlag, bool doCopyback, AscendC::GlobalTensor<ElementB> gBCache,
                   uint64_t cacheRowBase, AscendC::GlobalTensor<int32_t> gCacheTable, uint32_t cachePageSize,
                   uint32_t cacheTableBase, bool firstSegment = true)
    {
        (void)nLoop;
        (void)kvSeqlen;
        (void)blockStackNum;

        const uint32_t rowNum = actualOriShape[COORD_DIM0];
        const uint32_t embed = actualOriShape[COORD_DIM1];
        const uint32_t stackSeqTile = actualOriShape[COORD_DIM2];
        const uint32_t mL1Loop = CeilDiv(rowNum, L1TileShape::M);
        const uint32_t kL1Loop = CeilDiv(stackSeqTile, l1KDynamic);
        const uint32_t nL1Loop = CeilDiv(embed, L0TileShape::N);

        if (compactDecodePV) {
            // Compact decode: P stays resident in its own L1 buffer while the
            // output head-dim slices reuse it. V keeps the normal two-stage,
            // 128-column slice stream so the KV stack length stays 512.
            Arch::CrossCoreWaitFlag(softmaxFlag);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(4U);
            const LayoutAInL1 layoutPInL1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, stackSeqTile);
            auto layoutPTile = layoutA.GetTileLayout(MakeCoord(rowNum, stackSeqTile));
            copyGmToL1A(GetL1ATensor(0), gA, layoutPInL1, layoutPTile);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(4U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(4U);

            for (uint32_t nL1Idx = 0; nL1Idx < nL1Loop; ++nL1Idx) {
                const uint32_t nL1Actual = (nL1Idx < nL1Loop - 1U) ? L0TileShape::N : (embed - nL1Idx * L0TileShape::N);
                for (uint32_t mL1Idx = 0; mL1Idx < mL1Loop; ++mL1Idx) {
                    const uint32_t mL1Actual =
                        (mL1Idx < mL1Loop - 1U) ? L1TileShape::M : (rowNum - mL1Idx * L1TileShape::M);
                    l0CPingPongFlag = pingPongState->l0CPingPongFlag;
                    pingPongState->l0CPingPongFlag = 1U - pingPongState->l0CPingPongFlag;
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);

                    for (uint32_t kL1Idx = 0; kL1Idx < kL1Loop; ++kL1Idx) {
                        const uint32_t kL1Actual =
                            (kL1Idx < kL1Loop - 1U) ? l1KDynamic : (stackSeqTile - kL1Idx * l1KDynamic);
                        const uint32_t vStage = kL1Idx % l1VStages;
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(5U + vStage);
                        copyVHeadDimSliceToL1(gB, gBlockTable, layoutB, nIdx, blockSize, strideKV, kL1Idx, kL1Actual,
                                              nL1Idx, nL1Actual, vStage);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(5U + vStage);

                        const uint32_t kL0Loop = CeilDiv(kL1Actual, L0TileShape::K);
                        for (uint32_t kL0Idx = 0; kL0Idx < kL0Loop; ++kL0Idx) {
                            const uint32_t kL0Actual =
                                (kL0Idx < kL0Loop - 1U) ? L0TileShape::K : (kL1Actual - kL0Idx * L0TileShape::K);
                            l0ABPingPongFlag = pingPongState->l0ABPingPongFlag;
                            pingPongState->l0ABPingPongFlag = 1U - pingPongState->l0ABPingPongFlag;

                            LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL1Actual, kL0Actual);
                            MatrixCoord l1ATileCoord{0, kL1Idx * l1KDynamic + kL0Idx * L0TileShape::K};
                            auto l1ATile = GetL1ATensor(0, layoutPInL1.GetOffset(l1ATileCoord));
                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                            copyL1ToL0A(GetL0ATensor(l0ABPingPongFlag), l1ATile, layoutAInL0, layoutPInL1);

                            LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kL1Actual, nL1Actual);
                            LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0Actual, nL1Actual);
                            MatrixCoord l1BTileCoord{kL0Idx * L0TileShape::K, 0};
                            auto l1BTile = GetL1BTensor(vStage, layoutBInL1.GetOffset(l1BTileCoord));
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
                            const bool initMmad = (kL1Idx == 0U) && (kL0Idx == 0U);
                            const uint32_t mL0Align = (mL1Actual + BLOCK_SIZE - 1U) / BLOCK_SIZE * BLOCK_SIZE;
                            tileMmad(GetL0CTensor(l0CPingPongFlag), GetL0ATensor(l0ABPingPongFlag),
                                     GetL0BTensor(l0ABPingPongFlag), mL0Align, nL1Actual, kL0Actual, initMmad);
                            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                        }
                    }

                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                    MatrixCoord gmCTileCoord{mL1Idx * L0TileShape::M, nL1Idx * L0TileShape::N};
                    LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(mL1Actual, nL1Actual));
                    auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL1Actual, nL1Actual));
                    copyL0CToGm(gC[layoutC.GetOffset(gmCTileCoord)], GetL0CTensor(l0CPingPongFlag), layoutCTile,
                                layoutInL0C);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(4U);
            return;
        }

        if (firstSegment) {
            Arch::CrossCoreWaitFlag(softmaxFlag);
        }

        // Mirror the <=256 PV schedule: the head-dim output slice is the outer
        // loop, and every P tile / L0 slot comes from the shared pingPongState
        // exactly once per tile. Only V is sliced: it gets its own dedicated
        // two-slot pool (event ids 2/3) because a full-width 512-column V tile
        // cannot fit in L1.
        for (uint32_t nL1Idx = 0; nL1Idx < nL1Loop; ++nL1Idx) {
            const uint32_t nL1Actual = (nL1Idx < nL1Loop - 1U) ? L0TileShape::N : (embed - nL1Idx * L0TileShape::N);
            for (uint32_t mL1Idx = 0; mL1Idx < mL1Loop; ++mL1Idx) {
                const uint32_t mL1Actual =
                    (mL1Idx < mL1Loop - 1U) ? L1TileShape::M : (rowNum - mL1Idx * L1TileShape::M);
                l0CPingPongFlag = pingPongState->l0CPingPongFlag;
                pingPongState->l0CPingPongFlag = 1U - pingPongState->l0CPingPongFlag;
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);

                for (uint32_t kL1Idx = 0; kL1Idx < kL1Loop; ++kL1Idx) {
                    const uint32_t kL1Actual =
                        (kL1Idx < kL1Loop - 1U) ? l1KDynamic : (stackSeqTile - kL1Idx * l1KDynamic);
                    const uint32_t vStage = kL1Idx % STAGES;

                    l1PPingPongFlag = pingPongState->l1PingPongFlag;
                    pingPongState->l1PingPongFlag = 1U - pingPongState->l1PingPongFlag;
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
                        l0ABPingPongFlag = pingPongState->l0ABPingPongFlag;
                        pingPongState->l0ABPingPongFlag = 1U - pingPongState->l0ABPingPongFlag;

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

                        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kL1Actual, nL1Actual);
                        LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0Actual, nL1Actual);
                        MatrixCoord l1BTileCoord{kL0Idx * L0TileShape::K, 0};
                        auto l1BTile = GetL1BTensor(vStage, layoutBInL1.GetOffset(l1BTileCoord));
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
                        tileMmad(GetL0CTensor(l0CPingPongFlag), GetL0ATensor(l0ABPingPongFlag),
                                 GetL0BTensor(l0ABPingPongFlag), mL0Align, nL1Actual, kL0Actual,
                                 (kL1Idx == 0U && kL0Idx == 0U));
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                    }
                    if (appendDoCopyback && mL1Idx == 0U) {
                        writebackVHeadDimSlice(gB, nIdx, kL1Idx, kL1Actual, nL1Idx, nL1Actual, strideKV);
                    }
                }

                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                MatrixCoord gmCTileCoord{mL1Idx * L1TileShape::M, nL1Idx * L0TileShape::N};
                LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(mL1Actual, nL1Actual));
                auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL1Actual, nL1Actual));
                copyL0CToGm(gC[layoutC.GetOffset(gmCTileCoord)], GetL0CTensor(l0CPingPongFlag), layoutCTile,
                            layoutInL0C);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
            }
        }
    }

  protected:
    uint32_t l1ABaseByteOffset = 0;
    uint32_t l1ABufStrideBytes = 0;
    uint32_t l1BBaseByteOffset = 0;
    uint32_t l1BBufStrideBytes = 0;
    uint32_t ndCopyBufByteOffset = 0;

    TileMmad tileMmad;
    CopyGmToL1A copyGmToL1A;
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToGm copyL0CToGm;

    BlockPingPongState* pingPongState = nullptr;
    uint32_t l1PPingPongFlag = 0;
    uint32_t l0ABPingPongFlag = 0;
    uint32_t l0CPingPongFlag = 0;

    uint32_t l1MDynamic = 0;
    uint32_t l1NDynamic = 0;
    uint32_t l1KDynamic = 0;
    uint32_t l1VStages = 1U;
    uint32_t l1VSegLen = 0U;
    uint32_t l1VSliceWidth = 0U;
    bool compactDecodePV = false;

    bool appendDoCopyback = false;
    AscendC::GlobalTensor<ElementB> appendGBCache;
    uint64_t appendCacheRowBase = 0;
    AscendC::GlobalTensor<int32_t> appendGCacheTable;
    uint32_t appendCachePageSize = 0;
    uint32_t appendCacheTableBase = 0;

    uint32_t blockStartOffset = 0;
    uint32_t maxKVStackLen = 0;
    uint64_t pageStride = 0;
};

} // namespace Catlass::Gemm::Block

#endif
