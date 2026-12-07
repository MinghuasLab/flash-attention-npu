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

#ifndef CATLASS_GEMM_BLOCK_MMAD_QK_HPP_T
#define CATLASS_GEMM_BLOCK_MMAD_QK_HPP_T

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
#include "copy_l1_to_l0.hpp"

namespace Catlass::Gemm::Block {

template <bool PAGED_CACHE_FLAG_, bool ENABLE_UNIT_FLAG_, bool ND2NZ_SPLIT_HEADS_, class L1TileShape_,
          class L0TileShape_, class AType_, class BType_, class CType_, class BiasType_, class TileCopy_,
          class TileMmad_>
struct BlockMmad<MmadAtlasA2FAIQKT<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_, ND2NZ_SPLIT_HEADS_>, L1TileShape_,
                 L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_, TileMmad_> {
  public:
    // Type Aliases
    using DispatchPolicy = MmadAtlasA2FAIQKT<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_, ND2NZ_SPLIT_HEADS_>;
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
    static constexpr uint32_t COORD_DIM0 = 0;
    static constexpr uint32_t COORD_DIM1 = 1;
    static constexpr uint32_t COORD_DIM2 = 2;
    static constexpr uint32_t ND2NZ_SRC_D_LIMIT = 65535U;
    static constexpr bool SPLIT_Q_HEADS = DispatchPolicy::ND2NZ_SPLIT_HEADS;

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

    // MLA absorbed decode: QK head dim is [latent | rope]. gA/gB and the
    // K source hold the latent, rope is separate; one 576-wide QK spans both.
    __aicore__ inline void SetMlaRopeQ(AscendC::GlobalTensor<ElementA> g, uint32_t headStride, uint32_t tokenStride)
    {
        mlaRopeQ = g;
        mlaRopeQHeadStride = headStride;
        mlaRopeQStride = tokenStride;
    }

    __aicore__ inline void SetMlaRopeK(AscendC::GlobalTensor<ElementB> g, uint32_t tokenStride, uint64_t pageStrideIn)
    {
        mlaAbsorbed = true;
        mlaRopeK = g;
        mlaRopeKStride = tokenStride;
        mlaRopeKPageStride = pageStrideIn;
    }

    __aicore__ inline void SetMlaLatentDim(uint32_t dim)
    {
        mlaLatentDim = dim;
    }

    template <AscendC::TPosition Position, uint32_t PoolBytes, class Element>
    __aicore__ static inline AscendC::LocalTensor<Element> MakeBufTensor(const uint32_t offset)
    {
        return Arch::StatelessTensorBuffer910<Position, PoolBytes>{}.template GetBufferByByte<Element>(offset);
    }

    __aicore__ inline AscendC::LocalTensor<ElementA> GetL1ATensor(uint32_t elemOffset = 0U) const
    {
        return MakeBufTensor<AscendC::TPosition::A1, ArchTag::L1_SIZE, ElementA>(l1ABaseByteOffset +
                                                                                 elemOffset * sizeof(ElementA));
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
    __aicore__ inline void init(Resource& resource, uint32_t nDyn, uint32_t kDyn, uint32_t qRows, uint32_t qDyn,
                                uint32_t KVStackLen = 512, uint32_t l1BufAddrStart = 0, uint32_t ndCopyBufAddr = 0)
    {
        (void)resource;
        maxKVStackLen = KVStackLen;
        l1ABaseByteOffset = l1BufAddrStart;
        l1BBaseByteOffset = l1BufAddrStart + qRows * qDyn * sizeof(ElementA);
        l1BBufStrideBytes = nDyn * kDyn * sizeof(ElementB);
        ndCopyBufByteOffset = ndCopyBufAddr;
        l1QDynamic = qDyn;
        l1NDynamic = nDyn;
        l1KDynamic = kDyn;
    }

    // qHeadStride / qTokenStride are the GM Q element strides: adjacent heads are
    // qHeadStride elements apart, adjacent tokens qTokenStride apart. BSND/TND:
    // (embed, qHeads*embed); BNSD: (maxQSeqlen*embed, embed). qHeadStride is the
    // Nd2Nz source row pitch (the ND-matrix rows are Q heads).
    // Stage one Q head-dim segment into columns [segStart, segStart +
    // segWidth) of the L1 zN block; keeps the parent stride for C0 landing.
    __aicore__ inline void loadQSegmentToL1(AscendC::GlobalTensor<ElementA> gSrc, uint32_t segStart, uint32_t segWidth,
                                            uint32_t srcHeadStride, uint32_t srcTokenStride, uint32_t rowNum,
                                            uint32_t rowNumRound, uint32_t singleGroupHeads,
                                            LayoutAInL1 const& layoutAInL1)
    {
        LayoutAInL1 layoutSeg = layoutAInL1.GetTileLayout(MakeCoord(rowNum, segWidth));
        MatrixCoord dstCoord{0, segStart};
        auto dst = GetL1ATensor(layoutAInL1.GetOffset(dstCoord));
        uint32_t tokenNumPerGroup = rowNum / singleGroupHeads;
        if (singleGroupHeads == 1U) {
            LayoutA denseSrc(rowNum, segWidth, srcTokenStride);
            copyGmToL1A(dst, gSrc, layoutSeg, denseSrc);
        } else if constexpr (SPLIT_Q_HEADS) {
            if (srcHeadStride <= ND2NZ_SRC_D_LIMIT && srcTokenStride <= ND2NZ_SRC_D_LIMIT) {
                LayoutA headSrc(singleGroupHeads, segWidth, srcHeadStride);
                copyGmToL1A(dst, gSrc, layoutSeg, headSrc, tokenNumPerGroup, srcTokenStride, tokenNumPerGroup,
                            BLOCK_SIZE, rowNumRound);
            } else {
                // The head pitch (BNSD: maxQSeqlen * embed) exceeds Nd2NzParams::srcDValue (uint16_t)
                LayoutA denseSrc(tokenNumPerGroup, segWidth, srcTokenStride);
                for (uint32_t h = 0; h < singleGroupHeads; ++h) {
                    auto dstH = dst[static_cast<uint32_t>(
                        layoutAInL1.GetOffset(MakeCoord(static_cast<uint32_t>(h * tokenNumPerGroup), 0U)))];
                    copyGmToL1A(dstH, gSrc[static_cast<uint64_t>(h) * srcHeadStride], layoutSeg, denseSrc);
                }
            }
        } else {
            LayoutA headSrc(singleGroupHeads, segWidth, srcHeadStride);
            copyGmToL1A(dst, gSrc, layoutSeg, headSrc, tokenNumPerGroup, srcTokenStride, tokenNumPerGroup, BLOCK_SIZE,
                        rowNumRound);
        }
    }

    // A fused task may pack more heads than one group holds, so its Q block is
    // staged into L1 as several segments (qL1Offset apart). firstSegment owns
    // the MTE1->MTE2 handshake that frees the previous task's Q slot; only the
    // last segment signals MTE2->MTE1 for the QK loop.
    template <bool WAIT_FOR_Q = true>
    __aicore__ inline void loadQGM(AscendC::GlobalTensor<ElementA> gA, LayoutA layoutA, uint32_t rowNum,
                                   uint32_t& singleGroupHeads, uint32_t qHeadStride, uint32_t qTokenStride,
                                   uint32_t qL1Offset = 0, bool firstSegment = true, bool lastSegment = true)
    {
        uint32_t embed = layoutA.shape(1);
        uint32_t rowNumRound = RoundUp(rowNum, L1AAlignHelper::M_ALIGNED);
        uint32_t tokenNumPerGroup = rowNum / singleGroupHeads;
        LayoutA layoutSingleANd(singleGroupHeads, embed, qHeadStride);
        LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, embed);
        if (firstSegment) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        }
        auto l1Q = GetL1ATensor(qL1Offset);
        if (mlaAbsorbed) {
            // Absorbed decode: gA is the latent (nope) query, mlaRopeQ the
            // rope query; both fill one 576-wide block, latent first.
            loadQSegmentToL1(gA, 0U, mlaLatentDim, qHeadStride, qTokenStride, rowNum, rowNumRound, singleGroupHeads,
                             layoutAInL1);
            loadQSegmentToL1(mlaRopeQ, mlaLatentDim, embed - mlaLatentDim, mlaRopeQHeadStride, mlaRopeQStride, rowNum,
                             rowNumRound, singleGroupHeads, layoutAInL1);
        } else if (singleGroupHeads == 1U) {
            LayoutA denseSrc(rowNum, embed, qTokenStride);
            copyGmToL1A(l1Q, gA, layoutAInL1, denseSrc);
        } else if constexpr (SPLIT_Q_HEADS) {
            if (qHeadStride <= ND2NZ_SRC_D_LIMIT && qTokenStride <= ND2NZ_SRC_D_LIMIT) {
                copyGmToL1A(l1Q, gA, layoutAInL1, layoutSingleANd, tokenNumPerGroup, qTokenStride, tokenNumPerGroup,
                            BLOCK_SIZE, rowNumRound);
            } else {
                // Same per-head copy as loadQSegmentToL1, over the whole embed width.
                LayoutA denseSrc(tokenNumPerGroup, embed, qTokenStride);
                for (uint32_t h = 0; h < singleGroupHeads; ++h) {
                    auto dstH = l1Q[static_cast<uint32_t>(
                        layoutAInL1.GetOffset(MakeCoord(static_cast<uint32_t>(h * tokenNumPerGroup), 0U)))];
                    copyGmToL1A(dstH, gA[static_cast<uint64_t>(h) * qHeadStride], layoutAInL1, denseSrc);
                }
            }
        } else {
            copyGmToL1A(l1Q, gA, layoutAInL1, layoutSingleANd, tokenNumPerGroup, qTokenStride, tokenNumPerGroup,
                        BLOCK_SIZE, rowNumRound);
        }
        if (lastSegment) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
            if constexpr (WAIT_FOR_Q) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
            }
        }
    }

    __aicore__ inline void setBlockParam(uint32_t stackSeqTile, uint32_t& blockStart, uint32_t& blockEnd,
                                         uint32_t& curBlockTotalNum, uint32_t blockSize)
    {
        if (stackSeqTile >= blockStart && blockSize != 0) {
            blockEnd =
                ((stackSeqTile - blockStart) % blockSize == 0) ? blockSize : (stackSeqTile - blockStart) % blockSize;
            curBlockTotalNum = (((stackSeqTile - blockStart) + blockSize - 1) / blockSize) + 1;
        } else {
            curBlockTotalNum = 1;
            blockStart = stackSeqTile;
            blockEnd = stackSeqTile + blockStartOffset;
        }
    }

    __aicore__ inline void getBlockShape(GemmCoord& actualShape, uint32_t nL1Idx, uint32_t nL1Loop,
                                         uint32_t stackSeqTile)
    {
        uint32_t nSplitSize = l1NDynamic;
        if (nL1Idx == nL1Loop - 1U) {
            nSplitSize = stackSeqTile - nL1Idx * l1NDynamic;
        }
        actualShape[COORD_DIM1] = nSplitSize;
    }

    __aicore__ inline void getBlockShape(GemmCoord& actualShape, uint32_t& blockStartOffset, uint32_t& l1NResDynamic,
                                         uint32_t& kvL1Len, uint32_t& nowLen, uint32_t& blockSize)
    {
        nowLen = (blockSize - blockStartOffset < l1NResDynamic - kvL1Len) ? blockSize - blockStartOffset
                                                                          : l1NResDynamic - kvL1Len;
        actualShape[COORD_DIM1] = nowLen;
    }

    __aicore__ inline void getKVOffset(uint64_t& kOffset, uint32_t nIdx, uint32_t nowNIdx, uint32_t strideKV)
    {
        kOffset = nIdx * maxKVStackLen * strideKV + nowNIdx * l1NDynamic * strideKV;
    }

    __aicore__ inline void getKVOffset(AscendC::GlobalTensor<int32_t>& gBlockTable, uint64_t& kOffset, uint32_t nowNIdx,
                                       uint32_t startOffset, uint32_t strideKV, uint32_t blockSize)
    {
        uint32_t blockTableId = gBlockTable.GetValue(nowNIdx);
        kOffset = static_cast<uint64_t>(blockTableId) * pageStride + static_cast<uint64_t>(startOffset) * strideKV;
    }

    __aicore__ inline void resetBlockStart(uint32_t kvStart, uint32_t pagedBlockSize)
    {
        blockStartOffset = kvStart * maxKVStackLen % pagedBlockSize;
    }

    __aicore__ inline void updateBlockOffset(uint32_t nowLen, uint32_t& curBlockIdx, uint32_t blockSize)
    {
        if (blockStartOffset + nowLen == blockSize) {
            blockStartOffset = 0;
            curBlockIdx++;
        } else {
            blockStartOffset += nowLen;
        }
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementA> gA, AscendC::GlobalTensor<ElementB> gB,
                                      AscendC::GlobalTensor<ElementC> gC, AscendC::GlobalTensor<int32_t> gBlockTable,
                                      LayoutA layoutA, LayoutB layoutB, LayoutC layoutC, GemmCoord actualOriShape,
                                      uint32_t nIdx, uint32_t nLoop, uint32_t blockSize, uint32_t strideKV,
                                      bool doCopyback = false,
                                      AscendC::GlobalTensor<ElementB> gBCache = AscendC::GlobalTensor<ElementB>(),
                                      uint64_t cacheRowBase = 0,
                                      AscendC::GlobalTensor<int32_t> gCacheTable = AscendC::GlobalTensor<int32_t>(),
                                      uint32_t cachePageSize = 0, uint32_t cacheTableBase = 0, uint32_t qL1Offset = 0)
    {
        (void)doCopyback;
        (void)gBCache;
        (void)cacheRowBase;
        (void)gCacheTable;
        (void)cachePageSize;
        (void)cacheTableBase;
        // Append-KV writeback state, consumed by writebackK below.
        appendDoCopyback = doCopyback;
        appendGBCache = gBCache;
        appendCacheRowBase = cacheRowBase;
        appendGCacheTable = gCacheTable;
        appendCachePageSize = cachePageSize;
        appendCacheTableBase = cacheTableBase;
        uint32_t rowNum = actualOriShape[COORD_DIM0];
        uint32_t stackSeqTile = actualOriShape[COORD_DIM1];
        uint32_t embed = actualOriShape[COORD_DIM2];
        if (embed > EMBED_SPLIT_SIZE * 2U) {
            headDimSplitQK(gA, gB, gC, gBlockTable, layoutA, layoutB, layoutC, actualOriShape, nIdx, nLoop, blockSize,
                           strideKV, doCopyback, gBCache, cacheRowBase, gCacheTable, cachePageSize, cacheTableBase,
                           qL1Offset);
            return;
        }

        GemmCoord actualShape{rowNum, 0, embed};
        uint64_t gBOffset = 0;

        LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, embed);

        uint32_t tileNNumPerBaseBlock = blockSize / l1NDynamic;
        uint32_t nL1Loop = CeilDiv(stackSeqTile, l1NDynamic);
        uint32_t curBlockIdx = 0;
        uint32_t blockStart = 0;
        uint32_t blockEnd = 0;
        uint32_t curBlockTotalNum = 0;
        if constexpr (PAGED_CACHE_FLAG_) {
            blockStart = blockSize - blockStartOffset;
            setBlockParam(stackSeqTile, blockStart, blockEnd, curBlockTotalNum, blockSize);
        }
        for (uint32_t nL1Idx = 0; nL1Idx < nL1Loop; ++nL1Idx) {
            uint32_t mActual = actualShape.m();
            uint32_t kActual = actualShape.k();
            uint32_t nActual = actualShape.n();
            LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kActual, nActual);
            l1KPingPongFlag = pingPongState->l1PingPongFlag;
            pingPongState->l1PingPongFlag = 1U - pingPongState->l1PingPongFlag;
            if constexpr (PAGED_CACHE_FLAG_) {
                if (cachePageSize != 0U) {
                    // writeback is page-aware.
                    getBlockShape(actualShape, nL1Idx, nL1Loop, stackSeqTile);
                    getKVOffset(gBOffset, nIdx, nL1Idx, strideKV);
                    mActual = actualShape.m();
                    kActual = actualShape.k();
                    nActual = actualShape.n();
                    layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kActual, nActual);
                    auto layoutBTile = layoutB.GetTileLayout(MakeCoord(kActual, nActual));
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KPingPongFlag);
                    copyGmToL1B(GetL1BTensor(l1KPingPongFlag), gB[gBOffset], layoutBInL1, layoutBTile);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KPingPongFlag);
                    writebackK(gB, gBOffset, nL1Idx, nActual, kActual, strideKV);
                } else {
                    uint32_t l1NResDynamic =
                        (nL1Idx < (nL1Loop - 1)) ? l1NDynamic : (stackSeqTile - nL1Idx * l1NDynamic);
                    layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(embed, l1NResDynamic);
                    uint32_t kvL1Len = 0;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KPingPongFlag);
                    while (kvL1Len < l1NResDynamic) {
                        uint32_t nowLen = 0;
                        uint32_t curBlockSize = (curBlockIdx < (curBlockTotalNum - 1)) ? blockSize : blockEnd;
                        uint32_t nowNIdx = nIdx * maxKVStackLen / blockSize + curBlockIdx;
                        getBlockShape(actualShape, blockStartOffset, l1NResDynamic, kvL1Len, nowLen, curBlockSize);
                        getKVOffset(gBlockTable, gBOffset, nowNIdx, blockStartOffset, strideKV, blockSize);
                        auto layoutBTile = layoutB.GetTileLayout(MakeCoord(embed, nowLen));
                        MatrixCoord l1BTileCoord{0, kvL1Len};
                        auto l1BTile = GetL1BTensor(l1KPingPongFlag, layoutBInL1.GetOffset(l1BTileCoord));
                        copyGmToL1B(l1BTile, gB[gBOffset], layoutBInL1, layoutBTile);
                        kvL1Len += nowLen;
                        updateBlockOffset(nowLen, curBlockIdx, blockSize);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KPingPongFlag);
                    mActual = actualShape.m();
                    kActual = actualShape.k();
                    nActual = l1NResDynamic;
                }
            } else {
                getBlockShape(actualShape, nL1Idx, nL1Loop, stackSeqTile);
                getKVOffset(gBOffset, nIdx, nL1Idx, strideKV);
                mActual = actualShape.m();
                kActual = actualShape.k();
                nActual = actualShape.n();
                layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kActual, nActual);

                auto layoutBTile = layoutB.GetTileLayout(MakeCoord(kActual, nActual));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KPingPongFlag);
                copyGmToL1B(GetL1BTensor(l1KPingPongFlag), gB[gBOffset], layoutBInL1, layoutBTile);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KPingPongFlag);
                writebackK(gB, gBOffset, nL1Idx, nActual, kActual, strideKV);
            }
            uint32_t mL0Loop = CeilDiv(mActual, L0TileShape::M);
            uint32_t kL0Loop = CeilDiv(kActual, L0TileShape::K);
            for (uint32_t mL0Idx = 0; mL0Idx < mL0Loop; mL0Idx++) {
                uint32_t mL0Actual = (mL0Idx < mL0Loop - 1U) ? L0TileShape::M : (mActual - mL0Idx * L0TileShape::M);
                l0CPingPongFlag = pingPongState->l0CPingPongFlag;
                pingPongState->l0CPingPongFlag = 1U - pingPongState->l0CPingPongFlag;
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
                for (uint32_t kL0Idx = 0; kL0Idx < kL0Loop; kL0Idx++) {
                    l0ABPingPongFlag = pingPongState->l0ABPingPongFlag;
                    pingPongState->l0ABPingPongFlag = 1U - pingPongState->l0ABPingPongFlag;
                    uint32_t kL0Actual = (kL0Idx < kL0Loop - 1U) ? L0TileShape::K : (kActual - kL0Idx * L0TileShape::K);

                    LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL0Actual, kL0Actual);
                    MatrixCoord l1ATileCoord{mL0Idx * L0TileShape::M, kL0Idx * L0TileShape::K};
                    auto l1ATile = GetL1ATensor(qL1Offset + layoutAInL1.GetOffset(l1ATileCoord));

                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                    copyL1ToL0A(GetL0ATensor(l0ABPingPongFlag), l1ATile, layoutAInL0, layoutAInL1);

                    LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0Actual, nActual);
                    MatrixCoord l1BTileCoord{kL0Idx * L0TileShape::K, 0};
                    auto l1BTile = GetL1BTensor(l1KPingPongFlag, layoutBInL1.GetOffset(l1BTileCoord));
                    if ((mL0Idx == 0U) && (kL0Idx == 0U)) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1KPingPongFlag);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                    copyL1ToL0B(GetL0BTensor(l0ABPingPongFlag), l1BTile, layoutBInL0, layoutBInL1);
                    if ((mL0Idx == mL0Loop - 1U) && (kL0Idx == kL0Loop - 1U)) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1KPingPongFlag);
                    }

                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                    bool initMmad = (kL0Idx == 0U);
                    uint32_t mL0Align = (mL0Actual + BLOCK_SIZE - 1U) / BLOCK_SIZE * BLOCK_SIZE;
                    tileMmad(GetL0CTensor(l0CPingPongFlag), GetL0ATensor(l0ABPingPongFlag),
                             GetL0BTensor(l0ABPingPongFlag), mL0Align, nActual, kL0Actual, initMmad);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                MatrixCoord gmCTileCoord{mL0Idx * L0TileShape::M, nL1Idx * l1NDynamic};
                LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(mL0Actual, nActual));
                auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL0Actual, nActual));
                copyL0CToGm(gC[layoutC.GetOffset(gmCTileCoord)], GetL0CTensor(l0CPingPongFlag), layoutCTile,
                            layoutInL0C);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
            }
        }
    }

    // stage the new-K sub-tile in ND layout and write it back to the
    // cache at row appendCacheRowBase + nL1Idx*l1NDynamic
    // D=512 SplitFuse QK: K is streamed in 128-column head-dim slices. For
    // each 256-token KV chunk, two 128-token N sub-blocks are accumulated in
    // the two L0C ping-pong stages so the 128x128x128 L0 tile limit holds.
    __aicore__ inline void copyKHeadDimSliceToL1(AscendC::GlobalTensor<ElementB> gB,
                                                 AscendC::GlobalTensor<int32_t> gBlockTable, LayoutB layoutB,
                                                 uint32_t rowBase, uint32_t blockSize, uint32_t strideKV,
                                                 uint32_t dSlice, uint32_t kActual, uint32_t nActual, uint32_t stage,
                                                 bool denseSource)
    {
        // MLA absorbed: head dim is [latent | rope]; latent slices come from
        // gB and the rope tail from a separate tensor with its own pitches.
        AscendC::GlobalTensor<ElementB> src = gB;
        uint32_t srcStride = strideKV;
        uint64_t srcPageStride = pageStride;
        uint32_t dOffset = dSlice * l1KDynamic;
        if (mlaAbsorbed && dOffset >= mlaLatentDim) {
            src = mlaRopeK;
            srcStride = mlaRopeKStride;
            srcPageStride = mlaRopeKPageStride;
            dOffset -= mlaLatentDim;
        }
        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kActual, nActual);
        if constexpr (PAGED_CACHE_FLAG_) {
            if (!denseSource) {
                uint32_t pageIdx = rowBase / blockSize;
                uint32_t pageOff = rowBase % blockSize;
                uint32_t dstRow = 0U;
                while (dstRow < nActual) {
                    const uint32_t segLen = AscendC::Std::min(nActual - dstRow, blockSize - pageOff);
                    const uint32_t blockTableId = gBlockTable.GetValue(pageIdx);
                    const uint64_t gOffset = static_cast<uint64_t>(blockTableId) * srcPageStride +
                                             static_cast<uint64_t>(pageOff) * srcStride + dOffset;
                    auto layoutBTile = mlaAbsorbed ? LayoutB(kActual, segLen, srcStride)
                                                   : layoutB.GetTileLayout(MakeCoord(kActual, segLen));
                    MatrixCoord l1BTileCoord{0, dstRow};
                    auto l1BTile = GetL1BTensor(stage, layoutBInL1.GetOffset(l1BTileCoord));
                    copyGmToL1B(l1BTile, src[gOffset], layoutBInL1, layoutBTile);
                    dstRow += segLen;
                    ++pageIdx;
                    pageOff = 0U;
                }
                return;
            }
        }
        {
            const uint64_t gOffset = static_cast<uint64_t>(rowBase) * srcStride + dOffset;
            auto layoutBTile =
                mlaAbsorbed ? LayoutB(kActual, nActual, srcStride) : layoutB.GetTileLayout(MakeCoord(kActual, nActual));
            copyGmToL1B(GetL1BTensor(stage), src[gOffset], layoutBInL1, layoutBTile);
        }
    }

    __aicore__ inline __attribute__((noinline)) void
    headDimSplitQK(AscendC::GlobalTensor<ElementA> gA, AscendC::GlobalTensor<ElementB> gB,
                   AscendC::GlobalTensor<ElementC> gC, AscendC::GlobalTensor<int32_t> gBlockTable, LayoutA layoutA,
                   LayoutB layoutB, LayoutC layoutC, GemmCoord actualOriShape, uint32_t nIdx, uint32_t nLoop,
                   uint32_t blockSize, uint32_t strideKV, bool doCopyback, AscendC::GlobalTensor<ElementB> gBCache,
                   uint64_t cacheRowBase, AscendC::GlobalTensor<int32_t> gCacheTable, uint32_t cachePageSize,
                   uint32_t cacheTableBase, uint32_t qL1Offset = 0)
    {
        (void)nLoop;

        const uint32_t rowNum = actualOriShape[COORD_DIM0];
        const uint32_t stackSeqTile = actualOriShape[COORD_DIM1];
        const uint32_t embed = actualOriShape[COORD_DIM2];
        const uint32_t dSliceNum = CeilDiv(embed, l1KDynamic);
        const uint32_t nL1Loop = CeilDiv(stackSeqTile, l1NDynamic);
        const uint32_t mL0Loop = CeilDiv(rowNum, L0TileShape::M);
        const LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, embed);

        // Same shared ping-pong cadence as the <=256 path: one L1 K/P slot per
        // KV chunk, one L0C S tile per (chunk, M tile), and one L0A/L0B slot
        // per head-dim slice. All stage indices come from pingPongState so the
        // prelaunch/delayed-PV schedule in mha_fwd_kvcache stays consistent.
        for (uint32_t nL1Idx = 0; nL1Idx < nL1Loop; ++nL1Idx) {
            const uint32_t nActual = (nL1Idx < nL1Loop - 1U) ? l1NDynamic : (stackSeqTile - nL1Idx * l1NDynamic);
            const uint32_t rowBase = nIdx * maxKVStackLen + nL1Idx * l1NDynamic;

            l1KPingPongFlag = pingPongState->l1PingPongFlag;
            pingPongState->l1PingPongFlag = 1U - pingPongState->l1PingPongFlag;

            for (uint32_t mL0Idx = 0; mL0Idx < mL0Loop; ++mL0Idx) {
                const uint32_t mL0Actual =
                    (mL0Idx < mL0Loop - 1U) ? L0TileShape::M : (rowNum - mL0Idx * L0TileShape::M);
                l0CPingPongFlag = pingPongState->l0CPingPongFlag;
                pingPongState->l0CPingPongFlag = 1U - pingPongState->l0CPingPongFlag;
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);

                // [l0pp experiment] The L0A/L0B slot is taken per L0 step from
                // the shared counter (see the take inside the kL0 loop below),
                // matching the <=256 QK/PV and the D=512 PV cadence, so the
                // copies of step k+1 can proceed while MMAD(k) reads.

                for (uint32_t dSlice = 0; dSlice < dSliceNum; ++dSlice) {
                    const uint32_t kActual = (dSlice < dSliceNum - 1U) ? l1KDynamic : (embed - dSlice * l1KDynamic);
                    const uint32_t kL0Loop = CeilDiv(kActual, L0TileShape::K);

                    // The K head-dim slice reuses the chunk's shared K/P slot;
                    // it is bracketed per slice so the slot is free for the
                    // next one.
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KPingPongFlag);
                    copyKHeadDimSliceToL1(gB, gBlockTable, layoutB, rowBase, blockSize, strideKV, dSlice, kActual,
                                          nActual, l1KPingPongFlag, cachePageSize != 0U);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KPingPongFlag);
                    if (doCopyback && mL0Idx == 0U) {
                        const uint32_t gBOffset = rowBase * strideKV + dSlice * l1KDynamic;
                        writebackK(gB, gBOffset, nL1Idx, nActual, kActual, strideKV, dSlice * l1KDynamic);
                    }

                    for (uint32_t kL0Idx = 0; kL0Idx < kL0Loop; ++kL0Idx) {
                        const uint32_t kL0Actual =
                            (kL0Idx < kL0Loop - 1U) ? L0TileShape::K : (kActual - kL0Idx * L0TileShape::K);
                        const uint32_t kGlobalOffset = dSlice * l1KDynamic + kL0Idx * L0TileShape::K;

                        LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL0Actual, kL0Actual);
                        MatrixCoord l1ATileCoord{mL0Idx * L0TileShape::M, kGlobalOffset};
                        auto l1ATile = GetL1ATensor(qL1Offset + layoutAInL1.GetOffset(l1ATileCoord));
                        // [l0pp experiment] one L0A/L0B slot per L0 step.
                        l0ABPingPongFlag = pingPongState->l0ABPingPongFlag;
                        pingPongState->l0ABPingPongFlag = 1U - pingPongState->l0ABPingPongFlag;
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        copyL1ToL0A(GetL0ATensor(l0ABPingPongFlag), l1ATile, layoutAInL0, layoutAInL1);

                        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kActual, nActual);
                        LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0Actual, nActual);
                        MatrixCoord l1BTileCoord{kL0Idx * L0TileShape::K, 0};
                        auto l1BTile = GetL1BTensor(l1KPingPongFlag, layoutBInL1.GetOffset(l1BTileCoord));
                        if (kL0Idx == 0U) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1KPingPongFlag);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                        copyL1ToL0B(GetL0BTensor(l0ABPingPongFlag), l1BTile, layoutBInL0, layoutBInL1);
                        if (kL0Idx == kL0Loop - 1U) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1KPingPongFlag);
                        }

                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        const uint32_t mL0Align = RoundUp(mL0Actual, BLOCK_SIZE);
                        tileMmad(GetL0CTensor(l0CPingPongFlag), GetL0ATensor(l0ABPingPongFlag),
                                 GetL0BTensor(l0ABPingPongFlag), mL0Align, nActual, kL0Actual,
                                 (dSlice == 0U && kL0Idx == 0U));
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                    }
                }

                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                MatrixCoord gmCTileCoord{mL0Idx * L0TileShape::M, nL1Idx * l1NDynamic};
                LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(mL0Actual, nActual));
                auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL0Actual, nActual));
                copyL0CToGm(gC[layoutC.GetOffset(gmCTileCoord)], GetL0CTensor(l0CPingPongFlag), layoutCTile,
                            layoutInL0C);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
            }
        }
    }

    // newkv to kvcache: GM -> L1 -> GM
    __aicore__ inline void writebackK(AscendC::GlobalTensor<ElementB>& gB, uint32_t gBOffset, uint32_t nL1Idx,
                                      uint32_t nActual, uint32_t kActual, uint32_t strideKV,
                                      uint32_t cacheColumnOffset = 0U)
    {
        if (!appendDoCopyback) {
            return;
        }
        AscendC::DataCopyParams ndLoadParams(nActual, kActual / BLOCK_SIZE,
                                             strideKV / BLOCK_SIZE - kActual / BLOCK_SIZE, 0);
        AscendC::DataCopy(GetNdCopyTensor(), gB[gBOffset], ndLoadParams);
        AscendC::PipeBarrier<PIPE_ALL>();
        storeKToCache(appendCacheRowBase + nL1Idx * l1NDynamic, nActual, kActual, strideKV, cacheColumnOffset);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Copy the ND-staged new-K sub-tile into the cache
    __aicore__ inline void storeKToCache(uint64_t rowBase, uint32_t nActual, uint32_t kActual, uint32_t strideKV,
                                         uint32_t cacheColumnOffset)
    {
        if (appendCachePageSize == 0U) {
            AscendC::DataCopyParams ndStoreParams(nActual, kActual / BLOCK_SIZE, 0,
                                                  strideKV / BLOCK_SIZE - kActual / BLOCK_SIZE);
            AscendC::DataCopy(appendGBCache[rowBase * strideKV + cacheColumnOffset], GetNdCopyTensor(), ndStoreParams);
            return;
        }
        uint32_t segRow = static_cast<uint32_t>(rowBase);
        uint32_t segSrc = 0;
        while (segSrc < nActual) {
            const uint32_t pageIdx = appendCacheTableBase + segRow / appendCachePageSize;
            const uint32_t pageOff = segRow % appendCachePageSize;
            const uint32_t segLen = AscendC::Std::min(nActual - segSrc, appendCachePageSize - pageOff);
            const uint32_t pageId = static_cast<uint32_t>(appendGCacheTable.GetValue(pageIdx));
            AscendC::DataCopyParams ndStoreParams(segLen, kActual / BLOCK_SIZE, 0,
                                                  strideKV / BLOCK_SIZE - kActual / BLOCK_SIZE);
            AscendC::DataCopy(appendGBCache[static_cast<uint64_t>(pageId) * pageStride +
                                            static_cast<uint64_t>(pageOff) * strideKV + cacheColumnOffset],
                              GetNdCopyTensor(segSrc * kActual), ndStoreParams);
            segRow += segLen;
            segSrc += segLen;
        }
    }

  protected:
    /// Data members
    uint32_t l1ABaseByteOffset = 0;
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
    uint32_t l1KPingPongFlag = 0;
    uint32_t l0ABPingPongFlag = 0;
    uint32_t l0CPingPongFlag = 0;

    uint32_t l1MDynamic = 0;
    uint32_t l1QDynamic = 0;
    uint32_t l1NDynamic = 0;
    uint32_t l1KDynamic = 0;

    uint32_t blockStartOffset = 0;
    uint32_t maxKVStackLen = 0;
    uint64_t pageStride = 0;

    // MLA absorbed split-source state (see SetMlaRopeQ / SetMlaRopeK).
    bool mlaAbsorbed = false;
    uint32_t mlaLatentDim = 0;
    AscendC::GlobalTensor<ElementA> mlaRopeQ;
    uint32_t mlaRopeQHeadStride = 0;
    uint32_t mlaRopeQStride = 0;
    AscendC::GlobalTensor<ElementB> mlaRopeK;
    uint32_t mlaRopeKStride = 0;
    uint64_t mlaRopeKPageStride = 0;

    // Append-KV writeback state
    bool appendDoCopyback = false;
    AscendC::GlobalTensor<ElementB> appendGBCache;
    uint64_t appendCacheRowBase = 0;
    AscendC::GlobalTensor<int32_t> appendGCacheTable;
    uint32_t appendCachePageSize = 0;
    uint32_t appendCacheTableBase = 0;
};

} // namespace Catlass::Gemm::Block

#endif
