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

#ifndef CATLASS_MATMUL_BLOCK_BLOCK_MMAD_FAG_CUBE3_HPP
#define CATLASS_MATMUL_BLOCK_BLOCK_MMAD_FAG_CUBE3_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "fag_block.h"
#include "fag_common/common_header.h"

////////////////////////////////////////////////////////////////////
namespace Catlass::Gemm::Block {
////////////////////////////////////////////////////////////////////

template <class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_, class BiasType_,
          class TileCopy_, class TileMmad_>
struct BlockMmad<MmadAtlasA2FAGCube3, L1TileShape_, L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_,
                 TileMmad_> {
  public:
    // Type Aliases
    using DispatchPolicy = MmadAtlasA2FAGCube3;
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
    using CopyDirectToGm = Gemm::Tile::CopyL0CToGm<ArchTag, ElementAccumulator, Gemm::GemmType<ElementA, LayoutC>>;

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

    static const uint32_t C0_SIZE = 16;
    static const uint32_t SIZE_16 = 16;
    static const uint32_t SIZE_32 = 32;
    static const uint32_t SIZE_64 = 64;
    static const uint32_t SIZE_128 = 128;
    static const uint32_t SIZE_256 = 256;
    static const uint32_t SIZE_LONG_BLOCK = 16384;
    static const uint32_t SIZE_384 = 384;
    static const uint32_t SIZE_ONE_K = 1024;
    static const uint32_t BLOCK_WORKSPACE = 16 * 128 * 128;

    /// Construct
    CATLASS_DEVICE
    BlockMmad(Arch::Resource<ArchTag>& resource, uint64_t nheadsIn, uint64_t nheadsKIn, uint64_t headDimIn,
              uint32_t kvPartitionsIn = 1, uint64_t kvSizeIn = 0, bool writeFirstGradientIn = false,
              bool keyCacheMode = false, uint32_t scoreCacheCountIn = 0)
    {
        nheads = nheadsIn;
        nheads_k = nheadsKIn;
        headdim = headDimIn;
        kvPartitions = kvPartitionsIn;
        kvSize = kvSizeIn;
        writeFirstGradient = writeFirstGradientIn;
        scoreCacheCount = scoreCacheCountIn;
        const bool wideScoreCache = scoreCacheCount > 4;
        singleL1B = keyCacheMode || wideScoreCache;
        globalBlockOffset = GetBlockIdx() * 16 * 128 * 128;

        AscendC::SetLoadDataPaddingValue<uint64_t>(0);
        uint64_t config = 0x1;
        AscendC::SetNdParaImpl(config);

        // init L1 tensor
        l1_a_ping_tensor = resource.l1Buf.template GetBufferByByte<ElementA>(0);
        l1_a_pong_tensor = resource.l1Buf.template GetBufferByByte<ElementA>(scoreCacheCount > 0 ? SIZE_32 * SIZE_ONE_K
                                                                             : keyCacheMode      ? SIZE_64 * SIZE_ONE_K
                                                                                            : SIZE_128 * SIZE_ONE_K);
        l1_score_cache = resource.l1Buf.template GetBufferByByte<ElementA>(SIZE_64 * SIZE_ONE_K);
        l1_b_ping_tensor = resource.l1Buf.template GetBufferByByte<ElementA>((wideScoreCache ? SIZE_384
                                                                              : keyCacheMode ? SIZE_128
                                                                                             : SIZE_256) *
                                                                             SIZE_ONE_K);
        l1_b_pong_tensor =
            resource.l1Buf.template GetBufferByByte<ElementA>(keyCacheMode ? 192 * SIZE_ONE_K : SIZE_384 * SIZE_ONE_K);
        l1_b_consumed_keys[0] = resource.l1Buf.template GetBufferByByte<ElementB>(SIZE_256 * SIZE_ONE_K);
        l1_b_consumed_keys[1] = resource.l1Buf.template GetBufferByByte<ElementB>(SIZE_384 * SIZE_ONE_K);

        // init L0A/L0B/L0C tensor
        l0_a_ping_tensor = resource.l0ABuf.template GetBufferByByte<ElementA>(0);
        l0_a_pong_tensor = resource.l0ABuf.template GetBufferByByte<ElementA>(SIZE_32 * SIZE_ONE_K);
        l0_b_ping_tensor = resource.l0BBuf.template GetBufferByByte<ElementB>(0);
        l0_b_pong_tensor = resource.l0BBuf.template GetBufferByByte<ElementB>(SIZE_32 * SIZE_ONE_K);

        l0_c_ping_tensor = resource.l0CBuf.template GetBufferByByte<float>(0);
        l0_c_pong_tensor = resource.l0CBuf.template GetBufferByByte<float>(SIZE_64 * SIZE_ONE_K);
    }

    /// Destructor
    CATLASS_DEVICE
    ~BlockMmad() {}

    CATLASS_DEVICE
    void operator()(const CubeAddrInfo& addrs, __gm__ ElementA* left, __gm__ ElementB* right, __gm__ float* out,
                    uint32_t& pingpongFlagL1A, uint32_t& pingpongFlagL0A, uint32_t& pingpongFlagL1B,
                    uint32_t& pingpongFlagL0B, uint32_t& pingpongFlagC, __gm__ ElementA* directOut = nullptr,
                    bool consumeScoreCache = false)
    {
        for (uint32_t offset = 0; offset < headdim; offset += SIZE_128) {
            const uint32_t count = Min(static_cast<uint32_t>(headdim) - offset, SIZE_128);
            ComputeHeadSlice(addrs, left, right, out, pingpongFlagL1A, pingpongFlagL0A, pingpongFlagL1B,
                             pingpongFlagL0B, pingpongFlagC, offset, count, directOut, consumeScoreCache);
        }
    }

    CATLASS_DEVICE
    void ComputeHeadSlice(const CubeAddrInfo& addrs, __gm__ ElementA* left, __gm__ ElementB* right, __gm__ float* out,
                          uint32_t& pingpongFlagL1A, uint32_t& pingpongFlagL0A, uint32_t& pingpongFlagL1B,
                          uint32_t& pingpongFlagL0B, uint32_t& pingpongFlagC, uint32_t dOffset, uint32_t dCount,
                          __gm__ ElementA* directOut, bool consumeScoreCache)
    {
        pingPongIdx = addrs.taskId % 2;
        globalBlockOffset = GetBlockIdx() * BLOCK_WORKSPACE * 2 + pingPongIdx * BLOCK_WORKSPACE;

        for (uint32_t i = 0; i < addrs.blockLength; ++i) {
            pingpongFlagL0B = 0;
            int32_t ping_pong_flag_l0_b_last = 0;
            int32_t skip_num = 0;
            auto& shapeInfo = addrs.addrInfo[i];

            uint32_t kn = shapeInfo.kx;
            uint32_t km = shapeInfo.ky;
            uint32_t lineStride = shapeInfo.lineStride;

            uint32_t l1_m_size = km;
            uint32_t l1_n_size = kn;
            uint32_t l1_k_size = dCount;

            uint32_t l1_m_size_align = RoundUp<C0_SIZE>(l1_m_size);
            uint32_t l1_n_size_align = RoundUp<C0_SIZE>(l1_n_size);
            uint32_t l1_m_block_size_tail = (l1_m_size % 128) == 0 ? 128 : (l1_m_size % 128);
            uint32_t l1_n_block_size_tail = (l1_n_size % 128) == 0 ? 128 : (l1_n_size % 128);
            uint32_t l1_m_block_size_align_tail = (l1_m_size_align % 128) == 0 ? 128 : (l1_m_size_align % 128);
            uint32_t l1_n_block_size_align_tail = (l1_n_size_align % 128) == 0 ? 128 : (l1_n_size_align % 128);

            uint32_t m_loop = CeilDiv<SIZE_128>(km);
            uint32_t n_loop = CeilDiv<SIZE_128>(kn);

            // *2: half* view into float mm workspace (basic cube3_op.h); P/dS overwrite mm1/mm2.
            __gm__ ElementA* gm_a = left + (shapeInfo.out + globalBlockOffset) * 2;
            __gm__ ElementB* gm_b = right + shapeInfo.left + dOffset;
            // The head lane is also the FP32 output plane for this contribution.
            const uint64_t lane = kvPartitions == 1 ? 0 : (shapeInfo.left / headdim) % kvPartitions;
            __gm__ float* gm_out = out + lane * kvSize + shapeInfo.right + dOffset;

            AscendC::GlobalTensor<ElementA> gLeft;
            gLeft.SetGlobalBuffer((__gm__ ElementA*)gm_a);

            AscendC::GlobalTensor<ElementB> gRight;
            gRight.SetGlobalBuffer((__gm__ ElementB*)gm_b);

            AscendC::GlobalTensor<ElementC> gOut;
            gOut.SetGlobalBuffer((__gm__ ElementC*)gm_out);
            AscendC::GlobalTensor<ElementA> gDirectOut;
            if (directOut != nullptr) {
                gDirectOut.SetGlobalBuffer(directOut + shapeInfo.right + dOffset);
            }

            bool lowerLeft = !shapeInfo.lowerLeft;
            bool upperRight = !shapeInfo.upperRight;
            const bool tall = m_loop == 4;
            const bool causalTall = tall && shapeInfo.isCausal;
            const int32_t columnsToFirstEnd = shapeInfo.S1Idx + 2 - shapeInfo.S2Idx;
            const int32_t firstPairK =
                causalTall ? Max(0, Min(columnsToFirstEnd, static_cast<int32_t>(n_loop))) : n_loop;
            const uint32_t firstPairTiles =
                2 * firstPairK - (causalTall && firstPairK > 0 && firstPairK == columnsToFirstEnd);

            const uint32_t l1BSlot = singleL1B ? 0 : pingpongFlagL1B;
            auto valueTile = l1BSlot ? l1_b_pong_tensor : l1_b_ping_tensor;
            if (scoreCacheCount == 4) {
                // For D=128, two Q tiles fit in L1 above the narrow score cache without overwriting the K cache.
                valueTile =
                    headdim == SIZE_128 && km <= 2 * SIZE_128 ? l1_b_pong_tensor : l1_b_consumed_keys[pingPongIdx];
            }
            auto* l1_b_buf_tensor = &valueTile;

            LayoutB layoutB(km, dCount, nheads * headdim);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BSlot);
            const auto layoutTileB = layoutB.GetTileLayout(MakeCoord(l1_m_size, l1_k_size));
            const auto layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(l1_m_size_align, l1_k_size);
            copyGmToL1B(*l1_b_buf_tensor, gRight, layoutBInL1, layoutTileB);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BSlot);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BSlot);

            // Match basic cube3_op.h: load L0B per (n,m) from L1B (no one-shot preload).
            AscendC::LoadData2dParams loadParamsB{0, 128, 128, 0, 0, true, 0};
            for (uint32_t n_loop_index = 0; n_loop_index < n_loop; n_loop_index++) {
                for (uint32_t m_loop_index = 0; m_loop_index < m_loop; m_loop_index++) {
                    LocalTensor<ElementA>* l0_a_buf_tensor = pingpongFlagL0A ? &l0_a_pong_tensor : &l0_a_ping_tensor;
                    LocalTensor<ElementB>* l0_b_buf_tensor =
                        ping_pong_flag_l0_b_last ? &l0_b_ping_tensor : &l0_b_pong_tensor;
                    LocalTensor<float>* l0_c_buf_tensor = pingpongFlagC ? &l0_c_pong_tensor : &l0_c_ping_tensor;

                    uint32_t real_m = (m_loop_index == m_loop - 1) ? l1_m_block_size_tail : 128;
                    uint32_t real_n = (n_loop_index == n_loop - 1) ? l1_n_block_size_tail : 128;
                    uint32_t real_m_align = (m_loop_index == m_loop - 1) ? l1_m_block_size_align_tail : 128;
                    uint32_t real_n_align = (n_loop_index == n_loop - 1) ? l1_n_block_size_align_tail : 128;

                    bool init_c = (m_loop_index == 0);
                    bool out_c = (m_loop_index == (m_loop - 1));
                    if (m_loop_index != 0 && n_loop_index == n_loop - 1 && upperRight) {
                        init_c = true;
                    }

                    bool is_skip = false;
                    if (n_loop_index == (n_loop - 1) && m_loop_index == 0 && upperRight) {
                        is_skip = true;
                    }
                    if (n_loop_index == 0 && m_loop_index == (m_loop - 1) && lowerLeft) {
                        is_skip = true;
                    }
                    if (causalTall) {
                        const int32_t firstVisible =
                            static_cast<int32_t>(shapeInfo.S2Idx + n_loop_index) - shapeInfo.S1Idx;
                        is_skip = static_cast<int32_t>(m_loop_index) < firstVisible;
                        init_c = m_loop_index == static_cast<uint32_t>(Max(0, firstVisible));
                    }
                    if (is_skip) {
                        skip_num++;
                    }

                    if (!is_skip) {
                        // L1B → L0B (basic: srcStride = l1_m_size_align/16)
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ping_pong_flag_l0_b_last + 2 + FLAG_SHIFT);
                        int32_t m_remain_align =
                            (m_loop_index == m_loop - 1) ? static_cast<int32_t>(l1_m_block_size_align_tail) : 128;
                        uint32_t l1_b_buf_offset = SIZE_128 * C0_SIZE * m_loop_index;
                        loadParamsB.repeatTimes = static_cast<uint16_t>(l1_k_size / C0_SIZE);
                        loadParamsB.srcStride = static_cast<uint16_t>(l1_m_size_align / C0_SIZE);
                        for (int32_t j = 0; j < m_remain_align / static_cast<int32_t>(C0_SIZE); ++j) {
                            AscendC::LoadData(
                                (*l0_b_buf_tensor)[j * static_cast<int32_t>(l1_k_size) * static_cast<int32_t>(C0_SIZE)],
                                (*l1_b_buf_tensor)[l1_b_buf_offset + j * 16 * 16], loadParamsB);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(ping_pong_flag_l0_b_last + 2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(ping_pong_flag_l0_b_last + 2);
                    }

                    // Four rows are produced as two column-major rectangles.
                    uint32_t tileIdx = n_loop_index * m_loop + m_loop_index - skip_num;
                    if (tall) {
                        const uint32_t pair = m_loop_index / 2;
                        const bool skipCorner =
                            causalTall && shapeInfo.S2Idx + n_loop_index == shapeInfo.S1Idx + pair * 2 + 1;
                        tileIdx = pair * firstPairTiles + 2 * n_loop_index + m_loop_index % 2 - skipCorner;
                    }
                    const uint32_t scoreIndex = shapeInfo.out / SIZE_LONG_BLOCK + tileIdx;
                    const bool retainScore = scoreIndex < scoreCacheCount && (consumeScoreCache || headdim > SIZE_128);
                    auto scoreTile = retainScore ? l1_score_cache[scoreIndex * SIZE_LONG_BLOCK]
                                                 : (pingpongFlagL1A ? l1_a_pong_tensor : l1_a_ping_tensor);
                    auto* l1_a_buf_tensor = &scoreTile;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(pingpongFlagL1A + 2);
                    if (!is_skip && (!retainScore || (!consumeScoreCache && dOffset == 0))) {
                        auto gmTile = gLeft[2 * tileIdx * SIZE_128 * SIZE_128];
                        LoadVectorScoreTile(*l1_a_buf_tensor, gmTile, real_m, real_n, real_m_align);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(pingpongFlagL1A + 2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(pingpongFlagL1A + 2);

                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(pingpongFlagL0A + FLAG_SHIFT);
                    if (!is_skip) {
                        // Match basic: fractal LoadData (handles real_m=1 / ky=1).
                        AscendC::LoadData2dParams loadParamsA{0, 1, 1, 0, 0, true, 0};
                        uint32_t m_c0_loop = (real_m + C0_SIZE - 1) / C0_SIZE;
                        uint32_t n_c0_loop = (real_n + C0_SIZE - 1) / C0_SIZE;
                        loadParamsA.repeatTimes = static_cast<uint16_t>(m_c0_loop * n_c0_loop);
                        loadParamsA.srcStride = 1;
                        AscendC::LoadData(*l0_a_buf_tensor, *l1_a_buf_tensor, loadParamsA);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(pingpongFlagL1A + 2);

                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(pingpongFlagL0A);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(pingpongFlagL0A);
                    if (!is_skip) {
                        int unit_flag = out_c ? 0b11 : 0b10;
                        // Preserve the corrected baseline matrix-mode padding for one-row tails.
                        uint32_t m_mad = (real_n == 1) ? 16 : real_n;
                        tileMmad(*l0_c_buf_tensor, *l0_a_buf_tensor, *l0_b_buf_tensor, m_mad, l1_k_size, real_m, init_c,
                                 unit_flag);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ping_pong_flag_l0_b_last + 2 + FLAG_SHIFT);
                        AscendC::PipeBarrier<PIPE_M>();
                        ping_pong_flag_l0_b_last = 1 - ping_pong_flag_l0_b_last;
                    }
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(pingpongFlagL0A + FLAG_SHIFT);

                    if (!is_skip && out_c) {
                        // Full attention first sees K in Q row tile 0. For equal-prefix
                        // causal attention the first visible Q tile is on the diagonal.
                        const uint32_t firstQ = shapeInfo.isCausal ? shapeInfo.S2Idx + n_loop_index : 0;
                        const bool firstHead =
                            kvPartitions > 1 || (shapeInfo.left / headdim) % (nheads / nheads_k) == 0;
                        const bool accumulate = !writeFirstGradient || !firstHead || firstQ < shapeInfo.S1Idx ||
                                                firstQ >= shapeInfo.S1Idx + m_loop;
                        auto blockShape = MakeCoord(real_n, l1_k_size);
                        auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(blockShape);
                        LayoutC layoutC(real_n, l1_k_size, nheads_k * headdim);
                        const uint64_t offset = n_loop_index * SIZE_128 * nheads_k * headdim;
                        if (directOut != nullptr) {
                            CopyDirectToGm{}(gDirectOut[offset], *l0_c_buf_tensor, layoutC, layoutInL0C, 3);
                        } else {
                            if (accumulate) {
                                AscendC::SetAtomicType<float>();
                            }
                            copyL0CToGm(gOut[offset], *l0_c_buf_tensor, layoutC, layoutInL0C, 3);
                            if (accumulate) {
                                AscendC::SetAtomicNone();
                            }
                        }
                    }
                    pingpongFlagL1A = 1 - pingpongFlagL1A;
                    pingpongFlagL0A = 1 - pingpongFlagL0A;
                }
                pingpongFlagC = 1 - pingpongFlagC;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BSlot);
            if (!singleL1B) {
                pingpongFlagL1B = 1 - pingpongFlagL1B;
            }
        }
    }

  protected:
    /// Data members
    TileMmad tileMmad;
    CopyGmToL1A copyGmToL1A;
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToGm copyL0CToGm;

    LocalTensor<ElementA> l1_a_ping_tensor;
    LocalTensor<ElementA> l1_a_pong_tensor;
    LocalTensor<ElementA> l1_score_cache;
    uint32_t scoreCacheCount = 0;
    LocalTensor<ElementB> l1_b_ping_tensor;
    LocalTensor<ElementB> l1_b_pong_tensor;
    LocalTensor<ElementB> l1_b_consumed_keys[2];

    // L0A L0B
    LocalTensor<ElementA> l0_a_ping_tensor;
    LocalTensor<ElementA> l0_a_pong_tensor;
    LocalTensor<ElementB> l0_b_ping_tensor;
    LocalTensor<ElementB> l0_b_pong_tensor;

    // L0C
    LocalTensor<float> l0_c_ping_tensor;
    LocalTensor<float> l0_c_pong_tensor;

    uint32_t FLAG_SHIFT = 3;

    uint64_t nheads;
    uint64_t nheads_k;
    uint64_t headdim;
    uint32_t kvPartitions;
    uint64_t kvSize;
    bool writeFirstGradient;
    bool singleL1B;

    uint32_t pingPongIdx = 0;
    uint64_t globalBlockOffset = 0;
};
} // namespace Catlass::Gemm::Block

#endif // ACTLASS_MATMUL_BLOCK_BLOCK_MMAD_FAG_CUBE3_HPP```
