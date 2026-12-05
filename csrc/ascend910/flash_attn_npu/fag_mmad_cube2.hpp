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

#ifndef CATLASS_MATMUL_BLOCK_BLOCK_MMAD_FAG_CUBE2_HPP
#define CATLASS_MATMUL_BLOCK_BLOCK_MMAD_FAG_CUBE2_HPP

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
struct BlockMmad<MmadAtlasA2FAGCube2, L1TileShape_, L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_,
                 TileMmad_> {
  public:
    // Type Aliases
    using DispatchPolicy = MmadAtlasA2FAGCube2;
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
              bool writeFirstGradientIn = false, uint64_t dqPlaneSizeIn = 0, bool keyCacheMode = false,
              uint32_t scoreCacheCountIn = 0)
    {
        nheads = nheadsIn;
        nheads_k = nheadsKIn;
        headdim = headDimIn;
        writeFirstGradient = writeFirstGradientIn;
        dqPlaneSize = dqPlaneSizeIn;
        scoreCacheCount = scoreCacheCountIn;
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
        const bool wideScoreCache = scoreCacheCount > 4;
        const bool narrowScoreCache = scoreCacheCount == 4;
        l1_b_ping_tensor = resource.l1Buf.template GetBufferByByte<ElementA>((wideScoreCache     ? SIZE_384
                                                                              : narrowScoreCache ? 192
                                                                              : keyCacheMode     ? SIZE_128
                                                                                                 : SIZE_256) *
                                                                             SIZE_ONE_K);
        l1_b_pong_tensor = resource.l1Buf.template GetBufferByByte<ElementA>((wideScoreCache     ? 448
                                                                              : narrowScoreCache ? 224
                                                                              : keyCacheMode     ? 192
                                                                                                 : SIZE_384) *
                                                                             SIZE_ONE_K);
        l1_key_cache[0] = resource.l1Buf.template GetBufferByByte<ElementB>(SIZE_256 * SIZE_ONE_K);
        l1_key_cache[1] = resource.l1Buf.template GetBufferByByte<ElementB>(
            (keyCacheMode && headdim > SIZE_128 ? SIZE_256 : SIZE_384) * SIZE_ONE_K);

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
                    uint32_t& pingpongFlagL0B, __gm__ ElementA* directOut = nullptr, bool reuseK = false,
                    bool earlyPair = false)
    {
        for (uint32_t offset = 0; offset < headdim; offset += SIZE_128) {
            const uint32_t count = Min(static_cast<uint32_t>(headdim) - offset, SIZE_128);
            ComputeHeadSlice(addrs, left, right, out, pingpongFlagL1A, pingpongFlagL0A, pingpongFlagL1B,
                             pingpongFlagL0B, offset, count, directOut, reuseK, earlyPair);
        }
    }

    CATLASS_DEVICE
    void ComputeHeadSlice(const CubeAddrInfo& addrs, __gm__ ElementA* left, __gm__ ElementB* right, __gm__ float* out,
                          uint32_t& pingpongFlagL1A, uint32_t& pingpongFlagL0A, uint32_t& pingpongFlagL1B,
                          uint32_t& pingpongFlagL0B, uint32_t dOffset, uint32_t dCount, __gm__ ElementA* directOut,
                          bool reuseK, bool earlyPair)
    {
        pingPongIdx = addrs.taskId % 2;
        globalBlockOffset = GetBlockIdx() * BLOCK_WORKSPACE * 2 + pingPongIdx * BLOCK_WORKSPACE;

        for (uint32_t i = 0; i < addrs.blockLength; ++i) {
            auto& shapeInfo = addrs.addrInfo[i];

            // *2: half* view into float mm workspace (basic cube2_op.h); P/dS overwrite mm1/mm2.
            auto gm_a = left + (shapeInfo.out + globalBlockOffset) * 2;
            auto gm_b = right + shapeInfo.right + dOffset;
            auto gm_c = out + shapeInfo.left + dOffset + (shapeInfo.firstKTile > 0 ? dqPlaneSize : 0);

            AscendC::GlobalTensor<ElementA> gLeft;
            gLeft.SetGlobalBuffer((__gm__ ElementA*)gm_a);

            AscendC::GlobalTensor<ElementB> gRight;
            gRight.SetGlobalBuffer((__gm__ ElementB*)gm_b);

            AscendC::GlobalTensor<ElementC> gOut;
            gOut.SetGlobalBuffer((__gm__ ElementC*)gm_c);
            AscendC::GlobalTensor<ElementA> gDirectOut;
            if (directOut != nullptr) {
                gDirectOut.SetGlobalBuffer(directOut + shapeInfo.left + dOffset);
            }

            // left matrix is (ky, kx)
            // right matrix is (kx, headdim)
            uint32_t kn = shapeInfo.kx;
            uint32_t km = shapeInfo.ky;
            uint32_t lineStride = shapeInfo.lineStride;

            int32_t l1_m_size = km;
            int32_t l1_n_size = kn;

            int32_t l1_m_size_align = RoundUp<C0_SIZE>(l1_m_size);
            int32_t l1_n_size_align = RoundUp<C0_SIZE>(l1_n_size);
            int32_t l1_m_block_size_tail = (l1_m_size % 128) == 0 ? 128 : (l1_m_size % 128);
            int32_t l1_n_block_size_tail = (l1_n_size % 128) == 0 ? 128 : (l1_n_size % 128);
            int32_t l1_m_block_size_align_tail = (l1_m_size_align % 128) == 0 ? 128 : (l1_m_size_align % 128);
            int32_t l1_n_block_size_align_tail = (l1_n_size_align % 128) == 0 ? 128 : (l1_n_size_align % 128);

            int32_t m_loop = CeilDiv<SIZE_128>(km);
            int32_t n_loop = CeilDiv<SIZE_128>(kn);
            bool upperRight = !shapeInfo.upperRight;

            int32_t skip_num = 0;
            for (uint32_t n_loop_index = 0; n_loop_index < n_loop; n_loop_index++) {
                int32_t n_remain = (n_loop_index == n_loop - 1) ? l1_n_block_size_tail : 128;
                int32_t n_remain_align = (n_loop_index == n_loop - 1) ? l1_n_block_size_align_tail : 128;
                bool l0_c_init_flag = (n_loop_index == 0);

                const uint32_t tileElements = SIZE_128 * headdim;
                const bool cachedPanel = reuseK && n_loop_index < 4;
                auto kTile = cachedPanel ? l1_key_cache[pingPongIdx][n_loop_index * tileElements + dOffset * SIZE_128]
                                         : (pingpongFlagL1B ? l1_b_pong_tensor : l1_b_ping_tensor);
                auto* l1_b_buf_tensor = &kTile;
                const auto layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(n_remain, dCount);
                if (!cachedPanel) {
                    const LayoutB layoutB(dCount, n_remain, nheads_k * headdim);
                    const auto layoutTileB = layoutB.GetTileLayout(MakeCoord(static_cast<uint32_t>(n_remain), dCount));
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(pingpongFlagL1B);
                    copyGmToL1B(*l1_b_buf_tensor, gRight[n_loop_index * nheads_k * 128 * headdim], layoutBInL1,
                                layoutTileB);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(pingpongFlagL1B);
                }

                // Overlap vec epilogue with first K (L1B) load — match basic cube2_op.h.
                if (n_loop_index == 0 && dOffset == 0) {
                    if (i == 0 && earlyPair) {
                        AscendC::WaitEvent(VECTOR_QUERY_PAIR_READY);
                    } else if ((!earlyPair && i == 0) || (earlyPair && i == 1)) {
                        AscendC::WaitEvent(VEC2CUBE);
                    }
                }

                // Load Left_GM matrix A -> L1A
                pingpongFlagL1A = 0;
                for (uint32_t m_loop_index = 0; m_loop_index < m_loop; m_loop_index++) {
                    const uint32_t skippedCorner = (n_loop_index == n_loop - 1 && upperRight);
                    const uint32_t scoreIndex =
                        shapeInfo.out / SIZE_LONG_BLOCK + m_loop * n_loop_index + m_loop_index - skippedCorner;
                    const bool retainScore = scoreIndex < scoreCacheCount;
                    auto scoreTile = retainScore ? l1_score_cache[scoreIndex * SIZE_LONG_BLOCK]
                                                 : (pingpongFlagL1A ? l1_a_pong_tensor : l1_a_ping_tensor);
                    auto* l1_a_buf_tensor = &scoreTile;
                    int32_t m_remain = (m_loop_index == m_loop - 1) ? l1_m_block_size_tail : 128;
                    int32_t m_remain_align = (m_loop_index == m_loop - 1) ? l1_m_block_size_align_tail : 128;
                    bool is_skip = false;

                    if (n_loop_index == n_loop - 1 && m_loop_index == 0 && upperRight) {
                        skip_num++;
                        is_skip = true;
                    }

                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(pingpongFlagL1A + 2);

                    if (!is_skip && (!retainScore || dOffset == 0)) {
                        // basic cube2_op.h: split m into mUp/mDown to match vec's
                        // 2*(float_idx) strip gap between the two s1 halves.
                        int32_t tileIdx = m_loop * n_loop_index + m_loop_index - skip_num;
                        auto gmTile = gLeft[2 * tileIdx * SIZE_128 * SIZE_128];
                        LoadVectorScoreTile(*l1_a_buf_tensor, gmTile, m_remain, n_remain, m_remain_align);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(pingpongFlagL1A + 2);
                    pingpongFlagL1A = 1 - pingpongFlagL1A;
                }

                // load L1B (n, headdim) -> L0B
                AscendC::LocalTensor<ElementB>* l0_b_buf_tensor =
                    pingpongFlagL0B ? &l0_b_pong_tensor : &l0_b_ping_tensor;
                if (!cachedPanel) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(pingpongFlagL1B);
                }
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(pingpongFlagL0B + 2 + FLAG_SHIFT);

                LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(n_remain, dCount);
                copyL1ToL0B(*l0_b_buf_tensor, *l1_b_buf_tensor, layoutBInL0, layoutBInL1);

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(pingpongFlagL0B + 2);
                if (!cachedPanel) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(pingpongFlagL1B);
                }

                pingpongFlagL1A = 0;
                pingpongFlagL0A = 0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(pingpongFlagL0B + 2);

                // do m_loop times mad with l0B常驻
                for (uint32_t m_loop_index = 0; m_loop_index < m_loop; m_loop_index++) {
                    const uint32_t skippedCorner = (n_loop_index == n_loop - 1 && upperRight);
                    const uint32_t scoreIndex =
                        shapeInfo.out / SIZE_LONG_BLOCK + m_loop * n_loop_index + m_loop_index - skippedCorner;
                    const bool retainScore = scoreIndex < scoreCacheCount;
                    auto scoreTile = retainScore ? l1_score_cache[scoreIndex * SIZE_LONG_BLOCK]
                                                 : (pingpongFlagL1A ? l1_a_pong_tensor : l1_a_ping_tensor);
                    auto* l1_a_buf_tensor = &scoreTile;
                    AscendC::LocalTensor<ElementA>* l0_a_buf_tensor =
                        pingpongFlagL0A ? &l0_a_pong_tensor : &l0_a_ping_tensor;
                    AscendC::LocalTensor<float>* l0_c_buf_tensor = m_loop_index ? &l0_c_pong_tensor : &l0_c_ping_tensor;

                    int32_t m_remain = (m_loop_index == m_loop - 1) ? l1_m_block_size_tail : 128;
                    int32_t m_remain_align = (m_loop_index == m_loop - 1) ? l1_m_block_size_align_tail : 128;
                    bool is_skip = false;

                    if (n_loop_index == n_loop - 1 && m_loop_index == 0 && upperRight) {
                        is_skip = true;
                    }
                    // load L1A[m_loop_index] -> L0A[m_loop_index]
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(pingpongFlagL1A + 2);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(pingpongFlagL0A + FLAG_SHIFT);
                    if (!is_skip) {
                        LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(m_remain, n_remain);
                        LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(m_remain, n_remain);
                        copyL1ToL0A(*l0_a_buf_tensor, *l1_a_buf_tensor, layoutAInL0, layoutAInL1);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(pingpongFlagL0A);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(pingpongFlagL1A + 2);

                    // mad (m_remain, n_remain) x (n_remain, headdim)
                    bool last_k = false;
                    last_k =
                        (m_loop_index == 0 && upperRight) ? n_loop_index == n_loop - 2 : n_loop_index == n_loop - 1;

                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(pingpongFlagL0A);
                    if (!is_skip) {
                        uint16_t m_modify = (m_remain == 1) ? 2 : m_remain;

                        tileMmad(*l0_c_buf_tensor, *l0_a_buf_tensor, *l0_b_buf_tensor, m_modify, dCount, n_remain,
                                 l0_c_init_flag, last_k ? 3 : 2);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(pingpongFlagL0A + FLAG_SHIFT);

                    // fixp in n_loop tail block
                    if (!is_skip && last_k) {
                        // The owner traverses K tiles in ascending order for each dQ tile.
                        const bool accumulate = !writeFirstGradient || shapeInfo.S2Idx != shapeInfo.firstKTile;
                        auto blockShape = MakeCoord(static_cast<uint32_t>(m_remain), dCount);
                        auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(blockShape);
                        LayoutC layoutC(m_remain, dCount, nheads * headdim);
                        const uint64_t offset = m_loop_index * nheads * SIZE_128 * headdim;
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
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(pingpongFlagL0B + 2 + FLAG_SHIFT);

                pingpongFlagL0B = 1 - pingpongFlagL0B;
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
    LocalTensor<ElementB> l1_b_ping_tensor;
    LocalTensor<ElementB> l1_b_pong_tensor;
    LocalTensor<ElementB> l1_key_cache[2];
    LocalTensor<ElementA> l1_score_cache;
    uint32_t scoreCacheCount = 0;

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
    bool writeFirstGradient;
    uint64_t dqPlaneSize;

    uint32_t pingPongIdx = 0;
    uint64_t globalBlockOffset = 0;
};

////////////////////////////////////////////////////////////////////

} // namespace Catlass::Gemm::Block

#endif // ACTLASS_MATMUL_BLOCK_BLOCK_MMAD_FAG_CUBE2_HPP
