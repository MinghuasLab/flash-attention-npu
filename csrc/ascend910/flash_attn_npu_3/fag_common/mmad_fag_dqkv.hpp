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

#ifndef FAG_COMMON_GEMM_BLOCK_MMAD_FAG_DQKV_HPP
#define FAG_COMMON_GEMM_BLOCK_MMAD_FAG_DQKV_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "../../flash_attn_npu/fag_block.h"

namespace Catlass::Gemm::Block {

template <uint32_t L1A_STAGES_, uint32_t L1B_STAGES_, bool ENABLE_UNIT_FLAG_, class BlockTileShape_,
          class L1ATileShape_, class L1BTileShape_, class L0TileShape_, class AType_, class BType_, class CType_,
          class BiasType_, class TileCopy_, class TileMmad_>
struct BlockMmadFAG<MmadAtlasA2FagdQKV<L1A_STAGES_, L1B_STAGES_, ENABLE_UNIT_FLAG_>, BlockTileShape_, L1ATileShape_,
                    L1BTileShape_, L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_, TileMmad_> {
  public:
    using DispatchPolicy = MmadAtlasA2FagdQKV<L1A_STAGES_, L1B_STAGES_, ENABLE_UNIT_FLAG_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using BlockTileShape = BlockTileShape_;
    using L1ATileShape = L1ATileShape_;
    using L1BTileShape = L1BTileShape_;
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

    // static constexpr bool ENABLE_UNIT_FLAG = DispatchPolicy::ENABLE_UNIT_FLAG;

    static constexpr bool ENABLE_UNIT_FLAG = true;
    static constexpr uint32_t L1A_STAGES = 2;
    static constexpr uint32_t L1B_STAGES = 1;
    static constexpr uint32_t L0AB_STAGES = 2;
    static constexpr uint32_t L0C_STAGES = 1;

    static constexpr uint32_t L1A_SIZE = L1ATileShape::M * L1ATileShape::K * sizeof(ElementA); // head_dim * seq_len
    static constexpr uint32_t L1B_SIZE = L1BTileShape::N * L1BTileShape::K * sizeof(ElementB); // seq_len * seq_len
    static constexpr uint32_t L0A_SIZE = ArchTag::L0A_SIZE;
    static constexpr uint32_t L0B_SIZE = ArchTag::L0B_SIZE;
    static constexpr uint32_t L0C_SIZE = ArchTag::L0C_SIZE;
    static constexpr uint32_t L0A_PINGPONG_BUF_SIZE = L0A_SIZE / L0AB_STAGES;
    static constexpr uint32_t L0B_PINGPONG_BUF_SIZE = L0B_SIZE / L0AB_STAGES;
    static constexpr uint32_t L0C_PINGPONG_BUF_SIZE = L0C_SIZE / L0C_STAGES;

    // block M, N, K
    static_assert(BlockTileShape::M == 512, "Only support BlockM==512!");
    static_assert(BlockTileShape::K == 512, "Only support BlockK==512!");
    static_assert((BlockTileShape::N == 64) || (BlockTileShape::N == 128) || (BlockTileShape::N == 192) ||
                      (BlockTileShape::N == 256) || (BlockTileShape::N == 512),
                  "BlockN must be in (64, 128, 192, 256, 512)!");
    // qk=192, v=128 的 mm345：L1A 按 128(K) 分块，L1B 按 128(K)x(128+64)(N) 填 512x192。
    static constexpr bool ENABLE_MLA_ALIGNED192_L1_TILES =
        (BlockTileShape::M == 512) && (BlockTileShape::N == 192) && (BlockTileShape::K == 512) &&
        (L1ATileShape::M == 128) && (L1ATileShape::K == 512) && (L1BTileShape::N == 192) && (L1BTileShape::K == 512) &&
        (L0TileShape::M == 128) && (L0TileShape::N == 192) && (L0TileShape::K == 64) && (L1A_STAGES == 2) &&
        (L1B_STAGES == 1);
    // Borrow only for the MLA slot pipeline; other paths retain the legacy
    // resource construction and its synchronization behavior.
    using ResourceStorage =
        std::conditional_t<ENABLE_MLA_ALIGNED192_L1_TILES, Arch::Resource<ArchTag>*, Arch::Resource<ArchTag>>;
    ResourceStorage resource;
    uint32_t l1BufAddrStart;
    uint32_t eventIdStart;

    // Check Layout
    static_assert(std::is_same_v<LayoutA, layout::RowMajor> || std::is_same_v<LayoutA, layout::ColumnMajor>,
                  "LayoutA can only be in RowMajor, or ColumnMajor yet!");
    static_assert(std::is_same_v<LayoutB, layout::RowMajor>, "LayoutB only support RowMajor yet!");
    static_assert(std::is_same_v<LayoutC, layout::RowMajor>, "LayoutC only support RowMajor yet!");

    static_assert(std::is_same_v<LayoutAInL1, layout::zN> || std::is_same_v<LayoutAInL1, layout::nZ>,
                  "LayoutAInL1 only support zN and nZ!");
    static_assert(std::is_same_v<LayoutBInL1, layout::zN>, "LayoutBInL1 only support zN yet!");
    static_assert(std::is_same_v<LayoutAInL0, layout::zZ>, "LayoutAInL0 only support zZ yet!");
    static_assert(std::is_same_v<LayoutBInL0, layout::nZ>, "LayoutBInL0 only support nZ yet!");

    // Check L1TileShape
    static_assert((L1A_SIZE * L1A_STAGES + L1B_SIZE * L1B_STAGES) <= ArchTag::L1_SIZE,
                  "L1TileShape exceeding the L1 space!");

    // Check L0TileShape
    static constexpr uint32_t L0A_TILE_SIZE = L0TileShape::M * L0TileShape::K * sizeof(ElementA);
    static constexpr uint32_t L0B_TILE_SIZE = L0TileShape::K * L0TileShape::N * sizeof(ElementB);
    static constexpr uint32_t L0C_TILE_SIZE = L0TileShape::M * L0TileShape::N * sizeof(ElementAccumulator);
    static_assert((L0A_TILE_SIZE * L0AB_STAGES) <= L0A_SIZE, "L0TileShape exceeding the L0A space!");
    static_assert((L0B_TILE_SIZE * L0AB_STAGES) <= L0B_SIZE, "L0TileShape exceeding the L0B space!");
    static_assert(L0C_TILE_SIZE <= L0C_SIZE, "L0TileShape exceeding the L0C space!");

    CATLASS_DEVICE
    BlockMmadFAG(Arch::Resource<ArchTag>& ArchResource, uint32_t l1BufAddrStart_ = 0,
                 uint32_t eventIdStart_ = 0) // eventIdStart给0或4
    {
        if constexpr (ENABLE_MLA_ALIGNED192_L1_TILES) {
            resource = &ArchResource;
        } else {
            resource = ArchResource;
        }
        l1BufAddrStart = l1BufAddrStart_;
        eventIdStart = eventIdStart_;
    }

    CATLASS_DEVICE
    Arch::Resource<ArchTag>& GetResource()
    {
        if constexpr (ENABLE_MLA_ALIGNED192_L1_TILES) {
            return *resource;
        } else {
            return resource;
        }
    }

    CATLASS_DEVICE
    void SetFlag(FagMlaCubeSlots* slots = nullptr)
    {
        const uint32_t eventBase = slots != nullptr ? 0 : eventIdStart;
        uint32_t l1AOffset = l1BufAddrStart;
        uint32_t l1BOffset = l1BufAddrStart + L1A_SIZE * L1A_STAGES;
        // Init buffers
        for (uint32_t i = 0; i < L1A_STAGES; i++) {
            l1ATensorList[i] = GetResource().l1Buf.template GetBufferByByte<ElementA>(l1AOffset + L1A_SIZE * i);
            l1AEventList[i] = i + eventBase; // 0 1  or  4 5
            if (slots == nullptr) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[i]);
            }
        }
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            l1BTensorList[i] = GetResource().l1Buf.template GetBufferByByte<ElementB>(l1BOffset + L1B_SIZE * i);
            l1BEventList[i] = i + L1A_STAGES + eventBase; // 2    or  6
            if (slots == nullptr) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
            }
        }

        for (uint32_t i = 0; i < L0AB_STAGES; i++) {
            l0ATensorList[i] = GetResource().l0ABuf.template GetBufferByByte<ElementA>(L0A_PINGPONG_BUF_SIZE * i);
            l0BTensorList[i] = GetResource().l0BBuf.template GetBufferByByte<ElementB>(L0B_PINGPONG_BUF_SIZE * i);
            l0AEventList[i] = i + eventBase;               // 0 1    or    4 5
            l0BEventList[i] = i + L0AB_STAGES + eventBase; // 2 3    or    6 7
            if (slots == nullptr) {
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
            }
        }

        for (uint32_t i = 0; i < L0C_STAGES; i++) {
            l0CTensorList[i] =
                GetResource().l0CBuf.template GetBufferByByte<ElementAccumulator>(L0C_PINGPONG_BUF_SIZE * i);
            l0CEventList[i] = i + eventBase;
            if (slots == nullptr) {
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList[i]);
            }
        }
        mmadSyncEventId = slots != nullptr ? 0 : (eventIdStart + 7) % 8;
    }

    CATLASS_DEVICE
    ~BlockMmadFAG() {}

    CATLASS_DEVICE
    void WaitFlag()
    {
        for (uint32_t i = 0; i < L1A_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[i]);
        }
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
        }

        for (uint32_t i = 0; i < L0AB_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
        }
        for (uint32_t i = 0; i < L0C_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList[i]);
        }
    }

    // Tile AL1; load B in L1BTileShape::N column segments along N (D). For D<=256,
    // one segment is equivalent to the full-load path.
    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<ElementA> gmBlockA, // Q^T: (D, M)
                    AscendC::GlobalTensor<ElementB> gmBlockB, // dO: (M, N)
                    AscendC::GlobalTensor<ElementC> gmBlockC, // dk: (D, N)
                    LayoutA layoutA, LayoutB layoutB, LayoutC layoutC, GemmCoord actualShape, const bool enAtomic,
                    uint32_t atomicRows = 0xffffffffU, uint32_t nzColumnRows = 0, FagMlaCubeSlots* slots = nullptr)
    {
        SetFlag(slots);
        if (slots != nullptr) {
            l0AListId = slots->l0AIndex;
            l0BListId = slots->l0BIndex;
        }
        if constexpr (ENABLE_MLA_ALIGNED192_L1_TILES) {
            GemmMlaAligned192L1Tiles(gmBlockA, gmBlockB, gmBlockC, layoutA, layoutB, layoutC, actualShape, enAtomic,
                                     atomicRows, nzColumnRows, slots);
            if (slots != nullptr) {
                slots->l0AIndex = l0AListId;
                slots->l0BIndex = l0BListId;
            } else {
                WaitFlag();
            }
            return;
        }
        uint32_t actualN = actualShape.n();

        uint32_t nRound = RoundUp<L1BAlignHelper::N_ALIGNED>(actualN);

        // Split the N (D) dimension by the L1B column capacity. For D<=256,
        // nTileCount is one and the loop matches the original full-load path.
        uint32_t nTileCount = CeilDiv<L1BTileShape::N>(nRound);

        for (uint32_t nTileIdx = 0; nTileIdx < nTileCount; nTileIdx++) {
            uint32_t nBegin = nTileIdx * L1BTileShape::N;
            uint32_t nAct = (nTileIdx < nTileCount - 1) ? L1BTileShape::N : (actualN - nTileIdx * L1BTileShape::N);
            GemmNTile(gmBlockA, gmBlockB, gmBlockC, layoutA, layoutB, layoutC, actualShape, nBegin, nAct, enAtomic);
        }

        WaitFlag();
    }

    CATLASS_DEVICE
    void GemmNTile(AscendC::GlobalTensor<ElementA> gmBlockA, // Q^T: (D, M)
                   AscendC::GlobalTensor<ElementB> gmBlockB, // dO: (M, N)
                   AscendC::GlobalTensor<ElementC> gmBlockC, // dk: (D, N)
                   LayoutA layoutA, LayoutB layoutB, LayoutC layoutC, GemmCoord actualShape, uint32_t nBegin,
                   uint32_t nAct, const bool enAtomic)
    {
        uint32_t actualM = actualShape.m();
        uint32_t actualK = actualShape.k();

        uint32_t mRound = RoundUp<L1AAlignHelper::M_ALIGNED>(actualM);
        uint32_t kRound = RoundUp<L1BAlignHelper::K_ALIGNED>(actualK);
        uint32_t nActRound = RoundUp<L1BAlignHelper::N_ALIGNED>(nAct);

        LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(L1ATileShape::M, L1ATileShape::K);
        // Only the current N segment of B resides in L1, so its layout is actual K
        // by the current segment N.
        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kRound, nActRound);

        // Load the current N segment across the full K dimension into the same L1B buffer.
        MatrixCoord BGMTileOffset{0, nBegin};
        auto gmBTile = gmBlockB[layoutB.GetOffset(BGMTileOffset)];
        auto layoutTileB = layoutB.GetTileLayout(MakeCoord(actualK, nAct));
        // Before overwriting L1B, wait until all L1->L0B (MTE1) consumers of the
        // previous N segment finish. The first segment consumes the preset flag.
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[0]);
        copyGmToL1B(l1BTensorList[0], gmBTile, layoutBInL1, layoutTileB);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[0]);
        // After this wait, the current L1B segment remains valid for this nTile;
        // do not issue another L1B MTE2_MTE1 event operation inside the loop.

        AscendC::SetAtomicNone();

        uint32_t mL1TileCount = CeilDiv<L1ATileShape::M>(mRound);
        uint32_t kL1TileCount = CeilDiv<L1ATileShape::K>(kRound);

        for (uint32_t mL1TileIdx = 0; mL1TileIdx < mL1TileCount; mL1TileIdx++) {
            uint32_t mAL1Actual =
                (mL1TileIdx < mL1TileCount - 1) ? L1ATileShape::M : (actualM - mL1TileIdx * L1ATileShape::M);
            uint32_t mAL1Round = RoundUp<L1AAlignHelper::M_ALIGNED>(mAL1Actual);
            for (uint32_t kAL1TileIdx = 0; kAL1TileIdx < kL1TileCount; kAL1TileIdx++) {
                uint32_t kAL1Actual =
                    (kAL1TileIdx < kL1TileCount - 1) ? L1ATileShape::K : (actualK - kAL1TileIdx * L1ATileShape::K);

                // ================= L1A MTE2 (GM -> L1A PingPong) =================
                auto l1ATensor = l1ATensorList[l1AListId];
                MatrixCoord AGMTileOffset{mL1TileIdx * L1ATileShape::M, kAL1TileIdx * L1ATileShape::K};
                auto gmATile = gmBlockA[layoutA.GetOffset(AGMTileOffset)];
                auto layoutTileAInGM = layoutA.GetTileLayout(MakeCoord(mAL1Actual, kAL1Actual));

                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
                copyGmToL1A(l1ATensor, gmATile, layoutAInL1, layoutTileAInGM);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);

                uint32_t kL0TileCount = CeilDiv<L0TileShape::K>(kAL1Actual);

                for (uint32_t kL0TileIdx = 0; kL0TileIdx < kL0TileCount; kL0TileIdx++) {
                    uint32_t kL0Actual =
                        (kL0TileIdx < kL0TileCount - 1) ? L0TileShape::K : (kAL1Actual - kL0TileIdx * L0TileShape::K);
                    uint32_t kL0Round = RoundUp<L1AAlignHelper::K_ALIGNED>(kL0Actual);
                    // ================= L0A MTE1 =================
                    auto l0ATile = l0ATensorList[l0AListId];
                    LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mAL1Round, kL0Round);
                    MatrixCoord l1ACoord{0, kL0TileIdx * L0TileShape::K};
                    auto l1ATile = l1ATensor[layoutAInL1.GetOffset(l1ACoord)];

                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                    // The first L0 block waits for the current L1A transfer to finish.
                    if (kL0TileIdx == 0) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
                    }
                    copyL1ToL0A(l0ATile, l1ATile, layoutAInL0, layoutAInL1);
                    // After the last L0 block is copied, release L1A for the next MTE2 overwrite.
                    if (kL0TileIdx == kL0TileCount - 1) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
                    }

                    // ================= L0B MTE1 =================
                    auto l0BTile = l0BTensorList[l0BListId];
                    LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0Round, nAct);

                    // Include the global kAL1 offset in the L1B coordinate.
                    MatrixCoord l1BCoord{kAL1TileIdx * L1ATileShape::K + kL0TileIdx * L0TileShape::K, 0};
                    auto l1BTile = l1BTensorList[0][layoutBInL1.GetOffset(l1BCoord)]; // L1B has no ping-pong buffer.

                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                    copyL1ToL0B(l0BTile, l1BTile, layoutBInL0, layoutBInL1);

                    // ================= MMAD =================
                    // Notify the vector core that computation can start.
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mmadSyncEventId);

                    auto l0CTile = l0CTensorList[0];
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mmadSyncEventId);

                    bool initC = (kAL1TileIdx == 0) && (kL0TileIdx == 0);

                    // make sure fixp already finished write, GM then issue mmad to write L0C
                    if (initC) {
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventList[0]);
                    }

                    uint8_t unitFlag = 0b00;
                    if constexpr (ENABLE_UNIT_FLAG) {
                        if ((kAL1TileIdx == kL1TileCount - 1) && (kL0TileIdx == kL0TileCount - 1)) {
                            unitFlag = 0b11;
                        } else {
                            unitFlag = 0b10;
                        }
                    }
                    tileMmad(l0CTile, l0ATile, l0BTile, mAL1Round, nAct, kL0Actual, initC, unitFlag);

                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                    l0BListId = (l0BListId + 1 < L0AB_STAGES) ? (l0BListId + 1) : 0;

                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                    l0AListId = (l0AListId + 1 < L0AB_STAGES) ? (l0AListId + 1) : 0;
                } // end of kL0 loop

                // L1A also alternates along the K axis, so update its cursor inside
                // the K loop.
                l1AListId = (l1AListId + 1 < L1A_STAGES) ? (l1AListId + 1) : 0;
            } // end of kL1 loop

            // ================= COPY OUT =================
            // Copy only the actual m size and use the current N segment as the column offset.
            LayoutC layoutBlock = layoutC.GetTileLayout(MakeCoord(mAL1Actual, nAct));
            auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mAL1Round, nAct));
            MatrixCoord gmCoordC{mL1TileIdx * L1ATileShape::M, nBegin};
            auto gmTileC = gmBlockC[layoutC.GetOffset(gmCoordC)];

            // Synchronize the L0C-to-GM transfer before copying the result.
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0CEventList[0]);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0CEventList[0]);

            // Preserve enAtomic: the N segments write disjoint columns, so nTileIdx
            // does not require an additional atomic mode change.
            if (enAtomic) {
                AscendC::SetAtomicType<float>();
                copyL0CToGm(gmTileC, l0CTensorList[0], layoutBlock, layoutInL0C, 0b11);
                AscendC::SetAtomicNone();
            } else {
                copyL0CToGm(gmTileC, l0CTensorList[0], layoutBlock, layoutInL0C, 0b11);
            }

            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventList[0]);
        } // end of mL1 loop

        // All L1->L0B (MTE1) consumers of this N segment have finished; the next
        // segment may overwrite L1B.
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[0]);
    }

    CATLASS_DEVICE
    void GemmMlaAligned192L1Tiles(AscendC::GlobalTensor<ElementA> gmBlockA, AscendC::GlobalTensor<ElementB> gmBlockB,
                                  AscendC::GlobalTensor<ElementC> gmBlockC, LayoutA layoutA, LayoutB layoutB,
                                  LayoutC layoutC, GemmCoord actualShape, const bool enAtomic, uint32_t atomicRows,
                                  uint32_t nzColumnRows, FagMlaCubeSlots* slots)
    {
        constexpr uint32_t L1_K_COPY_TILE = 128;
        constexpr uint32_t L1_N_COPY_TILE = 128;

        // One NZ D shard and its K=128 reduction slice fit in each L0A/B slot.
        static_assert(L1ATileShape::M * L1_K_COPY_TILE * sizeof(ElementA) <= L0A_PINGPONG_BUF_SIZE);
        static_assert(L1_N_COPY_TILE * L1_K_COPY_TILE * sizeof(ElementB) <= L0B_PINGPONG_BUF_SIZE);
        const uint32_t l0KTileSize = slots != nullptr || nzColumnRows != 0 ? L1_K_COPY_TILE : L0TileShape::K;

        uint32_t actualM = actualShape.m();
        uint32_t actualN = actualShape.n(); // dQ/dK 为192；dV/dY 仍为128
        uint32_t actualK = actualShape.k();

        uint32_t mRound = RoundUp<L1AAlignHelper::M_ALIGNED>(actualM);
        uint32_t kRound = RoundUp<L1BAlignHelper::K_ALIGNED>(actualK);

        LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(L1ATileShape::M, L1ATileShape::K);
        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(L1BTileShape::K, L1BTileShape::N);

        // 保持原有事件计数语义：L1B 常驻，开始时补一个 free flag 供最终 WaitFlag 消费。
        if (slots == nullptr) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[0]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[0]);
        }

        uint32_t mL1TileCount = CeilDiv<L1ATileShape::M>(mRound);
        uint32_t kL1CopyCount = CeilDiv<L1_K_COPY_TILE>(kRound);

        AscendC::SetAtomicNone();

        for (uint32_t mL1TileIdx = 0; mL1TileIdx < mL1TileCount; mL1TileIdx++) {
            uint32_t mAL1Actual =
                (mL1TileIdx < mL1TileCount - 1) ? L1ATileShape::M : (actualM - mL1TileIdx * L1ATileShape::M);
            uint32_t mAL1Round = RoundUp<L1AAlignHelper::M_ALIGNED>(mAL1Actual);
            uint32_t l1ASlot = mL1TileIdx % L1A_STAGES;
            auto l1ATensor = l1ATensorList[l1ASlot];

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1ASlot]);

            const uint32_t nTileSize = slots != nullptr || nzColumnRows != 0 ? L1_N_COPY_TILE : actualN;
            for (uint32_t nOffset = 0; nOffset < actualN; nOffset += nTileSize) {
                const uint32_t nActual = nTileSize < actualN - nOffset ? nTileSize : actualN - nOffset;
                const bool firstN = nOffset == 0;
                const bool lastN = nOffset + nActual == actualN;
                const uint32_t cSlot = slots != nullptr ? slots->l0CIndex : 0;
                const int32_t cEvent = slots != nullptr ? cSlot : l0CEventList[0];
                auto l0CTile = slots != nullptr ? GetResource().l0CBuf.template GetBufferByByte<ElementAccumulator>(
                                                      cSlot * FagMlaCubeSlots::L0_C_SLOT_SIZE)
                                                : l0CTensorList[0];

                for (uint32_t kL1CopyIdx = 0; kL1CopyIdx < kL1CopyCount; kL1CopyIdx++) {
                    const uint32_t kCopyOffset = kL1CopyIdx * L1_K_COPY_TILE;
                    const uint32_t kCopyActual =
                        (kL1CopyIdx < kL1CopyCount - 1) ? L1_K_COPY_TILE : actualK - kCopyOffset;

                    if (mL1TileIdx == 0) {
                        if (slots != nullptr && firstN && kL1CopyIdx == 0) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[0]);
                        }
                        const uint32_t nCopyEnd = (nOffset + nActual + L1_N_COPY_TILE - 1) / L1_N_COPY_TILE;
                        for (uint32_t nCopyIdx = nOffset / L1_N_COPY_TILE; nCopyIdx < nCopyEnd; nCopyIdx++) {
                            const uint32_t nCopyOffset = nCopyIdx * L1_N_COPY_TILE;
                            const uint32_t nCopyActual =
                                L1_N_COPY_TILE < actualN - nCopyOffset ? L1_N_COPY_TILE : actualN - nCopyOffset;
                            MatrixCoord bCoord{kCopyOffset, nCopyOffset};
                            auto gmBTile = gmBlockB[layoutB.GetOffset(bCoord)];
                            auto l1BTile = l1BTensorList[0][layoutBInL1.GetOffset(bCoord)];
                            copyGmToL1B(l1BTile, gmBTile, layoutBInL1,
                                        layoutB.GetTileLayout(MakeCoord(kCopyActual, nCopyActual)));
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[0]);
                    }

                    if (firstN) {
                        // A(dS/P) 按 128(K) 分块装入当前 128(M)x512(K) stage。
                        MatrixCoord AGMTileOffset{mL1TileIdx * L1ATileShape::M, kCopyOffset};
                        auto gmATile = gmBlockA[layoutA.GetOffset(AGMTileOffset)];
                        auto layoutTileAInGM = layoutA.GetTileLayout(MakeCoord(mAL1Actual, kCopyActual));
                        MatrixCoord l1ACopyCoord{0, kCopyOffset};
                        auto l1ACopyTile = l1ATensor[layoutAInL1.GetOffset(l1ACopyCoord)];
                        if (nzColumnRows != 0) {
                            // dS/P are stored as [KV16, Q, 16]. The transpose views this as nZ.
                            constexpr uint32_t c0 = 32 / sizeof(ElementA);
                            constexpr bool transposed = std::is_same_v<LayoutA, layout::ColumnMajor>;
                            const uint32_t qOffset = transposed ? kCopyOffset : mL1TileIdx * L1ATileShape::M;
                            const uint32_t kvOffset = transposed ? mL1TileIdx * L1ATileShape::M : kCopyOffset;
                            const uint32_t rows = transposed ? kCopyActual : mAL1Actual;
                            const uint32_t cols = transposed ? mAL1Actual : kCopyActual;
                            constexpr uint32_t l1ColumnRows = transposed ? L1ATileShape::K : L1ATileShape::M;
                            static_assert(transposed ? std::is_same_v<LayoutAInL1, layout::nZ>
                                                     : std::is_same_v<LayoutAInL1, layout::zN>);
                            AscendC::DataCopy(l1ACopyTile, gmBlockA[kvOffset * nzColumnRows + qOffset * c0],
                                              AscendC::DataCopyParams{static_cast<uint16_t>((cols + c0 - 1) / c0),
                                                                      static_cast<uint16_t>(rows),
                                                                      static_cast<uint16_t>(nzColumnRows - rows),
                                                                      static_cast<uint16_t>(l1ColumnRows - rows)});
                        } else {
                            copyGmToL1A(l1ACopyTile, gmATile, layoutAInL1, layoutTileAInGM);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1ASlot]);

                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1ASlot]);
                    }
                    if (mL1TileIdx == 0) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[0]);
                    }

                    const uint32_t kL0TileCount = (kCopyActual + l0KTileSize - 1) / l0KTileSize;
                    for (uint32_t kL0TileIdx = 0; kL0TileIdx < kL0TileCount; kL0TileIdx++) {
                        const uint32_t kL0Offset = kCopyOffset + kL0TileIdx * l0KTileSize;
                        const uint32_t kRemaining = kCopyActual - kL0TileIdx * l0KTileSize;
                        const uint32_t kL0Actual = kRemaining < l0KTileSize ? kRemaining : l0KTileSize;
                        uint32_t kL0Round = RoundUp<L1AAlignHelper::K_ALIGNED>(kL0Actual);

                        auto l0ATile = l0ATensorList[l0AListId];
                        LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mAL1Round, kL0Round);
                        MatrixCoord l1ACoord{0, kL0Offset};
                        auto l1ATile = l1ATensor[layoutAInL1.GetOffset(l1ACoord)];
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                        copyL1ToL0A(l0ATile, l1ATile, layoutAInL0, layoutAInL1);
                        if (lastN && kL1CopyIdx == kL1CopyCount - 1 && kL0TileIdx == kL0TileCount - 1) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1ASlot]);
                        }

                        auto l0BTile = l0BTensorList[l0BListId];
                        LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0Round, nActual);
                        MatrixCoord l1BCoord{kL0Offset, nOffset};
                        auto l1BTile = l1BTensorList[0][layoutBInL1.GetOffset(l1BCoord)];
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                        copyL1ToL0B(l0BTile, l1BTile, layoutBInL0, layoutBInL1);
                        if (slots != nullptr && mL1TileIdx + 1 == mL1TileCount && lastN &&
                            kL1CopyIdx + 1 == kL1CopyCount && kL0TileIdx + 1 == kL0TileCount) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[0]);
                        }

                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mmadSyncEventId);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mmadSyncEventId);

                        bool initC = (kL1CopyIdx == 0) && (kL0TileIdx == 0);
                        if (initC) {
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cEvent);
                        }

                        uint8_t unitFlag = 0b00;
                        if constexpr (ENABLE_UNIT_FLAG) {
                            bool isLastK = (kL1CopyIdx == kL1CopyCount - 1) && (kL0TileIdx == kL0TileCount - 1);
                            unitFlag = isLastK ? 0b11 : 0b10;
                        }
                        if (slots != nullptr) {
                            slots->Mmad(l0CTile, l0ATile, l0BTile, mAL1Round, nActual, kL0Actual, initC, unitFlag,
                                        cSlot);
                        } else {
                            tileMmad(l0CTile, l0ATile, l0BTile, mAL1Round, nActual, kL0Actual, initC, unitFlag);
                        }

                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                        l0BListId = (l0BListId + 1 < L0AB_STAGES) ? (l0BListId + 1) : 0;
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                        l0AListId = (l0AListId + 1 < L0AB_STAGES) ? (l0AListId + 1) : 0;
                    }
                }

                LayoutC layoutBlock = layoutC.GetTileLayout(MakeCoord(mAL1Actual, nActual));
                auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mAL1Round, nActual));
                MatrixCoord gmCoordC{mL1TileIdx * L1ATileShape::M, nOffset};
                auto gmTileC = gmBlockC[layoutC.GetOffset(gmCoordC)];

                if (slots == nullptr) {
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(cEvent);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(cEvent);
                }
                // The head-owned causal path accumulates only the K rows written by
                // earlier Q blocks. Its prefix boundary is aligned to this 128-row tile.
                if (enAtomic && mL1TileIdx * L1ATileShape::M < atomicRows) {
                    AscendC::SetAtomicType<float>();
                    copyL0CToGm(gmTileC, l0CTile, layoutBlock, layoutInL0C, 0b11);
                    AscendC::SetAtomicNone();
                } else {
                    copyL0CToGm(gmTileC, l0CTile, layoutBlock, layoutInL0C, 0b11);
                }
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cEvent);
                if (slots != nullptr) {
                    slots->l0CIndex = 1 - cSlot;
                }
            }
        }
    }

  protected:
    AscendC::LocalTensor<ElementA> l1ATensorList[L1A_STAGES];
    AscendC::LocalTensor<ElementB> l1BTensorList[L1B_STAGES];
    AscendC::LocalTensor<ElementA> l0ATensorList[L0AB_STAGES];
    AscendC::LocalTensor<ElementB> l0BTensorList[L0AB_STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensorList[L0C_STAGES];

    int32_t l1AEventList[L1A_STAGES];
    int32_t l1BEventList[L1B_STAGES];
    int32_t l0AEventList[L0AB_STAGES];
    int32_t l0BEventList[L0AB_STAGES];
    int32_t l0CEventList[L0C_STAGES];
    int32_t mmadSyncEventId{0};

    uint32_t l1AListId{0};
    uint32_t l0AListId{0};
    uint32_t l0BListId{0};

    TileMmad tileMmad;
    CopyGmToL1A copyGmToL1A;
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToGm copyL0CToGm;
};

} // namespace Catlass::Gemm::Block

#endif // CATLASS_GEMM_BLOCK_BLOCK_MMAD_FA_DK_HPP
