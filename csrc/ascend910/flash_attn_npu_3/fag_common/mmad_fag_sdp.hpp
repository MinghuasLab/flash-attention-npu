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

#ifndef FAG_COMMON_GEMM_BLOCK_MMAD_FAG_SDP_HPP
#define FAG_COMMON_GEMM_BLOCK_MMAD_FAG_SDP_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "../../flash_attn_npu/fag_block.h"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"

namespace Catlass::Gemm::Block {

template <uint32_t L1A_STAGES_, uint32_t L1B_STAGES_, bool ENABLE_UNIT_FLAG_, class BlockTileShape_, class L1TileShape_,
          class L0TileShape_, class AType_, class BType_, class CType_, class BiasType_, class TileCopy_,
          class TileMmad_>
struct BlockMmadFagSdp<MmadAtlasA2FagSdp<L1A_STAGES_, L1B_STAGES_, ENABLE_UNIT_FLAG_>, BlockTileShape_, L1TileShape_,
                       L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_, TileMmad_> {
  public:
    // Type Aliases
    using DispatchPolicy = MmadAtlasA2FagSdp<L1A_STAGES_, L1B_STAGES_, ENABLE_UNIT_FLAG_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using BlockTileShape = BlockTileShape_;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using ElementA = typename AType_::Element;
    using LayoutA = typename AType_::Layout; // rowMajor
    using ElementB = typename BType_::Element;
    using LayoutB = typename BType_::Layout; // columnMajor
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout; // rowMajor
    using TileMmad = TileMmad_;
    using CopyGmToL1A = typename TileCopy_::CopyGmToL1A;
    using CopyGmToL1B = typename TileCopy_::CopyGmToL1B;
    using CopyL1ToL0A = typename TileCopy_::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy_::CopyL1ToL0B;
    using CopyL0CToGm = typename TileCopy_::CopyL0CToGm;
    using ElementAccumulator =
        typename Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;
    using LayoutAInL1 = typename CopyL1ToL0A::LayoutSrc; // zN
    using LayoutBInL1 = typename CopyL1ToL0B::LayoutSrc; // nZ
    using LayoutAInL0 = typename CopyL1ToL0A::LayoutDst; // zZ
    using LayoutBInL0 = typename CopyL1ToL0B::LayoutDst; // nZ
    using LayoutCInL0 = layout::zN;

    using L1AAlignHelper = Gemm::helper::L1AlignHelper<ElementA, LayoutA>;
    using L1BAlignHelper = Gemm::helper::L1AlignHelper<ElementB, LayoutB>;

    static constexpr bool ENABLE_UNIT_FLAG = DispatchPolicy::ENABLE_UNIT_FLAG;
#ifdef FAG_DENSE_PIPE
    // D192/D256 use exactly two reduction tiles. Reuse both L0A slots across N.
    static constexpr bool CACHE_DENSE_A = true;
#else
    static constexpr bool CACHE_DENSE_A = false;
#endif
    static constexpr uint32_t L1A_STAGES = DispatchPolicy::L1A_STAGES;
    static constexpr uint32_t L1B_STAGES = DispatchPolicy::L1B_STAGES;
    static constexpr uint32_t L0_STAGES = 2;

    static constexpr uint32_t L1A_SIZE = L1TileShape::M * L1TileShape::K * sizeof(ElementA);
    static constexpr uint32_t L1B_SIZE = L1TileShape::N * L1TileShape::K * sizeof(ElementB);
    static constexpr uint32_t L0A_SIZE = ArchTag::L0A_SIZE;
    static constexpr uint32_t L0B_SIZE = ArchTag::L0B_SIZE;
    static constexpr uint32_t L0C_SIZE = ArchTag::L0C_SIZE;
    static constexpr uint32_t L0A_PINGPONG_BUF_SIZE = L0A_SIZE / L0_STAGES;
    static constexpr uint32_t L0B_PINGPONG_BUF_SIZE = L0B_SIZE / L0_STAGES;

    // Check BlockTileShape
    // ==================Todo: 待白盒校验基本块的Tiling组合=========================================
    static_assert(BlockTileShape::M == 512, "BlockM must be 512!");
    static_assert(BlockTileShape::N == 512, "BlockN must be 512!");
    static_assert((BlockTileShape::K == 64) || (BlockTileShape::K == 128) || (BlockTileShape::K == 192) ||
                      (BlockTileShape::K == 256) || (BlockTileShape::K == 512),
                  "BlockK must be in (64, 128, 192, 256, 512)!");

    // Specify FAG templates
    static constexpr bool ENABLE_A_B_FullLoad =
        std::is_same_v<BlockTileShape, L1TileShape> && (L1A_STAGES == 1) && (L1B_STAGES == 1);
    static constexpr bool ENABLE_A_TILED_B_FullLoad =
        (BlockTileShape::M > L1TileShape::M) && (BlockTileShape::N == L1TileShape::N) &&
        (BlockTileShape::K == L1TileShape::K) && (L1A_STAGES == 2) && (L1B_STAGES == 1);
    // qk=192, v=128 的 mm12：A 的 4 个 128 行条带驻留 L1A，B 按 128 列填充 512x192 L1B。
    static constexpr bool ENABLE_MLA_ALIGNED192_L1_CACHE =
        (BlockTileShape::M == 512) && (BlockTileShape::N == 512) && (BlockTileShape::K == 192) &&
        (L1TileShape::M == 128) && (L1TileShape::N == 512) && (L1TileShape::K == 192) && (L0TileShape::M == 128) &&
        (L0TileShape::N == 128) && (L0TileShape::K == 96) && (L1A_STAGES == 4) && (L1B_STAGES == 1);
    // Only the MLA slot pipeline owns all dependencies explicitly. Preserve
    // the legacy resource construction on the other GEMM paths.
    using ResourceStorage =
        std::conditional_t<ENABLE_MLA_ALIGNED192_L1_CACHE, Arch::Resource<ArchTag>*, Arch::Resource<ArchTag>>;
    ResourceStorage resource;
    static constexpr bool ENABLE_A_TILED_B_TILED =
        (BlockTileShape::M > L1TileShape::M) && (BlockTileShape::N > L1TileShape::N) &&
        (BlockTileShape::K > L1TileShape::K) && (L1A_STAGES == 2) && (L1B_STAGES == 2);
    // D=512: keep N fully resident, split K (D) by L1.K, and double-buffer A by L1.M.
    static constexpr bool ENABLE_A_TILED_B_K_TILED =
        (BlockTileShape::M > L1TileShape::M) && (BlockTileShape::N == L1TileShape::N) &&
        (BlockTileShape::K > L1TileShape::K) && (L1A_STAGES == 2) && (L1B_STAGES == 1);

    // Check Layout
    static_assert(std::is_same_v<LayoutA, layout::RowMajor>,
                  "LayoutA only support RowMajor yet!"); // A矩阵仅支持[M, K]格式
    static_assert(std::is_same_v<LayoutB, layout::ColumnMajor>,
                  "LayoutB only support ColumnMajor yet!"); // B矩阵仅支持[N, K]格式，需要在L1到L0B进行transpose
    static_assert(std::is_same_v<LayoutC, layout::RowMajor>,
                  "LayoutC only support RowMajor yet!"); // C矩阵仅支持[M, N]格式，输出需要NZ2ND

    static_assert(std::is_same_v<LayoutAInL1, layout::zN>, "LayoutAInL1 only support zN yet!");
    static_assert(std::is_same_v<LayoutBInL1, layout::nZ>, "LayoutBInL1 only support nZ yet!");
    static_assert(std::is_same_v<LayoutAInL0, layout::zZ>, "LayoutAInL0 only support zZ yet!");
    static_assert(std::is_same_v<LayoutBInL0, layout::nZ>, "LayoutBInL0 only support nZ yet!");

    // Check L1TileShape
    static_assert((L1A_SIZE * L1A_STAGES + L1B_SIZE * L1B_STAGES) <= ArchTag::L1_SIZE,
                  "L1TileShape exceeding the L1 space!");

    // Check L0TileShape
    static constexpr uint32_t L0A_TILE_SIZE = L0TileShape::M * L0TileShape::K * sizeof(ElementA);
    static constexpr uint32_t L0B_TILE_SIZE = L0TileShape::K * L0TileShape::N * sizeof(ElementB);
    static constexpr uint32_t L0C_TILE_SIZE = L0TileShape::M * L0TileShape::N * sizeof(ElementAccumulator);
    static_assert((L0A_TILE_SIZE * L0_STAGES) <= L0A_SIZE, "L0TileShape exceeding the L0A space!");
    static_assert((L0B_TILE_SIZE * L0_STAGES) <= L0B_SIZE, "L0TileShape exceeding the L0B space!");
    static_assert(L0C_TILE_SIZE <= L0C_SIZE, "L0TileShape exceeding the L0C space!");

    CATLASS_DEVICE
    BlockMmadFagSdp() : flagsReady(false) {}

    /// Construct
    CATLASS_DEVICE
    BlockMmadFagSdp(Arch::Resource<ArchTag>& ArchResource, uint32_t l1BufAddrStart = 0)
    {
        Init(ArchResource, l1BufAddrStart);
    }

    CATLASS_DEVICE
    void Init(Arch::Resource<ArchTag>& ArchResource, uint32_t l1BufAddrStart = 0)
    {
        (void)l1BufAddrStart;
        if constexpr (ENABLE_MLA_ALIGNED192_L1_CACHE) {
            resource = &ArchResource;
        } else {
            resource = ArchResource;
        }
        ClearArm();
    }

    /// Drop software event arming. Hardware events must already be quiescent.
    /// Next operator() will SetFlag again.
    CATLASS_DEVICE
    void ClearArm()
    {
        flagsReady = false;
        l1AListId = 0;
        l1BListId = 0;
        l0AListId = 0;
        l0BListId = 0;
    }

    // Drain + clear flagsReady so the next call re-arms via SetFlag.
    CATLASS_DEVICE
    void Drain()
    {
        if (flagsReady) {
            WaitFlag(true);
            flagsReady = false;
        }
    }

    CATLASS_DEVICE
    Arch::Resource<ArchTag>& GetResource()
    {
        if constexpr (ENABLE_MLA_ALIGNED192_L1_CACHE) {
            return *resource;
        } else {
            return resource;
        }
    }

    CATLASS_DEVICE
    void SetFlag(uint32_t l1BufAddrStart = 0, bool initializeFix = true, FagMlaCubeSlots* slots = nullptr)
    {
        uint32_t l1AAddrStart = l1BufAddrStart;
        uint32_t l1BAddrStart =
            slots != nullptr ? FagMlaCubeSlots::L1_B_OFFSET : l1BufAddrStart + L1A_SIZE * L1A_STAGES;
        /*
        L1A_STAGES L1B_STAGES L1AEVENT L1BEVENT
           1          1         [0]      [1]
           1          2         [0]      [1, 2]
           2          1         [0, 1]   [2]
           2          2         [0, 1]   [2, 3]
        */
        for (uint32_t i = 0; i < L1A_STAGES; i++) {
            const uint32_t offset = slots != nullptr ? (i / 2) * FagMlaCubeSlots::L1_A_SLOT_SIZE + (i % 2) * L1A_SIZE
                                                     : l1AAddrStart + L1A_SIZE * i;
            l1ATensorList[i] = GetResource().l1Buf.template GetBufferByByte<ElementA>(offset);
            l1AEventList[i] = slots != nullptr ? i / 2 : i;
        }

        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            l1BTensorList[i] = GetResource().l1Buf.template GetBufferByByte<ElementB>(l1BAddrStart + L1B_SIZE * i);
            l1BEventList[i] = slots != nullptr ? 2 : i + L1A_STAGES;
        }

        if constexpr (ENABLE_A_TILED_B_FullLoad || ENABLE_MLA_ALIGNED192_L1_CACHE || ENABLE_A_TILED_B_TILED ||
                      ENABLE_A_TILED_B_K_TILED) {
            for (uint32_t i = 0; i < L1A_STAGES; i++) {
                if (slots == nullptr) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[i]);
                }
            }
        }

        if constexpr (ENABLE_A_TILED_B_TILED || ENABLE_A_TILED_B_K_TILED) {
            // ENABLE_A_TILED_B_K_TILED: L1B is single-buffered and overwritten for
            // each K segment, so initialize the writable flags.
            for (uint32_t i = 0; i < L1B_STAGES; i++) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
            }
        }
        /*
        L0_STAGES L0AEVENT L0BEVENT
           2       [0, 1]   [2, 3]
        */
        for (uint32_t i = 0; i < L0_STAGES; i++) {
            l0ATensorList[i] = GetResource().l0ABuf.template GetBufferByByte<ElementA>(L0A_PINGPONG_BUF_SIZE * i);
            l0BTensorList[i] = GetResource().l0BBuf.template GetBufferByByte<ElementB>(L0B_PINGPONG_BUF_SIZE * i);
            l0AEventList[i] = i;
            l0BEventList[i] = i + L0_STAGES;
            if (slots == nullptr) {
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
            }
        }

        l0CTensor = GetResource().l0CBuf.template GetBufferByByte<ElementAccumulator>(0);
        if (slots == nullptr && (initializeFix || !ENABLE_MLA_ALIGNED192_L1_CACHE)) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        }
        if constexpr (ENABLE_MLA_ALIGNED192_L1_CACHE || (CACHE_DENSE_A && ENABLE_A_TILED_B_FullLoad)) {
            static_assert(2 * L0C_TILE_SIZE <= L0C_SIZE, "192/128 L0C ping/pong exceeding the L0C space!");
            l0CTensorPong = GetResource().l0CBuf.template GetBufferByByte<ElementAccumulator>(L0C_TILE_SIZE);
            if (slots == nullptr && initializeFix) {
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
            }
        }
    }

    /// Destructor
    CATLASS_DEVICE
    ~BlockMmadFagSdp() {}

    CATLASS_DEVICE
    void WaitFlag(bool drainFix = true)
    {
        if constexpr (ENABLE_A_TILED_B_FullLoad || ENABLE_MLA_ALIGNED192_L1_CACHE || ENABLE_A_TILED_B_TILED ||
                      ENABLE_A_TILED_B_K_TILED) {
            for (uint32_t i = 0; i < L1A_STAGES; i++) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[i]);
            }
        }

        if constexpr (ENABLE_A_TILED_B_TILED || ENABLE_A_TILED_B_K_TILED) {
            for (uint32_t i = 0; i < L1B_STAGES; i++) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[i]);
            }
        }

        for (uint32_t i = 0; i < L0_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[i]);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[i]);
        }

        if (drainFix || !ENABLE_MLA_ALIGNED192_L1_CACHE) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        }
        if constexpr (ENABLE_MLA_ALIGNED192_L1_CACHE || (CACHE_DENSE_A && ENABLE_A_TILED_B_FullLoad)) {
            if (drainFix) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
            }
        }
        // Match stack-object lifetime: reset pingpong cursors after a drain
        // so a later SetFlag()/call on a persistent member starts at slot 0.
        l1AListId = 0;
        l1BListId = 0;
        l0AListId = 0;
        l0BListId = 0;
    }

    /// Perform a block-scoped matrix multiply-accumulate.
    /// initializeFix/drainFix keep the short-head L0C flag handoff.
    /// sync=false: skip final WaitFlag so a follow-up call on the same object
    /// can overlap. CrossCoreSetFlag(PIPE_FIX) still requires the last call of
    /// ComputeMM1 to use sync=true. Cube1 stays stack-local (sync defaults true).
    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
                    AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
                    AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC,
                    // actualShape is the data assigned to this block; it may be a full tile or a tail tile.
                    GemmCoord const& actualShape, bool initializeFix = true, bool drainFix = true,
                    bool nzOutput = false, FagMlaCubeSlots* slots = nullptr, bool sync = true)
    {
        if (slots != nullptr) {
            SetFlag(0, initializeFix, slots);
            l0AListId = slots->l0AIndex;
            l0BListId = slots->l0BIndex;
        } else if (!flagsReady) {
            SetFlag(0, initializeFix);
            flagsReady = true;
        }
        if constexpr (ENABLE_A_B_FullLoad) {
            GemmABFullLoad(gmBlockA, layoutA, gmBlockB, layoutB, gmBlockC, layoutC, actualShape);
        } else if constexpr (ENABLE_MLA_ALIGNED192_L1_CACHE) {
            GemmMlaAligned192L1Cache(gmBlockA, layoutA, gmBlockB, layoutB, gmBlockC, layoutC, actualShape, nzOutput,
                                     slots);
        } else if constexpr (ENABLE_A_TILED_B_FullLoad) {
            GemmATiledBFullLoad(gmBlockA, layoutA, gmBlockB, layoutB, gmBlockC, layoutC, actualShape);
        } else if constexpr (ENABLE_A_TILED_B_TILED) {
            GemmATiledBTiled(gmBlockA, layoutA, gmBlockB, layoutB, gmBlockC, layoutC, actualShape);
        } else if constexpr (ENABLE_A_TILED_B_K_TILED) {
            GemmATiledBKTiled(gmBlockA, layoutA, gmBlockB, layoutB, gmBlockC, layoutC, actualShape);
        }
        if (slots != nullptr) {
            slots->l0AIndex = l0AListId;
            slots->l0BIndex = l0BListId;
        } else if (sync) {
            WaitFlag(drainFix);
            flagsReady = false;
        }
    }

    CATLASS_DEVICE
    void GemmABFullLoad(AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
                        AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
                        AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC,
                        GemmCoord const& actualShape)
    // L1A和L1B全载
    {
        // Specify single block MM size
        uint32_t actualM = actualShape.m();
        uint32_t actualN = actualShape.n();
        uint32_t actualK = actualShape.k();

        // 基本块都是block对齐的，取数据取到尾块一定是最后一次
        uint32_t MAlign = RoundUp<L1AAlignHelper::M_ALIGNED>(actualM);
        uint32_t NAlign = RoundUp<L1BAlignHelper::N_ALIGNED>(actualN);
        uint32_t KAlign = RoundUp<L1BAlignHelper::K_ALIGNED>(actualK);

        // Specify the outmost loop size
        uint32_t mL0TileCount = CeilDiv<L0TileShape::M>(MAlign);
        uint32_t nL0TileCount = CeilDiv<L0TileShape::N>(NAlign);
        uint32_t kL0TileCount = CeilDiv<L0TileShape::K>(KAlign);

        // 实际被使用的只有stride
        auto layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K);
        auto layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N);

        // Fullload L1A
        auto l1ATensor = l1ATensorList[0];
        auto layoutTileAInGM = layoutA.GetTileLayout(MakeCoord(actualM, actualK));

        copyGmToL1A(l1ATensor, gmBlockA, layoutAInL1, layoutTileAInGM);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[0]); // Notify L1A MTE2 done

        // Fullload L1B
        auto l1BTensor = l1BTensorList[0];
        auto layoutTileBInGM = layoutB.GetTileLayout(MakeCoord(actualK, actualN));

        copyGmToL1B(l1BTensor, gmBlockB, layoutBInL1, layoutTileBInGM);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[0]); // Notify L1B MTE2 done

        // Load AL0&BL0
        for (uint32_t nL0TileIdx = 0; nL0TileIdx < nL0TileCount; nL0TileIdx++) { // DDR2L0LoopN
            uint32_t nL0 = (nL0TileIdx < nL0TileCount - 1)
                               ? L0TileShape::N
                               : (NAlign - (nL0TileCount - 1) * L0TileShape::N); // nL0 for mmad
            uint32_t actualNL0 = (nL0TileIdx < nL0TileCount - 1)
                                     ? L0TileShape::N
                                     : (actualN - (nL0TileCount - 1) * L0TileShape::N); // Actual nL0 for fixpipe
            for (uint32_t mL0TileIdx = 0; mL0TileIdx < mL0TileCount; mL0TileIdx++) {    // DDR2L0LoopM
                uint32_t mL0 = (mL0TileIdx < mL0TileCount - 1)
                                   ? L0TileShape::M
                                   : (MAlign - (mL0TileCount - 1) * L0TileShape::M); // mL0 for mmad
                uint32_t actualML0 = (mL0TileIdx < mL0TileCount - 1)
                                         ? L0TileShape::M
                                         : (actualM - (mL0TileCount - 1) * L0TileShape::M); // Actual mL0 for fixpipe
                for (uint32_t kL0TileIdx = 0; kL0TileIdx < kL0TileCount; kL0TileIdx++) {    // DDR2L0LoopK
                    uint32_t kL0 = (kL0TileIdx < kL0TileCount - 1) ? L0TileShape::K
                                                                   : (KAlign - (kL0TileCount - 1) * L0TileShape::K);

                    //====================================L0A MTE1=====================================
                    // L0A Tensor
                    auto l0ATensor = l0ATensorList[l0AListId];

                    // L1A Tile Tensor
                    MatrixCoord l1ATileOffset{mL0TileIdx * L0TileShape::M, kL0TileIdx * L0TileShape::K};
                    auto l1ATile = l1ATensor[layoutAInL1.GetOffset(l1ATileOffset)];

                    // L0A Layout
                    auto layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL0, kL0);

                    // Wait for L0A MTE1 dst buffer free
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);

                    // Wait for L1A MTE2 done for the first time L0A MTE1
                    if ((mL0TileIdx == 0) && (nL0TileIdx == 0) && (kL0TileIdx == 0)) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[0]);
                    }

                    // Load the current tile from L1 to L0A
                    copyL1ToL0A(l0ATensor, l1ATile, layoutAInL0, layoutAInL1);

                    //====================================L0B MTE1=====================================
                    // L0B Tensor
                    auto l0BTensor = l0BTensorList[l0BListId];

                    // L1B Tile Tensor
                    MatrixCoord l1BTileOffset{kL0TileIdx * L0TileShape::K, nL0TileIdx * L0TileShape::N};
                    auto l1BTile = l1BTensor[layoutBInL1.GetOffset(l1BTileOffset)];

                    // L0B Layout
                    auto layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0, nL0);

                    // Wait for L0B MTE1 dst buffer free
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);

                    // Wait for L1B MTE2 done for the first time L1B MTE1
                    if ((mL0TileIdx == 0) && (nL0TileIdx == 0) && (kL0TileIdx == 0)) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[0]);
                    }

                    // Load the current tile from L1 to L0B
                    copyL1ToL0B(l0BTensor, l1BTile, layoutBInL0, layoutBInL1);

                    // Notify L0B MTE1 done, mmad can be started
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                    //====================================MMAD=========================================
                    // Wait for L0B MTE1 done
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                    // If the current tile is the first tile on the k axis, the accumulator needs to be reset to 0
                    bool initC = (kL0TileIdx == 0);

                    // Wait for MMAD dst buffer free
                    if constexpr (!ENABLE_UNIT_FLAG) {
                        if (initC) {
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                        }
                    }

                    // If the unit flag is enabled, the unit flag is set according to the calculation progress
                    uint8_t unitFlag = 0b00;
                    if constexpr (ENABLE_UNIT_FLAG) {
                        if (kL0TileIdx == kL0TileCount - 1) { // L0C ready for fixpipe
                            unitFlag = 0b11;
                        } else {
                            unitFlag = 0b10;
                        }
                    }
                    tileMmad(l0CTensor, l0ATensor, l0BTensor, mL0, nL0, kL0, initC, unitFlag);

                    // Notify mmad done, the L0A MTE1 after next can be started
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                    l0AListId = (l0AListId + 1 < L0_STAGES) ? (l0AListId + 1) : 0;

                    // Notify mmad done, the L0B MTE1 after next can be started
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                    l0BListId = (l0BListId + 1 < L0_STAGES) ? (l0BListId + 1) : 0;
                }
                //====================================Fixpipe======================================
                // CGM Tile Tensor
                MatrixCoord CGMTileOffset{mL0TileIdx * L0TileShape::M, nL0TileIdx * L0TileShape::N};
                auto gmCTile = gmBlockC[layoutC.GetOffset(CGMTileOffset)];

                // CGM Tile Layout
                auto layoutTileCInGM = layoutC.GetTileLayout(MakeCoord(actualML0, actualNL0));

                // L0C Layout
                auto layoutCInL0 = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL0, nL0));

                if constexpr (!ENABLE_UNIT_FLAG) {
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                    copyL0CToGm(gmCTile, l0CTensor, layoutTileCInGM, layoutCInL0);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                } else {
                    copyL0CToGm(gmCTile, l0CTensor, layoutTileCInGM, layoutCInL0, 0b11);
                }
            }
        }
    }

    CATLASS_DEVICE
    void GemmMlaAligned192L1Cache(AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
                                  AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
                                  AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC,
                                  GemmCoord const& actualShape, bool nzOutput, FagMlaCubeSlots* slots)
    // MLA mm12 的 Aligned192 风格搬运：n 维 128 列 B 块先行驻留 L1，
    // m 维 128 行 A 条带只在 n==0 时加载一次，后续 n 块直接复用。
    {
        static_assert(2 * L1A_SIZE <= FagMlaCubeSlots::L1_A_SLOT_SIZE);
        static_assert(L1B_SIZE <= FagMlaCubeSlots::L1_B_OFFSET);
        uint32_t actualM = actualShape.m();
        uint32_t actualN = actualShape.n();
        uint32_t actualK = actualShape.k(); // Q/K 为192；V/dY 仍按128走尾块

        uint32_t MAlign = RoundUp<L1AAlignHelper::M_ALIGNED>(actualM);
        uint32_t NAlign = RoundUp<L1BAlignHelper::N_ALIGNED>(actualN);
        uint32_t KAlign = RoundUp<L1BAlignHelper::K_ALIGNED>(actualK);

        uint32_t mL0TileCount = CeilDiv<L0TileShape::M>(MAlign);
        uint32_t nL0TileCount = CeilDiv<L0TileShape::N>(NAlign);
        // dP has K=128: a single tile fits the existing 32 KiB L0A/B slots.
        // The NZ path uses one K tile for Dv128 even on full Q/KV blocks.
        static_assert(128 * 128 * sizeof(ElementA) <= L0A_PINGPONG_BUF_SIZE);
        static_assert(128 * 128 * sizeof(ElementB) <= L0B_PINGPONG_BUF_SIZE);
        uint32_t kTileSize = actualK == 128 && (slots != nullptr || nzOutput || (actualM <= 128 && actualN <= 256))
                                 ? 128
                                 : L0TileShape::K;
        uint32_t kL0TileCount = (KAlign + kTileSize - 1) / kTileSize;

        auto layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K);
        auto layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N);

        // L0C ping/pong：按输出 tile 交替，fixpipe(tile i) 与 MMA(tile i+1) 重叠。
        uint32_t l0CListId = slots != nullptr ? slots->l0CIndex : 0;

        const uint32_t mTilesPerSlice = slots != nullptr || nzOutput ? 2 : mL0TileCount;
        for (uint32_t mBegin = 0; mBegin < mL0TileCount; mBegin += mTilesPerSlice) {
            const uint32_t nextSlice = mBegin + mTilesPerSlice;
            const uint32_t mEnd = nextSlice < mL0TileCount ? nextSlice : mL0TileCount;
            for (uint32_t nL0TileIdx = 0; nL0TileIdx < nL0TileCount; nL0TileIdx++) {
                uint32_t nL0 =
                    (nL0TileIdx < nL0TileCount - 1) ? L0TileShape::N : (NAlign - (nL0TileCount - 1) * L0TileShape::N);
                uint32_t actualNL0 =
                    (nL0TileIdx < nL0TileCount - 1) ? L0TileShape::N : (actualN - (nL0TileCount - 1) * L0TileShape::N);

                for (uint32_t mL0TileIdx = mBegin; mL0TileIdx < mEnd; ++mL0TileIdx) {
                    if (nL0TileIdx == 0) {
                        const uint32_t mOffset = mL0TileIdx * L0TileShape::M;
                        const uint32_t rows = mL0TileIdx + 1 < mL0TileCount ? L0TileShape::M : actualM - mOffset;
                        MatrixCoord aOffset{mOffset, 0};
                        auto gmATile = gmBlockA[layoutA.GetOffset(aOffset)];
                        auto layoutTileAInGM = layoutA.GetTileLayout(MakeCoord(rows, actualK));
                        if (slots == nullptr || mL0TileIdx == mBegin) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[mL0TileIdx]);
                        }
                        copyGmToL1A(l1ATensorList[mL0TileIdx], gmATile, layoutAInL1, layoutTileAInGM);
                    }

                    const bool loadB = mBegin == 0 && mL0TileIdx == mBegin;
                    if (loadB) {
                        if (slots != nullptr && nL0TileIdx == 0) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[0]);
                        }
                        // B(K/V) remains resident across Q slices.
                        MatrixCoord BGMTileOffset{0, nL0TileIdx * L0TileShape::N};
                        auto gmBTile = gmBlockB[layoutB.GetOffset(BGMTileOffset)];
                        auto layoutTileBInGM = layoutB.GetTileLayout(MakeCoord(actualK, actualNL0));
                        MatrixCoord l1BTileOffset{0, nL0TileIdx * L0TileShape::N};
                        auto l1BTile = l1BTensorList[0][layoutBInL1.GetOffset(l1BTileOffset)];
                        copyGmToL1B(l1BTile, gmBTile, layoutBInL1, layoutTileBInGM);
                    }
                    if (nL0TileIdx == 0 || loadB) {
                        const int32_t ready = l1AEventList[mL0TileIdx];
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ready);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ready);
                    }

                    uint32_t mL0 = (mL0TileIdx < mL0TileCount - 1) ? L0TileShape::M
                                                                   : (MAlign - (mL0TileCount - 1) * L0TileShape::M);
                    uint32_t actualML0 = (mL0TileIdx < mL0TileCount - 1)
                                             ? L0TileShape::M
                                             : (actualM - (mL0TileCount - 1) * L0TileShape::M);
                    uint32_t l1ASlot = mL0TileIdx;
                    auto l1ATensor = l1ATensorList[l1ASlot];
                    auto l0CTile = (l0CListId == 0) ? l0CTensor : l0CTensorPong;
                    const int32_t l0CEventId = (l0CListId == 0) ? EVENT_ID0 : EVENT_ID1;

                    for (uint32_t kL0TileIdx = 0; kL0TileIdx < kL0TileCount; kL0TileIdx++) {
                        uint32_t kL0 =
                            (kL0TileIdx < kL0TileCount - 1) ? kTileSize : (KAlign - (kL0TileCount - 1) * kTileSize);

                        auto l0ATensor = l0ATensorList[l0AListId];
                        MatrixCoord l1ATileOffset{0, kL0TileIdx * kTileSize};
                        auto l1ATile = l1ATensor[layoutAInL1.GetOffset(l1ATileOffset)];
                        auto layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL0, kL0);
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                        copyL1ToL0A(l0ATensor, l1ATile, layoutAInL0, layoutAInL1);
                        if (nL0TileIdx == nL0TileCount - 1 && kL0TileIdx == kL0TileCount - 1 &&
                            (slots == nullptr || mL0TileIdx + 1 == mEnd)) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1ASlot]);
                        }

                        auto l0BTensor = l0BTensorList[l0BListId];
                        MatrixCoord l1BOffset{kL0TileIdx * kTileSize, nL0TileIdx * L0TileShape::N};
                        auto l1BTileForL0 = l1BTensorList[0][layoutBInL1.GetOffset(l1BOffset)];
                        auto layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0, nL0);
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                        copyL1ToL0B(l0BTensor, l1BTileForL0, layoutBInL0, layoutBInL1);
                        if (slots != nullptr && mL0TileIdx + 1 == mL0TileCount && nL0TileIdx + 1 == nL0TileCount &&
                            kL0TileIdx + 1 == kL0TileCount) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[0]);
                        }

                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                        bool initC = (kL0TileIdx == 0);
                        if (initC) {
                            // WAR：本 L0C buffer 上一个 tile 的 fixpipe 读完才能重写
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventId);
                        }

                        uint8_t unitFlag = 0b00;
                        if constexpr (ENABLE_UNIT_FLAG) {
                            unitFlag = (kL0TileIdx == kL0TileCount - 1) ? 0b11 : 0b10;
                        }
                        if (slots != nullptr) {
                            slots->Mmad(l0CTile, l0ATensor, l0BTensor, mL0, nL0, kL0, initC, unitFlag, l0CListId);
                        } else {
                            tileMmad(l0CTile, l0ATensor, l0BTensor, mL0, nL0, kL0, initC, unitFlag);
                        }

                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                        l0AListId = (l0AListId + 1 < L0_STAGES) ? (l0AListId + 1) : 0;
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                        l0BListId = (l0BListId + 1 < L0_STAGES) ? (l0BListId + 1) : 0;
                    }

                    MatrixCoord CGMTileOffset{mL0TileIdx * L0TileShape::M, nL0TileIdx * L0TileShape::N};
                    auto gmCTile = gmBlockC[layoutC.GetOffset(CGMTileOffset)];
                    auto layoutTileCInGM = layoutC.GetTileLayout(MakeCoord(actualML0, actualNL0));
                    auto layoutCInL0 = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL0, nL0));
                    if constexpr (!ENABLE_UNIT_FLAG) {
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0CEventId);
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0CEventId);
                        if (nzOutput) {
                            StoreMm12Nz(gmBlockC, l0CTile, CGMTileOffset, actualM, actualML0, nL0, mL0, 0);
                        } else {
                            copyL0CToGm(gmCTile, l0CTile, layoutTileCInGM, layoutCInL0);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventId);
                    } else {
                        if (nzOutput) {
                            StoreMm12Nz(gmBlockC, l0CTile, CGMTileOffset, actualM, actualML0, nL0, mL0, 0b11);
                        } else {
                            copyL0CToGm(gmCTile, l0CTile, layoutTileCInGM, layoutCInL0, 0b11);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventId);
                    }
                    l0CListId = 1 - l0CListId;
                }
            }
        }
        if (slots != nullptr) {
            slots->l0CIndex = l0CListId;
        }
    }

    CATLASS_DEVICE
    void StoreMm12Nz(AscendC::GlobalTensor<ElementC> dst, AscendC::LocalTensor<ElementC> src, MatrixCoord offset,
                     uint32_t rows, uint32_t tileRows, uint32_t tileCols, uint32_t sourceStride, uint8_t unitFlag)
    {
        constexpr uint32_t c0 = 16;
        constexpr uint32_t elementsPerBlock = 32 / sizeof(ElementC);
        const uint32_t rowStride = (rows + c0 - 1) / c0 * c0;
        AscendC::FixpipeParamsV220 params;
        params.mSize = tileRows;
        params.nSize = tileCols;
        params.srcStride = sourceStride;
        params.dstStride = rowStride * c0 / elementsPerBlock;
        params.quantPre = QuantMode_t::NoQuant;
        params.unitFlag = unitFlag;
        AscendC::Fixpipe<ElementC, ElementC, AscendC::CFG_NZ>(dst[offset.row() * c0 + offset.column() * rowStride], src,
                                                              params);
    }

    CATLASS_DEVICE
    void GemmATiledBFullLoad(AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
                             AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
                             AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC,
                             GemmCoord const& actualShape)
    // L1A切块 L1B全载
    {
        // Specify single block MM size
        // actual means original shape in GM which may not be block aligned
        uint32_t actualM = actualShape.m();
        uint32_t actualN = actualShape.n();
        uint32_t actualK = actualShape.k();

        // 基本块都是block对齐的，取数据取到尾块一定是最后一次
        uint32_t MAlign = RoundUp<L1AAlignHelper::M_ALIGNED>(actualM);
        uint32_t NAlign = RoundUp<L1BAlignHelper::N_ALIGNED>(actualN);
        uint32_t KAlign = RoundUp<L1BAlignHelper::K_ALIGNED>(actualK);

        // Specify the outmost loop size
        uint32_t mL0TileCount = CeilDiv<L0TileShape::M>(MAlign);
        uint32_t nL0TileCount = CeilDiv<L0TileShape::N>(NAlign);
        uint32_t kL0TileCount = CeilDiv<L0TileShape::K>(KAlign);

        // 实际被使用的只有stride
        auto layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K);
        auto layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N);

        // Fullload L1B
        auto l1BTensor = l1BTensorList[0];
        auto layoutTileBInGM = layoutB.GetTileLayout(MakeCoord(actualK, actualN));

        copyGmToL1B(l1BTensor, gmBlockB, layoutBInL1, layoutTileBInGM);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[0]); // notify L1B MTE2 done

        static_assert(!CACHE_DENSE_A || (L0_STAGES == 2 && ENABLE_UNIT_FLAG));
        uint32_t outSlot = 0;
        for (uint32_t mL0TileIdx = 0; mL0TileIdx < mL0TileCount; mL0TileIdx++) { // DDR2L1LoopM
            uint32_t mL0 = (mL0TileIdx < mL0TileCount - 1)
                               ? L0TileShape::M
                               : (MAlign - (mL0TileCount - 1) * L0TileShape::M); // mL0 for MTE2 dst
            uint32_t actualML0 = (mL0TileIdx < mL0TileCount - 1)
                                     ? L0TileShape::M
                                     : (actualM - (mL0TileCount - 1) * L0TileShape::M); // actual mL0 for MTE2 src
            //====================================L1A MTE2=====================================
            // L1A Tensor
            auto l1ATensor = l1ATensorList[l1AListId];

            // AGM Tile Tensor
            MatrixCoord AGMTileOffset{mL0TileIdx * L0TileShape::M, 0};
            auto gmATile = gmBlockA[layoutA.GetOffset(AGMTileOffset)];

            // AGM Tile Layout
            auto layoutTileAInGM = layoutA.GetTileLayout(MakeCoord(actualML0, actualK));

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(
                l1AEventList[l1AListId]); // Wait for L1A MTE2 dst buffer free
            copyGmToL1A(l1ATensor, gmATile, layoutAInL1, layoutTileAInGM);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]); // Notify L1A MTE2 done

            for (uint32_t nL0TileIdx = 0; nL0TileIdx < nL0TileCount; nL0TileIdx++) {
                uint32_t nL0 = (nL0TileIdx < nL0TileCount - 1)
                                   ? L0TileShape::N
                                   : (NAlign - (nL0TileCount - 1) * L0TileShape::N); // nL0 for mmad
                uint32_t actualNL0 = (nL0TileIdx < nL0TileCount - 1)
                                         ? L0TileShape::N
                                         : (actualN - (nL0TileCount - 1) * L0TileShape::N); // Actual nL0 for fixpipe
                auto outTile = outSlot == 0 ? l0CTensor : l0CTensorPong;
                const auto outEvent = outSlot == 0 ? EVENT_ID0 : EVENT_ID1;
                for (uint32_t kL0TileIdx = 0; kL0TileIdx < kL0TileCount; kL0TileIdx++) {
                    uint32_t kL0 = (kL0TileIdx < kL0TileCount - 1)
                                       ? L0TileShape::K
                                       : (KAlign - (kL0TileCount - 1) * L0TileShape::K); // kL0 for mmad
                    //====================================L0A MTE1=====================================
                    // L0A Tensor
                    auto l0ATensor = l0ATensorList[l0AListId];

                    // L1A Tile Tensor
                    MatrixCoord l1ATileOffset{0, kL0TileIdx * L0TileShape::K};
                    auto l1ATile = l1ATensor[layoutAInL1.GetOffset(l1ATileOffset)];

                    // L0A Layout
                    auto layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL0, kL0);

                    // Wait for L0A MTE1 dst buffer free
                    if (!CACHE_DENSE_A || nL0TileIdx == 0) {
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);

                        // Wait for L1A MTE2 done for the first time L0A MTE1
                        if ((nL0TileIdx == 0) && (kL0TileIdx == 0)) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
                        }

                        // Load the current tile from L1 to L0A
                        copyL1ToL0A(l0ATensor, l1ATile, layoutAInL0, layoutAInL1);

                        // Notify L0A MTE1 src buffer free, the L1A MTE2 after next can be started
                        if ((CACHE_DENSE_A || nL0TileIdx + 1 == nL0TileCount) && kL0TileIdx + 1 == kL0TileCount) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
                        }

                        //====================================L0B MTE1=====================================
                        // L0B Tensor
                    }
                    auto l0BTensor = l0BTensorList[l0BListId];

                    // L1B Tile Tensor
                    MatrixCoord l1BTileOffset{kL0TileIdx * L0TileShape::K, nL0TileIdx * L0TileShape::N};
                    auto l1BTile = l1BTensor[layoutBInL1.GetOffset(l1BTileOffset)];

                    // L0B Layout
                    auto layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0, nL0);

                    // Wait for L0B MTE1 dst buffer free
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);

                    // Wait for L1B MTE2 done for the first time L1B MTE1
                    if ((mL0TileIdx == 0) && (nL0TileIdx == 0) && (kL0TileIdx == 0)) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[0]);
                    }

                    // Load the current tile from L1 to L0B
                    copyL1ToL0B(l0BTensor, l1BTile, layoutBInL0, layoutBInL1);

                    // Notify L0B MTE1 done, mmad can be started
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                    //====================================MMAD=========================================
                    // Wait for L0B MTE1 done
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                    // If the current tile is the first tile on the k axis, the accumulator needs to be reset to 0
                    bool initC = (kL0TileIdx == 0);

                    // Wait for MMAD dst buffer free
                    if constexpr (CACHE_DENSE_A || !ENABLE_UNIT_FLAG) {
                        if (initC) {
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(outEvent);
                        }
                    }

                    // If the unit flag is enabled, the unit flag is set according to the calculation progress
                    uint8_t unitFlag = 0b00;
                    if constexpr (ENABLE_UNIT_FLAG) {
                        if (kL0TileIdx == kL0TileCount - 1) { // L0C ready for fixpipe
                            unitFlag = 0b11;
                        } else {
                            unitFlag = 0b10;
                        }
                    }
                    tileMmad(outTile, l0ATensor, l0BTensor, mL0, nL0, kL0, initC, unitFlag);

                    // Notify mmad done, the L0A MTE1 after next can be started
                    if (!CACHE_DENSE_A || nL0TileIdx + 1 == nL0TileCount) {
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                    }
                    l0AListId = (l0AListId + 1 < L0_STAGES) ? (l0AListId + 1) : 0;

                    // Notify mmad done, the L0B MTE1 after next can be started
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                    l0BListId = (l0BListId + 1 < L0_STAGES) ? (l0BListId + 1) : 0;
                }

                //====================================Fixpipe======================================
                // CGM Tile Tensor
                MatrixCoord CGMTileOffset{mL0TileIdx * L0TileShape::M, nL0TileIdx * L0TileShape::N};
                auto gmCTile = gmBlockC[layoutC.GetOffset(CGMTileOffset)];

                // CGM Tile Layout
                auto layoutTileCInGM = layoutC.GetTileLayout(MakeCoord(actualML0, actualNL0));

                // L0C Layout
                auto layoutCInL0 = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL0, nL0));

                if constexpr (!ENABLE_UNIT_FLAG) {
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                    copyL0CToGm(gmCTile, l0CTensor, layoutTileCInGM, layoutCInL0);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(outEvent);
                } else {
                    copyL0CToGm(gmCTile, outTile, layoutTileCInGM, layoutCInL0, 0b11);
                    if constexpr (CACHE_DENSE_A) {
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(outEvent);
                        outSlot = 1 - outSlot;
                    }
                }
            }
            l1AListId = (l1AListId + 1 < L1A_STAGES) ? (l1AListId + 1) : 0;
        }
    }

    CATLASS_DEVICE
    void GemmATiledBTiled(AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
                          AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
                          AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC,
                          GemmCoord const& actualShape)
    // L1A切块 L1B切块
    {
        // Specify single block MM size
        uint32_t actualM = actualShape.m();
        uint32_t actualN = actualShape.n();
        uint32_t actualK = actualShape.k();

        // 基本块都是block对齐的，取数据取到尾块一定是最后一次
        uint32_t MAlign = RoundUp<L1AAlignHelper::M_ALIGNED>(actualM);
        uint32_t NAlign = RoundUp<L1BAlignHelper::N_ALIGNED>(actualN);
        uint32_t KAlign = RoundUp<L1BAlignHelper::K_ALIGNED>(actualK);

        // Specify the outmost loop size
        uint32_t mL0TileCount = CeilDiv<L0TileShape::M>(MAlign);
        uint32_t nL0TileCount = CeilDiv<L0TileShape::N>(NAlign);
        uint32_t kL0TileCount = CeilDiv<L0TileShape::K>(KAlign);

        // 实际被使用的只有stride
        auto layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K);
        auto layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N);

        for (uint32_t nL0TileIdx = 0; nL0TileIdx < nL0TileCount; nL0TileIdx++) { // DDR2L1LoopN
            uint32_t nL0 = (nL0TileIdx < nL0TileCount - 1)
                               ? L0TileShape::N
                               : (NAlign - (nL0TileCount - 1) * L0TileShape::N); // nL0 for MTE2 dst
            uint32_t actualNL0 = (nL0TileIdx < nL0TileCount - 1)
                                     ? L0TileShape::N
                                     : (actualN - (nL0TileCount - 1) * L0TileShape::N); // actual nL0 for MTE2 src
            for (uint32_t mL0TileIdx = 0; mL0TileIdx < mL0TileCount; mL0TileIdx++) {    // DDR2L1LoopM
                uint32_t mL0 = (mL0TileIdx < mL0TileCount - 1)
                                   ? L0TileShape::M
                                   : (MAlign - (mL0TileCount - 1) * L0TileShape::M); // mL0 for MTE2 dst
                uint32_t actualML0 = (mL0TileIdx < mL0TileCount - 1)
                                         ? L0TileShape::M
                                         : (actualM - (mL0TileCount - 1) * L0TileShape::M); // actual mL0 for MTE2 src
                for (uint32_t kL0TileIdx = 0; kL0TileIdx < kL0TileCount; kL0TileIdx++) {
                    uint32_t kL0 = (kL0TileIdx < kL0TileCount - 1)
                                       ? L0TileShape::K
                                       : (KAlign - (kL0TileCount - 1) * L0TileShape::K); // kL0 for MTE2 dst
                    uint32_t actualKL0 =
                        (kL0TileIdx < kL0TileCount - 1)
                            ? L0TileShape::K
                            : (actualK - (kL0TileCount - 1) * L0TileShape::K); // actual kL0 for MTE2 src

                    //====================================L1A MTE2=====================================
                    // L1A Tensor
                    auto l1ATensor = l1ATensorList[l1AListId];

                    // AGM Tile Tensor
                    MatrixCoord AGMTileOffset{mL0TileIdx * L0TileShape::M, kL0TileIdx * L0TileShape::K};
                    auto gmATile = gmBlockA[layoutA.GetOffset(AGMTileOffset)];

                    // AGM Tile Layout
                    auto layoutTileAInGM = layoutA.GetTileLayout(MakeCoord(actualML0, actualKL0));

                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(
                        l1AEventList[l1AListId]); // Wait for L1A MTE2 dst buffer free
                    copyGmToL1A(l1ATensor, gmATile, layoutAInL1, layoutTileAInGM);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]); // Notify L1A MTE2 done

                    //====================================L1B MTE2=====================================
                    // L1B Tensor
                    auto l1BTensor = l1BTensorList[l1BListId];

                    // BGM Tile Tensor
                    MatrixCoord BGMTileOffset{kL0TileIdx * L0TileShape::K, nL0TileIdx * L0TileShape::N};
                    auto gmBTile = gmBlockB[layoutB.GetOffset(BGMTileOffset)];

                    // BGM Tile Layout
                    auto layoutTileBInGM = layoutB.GetTileLayout(MakeCoord(actualKL0, actualNL0));

                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(
                        l1BEventList[l1BListId]); // Wait for L1B MTE2 dst buffer free
                    copyGmToL1B(l1BTensor, gmBTile, layoutBInL1, layoutTileBInGM);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]); // Notify L1B MTE2 done

                    //====================================L0A MTE1=====================================
                    // L0A Tensor
                    auto l0ATensor = l0ATensorList[l0AListId];

                    // L0A Layout
                    auto layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL0, kL0);

                    // Wait for L0A MTE1 dst buffer free
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);

                    // Wait for L1A MTE2 done
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);

                    // Load the current tile from L1 to L0A
                    copyL1ToL0A(l0ATensor, l1ATensor, layoutAInL0, layoutAInL1);

                    // Notify L0A MTE1 src buffer free
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);

                    //====================================L0B MTE1=====================================
                    // L0B Layout
                    auto layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0, nL0);
                    // L0B Tensor
                    auto l0BTensor = l0BTensorList[l0BListId];

                    // Wait for L0B MTE1 dst buffer free
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);

                    // Wait for L1B MTE2 done
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[l1BListId]);

                    // Load the current tile from L1 to L0B
                    copyL1ToL0B(l0BTensor, l1BTensor, layoutBInL0, layoutBInL1);

                    // Notify L0B MTE1 src buffer free
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[l1BListId]);

                    // Notify L0B MTE1 done, mmad can be started
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                    //====================================MMAD=========================================
                    // L0C Layout
                    auto layoutCInL0 = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL0, nL0));

                    // Wait for L0B MTE1 done
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                    // If the current tile is the first tile on the k axis, the accumulator needs to be reset to 0
                    bool initC = (kL0TileIdx == 0);

                    // Wait for MMAD dst buffer free
                    if constexpr (!ENABLE_UNIT_FLAG) {
                        if (initC) {
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                        }
                    }

                    // If the unit flag is enabled, the unit flag is set according to the calculation progress
                    uint8_t unitFlag = 0b00;
                    if constexpr (ENABLE_UNIT_FLAG) {
                        if (kL0TileIdx == kL0TileCount - 1) { // L0C ready for fixpipe
                            unitFlag = 0b11;
                        } else {
                            unitFlag = 0b10;
                        }
                    }
                    tileMmad(l0CTensor, l0ATensor, l0BTensor, mL0, nL0, kL0, initC, unitFlag);

                    // Notify mmad done, the L0A MTE1 after next can be started
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);

                    // Notify mmad done, the L0B MTE1 after next can be started
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);

                    l0AListId = (l0AListId + 1 < L0_STAGES) ? (l0AListId + 1) : 0;
                    l0BListId = (l0BListId + 1 < L0_STAGES) ? (l0BListId + 1) : 0;
                    l1AListId = (l1AListId + 1 < L1A_STAGES) ? (l1AListId + 1) : 0;
                    l1BListId = (l1BListId + 1 < L1B_STAGES) ? (l1BListId + 1) : 0;
                }

                //====================================Fixpipe======================================
                // CGM Tile Tensor
                MatrixCoord CGMTileOffset{mL0TileIdx * L0TileShape::M, nL0TileIdx * L0TileShape::N};
                auto gmCTile = gmBlockC[layoutC.GetOffset(CGMTileOffset)];

                // CGM Tile Layout
                auto layoutTileCInGM = layoutC.GetTileLayout(MakeCoord(actualML0, actualNL0));

                // L0C Layout
                auto layoutCInL0 = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL0, nL0));

                if constexpr (!ENABLE_UNIT_FLAG) {
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                    copyL0CToGm(gmCTile, l0CTensor, layoutTileCInGM, layoutCInL0);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                } else {
                    copyL0CToGm(gmCTile, l0CTensor, layoutTileCInGM, layoutCInL0, 0b11);
                }
            }
        }
    }

    CATLASS_DEVICE
    void GemmATiledBKTiled(AscendC::GlobalTensor<ElementA> const& gmBlockA, LayoutA const& layoutA,
                           AscendC::GlobalTensor<ElementB> const& gmBlockB, LayoutB const& layoutB,
                           AscendC::GlobalTensor<ElementC> const& gmBlockC, LayoutC const& layoutC,
                           GemmCoord const& actualShape)
    // D=512: keep N fully resident, split K (D) by L1TileShape::K with a
    // single overwrite buffer, and double-buffer L1A by L1TileShape::M.
    {
        // Specify single block MM size
        // actual means original shape in GM which may not be block aligned
        uint32_t actualM = actualShape.m();
        uint32_t actualN = actualShape.n();
        uint32_t actualK = actualShape.k();

        // Full tiles are block-aligned; a tail tile is always the final tile.
        uint32_t MAlign = RoundUp<L1AAlignHelper::M_ALIGNED>(actualM);
        uint32_t NAlign = RoundUp<L1BAlignHelper::N_ALIGNED>(actualN);
        uint32_t KAlign = RoundUp<L1BAlignHelper::K_ALIGNED>(actualK);

        // Count K (D) segments by L1.K, M segments by L1.M, and N tiles by L0.
        uint32_t dTileCount = CeilDiv<L1TileShape::K>(KAlign);
        uint32_t mL1TileCount = CeilDiv<L1TileShape::M>(MAlign);
        uint32_t nL0TileCount = CeilDiv<L0TileShape::N>(NAlign);

        // Only the stride is used; the L1 layout follows L1TileShape rather than actualK.
        auto layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K);
        auto layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N);

        for (uint32_t dTileIdx = 0; dTileIdx < dTileCount; dTileIdx++) { // DDR2L1LoopK(D)
            uint32_t dBegin = dTileIdx * L1TileShape::K;
            uint32_t dAct = (dTileIdx < dTileCount - 1)
                                ? L1TileShape::K
                                : (actualK - dTileIdx * L1TileShape::K); // actual length of this K segment
            uint32_t dActAlign = RoundUp<L1BAlignHelper::K_ALIGNED>(dAct);
            uint32_t kL0TileCount = CeilDiv<L0TileShape::K>(dActAlign); // L0 K-tile count in this K segment

            //====================================L1B MTE2=====================================
            // Overwrite the same L1B buffer with this K segment across the full N range.
            auto l1BTensor = l1BTensorList[0];

            // BGM Tile Tensor
            MatrixCoord BGMTileOffset{dBegin, 0};
            auto gmBTile = gmBlockB[layoutB.GetOffset(BGMTileOffset)];

            // BGM Tile Layout
            auto layoutTileBInGM = layoutB.GetTileLayout(MakeCoord(dAct, actualN));

            // Before overwriting, wait for all L1->L0B (MTE1) consumers of the
            // previous K segment; the first segment consumes the preset flag.
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[0]);
            copyGmToL1B(l1BTensor, gmBTile, layoutBInL1, layoutTileBInGM);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[0]); // notify L1B MTE2 done

            for (uint32_t mL1TileIdx = 0; mL1TileIdx < mL1TileCount; mL1TileIdx++) { // DDR2L1LoopM
                uint32_t mL1Act = (mL1TileIdx < mL1TileCount - 1)
                                      ? L1TileShape::M
                                      : (actualM - mL1TileIdx * L1TileShape::M); // actual length of this M segment
                uint32_t mL1Align = RoundUp<L1AAlignHelper::M_ALIGNED>(mL1Act);
                uint32_t mL0TileCount = CeilDiv<L0TileShape::M>(mL1Align); // L0 M-tile count in this M segment

                //====================================L1A MTE2=====================================
                // L1A Tensor
                auto l1ATensor = l1ATensorList[l1AListId];

                // AGM Tile Tensor
                MatrixCoord AGMTileOffset{mL1TileIdx * L1TileShape::M, dBegin};
                auto gmATile = gmBlockA[layoutA.GetOffset(AGMTileOffset)];

                // AGM Tile Layout
                auto layoutTileAInGM = layoutA.GetTileLayout(MakeCoord(mL1Act, dAct));

                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(
                    l1AEventList[l1AListId]); // Wait for L1A MTE2 dst buffer free
                copyGmToL1A(l1ATensor, gmATile, layoutAInL1, layoutTileAInGM);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]); // Notify L1A MTE2 done

                for (uint32_t mL0TileIdx = 0; mL0TileIdx < mL0TileCount; mL0TileIdx++) {
                    uint32_t mL0 = (mL0TileIdx < mL0TileCount - 1)
                                       ? L0TileShape::M
                                       : (mL1Align - (mL0TileCount - 1) * L0TileShape::M); // mL0 for mmad
                    uint32_t actualML0 = (mL0TileIdx < mL0TileCount - 1)
                                             ? L0TileShape::M
                                             : (mL1Act - (mL0TileCount - 1) * L0TileShape::M); // Actual mL0 for fixpipe
                    for (uint32_t nL0TileIdx = 0; nL0TileIdx < nL0TileCount; nL0TileIdx++) {
                        uint32_t nL0 = (nL0TileIdx < nL0TileCount - 1)
                                           ? L0TileShape::N
                                           : (NAlign - (nL0TileCount - 1) * L0TileShape::N); // nL0 for mmad
                        uint32_t actualNL0 =
                            (nL0TileIdx < nL0TileCount - 1)
                                ? L0TileShape::N
                                : (actualN - (nL0TileCount - 1) * L0TileShape::N); // Actual nL0 for fixpipe
                        for (uint32_t kL0TileIdx = 0; kL0TileIdx < kL0TileCount; kL0TileIdx++) {
                            uint32_t kL0 = (kL0TileIdx < kL0TileCount - 1)
                                               ? L0TileShape::K
                                               : (dActAlign - (kL0TileCount - 1) * L0TileShape::K); // kL0 for mmad
                            //====================================L0A MTE1=====================================
                            // L0A Tensor
                            auto l0ATensor = l0ATensorList[l0AListId];

                            // L1A Tile Tensor
                            MatrixCoord l1ATileOffset{mL0TileIdx * L0TileShape::M, kL0TileIdx * L0TileShape::K};
                            auto l1ATile = l1ATensor[layoutAInL1.GetOffset(l1ATileOffset)];

                            // L0A Layout
                            auto layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL0, kL0);

                            // Wait for L0A MTE1 dst buffer free
                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);

                            // Wait for L1A MTE2 done for the first time L0A MTE1
                            if ((mL0TileIdx == 0) && (nL0TileIdx == 0) && (kL0TileIdx == 0)) {
                                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventList[l1AListId]);
                            }

                            // Load the current tile from L1 to L0A
                            copyL1ToL0A(l0ATensor, l1ATile, layoutAInL0, layoutAInL1);

                            // Notify L0A MTE1 src buffer free, the L1A MTE2 after next can be started
                            if ((mL0TileIdx == mL0TileCount - 1) && (nL0TileIdx == nL0TileCount - 1) &&
                                (kL0TileIdx == kL0TileCount - 1)) {
                                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventList[l1AListId]);
                            }

                            //====================================L0B MTE1=====================================
                            // L0B Tensor
                            auto l0BTensor = l0BTensorList[l0BListId];

                            // L1B Tile Tensor
                            MatrixCoord l1BTileOffset{kL0TileIdx * L0TileShape::K, nL0TileIdx * L0TileShape::N};
                            auto l1BTile = l1BTensor[layoutBInL1.GetOffset(l1BTileOffset)];

                            // L0B Layout
                            auto layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0, nL0);

                            // Wait for L0B MTE1 dst buffer free
                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);

                            // Wait for L1B MTE2 done for the first time L1B MTE1
                            if ((mL1TileIdx == 0) && (mL0TileIdx == 0) && (nL0TileIdx == 0) && (kL0TileIdx == 0)) {
                                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventList[0]);
                            }

                            // Load the current tile from L1 to L0B
                            copyL1ToL0B(l0BTensor, l1BTile, layoutBInL0, layoutBInL1);

                            // After the last L1B consumer for this K segment, allow
                            // the next K segment to overwrite the same L1B buffer.
                            if ((mL1TileIdx == mL1TileCount - 1) && (mL0TileIdx == mL0TileCount - 1) &&
                                (nL0TileIdx == nL0TileCount - 1) && (kL0TileIdx == kL0TileCount - 1)) {
                                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventList[0]);
                            }

                            // Notify L0B MTE1 done, mmad can be started
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                            //====================================MMAD=========================================
                            // Wait for L0B MTE1 done
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

                            // If the current tile is the first tile on the k axis, the accumulator needs to be reset to 0
                            bool initC = (kL0TileIdx == 0);

                            // Wait for MMAD dst buffer free
                            if constexpr (!ENABLE_UNIT_FLAG) {
                                if (initC) {
                                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                                }
                            }

                            // If the unit flag is enabled, the unit flag is set according to the calculation progress
                            uint8_t unitFlag = 0b00;
                            if constexpr (ENABLE_UNIT_FLAG) {
                                if (kL0TileIdx == kL0TileCount - 1) { // L0C ready for fixpipe
                                    unitFlag = 0b11;
                                } else {
                                    unitFlag = 0b10;
                                }
                            }
                            tileMmad(l0CTensor, l0ATensor, l0BTensor, mL0, nL0, kL0, initC, unitFlag);

                            // Notify mmad done, the L0A MTE1 after next can be started
                            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventList[l0AListId]);
                            l0AListId = (l0AListId + 1 < L0_STAGES) ? (l0AListId + 1) : 0;

                            // Notify mmad done, the L0B MTE1 after next can be started
                            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventList[l0BListId]);
                            l0BListId = (l0BListId + 1 < L0_STAGES) ? (l0BListId + 1) : 0;
                        }

                        //====================================Fixpipe======================================
                        // CGM Tile Tensor
                        MatrixCoord CGMTileOffset{mL1TileIdx * L1TileShape::M + mL0TileIdx * L0TileShape::M,
                                                  nL0TileIdx * L0TileShape::N};
                        auto gmCTile = gmBlockC[layoutC.GetOffset(CGMTileOffset)];

                        // CGM Tile Layout
                        auto layoutTileCInGM = layoutC.GetTileLayout(MakeCoord(actualML0, actualNL0));

                        // L0C Layout
                        auto layoutCInL0 = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL0, nL0));

                        // Partial sums across K segments cannot accumulate in L0C:
                        // the first segment overwrites the dirty GM value, and later
                        // segments use atomic accumulation.
                        if (dTileIdx > 0) {
                            AscendC::SetAtomicAdd<float>();
                        }
                        if constexpr (!ENABLE_UNIT_FLAG) {
                            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                            copyL0CToGm(gmCTile, l0CTensor, layoutTileCInGM, layoutCInL0);
                            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                        } else {
                            copyL0CToGm(gmCTile, l0CTensor, layoutTileCInGM, layoutCInL0, 0b11);
                        }
                        if (dTileIdx > 0) {
                            AscendC::SetAtomicNone();
                        }
                    }
                }
                l1AListId = (l1AListId + 1 < L1A_STAGES) ? (l1AListId + 1) : 0;
            }
        }
    }

  protected:
    /// Data members
    AscendC::LocalTensor<ElementA> l1ATensorList[L1A_STAGES];
    AscendC::LocalTensor<ElementB> l1BTensorList[L1B_STAGES];
    AscendC::LocalTensor<ElementA> l0ATensorList[L0_STAGES];
    AscendC::LocalTensor<ElementB> l0BTensorList[L0_STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensor;
    AscendC::LocalTensor<ElementAccumulator> l0CTensorPong;

    int32_t l1AEventList[L1A_STAGES]; // set/wait for (MTE2, MTE1) and (MTE1, MTE2)
    int32_t l1BEventList[L1B_STAGES]; // set/wait for (MTE2, MTE1) and (MTE1, MTE2)
    int32_t l0AEventList[L0_STAGES];  // set/wait for (M, MTE1)
    int32_t l0BEventList[L0_STAGES];  // set/wait for (M, MTE1)

    uint32_t l1AListId{0};
    uint32_t l1BListId{0};
    uint32_t l0AListId{0};
    uint32_t l0BListId{0};
    bool flagsReady{false};

    TileMmad tileMmad;
    CopyGmToL1A copyGmToL1A;
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToGm copyL0CToGm;
};

} // namespace Catlass::Gemm::Block

#endif // FAG_COMMON_GEMM_BLOCK_MMAD_FAG_SDP_HPP
