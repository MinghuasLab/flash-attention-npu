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

#ifndef FAG_BLOCK_HPP
#define FAG_BLOCK_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

using namespace Catlass;

namespace Catlass::Gemm::Block {

// One physical slot map owns the flags throughout the NZ MLA Cube pipeline.
struct FagMlaCubeSlots {
    static constexpr uint32_t L1_A_SLOT_SIZE = Arch::AtlasA2::L1_SIZE / 4;
    static constexpr uint32_t L1_B_OFFSET = Arch::AtlasA2::L1_SIZE / 2;
    static constexpr uint32_t L0_C_SLOT_SIZE = Arch::AtlasA2::L0C_SIZE / 2;

    uint32_t l0AIndex = 0;
    uint32_t l0BIndex = 0;
    uint32_t l0CIndex = 0;

    CATLASS_DEVICE
    void Initialize()
    {
        for (uint32_t slot = 0; slot < 3; ++slot) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        }
        for (uint32_t slot = 0; slot < 4; ++slot) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(slot);
        }
        for (uint32_t slot = 0; slot < 2; ++slot) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(slot);
        }
    }

    // Called once, after the final attention task has been submitted.
    CATLASS_DEVICE
    void Finish()
    {
        for (uint32_t slot = 0; slot < 3; ++slot) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        }
        for (uint32_t slot = 0; slot < 4; ++slot) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(slot);
        }
        for (uint32_t slot = 0; slot < 2; ++slot) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(slot);
        }
    }

    template <typename Accumulator, typename Element>
    CATLASS_DEVICE void Mmad(AscendC::LocalTensor<Accumulator> dst, AscendC::LocalTensor<Element> a,
                             AscendC::LocalTensor<Element> b, uint32_t m, uint32_t n, uint32_t k, bool initialize,
                             uint8_t unitFlag, uint32_t cSlot)
    {
        if (!initialize && (m / 16) * (n / 16) < 10) {
            // Small K-accumulating tiles need an explicit L0C RAW dependency.
            // Events 4/5 are separate from the four L0A/B free-slot events.
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(4 + cSlot);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(4 + cSlot);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(4 + cSlot);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(4 + cSlot);
        }
        AscendC::MmadParams params;
        params.m = m;
        params.n = n;
        params.k = k;
        params.cmatrixInitVal = initialize;
        params.unitFlag = unitFlag;
        AscendC::Mmad(dst, a, b, params);
    }
};

template <class DispatchPolicy, class BlockTileShape, class L1TileShape, class L0TileShape, class AType, class BType,
          class CType, class BiasType = void,
          class TileCopy = Gemm::Tile::TileCopy<typename DispatchPolicy::ArchTag, AType, BType, CType, BiasType>,
          class TileMmad = Gemm::Tile::TileMmad<typename DispatchPolicy::ArchTag, AType, BType, BiasType>>
struct BlockMmadFagSdp {
    static_assert(DEPENDENT_FALSE<DispatchPolicy>, "BlockMmadFagSdp is not implemented for this DispatchPolicy");
};

template <class DispatchPolicy, class BlockTileShape, class L1ATileShape, class L1BTileShape, class L0TileShape,
          class AType, class BType, class CType, class BiasType = void,
          class TileCopy = Gemm::Tile::TileCopy<typename DispatchPolicy::ArchTag, AType, BType, CType, BiasType>,
          class TileMmad = Gemm::Tile::TileMmad<typename DispatchPolicy::ArchTag, AType, BType, BiasType>>
struct BlockMmadFAG {
    static_assert(DEPENDENT_FALSE<DispatchPolicy>, "BlockMmadFAG is not implemented for this DispatchPolicy");
};
} // namespace Catlass::Gemm::Block

namespace Catlass::Epilogue {
// Short-key cutoff shared by the two D-recompute gates in fag_epilogue_op.hpp
// (SameAbVec vector epilogue and FAGOp dropout path). Change both together.
constexpr int64_t kFagShortKeyWidth = 16;

// For AtlasA2, MLAG Pre
struct EpilogueAtlasA2FAGPre {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, MLAG Op
template <uint32_t MASK_TYPE_, bool HAS_SOFTCAP_, bool HAS_ALIBI_>
struct EpilogueAtlasA2FAGOp {
    using ArchTag = Arch::AtlasA2;
    static constexpr uint32_t MASK_TYPE = MASK_TYPE_;
    static constexpr bool HAS_SOFTCAP = HAS_SOFTCAP_;
    static constexpr bool HAS_ALIBI = HAS_ALIBI_;
};

// For AtlasA2, MLAG Sfmg
template <uint32_t INPUT_LAYOUT_>
struct EpilogueAtlasA2FAGSfmg {
    using ArchTag = Arch::AtlasA2;
};

// Vector epilogue for the general SameAB backward kernel.
template <uint32_t INPUT_LAYOUT_, bool IS_DROP_, bool IS_ATTEN_MASK_, bool HAS_SOFTCAP_, bool HAS_ALIBI_,
          bool KEEP_SFMG_ = false, bool DS_HILO_ = false, bool PAIRED_KV_ = false, bool ALLOW_NZ_ = true>
struct EpilogueAtlasA2SameAbVec {
    using ArchTag = Arch::AtlasA2;
    static constexpr bool HAS_SOFTCAP = HAS_SOFTCAP_;
    static constexpr bool HAS_ALIBI = HAS_ALIBI_;
    static constexpr bool KEEP_SFMG = KEEP_SFMG_;
};

// For AtlasA2, MLAG Post
struct EpilogueAtlasA2FAGPost {
    using ArchTag = Arch::AtlasA2;
};

// For AtlasA2, MLAG DeterministicAdd
template <uint32_t INPUT_LAYOUT_>
struct EpilogueAtlasA2FAGDtmAdd {
    using ArchTag = Arch::AtlasA2;
};
} // namespace Catlass::Epilogue

namespace Catlass::Gemm {
struct MmadAtlasA2FAGCube1 : public MmadAtlasA2 {
    static constexpr uint32_t STAGES = 2;
};

struct MmadAtlasA2FAGCube2 : public MmadAtlasA2 {
    static constexpr uint32_t STAGES = 2;
};

struct MmadAtlasA2FAGCube3 : public MmadAtlasA2 {
    static constexpr uint32_t STAGES = 2;
};

template <uint32_t L1A_STAGES_, uint32_t L1B_STAGES_, bool ENABLE_UNIT_FLAG_ = false>
struct MmadAtlasA2FagSdp : public MmadAtlasA2 {
    static constexpr uint32_t L1A_STAGES = L1A_STAGES_;
    static constexpr uint32_t L1B_STAGES = L1B_STAGES_;
    static constexpr uint32_t L0AB_STAGES = 2;
    static constexpr uint32_t L0C_STAGES = 1;
    static constexpr bool ENABLE_UNIT_FLAG = ENABLE_UNIT_FLAG_;
};

template <uint32_t L1A_STAGES_, uint32_t L1B_STAGES_, bool ENABLE_UNIT_FLAG_ = false>
struct MmadAtlasA2FagdQKV : public MmadAtlasA2 {
    static constexpr uint32_t L1A_STAGES = L1A_STAGES_;
    static constexpr uint32_t L1B_STAGES = L1B_STAGES_;
    static constexpr uint32_t L0AB_STAGES = 2;
    static constexpr uint32_t L0C_STAGES = 1;
    static constexpr bool ENABLE_UNIT_FLAG = ENABLE_UNIT_FLAG_;
};
} // namespace Catlass::Gemm

#endif // FAG_BLOCK_HPP
