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
 *
 * Ascend950 FlashAttention v3 backward dS epilogue.
 */

#ifndef FLASH_ATTN_NPU_ASCEND950_V3_FAG_EPILOGUE_SUB_MUL_HPP
#define FLASH_ATTN_NPU_ASCEND950_V3_FAG_EPILOGUE_SUB_MUL_HPP

#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"

#include "fag_block.h"

namespace Catlass::Epilogue::Block {

/**
 * V2 dS implementation hook.
 *
 * Call chain:
 *   FlashAttentionV3Bwd950
 *     -> FlashAttentionScoreGrad950
 *     -> ProcessV2Stage
 *     -> this BlockEpilogue::operator()
 *
 * Intended data path:
 *   C2 dP UB + V1 P UB + delta GM
 *     -> dS = P * (dP - delta) * optional(1 - tanh(x)^2) -> dS L1.
 *
 * Only the interface and type wiring are provided for now. ProcessV2Stage
 * owns the cross-core ready/return handshake around this implementation.
 */
template <FAGTiling950::Layout INPUT_LAYOUT_, bool IS_SOFTCAP_, class ElementDS_, class ElementP_, class ElementDP_,
          class TilingData_>
class BlockEpilogue<EpilogueAscend950FAGSubMul<INPUT_LAYOUT_, IS_SOFTCAP_>, ElementDS_, ElementP_, ElementDP_,
                    TilingData_> {
  public:
    using DispatchPolicy = EpilogueAscend950FAGSubMul<INPUT_LAYOUT_, IS_SOFTCAP_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementDS = ElementDS_;
    using ElementP = ElementP_;
    using ElementDP = ElementDP_;
    using TilingData = TilingData_;

    static constexpr FAGTiling950::Layout INPUT_LAYOUT = INPUT_LAYOUT_;
    static constexpr bool IS_SOFTCAP = IS_SOFTCAP_;

    CATLASS_DEVICE
    BlockEpilogue() = default;

    CATLASS_DEVICE
    void Init(Arch::Resource<ArchTag>& resource, GM_ADDR workspace, GM_ADDR tiling)
    {
        (void)resource;
        tiling_ = reinterpret_cast<const __gm__ TilingData*>(tiling);
#ifdef FAG_DENSE_BSND_KERNEL
        kvTile_ = tiling_->kvTile;
        groupSize_ = tiling_->groupSize;
        totalQ_ = tiling_->totalQ;
        qHeadNum_ = tiling_->qHeadNum;
        qSeqlen_ = tiling_->qSeqlen;
#endif
        deltaWorkspaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + tiling_->deltaOffset));
    }

#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    template <class TensorDelta>
    CATLASS_DEVICE void PrefetchPacked(TensorDelta& dst, uint64_t offset, uint32_t rows)
    {
        AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(dst, deltaWorkspaceGm_[offset], copy, pad);
    }

#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
    template <class TensorDP, class TensorP, class TensorSoftcapGrad, class TensorDelta, class TensorDS>
    CATLASS_DEVICE void operator()(FAGBlockInfo const& block, TensorDP const& ubDPTensor, TensorP const& ubPTensor,
                                   TensorSoftcapGrad const& ubSoftcapGradTensor, TensorDS& ubDSTensor,
                                   TensorDelta& deltaUbTensor, TensorDS& l1DSTensor, event_t mte2ToVEvent,
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                                   event_t vToMte3Event, event_t mte3ToVEvent, uint32_t subBlockIdx)
#else
                                   event_t vToMte3Event, event_t mte3ToVEvent, uint32_t subBlockIdx,
                                   bool rowsPrefetched = false)
#endif
    {
        using namespace AscendC::MicroAPI;
        constexpr uint32_t c0 = 32U / sizeof(ElementDS);
#ifdef FAG_DENSE_BSND_KERNEL
        const uint32_t l1RowWidth = kvTile_;
#else
        const uint32_t l1RowWidth = tiling_->kvTile;
#endif

        const uint32_t m = subBlockIdx == 0 ? block.firstHalfRealS1 : block.s1Extend - block.firstHalfRealS1;
        const uint32_t rowOffset = subBlockIdx * block.firstHalfRealS1;
        const uint64_t qBase = static_cast<uint64_t>(block.totalS1Start) + rowOffset;
        const uint64_t head =
#ifdef FAG_DENSE_BSND_KERNEL
            static_cast<uint64_t>(block.n2Idx) * groupSize_ + block.groupIdx;
#else
            static_cast<uint64_t>(block.n2Idx) * static_cast<uint64_t>(tiling_->groupSize) + block.groupIdx;
#endif

        // Delta is BNS for dense inputs and N,T for packed inputs, for every storage layout.
        const uint64_t deltaOffset = INPUT_LAYOUT == FAGTiling950::Layout::TND
#ifdef FAG_DENSE_BSND_KERNEL
                                         ? head * totalQ_ + qBase
#else
                                         ? head * tiling_->totalQ + qBase
#endif
#ifdef FAG_DENSE_BSND_KERNEL
                                         : (static_cast<uint64_t>(block.batchIdx) * qHeadNum_ + head) * qSeqlen_ +
#else
                                         : (static_cast<uint64_t>(block.batchIdx) * tiling_->qHeadNum + head) *
                                                   tiling_->qSeqlen +
#endif
                                               block.s1Start + rowOffset;
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
#ifdef FAG_DENSE_BSND_KERNEL
        constexpr bool packedDelta = false;
#else
        const bool packedDelta = tiling_->dkCastInUb != 0;
#endif
        AscendC::DataCopyExtParams deltaCopyParams{static_cast<uint16_t>(packedDelta ? 1U : m),
                                                   static_cast<uint32_t>((packedDelta ? m : 1U) * sizeof(float)), 0, 0,
                                                   0};
        AscendC::DataCopyPadExtParams<float> deltaPadParams{false, 0, 0, 0};
        AscendC::DataCopyPad(deltaUbTensor, deltaWorkspaceGm_[deltaOffset], deltaCopyParams, deltaPadParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(mte2ToVEvent);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(mte2ToVEvent);
#else
        // Delta rows are contiguous in GM for every BN2S2 layout.
        const bool packedDelta = tiling_->dkCastInUb != 0 || tiling_->detKind != 0;
        if (!rowsPrefetched) {
            AscendC::DataCopyExtParams deltaCopyParams{static_cast<uint16_t>(packedDelta ? 1U : m),
                                                       static_cast<uint32_t>((packedDelta ? m : 1U) * sizeof(float)), 0,
                                                       0, 0};
            AscendC::DataCopyPadExtParams<float> deltaPadParams{false, 0, 0, 0};
            AscendC::DataCopyPad(deltaUbTensor, deltaWorkspaceGm_[deltaOffset], deltaCopyParams, deltaPadParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(mte2ToVEvent);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(mte2ToVEvent);
        }
#endif

        auto dp = reinterpret_cast<__ubuf__ ElementDP*>(ubDPTensor.GetPhyAddr());
        auto p = reinterpret_cast<__ubuf__ ElementP*>(ubPTensor.GetPhyAddr());
        auto softcapGrad = reinterpret_cast<__ubuf__ float*>(ubSoftcapGradTensor.GetPhyAddr());
        auto out = reinterpret_cast<__ubuf__ ElementDS*>(ubDSTensor.GetPhyAddr());
        auto delta = reinterpret_cast<__ubuf__ float*>(deltaUbTensor.GetPhyAddr());

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent);

        if (packedDelta) {
            ComputeSubMul<1>(dp, p, softcapGrad, delta, out, m);
        } else {
            ComputeSubMul<8>(dp, p, softcapGrad, delta, out, m);
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event);
        const uint32_t l1M = RoundUp(block.s1Extend, c0);
        const uint32_t l1Offset = subBlockIdx == 0 ? 0 : block.firstHalfRealS1 * c0;
        AscendC::DataCopyParams copyParams{static_cast<uint16_t>(l1RowWidth / c0), static_cast<uint16_t>(m), 1,
                                           static_cast<uint16_t>(l1M - m)};
        AscendC::DataCopy(l1DSTensor[l1Offset], ubDSTensor, copyParams);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(mte3ToVEvent);
    }

  private:
    template <uint32_t DeltaStride>
    __simd_vf__ inline static void ComputeSubMul(__ubuf__ ElementDP* dp, __ubuf__ ElementP* p,
                                                 __ubuf__ float* softcapGrad, __ubuf__ float* delta,
                                                 __ubuf__ ElementDS* out, uint32_t m)
    {
        using namespace AscendC::MicroAPI;
        constexpr uint32_t rowStride = 128;
        constexpr uint32_t lanes = 64;
        constexpr uint32_t c0 = 32U / sizeof(ElementP);
        const uint32_t nzBlockStride = m + 1U;
        RegTensor<float> dp0, dp1;
        RegTensor<ElementP> pPacked;
        RegTensor<float> pEven, pOdd, p0f, p1f, deltaV, r0, r1;
        RegTensor<float> softcapGrad0, softcapGrad1;
        RegTensor<float> rEven, rOdd;
        RegTensor<ElementDS> oEven, oOdd, oPacked;
        MaskReg fullDp = CreateMask<float, MaskPattern::ALL>();
        MaskReg fullP = CreateMask<ElementP, MaskPattern::ALL>();
        MaskReg fullOut = CreateMask<ElementDS, MaskPattern::ALL>();
        constexpr static CastTrait b16ToB32Even = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                   AscendC::RoundMode::UNKNOWN};
        constexpr static CastTrait b16ToB32Odd = {RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                  AscendC::RoundMode::UNKNOWN};
        constexpr static CastTrait b32ToB16Even = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                                   AscendC::RoundMode::CAST_ROUND};
        constexpr static CastTrait b32ToB16Odd = {RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING,
                                                  AscendC::RoundMode::CAST_ROUND};
        for (uint32_t i = 0; i < m; ++i) {
            LoadAlign(dp0, dp + i * rowStride);
            LoadAlign(dp1, dp + i * rowStride + lanes);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(deltaV, delta + i * DeltaStride);
            if constexpr (IS_SOFTCAP) {
                // Softcap path: P still comes from NZ b16; softcapGrad lives
                // in the fp32 ND buffer that non-softcap reuses for P.
                __ubuf__ ElementP* pRow = p + i * c0;
                LoadAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    pPacked, pRow, nzBlockStride, 1, fullP);
                Cast<float, ElementP, b16ToB32Even>(pEven, pPacked, fullP);
                Cast<float, ElementP, b16ToB32Odd>(pOdd, pPacked, fullP);
                Interleave(p0f, p1f, pEven, pOdd);
            } else {
                // Non-softcap: Softmax wrote fp32 P into ubMm1 (softcapGrad).
                LoadAlign(p0f, softcapGrad + i * rowStride);
                LoadAlign(p1f, softcapGrad + i * rowStride + lanes);
            }
            Sub(r0, dp0, deltaV, fullDp);
            Sub(r1, dp1, deltaV, fullDp);
            Mul(r0, r0, p0f, fullDp);
            Mul(r1, r1, p1f, fullDp);
            if constexpr (IS_SOFTCAP) {
                LoadAlign(softcapGrad0, softcapGrad + i * rowStride);
                LoadAlign(softcapGrad1, softcapGrad + i * rowStride + lanes);
                Mul(r0, r0, softcapGrad0, fullDp);
                Mul(r1, r1, softcapGrad1, fullDp);
            }
            DeInterleave(rEven, rOdd, r0, r1);
            Cast<ElementDS, float, b32ToB16Even>(oEven, rEven, fullOut);
            Cast<ElementDS, float, b32ToB16Odd>(oOdd, rOdd, fullOut);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(oPacked), reinterpret_cast<RegTensor<uint16_t>&>(oEven),
               reinterpret_cast<RegTensor<uint16_t>&>(oOdd), fullOut);
            __ubuf__ ElementDS* outRow = out + i * c0;
            StoreAlign<ElementDS, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                outRow, oPacked, nzBlockStride, 1, fullOut);
        }
    }

    const __gm__ TilingData* tiling_ = nullptr;
#ifdef FAG_DENSE_BSND_KERNEL
    uint64_t groupSize_ = 0;
    uint64_t totalQ_ = 0;
    uint64_t qHeadNum_ = 0;
    uint64_t qSeqlen_ = 0;
    uint32_t kvTile_ = 0;
#endif
    AscendC::GlobalTensor<float> deltaWorkspaceGm_;
};

} // namespace Catlass::Epilogue::Block

#endif // FLASH_ATTN_NPU_ASCEND950_V3_FAG_EPILOGUE_SUB_MUL_HPP
