#ifndef FAG_KERNEL_MLA_950_H
#define FAG_KERNEL_MLA_950_H

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Ascend950 shared FA3/FA4 MLA backward device kernel.
 *
 * This is an MLA-specialised variant of FlashAttentionScoreGrad950 with the
 * memory layout from MLA设计.md A5:
 *   - L1: Q 3x128x192, K 2x128x192, dY 3x128x128, V 1x128x128,
 *         dS 2x128x128, P 2x128x128
 *   - L0C: 128x192 (QK/dY·V/dQ), 128x192 (dK), 128x128 (dV)
 *   - UB:  mm1/mm2 2x64x128 fp32, mask, sftg, lse, dS, P
 */

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

#include "tla/tensor.hpp"
#include "tla/layout.hpp"

#include "../flash_attn_npu_3/fag_kernel.cpp"
#include "fag_epilogue_mla_scaled_mask_softmax.hpp"
#include "fag_epilogue_mla_sub_mul.hpp"
#include "fag_epilogue_mla_tile_delta.hpp"
#include "kernel_operator.h"
#include "fag_mla_scheduler.hpp"

using Catlass::Gemm::Ascend950FagMlaL1Layout;

static_assert(Ascend950FagMlaL1Layout::QDY_BUFFER_DEPTH == 3,
              "MLA Q/dY resident-buffer depth must match the shared layout");
static_assert(CROSS_CORE_SYNC_MODE == 4 && V0_V1_FLAG_ID_OFFSET == 16,
              "MLA early L1-A release must match the shared cross-core protocol");

/*
 * MLA A5 memory layout (from MLA设计.md):
 *
 * L1 (496 KiB total for fp16/bf16):
 *   - P       : 2 slots x 128 x 128  =  64 KiB
 *   - dS      : 2 slots x 128 x 128  =  64 KiB
 *   - Q       : 3 slots x 128 x 192  = 144 KiB (resident for C34)
 *   - K       : 2 slots x 128 x 192  =  96 KiB (resident across S2 sweep)
 *   - dY      : 3 slots x 128 x 128  =  96 KiB (resident for C5)
 *   - V       : 1 slot  x 128 x 128  =  32 KiB
 *
 * L0C (256 KiB total, three fixed slots):
 *   - slot 0 : 128 x 192 fp32 =  96 KiB  (QK / dY·V / dQ)
 *   - slot 1 : 128 x 192 fp32 =  96 KiB  (dK)
 *   - slot 2 : 128 x 128 fp32 =  64 KiB  (dV)
 *
 * UB (per AIV, ~213.5 KiB total):
 *   - mm1Res  : 2 x 64 x 128 fp32 =  64 KiB  (dY·V)
 *   - mm2Res  : 2 x 64 x 128 fp32 =  64 KiB  (Q·K^T)
 *   - mask    : 2 x 64 x 128 u8   =   8 KiB
 *   - sftg    : 2 x 64 x 8  fp32 =   4 KiB  (softmax_grad, named delta in code)
 *   - lse     : 2 x 64     fp32 = 512  B
 *   - dS      : 2 x (64+1) x 128 fp16 = 32.5 KiB
 *   - P       : 2 x (64+1) x 128 fp16 = 32.5 KiB
 *
 * Task pipeline:
 *   C1 (Q·K^T) / C2 (dY·V^T)  --AIC-->
 *   V1 (scaledMaskSoftmax) / V2 (dS) --AIV-->
 *   C5 (P^T·dY) / C34 (dS·K / dS^T·Q) --AIC-->
 *   steady state: C1/C2 of task i overlap V1/V2/C5/C34 of task i-1.
 */

template <typename DataType, class BlockMmadSdP_, class BlockMmaddQKV_, class EpilogueScaledMaskSoftmax_,
          class EpilogueSubMul_, FAGTiling950::Layout INPUT_LAYOUT, bool IS_ATTEN_MASK, bool IS_SOFTCAP,
          bool ENABLE_DENSE_OPT = true, bool ENABLE_TILE_POST = true, bool DetColumns = false>
class FlashAttentionScoreGradMla950 {
    static_assert(!DetColumns || (INPUT_LAYOUT == FAGTiling950::Layout::TND && IS_ATTEN_MASK && !IS_SOFTCAP));

  public:
    using BlockMmadSdP = BlockMmadSdP_;
    using BlockMmaddQKV = BlockMmaddQKV_;
    using EpilogueScaledMaskSoftmax = EpilogueScaledMaskSoftmax_;
    using EpilogueSubMul = EpilogueSubMul_;

    // Methods
    CATLASS_DEVICE
    FlashAttentionScoreGradMla950() {}

    CATLASS_DEVICE
    ~FlashAttentionScoreGradMla950() {}

    CATLASS_DEVICE
    void Init(FAGKernelParams const& params)
    {
        const auto* mlaTiling = reinterpret_cast<const __gm__ FAGTiling950::MlaTilingData*>(params.tiling);
        tiling_ = &mlaTiling->common;
        plan_ = &mlaTiling->plan;
        sharedDkvSchedule_ = !IS_ATTEN_MASK || plan_->schedule != FAGTiling950::MlaSchedule::KV_COLUMNS;
        directDkOutput_ = params.dk;
        inputStrides_.q = {tiling_->inputStrides.q.batch, tiling_->inputStrides.q.sequence,
                           tiling_->inputStrides.q.head};
        inputStrides_.k = {tiling_->inputStrides.k.batch, tiling_->inputStrides.k.sequence,
                           tiling_->inputStrides.k.head};
        inputStrides_.v = {tiling_->inputStrides.v.batch, tiling_->inputStrides.v.sequence,
                           tiling_->inputStrides.v.head};
        inputStrides_.dout = {tiling_->inputStrides.dout.batch, tiling_->inputStrides.dout.sequence,
                              tiling_->inputStrides.dout.head};
        inputStrides_.out = {tiling_->inputStrides.out.batch, tiling_->inputStrides.out.sequence,
                             tiling_->inputStrides.out.head};
        inputStrides_.enabled = tiling_->inputStrides.enabled;

        doutGm_.SetGlobalBuffer((__gm__ DataType*)params.dout);
        qGm_.SetGlobalBuffer((__gm__ DataType*)params.q);
        kGm_.SetGlobalBuffer((__gm__ DataType*)params.k);
        vGm_.SetGlobalBuffer((__gm__ DataType*)params.v);
        attenMaskGm_.SetGlobalBuffer((__gm__ uint8_t*)params.attenMask);
        softmaxLseGm_.SetGlobalBuffer((__gm__ float*)params.softmaxLse);
        dqWorkspaceGm_.SetGlobalBuffer((__gm__ float*)(params.workspace + tiling_->dqOffset));
        dkWorkspaceGm_.SetGlobalBuffer((__gm__ float*)(params.workspace + tiling_->dkOffset));
        dvWorkspaceGm_.SetGlobalBuffer((__gm__ float*)(params.workspace + tiling_->dvOffset));

        batchNum_ = static_cast<uint32_t>(tiling_->batch);
        qSeqlen_ = static_cast<uint32_t>(tiling_->qSeqlen);
        qHeadNum_ = tiling_->qHeadNum;
        kvHeadNum_ = tiling_->kvHeadNum;
        groupNum_ = static_cast<uint32_t>(tiling_->groupSize);
        qkHeadDim_ = tiling_->qkHeadDim;
        vHeadDim_ = tiling_->vHeadDim;
        qBlockSize_ = tiling_->qTile;
        kvBlockSize_ = tiling_->kvTile;
        coreNum_ = tiling_->usedCoreNum;
        scaleValue_ = tiling_->scaleValue;
        softcapValue_ = tiling_->softcapValue;
        softcapInputScale_ = IS_SOFTCAP ? scaleValue_ / softcapValue_ : scaleValue_;

        // L1 layout (MLA A5):
        //   [P ping][P pong][dS ping][dS pong] | cube working via Mm12L1Offset
        //   cube: [RES_KT|RES_K half][RES_VT][Q0][Q1][Q2][K0][K1][DY0][DY1][DY2]
        //   Q 3-slot, K 2-slot, dY 3-slot; V 1-slot loaded per KV step.
        //   D=192 keeps K resident in two slices (128+64) per L0A/L0B 32 KiB ping-pong.
        const uint32_t l1TileBytes = qBlockSize_ * kvBlockSize_ * sizeof(DataType);
        const uint32_t l1PBaseOffset = 0;
        const uint32_t l1dSBaseOffset = TASK_PINGPONG * l1TileBytes;
        for (uint32_t i = 0; i < TASK_PINGPONG; ++i) {
            l1PTensor[i] = resource.l1Buf.template GetBufferByByte<DataType>(l1PBaseOffset + i * l1TileBytes);
            l1dSTensor[i] = resource.l1Buf.template GetBufferByByte<DataType>(l1dSBaseOffset + i * l1TileBytes);
        }

        // Per-AIV UB layout (MLA A5):
        //   ping/pong each: [mm1Res][mm2Res][attenMask][sftg(=delta)][lse][P][dS]
        //   mm1Res/mm2Res: 64 x 128 fp32; attenMask: 64 x 128 u8;
        //   sftg(=delta): 64 x 8 fp32; lse: 64 fp32;
        //   P/dS: (64+1) x 128 fp16 NZ.
        // Fixpipe SPLIT_M sends half of the logical M rows to each AIV.
        const uint32_t mAligned = RoundUp(qBlockSize_, 16);
        const uint32_t rowsPerSubBlock = mAligned / 2;
        const uint32_t mmResTileBytes = rowsPerSubBlock * kvBlockSize_ * sizeof(float);
        const uint32_t attenMaskTileBytes = rowsPerSubBlock * kvBlockSize_ * sizeof(uint8_t);
        const uint32_t lseTileBytes = RoundUp(rowsPerSubBlock, 8) * 8U * sizeof(float);
        const uint32_t pTileBytes = (rowsPerSubBlock + 1) * kvBlockSize_ * sizeof(DataType);
        const uint32_t dSTileBytes = pTileBytes;
        const uint32_t deltaTileBytes = rowsPerSubBlock * 8U * sizeof(float);

        const uint32_t mm1SlotOffset = 0;
        const uint32_t mm2SlotOffset = mm1SlotOffset + mmResTileBytes;
        const uint32_t attenMaskSlotOffset = mm2SlotOffset + mmResTileBytes;
        const uint32_t lseSlotOffset = RoundUp(attenMaskSlotOffset + attenMaskTileBytes, 32);
        const uint32_t pSlotOffset = RoundUp(lseSlotOffset + lseTileBytes, 32);
        const uint32_t dSSlotOffset = RoundUp(pSlotOffset + pTileBytes, 32);
        const uint32_t deltaSlotOffset = RoundUp(dSSlotOffset + dSTileBytes, 32);
        const uint32_t pingPongHalfBytes = RoundUp(deltaSlotOffset + deltaTileBytes, 32);

        for (uint32_t i = 0; i < TASK_PINGPONG; ++i) {
            const uint32_t halfBaseOffset = i * pingPongHalfBytes;
            ubMm1ResTensor[i] = resource.ubBuf.template GetBufferByByte<float>(halfBaseOffset + mm1SlotOffset);
            ubMm2ResTensor[i] = resource.ubBuf.template GetBufferByByte<float>(halfBaseOffset + mm2SlotOffset);
            attenMaskUbTensor[i] =
                resource.ubBuf.template GetBufferByByte<uint8_t>(halfBaseOffset + attenMaskSlotOffset);
            lseUbTensor[i] = resource.ubBuf.template GetBufferByByte<float>(halfBaseOffset + lseSlotOffset);
            ubPTensor[i] = resource.ubBuf.template GetBufferByByte<DataType>(halfBaseOffset + pSlotOffset);
            ubDSTensor[i] = resource.ubBuf.template GetBufferByByte<DataType>(halfBaseOffset + dSSlotOffset);
            deltaUbTensor[i] = resource.ubBuf.template GetBufferByByte<float>(halfBaseOffset + deltaSlotOffset);
        }

        scheduler_.Init(params, tiling_, plan_);
    }

    CATLASS_DEVICE
    void operator()(FAGKernelParams const& params)
    {
        Init(params);
        // Keep template capability guards so disabled paths are eliminated at
        // compile time. All shape-dependent decisions come from the Host plan.
        constexpr bool supportsTilePost =
            !IS_SOFTCAP && ENABLE_TILE_POST &&
            (INPUT_LAYOUT == FAGTiling950::Layout::TND || INPUT_LAYOUT == FAGTiling950::Layout::BSND);
        const bool finishTile = !DetColumns && supportsTilePost && plan_->finishTile != 0;
        if constexpr (INLINE_DELTA_CANDIDATE) {
            inlineDelta_ = finishTile;
        }
        InitEvents();
        constexpr bool supportsOwnership =
            ENABLE_DENSE_OPT && !IS_SOFTCAP &&
            (INPUT_LAYOUT == FAGTiling950::Layout::TND || INPUT_LAYOUT == FAGTiling950::Layout::BSND);
        denseOwnDq_ = supportsOwnership && plan_->ownDq != 0;
        denseOwnDkv_ = supportsOwnership && plan_->ownDkv != 0;
        uint32_t coreIdx = 0;
        uint32_t subBlockIdx = 0;
#ifdef __DAV_CUBE__
        coreIdx = AscendC::GetBlockIdx();
#endif
#ifdef __DAV_VEC__
        const uint32_t subBlockNum = AscendC::GetSubBlockNum();
        const uint32_t vectorBlockIdx = AscendC::GetBlockIdx();
        coreIdx = vectorBlockIdx / subBlockNum;
        subBlockIdx = vectorBlockIdx % subBlockNum;
        epilogueScaledMaskSoftmax_.Init(resource, params.tiling);
        epilogueSubMul_.Init(resource, params.workspace, params.tiling);
        if (!INLINE_DELTA_CANDIDATE || !finishTile) {
            epiloguePre_.Init(resource, params.workspace, params.tiling);
        }
        if (!inlineDelta_) {
            epilogueSoftmaxGradFront_.Init(resource, params.dout, params.out, params.workspace, params.tiling);
        }
        if constexpr (INLINE_DELTA_CANDIDATE) {
            if (inlineDelta_) {
                tileDelta_.Init(params.dout, params.out);
                for (uint32_t slot = 0; slot < TASK_PINGPONG; ++slot) {
                    // These fixed UB slots hold dO/O until delta is computed;
                    // V1/V2 then overwrite them with P/dS for the same task.
                    tileDelta_.SetBuffers(slot, ubPTensor[slot], ubDSTensor[slot]);
                }
            }
        }
        if (!INLINE_DELTA_CANDIDATE || !finishTile) {
            epiloguePost_.Init(resource, params.dq, params.dk, params.dv, params.workspace, params.tiling);
        }
        const uint32_t vectorCoreNum = coreNum_ * subBlockNum;
        if (!DetColumns && !finishTile) {
            if (denseOwnDq_ || denseOwnDkv_) {
                ClearSharedGradients(params, vectorBlockIdx, vectorCoreNum);
            } else {
                epiloguePre_(vectorBlockIdx, vectorCoreNum, vWaitMte3Ping);
            }
        }
        if (!inlineDelta_) {
            epilogueSoftmaxGradFront_(vectorBlockIdx, vectorCoreNum, mte3WaitMte2Ping, mte3WaitMte2Pong, vWaitMte2Ping,
                                      vWaitMte2Pong, vWaitMte3Ping, vWaitMte3Pong);
        }
#endif
        AscendC::SyncAll<false>();
        RunTasks(coreIdx, subBlockIdx, finishTile, params);
        if (finishTile) {
            return;
        }
        AscendC::SyncAll<false>();
#ifdef __DAV_VEC__
        if constexpr (DetColumns) {
            ReducePartials<true>(params.dq, dqWorkspaceGm_, qHeadNum_, 192, vectorBlockIdx, vectorCoreNum);
            ReducePartials<false>(params.dk, dkWorkspaceGm_, kvHeadNum_, 192, vectorBlockIdx, vectorCoreNum);
            ReducePartials<false>(params.dv, dvWorkspaceGm_, kvHeadNum_, 128, vectorBlockIdx, vectorCoreNum);
        } else
            epiloguePost_(vectorBlockIdx, vectorCoreNum, mte3WaitMte2Ping, mte3WaitMte2Pong, vWaitMte2Ping,
                          vWaitMte2Pong, vWaitMte3Ping, vWaitMte3Pong);
#endif
    }

  private:
    using TilingData = FAGTiling950::FAGTilingData;

    CATLASS_DEVICE
    void InitEvents()
    {
#ifdef __DAV_VEC__
        if constexpr (INLINE_DELTA_CANDIDATE) {
            if (inlineDelta_) {
                for (uint32_t slot = 0; slot < TASK_PINGPONG; ++slot) {
                    tileDeltaFree_[slot] =
                        static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>());
                    tileDeltaReady_[slot] =
                        static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>());
                }
            }
        }
#endif
        vWaitMte2Ping = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>());
        vWaitMte2Pong = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>());
        vWaitMte3Ping = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>());
        vWaitMte3Pong = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>());
        mte3WaitMte2Ping = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>());
        mte3WaitMte2Pong = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>());
        lseMte2WaitVPing = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>());
        lseMte2WaitVPong = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>());
        deltaMte2WaitVPing = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>());
        deltaMte2WaitVPong = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE2>());
        mte3WaitVPing = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>());
        mte3WaitVPong = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>());
        pVWaitMte3Ping = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>());
        pVWaitMte3Pong = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>());
        dSVWaitMte3Ping = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>());
        dSVWaitMte3Pong = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>());
    }

    CATLASS_DEVICE uint64_t InputOffset(const FagTensorStrides& strides, const FAGBlockInfo& block, bool isQ) const
    {
        uint64_t token = isQ ? block.s1Start : block.s2Start;
        uint64_t batchOffset = block.batchIdx * strides.batch;
        if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND) {
            token = isQ ? block.totalS1Start : block.totalS2Start;
            batchOffset = 0;
        }
        const uint64_t head = isQ ? block.n2Idx * groupNum_ + block.groupIdx : block.n2Idx;
        return batchOffset + token * strides.sequence + head * strides.head;
    }

#ifdef __DAV_VEC__
    CATLASS_DEVICE
    void ClearGradientRegion(AscendC::GlobalTensor<float>& gm, uint64_t count, uint32_t vectorCoreId,
                             uint32_t vectorCoreNum)
    {
        constexpr uint32_t tileElements = 20U * 1024U;
        auto zeros = resource.ubBuf.template GetBufferByByte<float>(0);
        const uint64_t perCore = CeilDiv(count, static_cast<uint64_t>(vectorCoreNum));
        uint64_t begin = perCore * vectorCoreId;
        const uint64_t end = Min(count, begin + perCore);
        while (begin < end) {
            const uint32_t elements = static_cast<uint32_t>(Min(end - begin, static_cast<uint64_t>(tileElements)));
            const AscendC::DataCopyExtParams copy{1, elements * uint32_t{sizeof(float)}, 0, 0, 0};
            AscendC::DataCopyPad(gm[begin], zeros, copy);
            begin += elements;
        }
    }

    CATLASS_DEVICE
    void ClearSharedGradients(FAGKernelParams const& params, uint32_t vectorCoreId, uint32_t vectorCoreNum)
    {
        auto zeros = resource.ubBuf.template GetBufferByByte<float>(0);
        AscendC::Duplicate(zeros, 0.0F, 20U * 1024U);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vWaitMte3Ping);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vWaitMte3Ping);
        if (!denseOwnDq_) {
            ClearGradientRegion(dqWorkspaceGm_, static_cast<uint64_t>(tiling_->totalQ) * qHeadNum_ * qkHeadDim_,
                                vectorCoreId, vectorCoreNum);
        }
        if (!denseOwnDkv_) {
            ClearGradientRegion(dkWorkspaceGm_, static_cast<uint64_t>(tiling_->totalKv) * kvHeadNum_ * qkHeadDim_,
                                vectorCoreId, vectorCoreNum);
            ClearGradientRegion(dvWorkspaceGm_, static_cast<uint64_t>(tiling_->totalKv) * kvHeadNum_ * vHeadDim_,
                                vectorCoreId, vectorCoreNum);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(pVWaitMte3Ping);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(pVWaitMte3Ping);
    }
#endif

#ifdef __DAV_VEC__
    template <bool Dq>
    CATLASS_DEVICE void ReducePartials(GM_ADDR dest, AscendC::GlobalTensor<float>& src, uint32_t heads, uint32_t dim,
                                       uint32_t lane, uint32_t lanes)
    {
        // One output chunk lies entirely within a 128-token band for both
        // supported head layouts. The first Q band has no second KV column.
        constexpr uint32_t chunk = 4096;
        const uint32_t band = 128 * heads * dim;
        const uint32_t plane = batchNum_ * 2 * band;
        AscendC::GlobalTensor<DataType> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(dest));
        auto x = resource.ubBuf.template GetBufferByByte<float>(0);
        auto y = resource.ubBuf.template GetBufferByByte<float>(chunk * sizeof(float));
        auto out = resource.ubBuf.template GetBufferByByte<DataType>(2 * chunk * sizeof(float));
        for (uint32_t offset = lane * chunk; offset < plane; offset += lanes * chunk) {
            const bool both = !Dq || ((offset / band) & 1U);
            AscendC::DataCopy(x, src[offset], chunk);
            if (both)
                AscendC::DataCopy(y, src[plane + offset], chunk);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(vWaitMte2Ping);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(vWaitMte2Ping);
            if (both) {
                AscendC::Add(x, x, y, chunk);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (Dq || dim == 192) {
                AscendC::Muls(x, x, scaleValue_, chunk);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Cast(out, x, AscendC::RoundMode::CAST_RINT, chunk);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vWaitMte3Ping);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vWaitMte3Ping);
            AscendC::DataCopy(dst[offset], out, chunk);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(mte3WaitMte2Ping);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mte3WaitMte2Ping);
        }
    }
#endif

    CATLASS_DEVICE
    void RunTasks(uint32_t coreIdx, uint32_t subBlockIdx, bool finishTile, FAGKernelParams const& params)
    {
        if (coreIdx >= coreNum_ || coreNum_ == 0 || qBlockSize_ == 0 || kvBlockSize_ == 0) {
            return;
        }
#ifdef __DAV_CUBE__
        Catlass::Gemm::Ascend950FagMlaL0ABCursor l0abCursor;
        BlockMmadSdP mm12(resource, l0abCursor, Mm12L1Offset());
        BlockMmaddQKV mm345(resource, l0abCursor, Mm12L1Offset());
#endif
#ifdef __DAV_VEC__
        SetVecEvents();
#endif
        // Dense kernels rotate chunks in complete rounds and evenly split the tail.
        // Keep KV-adjacent tiles resident and accumulate each local KV segment.
        // Masked kernels retain their existing scheduling policy.
        uint64_t taskId = 0;
        uint64_t kvGroupId = 0;
        bool hasPrev = false;
        bool ktResident = false;
        bool vtResident = false;
        bool hasPrefetched = false;

        FAGBlockInfo current{};
        bool hasCurrent;
        if constexpr (DetColumns) {
            hasCurrent = scheduler_.DecodeDetColumn(coreIdx, 0, 0, current);
        } else {
            hasCurrent = scheduler_.FindFirstCoreTask(coreIdx, current, kvGroupId);
        }
#ifdef __DAV_VEC__
        if (hasCurrent) {
            current.taskId = 0;
            PrefetchVectorMetadata(current, subBlockIdx);
        }
#endif
        while (hasCurrent) {
            FAGBlockInfo block = current;
            block.taskId = taskId;
            FAGBlockInfo next{};
            uint64_t nextKvGroupId = 0;
            bool hasNext;
            if constexpr (DetColumns) {
                nextKvGroupId = kvGroupId + block.flushDkv;
                hasNext = scheduler_.DecodeDetColumn(coreIdx, nextKvGroupId, block.flushDkv ? 0 : 1, next);
            } else {
                hasNext = scheduler_.FindNextCoreTask(coreIdx, block, kvGroupId, next, nextKvGroupId);
                const bool samePreviousColumn = hasPrev && scheduler_.SameKvColumn(previousBlock_, block);
                block.loadKv = !samePreviousColumn;
                block.initDkv = !samePreviousColumn;
                block.flushDkv = !hasNext || !scheduler_.SameKvColumn(block, next);
            }
            if (hasNext) {
                next.taskId = taskId + 1;
            }
#ifdef __DAV_CUBE__
            const bool loadQDY = !hasPrefetched;
            const bool prefetchNext = hasNext;
            const bool boundary = block.loadKv && ktResident;
            // Match CANN D192's K DB: new QK can use the other K
            // buffer while the previous dQ still owns its resident K.
            if (block.loadKv) {
                if (vtResident) {
                    mm12.ReleaseResidentVT();
                    vtResident = false;
                }
                if (ktResident) {
                    currentKSlot_ ^= 1U;
                }
            }

            ProcessC1Stage(block, loadQDY, mm12);
            if (prefetchNext) {
                auto q = MakeGmTensor(qGm_, InputOffset(inputStrides_.q, next, true), next.s1Extend, qkHeadDim_,
                                      inputStrides_.q.sequence);
                mm12.PrefetchQ(q, Catlass::GemmCoord(next.s1Extend, next.s2Extend, qkHeadDim_), next.taskId);
            }
            ProcessC2Stage(block, loadQDY, mm12);
            if (prefetchNext) {
                auto dy = MakeGmTensor(doutGm_, InputOffset(inputStrides_.dout, next, true), next.s1Extend, vHeadDim_,
                                       inputStrides_.dout.sequence);
                mm12.PrefetchDY(dy, Catlass::GemmCoord(next.s1Extend, next.s2Extend, vHeadDim_), next.taskId);
            }
            hasPrefetched = prefetchNext;
            if (block.loadKv) {
                ktResident = true;
                vtResident = true;
            }

            if (hasPrev) {
                ProcessC5Stage(previousBlock_, hasNext, mm345,
                               (finishTile || (!DetColumns && tiling_->earlyDkvCast != 0)) ? params.dv : nullptr);
                ProcessC34Stage(previousBlock_, hasNext, mm345, boundary, finishTile, finishTile ? params.dq : nullptr,
                                finishTile ? params.dk : nullptr);
            }
            previousKSlot_ = currentKSlot_;
#endif
#ifdef __DAV_VEC__
            // Vector stays in phase with C1/C2: this block's LSE/delta were
            // prefetched one iteration earlier, so only issue the next
            // block's metadata before consuming the current one.
            if (hasNext) {
                PrefetchVectorMetadata(next, subBlockIdx);
            }
            if constexpr (INLINE_DELTA_CANDIDATE) {
                if (inlineDelta_) {
                    ProcessTileDelta(block, subBlockIdx);
                }
            }
            ProcessV1Stage(block, subBlockIdx);
            ProcessV2Stage(block, subBlockIdx);
            if constexpr (INLINE_DELTA_CANDIDATE) {
                if (inlineDelta_) {
                    // Return only this slot after its P/dS copies have consumed
                    // the aliased storage. V1/V2 keep their original events.
                    const uint32_t rows = subBlockIdx ? block.s1Extend - block.firstHalfRealS1 : block.firstHalfRealS1;
                    if (rows != 0U) {
                        const uint32_t slot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(slot ? mte3WaitMte2Pong : mte3WaitMte2Ping);
                    }
                }
            }
#endif
            previousBlock_ = block;
            hasPrev = true;
            ++taskId;
            current = next;
            kvGroupId = nextKvGroupId;
            hasCurrent = hasNext;
        }

        // Vector finished the last block inside the loop; only C5/C34 lag.
        if (hasPrev) {
#ifdef __DAV_CUBE__
            ProcessC5Stage(previousBlock_, false, mm345,
                           (finishTile || (!DetColumns && tiling_->earlyDkvCast != 0)) ? params.dv : nullptr);
            ProcessC34Stage(previousBlock_, false, mm345, true, finishTile, finishTile ? params.dq : nullptr,
                            finishTile ? params.dk : nullptr);
            if (vtResident) {
                mm12.ReleaseResidentVT();
            }
#endif
        }
#ifdef __DAV_VEC__
        // SetVecEvents also runs on idle AIVs. Drain every initialized slot
        // before either the tile-local return or the global post pass.
        WaitVecEvents();
#endif
    }

#ifdef __DAV_CUBE__
    CATLASS_DEVICE
    void ProcessC1Stage(FAGBlockInfo const& block, bool loadQ, BlockMmadSdP& mm12)
    {
        const uint32_t pdsSlot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        const uint16_t flagId = SLOT_S_READY[pdsSlot];
        auto q = MakeGmTensor(qGm_, InputOffset(inputStrides_.q, block, true), block.s1Extend, qkHeadDim_,
                              inputStrides_.q.sequence);
        auto k = MakeGmTensor(kGm_, InputOffset(inputStrides_.k, block, false), block.s2Extend, qkHeadDim_,
                              inputStrides_.k.sequence);
        auto v = MakeGmTensor(vGm_, InputOffset(inputStrides_.v, block, false), block.s2Extend, vHeadDim_,
                              inputStrides_.v.sequence);
        auto sLayout = tla::MakeLayout(tla::MakeShape(block.s1Extend, block.s2Extend),
                                       tla::MakeStride(kvBlockSize_, tla::Int<1>{}));
        auto s = tla::MakeTensor(ubMm1ResTensor[pdsSlot], sLayout, Catlass::Arch::PositionUB{});
        // Prefetch V^T on the group’s first task so MTE2 overlaps S cube.
        // C34(i-2)'s MTE1 dS-ready wait precedes these L0 loads. Its
        // dependency on V2(i-2) already protects this physical UB slot.
        mm12.ComputeS(q, k, s, Catlass::GemmCoord(block.s1Extend, block.s2Extend, qkHeadDim_), block.loadKv,
                      block.taskId, loadQ, block.loadKv, v, block.s2Extend, vHeadDim_, currentKSlot_);
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(flagId);
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(flagId + V0_V1_FLAG_ID_OFFSET);
    }

    CATLASS_DEVICE
    void ProcessC2Stage(FAGBlockInfo const& block, bool loadDY, BlockMmadSdP& mm12)
    {
        const uint32_t pdsSlot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        const uint16_t flagId = SLOT_DP_READY[pdsSlot];
        auto dy = MakeGmTensor(doutGm_, InputOffset(inputStrides_.dout, block, true), block.s1Extend, vHeadDim_,
                               inputStrides_.dout.sequence);
        auto v = MakeGmTensor(vGm_, InputOffset(inputStrides_.v, block, false), block.s2Extend, vHeadDim_,
                              inputStrides_.v.sequence);
        auto dpLayout = tla::MakeLayout(tla::MakeShape(block.s1Extend, block.s2Extend),
                                        tla::MakeStride(kvBlockSize_, tla::Int<1>{}));
        auto dp = tla::MakeTensor(ubMm2ResTensor[pdsSlot], dpLayout, Catlass::Arch::PositionUB{});
        // VT already prefetched in C1 when loadKv; only wait on first use.
        // The preceding C34(i-2) dependency also protects this dP UB slot.
        mm12.ComputeDP(dy, v, dp, Catlass::GemmCoord(block.s1Extend, block.s2Extend, vHeadDim_),
                       /*loadV=*/false, /*waitV=*/block.loadKv, block.taskId, loadDY);
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(flagId);
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(flagId + V0_V1_FLAG_ID_OFFSET);
    }

    CATLASS_DEVICE
    void ProcessC5Stage(FAGBlockInfo const& block, bool returnL1, BlockMmaddQKV& mm345, GM_ADDR directDv)
    {
        const uint32_t pdsSlot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SLOT_P_READY[pdsSlot]);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SLOT_P_READY[pdsSlot] + V0_V1_FLAG_ID_OFFSET);

        if (directDv != nullptr) {
            AscendC::GlobalTensor<DataType> dvOutput;
            dvOutput.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(directDv));
            auto dvTile = MakeGmTensor(dvOutput, block.vOffset, block.s2Extend, vHeadDim_, kvHeadNum_ * vHeadDim_);
            mm345.ComputeDv(l1PTensor[pdsSlot], dvTile, Catlass::GemmCoord(block.s1Extend, vHeadDim_, block.s2Extend),
                            block.taskId, block.initDkv, block.flushDkv, false,
                            returnL1 ? SLOT_P_FREE[pdsSlot] : BlockMmaddQKV::L1_FREE_FLAG_INVALID);
            return;
        }
        auto dv = MakeGmTensor(dvWorkspaceGm_,
                               block.vOffset +
                                   (DetColumns ? block.groupIdx * batchNum_ * 256ULL * kvHeadNum_ * vHeadDim_ : 0),
                               block.s2Extend, vHeadDim_, kvHeadNum_ * vHeadDim_);

        // MLA dv=128 fits in the dedicated DV L0C slot; accumulate until flush.
        mm345.ComputeDv(l1PTensor[pdsSlot], dv, Catlass::GemmCoord(block.s1Extend, vHeadDim_, block.s2Extend),
                        block.taskId, block.initDkv, block.flushDkv,
                        /*enAtomicDv=*/!DetColumns && !denseOwnDkv_ && sharedDkvSchedule_,
                        returnL1 ? SLOT_P_FREE[pdsSlot] : BlockMmaddQKV::L1_FREE_FLAG_INVALID);
    }

    CATLASS_DEVICE
    void ProcessC34Stage(FAGBlockInfo const& block, bool returnL1, BlockMmaddQKV& mm345, bool releaseKT,
                         bool finishTile, GM_ADDR directDq, GM_ADDR directDk)
    {
        const uint32_t pdsSlot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SLOT_DS_READY[pdsSlot]);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SLOT_DS_READY[pdsSlot] + V0_V1_FLAG_ID_OFFSET);

        if (directDq != nullptr) {
            AscendC::GlobalTensor<DataType> dqOutput;
            AscendC::GlobalTensor<DataType> dkOutput;
            dqOutput.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(directDq));
            dkOutput.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(directDk));
            auto dq = MakeGmTensor(dqOutput, block.qOffset, block.s1Extend, qkHeadDim_, qHeadNum_ * qkHeadDim_);
            auto dk = MakeGmTensor(dkOutput, block.kOffset, block.s2Extend, qkHeadDim_, kvHeadNum_ * qkHeadDim_);
            mm345.SelectResidentKSlot(previousKSlot_);
            mm345.SetGradientScale(scaleValue_);
            mm345.ComputeDqDk(l1dSTensor[pdsSlot], dq, dk,
                              Catlass::GemmCoord(block.s1Extend, qkHeadDim_, block.s2Extend), block.taskId, false,
                              block.initDkv, block.flushDkv, false, releaseKT,
                              returnL1 ? SLOT_DS_FREE[pdsSlot] : BlockMmaddQKV::L1_FREE_FLAG_INVALID);
            return;
        }
        if (!DetColumns && tiling_->earlyDkvCast != 0) {
            AscendC::GlobalTensor<DataType> dkOutput;
            dkOutput.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(directDkOutput_));
            auto dq = MakeGmTensor(dqWorkspaceGm_, block.qOffset, block.s1Extend, qkHeadDim_, qHeadNum_ * qkHeadDim_);
            auto dk = MakeGmTensor(dkOutput, block.kOffset, block.s2Extend, qkHeadDim_, kvHeadNum_ * qkHeadDim_);
            mm345.SelectResidentKSlot(previousKSlot_);
            mm345.SetGradientScale(scaleValue_);
            mm345.ComputeDqDk(l1dSTensor[pdsSlot], dq, dk,
                              Catlass::GemmCoord(block.s1Extend, qkHeadDim_, block.s2Extend), block.taskId,
                              !denseOwnDq_, block.initDkv, block.flushDkv, false, releaseKT,
                              returnL1 ? SLOT_DS_FREE[pdsSlot] : BlockMmaddQKV::L1_FREE_FLAG_INVALID);
            return;
        }
        auto dq = MakeGmTensor(dqWorkspaceGm_,
                               block.qOffset +
                                   (DetColumns ? block.s2BlockIdx * batchNum_ * 256ULL * qHeadNum_ * qkHeadDim_ : 0),
                               block.s1Extend, qkHeadDim_, qHeadNum_ * qkHeadDim_);
        auto dk = MakeGmTensor(dkWorkspaceGm_,
                               block.kOffset +
                                   (DetColumns ? block.groupIdx * batchNum_ * 256ULL * kvHeadNum_ * qkHeadDim_ : 0),
                               block.s2Extend, qkHeadDim_, kvHeadNum_ * qkHeadDim_);

        // MLA qk=192: dQ is written once; dK accumulates in the
        // dedicated DK L0C slot and flushes at the group end.
        mm345.SelectResidentKSlot(previousKSlot_);
        mm345.ComputeDqDk(l1dSTensor[pdsSlot], dq, dk, Catlass::GemmCoord(block.s1Extend, qkHeadDim_, block.s2Extend),
                          block.taskId,
                          /*enAtomicDq=*/!DetColumns && !finishTile && !denseOwnDq_, block.initDkv, block.flushDkv,
                          /*enAtomicDk=*/!DetColumns && !finishTile && !denseOwnDkv_, releaseKT,
                          returnL1 ? SLOT_DS_FREE[pdsSlot] : BlockMmaddQKV::L1_FREE_FLAG_INVALID);
    }

    template <class GlobalTensor>
    CATLASS_DEVICE auto MakeGmTensor(GlobalTensor& gm, uint64_t offset, uint32_t rows, uint64_t cols,
                                     uint64_t rowStride)
    {
        auto layout = tla::MakeLayout(tla::MakeShape(rows, cols), tla::MakeStride(rowStride, tla::Int<1>{}));
        return tla::MakeTensor(gm[offset], layout, Catlass::Arch::PositionGM{});
    }

    CATLASS_DEVICE
    uint32_t Mm12L1Offset() const
    {
        // P/dS ping-pong occupies the front of L1; cube working tiles
        // (RES_KT[+K half]/VT + Q0/Q1 + DY0/DY1) start after that.
        return 2U * TASK_PINGPONG * qBlockSize_ * kvBlockSize_ * sizeof(DataType);
    }
#endif

#ifdef __DAV_VEC__
    CATLASS_DEVICE
    void SetVecEvents()
    {
        if constexpr (INLINE_DELTA_CANDIDATE) {
            if (inlineDelta_) {
                // No global post pass uses these events for the single-tile path.
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(mte3WaitMte2Ping);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(mte3WaitMte2Pong);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPing);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(deltaMte2WaitVPing);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(deltaMte2WaitVPong);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(pVWaitMte3Ping);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(pVWaitMte3Pong);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Ping);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
    }

    CATLASS_DEVICE
    void WaitVecEvents()
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPing);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(deltaMte2WaitVPing);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(deltaMte2WaitVPong);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(pVWaitMte3Ping);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(pVWaitMte3Pong);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Ping);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
        if constexpr (INLINE_DELTA_CANDIDATE) {
            if (inlineDelta_) {
                // Inline delta re-arms these after the last P/dS copies;
                // there is no global post pass to consume them.
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mte3WaitMte2Ping);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mte3WaitMte2Pong);
            }
        }
    }

    CATLASS_DEVICE
    auto MakeSoftmaxLseTensor(FAGBlockInfo const& block, uint32_t subBlockIdx)
    {
        uint64_t lseRows = 0;
        uint64_t lseColumns = 0;
        uint64_t lseRowOffset = 0;
        uint64_t lseColOffset = 0;
        const uint64_t n1Idx = static_cast<uint64_t>(block.n2Idx) * groupNum_ + block.groupIdx;
        const uint64_t subBlockS1Offset = subBlockIdx * block.firstHalfRealS1;
        if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND) {
            // TND:  [N1, totalS1]
            lseRows = qHeadNum_;
            lseColumns = tiling_->totalQ;
            lseRowOffset = n1Idx;
            lseColOffset = block.totalS1Start + subBlockS1Offset;
        } else {
            // BSND: [B * N1, S1]
            lseRows = static_cast<uint64_t>(batchNum_) * qHeadNum_;
            lseColumns = qSeqlen_;
            lseRowOffset = static_cast<uint64_t>(block.batchIdx) * qHeadNum_ + n1Idx;
            lseColOffset = block.s1Start + subBlockS1Offset;
        }
        auto softmaxLseLayout = tla::MakeLayout<float, Catlass::layout::RowMajor>(lseRows, lseColumns);
        return tla::MakeTensor(softmaxLseGm_, softmaxLseLayout, tla::MakeCoord(lseRowOffset, lseColOffset),
                               Catlass::Arch::PositionGM{});
    }

    CATLASS_DEVICE
    void PrefetchVectorMetadata(FAGBlockInfo const& block, uint32_t subBlockIdx)
    {
        const uint32_t slot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        const event_t lseFree = slot ? lseMte2WaitVPong : lseMte2WaitVPing;
        const event_t deltaFree = slot ? deltaMte2WaitVPong : deltaMte2WaitVPing;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(lseFree);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(deltaFree);
        const uint32_t rows = subBlockIdx ? block.s1Extend - block.firstHalfRealS1 : block.firstHalfRealS1;
        if (rows != 0U) {
            auto lseGm = MakeSoftmaxLseTensor(block, subBlockIdx);
            epilogueScaledMaskSoftmax_.PrefetchLse(lseGm, lseUbTensor[slot], rows);
            if (!inlineDelta_) {
                epilogueSubMul_.PrefetchDelta(block, deltaUbTensor[slot], subBlockIdx);
            }
            if constexpr (INLINE_DELTA_CANDIDATE) {
                if (inlineDelta_) {
                    PrefetchTileDelta(block, subBlockIdx);
                }
            }
        }
        // Both metadata arrays share one completion; reuse waits only for i-2.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot ? vWaitMte2Pong : vWaitMte2Ping);
    }

    CATLASS_DEVICE
    void PrefetchTileDelta(FAGBlockInfo const& block, uint32_t subBlockIdx)
    {
        const uint32_t slot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        const uint32_t rows = subBlockIdx ? block.s1Extend - block.firstHalfRealS1 : block.firstHalfRealS1;
        const uint32_t rowStart = subBlockIdx * block.firstHalfRealS1;
        // The prior task publishes this event after its P/dS copies. MTE2
        // waits for this slot alone before reusing the same fixed UB addresses.
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(slot ? mte3WaitMte2Pong : mte3WaitMte2Ping);
        tileDelta_.Prefetch(slot, rows,
                            InputOffset(inputStrides_.dout, block, true) + rowStart * inputStrides_.dout.sequence,
                            InputOffset(inputStrides_.out, block, true) + rowStart * inputStrides_.out.sequence,
                            inputStrides_.dout.sequence, inputStrides_.out.sequence, tileDeltaReady_[slot]);
    }

    CATLASS_DEVICE
    void ProcessTileDelta(FAGBlockInfo const& block, uint32_t subBlockIdx)
    {
        const uint32_t slot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        const uint32_t rows = subBlockIdx ? block.s1Extend - block.firstHalfRealS1 : block.firstHalfRealS1;
        if (rows != 0U) {
            tileDelta_.Compute(slot, rows, deltaUbTensor[slot], tileDeltaFree_[slot], tileDeltaReady_[slot]);
        }
    }

    CATLASS_DEVICE
    void ProcessV1Stage(FAGBlockInfo const& block, uint32_t subBlockIdx)
    {
        const uint32_t bufferId = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SLOT_S_READY[bufferId]);

        // Reuse only this P slot: task i waits for the last reader of i-2.
        if (block.taskId >= TASK_PINGPONG) {
            AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SLOT_P_FREE[bufferId]);
        }

        auto attenMaskLayout = tla::MakeLayout<uint8_t, Catlass::layout::RowMajor>(256, 256);
        auto attenMaskGmTensor = tla::MakeTensor(attenMaskGm_, attenMaskLayout, Catlass::Arch::PositionGM{});

        const uint64_t subBlockRealS1 = subBlockIdx ? block.s1Extend - block.firstHalfRealS1 : block.firstHalfRealS1;
        auto softmaxLseGmTensor = MakeSoftmaxLseTensor(block, subBlockIdx);

        event_t mte2ToVEvent = bufferId ? vWaitMte2Pong : vWaitMte2Ping;
        event_t vToMte2Event = bufferId ? lseMte2WaitVPong : lseMte2WaitVPing;
        event_t vToMte3Event = bufferId ? mte3WaitVPong : mte3WaitVPing;
        event_t mte3ToVEvent = bufferId ? pVWaitMte3Pong : pVWaitMte3Ping;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(mte2ToVEvent);
        if (subBlockRealS1 != 0U) {
            epilogueScaledMaskSoftmax_(block, attenMaskGmTensor, softmaxLseGmTensor, attenMaskUbTensor[bufferId],
                                       lseUbTensor[bufferId], ubMm1ResTensor[bufferId], ubPTensor[bufferId],
                                       l1PTensor[bufferId], mte2ToVEvent, vToMte2Event, vToMte3Event, mte3ToVEvent,
                                       softcapInputScale_, softcapValue_, subBlockRealS1, subBlockIdx, true);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event);

        // Notify C5 only after this vector sub-block has finished writing P.
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SLOT_P_READY[bufferId]);
    }

    CATLASS_DEVICE
    void ProcessV2Stage(FAGBlockInfo const& block, uint32_t subBlockIdx)
    {
        const uint32_t bufferId = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SLOT_DP_READY[bufferId]);

        // Reuse only this dS slot, independently of the other ping-pong slot.
        if (block.taskId >= TASK_PINGPONG) {
            AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SLOT_DS_FREE[bufferId]);
        }
        event_t mte2ToVEvent = bufferId ? vWaitMte2Pong : vWaitMte2Ping;
        event_t vToMte2Event = bufferId ? deltaMte2WaitVPong : deltaMte2WaitVPing;
        event_t vToMte3Event = bufferId ? mte3WaitVPong : mte3WaitVPing;
        event_t mte3ToVEvent = bufferId ? dSVWaitMte3Pong : dSVWaitMte3Ping;

        const uint32_t subBlockRealS1 = subBlockIdx ? block.s1Extend - block.firstHalfRealS1 : block.firstHalfRealS1;
        if (subBlockRealS1 != 0U) {
            epilogueSubMul_(block, ubMm2ResTensor[bufferId], ubPTensor[bufferId], ubMm1ResTensor[bufferId],
                            ubDSTensor[bufferId], deltaUbTensor[bufferId], l1dSTensor[bufferId], mte2ToVEvent,
                            vToMte3Event, mte3ToVEvent, subBlockIdx, true);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event);

        // Notify C3/C4 only after this vector sub-block has finished writing dS.
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SLOT_DS_READY[bufferId]);
    }

#endif

  private:
    Catlass::Arch::Resource<Catlass::Arch::Ascend950> resource;
#ifdef __DAV_VEC__
    Catlass::Epilogue::Block::FagMlaTileDelta<DataType> tileDelta_;
    Catlass::Epilogue::Block::FagPre<Catlass::Arch::Ascend950, TilingData> epiloguePre_;
    Catlass::Epilogue::Block::FagSoftmaxGradFront<DataType, Catlass::Arch::Ascend950, TilingData>
        epilogueSoftmaxGradFront_;
    EpilogueScaledMaskSoftmax epilogueScaledMaskSoftmax_;
    EpilogueSubMul epilogueSubMul_;
    Catlass::Epilogue::Block::FagPost<DataType, Catlass::Arch::Ascend950, TilingData, IS_SOFTCAP> epiloguePost_;
#endif

    static constexpr bool INLINE_DELTA_CANDIDATE =
        !ENABLE_DENSE_OPT && ENABLE_TILE_POST && !IS_SOFTCAP &&
        (INPUT_LAYOUT == FAGTiling950::Layout::TND || INPUT_LAYOUT == FAGTiling950::Layout::BSND);
    bool inlineDelta_ = false;
    event_t tileDeltaFree_[TASK_PINGPONG];
    event_t tileDeltaReady_[TASK_PINGPONG];
    GM_ADDR directDkOutput_ = nullptr;
    const __gm__ TilingData* tiling_ = nullptr;
    const __gm__ FAGTiling950::MlaPlan* plan_ = nullptr;
    FagMlaScheduler<INPUT_LAYOUT, IS_ATTEN_MASK> scheduler_;

    AscendC::GlobalTensor<DataType> doutGm_;
    AscendC::GlobalTensor<DataType> qGm_;
    AscendC::GlobalTensor<DataType> kGm_;
    AscendC::GlobalTensor<DataType> vGm_;
    AscendC::GlobalTensor<uint8_t> attenMaskGm_;
    AscendC::GlobalTensor<float> softmaxLseGm_;
    AscendC::GlobalTensor<float> dqWorkspaceGm_;
    AscendC::GlobalTensor<float> dkWorkspaceGm_;
    AscendC::GlobalTensor<float> dvWorkspaceGm_;

    AscendC::LocalTensor<DataType> l1PTensor[TASK_PINGPONG];
    AscendC::LocalTensor<DataType> l1dSTensor[TASK_PINGPONG];
    AscendC::LocalTensor<float> ubMm1ResTensor[TASK_PINGPONG];
    AscendC::LocalTensor<float> ubMm2ResTensor[TASK_PINGPONG];
    AscendC::LocalTensor<uint8_t> attenMaskUbTensor[TASK_PINGPONG];
    AscendC::LocalTensor<float> lseUbTensor[TASK_PINGPONG];
    AscendC::LocalTensor<DataType> ubPTensor[TASK_PINGPONG];
    AscendC::LocalTensor<DataType> ubDSTensor[TASK_PINGPONG];
    AscendC::LocalTensor<float> deltaUbTensor[TASK_PINGPONG];

    event_t vWaitMte2Ping;
    event_t vWaitMte2Pong;
    event_t vWaitMte3Ping;
    event_t vWaitMte3Pong;
    event_t mte3WaitMte2Ping;
    event_t mte3WaitMte2Pong;
    event_t lseMte2WaitVPing;
    event_t lseMte2WaitVPong;
    event_t deltaMte2WaitVPing;
    event_t deltaMte2WaitVPong;
    event_t mte3WaitVPing;
    event_t mte3WaitVPong;
    event_t pVWaitMte3Ping;
    event_t pVWaitMte3Pong;
    event_t dSVWaitMte3Ping;
    event_t dSVWaitMte3Pong;

    uint32_t batchNum_ = 0;
    uint32_t qSeqlen_ = 0;
    FagInputStrides inputStrides_;
    uint64_t qHeadNum_ = 0;
    uint64_t kvHeadNum_ = 0;
    uint32_t groupNum_ = 0;
    uint64_t qkHeadDim_ = 0;
    uint64_t vHeadDim_ = 0;
    uint32_t qBlockSize_ = 0;
    uint32_t kvBlockSize_ = 0;
    uint32_t coreNum_ = 0;
    float scaleValue_ = 1.0f;
    float softcapValue_ = 0.0f;
    float softcapInputScale_ = 1.0f;

    bool sharedDkvSchedule_ = false;
    bool denseOwnDq_ = false;
    bool denseOwnDkv_ = false;
    // Each physical two-slot buffer has an independent ready/free channel.
    static constexpr uint16_t SLOT_S_READY[2] = {0, 1};
    static constexpr uint16_t SLOT_DP_READY[2] = {2, 3};
    static constexpr uint16_t SLOT_P_READY[2] = {4, 5};
    static constexpr uint16_t SLOT_DS_READY[2] = {6, 7};
    static constexpr uint16_t SLOT_P_FREE[2] = {12, 13};
    static constexpr uint16_t SLOT_DS_FREE[2] = {14, 15};
    uint32_t currentKSlot_ = 0;
    uint32_t previousKSlot_ = 0;
    FAGBlockInfo previousBlock_{};
};

#endif // FAG_KERNEL_MLA_950_H
