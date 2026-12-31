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
 * Ascend950 FlashAttention v3 backward device-kernel entrypoint.
 */

#ifndef FAG_KERNEL_950_CPP_H
#define FAG_KERNEL_950_CPP_H

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/gemm/block/block_mmad.hpp"

#include "tla/tensor.hpp"
#include "tla/layout.hpp"

#include "fag_common.h"
#include "fag_tiny_vec.hpp"
#include "fag_ub_layout.hpp"
#include "fag_column_schedule.hpp"
#include "fag_epilogue_post.hpp"
#include "fag_epilogue_pre.hpp"
#include "fag_block.h"
#include "fag_mmad_sdp.hpp"
#include "fag_mmad_dqkv.hpp"
#include "fag_epilogue_scaled_mask_softmax.hpp"
#include "fag_epilogue_softmax_grad_front.hpp"
#include "fag_epilogue_sub_mul.hpp"
#include "fag_epilogue_deterministic_add.hpp"
#include "kernel_operator.h"

static constexpr uint32_t TASK_PINGPONG = 2;
// Keep the AIV physical UB row stride unchanged for 64-wide tasks. Only the
// valid columns copied to L1 follow tiling kvTile.
static constexpr uint32_t UB_S2_ROW_STRIDE = FagUbLayout::ROW_STRIDE;
static constexpr uint8_t CROSS_CORE_SYNC_MODE = 4;
static constexpr uint16_t V0_V1_FLAG_ID_OFFSET = 16;
static constexpr uint16_t SYNC_C1_TO_V1_FLAG[TASK_PINGPONG] = {0, 1};
static constexpr uint16_t SYNC_C2_TO_V2_FLAG[TASK_PINGPONG] = {2, 3};
static constexpr uint16_t SYNC_V2_TO_C34_FLAG = 4;
static constexpr uint16_t SYNC_V1_TO_C5_FLAG = 5;
static constexpr uint16_t SYNC_V2_TO_FIX_UB_FREE[TASK_PINGPONG] = {6, 7};
static constexpr uint16_t SYNC_C34_TO_V2_FLAG = 8;
static constexpr uint16_t SYNC_C5_TO_V1_FLAG = 9;
// BN2S2: mode-0 fix barrier shared by every AIC to pin the atomic dq/dk/dv
// accumulation of one schedule round before the next round is issued.
// Late-wait variant: two alternating flag IDs, one per round parity.  The
// SET for round r still happens at the round end, but the WAIT is deferred
// to round r+1 and lands on the flag of round r's parity — an
// already-armed generation, so the front-end (C1/C2/C5) of round r+1 runs
// before the rendezvous instead of behind it.  Ordering guarantee is
// unchanged: round r+1's ordered atomics (dq; dv on the shared path) still
// wait for every core's SET of round r.
static constexpr uint8_t DETER_FIX_SYNC_MODE = 0;
static constexpr uint16_t SYNC_DQ_ROUND_FLAG[2] = {10, 15};
// BN2S2 per-column dk/dv conversion: AIC signals a completed private column,
// the paired AIVs cast it to the bf16 output and release the buffer.
static constexpr uint16_t SYNC_C34_TO_V5_FLAG = 11; // dk column ready
static constexpr uint16_t SYNC_C5_TO_V6_FLAG = 12;  // dv column ready
static constexpr uint16_t SYNC_V5_TO_C34_FLAG = 13; // dk buffer free
static constexpr uint16_t SYNC_V6_TO_C5_FLAG = 14;  // dv buffer free

/*
 * FAG arch35 task pipeline and L1-buffer ownership:
 *
 *   C1: mm(Q, K^T)   -- K^T resident; Q kept in Q[taskId%2] for C34
 *                       prefetch V^T (group head) overlapping S cube
 *       -- C1_TO_V1[taskId % 2] -->
 *   V1: scaledMaskSoftmax
 *       -- V1_TO_C5 --> C5: mm(P^T, dY)  -- reuse L1 DY[taskId%2] from C2;
 *                                         dV accumulates in L0C until group end
 *                                         D<=128: prefetch RowMajor K into RES_KT
 *                                         upper half (overlaps MTE2 with cube)
 *       <-- C5_TO_V1 -- return the P L1 buffer; release DY
 *
 *   C2: mm(dY, V^T)  -- V^T resident; dY kept in DY[taskId%2] for C5
 *       -- C2_TO_V2[taskId % 2] -->
 *   V2: dS
 *       -- V2_TO_C34 --> C3: mm(dS, K) / C4: mm(dS^T, Q)
 *                       -- D<=128: reuse resident K + L1 Q (no K GM load)
 *                       -- D>128: K-slice via DY scratch; reuse L1 Q
 *       <-- C34_TO_V2 -- return the dS L1 buffer
 *
 * Scheduling: each AIC owns whole (batch, n2, s2Block) groups so contiguous
 * s1 ranges never bounce across cores (keeps KV L1 residency valid).
 *
 * In steady state, C1/C2 of task i overlap V1/V2/C5/C3/C4 of task i - 1.
 */

template <typename DataType, class BlockMmadSdP_, class BlockMmaddQKV_, class EpilogueScaledMaskSoftmax_,
          class EpilogueSubMul_, FAGTiling950::Layout INPUT_LAYOUT, bool IS_ATTEN_MASK, bool IS_DTM, bool IS_SOFTCAP,
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
#ifdef FAG_DENSE_BSND_KERNEL
          bool SINGLE_VEC = false, bool PlannedKernel = false, unsigned DenseDim = 0>
#else
          bool SINGLE_VEC = false, bool PlannedKernel = false>
#endif
#else
          bool SINGLE_VEC = false, bool PlannedKernel = false, unsigned HeadDim = 0, unsigned ColumnGroup = 0,
          bool WideDenseSwizzle = false, unsigned PairGroups = 0>
#endif
class FlashAttentionScoreGrad950 {
  public:
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    using PairTile = FAGTiling950::PairTile;
    static constexpr bool ShortFoldGqa = PairGroups == 2;
    static constexpr bool PREFETCH_COLUMN_ROWS = ColumnGroup == 4 && INPUT_LAYOUT == FAGTiling950::Layout::TND;
    // The ordered BSND column kernel never splits Q. Leave the legacy scheduler unchanged.
    static constexpr bool OrderedMaskedBsnd = IS_DTM && IS_ATTEN_MASK && INPUT_LAYOUT == FAGTiling950::Layout::BSND;
#else
    static constexpr bool OrderedMaskedBsnd = false;
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
#ifdef FAG_DENSE_BSND_KERNEL
    // Fixed-dimension unmasked kernel: balanced split and overlapped gradients.
    static constexpr bool DenseWide = DenseDim == 256;
#endif
    using BlockMmadSdP = BlockMmadSdP_;
    using BlockMmaddQKV = BlockMmaddQKV_;
    using EpilogueScaledMaskSoftmax = EpilogueScaledMaskSoftmax_;
    using EpilogueSubMul = EpilogueSubMul_;

    // Methods
    CATLASS_DEVICE
    FlashAttentionScoreGrad950() {}

    CATLASS_DEVICE
    ~FlashAttentionScoreGrad950() {}

    CATLASS_DEVICE
    void Init(FAGKernelParams const& params)
    {
        tiling_ = reinterpret_cast<const __gm__ TilingData*>(params.tiling);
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
        cuSeqQGm_.SetGlobalBuffer((__gm__ int32_t*)params.cuSeqQlen);
        cuSeqKvGm_.SetGlobalBuffer((__gm__ int32_t*)params.cuSeqKvlen);
        // *Used* lengths (seqused); cu tensors above stay the region layout.
        seqUsedQGm_.SetGlobalBuffer((__gm__ int32_t*)params.seqUsedQ);
        seqUsedKvGm_.SetGlobalBuffer((__gm__ int32_t*)params.seqUsedKv);
#ifdef FAG_DENSE_BSND_KERNEL
        denseSplit_ = tiling_->splitQColumns != 0;
        denseNoClear_ = tiling_->skipDkvClear != 0;
        denseTotalQ_ = tiling_->totalQ;
#else
        hasSeqUsedQ_ = params.seqUsedQ != nullptr;
        hasSeqUsedKv_ = params.seqUsedKv != nullptr;
#endif

#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        ownedDqGm_.SetGlobalBuffer((__gm__ DataType*)params.dq);
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
        dqWorkspaceGm_.SetGlobalBuffer((__gm__ float*)(params.workspace + tiling_->dqOffset));
        dkWorkspaceGm_.SetGlobalBuffer((__gm__ float*)(params.workspace + tiling_->dkOffset));
        dvWorkspaceGm_.SetGlobalBuffer((__gm__ float*)(params.workspace + tiling_->dvOffset));

#ifndef FAG_DENSE_BSND_KERNEL
        earlyDkvCast_ = tiling_->earlyDkvCast != 0;
        dkUbPending_ = false;
        shortBiDir_ = tiling_->shortBiDir != 0;
        shortBiDirUniform_ = tiling_->shortBiDirUniform != 0;
        shortQ_ = tiling_->shortQ != 0;
        shortQUniformS1_ = tiling_->shortQUniformS1 != 0;
#endif
        if constexpr (IS_DTM) {
            dqDetWorkspaceGm_.SetGlobalBuffer((__gm__ float*)(params.workspace + tiling_->dqDetOffset));
            dkDetWorkspaceGm_.SetGlobalBuffer((__gm__ float*)(params.workspace + tiling_->dkDetOffset));
            dvDetWorkspaceGm_.SetGlobalBuffer((__gm__ float*)(params.workspace + tiling_->dvDetOffset));
            dkPrivGm_.SetGlobalBuffer((__gm__ float*)(params.workspace + tiling_->dkPrivOffset));
            dvPrivGm_.SetGlobalBuffer((__gm__ float*)(params.workspace + tiling_->dvPrivOffset));
#ifdef FAG_WIDE_DET_TND_KERNEL
            wideDeltaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.workspace + tiling_->deltaOffset));
            if (tiling_->detKind == fag_det::KIND_BAND_COLUMN) {
                dvPrivBf16Gm_.SetGlobalBuffer(
                    reinterpret_cast<__gm__ DataType*>(params.workspace + tiling_->dvPrivOffset));
                dk0PrivBf16Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(
                    params.workspace + tiling_->dvPrivOffset +
                    static_cast<uint64_t>(tiling_->usedCoreNum) * 2ULL * 128ULL * 256ULL * sizeof(DataType)));
            }
#endif
        }
        if constexpr (IS_DTM) {
            // BN2S2 cast outputs / TND length pointers (unused by the
            // non-deterministic instantiation).
            dkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(params.dk));
            dvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(params.dv));
            cuSeqQPtr_ = reinterpret_cast<__gm__ int32_t*>(params.cuSeqQlen);
            cuSeqKvPtr_ = reinterpret_cast<__gm__ int32_t*>(params.cuSeqKvlen);
#ifdef FAG_DENSE_BSND_KERNEL
        } else if (false) {
#else
        } else if (earlyDkvCast_ || tiling_->wideDvDirect != 0) {
#endif
            // Non-det early dk/dv: cube Fixpipe casts fp32 L0C → bf16 outputs
            // directly (skips FagPost dk/dv and the AIV cast path).
            dkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(params.dk));
            dvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(params.dv));
        }

        batchNum_ = static_cast<uint32_t>(tiling_->batch);
        qSeqlen_ = static_cast<uint32_t>(tiling_->qSeqlen);
        kvSeqlen_ = static_cast<uint32_t>(tiling_->kvSeqlen);
        qHeadNum_ = tiling_->qHeadNum;
        kvHeadNum_ = tiling_->kvHeadNum;
        groupNum_ = static_cast<uint32_t>(tiling_->groupSize);
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
#ifndef FAG_DENSE_BSND_KERNEL
        qkHeadDim_ = PlannedKernel ? 128U : tiling_->qkHeadDim;
        vHeadDim_ = PlannedKernel ? 128U : tiling_->vHeadDim;
        qBlockSize_ = PlannedKernel ? 128U : tiling_->qTile;
#endif
        kvBlockSize_ = PlannedKernel ? 128U : tiling_->kvTile;
#else
        if constexpr (ColumnGroup)
            groupNum_ = ColumnGroup;
        qkHeadDim_ = HeadDim ? HeadDim : (ColumnGroup || PlannedKernel) ? 128U : tiling_->qkHeadDim;
        vHeadDim_ = HeadDim ? HeadDim : (ColumnGroup || PlannedKernel) ? 128U : tiling_->vHeadDim;
        qBlockSize_ = (HeadDim || ColumnGroup || PlannedKernel) ? 128U : tiling_->qTile;
        kvBlockSize_ = (HeadDim || ColumnGroup || PlannedKernel) ? 128U : tiling_->kvTile;
#endif
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if constexpr (PairGroups == 4) {
            groupNum_ = 4;
            qkHeadDim_ = vHeadDim_ = qBlockSize_ = kvBlockSize_ = 128;
        }
        if constexpr (WideDenseSwizzle) {
            qSeqlen_ = kvSeqlen_ = 4096;
            qBlockSize_ = kvBlockSize_ = 128;
            qkHeadDim_ = vHeadDim_ = 256;
            groupNum_ = 1;
        }

        if constexpr (ShortFoldGqa) {
            qSeqlen_ = kvSeqlen_ = 256;
            qBlockSize_ = kvBlockSize_ = qkHeadDim_ = vHeadDim_ = 128;
            groupNum_ = 2;
        }
#endif
        coreNum_ = tiling_->usedCoreNum;
        continuousBlockNum_ = tiling_->continuousBlockNum;
        if constexpr (IS_DTM) {
            dtmVecCoreNum_ = tiling_->dqVecNum + tiling_->dkVecNum + tiling_->dvVecNum;
        }
        waveSize_ = static_cast<uint64_t>(coreNum_) * continuousBlockNum_;
        scaleValue_ = tiling_->scaleValue;
        softcapValue_ = tiling_->softcapValue;
        softcapInputScale_ = IS_SOFTCAP ? scaleValue_ / softcapValue_ : scaleValue_;

        if constexpr (IS_DTM) {
            // Det slot geometry must match fag_tiling.cpp: one slot is
            // qTile/kvTile rows of RoundUp(headDim, 8) floats.
            qkHeadDimAlign_ = (qkHeadDim_ + 7) / 8 * 8;
            vHeadDimAlign_ = (vHeadDim_ + 7) / 8 * 8;
            dqDetSlotElems_ = static_cast<uint64_t>(qBlockSize_) * qkHeadDimAlign_;
            dkDetSlotElems_ = static_cast<uint64_t>(kvBlockSize_) * qkHeadDimAlign_;
            dvDetSlotElems_ = static_cast<uint64_t>(kvBlockSize_) * vHeadDimAlign_;
            detBn2s2_ = tiling_->detSchedule == static_cast<uint32_t>(FAGTiling950::DetSchedule::BN2S2);
            if (detBn2s2_) {
                // opst arch35 BN2S2 schedule: every cube core runs the same
                // round sequence; the schedule itself provides dq/dk/dv
                // determinism, so no per-round reducer or det slot is used.
                detShape_.batch = static_cast<int64_t>(batchNum_);
                detShape_.qSeqLen = static_cast<int64_t>(qSeqlen_);
                detShape_.kvSeqLen = static_cast<int64_t>(kvSeqlen_);
                detShape_.qHeadNum = static_cast<int64_t>(qHeadNum_);
                detShape_.kvHeadNum = static_cast<int64_t>(kvHeadNum_);
                detShape_.groupNum = static_cast<int64_t>(groupNum_);
                detShape_.qTile = static_cast<int64_t>(qBlockSize_);
                detShape_.kvTile = static_cast<int64_t>(kvBlockSize_);
                detShape_.coreNum = static_cast<int64_t>(coreNum_);
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                detKind_ = tiling_->detKind;
#else
                detKind_ = PairGroups == 4 ? fag_det::KIND_SHORT_PAIR
                           : ColumnGroup   ? fag_det::KIND_BALANCED_COLUMN
                           : HeadDim       ? (IS_ATTEN_MASK ? fag_det::KIND_HEAD_CAUSAL : fag_det::KIND_HEAD_DENSE)
                                           : tiling_->detKind;
#endif
                detColumnRounds_ = tiling_->detColumnRounds == 0 ? 1 : tiling_->detColumnRounds;
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                detBufNum_ = tiling_->detBufNum == 0 ? 1 : tiling_->detBufNum;
                detPrivDkv_ = tiling_->detPrivDkv != 0;
#else
                detBufNum_ = ColumnGroup || HeadDim || tiling_->detBufNum == 0 ? 1 : tiling_->detBufNum;
                detPrivDkv_ = (ColumnGroup || HeadDim || tiling_->detPrivDkv != 0);
#endif
                dkPrivSlotElems_ = static_cast<uint64_t>(kvBlockSize_) * qkHeadDimAlign_;
                dvPrivSlotElems_ = static_cast<uint64_t>(kvBlockSize_) * vHeadDimAlign_;
                totalRounds_ = static_cast<uint32_t>(tiling_->detMaxRound);
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
                if constexpr (HeadDim != 0) {
                    const uint32_t heads = batchNum_ * kvHeadNum_, remainder = heads % coreNum_;
                    if (!earlyDkvCast_ && tiling_->detCastChunkRows && remainder && 4 * remainder <= coreNum_) {
                        tailHead_ = heads - remainder;
                        tailStart_ = (heads / coreNum_) * (IS_ATTEN_MASK ? 10U : 16U);
                        totalRounds_ = tailStart_ + 4;
                    }
                }
#endif
                totalBlockNum_ = static_cast<uint64_t>(totalRounds_) * waveSize_;

                // Use the host's UB-budgeted chunk size. The cast tail must
                // remain disjoint from both live pipeline slots.
                if (detPrivDkv_) {
                    castChunkRows_ = tiling_->detCastChunkRows;
                    const uint64_t inCol = qkHeadDimAlign_ > vHeadDimAlign_ ? qkHeadDimAlign_ : vHeadDimAlign_;
                    const uint64_t headCol = qkHeadDim_ > vHeadDim_ ? qkHeadDim_ : vHeadDim_;
                    const uint64_t castInBytes =
                        RoundUp<32>(static_cast<uint64_t>(castChunkRows_) * inCol * sizeof(float));
                    const uint64_t castOutBytes =
                        RoundUp<32>(static_cast<uint64_t>(castChunkRows_) * headCol * sizeof(DataType));
                    castInUb_ =
                        resource.ubBuf.template GetBufferByByte<float>(tiling_->ubSize - castInBytes - castOutBytes);
                    castOutUb_ = resource.ubBuf.template GetBufferByByte<DataType>(tiling_->ubSize - castOutBytes);
                }
            } else {
                // Every core derives the same total task/round count so that
                // the v1 round-end SyncAll barriers are joined uniformly,
                // independent of how many tasks each core actually issued.
                totalBlockNum_ = 0;
                for (uint32_t b = 0; b < batchNum_; ++b) {
                    uint64_t qStart = 0, kvStart = 0;
                    uint32_t s1Len = 0, s2Len = 0;
                    GetBatchShape(b, qStart, kvStart, s1Len, s2Len);
                    const uint32_t s1BlkNum = static_cast<uint32_t>(CeilDiv(s1Len, qBlockSize_));
                    totalBlockNum_ += kvHeadNum_ * groupNum_ * CountValidS2Blocks(s1Len, s2Len, s1BlkNum);
                }
                totalRounds_ = static_cast<uint32_t>(CeilDiv(totalBlockNum_, waveSize_));
            }
        }

        // L1 layout:
        //   [P ping][P pong][dS ping][dS pong] | cube working via Mm12L1Offset
        //   cube: [RES_KT|RES_K half][RES_VT][Q0][Q1][DY0][DY1]
        //   Q/DY ping-pong by taskId%2; D<=128 packs RowMajor K above K^T.
        const uint32_t l1TileBytes = qBlockSize_ * kvBlockSize_ * sizeof(DataType);
        const uint32_t l1PBaseOffset = 0;
        const uint32_t l1dSBaseOffset = TASK_PINGPONG * l1TileBytes;
        for (uint32_t i = 0; i < TASK_PINGPONG; ++i) {
            l1PTensor[i] = resource.l1Buf.template GetBufferByByte<DataType>(l1PBaseOffset + i * l1TileBytes);
            l1dSTensor[i] = resource.l1Buf.template GetBufferByByte<DataType>(l1dSBaseOffset + i * l1TileBytes);
        }

        // Per-AIV UB layout.  Ping and pong each own one complete half of UB:
        //   ping: [mm1Res][mm2Res][attenMask][LSE][P(NZ, M+1 padding)][dS(NZ, M+1 padding)][delta]
        //   pong: [mm1Res][mm2Res][attenMask][LSE][P(NZ, M+1 padding)][dS(NZ, M+1 padding)][delta]
        // Fixpipe SPLIT_M: half M per AIV. SINGLE_VEC+NO_SPLIT: full M on AIV0.
        // Offsets come from fag_ub_layout.hpp (also used by host CheckLegacyUb).
        static_assert(sizeof(DataType) == FagUbLayout::P_ELEMENT_BYTES, "FagUbLayout assumes 2-byte P/dS elements");
        const FagUbLayout::PipelineSlots ubSlots =
#ifdef FAG_DENSE_BSND_KERNEL
            FagUbLayout::MakePipelineSlots(qBlockSize_, SINGLE_VEC, false);
#else
            FagUbLayout::MakePipelineSlots(qBlockSize_, SINGLE_VEC, tiling_->dkCastInUb != 0);
#endif
        const uint32_t mm1SlotOffset = ubSlots.mm1;
        const uint32_t mm2SlotOffset = ubSlots.mm2;
        const uint32_t attenMaskSlotOffset = ubSlots.attenMask;
        const uint32_t lseSlotOffset = ubSlots.lse;
        const uint32_t pSlotOffset = ubSlots.p;
        const uint32_t dSSlotOffset = ubSlots.dS;
        const uint32_t deltaSlotOffset = ubSlots.delta;
        const uint32_t pingPongHalfBytes = ubSlots.halfBytes;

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

#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND && IS_ATTEN_MASK && !SINGLE_VEC && !HeadDim &&
                      !ColumnGroup && !IS_SOFTCAP) {
            partialDelta_ =
                tiling_->detHeadDkToUb && detKind_ == fag_det::KIND_BALANCED_COLUMN && tiling_->detDenseFirst == 5 &&
                groupNum_ == 1 && detColumnRounds_ == 6 && qSeqlen_ > 256 && qSeqlen_ < 384 && !tiling_->dkCastInUb &&
                FagUbLayout::PipelineBytes(128, false, false) + 2 * 32 * 128 * sizeof(DataType) <= tiling_->ubSize;
        }
#endif
#ifdef FAG_DENSE_BSND_KERNEL
        if (false) {
#else
        if (tiling_->dkCastInUb != 0) {
#endif
            const uint32_t dkUbOffset = TASK_PINGPONG * pingPongHalfBytes;
            inlineDkUb_ = resource.ubBuf.template GetBufferByByte<float>(dkUbOffset);
            inlineDkOutUb_ = resource.ubBuf.template GetBufferByByte<DataType>(dkUbOffset + 64U * 128U * sizeof(float));
        }
#ifdef FAG_WIDE_DET_TND_KERNEL
        if (WideUsesUbDk1()) {
            // Compact single-buffered P/dS/mask/scalar UB layout frees 64KB for V1-V2 idle-window
            // direct L0C->UB dK_1 accumulation for Causal (4K & 32K).
            // - castInUb_ (16KB) reuses idle post-V2 ubPTensor[0] (read by PIPE_V only).
            // - castOutUb_ (8KB) & wideColdDeltaUb_ (8KB) intentionally share tail UB
            //   [240640, 248832) across disjoint time windows (never live simultaneously),
            //   keeping attenMaskUbTensor[0] unaliased and avoiding HBM MTE3 drain stalls.
            ubMm1ResTensor[0] = resource.ubBuf.template GetBufferByByte<float>(0U);
            ubMm1ResTensor[1] = resource.ubBuf.template GetBufferByByte<float>(32768U);
            ubMm2ResTensor[0] = resource.ubBuf.template GetBufferByByte<float>(65536U);
            ubMm2ResTensor[1] = resource.ubBuf.template GetBufferByByte<float>(98304U);
            ubPTensor[0] = ubPTensor[1] = resource.ubBuf.template GetBufferByByte<DataType>(131072U);
            ubDSTensor[0] = ubDSTensor[1] = resource.ubBuf.template GetBufferByByte<DataType>(147712U);
            attenMaskUbTensor[0] = attenMaskUbTensor[1] = resource.ubBuf.template GetBufferByByte<uint8_t>(164352U);
            lseUbTensor[0] = lseUbTensor[1] = resource.ubBuf.template GetBufferByByte<float>(172544U);
            deltaUbTensor[0] = deltaUbTensor[1] = resource.ubBuf.template GetBufferByByte<float>(172800U);
            wideDeltaUb_ = resource.ubBuf.template GetBufferByByte<float>(173056U);
            wideDk1RecvUb_ = resource.ubBuf.template GetBufferByByte<float>(175104U);
            wideDk1AccumUb_ = resource.ubBuf.template GetBufferByByte<float>(207872U);
            wideColdDeltaUb_ = resource.ubBuf.template GetBufferByByte<float>(240640U);
            castInUb_ = resource.ubBuf.template GetBufferByByte<float>(131072U);
            castOutUb_ = resource.ubBuf.template GetBufferByByte<DataType>(240640U);
            castChunkRows_ = 16U;
        } else {
            // SWA (KIND_BAND_COLUMN): full double-buffered P/dS/mask/scalar pipeline + disjoint
            // 16-row castInUb_ (16KB), castOutUb_ (8KB), and 8x64-float wideDeltaUb_ (2KB).
            const uint32_t wideBase = TASK_PINGPONG * pingPongHalfBytes;
            castInUb_ = resource.ubBuf.template GetBufferByByte<float>(wideBase);
            castOutUb_ = resource.ubBuf.template GetBufferByByte<DataType>(wideBase + 16U * 256U * sizeof(float));
            wideDeltaUb_ = resource.ubBuf.template GetBufferByByte<float>(
                wideBase + 16U * 256U * (sizeof(float) + sizeof(DataType)));
            wideColdDeltaUb_ = castInUb_;
            castChunkRows_ = 16U;
        }
#endif
#ifndef FAG_DENSE_BSND_KERNEL
        if (batchNum_ != 0 && qBlockSize_ != 0 && kvBlockSize_ != 0) {
            LoadDecoderBatch();
        }
#endif
        InitEvents();
    }

    CATLASS_DEVICE
    void operator()(FAGKernelParams const& params)
    {
        constexpr bool fixedTiny = IS_DTM && INPUT_LAYOUT == FAGTiling950::Layout::BSND;
        if constexpr ((fixedTiny || (SINGLE_VEC && !IS_DTM && INPUT_LAYOUT == FAGTiling950::Layout::TND)) &&
                      IS_ATTEN_MASK && !IS_SOFTCAP && (!fixedTiny || std::is_same_v<DataType, bfloat16_t>)) {
            const auto* tiling = reinterpret_cast<const __gm__ FAGTiling950::FAGTilingData*>(params.tiling);
            if (tiling->tinyVector != 0) {
#ifdef __DAV_VEC__
                FagTiny::Run<DataType, fixedTiny>(params, tiling);
#endif
                return;
            }
        }
        Init(params);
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
        epiloguePre_.Init(resource, params.workspace, params.tiling);
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        constexpr bool overlapDelta = PairGroups == 4 && !SINGLE_VEC && !IS_ATTEN_MASK;
        epilogueSoftmaxGradFront_.template Init<overlapDelta>(resource, params.dout, params.out, params.workspace,
                                                              params.tiling);
#else
        epilogueSoftmaxGradFront_.Init(resource, params.dout, params.out, params.workspace, params.tiling);
#endif
#ifndef FAG_DENSE_BSND_KERNEL
        epilogueDetAdd_.Init(resource, params.dq, params.cuSeqQlen, params.cuSeqKvlen, params.workspace, params.tiling);
#endif
        epiloguePost_.Init(resource, params.dq, params.dk, params.dv, params.workspace, params.tiling);
        const uint32_t vectorCoreNum = coreNum_ * subBlockNum;
        // A/B: splitting AIVs across Pre || SoftmaxGradFront slowed mid-seq
        // (~1.20x → ~1.27x); keep them sequential on the full vector grid.
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        // Every full row and column in the pair plan has a first-writer overwrite.
        if constexpr (PairGroups != 4)
#endif
            epiloguePre_(vectorBlockIdx, vectorCoreNum, vWaitMte3Ping);
#ifdef FAG_WIDE_DET_TND_KERNEL
        if (!WideUsesInlineDelta())
            epilogueSoftmaxGradFront_(vectorBlockIdx, vectorCoreNum, mte3WaitMte2Ping, mte3WaitMte2Pong, vWaitMte2Ping,
                                      vWaitMte2Pong, vWaitMte3Ping, vWaitMte3Pong);
#else
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if (!UseOwnedDelta())
#endif
            epilogueSoftmaxGradFront_(vectorBlockIdx, vectorCoreNum, mte3WaitMte2Ping, mte3WaitMte2Pong, vWaitMte2Ping,
                                      vWaitMte2Pong, vWaitMte3Ping, vWaitMte3Pong);
#endif
#endif /* __DAV_VEC__ */
#ifdef FAG_WIDE_DET_TND_KERNEL
        if (!WideUsesInlineDelta()) {
            AscendC::SyncAll<false>();
        }
        RunTasksWideDetTnd(coreIdx, subBlockIdx);
        return;
#else
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if constexpr (PairGroups == 4 && !SINGLE_VEC && !IS_ATTEN_MASK)
            AscendC::SyncAll<true>();
        else
#endif
            AscendC::SyncAll<false>();
#ifdef FAG_DENSE_BSND_KERNEL
        RunDense(coreIdx, subBlockIdx);
#else
        RunTasks<PlannedKernel>(coreIdx, subBlockIdx);
#endif
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if (HeadDim && tailStart_ != ~0U)
            AscendC::PipeBarrier<PIPE_ALL>();
#endif
        AscendC::SyncAll<false>();
#ifdef __DAV_VEC__
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if constexpr (HeadDim != 0) {
            if (!earlyDkvCast_ && castChunkRows_) {
                const uint32_t head = tailHead_ + coreIdx / 4;
                if (tailStart_ != ~0U && head < batchNum_ * kvHeadNum_) {
                    CastHeadRows(head / kvHeadNum_, head % kvHeadNum_, (coreIdx % 4) * 128, 128, subBlockIdx);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
                }
                return;
            }
        }
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
        epiloguePost_(vectorBlockIdx, vectorCoreNum, mte3WaitMte2Ping, mte3WaitMte2Pong, vWaitMte2Ping, vWaitMte2Pong,
                      vWaitMte3Ping, vWaitMte3Pong);
#endif
#endif /* FAG_WIDE_DET_TND_KERNEL */
    }

  private:
    using TilingData = FAGTiling950::FAGTilingData;

#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    CATLASS_DEVICE bool UseHeadDkSlot() const
    {
        return (HeadDim == 128 || tiling_->detHeadDkToUb) && !earlyDkvCast_ && tiling_->wideDvDirect &&
               !tiling_->dkCastInUb;
    }
    bool headDkPending_[TASK_PINGPONG]{};
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
    CATLASS_DEVICE
    void InitEvents()
    {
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
        if constexpr (IS_DTM) {
            // BN2S2 dk/dv cast (AIV): single alternating set shared by dk/dv.
            castMte3ToMte2_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>());
            castMte2ToV_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>());
            castVToMte3_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>());
#ifdef FAG_WIDE_DET_TND_KERNEL
            castMte2ToMte3_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE3>());
#endif
#ifdef FAG_DENSE_BSND_KERNEL
        } else if (false) {
#else
        } else if (earlyDkvCast_ || tiling_->wideDvDirect != 0) {
#endif
            castMte3ToMte2_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>());
            castMte2ToV_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_V>());
            castVToMte3_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_MTE3>());
        }
    }

    // The host column plan proves identical packed Q and KV lengths with
    // no seqused overrides. Only one cumulative-length stream is needed.
    CATLASS_DEVICE
    void GetPlannedBatchShape(uint32_t batch, uint64_t& begin, uint32_t& length)
    {
        begin = batch == 0 ? 0U : static_cast<uint64_t>(cuSeqQGm_.GetValue(batch - 1));
        length = static_cast<uint32_t>(static_cast<uint64_t>(cuSeqQGm_.GetValue(batch)) - begin);
    }

    CATLASS_DEVICE
    void GetBatchShape(uint32_t batchIdx, uint64_t& qBatchStart, uint64_t& kvBatchStart, uint32_t& s1Length,
                       uint32_t& s2Length)
    {
        if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND) {
            const uint64_t qEnd = static_cast<uint64_t>(cuSeqQGm_.GetValue(batchIdx));
            const uint64_t kvEnd = static_cast<uint64_t>(cuSeqKvGm_.GetValue(batchIdx));
            qBatchStart = batchIdx == 0 ? 0 : static_cast<uint64_t>(cuSeqQGm_.GetValue(batchIdx - 1));
            kvBatchStart = batchIdx == 0 ? 0 : static_cast<uint64_t>(cuSeqKvGm_.GetValue(batchIdx - 1));
            // *Used* lengths from seqused when provided; batch starts stay on cu.
            s1Length = hasSeqUsedQ_ ? static_cast<uint32_t>(seqUsedQGm_.GetValue(batchIdx))
                                    : static_cast<uint32_t>(qEnd - qBatchStart);
            s2Length = hasSeqUsedKv_ ? static_cast<uint32_t>(seqUsedKvGm_.GetValue(batchIdx))
                                     : static_cast<uint32_t>(kvEnd - kvBatchStart);
        } else {
            s1Length = qSeqlen_;
            s2Length = kvSeqlen_;
            qBatchStart = static_cast<uint64_t>(batchIdx) * s1Length;
            kvBatchStart = static_cast<uint64_t>(batchIdx) * s2Length;
        }
    }

    CATLASS_DEVICE
    void GetValidS1BlockRange(uint32_t s1Length, uint32_t s2Length, uint32_t s2BlockIdx, uint32_t& firstValidS1,
                              uint32_t& validS1Num)
    {
        validS1Num = 0;
        // No mask: every S1 block is valid.
        if constexpr (!IS_ATTEN_MASK) {
            validS1Num = static_cast<uint32_t>(CeilDiv(s1Length, qBlockSize_));
            return;
        }
        firstValidS1 = 0;
        const int64_t s2Start = static_cast<int64_t>(s2BlockIdx) * kvBlockSize_;
        const int64_t delta = static_cast<int64_t>(s2Length) - s1Length;
        // Causal: only the first S1 block is restricted; the range extends
        // to the final Q block, without a left-window or KV-tail calculation.
        if (tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::CAUSAL)) {
            const int64_t s1IdxUp = Max(static_cast<int64_t>(0), s2Start - delta);
            if (s1IdxUp >= s1Length) {
                return;
            }
            firstValidS1 = static_cast<uint32_t>(s1IdxUp / qBlockSize_);
            validS1Num = static_cast<uint32_t>(CeilDiv(s1Length, qBlockSize_)) - firstValidS1;
            return;
        }

        // BAND: both S1 boundaries depend on the window and actual KV tile size.
        const int64_t s1IdxUp =
            tiling_->s2Token == INT32_MAX ? 0 : Max(static_cast<int64_t>(0), s2Start - delta - tiling_->s2Token);
        const int64_t s2RealSize = Min(static_cast<int64_t>(kvBlockSize_), static_cast<int64_t>(s2Length) - s2Start);
        const int64_t s1IdxDown = tiling_->s1Token == INT32_MAX ? s1Length
                                                                : Min(static_cast<int64_t>(s1Length),
                                                                      s2Start + s2RealSize - delta + tiling_->s1Token);
        if (s1IdxUp >= s1IdxDown) {
            return;
        }
        firstValidS1 = static_cast<uint32_t>(s1IdxUp / qBlockSize_);
        validS1Num = static_cast<uint32_t>((s1IdxDown + qBlockSize_ - 1) / qBlockSize_) - firstValidS1;
    }

    CATLASS_DEVICE
    uint64_t CountValidS1Blocks(uint32_t s1Length, uint32_t s2Length, uint32_t s2BlockNum)
    {
        uint64_t count = 0;
        for (uint32_t s2BlockIdx = 0; s2BlockIdx < s2BlockNum; ++s2BlockIdx) {
            uint32_t firstValidS1 = 0;
            uint32_t validS1Num = 0;
            GetValidS1BlockRange(s1Length, s2Length, s2BlockIdx, firstValidS1, validS1Num);
            count += validS1Num;
        }
        return count;
    }

    // Deterministic axis order (b -> n2 -> s1 -> g -> s2) scans s1 outer and
    // s2 inner, so the per-s1 valid s2-block count is the segment length.
    CATLASS_DEVICE
    uint32_t ValidS2BlockNum(uint32_t s1Length, uint32_t s2Length, uint32_t s1BlockIdx)
    {
        if constexpr (!IS_ATTEN_MASK) {
            const uint32_t s2BlockNum = static_cast<uint32_t>(CeilDiv(s2Length, kvBlockSize_));
            return s2BlockNum;
        }
        const int64_t s1Start = static_cast<int64_t>(s1BlockIdx) * qBlockSize_;
        if (s1Start >= s1Length || s2Length == 0) {
            return 0;
        }
        const int64_t s1RealSize = Min(static_cast<int64_t>(qBlockSize_), static_cast<int64_t>(s1Length) - s1Start);
        const int64_t s1End = s1Start + s1RealSize;
        int64_t firstCol = 0;
        int64_t endCol = s2Length;
        if constexpr (IS_ATTEN_MASK) {
            const int64_t delta = static_cast<int64_t>(s2Length) - s1Length;
            if (tiling_->s1Token != INT32_MAX) {
                firstCol = Max(static_cast<int64_t>(0), s1Start + delta - tiling_->s1Token);
            }
            if (tiling_->s2Token != INT32_MAX) {
                endCol = Min(endCol, s1End + delta + tiling_->s2Token);
            }
        }
        if (firstCol >= endCol) {
            return 0;
        }
        return static_cast<uint32_t>((endCol + kvBlockSize_ - 1) / kvBlockSize_ - firstCol / kvBlockSize_);
    }

    CATLASS_DEVICE
    uint32_t LastValidS2Block(uint32_t s1Length, uint32_t s2Length, uint32_t s1BlockIdx)
    {
        // Requires ValidS2BlockNum > 0.
        int64_t endCol = s2Length;
        if constexpr (IS_ATTEN_MASK) {
            if (tiling_->s2Token != INT32_MAX) {
                const int64_t s1Start = static_cast<int64_t>(s1BlockIdx) * qBlockSize_;
                const int64_t s1RealSize =
                    Min(static_cast<int64_t>(qBlockSize_), static_cast<int64_t>(s1Length) - s1Start);
                const int64_t s1End = s1Start + s1RealSize;
                endCol = Min(endCol, s1End + static_cast<int64_t>(s2Length) - s1Length + tiling_->s2Token);
            }
        }
        return static_cast<uint32_t>((endCol + kvBlockSize_ - 1) / kvBlockSize_ - 1);
    }

    CATLASS_DEVICE
    uint64_t CountValidS2Blocks(uint32_t s1Length, uint32_t s2Length, uint32_t s1BlockNum)
    {
        uint64_t count = 0;
        for (uint32_t s1BlockIdx = 0; s1BlockIdx < s1BlockNum; ++s1BlockIdx) {
            count += ValidS2BlockNum(s1Length, s2Length, s1BlockIdx);
        }
        return count;
    }

    CATLASS_DEVICE
    void LoadDecoderBatch()
    {
        GetBatchShape(decoderBatchIdx_, decoderQBatchStart_, decoderKvBatchStart_, decoderS1Length_, decoderS2Length_);
        decoderS1BlockNum_ = static_cast<uint32_t>(CeilDiv(decoderS1Length_, qBlockSize_));
        decoderS2BlockNum_ = static_cast<uint32_t>(CeilDiv(decoderS2Length_, kvBlockSize_));
        if constexpr (IS_DTM) {
            // Axis order b -> n2 -> s1 -> g -> s2: per-s1 valid s2 counts.
            decoderValidS2PerN2_ = CountValidS2Blocks(decoderS1Length_, decoderS2Length_, decoderS1BlockNum_);
            decoderBatchBlockNum_ = kvHeadNum_ * groupNum_ * decoderValidS2PerN2_;
            decoderN2Idx_ = 0;
            decoderS1BlockIdx_ = 0;
            decoderS1BlockBegin_ = 0;
        } else {
            decoderValidS1PerN2_ = CountValidS1Blocks(decoderS1Length_, decoderS2Length_, decoderS2BlockNum_);
            decoderBatchBlockNum_ = kvHeadNum_ * groupNum_ * decoderValidS1PerN2_;
            decoderN2Idx_ = 0;
            decoderS2BlockIdx_ = 0;
            decoderS2BlockBegin_ = 0;
        }
    }

    CATLASS_DEVICE
    void FillBlockInfo(uint64_t blockId, uint32_t n2Idx, uint32_t groupIdx, uint32_t s1BlockIdx, uint32_t s2BlockIdx,
                       FAGBlockInfo& block)
    {
        const uint32_t s1Start = s1BlockIdx * qBlockSize_;
        const uint32_t s2Start = s2BlockIdx * kvBlockSize_;
        const uint64_t totalS1Start = decoderQBatchStart_ + s1Start;
        const uint64_t totalS2Start = decoderKvBatchStart_ + s2Start;
        const uint64_t qHeadIdx = static_cast<uint64_t>(n2Idx) * groupNum_ + groupIdx;

        block.blockId = blockId;
        block.batchIdx = decoderBatchIdx_;
        block.n2Idx = n2Idx;
        block.groupIdx = groupIdx;
        block.s1BlockIdx = s1BlockIdx;
        block.s2BlockIdx = s2BlockIdx;
        block.s1Start = s1Start;
        block.s2Start = s2Start;
        block.curBatchS1 = decoderS1Length_;
        block.curBatchS2 = decoderS2Length_;
        block.s1Extend = Min(qBlockSize_, decoderS1Length_ - s1Start);
        block.s2Extend = Min(kvBlockSize_, decoderS2Length_ - s2Start);
        block.totalS1Start = totalS1Start;
        block.totalS2Start = totalS2Start;
        block.qOffset = (totalS1Start * qHeadNum_ + qHeadIdx) * qkHeadDim_;
        block.kOffset = (totalS2Start * kvHeadNum_ + n2Idx) * qkHeadDim_;
        block.vOffset = (totalS2Start * kvHeadNum_ + n2Idx) * vHeadDim_;
        block.doutOffset = (totalS1Start * qHeadNum_ + qHeadIdx) * vHeadDim_;
        // TODO: M方向划分和MM1输出一致
        block.firstHalfRealS1 = SINGLE_VEC ? block.s1Extend : CeilDiv(block.s1Extend, 2U);
    }

    // Fill one task from the opst BN2S2 schedule coordinate.  BSND uses the
    // uniform global shape; TND reads the per-batch cumulative lengths.
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    template <bool Column = false>
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
    CATLASS_DEVICE void FillBlockInfoBn2s2(uint64_t blockId, const fag_det::Coord& c, FAGBlockInfo& block)
    {
        uint32_t s1Len = qSeqlen_;
        uint32_t s2Len = kvSeqlen_;
        uint64_t qBatchStart = 0;
        uint64_t kvBatchStart = 0;
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
        if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND) {
#else
        if constexpr (Column) {
            qBatchStart = kvBatchStart = laneTokenStart_;
            s1Len = s2Len = laneLength_;
        } else if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND) {
#endif
            qBatchStart = c.batch == 0 ? 0 : static_cast<uint64_t>(cuSeqQPtr_[c.batch - 1]);
            kvBatchStart = c.batch == 0 ? 0 : static_cast<uint64_t>(cuSeqKvPtr_[c.batch - 1]);
            s1Len = static_cast<uint32_t>(static_cast<uint64_t>(cuSeqQPtr_[c.batch]) - qBatchStart);
            s2Len = static_cast<uint32_t>(static_cast<uint64_t>(cuSeqKvPtr_[c.batch]) - kvBatchStart);
        } else {
            qBatchStart = static_cast<uint64_t>(c.batch) * qSeqlen_;
            kvBatchStart = static_cast<uint64_t>(c.batch) * kvSeqlen_;
        }

        const uint32_t s1Start = static_cast<uint32_t>(c.s1) * qBlockSize_;
        const uint32_t s2Start = static_cast<uint32_t>(c.s2) * kvBlockSize_;
        const uint64_t totalS1Start = qBatchStart + s1Start;
        const uint64_t totalS2Start = kvBatchStart + s2Start;
        const uint64_t qHeadIdx = static_cast<uint64_t>(c.n2) * groupNum_ + c.g;

        block.blockId = blockId;
        block.batchIdx = static_cast<uint32_t>(c.batch);
        block.n2Idx = static_cast<uint32_t>(c.n2);
        block.groupIdx = static_cast<uint32_t>(c.g);
        block.s1BlockIdx = static_cast<uint32_t>(c.s1);
        block.s2BlockIdx = static_cast<uint32_t>(c.s2);
        block.s1Start = s1Start;
        block.s2Start = s2Start;
        block.curBatchS1 = s1Len;
        block.curBatchS2 = s2Len;
        block.s1Extend = Min(qBlockSize_, s1Len - s1Start);
        block.s2Extend = Min(kvBlockSize_, s2Len - s2Start);
        block.totalS1Start = totalS1Start;
        block.totalS2Start = totalS2Start;
        block.qOffset = (totalS1Start * qHeadNum_ + qHeadIdx) * qkHeadDim_;
        block.kOffset = (totalS2Start * kvHeadNum_ + c.n2) * qkHeadDim_;
        block.vOffset = (totalS2Start * kvHeadNum_ + c.n2) * vHeadDim_;
        block.doutOffset = (totalS1Start * qHeadNum_ + qHeadIdx) * vHeadDim_;
        block.firstHalfRealS1 = SINGLE_VEC ? block.s1Extend : CeilDiv(block.s1Extend, 2U);
        // Default to independent C1/C2 loads and dK/dV accumulation.
        block.loadKv = true;
        block.initDkv = true;
        block.flushDkv = true;

        // Private dk/dv accumulator layout: which fold buffer this task
        // belongs to and the real column each buffer accumulates.
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if constexpr (Column) {
            block.detBufNum = 1;
            block.detFoldValid[0] = 1;
            block.detFoldN2[0] = block.n2Idx;
            block.detFoldS2Start[0] = totalS2Start;
            block.detFoldS2Extend[0] = block.s2Extend;
            return;
        }
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
        block.detParity = c.parity;
        block.detBufNum = detBufNum_;
        for (uint32_t p = 0; p < 2; ++p) {
            block.detFoldValid[p] = c.foldValid[p];
            block.detFoldN2[p] = static_cast<uint32_t>(c.foldN2[p]);
            if (c.foldValid[p] == 0) {
                block.detFoldS2Start[p] = 0;
                block.detFoldS2Extend[p] = 0;
                continue;
            }
            const uint32_t foldS2Start = static_cast<uint32_t>(c.foldS2[p]) * kvBlockSize_;
            // Packed row start of the fold column's batch: for TND it is the
            // cumulative length (batches may differ), for BSND it is the
            // uniform batch stride.  Fold buffers other than the task's own
            // column (p == 1) only occur for the BSND causal zip.
            uint64_t foldKvStart = 0;
            if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND) {
                foldKvStart = c.foldBatch[p] == 0 ? 0 : static_cast<uint64_t>(cuSeqKvPtr_[c.foldBatch[p] - 1]);
            } else {
                foldKvStart = static_cast<uint64_t>(c.foldBatch[p]) * kvSeqlen_;
            }
            block.detFoldS2Start[p] = foldKvStart + foldS2Start;
            block.detFoldS2Extend[p] = Min(kvBlockSize_, s2Len - foldS2Start);
        }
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

    CATLASS_DEVICE
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    bool DecodeBalancedColumn(uint64_t blockId, uint64_t core, uint64_t round, FAGBlockInfo& block)
    {
        const bool causalPlan = ColumnGroup == 4
                                    ? IS_ATTEN_MASK
                                    : tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::CAUSAL);
        if (round == laneEndRound_) {
            if (laneCursor_ == tiling_->tndCausalP1[core + 1])
                return false;
            const uint32_t id = laneCursor_++;
            uint32_t tiles = (qSeqlen_ + qBlockSize_ - 1) / qBlockSize_;
            if (ColumnGroup != 4 && tiling_->detDenseFirst == 6) {
                const uint32_t slot = id - tiling_->tndCausalP1[core];
                const uint32_t slice = tiling_->tndCausalP2[core];
                const uint32_t begin = slice & 255U, end = (slice >> 8) & 255U;
                const bool sharedHead = slot >= begin && slot < end;
                const uint32_t head = sharedHead ? slice >> 16 : core;
                const uint32_t col = slot < end ? slot : slot - (end - begin);
                laneColumn_ = ((head / kvHeadNum_) << 12) | ((head % kvHeadNum_) << 8) | col;
                laneStart_ = round;
                laneFirstRows_ = col ? 0U : ~0U;
            } else if (ColumnGroup != 4 && tiling_->detDenseFirst == 5) {
                const uint32_t begin = tiling_->tndCausalP1[core];
                const uint32_t end = tiling_->tndCausalP1[core + 1];
                const uint32_t reverse = end - 1 - (id - begin);
                const uint32_t head = reverse / tiles;
                const uint32_t lo = begin > head * tiles ? begin : head * tiles;
                const uint32_t hi = end < (head + 1) * tiles ? end : (head + 1) * tiles;
                const uint32_t col = lo % tiles + hi - 1 - reverse;
                laneColumn_ = ((head / kvHeadNum_) << 12) | ((head % kvHeadNum_) << 8) | col;
                laneStart_ = round;
                laneFirstRows_ = col ? 0U : ~0U;
            } else if (causalPlan) {
                const uint32_t local = id - tiling_->tndCausalP1[core];
                const auto* entry = &tiling_->columnPlan[core][4 * local];
                laneColumn_ = entry[0];
                laneStart_ = entry[1] * groupNum_;
                laneFirstRows_ = static_cast<uint32_t>(entry[2]) | (static_cast<uint32_t>(entry[3]) << 16);
            } else {
                const uint64_t packed = tiling_->tndCausalP2[id / 4];
                laneColumn_ = static_cast<uint16_t>(packed >> (16 * (id % 4)));
                if (tiling_->detDenseFirst) {
                    const uint64_t masks = tiling_->tndPrefix[id / 4];
                    laneFirstRows_ = static_cast<uint16_t>(masks >> (16 * (id % 4)));
                }
            }
            if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND) {
                const uint32_t b = laneColumn_ >> 12;
                laneTokenStart_ = b ? cuSeqQPtr_[b - 1] : 0;
                laneLength_ = cuSeqQPtr_[b] - laneTokenStart_;
                tiles = (laneLength_ + qBlockSize_ - 1) / qBlockSize_;
            } else {
                laneTokenStart_ = static_cast<uint64_t>(laneColumn_ >> 12) * qSeqlen_;
                laneLength_ = qSeqlen_;
            }
            laneTiles_ = tiles;
            laneGroup_ = 0;
            const uint32_t col = laneColumn_ & 255U;
            laneRow_ = causalPlan ? col : (round / groupNum_ + col) % tiles;
            if (causalPlan)
                laneEndRound_ = laneStart_ + (tiles - (laneColumn_ & 255U)) * groupNum_;
            else
                laneEndRound_ += tiles * groupNum_;
        }
        if (round >= laneEndRound_ || (causalPlan && round < laneStart_))
            return false;
        fag_det::Coord c{};
        c.batch = laneColumn_ >> 12;
        c.n2 = (laneColumn_ >> 8) & 15;
        c.g = laneGroup_;
        c.s2 = laneColumn_ & 255;
        c.s1 = laneRow_;
        FillBlockInfoBn2s2<true>(blockId, c, block);
        block.flushDkv = round + 1 == laneEndRound_;
        if (causalPlan || tiling_->detDenseFirst)
            block.atomicDq = ((laneFirstRows_ >> c.s1) & 1U) == 0;
        if (++laneGroup_ == groupNum_) {
            laneGroup_ = 0;
            if (++laneRow_ == laneTiles_)
                laneRow_ = 0;
        }
        return true;
    }

    template <unsigned Dim, unsigned Groups>
    CATLASS_DEVICE void FillUniformTile(uint64_t id, uint32_t head, uint32_t group, uint32_t row, uint32_t col,
                                        FAGBlockInfo& block)
    {
        const uint32_t length = Groups == 1 ? 512U : qSeqlen_;
        const uint32_t batch = head / kvHeadNum_, h = head % kvHeadNum_;
        block.blockId = id;
        block.batchIdx = batch;
        block.n2Idx = h;
        block.groupIdx = group;
        block.s1BlockIdx = row;
        block.s2BlockIdx = col;
        block.s1Start = row * 128;
        block.s2Start = col * 128;
        block.curBatchS1 = block.curBatchS2 = length;
        block.s1Extend = block.s2Extend = 128;
        block.firstHalfRealS1 = SINGLE_VEC ? 128 : 64;
        block.totalS1Start = static_cast<uint64_t>(batch) * length + block.s1Start;
        block.totalS2Start = static_cast<uint64_t>(batch) * length + block.s2Start;
        block.qOffset = block.doutOffset = (block.totalS1Start * (kvHeadNum_ * Groups) + h * Groups + group) * Dim;
        block.kOffset = block.vOffset = (block.totalS2Start * kvHeadNum_ + h) * Dim;
        block.loadKv = block.initDkv = block.flushDkv = true;
        block.detParity = 0;
        block.detBufNum = 1;
        if constexpr (Groups == 1) {
            block.detFoldValid[0] = 1;
            block.detFoldN2[0] = h;
            block.detFoldS2Start[0] = block.totalS2Start;
            block.detFoldS2Extend[0] = 128;
        }
    }

    // The host only selects this kernel for full 512x512, G=1, two-vector heads.
    CATLASS_DEVICE bool DecodeHeadTile(uint32_t step, uint32_t core, FAGBlockInfo& block)
    {
        const bool tail = step >= tailStart_;
        const uint32_t head = tail ? tailHead_ + core / 4 : ownedHead_;
        if (head >= batchNum_ * kvHeadNum_)
            return false;
        const uint32_t col = tail ? core % 4 : ownedCol_;
        const uint32_t row = tail ? (col + step - tailStart_) % 4 : ownedRow_;
        if (IS_ATTEN_MASK && row < col)
            return false;

        FillUniformTile<HeadDim, 1>(static_cast<uint64_t>(step) * coreNum_ + core, head, 0, row, col, block);
        if (!tail && ++ownedRow_ == 4) {
            if (++ownedCol_ == 4) {
                ownedCol_ = 0;
                ownedHead_ += coreNum_;
            }
            ownedRow_ = IS_ATTEN_MASK ? ownedCol_ : 0;
        }
        return true;
    }

    CATLASS_DEVICE
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
    bool DecodeBlock(uint64_t blockId, FAGBlockInfo& block)
    {
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if constexpr (PairGroups == 4) {
            const uint32_t lane = coreIdxBn2s2_, step = blockId / coreNum_;
            const uint32_t entry = tiling_->columnPlan[lane % 7][step];
            if (!(entry & PairTile::Valid))
                return false;
            const uint32_t head = 2 * (lane / 7) + ((entry >> 8) & 1);
            FillUniformTile<128, 4>(blockId, head, (entry >> 3) & 3, entry & 7, (entry >> 5) & 7, block);
            block.atomicDq = !(entry & PairTile::FirstDq);
            block.atomicSharedKv = !(entry & PairTile::FirstKv);
            block.waitStage = entry >> PairTile::WaitShift;
            return true;
        }
        if constexpr (WideDenseSwizzle) {
            fag_det::Coord c{};
            if (!fag_det::DecodeWideSwizzle32(batchNum_ * kvHeadNum_, kvHeadNum_, coreNum_, coreIdxBn2s2_,
                                              blockId / coreNum_, c))
                return false;
            FillBlockInfoBn2s2(blockId, c, block);
            return true;
        }

        if constexpr (ShortFoldGqa) {
            fag_det::Coord c{};
            if (!fag_det::DecodeShortFoldGqa(batchNum_ * kvHeadNum_, kvHeadNum_, coreNum_, coreIdxBn2s2_,
                                             blockId / coreNum_, c))
                return false;
            FillBlockInfoBn2s2(blockId, c, block);
            return true;
        }
        if constexpr (ColumnGroup == 4) {
            return DecodeBalancedColumn(blockId, coreIdxBn2s2_, blockId / coreNum_, block);
        }

#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
        if constexpr (IS_DTM) {
            if (detBn2s2_) {
                // Schedule-address space: blockId = round * coreNum + core.
                const uint64_t core = blockId % static_cast<uint64_t>(coreNum_);
                const uint64_t round = blockId / static_cast<uint64_t>(coreNum_);
                fag_det::Coord c;
                bool ok = false;
                if (detKind_ == static_cast<uint32_t>(fag_det::KIND_TND_DENSE)) {
                    ok = cuSeqQPtr_ != nullptr && cuSeqKvPtr_ != nullptr &&
                         fag_det::CalTNDDenseSwizzleIndex(detShape_, cuSeqQPtr_, cuSeqKvPtr_, tiling_->tndPrefix,
                                                          static_cast<int64_t>(core) + 1,
                                                          static_cast<int64_t>(round) + 1, c);
                } else if (detKind_ == static_cast<uint32_t>(fag_det::KIND_TND_GQA_DENSE)) {
                    ok = cuSeqQPtr_ != nullptr && cuSeqKvPtr_ != nullptr &&
                         fag_det::CalTNDDenseGqaIndex(detShape_, cuSeqQPtr_, cuSeqKvPtr_, tiling_->tndPrefix,
                                                      static_cast<int64_t>(core) + 1, static_cast<int64_t>(round) + 1,
                                                      static_cast<int64_t>(tiling_->detMaxRound), c);
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
                } else if (detKind_ == fag_det::KIND_BALANCED_COLUMN) {
                    return DecodeBalancedColumn(blockId, core, round, block);
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
                } else if (detKind_ == fag_det::KIND_RAGGED_COLUMN) {
                    const bool causal = tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::CAUSAL);
                    uint32_t wave = 0;
                    while (round >= tiling_->tndCausalP1[wave + 1])
                        ++wave;
                    const int64_t column = wave * coreNum_ + core;
                    if (column >= tiling_->tndPrefix[detShape_.batch])
                        return false;
                    uint32_t b = 0;
                    while (column >= tiling_->tndPrefix[b + 1])
                        ++b;
                    const int64_t heads = causal ? kvHeadNum_ / 2 : kvHeadNum_;
                    const int64_t tiles = (tiling_->tndPrefix[b + 1] - tiling_->tndPrefix[b]) / heads;
                    const int64_t local = column - tiling_->tndPrefix[b];
                    const int64_t j = local % tiles;
                    const int64_t t = (round - tiling_->tndCausalP1[wave]) / groupNum_;
                    if (t >= tiles + causal)
                        return false;
                    c = {};
                    c.batch = b;
                    c.g = round % groupNum_;
                    c.n2 = local / tiles;
                    c.s2 = j;
                    c.s1 = (j + t) % tiles;
                    if (causal) {
                        const bool second = t >= tiles - j;
                        c.n2 = 2 * c.n2 + second;
                        c.s2 = second ? tiles - 1 - j : j;
                        c.s1 = second ? 2 * tiles - 1 - j - t : j + t;
                    }
                    c.foldCount = 1;
                    c.foldValid[0] = 1;
                    c.foldBatch[0] = c.batch;
                    c.foldN2[0] = c.n2;
                    c.foldG[0] = c.g;
                    c.foldS2[0] = c.s2;
                    ok = true;
                } else if (detKind_ == fag_det::KIND_PADDED_COLUMN) {
                    ok = fag_det::CalTNDGqaColumnIndex(detShape_, qSeqlen_, detColumnRounds_, core, round, c);
                } else if (detKind_ == static_cast<uint32_t>(fag_det::KIND_TND_GQA_COLUMN)) {
                    const int64_t length = INPUT_LAYOUT == FAGTiling950::Layout::TND ? cuSeqQPtr_[0] : qSeqlen_;
                    ok = fag_det::CalTNDGqaColumnIndex(detShape_, length, detColumnRounds_, core, round, c);
                } else if (detKind_ == static_cast<uint32_t>(fag_det::KIND_TND_CAUSAL)) {
                    ok = cuSeqQPtr_ != nullptr && cuSeqKvPtr_ != nullptr &&
                         fag_det::CalTNDGroupedCausalIndex(
                             detShape_, cuSeqQPtr_, cuSeqKvPtr_, tiling_->tndPrefix, tiling_->tndCausalP1,
                             tiling_->tndCausalP2, static_cast<int64_t>(tiling_->detMaxRound),
                             static_cast<int64_t>(core) + 1, static_cast<int64_t>(round) + 1, c);
                } else {
                    ok = fag_det::DecodeColumnOrLegacy(detKind_, detShape_, static_cast<int64_t>(round) + 1,
                                                       static_cast<int64_t>(core) + 1, c);
                }
                if (!ok) {
                    return false;
                }
                if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND) {
                    if (detKind_ == fag_det::KIND_PADDED_COLUMN || detKind_ == fag_det::KIND_GQA_CAUSAL) {
                        const int64_t length = cuSeqQPtr_[c.batch] - (c.batch == 0 ? 0 : cuSeqQPtr_[c.batch - 1]);
                        if (c.s1 * qBlockSize_ >= length || c.s2 * kvBlockSize_ >= length) {
                            return false;
                        }
                    }
                }
                FillBlockInfoBn2s2(blockId, c, block);
                // Keep the round/core schedule, but skip tiles outside the
                // right-down causal or BAND window. All cores still join barriers.
                if (tiling_->maskType != static_cast<uint32_t>(FAGTiling950::MaskType::NO_MASK) && detBufNum_ <= 1 &&
                    detKind_ != static_cast<uint32_t>(fag_det::KIND_LEFT_UP_CAUSAL_SWIZZLE) &&
                    detKind_ != static_cast<uint32_t>(fag_det::KIND_TND_CAUSAL)) {
                    const int64_t delta = static_cast<int64_t>(block.curBatchS2) - block.curBatchS1;
                    const int64_t firstCol = tiling_->s1Token == INT32_MAX
                                                 ? 0
                                                 : static_cast<int64_t>(block.s1Start) + delta - tiling_->s1Token;
                    const int64_t endCol =
                        tiling_->s2Token == INT32_MAX
                            ? block.curBatchS2
                            : static_cast<int64_t>(block.s1Start) + block.s1Extend + delta + tiling_->s2Token;
                    if (static_cast<int64_t>(block.s2Start) + block.s2Extend <= firstCol ||
                        static_cast<int64_t>(block.s2Start) >= endCol) {
                        return false;
                    }
                }
                return true;
            }
        }
        // ------------bIdx------------
        while (decoderBatchIdx_ < batchNum_ && blockId >= decoderBatchBlockBegin_ + decoderBatchBlockNum_) {
            decoderBatchBlockBegin_ += decoderBatchBlockNum_;
            ++decoderBatchIdx_;
            if (decoderBatchIdx_ < batchNum_) {
                LoadDecoderBatch();
            }
        }
        if (decoderBatchIdx_ >= batchNum_) {
            return false;
        }
        // ------------n2Idx------------
        const uint64_t blockNumPerN2 =
            static_cast<uint64_t>(groupNum_) * (IS_DTM ? decoderValidS2PerN2_ : decoderValidS1PerN2_);
        const uint64_t blockInBatch = blockId - decoderBatchBlockBegin_;
        const uint32_t n2Idx = static_cast<uint32_t>(blockInBatch / blockNumPerN2);
        const uint64_t blockInN2 = blockInBatch % blockNumPerN2;
        if (n2Idx != decoderN2Idx_) {
            decoderN2Idx_ = n2Idx;
            if constexpr (IS_DTM) {
                decoderS1BlockIdx_ = 0;
                decoderS1BlockBegin_ = 0;
            } else {
                decoderS2BlockIdx_ = 0;
                decoderS2BlockBegin_ = 0;
            }
        }
        if constexpr (IS_DTM) {
            // ------------s1Idx------------
            uint32_t validS2Num = 0;
            while (decoderS1BlockIdx_ < decoderS1BlockNum_) {
                validS2Num = ValidS2BlockNum(decoderS1Length_, decoderS2Length_, decoderS1BlockIdx_);
                const uint64_t s1BlockTasks = static_cast<uint64_t>(groupNum_) * validS2Num;
                if (blockInN2 < decoderS1BlockBegin_ + s1BlockTasks) {
                    break;
                }
                decoderS1BlockBegin_ += s1BlockTasks;
                ++decoderS1BlockIdx_;
            }
            if (decoderS1BlockIdx_ >= decoderS1BlockNum_) {
                return false;
            }
            // ------------gIdx & s2Idx------------
            const uint64_t blockInS1 = blockInN2 - decoderS1BlockBegin_;
            const uint32_t groupIdx = static_cast<uint32_t>(blockInS1 / validS2Num);
            int64_t firstCol = 0;
            if constexpr (IS_ATTEN_MASK) {
                if (tiling_->s1Token != INT32_MAX) {
                    firstCol = Max(static_cast<int64_t>(0), static_cast<int64_t>(decoderS1BlockIdx_) * qBlockSize_ +
                                                                static_cast<int64_t>(decoderS2Length_) -
                                                                decoderS1Length_ - tiling_->s1Token);
                }
            }
            const uint32_t s2BlockIdx =
                static_cast<uint32_t>(firstCol / kvBlockSize_) + static_cast<uint32_t>(blockInS1 % validS2Num);
            FillBlockInfo(blockId, n2Idx, groupIdx, decoderS1BlockIdx_, s2BlockIdx, block);
            return true;
        }
        // ------------s2Idx------------
        uint32_t firstValidS1 = 0;
        uint32_t validS1Num = 0;
        while (decoderS2BlockIdx_ < decoderS2BlockNum_) {
            GetValidS1BlockRange(decoderS1Length_, decoderS2Length_, decoderS2BlockIdx_, firstValidS1, validS1Num);
            const uint64_t s2BlockTasks = static_cast<uint64_t>(groupNum_) * validS1Num;
            if (blockInN2 < decoderS2BlockBegin_ + s2BlockTasks) {
                break;
            }
            decoderS2BlockBegin_ += s2BlockTasks;
            ++decoderS2BlockIdx_;
        }
        if (decoderS2BlockIdx_ >= decoderS2BlockNum_) {
            return false;
        }
        // ------------gIdx & s1Idx------------
        const uint64_t blockInS2 = blockInN2 - decoderS2BlockBegin_;
        const uint32_t groupIdx = static_cast<uint32_t>(blockInS2 / validS1Num);
        const uint32_t s1BlockIdx = firstValidS1 + static_cast<uint32_t>(blockInS2 % validS1Num);
        FillBlockInfo(blockId, n2Idx, groupIdx, s1BlockIdx, decoderS2BlockIdx_, block);
        return true;
    }

    // A scheduled column ends when no later round of the same core produces a
    // task on the same column.  Pure decode lookahead: holes inside a column
    // keep the accumulator open, a later column (or the end of the schedule)
    // closes it.  Both cube and vector sides evaluate it identically.
    CATLASS_DEVICE
    bool IsColumnEndBn2s2(uint32_t coreIdx, const FAGBlockInfo& cur)
    {
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
        if (fag_det::OwnsHead(detKind_)) {
#else
        if constexpr (WideDenseSwizzle)
            return (cur.issueRound & 31U) == 31U;
        if constexpr (ShortFoldGqa) {
            return (cur.issueRound & 1U) && ((cur.issueRound & 2U) || coreIdx % 3U == 1U);
        }
        if (detKind_ == fag_det::KIND_BALANCED_COLUMN)
            return cur.flushDkv;
        if constexpr (HeadDim != 0) {
            if (cur.issueRound >= tailStart_)
                return IS_ATTEN_MASK ? cur.s1BlockIdx == 3 : cur.issueRound == tailStart_ + 3;
        }
        if (HeadDim || fag_det::OwnsHead(detKind_)) {
#endif
            return cur.s1Start + cur.s1Extend == cur.curBatchS1;
        }
        if (detKind_ == fag_det::KIND_RAGGED_COLUMN &&
            tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::CAUSAL)) {
            const bool last =
                (cur.n2Idx & 1) ? cur.s1BlockIdx == cur.s2BlockIdx : cur.s1Start + cur.s1Extend == cur.curBatchS1;
            return last && cur.groupIdx + 1 == groupNum_;
        }
        if (detKind_ == fag_det::KIND_PADDED_COLUMN || detKind_ == fag_det::KIND_RAGGED_COLUMN) {
            const bool lastQuery = cur.s2BlockIdx == 0 ? cur.s1Start + cur.s1Extend == cur.curBatchS1
                                                       : cur.s1BlockIdx + 1 == cur.s2BlockIdx;
            return lastQuery && cur.groupIdx + 1 == groupNum_;
        }
        if (detKind_ == fag_det::KIND_GQA_CAUSAL) {
            const bool secondHead = (cur.batchIdx * kvHeadNum_ + cur.n2Idx) % 2 != 0;
            const bool lastQuery =
                secondHead ? cur.s1BlockIdx == cur.s2BlockIdx : cur.s1Start + cur.s1Extend == cur.curBatchS1;
            return lastQuery && cur.groupIdx + 1 == groupNum_;
        }
        if (detKind_ == static_cast<uint32_t>(fag_det::KIND_TND_GQA_COLUMN)) {
            return (cur.issueRound + 1U) % detColumnRounds_ == 0U;
        }
        if (detBufNum_ > 1) {
            // Causal fold: the lane's two real columns interleave inside one
            // virtual column, so end the accumulation by round arithmetic.
            const uint32_t colRounds = detColumnRounds_ == 0 ? 1 : detColumnRounds_;
            const uint32_t base = cur.issueRound / colRounds;
            for (uint32_t s = cur.issueRound + 1; s < totalRounds_; ++s) {
                FAGBlockInfo next{};
                if (DecodeBlock(static_cast<uint64_t>(s) * coreNum_ + coreIdx, next)) {
                    return (s / colRounds) != base;
                }
            }
            return true;
        }
        // Single-buffer schedules (dense/GQA/TND): the accumulator closes as
        // soon as the next valid task owns a different column.
        for (uint32_t s = cur.issueRound + 1; s < totalRounds_; ++s) {
            FAGBlockInfo next{};
            if (DecodeBlock(static_cast<uint64_t>(s) * coreNum_ + coreIdx, next)) {
                return next.batchIdx != cur.batchIdx || next.n2Idx != cur.n2Idx || next.groupIdx != cur.groupIdx ||
                       next.s2BlockIdx != cur.s2BlockIdx;
            }
        }
        return true;
    }

#include "fag_wide_det_kernel.hpp"

    // ------------------------------------------------------------------
    // BN2S2 deterministic loop: one scheduled task per cube core per round.
    // The pending task's back-end is flushed one iteration after its
    // front-end, exactly like the non-DTM drain pipeline.  Every iteration
    // ends with a mode-0 fix barrier, so the cross-core atomic accumulation
    // of round r is pinned before round r+1 is issued: this is the only
    // ordering primitive the schedule needs.
    // ------------------------------------------------------------------
    CATLASS_DEVICE
    void RunTasksBn2s2(uint32_t coreIdx, uint32_t subBlockIdx)
    {
#ifdef __DAV_CUBE__
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        constexpr bool dpFirst = (ColumnGroup == 4 && (INPUT_LAYOUT == FAGTiling950::Layout::TND ||
                                                       INPUT_LAYOUT == FAGTiling950::Layout::BSND)) ||
                                 (ColumnGroup == 1 && INPUT_LAYOUT == FAGTiling950::Layout::BSND && IS_ATTEN_MASK);
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
        BlockMmadSdP mm12(resource, Mm12L1Offset());
        BlockMmaddQKV mm345(resource, Mm12L1Offset());
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
        const bool headOwned = fag_det::OwnsHead(detKind_);
        const bool interleave = tiling_->wideDvDirect != 0 && detPrivDkv_;
        const bool groupedFence = detKind_ == fag_det::KIND_GQA_CAUSAL || detKind_ == fag_det::KIND_RAGGED_COLUMN;
#else
        constexpr bool shortPair = PairGroups == 4;
        const bool sharedTail = INPUT_LAYOUT == FAGTiling950::Layout::BSND && !IS_ATTEN_MASK && !HeadDim &&
                                !ColumnGroup && tiling_->detDenseFirst == 6;
        // The short packed plan visits all columns of the same head in reverse order.
        // Its three Q and dY tiles fit in the four existing L1 row slots.
        const bool packedPartialHead = INPUT_LAYOUT == FAGTiling950::Layout::TND && IS_ATTEN_MASK && groupNum_ == 1 &&
                                       qSeqlen_ > 256 && qSeqlen_ < 384 && qSeqlen_ == kvSeqlen_ &&
                                       tiling_->totalQ == static_cast<uint64_t>(batchNum_) * qSeqlen_ &&
                                       tiling_->totalKv == static_cast<uint64_t>(batchNum_) * kvSeqlen_ &&
                                       detKind_ == fag_det::KIND_BALANCED_COLUMN && tiling_->detDenseFirst == 5;
        const bool reverseHeads = (packedPartialHead || (INPUT_LAYOUT == FAGTiling950::Layout::TND && !IS_ATTEN_MASK) ||
                                   INPUT_LAYOUT == FAGTiling950::Layout::BSND) &&
                                  !HeadDim && !ColumnGroup && tiling_->detDenseFirst == 5;
        const bool taggedFences = shortPair || sharedTail || (HeadDim && tailStart_ != ~0U);
        const bool headOwned = !ColumnGroup && (sharedTail || reverseHeads || HeadDim || fag_det::OwnsHead(detKind_));
        const bool interleave = (ColumnGroup || (tiling_->wideDvDirect != 0 && detPrivDkv_));
        mm12.reserveSecondC = KeepFirstDkSlice();
        const bool groupedFence = ColumnGroup || detKind_ == fag_det::KIND_BALANCED_COLUMN ||
                                  detKind_ == fag_det::KIND_GQA_CAUSAL || detKind_ == fag_det::KIND_RAGGED_COLUMN;
        const uint32_t fenceStride = groupedFence ? groupNum_ : 1;
#endif
        SetCubeEvents();
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
        const bool reuseKv = detPrivDkv_ && ((qkHeadDim_ <= BlockMmaddQKV::BASE && vHeadDim_ <= BlockMmaddQKV::BASE) ||
                                             WideColumnResident());
#else
        const bool sharedDense =
            !ColumnGroup && !detPrivDkv_ &&
            (shortPair || (INPUT_LAYOUT == FAGTiling950::Layout::BSND && detKind_ == fag_det::KIND_GQA_DENSE));
        const bool reuseKv =
            ColumnGroup ||
            ((detPrivDkv_ || sharedDense) && qkHeadDim_ <= BlockMmaddQKV::BASE && vHeadDim_ <= BlockMmaddQKV::BASE) ||
            (detPrivDkv_ && WideColumnResident());
#endif
#endif
#ifdef __DAV_VEC__
        SetVecEvents();
#endif
        coreIdxBn2s2_ = coreIdx;
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if (detKind_ == fag_det::KIND_BALANCED_COLUMN)
            laneCursor_ = tiling_->tndCausalP1[coreIdx];
        if constexpr (HeadDim != 0)
            ownedHead_ = coreIdx;
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
        uint64_t taskId = 0;
        bool hasPending = false;
        bool ktResident = false;
        bool vtResident = false;
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        uint32_t previousTag = 0;
#ifdef __DAV_CUBE__
        // Three row tiles fit in the existing four L1 row slots. The reverse
        // column walk retains all queries for a head, including its short last row.
        const bool cacheQueryRows =
            HeadDim == 128 ||
            (!HeadDim && !ColumnGroup && (INPUT_LAYOUT == FAGTiling950::Layout::BSND || packedPartialHead) &&
             IS_ATTEN_MASK && groupNum_ == 1 && tiling_->detDenseFirst == 5 &&
             detKind_ == fag_det::KIND_BALANCED_COLUMN && qkHeadDim_ == 128 && vHeadDim_ == 128 && qBlockSize_ == 128 &&
             kvBlockSize_ == 128 && qSeqlen_ > 256 && qSeqlen_ < 384 && qSeqlen_ == kvSeqlen_);
        uint32_t cacheHead = ~0U;
        uint32_t cachedRows = 0, cachePhase = 0;
        bool fencePreviousHead = false;
        if (cacheQueryRows) {
            static_assert(Catlass::Gemm::Ascend950FagL1Layout::L1_EVENT_COUNT == 7);
            static_assert(Catlass::Gemm::Ascend950FagL1Layout::SLOT_Q1 ==
                          Catlass::Gemm::Ascend950FagL1Layout::SLOT_Q0 + 1);
            static_assert(Catlass::Gemm::Ascend950FagL1Layout::SLOT_DY1 ==
                          Catlass::Gemm::Ascend950FagL1Layout::SLOT_DY0 + 1);
            mm12.useOwnedRows = mm345.useOwnedRows = true;
        }
#endif
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
        FAGBlockInfo pending{};
        for (uint32_t step = 0; step < totalRounds_; ++step) {
            FAGBlockInfo block{};
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
            const bool valid = DecodeBlock(static_cast<uint64_t>(step) * coreNum_ + coreIdx, block);
#else
            const uint64_t id = static_cast<uint64_t>(step) * coreNum_ + coreIdx;
            const bool valid = HeadDim ? DecodeHeadTile(step, coreIdx, block) : DecodeBlock(id, block);
#endif
            if (valid) {
                block.taskId = taskId;
                block.issueRound = step;
                block.issueLane = 0;
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
#ifdef __DAV_VEC__
                if constexpr (PREFETCH_COLUMN_ROWS)
                    PrefetchRowScalars(block, subBlockIdx);
#endif
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
            }
#ifdef __DAV_CUBE__
            // Front-end MM of the new task overlaps the back-end below.
            if (valid) {
                const bool sameColumn = hasPending && pending.batchIdx == block.batchIdx &&
                                        pending.n2Idx == block.n2Idx && pending.s2BlockIdx == block.s2BlockIdx;
                block.loadKv = !reuseKv || !sameColumn;
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
                if (cacheQueryRows) {
                    const uint32_t head = block.batchIdx * qHeadNum_ + block.n2Idx;
                    if (head != cacheHead) {
                        if (cacheHead != ~0U) {
                            // All issued readers complete before storage is reassigned.
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(7);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(7);
                        }
                        cachedRows = 0;
                        cacheHead = head;
                        fencePreviousHead = hasPending;
                        cachePhase = hasPending ? (pending.queryCacheSlot + 1U - block.s1BlockIdx) & 3U : 0;
                    }
                    block.queryCacheSlot = (block.s1BlockIdx + cachePhase) & 3U;
                    mm12.ownedRowOffset = block.queryCacheSlot * (128U * 128U);
                    mm12.ownedRowHit = (cachedRows & (1U << block.s1BlockIdx)) != 0;
                    cachedRows |= 1U << block.s1BlockIdx;
                }
                // Keep a contiguous run of this core's shared KV tile in L0C.
                // The final task flushes under its ordinary round fence.
                if (sharedDense && reuseKv && sameColumn) {
                    pending.flushDkv = false;
                    block.initDkv = false;
                }
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
                if (block.loadKv) {
                    if (ktResident) {
                        mm12.ReleaseResidentKT();
                    }
                    if (vtResident) {
                        mm12.ReleaseResidentVT();
                    }
                    ktResident = true;
                    vtResident = true;
                }
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                ProcessC1Stage(block, mm12);
                if (!interleave || !hasPending) {
                    ProcessC2Stage(block, mm12);
#else
                if constexpr (dpFirst) {
                    // Both result slots share a lifetime. Acquire them before
                    // issuing the first FIX write of this pair.
                    if (cvDepth2_ && block.taskId >= TASK_PINGPONG) {
                        WaitC12UbFree(static_cast<uint32_t>(block.taskId % TASK_PINGPONG));
                    }
                    ProcessC2Stage(block, mm12, true, true);
                    ProcessC1Stage(block, mm12, true, true);
                } else {
                    ProcessC1Stage(block, mm12);
                    if (!interleave || !hasPending) {
                        ProcessC2Stage(block, mm12);
                    }
#endif
                }
            }
#endif
#ifdef __DAV_CUBE__
            // The grouped fold visits disjoint dQ heads consecutively. The
            // private KV column stays on this core for the entire group.
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
            const bool waitRound = step > 0 && !headOwned && (!groupedFence || (step - 1) % groupNum_ == 0);
            const uint32_t fenceIndex = groupedFence ? (step - 1) / groupNum_ : step - 1;
#else
            const bool waitRound = ShortFoldGqa   ? (step & 3U) == 3U
                                   : taggedFences ? previousTag != 0
                                                  : step > 0 && !headOwned && ((step - 1) % fenceStride == 0);
            const uint32_t fenceIndex = ShortFoldGqa   ? step / 4U
                                        : taggedFences ? previousTag - 1
                                                       : (step - 1) / fenceStride;
#endif
#endif
            if (hasPending) {
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                const bool colEnd = detPrivDkv_ && IsColumnEndBn2s2(coreIdx, pending);
#else
                const bool colEnd = ColumnGroup ? pending.flushDkv : detPrivDkv_ && IsColumnEndBn2s2(coreIdx, pending);
#endif
#ifdef __DAV_CUBE__
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
                const uint32_t waitStage = shortPair ? pending.waitStage : static_cast<uint32_t>(detPrivDkv_);
                if (waitStage == 0 && waitRound) {
#else
                if (!detPrivDkv_ && waitRound) {
#endif
                    // Shared-workspace dv (GQA / TND flat): the C5 atomic
                    // adds are round-ordered too, so the wait precedes C5.
                    AscendC::CrossCoreWaitFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(SYNC_DQ_ROUND_FLAG[fenceIndex & 1]);
                }
                if (interleave) {
                    mm345.SetL0ABStage(mm12.L0ABStage());
                }
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
                if (cacheQueryRows)
                    mm345.ownedRowOffset = pending.queryCacheSlot * (128U * 128U);
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
                ProcessC5StageBn2s2(pending, true, mm345, colEnd);
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
                if (reverseHeads && step == detColumnRounds_ + 1) {
                    AscendC::CrossCoreWaitFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(SYNC_DQ_ROUND_FLAG[0]);
                }
#endif
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
                if (waitStage == 1 && waitRound) {
#else
                if (detPrivDkv_ && waitRound) {
#endif
                    // Private dv needs no round ordering; only the dq
                    // atomics in C34 do, so the wait is as late as possible.
                    AscendC::CrossCoreWaitFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(SYNC_DQ_ROUND_FLAG[fenceIndex & 1]);
                }
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
                if constexpr (ColumnGroup == 4)
                    mm345.SetDqAccumulator(mm12.TakeDqAccumulator());
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
                ProcessC34StageBn2s2(pending, true, mm345, colEnd);
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
                if (shortPair && waitStage == 2 && waitRound)
                    AscendC::CrossCoreWaitFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(SYNC_DQ_ROUND_FLAG[fenceIndex & 1]);
                if (cacheQueryRows) {
                    if (fencePreviousHead) {
                        // The first row of the new head uses a different slot
                        // from this final pending reader. Subsequent rows may reuse it.
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(7);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(7);
                        fencePreviousHead = false;
                    }
                }
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
                if (interleave) {
                    mm12.SetL0ABStage(mm345.L0ABStage());
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                    if (valid) {
#else
                    if (valid && !dpFirst) {
#endif
                        ProcessC2Stage(block, mm12);
                    }
                }
                // Each head-owned column visits each dQ tile once. Order columns
                // before revisiting a dQ address. Wide dK also writes GM per tile.
                if (headOwned && (colEnd || qkHeadDim_ > BlockMmaddQKV::BASE)) {
                    AscendC::PipeBarrier<PIPE_FIX>();
                }
#endif
#ifdef __DAV_VEC__
                ProcessV1Stage(pending, subBlockIdx);
                ProcessV2Stage(pending, subBlockIdx);
                ProcessDkvCastStage(pending, subBlockIdx, colEnd);
#endif
                hasPending = false;
            } else {
#ifdef __DAV_CUBE__
                // One wait per core per round keeps the flag generations
                // aligned even on empty rounds.
                if (waitRound) {
                    AscendC::CrossCoreWaitFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(SYNC_DQ_ROUND_FLAG[fenceIndex & 1]);
                }
#endif
            }
            if (valid) {
                pending = block;
                hasPending = true;
                ++taskId;
            }
#ifdef __DAV_CUBE__
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
            if (!headOwned && (!groupedFence || step % groupNum_ == 0)) {
                const uint32_t index = groupedFence ? step / groupNum_ : step;
#else
            if (reverseHeads && step == detColumnRounds_) {
                AscendC::CrossCoreSetFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(SYNC_DQ_ROUND_FLAG[0]);
            }
            // Each remaining head spans four lanes. Each phase visits a different
            // dQ row on each lane, and the next phase waits for the prior writes.
            if (HeadDim && step > tailStart_) {
                previousTag = 1 + ((step - tailStart_ - 1) & 1U);
            } else if (shortPair) {
                previousTag = tiling_->tndPrefix[step];
                if (tiling_->columnPlan[coreIdx % 7][step] & PairTile::LocalFence)
                    AscendC::PipeBarrier<PIPE_FIX>();
            } else if (sharedTail) {
                const uint32_t column = step / detColumnRounds_;
                previousTag = column < detColumnRounds_ && step % detColumnRounds_ == 0
                                  ? static_cast<uint32_t>(tiling_->tndPrefix[column])
                                  : 0;
            }
            if (ShortFoldGqa   ? (step & 3U) == 2U
                : taggedFences ? previousTag != 0
                               : (!headOwned && (step % fenceStride == 0))) {
                const uint32_t index = ShortFoldGqa ? step / 4U : taggedFences ? previousTag - 1 : step / fenceStride;
#endif
                AscendC::CrossCoreSetFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(SYNC_DQ_ROUND_FLAG[index & 1]);
            }
#endif
        }
        if (hasPending) {
#ifdef __DAV_CUBE__
            // Drain: the last task's ordered atomics belong to the round
            // after totalRounds_-1, so they wait that round's generation.
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
            if (!headOwned && (!groupedFence || (totalRounds_ - 1) % groupNum_ == 0)) {
                const uint32_t index = groupedFence ? (totalRounds_ - 1) / groupNum_ : totalRounds_ - 1;
#else
            if (ShortFoldGqa   ? (totalRounds_ & 3U) == 3U
                : taggedFences ? previousTag != 0
                               : (!headOwned && ((totalRounds_ - 1) % fenceStride == 0))) {
                const uint32_t index = ShortFoldGqa   ? totalRounds_ / 4U
                                       : taggedFences ? previousTag - 1
                                                      : (totalRounds_ - 1) / fenceStride;
#endif
                AscendC::CrossCoreWaitFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(SYNC_DQ_ROUND_FLAG[index & 1]);
            }
            if (interleave) {
                mm345.SetL0ABStage(mm12.L0ABStage());
            }
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
            if (cacheQueryRows)
                mm345.ownedRowOffset = pending.queryCacheSlot * (128U * 128U);
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
            ProcessC5StageBn2s2(pending, false, mm345, true);
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
            if constexpr (ColumnGroup == 4)
                mm345.SetDqAccumulator(mm12.TakeDqAccumulator());
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
            ProcessC34StageBn2s2(pending, false, mm345, true);
#endif
#ifdef __DAV_VEC__
            ProcessV1Stage(pending, subBlockIdx);
            ProcessV2Stage(pending, subBlockIdx);
            ProcessDkvCastStage(pending, subBlockIdx, true);
#endif
        }
#ifdef __DAV_CUBE__
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if (HeadDim && tailStart_ != ~0U && !hasPending)
            AscendC::CrossCoreWaitFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(SYNC_DQ_ROUND_FLAG[(previousTag - 1) & 1]);
#endif
        // Must run even when this core has no pending task left: the final
        // WaitCubeEvents consumes one token per L1 event, and the last C1's
        // load is only balanced by this release.
        if (ktResident) {
            mm12.ReleaseResidentKT();
        }
        if (vtResident) {
            mm12.ReleaseResidentVT();
        }
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if (UseHeadDkSlot()) {
            for (uint32_t slot = 0; slot < TASK_PINGPONG; ++slot) {
                if (headDkPending_[slot])
                    WaitC12UbFree(slot);
            }
        }
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
        WaitCubeEvents();
#endif
#ifdef __DAV_VEC__
        WaitVecEvents();
#endif
    }

#ifdef FAG_DENSE_BSND_KERNEL
    // Walks the (batch, n2, s2Block) columns of the fixed-dimension kernel.
    // A balanced split indexes flattened (column, group, row) tasks; otherwise
    // each core strides over whole columns.
    struct DenseCursor {
        uint32_t batch = 0;
        uint32_t n2 = 0;
        uint32_t col = 0;
        uint32_t rows = 0;
        uint32_t cols = 0;
        uint32_t s1 = 0;
        uint32_t s2 = 0;
        uint64_t qStart = 0;
        uint64_t kStart = 0;
        uint64_t base = 0;
    };

    CATLASS_DEVICE void DenseLoad(DenseCursor& c)
    {
        for (; c.batch < batchNum_; ++c.batch) {
            GetBatchShape(c.batch, c.qStart, c.kStart, c.s1, c.s2);
            c.rows = (c.s1 + 127U) >> 7U;
            c.cols = (c.s2 + kvBlockSize_ - 1U) / kvBlockSize_;
            if (c.rows != 0 && c.cols != 0) {
                return;
            }
        }
    }

    CATLASS_DEVICE bool DenseSeek(DenseCursor& c, uint64_t pos)
    {
        while (c.batch < batchNum_) {
            const uint64_t perCol = denseSplit_ ? static_cast<uint64_t>(c.rows) * groupNum_ : 1U;
            const uint64_t span = perCol * c.cols * kvHeadNum_;
            if (pos < c.base + span) {
                const uint32_t local = static_cast<uint32_t>((pos - c.base) / perCol);
                c.n2 = local / c.cols;
                c.col = local - c.n2 * c.cols;
                return true;
            }
            c.base += span;
            ++c.batch;
            DenseLoad(c);
        }
        return false;
    }

    CATLASS_DEVICE void DenseFill(const DenseCursor& c, uint32_t group, uint32_t row, uint32_t s2Start,
                                  uint32_t s2Extend, uint64_t kOffset, FAGBlockInfo& b)
    {
        const uint32_t s1Start = row << 7U;
        const uint32_t s1Extend = Min(128U, c.s1 - s1Start);
        const uint64_t total = c.qStart + s1Start;
        const uint64_t head = static_cast<uint64_t>(c.n2) * groupNum_ + group;
        b.batchIdx = c.batch;
        b.n2Idx = c.n2;
        b.groupIdx = group;
        b.s1Start = s1Start;
        b.s2Start = s2Start;
        b.s1Extend = s1Extend;
        b.s2Extend = s2Extend;
        b.firstHalfRealS1 = (s1Extend + 1U) >> 1U;
        b.totalS1Start = total;
        b.totalS2Start = c.kStart + s2Start;
        b.qOffset = (total * qHeadNum_ + head) * DenseDim;
        b.kOffset = kOffset;
        b.vOffset = kOffset;
    }

    CATLASS_DEVICE void RunDense(uint32_t coreIdx, uint32_t subBlockIdx)
    {
        constexpr bool depth2 = cvDepth2_;
#ifdef __DAV_CUBE__
        BlockMmadSdP mm12(resource, Mm12L1Offset(), 0, depth2);
        BlockMmaddQKV mm345(resource, Mm12L1Offset(), 0, depth2);
        SetCubeEvents();
#endif
#ifdef __DAV_VEC__
        SetVecEvents();
#endif
        DenseCursor c;
        DenseLoad(c);
        uint64_t pos = coreIdx;
        uint64_t end = 0;
        if (denseSplit_) {
            const uint64_t total = tiling_->detMaxRound;
            pos = total * coreIdx / coreNum_;
            end = total * (coreIdx + 1) / coreNum_;
        }
        // Holds the current task, its two predecessors and the prefetched successor.
        FAGBlockInfo ring[4];
        uint64_t taskId = 0;
        bool resident = false;
        bool prefetched = false;
        while ((!denseSplit_ || pos < end) && DenseSeek(c, pos)) {
            const uint32_t perCol = c.rows * groupNum_;
            uint32_t first = 0;
            uint32_t count = perCol;
            uint32_t rotation = 0;
            if (denseSplit_) {
                const uint64_t colBegin = c.base + static_cast<uint64_t>(c.n2 * c.cols + c.col) * perCol;
                first = static_cast<uint32_t>(pos - colBegin);
                count = static_cast<uint32_t>(Min(static_cast<uint64_t>(perCol - first), end - pos));
                pos += count;
            } else {
                pos += coreNum_;
                if (DenseDim == 128 && kvBlockSize_ == 128 && qSeqlen_ >= 1024 && c.s1 == c.s2 && c.col < c.rows) {
                    rotation = c.col;
                }
            }
            const uint32_t s2Start = c.col * kvBlockSize_;
            const uint32_t s2Extend = Min(kvBlockSize_, c.s2 - s2Start);
            const uint64_t kOffset = ((c.kStart + s2Start) * kvHeadNum_ + c.n2) * DenseDim;
            uint32_t group = first / c.rows;
            uint32_t row = first - group * c.rows + rotation;
            for (uint32_t i = 0; i < count; ++i, ++taskId) {
                FAGBlockInfo& block = ring[taskId & 3U];
                const bool usePrefetch = prefetched;
                prefetched = false;
                if (!usePrefetch) {
                    block.taskId = taskId;
                    DenseFill(c, group, row, s2Start, s2Extend, kOffset, block);
                }
                block.loadKv = i == 0;
                block.initDkv = i == 0;
                block.flushDkv = i + 1 == count;
                const FAGBlockInfo& prev = ring[(taskId - 1) & 3U];
#ifdef __DAV_CUBE__
                if constexpr (DenseWide) {
                    const bool drain = block.loadKv && taskId > 0;
                    if (drain) {
                        ProcessC5Stage(prev, true, mm345);
                        ProcessC34Stage(prev, true, mm345, true);
                    }
                    if (block.loadKv && resident) {
                        mm12.ReleaseResidentKT();
                        mm12.ReleaseResidentVT();
                    }
                    ProcessC1Stage(block, mm12, !usePrefetch);
                    if (taskId > 0 && !drain) {
                        ProcessC5Stage(prev, true, mm345);
                        ProcessC34Stage(prev, true, mm345, true);
                    }
                    ProcessC2Stage(block, mm12, !usePrefetch);
                } else {
                    if (block.loadKv && resident) {
                        mm12.ReleaseResidentKT();
                        mm12.ReleaseResidentVT();
                    }
                    ProcessC1Stage(block, mm12, !usePrefetch);
                    if (taskId > 1) {
                        const FAGBlockInfo& prev2 = ring[(taskId - 2) & 3U];
                        mm345.SetL0ABStage(mm12.L0ABStage());
                        ProcessC5Stage(prev2, true, mm345);
                        ProcessC34Stage(prev2, true, mm345);
                        mm12.SetL0ABStage(mm345.L0ABStage());
                    }
                    ProcessC2Stage(block, mm12, !usePrefetch);
                }
                resident = true;
#endif
                if (++row == c.rows) {
                    row = 0;
                }
                if (row == rotation) {
                    ++group;
                }
#ifdef __DAV_CUBE__
                if (taskId >= (depth2 ? 2U : 1U) && i + 1 < count) {
                    FAGBlockInfo& next = ring[(taskId + 1) & 3U];
                    next.taskId = taskId + 1;
                    DenseFill(c, group, row, s2Start, s2Extend, kOffset, next);
                    PrefetchQDY(next, mm12);
                    prefetched = true;
                }
#endif
#ifdef __DAV_VEC__
                if (taskId > 0) {
                    ProcessV1Stage(prev, subBlockIdx);
                    ProcessV2Stage(prev, subBlockIdx, depth2);
                }
#endif
            }
        }
#ifdef __DAV_CUBE__
        if constexpr (depth2) {
            mm345.SetL0ABStage(mm12.L0ABStage());
            if (taskId > 1) {
                const FAGBlockInfo& prev2 = ring[(taskId - 2) & 3U];
                ProcessC5Stage(prev2, false, mm345);
                ProcessC34Stage(prev2, false, mm345);
                WaitC12UbFree(prev2.taskId & 1U);
            }
        }
        if (taskId > 0) {
            const FAGBlockInfo& prev = ring[(taskId - 1) & 3U];
            ProcessC5Stage(prev, false, mm345);
            ProcessC34Stage(prev, false, mm345, DenseWide && resident);
        }
        if (resident) {
            mm12.ReleaseResidentKT();
            mm12.ReleaseResidentVT();
        }
        WaitCubeEvents();
#endif
#ifdef __DAV_VEC__
        if (taskId > 0) {
            const FAGBlockInfo& prev = ring[(taskId - 1) & 3U];
            ProcessV1Stage(prev, subBlockIdx);
            ProcessV2Stage(prev, subBlockIdx);
        }
        WaitVecEvents();
#endif
    }
#else
    template <bool UseColumnPlan>
    CATLASS_DEVICE void RunTasks(uint32_t coreIdx, uint32_t subBlockIdx)
    {
        if (coreIdx >= coreNum_ || coreNum_ == 0 || qBlockSize_ == 0 || kvBlockSize_ == 0) {
            return;
        }
        if constexpr (IS_DTM) {
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
            // Column det instantiations only launch BN2S2. Dropping the
            // unreachable generic scheduler recovered the 4104 causal tail.
            RunTasksBn2s2(coreIdx, subBlockIdx);
            return;
#else
            // Generic det kernels keep the runtime BN2S2 gate so BNSD
            // unmasked 4096/4104 retain the previous codegen.
            if (detBn2s2_) {
                RunTasksBn2s2(coreIdx, subBlockIdx);
                return;
            }
#endif
        }
        // Isolated short-biDir schedule: do not share the B×N2 scan / dual-AIV
        // handshake with longer S1/S2 shapes.
        if (shortBiDir_) {
            RunTasksShortBiDir(coreIdx, subBlockIdx);
            return;
        }
        // Isolated short-Q long-KV schedule: core-strided (b,n2), S2 inner.
        if (shortQ_) {
            RunTasksShortQ(coreIdx, subBlockIdx);
            return;
        }
        // Depth-2 CV (fusion ProcessPreloadTwoTimes): C5/C34 of task t-2 run
        // in the same iteration as C1/C2 of t, so the CrossCore wait for
        // V(t-2) is already satisfied. Needs 3 Q/DY L1 slots; only D<=128
        // packs the third into VT/DY1 upper halves.
        const bool depth2 = UseColumnPlan || (qkHeadDim_ <= 128U && vHeadDim_ <= 128U);
        cvDepth2_ = depth2;
#ifdef __DAV_CUBE__
        const bool residentD192 = qkHeadDim_ == 192 && vHeadDim_ == 192 && tiling_->wideDvResident != 0;
        const bool streamKAtColumnBoundary = !UseColumnPlan && !IS_ATTEN_MASK && !IS_DTM &&
                                             INPUT_LAYOUT == FAGTiling950::Layout::TND && qkHeadDim_ == 256 &&
                                             vHeadDim_ == 256 && qSeqlen_ >= 2048 && tiling_->wideDvResident != 0;
        const bool reuseWideK =
            !UseColumnPlan && !IS_DTM && INPUT_LAYOUT == FAGTiling950::Layout::TND &&
            ((batchNum_ >= 16 && qkHeadDim_ == 256 && vHeadDim_ == 256) || residentD192 || streamKAtColumnBoundary) &&
            !depth2;
        // Long BNSD windows use the same depth-two buffering as TND. Pass the
        // L0A/B cursor between MM blocks to issue older gradients between S and dP.
        const bool bandPipeline = INPUT_LAYOUT == FAGTiling950::Layout::BNSD && IS_ATTEN_MASK && !IS_DTM &&
                                  !IS_SOFTCAP && qkHeadDim_ == 128 && vHeadDim_ == 128 && qSeqlen_ <= kvSeqlen_ &&
                                  qSeqlen_ >= 1024 && groupNum_ == 1 &&
                                  tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::BAND);
        const bool shareL0AB =
            (bandPipeline || INPUT_LAYOUT == FAGTiling950::Layout::TND ||
             (INPUT_LAYOUT == FAGTiling950::Layout::BSND && !IS_ATTEN_MASK && !IS_SOFTCAP && qkHeadDim_ == 128 &&
              vHeadDim_ == 128 && groupNum_ > 1 && qSeqlen_ == kvSeqlen_ &&
              ((qSeqlen_ >= 4096 && qSeqlen_ % 128 == 0) ||
               (tiling_->legacyVarlenSchedule >= 2U && qSeqlen_ >= 1024 && qSeqlen_ <= 2056)))) &&
            !IS_DTM && depth2 &&
            (qSeqlen_ >= 1024 ||
             (qSeqlen_ == 512 &&
              (!IS_ATTEN_MASK || (groupNum_ == 1 && qkHeadDim_ == 128 && vHeadDim_ == 128 &&
                                  tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::CAUSAL)))));
        // Depth-1 wide full uses the old gradients between current S and dP.
        const bool stageWide =
            !UseColumnPlan && !IS_SOFTCAP && !IS_DTM &&
            (!IS_ATTEN_MASK || tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::CAUSAL)) &&
            INPUT_LAYOUT == FAGTiling950::Layout::TND && qkHeadDim_ == 256 && vHeadDim_ == 256;
        const bool moveDqkvBeforeDp = shareL0AB && !IS_SOFTCAP &&
                                      (bandPipeline || !IS_ATTEN_MASK ||
                                       tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::CAUSAL));
        BlockMmadSdP mm12(resource, Mm12L1Offset(), 0, depth2);
        BlockMmaddQKV mm345(resource, Mm12L1Offset(), 0, depth2);
        SetCubeEvents();
#endif
#ifdef __DAV_VEC__
        SetVecEvents();
#endif
        const uint32_t splitColumns = UseColumnPlan || OrderedMaskedBsnd ? 0U : tiling_->splitQColumns;
        const uint32_t columnOwner = splitColumns ? coreIdx % splitColumns : coreIdx;
        // By default assign each (batch, n2, s2Block) group to one AIC so that
        // contiguous s1 ranges stay on the same core (KV L1 residency + local
        // dk/dv accumulate). Full mask round-robins kvGroupId. Causal pairs
        // column i with its complement so the heavy prefix is not piled onto
        // the same cores. GQA groups stay serial on that core (earlyDkv has
        // no atomic). Short paths use RunTasksShortQ/ShortBiDir above.
        uint64_t taskId = 0;
        uint64_t kvGroupId = 0;
        const bool wideHeadOwn = !UseColumnPlan && tiling_->wideHeadOwn != 0;
        const bool range =
            wideHeadOwn && tiling_->detSchedule == static_cast<uint32_t>(FAGTiling950::DetSchedule::HEAD_OWNED);
        const bool uniformHeads = wideHeadOwn && !range;
        const bool varlenSchedule = !UseColumnPlan && tiling_->legacyVarlenSchedule != 0;
        const bool splitGroups = tiling_->legacyVarlenSchedule == 2U;
        const uint32_t logicalHeads = splitGroups ? 2 * kvHeadNum_ : kvHeadNum_;
        const uint32_t groupsPerSegment = splitGroups ? groupNum_ / 2 : groupNum_;
        uint32_t causalPairStride = 1;
        if (!UseColumnPlan && !wideHeadOwn) {
            for (uint32_t b = 0; b < batchNum_; ++b) {
                uint64_t qBatchStart = 0;
                uint64_t kvBatchStart = 0;
                uint32_t s1Length = 0;
                uint32_t s2Length = 0;
                GetBatchShape(b, qBatchStart, kvBatchStart, s1Length, s2Length);
                const uint32_t pairs = (static_cast<uint32_t>(CeilDiv(s2Length, kvBlockSize_)) + 1) / 2;
                if (pairs > causalPairStride) {
                    causalPairStride = pairs;
                }
            }
        }
        bool hasPrev = false;
        bool hasPrevPrev = false;
        bool ktResident = false;
        bool vtResident = false;
        FAGBlockInfo prefetchedBlock{};
        bool hasPrefetched = false;
        FAGBlockInfo prevPrevBlock_{};

        const uint32_t headStep = UseColumnPlan ? logicalHeads : (uniformHeads ? coreNum_ : 1U);
        const uint32_t outerBegin = range ? static_cast<uint32_t>(tiling_->tndPrefix[coreIdx]) : 0;
        const uint32_t outerEnd = range ? static_cast<uint32_t>(tiling_->tndPrefix[coreIdx + 1])
                                        : (UseColumnPlan ? tiling_->columnPlanCount[coreIdx] : batchNum_);
        const bool encoderPlan = UseColumnPlan && tiling_->columnPlanKind == 3U;
        const uint32_t batchShift = encoderPlan ? 6U : 8U;
        const uint32_t headShift = encoderPlan ? 3U : 5U;
        const uint32_t colMask = (1U << headShift) - 1U;
        for (uint32_t entryIdx = outerBegin; entryIdx < outerEnd; ++entryIdx) {
            const uint32_t entry = UseColumnPlan ? tiling_->columnPlan[coreIdx][entryIdx] : 0U;
            const uint32_t batchIdx = UseColumnPlan ? entry >> batchShift : entryIdx;
            const uint32_t firstHead = UseColumnPlan ? ((entry >> headShift) & 7U)
                                       : uniformHeads
                                           ? (coreNum_ + coreIdx - (batchIdx * logicalHeads) % coreNum_) % coreNum_
                                           : 0U;
            if (firstHead >= logicalHeads) {
                continue;
            }
            uint64_t qBatchStart = 0;
            uint64_t kvBatchStart = 0;
            uint32_t s1Length = 0;
            uint32_t s2Length = 0;
            if constexpr (UseColumnPlan) {
                GetPlannedBatchShape(batchIdx, qBatchStart, s1Length);
                kvBatchStart = qBatchStart;
                s2Length = s1Length;
            } else if (uniformHeads) {
                // Host proved every sequence covers a full packed span.
                s1Length = qSeqlen_;
                s2Length = kvSeqlen_;
                qBatchStart = static_cast<uint64_t>(batchIdx) * s1Length;
                kvBatchStart = static_cast<uint64_t>(batchIdx) * s2Length;
            } else {
                GetBatchShape(batchIdx, qBatchStart, kvBatchStart, s1Length, s2Length);
            }
            const uint32_t s2BlockNum =
                UseColumnPlan ? ((s2Length + 127U) >> 7U) : static_cast<uint32_t>(CeilDiv(s2Length, kvBlockSize_));

            const bool allowSmallPairs = INPUT_LAYOUT == FAGTiling950::Layout::TND && !IS_DTM &&
                                         qBlockSize_ == kvBlockSize_ && s1Length == s2Length &&
                                         s1Length % qBlockSize_ == 0;
            const bool causalPair =
                !UseColumnPlan && !wideHeadOwn &&
                tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::CAUSAL) &&
                FAGTiling950::UseCausalColumnPair(coreNum_, batchNum_, kvHeadNum_, s2BlockNum, allowSmallPairs);
            const uint32_t pairCount = (s2BlockNum + 1U) / 2U;
            const bool directPairs = causalPair && pairCount <= coreNum_ && !varlenSchedule;
            const bool directRoundRobin = !UseColumnPlan && !wideHeadOwn && !causalPair && !varlenSchedule;
            // With whole waves of KV columns, round-robin assigns the short BAND tail to
            // the same cores on every head. Rotate owners without splitting a KV column.
            const bool rotateBand = directRoundRobin && !IS_DTM && IS_ATTEN_MASK &&
                                    INPUT_LAYOUT == FAGTiling950::Layout::BNSD &&
                                    tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::BAND) &&
                                    s2BlockNum % coreNum_ == 0 && logicalHeads >= coreNum_;
#ifdef FAG_BAND_SCHEDULE_KERNEL
            // Flatten the visible tiles in (head, KV column, Q row) order. Only
            // columns crossing a core boundary require atomic dK/dV accumulation.
            // With equal tile sizes and Q <= KV, both axes (including the
            // possible virtual column) fit in this square. Bound the flattened
            // task offsets and triangular products by their uint32_t storage.
            const uint64_t side = static_cast<uint64_t>(s2BlockNum) + 1;
            const bool fitsOffsets = side <= UINT16_MAX && side * side * logicalHeads <= UINT32_MAX;
            const bool splitBand =
                directRoundRobin && !IS_DTM && IS_ATTEN_MASK && INPUT_LAYOUT == FAGTiling950::Layout::BNSD &&
                tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::BAND) && tiling_->s2Token == 0 &&
                tiling_->s1Token >= UB_S2_ROW_STRIDE && tiling_->s1Token < INT32_MAX && s1Length <= s2Length &&
                tiling_->s1Token >= s2Length - s1Length &&
                !(rotateBand && s1Length == s2Length && logicalHeads % coreNum_ == 0) && qkHeadDim_ == 128 &&
                vHeadDim_ == 128 && groupNum_ == 1 && !IS_SOFTCAP && s1Length > 1024 && fitsOffsets &&
                qBlockSize_ == UB_S2_ROW_STRIDE && kvBlockSize_ == UB_S2_ROW_STRIDE && !earlyDkvCast_ &&
                !tiling_->wideDvDirect && !tiling_->skipDkvClear;
#else
            constexpr bool splitBand = false;
#endif
            uint32_t startHead = firstHead;
            uint32_t startColumn = 0;
            uint32_t skipRows = 0;
            uint32_t remaining = 0;
            if (splitBand) {
                // Right-aligned column j covers Q blocks [max(0, j - shift),
                // min(qTiles, j + width)). Subtract the clipped triangles at both ends.
                const uint32_t delta = s2Length - s1Length;
                const uint32_t shift = CeilDiv(delta, UB_S2_ROW_STRIDE);
                const uint32_t end = CeilDiv(s1Length, UB_S2_ROW_STRIDE) + shift;
                const uint32_t width = 1U + CeilDiv(static_cast<uint32_t>(tiling_->s1Token) - delta, UB_S2_ROW_STRIDE);
                const uint32_t span = Min(end, width + shift);
                // Rounding Q and the shift separately can add one fictitious
                // final column of height one. Exclude it from the task count.
                const uint32_t tiles =
                    span * end - span * (span - 1) / 2 - shift * (shift + 1) / 2 - (end - s2BlockNum);
                const uint64_t total = static_cast<uint64_t>(tiles) * logicalHeads;
                const uint32_t begin = total * coreIdx / coreNum_;
                remaining = total * (coreIdx + 1) / coreNum_ - begin;
                startHead = begin / tiles;
                skipRows = begin % tiles;
                // Skip a rectangular prefix in one step for self-attention.
                if (shift == 0) {
                    startColumn = Min(skipRows / span, end - span);
                    skipRows -= startColumn * span;
                }
                while (startColumn < s2BlockNum) {
                    const uint32_t rows =
                        Min(span, end - startColumn) - (startColumn < shift ? shift - startColumn : 0U);
                    if (skipRows < rows) {
                        break;
                    }
                    skipRows -= rows;
                    ++startColumn;
                }
            }
            const uint32_t columnStep = UseColumnPlan ? s2BlockNum : (directRoundRobin && !splitBand ? coreNum_ : 1U);
            for (uint32_t logicalHead = startHead; logicalHead < logicalHeads && (!splitBand || remaining);
                 logicalHead += headStep, kvGroupId += s2BlockNum) {
                const uint32_t n2Idx = splitGroups ? logicalHead / 2 : logicalHead;
                const uint32_t firstGroup = splitGroups ? (logicalHead & 1U) * groupsPerSegment : 0;
                const uint32_t head = batchIdx * logicalHeads + logicalHead;
                uint32_t firstColumn = UseColumnPlan ? (entry & colMask) : 0U;
                uint32_t secondColumn = s2BlockNum;
                if (directPairs) {
                    const uint32_t owner0 = (head * causalPairStride) % coreNum_;
                    firstColumn = (coreNum_ + coreIdx - owner0) % coreNum_;
                    if (firstColumn >= pairCount) {
                        continue;
                    }
                    const uint32_t complement = s2BlockNum - 1U - firstColumn;
                    if (complement != firstColumn) {
                        secondColumn = complement;
                    }
                } else if (splitBand) {
                    firstColumn = startColumn;
                    startColumn = 0;
                } else if (directRoundRobin) {
                    const uint32_t owner = rotateBand ? head % coreNum_ : static_cast<uint32_t>(kvGroupId % coreNum_);
                    firstColumn = (coreNum_ + columnOwner - owner) % coreNum_;
                }
                const uint32_t varlenColumns = varlenSchedule ? tiling_->legacyVarlenColumns[coreIdx][head] : 0;
                for (uint32_t s2BlockIdx = firstColumn; s2BlockIdx < s2BlockNum && (!splitBand || remaining);
                     s2BlockIdx = directPairs ? (s2BlockIdx == firstColumn ? secondColumn : s2BlockNum)
                                              : s2BlockIdx + columnStep) {
                    if (varlenSchedule && ((varlenColumns >> s2BlockIdx) & 1U) == 0) {
                        continue;
                    }
                    if (causalPair && !directPairs && !varlenSchedule &&
                        FAGTiling950::CausalColumnOwner(coreNum_, kvHeadNum_, batchIdx, n2Idx, s2BlockIdx, s2BlockNum,
                                                        causalPairStride) != coreIdx) {
                        continue;
                    }

                    uint32_t firstValidS1 = 0;
                    uint32_t validS1Num = 0;
                    if constexpr (UseColumnPlan) {
                        firstValidS1 = IS_ATTEN_MASK ? s2BlockIdx : 0U;
                        validS1Num = ((s1Length + 127U) >> 7U) - firstValidS1;
                    } else {
                        GetValidS1BlockRange(s1Length, s2Length, s2BlockIdx, firstValidS1, validS1Num);
                    }
                    if (splitColumns) {
                        SplitQueryRows(coreIdx, coreNum_, splitColumns, firstValidS1, validS1Num);
                    }
#ifdef FAG_BAND_SCHEDULE_KERNEL
                    bool splitColumn = false;
                    if (splitBand) {
                        const uint32_t count = Min(remaining, validS1Num - skipRows);
                        splitColumn = count != validS1Num;
                        firstValidS1 += skipRows;
                        validS1Num = count;
                        skipRows = 0;
                        remaining -= count;
                    }
#endif
                    uint32_t groupStart = firstGroup;
                    uint32_t groupCount = groupsPerSegment;
                    // Dense MQA/GQA: a short KV tail is shared by the owners of the full
                    // columns. Each lane computes one Q head and a disjoint row stripe.
                    // Existing split-column schedules are tile aligned or masked.
                    if (!UseColumnPlan && !IS_ATTEN_MASK && tiling_->legacyVarlenSchedule >= 2U &&
                        s2BlockIdx * 128U + 128U > s2Length) {
                        const uint32_t lane = coreIdx / (2U * batchNum_);
                        const uint32_t stripes = batchNum_ == 1 ? 4U : 2U;
                        const uint32_t stripe = lane / 4U;
                        groupStart += lane % 4U;
                        groupCount = 1;
                        const uint32_t begin = (stripe * validS1Num) / stripes;
                        const uint32_t end = ((stripe + 1U) * validS1Num) / stripes;
                        firstValidS1 += begin;
                        validS1Num = end - begin;
                    }
                    const uint32_t tasksInGroup = groupCount * validS1Num;
                    if (tasksInGroup == 0) {
                        continue;
                    }

                    // At a fixed KV head, separate cores start dQ updates
                    // at different query tiles while visiting the same set.
                    const bool rotateCausal =
                        IS_ATTEN_MASK && tiling_->legacyVarlenSchedule == 1U &&
                        tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::CAUSAL);
                    const uint32_t rotation =
                        qkHeadDim_ == 128 && vHeadDim_ == 128 && qSeqlen_ >= 1024 && s1Length == s2Length &&
                                qBlockSize_ == kvBlockSize_
                            ? (rotateCausal ? s2BlockIdx % validS1Num
                                            : (!IS_ATTEN_MASK && s2BlockIdx < validS1Num ? s2BlockIdx : 0U))
                            : 0U;
                    uint32_t taskInGroup = 0;
                    for (uint32_t groupIdx = groupStart; groupIdx < groupStart + groupCount; ++groupIdx) {
                        for (uint32_t s1Ord = 0; s1Ord < validS1Num; ++s1Ord, ++taskInGroup) {
                            FAGBlockInfo block{};
                            const bool usePrefetch = hasPrefetched;
                            if (usePrefetch) {
                                block = prefetchedBlock;
                            } else {
                                const uint32_t row = s1Ord + rotation;
                                const uint32_t s1BlockIdx = firstValidS1 + (row < validS1Num ? row : row - validS1Num);
                                FillBlockInfoFrom<UseColumnPlan>(batchIdx, n2Idx, groupIdx, s1BlockIdx, s2BlockIdx,
                                                                 qBatchStart, kvBatchStart, s1Length, s2Length, block);
                            }
                            hasPrefetched = false;
                            block.taskId = taskId;
                            if (wideHeadOwn || encoderPlan) {
                                block.atomicDq = s2BlockIdx != 0;
                            }
#ifdef FAG_BAND_SCHEDULE_KERNEL
                            block.splitBandColumn = splitColumn;
#endif
                            block.loadKv = (taskInGroup == 0);
                            block.initDkv = (taskInGroup == 0);
                            block.flushDkv = (taskInGroup + 1 == tasksInGroup);

#ifdef __DAV_CUBE__
                            const bool drainWideK = reuseWideK && !streamKAtColumnBoundary && block.loadKv && hasPrev;
                            if (drainWideK) {
                                // Finish the old column before replacing its L1 K tile.
                                ProcessC5Stage(previousBlock_, true, mm345);
                                ProcessC34Stage(previousBlock_, true, mm345, true);
                            }
                            // New s2 group: free previous KT/VT before reload.
                            if (block.loadKv && ktResident) {
                                mm12.ReleaseResidentKT();
                                ktResident = false;
                            }
                            if (block.loadKv && vtResident) {
                                mm12.ReleaseResidentVT();
                                vtResident = false;
                            }
                            ProcessC1Stage(block, mm12, /*loadQ=*/!usePrefetch);
                            if (moveDqkvBeforeDp && hasPrevPrev) {
                                mm345.SetL0ABStage(mm12.L0ABStage());
                                ProcessC5Stage(prevPrevBlock_, true, mm345);
                                ProcessC34Stage(prevPrevBlock_, true, mm345);
                                mm12.SetL0ABStage(mm345.L0ABStage());
                            }
                            if (stageWide && hasPrev && !drainWideK) {
                                ProcessC5Stage(previousBlock_, true, mm345);
                                // The last row of a long column reloads its K after
                                // the next S stage has started, avoiding a column drain.
                                ProcessC34Stage(previousBlock_, true, mm345,
                                                reuseWideK && !(streamKAtColumnBoundary && block.loadKv));
                            }
                            ProcessC2Stage(block, mm12, /*loadDY=*/!usePrefetch);
                            if (block.loadKv) {
                                ktResident = true;
                                vtResident = true;
                            }
                            // Both MM blocks address the same physical L0A/B slots.
                            // Hand off the cursor so the next MM can load while the
                            // previous MM still consumes the other slot.
                            const bool hasDqkv = depth2 ? hasPrevPrev : hasPrev;
                            if (hasDqkv && !drainWideK && !moveDqkvBeforeDp && !stageWide) {
                                const FAGBlockInfo& dqkv = depth2 ? prevPrevBlock_ : previousBlock_;
                                if (shareL0AB) {
                                    mm345.SetL0ABStage(mm12.L0ABStage());
                                }
                                ProcessC5Stage(dqkv, true, mm345);
                                ProcessC34Stage(dqkv, true, mm345, reuseWideK);
                                if (shareL0AB) {
                                    mm12.SetL0ABStage(mm345.L0ABStage());
                                }
                            }
                            // Prefetch next into the Q/DY slot freed by C34.
                            // Depth-2: freed slot is (t-2)%3 == (t+1)%3.
                            // Depth-1: freed slot is (t-1)%2 == (t+1)%2.
                            const bool canPrefetch = depth2 ? hasPrevPrev : hasPrev;
                            const bool nextColumn = UseColumnPlan && block.flushDkv && entryIdx + 1 < outerEnd;
                            if (canPrefetch && (taskInGroup + 1 < tasksInGroup || nextColumn)) {
                                uint32_t nextGroupIdx = groupIdx;
                                uint32_t nextS1Ord = s1Ord + 1;
                                if (nextS1Ord >= validS1Num) {
                                    nextGroupIdx = groupIdx + 1;
                                    nextS1Ord = 0;
                                }
                                FAGBlockInfo next{};
                                if (nextColumn) {
                                    const uint32_t following = tiling_->columnPlan[coreIdx][entryIdx + 1];
                                    const uint32_t nextBatch = following >> batchShift;
                                    uint64_t nextQ = 0;
                                    uint32_t nextQLength = 0;
                                    GetPlannedBatchShape(nextBatch, nextQ, nextQLength);
                                    const uint32_t nextCol = following & colMask;
                                    uint32_t nextRow = encoderPlan ? 0U : nextCol;
                                    if constexpr (IS_ATTEN_MASK) {
                                        const uint32_t validRows = ((nextQLength + 127U) >> 7U) - nextCol;
                                        nextRow = nextCol;
                                        if (!splitGroups && qSeqlen_ >= 1024) {
                                            nextRow += nextCol % validRows;
                                        }
                                    }
                                    const uint32_t nextLogicalHead = (following >> headShift) & 7U;
                                    const uint32_t nextHead = splitGroups ? nextLogicalHead / 2 : nextLogicalHead;
                                    const uint32_t nextGroup =
                                        splitGroups ? (nextLogicalHead & 1U) * groupsPerSegment : 0U;
                                    FillBlockInfoFrom<UseColumnPlan>(nextBatch, nextHead, nextGroup, nextRow, nextCol,
                                                                     nextQ, nextQ, nextQLength, nextQLength, next);
                                } else {
                                    const uint32_t ordinal = nextS1Ord + rotation;
                                    const uint32_t row =
                                        firstValidS1 + (ordinal < validS1Num ? ordinal : ordinal - validS1Num);
                                    FillBlockInfoFrom<UseColumnPlan>(batchIdx, n2Idx, nextGroupIdx, row, s2BlockIdx,
                                                                     qBatchStart, kvBatchStart, s1Length, s2Length,
                                                                     next);
                                }
                                next.taskId = taskId + 1;
                                PrefetchQDY(next, mm12);
                                prefetchedBlock = next;
                                hasPrefetched = true;
                            }
#endif
#ifdef __DAV_VEC__
                            if (hasPrev) {
                                ProcessV1Stage(previousBlock_, subBlockIdx);
                                ProcessV2Stage(previousBlock_, subBlockIdx, /*releaseC12Ub=*/depth2);
                                if (hasPrevPrev && tiling_->dkCastInUb != 0) {
                                    ProcessInlineDk(prevPrevBlock_, subBlockIdx);
                                }
                            }
#endif
                            if (depth2) {
                                prevPrevBlock_ = previousBlock_;
                                hasPrevPrev = hasPrev;
                            }
                            previousBlock_ = block;
                            hasPrev = true;
                            ++taskId;
                        }
                    }
                }
            }
        }

        // Depth-2 drain: C5(L-1) no longer needs to free P/dS for a later
        // vector (V(L) waits on C5(L-2)). V(L) runs in parallel with C5(L).
#ifdef __DAV_CUBE__
        if (shareL0AB) {
            mm345.SetL0ABStage(mm12.L0ABStage());
        }
#endif
        if (depth2 && hasPrevPrev) {
#ifdef __DAV_CUBE__
            ProcessC5Stage(prevPrevBlock_, false, mm345);
            ProcessC34Stage(prevPrevBlock_, false, mm345);
            // Consume the penultimate V2 release when its slot has no next owner.
            WaitC12UbFree(prevPrevBlock_.taskId % TASK_PINGPONG);
#endif
#ifdef __DAV_VEC__
            if (tiling_->dkCastInUb != 0) {
                ProcessInlineDk(prevPrevBlock_, subBlockIdx);
            }
#endif
        }
        if (hasPrev) {
#ifdef __DAV_CUBE__
            ProcessC5Stage(previousBlock_, false, mm345);
            ProcessC34Stage(previousBlock_, false, mm345, reuseWideK && ktResident);
#endif
#ifdef __DAV_VEC__
            ProcessV1Stage(previousBlock_, subBlockIdx);
            ProcessV2Stage(previousBlock_, subBlockIdx);
            if (tiling_->dkCastInUb != 0) {
                ProcessInlineDk(previousBlock_, subBlockIdx);
            }
#endif
        }
#ifdef __DAV_CUBE__
        if (dkUbPending_) {
            WaitInlineDkFree();
        }
#endif
        cvDepth2_ = false;
#ifdef __DAV_CUBE__
        if (ktResident) {
            mm12.ReleaseResidentKT();
        }
        if (vtResident) {
            mm12.ReleaseResidentVT();
        }
        WaitCubeEvents();
#endif
#ifdef __DAV_VEC__
        WaitVecEvents();
#endif
    }
#endif

    // Short-Q long-KV (maxS1<=16, maxS2>16): core-strided (b,n2) with S2
    // inner so per-head setup is amortized across the few kvTiles. In-order
    // CV (no returnL1). Short bidirectional stays on shortBiDir; longer S
    // stays on legacy RunTasks. SINGLE_VEC: AIV0 owns full M via NO_SPLIT
    // Fixpipe. gid → (b,n2) is arithmetic: kvHeadNum is a global tiling field.
    CATLASS_DEVICE
    void RunTasksShortQ(uint32_t coreIdx, uint32_t subBlockIdx)
    {
#ifdef __DAV_CUBE__
        BlockMmadSdP mm12(resource, Mm12L1Offset());
        BlockMmaddQKV mm345(resource, Mm12L1Offset());
        SetCubeEvents();
#endif
#ifdef __DAV_VEC__
        SetVecEvents();
        if constexpr (SINGLE_VEC) {
            if (subBlockIdx != 0U) {
                WaitVecEvents();
                return;
            }
        }
#endif
        const uint64_t totalHeadGroups = static_cast<uint64_t>(batchNum_) * static_cast<uint64_t>(kvHeadNum_);
        if (totalHeadGroups == 0 || kvHeadNum_ == 0) {
#ifdef __DAV_CUBE__
            WaitCubeEvents();
#endif
#ifdef __DAV_VEC__
            WaitVecEvents();
#endif
            return;
        }

        const uint32_t uniformS1 = shortQUniformS1_ ? static_cast<uint32_t>(tiling_->totalQ / batchNum_) : 0U;
        bool ktResident = false;
        bool vtResident = false;
        uint64_t taskId = 0;
        uint32_t prevBatchIdx = 0xffffffffu;
        uint64_t qBatchStart = 0;
        uint64_t kvBatchStart = 0;
        uint32_t s1Length = 0;
        uint32_t s2Length = 0;
        uint32_t s2BlockNum = 0;

        for (uint64_t localG = 0;; ++localG) {
            const uint64_t gid = localG * static_cast<uint64_t>(coreNum_) + coreIdx;
            if (gid >= totalHeadGroups) {
                break;
            }
            const uint32_t batchIdx = static_cast<uint32_t>(gid / static_cast<uint64_t>(kvHeadNum_));
            const uint32_t n2Idx = static_cast<uint32_t>(gid % static_cast<uint64_t>(kvHeadNum_));
            if (batchIdx != prevBatchIdx) {
                if (shortQUniformS1_) {
                    s1Length = uniformS1;
                    qBatchStart = static_cast<uint64_t>(batchIdx) * s1Length;
                    uint64_t kvEnd = 0;
                    uint64_t kvStart = 0;
                    if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND) {
                        kvEnd = static_cast<uint64_t>(cuSeqKvGm_.GetValue(batchIdx));
                        kvStart = batchIdx == 0 ? 0 : static_cast<uint64_t>(cuSeqKvGm_.GetValue(batchIdx - 1));
                    } else {
                        kvStart = static_cast<uint64_t>(batchIdx) * kvSeqlen_;
                        kvEnd = kvStart + kvSeqlen_;
                    }
                    kvBatchStart = kvStart;
                    s2Length = hasSeqUsedKv_ ? static_cast<uint32_t>(seqUsedKvGm_.GetValue(batchIdx))
                                             : static_cast<uint32_t>(kvEnd - kvStart);
                } else {
                    GetBatchShape(batchIdx, qBatchStart, kvBatchStart, s1Length, s2Length);
                }
                s2BlockNum = static_cast<uint32_t>(CeilDiv(s2Length, kvBlockSize_));
                prevBatchIdx = batchIdx;
            }

            if (s1Length == 0 || s2Length == 0 || s2BlockNum == 0) {
                continue;
            }

            // Inner S2: same (b,n2) keeps batch/head addressing hot; each S2
            // tile still reloads its K/V slice and owns its dk/dv column.
            for (uint32_t s2BlockIdx = 0; s2BlockIdx < s2BlockNum; ++s2BlockIdx) {
                uint32_t firstValidS1 = 0;
                uint32_t validS1Num = 0;
                GetValidS1BlockRange(s1Length, s2Length, s2BlockIdx, firstValidS1, validS1Num);
                const uint32_t tasksInGroup = groupNum_ * validS1Num;
                if (tasksInGroup == 0) {
                    continue;
                }

                uint32_t taskInGroup = 0;
                for (uint32_t groupIdx = 0; groupIdx < groupNum_; ++groupIdx) {
                    for (uint32_t s1Ord = 0; s1Ord < validS1Num; ++s1Ord, ++taskInGroup) {
                        FAGBlockInfo block{};
                        const uint32_t s1BlockIdx = firstValidS1 + s1Ord;
                        FillBlockInfoFrom(batchIdx, n2Idx, groupIdx, s1BlockIdx, s2BlockIdx, qBatchStart, kvBatchStart,
                                          s1Length, s2Length, block);
                        block.taskId = taskId;
                        block.loadKv = (taskInGroup == 0);
                        block.initDkv = (taskInGroup == 0);
                        block.flushDkv = (taskInGroup + 1 == tasksInGroup);
                        // FagPre zeros dq; first S2 tile overwrites, later tiles atomic-add.
                        // Core-strided (b,n2) keeps all S2 of a head on one AIC in order.
                        block.atomicDq = (s2BlockIdx > 0);

#ifdef __DAV_CUBE__
                        if (block.loadKv && ktResident) {
                            mm12.ReleaseResidentKT();
                            ktResident = false;
                        }
                        if (block.loadKv && vtResident) {
                            mm12.ReleaseResidentVT();
                            vtResident = false;
                        }
                        ProcessC1Stage(block, mm12);
                        ProcessC2Stage(block, mm12);
                        if (block.loadKv) {
                            ktResident = true;
                            vtResident = true;
                        }
#endif
#ifdef __DAV_VEC__
                        ProcessV1Stage(block, subBlockIdx);
                        ProcessV2Stage(block, subBlockIdx);
#endif
#ifdef __DAV_CUBE__
                        ProcessC5Stage(block, /*returnL1=*/false, mm345);
                        ProcessC34Stage(block, /*returnL1=*/false, mm345);
#endif
                        ++taskId;
                    }
                }
            }
        }

#ifdef __DAV_CUBE__
        if (ktResident) {
            mm12.ReleaseResidentKT();
        }
        if (vtResident) {
            mm12.ReleaseResidentVT();
        }
        WaitCubeEvents();
#endif
#ifdef __DAV_VEC__
        WaitVecEvents();
#endif
    }

    // Short bidirectional (maxS1/S2 <= 16): one S1×S2 tile per (b,n2), with
    // GQA groups accumulated on the same AIC (init first / flush last). Core-
    // strided (b,n2) + in-order CV (no returnL1). Scattering (b,n2,g) as
    // independent tasks used to overwrite shared dk/dv under earlyDkvCast
    // (no atomic). Legacy RunTasks stays for longer S. SINGLE_VEC: AIV0 owns
    // full M; cube handshakes only AIV0.
    CATLASS_DEVICE
    void RunTasksShortBiDir(uint32_t coreIdx, uint32_t subBlockIdx)
    {
#ifdef __DAV_CUBE__
        BlockMmadSdP mm12(resource, Mm12L1Offset());
        BlockMmaddQKV mm345(resource, Mm12L1Offset());
        SetCubeEvents();
#endif
#ifdef __DAV_VEC__
        SetVecEvents();
        if constexpr (SINGLE_VEC) {
            if (subBlockIdx != 0U) {
                WaitVecEvents();
                return;
            }
        }
#endif
        // One schedule unit per (b,n2); group heads share that unit's dk/dv.
        const uint64_t tasksPerBatch = static_cast<uint64_t>(kvHeadNum_);
        if (tasksPerBatch == 0 || batchNum_ == 0 || groupNum_ == 0) {
#ifdef __DAV_CUBE__
            WaitCubeEvents();
#endif
#ifdef __DAV_VEC__
            WaitVecEvents();
#endif
            return;
        }
        const uint64_t totalTasks = static_cast<uint64_t>(batchNum_) * tasksPerBatch;
        const uint32_t uniformS1 = shortBiDirUniform_ ? static_cast<uint32_t>(tiling_->totalQ / batchNum_) : 0U;
        const uint32_t uniformS2 = shortBiDirUniform_ ? static_cast<uint32_t>(tiling_->totalKv / batchNum_) : 0U;
        bool ktResident = false;
        bool vtResident = false;
        uint64_t taskId = 0;

        for (uint64_t localTask = 0;; ++localTask) {
            const uint64_t taskGlobal = localTask * static_cast<uint64_t>(coreNum_) + coreIdx;
            if (taskGlobal >= totalTasks) {
                break;
            }
            const uint32_t batchIdx = static_cast<uint32_t>(taskGlobal / tasksPerBatch);
            const uint32_t n2Idx = static_cast<uint32_t>(taskGlobal % tasksPerBatch);

            uint64_t qBatchStart = 0;
            uint64_t kvBatchStart = 0;
            uint32_t s1Length = 0;
            uint32_t s2Length = 0;
            if (shortBiDirUniform_) {
                s1Length = uniformS1;
                s2Length = uniformS2;
                qBatchStart = static_cast<uint64_t>(batchIdx) * s1Length;
                kvBatchStart = static_cast<uint64_t>(batchIdx) * s2Length;
            } else {
                GetBatchShape(batchIdx, qBatchStart, kvBatchStart, s1Length, s2Length);
            }
            if (s1Length == 0 || s2Length == 0) {
                continue;
            }

            for (uint32_t groupIdx = 0; groupIdx < groupNum_; ++groupIdx) {
                FAGBlockInfo block{};
                FillBlockInfoFrom(batchIdx, n2Idx, groupIdx, /*s1BlockIdx=*/0, /*s2BlockIdx=*/0, qBatchStart,
                                  kvBatchStart, s1Length, s2Length, block);
                block.taskId = taskId;
                block.loadKv = (groupIdx == 0U);
                block.initDkv = (groupIdx == 0U);
                block.flushDkv = (groupIdx + 1U == groupNum_);
                // FagPre zeros dq; each group writes a distinct q head.
                block.atomicDq = false;

#ifdef __DAV_CUBE__
                if (block.loadKv && ktResident) {
                    mm12.ReleaseResidentKT();
                    ktResident = false;
                }
                if (block.loadKv && vtResident) {
                    mm12.ReleaseResidentVT();
                    vtResident = false;
                }
                ProcessC1Stage(block, mm12);
                ProcessC2Stage(block, mm12);
                if (block.loadKv) {
                    ktResident = true;
                    vtResident = true;
                }
#endif
#ifdef __DAV_VEC__
                ProcessV1Stage(block, subBlockIdx);
                ProcessV2Stage(block, subBlockIdx);
#endif
#ifdef __DAV_CUBE__
                // returnL1=false: L0C dk/dv slots survive across GQA groups
                // (SDP uses slots 0/1; dk/dv use 2/3) until flushDkv.
                ProcessC5Stage(block, /*returnL1=*/false, mm345);
                ProcessC34Stage(block, /*returnL1=*/false, mm345);
#endif
                ++taskId;
            }
        }

#ifdef __DAV_CUBE__
        if (ktResident) {
            mm12.ReleaseResidentKT();
        }
        if (vtResident) {
            mm12.ReleaseResidentVT();
        }
        WaitCubeEvents();
#endif
#ifdef __DAV_VEC__
        WaitVecEvents();
#endif
    }

    template <bool Fixed128 = false>
    CATLASS_DEVICE void FillBlockInfoFrom(uint32_t batchIdx, uint32_t n2Idx, uint32_t groupIdx, uint32_t s1BlockIdx,
                                          uint32_t s2BlockIdx, uint64_t qBatchStart, uint64_t kvBatchStart,
                                          uint32_t s1Length, uint32_t s2Length, FAGBlockInfo& block)
    {
        const uint32_t queryTile = Fixed128 ? 128U : qBlockSize_;
        const uint32_t keyTile = Fixed128 ? 128U : kvBlockSize_;
        const uint64_t qDim = Fixed128 ? 128U : qkHeadDim_;
        const uint64_t vDim = Fixed128 ? 128U : vHeadDim_;
        const uint32_t s1Start = s1BlockIdx * queryTile;
        const uint32_t s2Start = s2BlockIdx * keyTile;
        const uint64_t totalS1Start = qBatchStart + s1Start;
        const uint64_t totalS2Start = kvBatchStart + s2Start;
        const uint64_t qHeadIdx = static_cast<uint64_t>(n2Idx) * groupNum_ + groupIdx;

        block.batchIdx = batchIdx;
        block.n2Idx = n2Idx;
        block.groupIdx = groupIdx;
        block.s1BlockIdx = s1BlockIdx;
        block.s2BlockIdx = s2BlockIdx;
        block.s1Start = s1Start;
        block.s2Start = s2Start;
        block.curBatchS1 = s1Length;
        block.curBatchS2 = s2Length;
        block.s1Extend = Min(queryTile, s1Length - s1Start);
        block.s2Extend = Min(keyTile, s2Length - s2Start);
        block.totalS1Start = totalS1Start;
        block.totalS2Start = totalS2Start;
        block.qOffset = (totalS1Start * qHeadNum_ + qHeadIdx) * qDim;
        block.kOffset = (totalS2Start * kvHeadNum_ + n2Idx) * qDim;
        block.vOffset = (totalS2Start * kvHeadNum_ + n2Idx) * vDim;
        block.doutOffset = (totalS1Start * qHeadNum_ + qHeadIdx) * vDim;
        block.firstHalfRealS1 = SINGLE_VEC ? block.s1Extend : CeilDiv(block.s1Extend, 2U);
    }

#ifdef __DAV_CUBE__
    CATLASS_DEVICE
    void SetCubeEvents()
    {
        // L0A ping/pong: 0/1
        // L0B ping/pong: 2/3.
        for (uint32_t eventId = 0; eventId < 4; ++eventId) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(eventId);
        }
        // mm12/mm345 L1 slots + RES_K half-slot token (L1_EVENT_COUNT).
        for (uint32_t eventId = 0; eventId < Catlass::Gemm::Ascend950FagL1Layout::L1_EVENT_COUNT; ++eventId) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(eventId);
        }
        // One availability token for every physical 64-KB L0C slot.
        for (uint32_t eventId = 0; eventId < Catlass::Gemm::Ascend950FagL0CLayout::L0C_SLOT_NUM; ++eventId) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(eventId);
        }
    }

    CATLASS_DEVICE
    void WaitCubeEvents()
    {
        for (uint32_t eventId = 0; eventId < 4; ++eventId) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(eventId);
        }
        for (uint32_t eventId = 0; eventId < Catlass::Gemm::Ascend950FagL1Layout::L1_EVENT_COUNT; ++eventId) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(eventId);
        }
        for (uint32_t eventId = 0; eventId < Catlass::Gemm::Ascend950FagL0CLayout::L0C_SLOT_NUM; ++eventId) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(eventId);
        }
    }

    CATLASS_DEVICE
    uint32_t QdyPing(FAGBlockInfo const& block) const
    {
        return cvDepth2_ ? static_cast<uint32_t>(block.taskId % Catlass::Gemm::Ascend950FagL1Layout::QDY_DEPTH)
                         : static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
    }

    CATLASS_DEVICE
    void WaitC12UbFree(uint32_t slot)
    {
        const uint16_t freeFlag = SYNC_V2_TO_FIX_UB_FREE[slot];
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(freeFlag);
        if constexpr (!SINGLE_VEC) {
            AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(freeFlag + V0_V1_FLAG_ID_OFFSET);
        }
    }

    CATLASS_DEVICE
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
    void ProcessC1Stage(FAGBlockInfo const& block, BlockMmadSdP& mm12, bool loadQ = true)
#else
    void ProcessC1Stage(FAGBlockInfo const& block, BlockMmadSdP& mm12, bool loadQ = true, bool dpIssued = false,
                        bool ktPrefetched = false)
#endif
    {
        const uint32_t ubSlot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        const uint32_t qdyPing = QdyPing(block);
        const uint16_t flagId = SYNC_C1_TO_V1_FLAG[ubSlot];
        // V2 also reads the C1 result for softcap. Both result buffers stay
        // live until the paired vector sub-blocks finish V2 for the prior task.
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
        if (cvDepth2_ && block.taskId >= TASK_PINGPONG) {
#else
        if (!dpIssued && cvDepth2_ && block.taskId >= TASK_PINGPONG) {
#endif
            WaitC12UbFree(ubSlot);
        }
        auto q = MakeGmTensor(qGm_, InputOffset(inputStrides_.q, block, true), block.s1Extend, qkHeadDim_,
                              inputStrides_.q.sequence);
        auto k = MakeGmTensor(kGm_, InputOffset(inputStrides_.k, block, false), block.s2Extend, qkHeadDim_,
                              inputStrides_.k.sequence);
        auto v = MakeGmTensor(vGm_, InputOffset(inputStrides_.v, block, false), block.s2Extend, vHeadDim_,
                              inputStrides_.v.sequence);
        auto sLayout = tla::MakeLayout(tla::MakeShape(block.s1Extend, block.s2Extend),
                                       tla::MakeStride(UB_S2_ROW_STRIDE, tla::Int<1>{}));
        auto s = tla::MakeTensor(ubMm1ResTensor[ubSlot], sLayout, Catlass::Arch::PositionUB{});
        // Prefetch V^T on the group’s first task so MTE2 overlaps S cube.
        mm12.ComputeS(q, k, s, Catlass::GemmCoord(block.s1Extend, block.s2Extend, qkHeadDim_), block.loadKv, qdyPing,
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                      block.loadKv, v, block.s2Extend, vHeadDim_, loadQ);
#else
                      block.loadKv && !dpIssued && !ktPrefetched, v, block.s2Extend, vHeadDim_, loadQ, ktPrefetched);
#endif
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(flagId);
        if constexpr (!SINGLE_VEC) {
            AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(flagId + V0_V1_FLAG_ID_OFFSET);
        }
    }

    CATLASS_DEVICE
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
    void ProcessC2Stage(FAGBlockInfo const& block, BlockMmadSdP& mm12, bool loadDY = true)
#else
    void ProcessC2Stage(FAGBlockInfo const& block, BlockMmadSdP& mm12, bool loadDY = true, bool dpFirst = false,
                        bool useSlot1 = false)
#endif
    {
        const uint32_t ubSlot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        const uint32_t qdyPing = QdyPing(block);
        const uint16_t flagId = SYNC_C2_TO_V2_FLAG[ubSlot];
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if (UseHeadDkSlot()) {
            if (headDkPending_[ubSlot]) {
                WaitC12UbFree(ubSlot);
                headDkPending_[ubSlot] = false;
            }
        }
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
        auto dy = MakeGmTensor(doutGm_, InputOffset(inputStrides_.dout, block, true), block.s1Extend, vHeadDim_,
                               inputStrides_.dout.sequence);
        auto v = MakeGmTensor(vGm_, InputOffset(inputStrides_.v, block, false), block.s2Extend, vHeadDim_,
                              inputStrides_.v.sequence);
        auto dpLayout = tla::MakeLayout(tla::MakeShape(block.s1Extend, block.s2Extend),
                                        tla::MakeStride(UB_S2_ROW_STRIDE, tla::Int<1>{}));
        auto dp = tla::MakeTensor(ubMm2ResTensor[ubSlot], dpLayout, Catlass::Arch::PositionUB{});
        // VT already prefetched in C1 when loadKv; only wait on first use.
        mm12.ComputeDP(dy, v, dp, Catlass::GemmCoord(block.s1Extend, block.s2Extend, vHeadDim_),
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                       /*loadV=*/false, /*waitV=*/block.loadKv, qdyPing, loadDY);
#else
                       /*loadV=*/dpFirst && block.loadKv, /*waitV=*/block.loadKv, qdyPing, loadDY, useSlot1);
#endif
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(flagId);
        if constexpr (!SINGLE_VEC) {
            AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(flagId + V0_V1_FLAG_ID_OFFSET);
        }
    }

    // Mid-seq Q/dY preload into the slot freed by C34 of an older task.
    CATLASS_DEVICE
    void PrefetchQDY(FAGBlockInfo const& block, BlockMmadSdP& mm12)
    {
        const uint32_t qdyPing = QdyPing(block);
        auto q = MakeGmTensor(qGm_, InputOffset(inputStrides_.q, block, true), block.s1Extend, qkHeadDim_,
                              inputStrides_.q.sequence);
        auto dy = MakeGmTensor(doutGm_, InputOffset(inputStrides_.dout, block, true), block.s1Extend, vHeadDim_,
                               inputStrides_.dout.sequence);
        mm12.PrefetchQ(q, Catlass::GemmCoord(block.s1Extend, block.s2Extend, qkHeadDim_), qdyPing);
        mm12.PrefetchDY(dy, Catlass::GemmCoord(block.s1Extend, block.s2Extend, vHeadDim_), qdyPing);
    }

    CATLASS_DEVICE
    void ProcessC5Stage(FAGBlockInfo const& block, bool returnL1, BlockMmaddQKV& mm345)
    {
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_V1_TO_C5_FLAG);
        if constexpr (!SINGLE_VEC) {
            AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_V1_TO_C5_FLAG + V0_V1_FLAG_ID_OFFSET);
        }

        const uint32_t pdsSlot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        const uint32_t qdyPing = QdyPing(block);

        // D<=128: prefetch RowMajor K into RES_KT upper half so MTE2 overlaps
        // with dv cube; subsequent C34 tasks in the group reuse it.
        if (block.initDkv && qkHeadDim_ <= 128U) {
            auto k = MakeGmTensor(kGm_, InputOffset(inputStrides_.k, block, false), block.s2Extend, qkHeadDim_,
                                  inputStrides_.k.sequence);
            mm345.LoadResidentK(k, block.s2Extend, qkHeadDim_);
        }

        // Reuse L1 dY from C2. Small D accumulates in L0C until flush;
        // large D flushes each slice to workspace, overwriting on the first
        // contribution when skipDkvClear is set.
        // earlyDkvCast (TND D<=128): Fixpipe fp32→bf16/fp16 into user dk/dv.
        // Use dense TND output pitches (same as CastRegionRows / FagPost) —
        // input K/V may be padded/strided and must not drive the write pitch.
#ifdef FAG_DENSE_BSND_KERNEL
        if (false) {
#else
        if (earlyDkvCast_ || tiling_->wideDvDirect != 0) {
#endif
            const uint64_t dvRow = static_cast<uint64_t>(kvHeadNum_) * vHeadDim_;
            const uint64_t dvOff = block.totalS2Start * dvRow + static_cast<uint64_t>(block.n2Idx) * vHeadDim_;
            auto dv = MakeGmTensor(dvGm_, dvOff, block.s2Extend, vHeadDim_, dvRow);
            mm345.ComputeDv(l1PTensor[pdsSlot], dv, Catlass::GemmCoord(block.s1Extend, vHeadDim_, block.s2Extend),
                            qdyPing, block.initDkv, block.flushDkv, /*enAtomicDv=*/false, /*fixpipeScaleDv=*/1.0f,
                            tiling_->wideDvDirect != 0);
        } else {
            auto dv = MakeGmTensor(dvWorkspaceGm_, block.vOffset, block.s2Extend, vHeadDim_, kvHeadNum_ * vHeadDim_);
            mm345.ComputeDv(l1PTensor[pdsSlot], dv, Catlass::GemmCoord(block.s1Extend, vHeadDim_, block.s2Extend),
                            qdyPing, block.initDkv, block.flushDkv,
#ifdef FAG_DENSE_BSND_KERNEL
                            /*enAtomicDv=*/denseSplit_, /*fixpipeScaleDv=*/1.0f, DenseWide);
#else
                            /*enAtomicDv=*/(!OrderedMaskedBsnd && tiling_->splitQColumns != 0) ||
                                block.splitBandColumn || tiling_->legacyVarlenSchedule == 2U ||
                                (tiling_->legacyVarlenSchedule == 3U && block.s2Extend < 128U) ||
                                (vHeadDim_ > BlockMmaddQKV::BASE && tiling_->wideDvResident == 0 &&
                                 !(tiling_->skipDkvClear != 0 && block.initDkv)),
                            /*fixpipeScaleDv=*/1.0f, tiling_->wideDvResident != 0);
#endif
        }
        if (returnL1) {
            AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_C5_TO_V1_FLAG);
            if constexpr (!SINGLE_VEC) {
                AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_C5_TO_V1_FLAG + V0_V1_FLAG_ID_OFFSET);
            }
        }
    }

    CATLASS_DEVICE
    void WaitInlineDkFree()
    {
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V5_TO_C34_FLAG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V5_TO_C34_FLAG + V0_V1_FLAG_ID_OFFSET);
    }

    CATLASS_DEVICE
    void ProcessC34Stage(FAGBlockInfo const& block, bool returnL1, BlockMmaddQKV& mm345, bool reuseKT = false)
    {
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_V2_TO_C34_FLAG);
        if constexpr (!SINGLE_VEC) {
            AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_V2_TO_C34_FLAG + V0_V1_FLAG_ID_OFFSET);
        }

        const uint32_t pdsSlot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        const uint32_t qdyPing = QdyPing(block);

        auto k = MakeGmTensor(kGm_, InputOffset(inputStrides_.k, block, false), block.s2Extend, qkHeadDim_,
                              inputStrides_.k.sequence);
        auto dq = MakeGmTensor(dqWorkspaceGm_, block.qOffset, block.s1Extend, qkHeadDim_, qHeadNum_ * qkHeadDim_);

        // D<=128: waitResidentK on first task (C5 prefetched); later tasks hit
        // resident K. D>128 streams K via DY scratch. With skipDkvClear,
        // initDkv disables atomic add for every slice of the first task.
#ifdef FAG_DENSE_BSND_KERNEL
        if (false) {
#else
        if (tiling_->dkCastInUb != 0) {
#endif
            // The previous dK slab can be reused only after both stores complete.
            if (block.flushDkv && dkUbPending_) {
                WaitInlineDkFree();
            }
            auto layout =
                tla::MakeLayout(tla::MakeShape(block.s2Extend, qkHeadDim_), tla::MakeStride(qkHeadDim_, tla::Int<1>{}));
            auto dk = tla::MakeTensor(inlineDkUb_, layout, Catlass::Arch::PositionUB{});
            mm345.ComputeDqDkToUb(l1dSTensor[pdsSlot], dq, dk,
                                  Catlass::GemmCoord(block.s1Extend, qkHeadDim_, block.s2Extend), qdyPing,
                                  block.initDkv, block.atomicDq, block.initDkv, block.flushDkv);
            if (block.flushDkv) {
                AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C34_TO_V5_FLAG);
                AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C34_TO_V5_FLAG + V0_V1_FLAG_ID_OFFSET);
#ifndef FAG_DENSE_BSND_KERNEL
                dkUbPending_ = true;
#endif
            }
        } else if (earlyDkvCast_) {
            const uint64_t dkRow = static_cast<uint64_t>(kvHeadNum_) * qkHeadDim_;
            const uint64_t dkOff = block.totalS2Start * dkRow + static_cast<uint64_t>(block.n2Idx) * qkHeadDim_;
            auto dk = MakeGmTensor(dkGm_, dkOff, block.s2Extend, qkHeadDim_, dkRow);
            mm345.ComputeDqDk(l1dSTensor[pdsSlot], k, dq, dk,
                              Catlass::GemmCoord(block.s1Extend, qkHeadDim_, block.s2Extend), qdyPing,
                              /*waitResidentK=*/block.initDkv, /*enAtomicDq=*/block.atomicDq, block.initDkv,
                              block.flushDkv, /*enAtomicDk=*/false, /*fixpipeScaleDk=*/scaleValue_);
        } else {
            auto dk = MakeGmTensor(dkWorkspaceGm_, block.kOffset, block.s2Extend, qkHeadDim_, kvHeadNum_ * qkHeadDim_);
            mm345.ComputeDqDk(
                l1dSTensor[pdsSlot], k, dq, dk, Catlass::GemmCoord(block.s1Extend, qkHeadDim_, block.s2Extend), qdyPing,
                /*waitResidentK=*/block.initDkv, /*enAtomicDq=*/block.atomicDq, block.initDkv, block.flushDkv,
#ifdef FAG_DENSE_BSND_KERNEL
                /*enAtomicDk=*/denseSplit_ || (DenseWide && !(denseNoClear_ && block.initDkv)),
                /*fixpipeScaleDk=*/1.0f, reuseKT, DenseWide, DenseWide);
#else
                /*enAtomicDk=*/(!OrderedMaskedBsnd && tiling_->splitQColumns != 0) || block.splitBandColumn ||
                    tiling_->legacyVarlenSchedule == 2U ||
                    (tiling_->legacyVarlenSchedule == 3U && block.s2Extend < 128U) ||
                    (qkHeadDim_ > BlockMmaddQKV::BASE && !(tiling_->skipDkvClear != 0 && block.initDkv)),
                /*fixpipeScaleDk=*/1.0f, reuseKT, tiling_->wideDvResident != 0,
                !IS_ATTEN_MASK && !IS_DTM && qkHeadDim_ == 256 && qSeqlen_ >= 2048 && tiling_->wideDvResident != 0);
#endif
        }
        if (returnL1) {
            AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_C34_TO_V2_FLAG);
            if constexpr (!SINGLE_VEC) {
                AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_C34_TO_V2_FLAG + V0_V1_FLAG_ID_OFFSET);
            }
        }
    }

#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    CATLASS_DEVICE bool KeepFirstDkSlice() const
    {
        if constexpr (WideDenseSwizzle)
            return true;
        const bool longDenseWide = INPUT_LAYOUT == FAGTiling950::Layout::BSND && !IS_ATTEN_MASK && detPrivDkv_ &&
                                   detBufNum_ == 1 && groupNum_ == 1 && qkHeadDim_ == 256 && vHeadDim_ == 256 &&
                                   qSeqlen_ >= 4096 && qSeqlen_ == kvSeqlen_ &&
                                   (detKind_ == fag_det::KIND_DENSE_INDEX || detKind_ == fag_det::KIND_DENSE_SWIZZLE);
        // Each real column of this folded triangle is accumulated in one
        // contiguous run on one core. Hold its first 128 dK features in L0C.
        const bool foldedWide = (INPUT_LAYOUT == FAGTiling950::Layout::BSND ||
                                 (INPUT_LAYOUT == FAGTiling950::Layout::TND &&
                                  tiling_->totalQ == static_cast<uint64_t>(batchNum_) * qSeqlen_ &&
                                  tiling_->totalKv == static_cast<uint64_t>(batchNum_) * kvSeqlen_)) &&
                                IS_ATTEN_MASK && detKind_ == fag_det::KIND_GQA_CAUSAL && groupNum_ == 1 &&
                                detBufNum_ == 1 && detPrivDkv_ && qSeqlen_ == 4096 && kvSeqlen_ == 4096 &&
                                qkHeadDim_ == 256 && vHeadDim_ == 256 && qBlockSize_ == 128 && kvBlockSize_ == 128;
        return WideColumnResident() && (qSeqlen_ <= 512 || longDenseWide || foldedWide ||
                                        (INPUT_LAYOUT == FAGTiling950::Layout::TND && !IS_ATTEN_MASK &&
                                         detKind_ == fag_det::KIND_BALANCED_COLUMN && detBufNum_ == 1));
    }

#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
    CATLASS_DEVICE bool WideColumnResident() const
    {
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
        const bool denseColumn = INPUT_LAYOUT == FAGTiling950::Layout::BSND && qSeqlen_ >= 4096 && detPrivDkv_ &&
                                 detBufNum_ == 1 &&
                                 (detKind_ == fag_det::KIND_DENSE_INDEX || detKind_ == fag_det::KIND_DENSE_SWIZZLE);
        return (fag_det::OwnsHead(detKind_) || denseColumn) && qkHeadDim_ == 256 && vHeadDim_ == 256;
#else
        if constexpr (WideDenseSwizzle)
            return true;
        if constexpr (HeadDim != 0)
            return HeadDim == 256;
        return tiling_->wideDvResident != 0;
#endif
    }

    // BN2S2 dV: shared columns add to the FP32 workspace. Each private
    // column uses a core-local accumulator and is published to the paired
    // AIVs for conversion when its last task completes.
    CATLASS_DEVICE
    void ProcessC5StageBn2s2(FAGBlockInfo const& block, bool returnL1, BlockMmaddQKV& mm345, bool colEnd)
    {
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_V1_TO_C5_FLAG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_V1_TO_C5_FLAG + V0_V1_FLAG_ID_OFFSET);

        const uint32_t parity = block.detParity & 1U;
        const uint64_t bufIdx = static_cast<uint64_t>(coreIdxBn2s2_) * detBufNum_ + parity;
        if (detPrivDkv_) {
            if (!dvAnyOpen_) {
                if (dvColumnStarted_ && !tiling_->wideDvDirect) {
                    // Reuse gate: the previous column's cast must have drained the
                    // private buffers before the first overwrite.
                    AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V6_TO_C5_FLAG);
                    AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V6_TO_C5_FLAG +
                                                                               V0_V1_FLAG_ID_OFFSET);
                }
                dvAnyOpen_ = true;
                dvColumnStarted_ = true;
            }
        }
        const bool firstOfBuf = detPrivDkv_ && !dvBufOpen_[parity];
        dvBufOpen_[parity] = true;

        const uint32_t slot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        // Prefetch row-major K for C34. A single private column keeps K in
        // L1 and dK in L0C until the last contribution to that column.
        const bool residentDk = detPrivDkv_ && detBufNum_ == 1U && qkHeadDim_ <= BlockMmaddQKV::BASE;
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
        if (qkHeadDim_ <= BlockMmaddQKV::BASE && (!residentDk || firstOfBuf)) {
#else
        if (qkHeadDim_ <= BlockMmaddQKV::BASE && (!residentDk || firstOfBuf) && block.initDkv) {
#endif
            auto k = MakeGmTensor(kGm_, InputOffset(inputStrides_.k, block, false), block.s2Extend, qkHeadDim_,
                                  inputStrides_.k.sequence);
            mm345.LoadResidentK(k, block.s2Extend, qkHeadDim_);
        }
        // dY is already in L1 DY[slot] from C2; release it here.
        if (tiling_->wideDvDirect != 0) {
            auto dv = MakeGmTensor(dvGm_, block.vOffset, block.s2Extend, vHeadDim_, kvHeadNum_ * vHeadDim_);
            mm345.ComputeDv(l1PTensor[slot], dv, Catlass::GemmCoord(block.s1Extend, vHeadDim_, block.s2Extend), slot,
                            firstOfBuf, colEnd, false, 1.0f, WideColumnResident());
        } else if (detPrivDkv_) {
            auto dv = MakeGmTensor(dvPrivGm_, bufIdx * dvPrivSlotElems_, block.s2Extend, vHeadDim_, vHeadDimAlign_);
            const bool wide = WideColumnResident();
            const bool residentDv = detBufNum_ == 1U && (vHeadDim_ <= BlockMmaddQKV::BASE || wide);
            mm345.ComputeDv(l1PTensor[slot], dv, Catlass::GemmCoord(block.s1Extend, vHeadDim_, block.s2Extend), slot,
                            /*initDv=*/!residentDv || firstOfBuf, /*flushDv=*/!residentDv || colEnd,
                            /*enAtomicDv=*/!residentDv && !firstOfBuf, 1.0f, /*keepDv=*/wide);
            if (!residentDv) {
                // Order the initial overwrite and later atomic additions to
                // this buffer before the next C5 update or the AIV read.
                AscendC::PipeBarrier<PIPE_FIX>();
            }
        } else {
            auto dv = MakeGmTensor(dvWorkspaceGm_, block.vOffset, block.s2Extend, vHeadDim_, kvHeadNum_ * vHeadDim_);
            mm345.ComputeDv(l1PTensor[slot], dv, Catlass::GemmCoord(block.s1Extend, vHeadDim_, block.s2Extend), slot,
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                            /*initDv=*/true, /*flushDv=*/true, /*enAtomicDv=*/true);
#else
                            /*initDv=*/block.initDkv, /*flushDv=*/block.flushDkv, /*enAtomicDv=*/block.atomicSharedKv);
#endif
        }

        if (detPrivDkv_ && colEnd) {
            if (!tiling_->wideDvDirect) {
                AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C5_TO_V6_FLAG);
                AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C5_TO_V6_FLAG + V0_V1_FLAG_ID_OFFSET);
            }
            dvAnyOpen_ = false;
            dvBufOpen_[0] = false;
            dvBufOpen_[1] = false;
        }

        if (returnL1) {
            AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_C5_TO_V1_FLAG);
            AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_C5_TO_V1_FLAG + V0_V1_FLAG_ID_OFFSET);
        }
    }

    // BN2S2 dq/dk.  dq accumulates atomically in the full fp32 workspace
    // (round-ordered by the mode-0 barrier); dk follows the same private
    // per-column scheme as dv.
    CATLASS_DEVICE
    void ProcessC34StageBn2s2(FAGBlockInfo const& block, bool returnL1, BlockMmaddQKV& mm345, bool colEnd)
    {
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_V2_TO_C34_FLAG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_V2_TO_C34_FLAG + V0_V1_FLAG_ID_OFFSET);

        const uint32_t parity = block.detParity & 1U;
        const uint64_t bufIdx = static_cast<uint64_t>(coreIdxBn2s2_) * detBufNum_ + parity;
        const bool directDk = earlyDkvCast_;
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        const bool waitPrivateDk = !directDk && !UseHeadDkSlot();
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
        if (detPrivDkv_) {
            if (!dkAnyOpen_) {
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                if (dkColumnStarted_ && !directDk) {
#else
                if (dkColumnStarted_ && waitPrivateDk) {
#endif
                    AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V5_TO_C34_FLAG);
                    AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V5_TO_C34_FLAG +
                                                                               V0_V1_FLAG_ID_OFFSET);
                }
                dkAnyOpen_ = true;
                dkColumnStarted_ = true;
            }
        }
        const bool firstOfBuf = detPrivDkv_ && !dkBufOpen_[parity];
        dkBufOpen_[parity] = true;

        const uint32_t slot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        auto k = MakeGmTensor(kGm_, InputOffset(inputStrides_.k, block, false), block.s2Extend, qkHeadDim_,
                              inputStrides_.k.sequence);
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
        auto dq = MakeGmTensor(dqWorkspaceGm_, block.qOffset, block.s1Extend, qkHeadDim_, qHeadNum_ * qkHeadDim_);
#else
        uint64_t dqOffset = block.qOffset;
        uint32_t dqStride = qHeadNum_ * qkHeadDim_;
        if constexpr (HeadDim != 0) {
            if (!earlyDkvCast_ && castChunkRows_) {
                dqStride = HeadDim;
                dqOffset =
                    ((static_cast<uint64_t>(block.batchIdx) * qHeadNum_ + block.n2Idx) * qSeqlen_ + block.s1Start) *
                    HeadDim;
            }
        }
        auto dq = MakeGmTensor(dqWorkspaceGm_, dqOffset, block.s1Extend, qkHeadDim_, dqStride);
#endif
        // Q is read from L1 Q[slot] (loaded by C1), K from the resident slot
        // (prefetched by C5) for D<=128; D>128 streams K through DY scratch.
        bool atomicDq = !fag_det::OwnsHead(detKind_) || block.s2BlockIdx != 0;
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if (detKind_ == fag_det::KIND_BALANCED_COLUMN || detKind_ == fag_det::KIND_SHORT_PAIR)
            atomicDq = block.atomicDq;
        if (HeadDim && block.issueRound >= tailStart_)
            atomicDq = block.s1BlockIdx != block.s2BlockIdx;
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if constexpr (ShortFoldGqa) {
            const bool second = ((block.batchIdx * kvHeadNum_ + block.n2Idx) & 1U) != 0;
            atomicDq = block.s1BlockIdx == 1U && block.s2BlockIdx == static_cast<uint32_t>(second);
        } else
#endif
            if (detKind_ == fag_det::KIND_GQA_CAUSAL || detKind_ == fag_det::KIND_PADDED_COLUMN ||
                (INPUT_LAYOUT != FAGTiling950::Layout::TND && detKind_ == fag_det::KIND_TND_GQA_COLUMN)) {
            atomicDq = !fag_det::FirstGroupedDq(detKind_, detShape_, block.batchIdx * kvHeadNum_ + block.n2Idx,
                                                block.s1BlockIdx, block.s2BlockIdx);
        }
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if (UseHeadDkSlot()) {
            auto layout =
                tla::MakeLayout(tla::MakeShape(block.s2Extend, qkHeadDim_), tla::MakeStride(qkHeadDim_, tla::Int<1>{}));
            auto tile = tla::MakeTensor(ubMm2ResTensor[slot], layout, Catlass::Arch::PositionUB{});
            mm345.ComputeDqDkToUb(l1dSTensor[slot], dq, tile,
                                  Catlass::GemmCoord(block.s1Extend, qkHeadDim_, block.s2Extend), slot, firstOfBuf,
                                  atomicDq, firstOfBuf, colEnd);
            if (colEnd)
                headDkPending_[slot] = true;
        } else if constexpr (ColumnGroup) {
            auto layout =
                tla::MakeLayout(tla::MakeShape(block.s2Extend, qkHeadDim_), tla::MakeStride(qkHeadDim_, tla::Int<1>{}));
            auto tile = tla::MakeTensor(inlineDkUb_, layout, Catlass::Arch::PositionUB{});
            mm345.ComputeDqDkToUb(l1dSTensor[slot], dq, tile,
                                  Catlass::GemmCoord(block.s1Extend, qkHeadDim_, block.s2Extend), slot, firstOfBuf,
                                  atomicDq, firstOfBuf, colEnd);
        } else
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
            if (directDk) {
                auto dk = MakeGmTensor(dkGm_, block.kOffset, block.s2Extend, qkHeadDim_, kvHeadNum_ * qkHeadDim_);
                mm345.ComputeDqDk(l1dSTensor[slot], k, dq, dk,
                                  Catlass::GemmCoord(block.s1Extend, qkHeadDim_, block.s2Extend), slot, firstOfBuf,
                                  atomicDq, firstOfBuf, colEnd, false, scaleValue_);
            } else if (detPrivDkv_) {
                auto dk =
                    MakeGmTensor(dkPrivGm_, bufIdx * dkPrivSlotElems_, block.s2Extend, qkHeadDim_, qkHeadDimAlign_);
                const bool residentDk = detBufNum_ == 1U && qkHeadDim_ <= BlockMmaddQKV::BASE;
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
                const bool halfDk = KeepFirstDkSlice();
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
                mm345.ComputeDqDk(l1dSTensor[slot], k, dq, dk,
                                  Catlass::GemmCoord(block.s1Extend, qkHeadDim_, block.s2Extend), slot,
                                  /*waitResidentK=*/!residentDk || firstOfBuf,
                                  /*enAtomicDq=*/atomicDq,
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                                  /*initDk=*/!residentDk || firstOfBuf, /*flushDk=*/!residentDk || colEnd,
#else
                              /*initDk=*/(!residentDk && !halfDk) || firstOfBuf,
                              /*flushDk=*/(!residentDk && !halfDk) || colEnd,
#endif
                                  /*enAtomicDk=*/!residentDk && !firstOfBuf, 1.0f,
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                                  /*reuseKT=*/WideColumnResident() && !colEnd, /*keepDv=*/WideColumnResident());
#else
                              /*reuseKT=*/WideColumnResident() && !colEnd, /*keepDv=*/WideColumnResident(), false,
                              halfDk);
#endif
            } else {
                auto dk =
                    MakeGmTensor(dkWorkspaceGm_, block.kOffset, block.s2Extend, qkHeadDim_, kvHeadNum_ * qkHeadDim_);
                mm345.ComputeDqDk(l1dSTensor[slot], k, dq, dk,
                                  Catlass::GemmCoord(block.s1Extend, qkHeadDim_, block.s2Extend), slot,
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                                  /*waitResidentK=*/true, /*enAtomicDq=*/true,
                                  /*initDk=*/true, /*flushDk=*/true, /*enAtomicDk=*/true);
#else
                              /*waitResidentK=*/block.initDkv, /*enAtomicDq=*/block.atomicDq,
                              /*initDk=*/block.initDkv, /*flushDk=*/block.flushDkv,
                              /*enAtomicDk=*/block.atomicSharedKv);
#endif
            }

        if (detPrivDkv_ && colEnd) {
            if (!directDk) {
                AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C34_TO_V5_FLAG);
                AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C34_TO_V5_FLAG + V0_V1_FLAG_ID_OFFSET);
            }
            dkAnyOpen_ = false;
            dkBufOpen_[0] = false;
            dkBufOpen_[1] = false;
        }

        if (returnL1) {
            AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_C34_TO_V2_FLAG);
            AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_C34_TO_V2_FLAG + V0_V1_FLAG_ID_OFFSET);
        }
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
#ifdef FAG_DENSE_BSND_KERNEL
        if (false) {
#else
        if (tiling_->dkCastInUb != 0) {
#endif
            inlineDkMte3ToV_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_V>());
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPing);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(deltaMte2WaitVPing);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(deltaMte2WaitVPong);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(pVWaitMte3Ping);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(pVWaitMte3Pong);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Ping);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
        if constexpr (IS_DTM) {
            if (detBn2s2_) {
                // One-time arm; subsequent Set/Wait strictly alternate
                // across cast chunks and flush points.
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
            }
#ifdef FAG_DENSE_BSND_KERNEL
        } else if (false) {
#else
        } else if (earlyDkvCast_ || tiling_->wideDvDirect != 0) {
#endif
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
        }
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
    }

#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    CATLASS_DEVICE void CastHeadRows(uint32_t batch, uint32_t head, uint32_t row, uint32_t count, uint32_t subBlock)
    {
        const uint64_t first = static_cast<uint64_t>(batch) * 512 + row;
        const uint64_t offset = ((static_cast<uint64_t>(batch) * qHeadNum_ + head) * 512 + row) * HeadDim;
        CastRegionRows(first, head, count, subBlock, dqWorkspaceGm_, offset, HeadDim, HeadDim, ownedDqGm_, true);
    }
#endif
    // One chunk of a private dk/dv column: copy `rows` rows of `headDim`
    // floats into UB, optionally scale (dk), cast to the output dtype and
    // store into the strided output rows.  The MTE3_MTE2 token alternates
    // across chunks and flush points (armed once in SetVecEvents).
    CATLASS_DEVICE
    void CastRegionRows(uint64_t totalS2Start, uint32_t n2Idx, uint32_t s2Extend, uint32_t subBlockIdx,
                        AscendC::GlobalTensor<float>& src, uint64_t srcOffset, uint64_t srcRowStride, uint64_t headDim,
                        AscendC::GlobalTensor<DataType>& dst, bool applyScale)
    {
        if (s2Extend == 0U) {
            return;
        }
        const uint32_t firstHalf = (s2Extend + 1U) / 2U;
        const uint32_t rowBegin = subBlockIdx * firstHalf;
        const uint32_t rowLimit = (rowBegin + firstHalf < s2Extend) ? rowBegin + firstHalf : s2Extend;
        const uint32_t chunkRows = (headDim * sizeof(DataType)) % 32U == 0U ? castChunkRows_ : 1U;
        uint32_t row = rowBegin;
        while (row < rowLimit) {
            const uint32_t rows = (rowLimit - row < chunkRows) ? rowLimit - row : chunkRows;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
            AscendC::DataCopyExtParams inParams{static_cast<uint16_t>(rows),
                                                static_cast<uint32_t>(headDim * sizeof(float)),
                                                static_cast<int64_t>((srcRowStride - headDim) * sizeof(float)), 0, 0};
            AscendC::DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
            AscendC::DataCopyPad(castInUb_, src[srcOffset + static_cast<uint64_t>(row) * srcRowStride], inParams,
                                 padParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(castMte2ToV_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(castMte2ToV_);
            const uint32_t elems = rows * static_cast<uint32_t>(headDim);
            if (applyScale) {
                AscendC::Muls(castInUb_, castInUb_, scaleValue_, elems);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Cast(castOutUb_, castInUb_, AscendC::RoundMode::CAST_RINT, elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
            const uint64_t outOffset = (totalS2Start + row) * kvHeadNum_ * headDim + n2Idx * headDim;
            AscendC::DataCopyExtParams outParams{
                static_cast<uint16_t>(rows), static_cast<uint32_t>(headDim * sizeof(DataType)), 0,
                static_cast<int64_t>((kvHeadNum_ - 1U) * headDim * sizeof(DataType)), 0};
            AscendC::DataCopyPad(dst[outOffset], castOutUb_, outParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
            row += rows;
        }
    }

#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    __simd_vf__ inline static void CastColumnDk(__ubuf__ float* src, __ubuf__ DataType* dst, uint32_t elems,
                                                float scale)
    {
        using namespace AscendC::MicroAPI;
        constexpr static CastTrait even = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING,
                                           AscendC::RoundMode::CAST_RINT};
        constexpr static CastTrait odd = {RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING,
                                          AscendC::RoundMode::CAST_RINT};
        MaskReg mf = CreateMask<float, MaskPattern::ALL>();
        MaskReg mo = CreateMask<DataType, MaskPattern::ALL>();
        for (uint32_t i = 0; i < elems / 128; ++i) {
            RegTensor<float> a, b;
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(a, b, src + i * 128);
            Muls(a, a, scale, mf);
            Muls(b, b, scale, mf);
            RegTensor<DataType> lower, upper, packed;
            Cast<DataType, float, even>(lower, a, mo);
            Cast<DataType, float, odd>(upper, b, mo);
            Or(reinterpret_cast<RegTensor<uint16_t>&>(packed), reinterpret_cast<RegTensor<uint16_t>&>(lower),
               reinterpret_cast<RegTensor<uint16_t>&>(upper), mo);
            StoreAlign<DataType, StoreDist::DIST_NORM_B16>(dst + i * 128, packed, mo);
        }
    }
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
    CATLASS_DEVICE
    void ProcessInlineDk(FAGBlockInfo const& block, uint32_t subBlockIdx)
    {
        if (!block.flushDkv) {
            return;
        }
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_C34_TO_V5_FLAG);
        constexpr uint32_t chunkRows = 16;
        constexpr uint32_t cols = 128;
        // SPLIT_M rounds the tile height to an even number before splitting.
        const uint32_t half = (block.s2Extend + 1U) / 2U;
        const uint32_t rows = subBlockIdx == 0 ? half : block.s2Extend - half;
        const uint64_t headStride = kvHeadNum_ * cols;
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if constexpr ((ColumnGroup == 4 &&
                       (INPUT_LAYOUT == FAGTiling950::Layout::TND || INPUT_LAYOUT == FAGTiling950::Layout::BSND)) ||
                      (ColumnGroup == 1 && INPUT_LAYOUT == FAGTiling950::Layout::BSND && IS_ATTEN_MASK)) {
            // V2 published this slot's dS to L1. Its NZ buffer is large
            // enough for the entire narrowed dK half-tile in row-major order.
            const uint32_t slot = block.taskId & 1U;
            const event_t free = slot ? dSVWaitMte3Pong : dSVWaitMte3Ping;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(free);
            if (rows) {
                CastColumnDk(reinterpret_cast<__ubuf__ float*>(inlineDkUb_.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ DataType*>(ubDSTensor[slot].GetPhyAddr()), rows * cols,
                             scaleValue_);
            }
            AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_V5_TO_C34_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
            if (rows) {
                const uint64_t row = block.totalS2Start + subBlockIdx * half;
                AscendC::DataCopyExtParams copy{static_cast<uint16_t>(rows), cols * sizeof(DataType), 0,
                                                static_cast<int64_t>((headStride - cols) * sizeof(DataType)), 0};
                AscendC::DataCopyPad(dkGm_[row * headStride + block.n2Idx * cols], ubDSTensor[slot], copy);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(free);
            return;
        }
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
        for (uint32_t offset = 0; offset < rows; offset += chunkRows) {
            if (offset != 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(inlineDkMte3ToV_);
            }
            const uint32_t count = rows - offset < chunkRows ? rows - offset : chunkRows;
            auto src = inlineDkUb_[offset * cols];
            const uint32_t elements = count * cols;
            AscendC::Muls(src, src, scaleValue_, elements);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(inlineDkOutUb_, src, AscendC::RoundMode::CAST_RINT, elements);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
            const uint64_t row = block.totalS2Start + subBlockIdx * half + offset;
            AscendC::DataCopyExtParams copy{static_cast<uint16_t>(count), cols * sizeof(DataType), 0,
                                            static_cast<int64_t>((headStride - cols) * sizeof(DataType)), 0};
            AscendC::DataCopyPad(dkGm_[row * headStride + block.n2Idx * cols], inlineDkOutUb_, copy);
            if (offset + chunkRows < rows) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(inlineDkMte3ToV_);
            }
        }
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V5_TO_C34_FLAG);
    }

    // Non-det early dk/dv cast: after a column flush into the per-core private
    // tile, convert to bf16 outputs and release the private buffer.  FagPost
    // then skips the full-tensor trailing cast (critical for short-Q / large-KV).
    CATLASS_DEVICE
    void ProcessEarlyDkvCast(FAGBlockInfo const& block, uint32_t subBlockIdx)
    {
        if (!earlyDkvCast_ || !block.flushDkv || castChunkRows_ == 0U) {
            return;
        }
        const uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_C34_TO_V5_FLAG);
        CastRegionRows(block.totalS2Start, block.n2Idx, block.s2Extend, subBlockIdx, dkPrivGm_,
                       static_cast<uint64_t>(coreIdx) * dkPrivSlotElems_, qkHeadDimAlign_, qkHeadDim_, dkGm_, true);
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V5_TO_C34_FLAG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_C5_TO_V6_FLAG);
        CastRegionRows(block.totalS2Start, block.n2Idx, block.s2Extend, subBlockIdx, dvPrivGm_,
                       static_cast<uint64_t>(coreIdx) * dvPrivSlotElems_, vHeadDimAlign_, vHeadDim_, dvGm_, false);
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_C5_FLAG);
    }

    // BN2S2 dk/dv column conversion.  Called after V1/V2 of the pending task
    // on both AIVs: track the fold buffers seen for this column and, at the
    // column end, wait for the cube-side publish, convert each used private
    // buffer and release it for the next column.
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    CATLASS_DEVICE void StoreHeadDk(FAGBlockInfo const& block, uint32_t subBlockIdx)
    {
        const uint32_t slot = block.taskId % TASK_PINGPONG;
        const event_t free = slot ? dSVWaitMte3Pong : dSVWaitMte3Ping;
        // The dS DMA completed before C34 consumed it. Reuse its UB panel for
        // the narrowed dK, then return the FP32 slot immediately after the VF.
        // The same column publishes the FP32 dQ workspace. CastRegionRows
        // reads it on MTE2, so gate both that pipe and this dK vector load.
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_C34_TO_V5_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(castMte2ToV_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(castMte2ToV_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(free);
        const uint32_t half = (block.s2Extend + 1U) / 2U;
        const uint32_t rows = subBlockIdx ? block.s2Extend - half : half;
        if (rows) {
            CastColumnDk(reinterpret_cast<__ubuf__ float*>(ubMm2ResTensor[slot].GetPhyAddr()),
                         reinterpret_cast<__ubuf__ DataType*>(ubDSTensor[slot].GetPhyAddr()), rows * 128U, scaleValue_);
        }
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_V2_TO_FIX_UB_FREE[slot]);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
        if (rows) {
            const uint64_t stride = static_cast<uint64_t>(kvHeadNum_) * 128;
            const uint64_t offset = (block.totalS2Start + half * subBlockIdx) * stride + block.n2Idx * 128U;
            AscendC::DataCopyExtParams copy{static_cast<uint16_t>(rows), 128U * sizeof(DataType), 0,
                                            static_cast<int64_t>((stride - 128) * sizeof(DataType)), 0};
            AscendC::DataCopyPad(dkGm_[offset], ubDSTensor[slot], copy);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(free);
    }
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
    CATLASS_DEVICE
    void ProcessDkvCastStage(FAGBlockInfo const& block, uint32_t subBlockIdx, bool colEnd)
    {
        if (!detPrivDkv_ || earlyDkvCast_) {
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
            return;
        }
        if constexpr (ColumnGroup) {
            if (colEnd)
                ProcessInlineDk(block, subBlockIdx);
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
            return;
        }
        const uint32_t parity = block.detParity & 1U;
        dkHasData_[parity] = true;
        dvHasData_[parity] = true;
        if (!colEnd) {
            return;
        }

#ifndef FAG_COLUMN_SCHEDULE_KERNEL
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_C34_TO_V5_FLAG);
        for (uint32_t p = 0; p < detBufNum_; ++p) {
            if (!dkHasData_[p]) {
                continue;
#else
        if (UseHeadDkSlot()) {
            StoreHeadDk(block, subBlockIdx);
        } else {
            AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_C34_TO_V5_FLAG);
            for (uint32_t p = 0; p < detBufNum_; ++p) {
                if (!dkHasData_[p]) {
                    continue;
                }
                dkHasData_[p] = false;
                if (block.detFoldValid[p] == 0U) {
                    continue;
                }
                CastRegionRows(block.detFoldS2Start[p], block.detFoldN2[p], block.detFoldS2Extend[p], subBlockIdx,
                               dkPrivGm_, (static_cast<uint64_t>(coreIdxBn2s2_) * detBufNum_ + p) * dkPrivSlotElems_,
                               qkHeadDimAlign_, qkHeadDim_, dkGm_, true);
#endif
            }
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
            dkHasData_[p] = false;
            if (block.detFoldValid[p] == 0U) {
                continue;
#else
            AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V5_TO_C34_FLAG);
        }
        if constexpr (HeadDim != 0) {
            // Once causal column c is published, no later column can update row c.
            // Dense heads publish the complete dQ only after their last column.
            if (block.issueRound < tailStart_ && castChunkRows_ && (IS_ATTEN_MASK || block.s2BlockIdx == 3)) {
                const uint32_t row = IS_ATTEN_MASK ? block.s2Start : 0;
                const uint32_t rows = IS_ATTEN_MASK ? 128U : 512U;
                CastHeadRows(block.batchIdx, block.n2Idx, row, rows, subBlockIdx);
#endif
            }
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
            CastRegionRows(block.detFoldS2Start[p], block.detFoldN2[p], block.detFoldS2Extend[p], subBlockIdx,
                           dkPrivGm_, (static_cast<uint64_t>(coreIdxBn2s2_) * detBufNum_ + p) * dkPrivSlotElems_,
                           qkHeadDimAlign_, qkHeadDim_, dkGm_, true);
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
        }
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V5_TO_C34_FLAG);
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */

        if (tiling_->wideDvDirect) {
            return;
        }
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_C5_TO_V6_FLAG);
        for (uint32_t p = 0; p < detBufNum_; ++p) {
            if (!dvHasData_[p]) {
                continue;
            }
            dvHasData_[p] = false;
            if (block.detFoldValid[p] == 0U) {
                continue;
            }
            CastRegionRows(block.detFoldS2Start[p], block.detFoldN2[p], block.detFoldS2Extend[p], subBlockIdx,
                           dvPrivGm_, (static_cast<uint64_t>(coreIdxBn2s2_) * detBufNum_ + p) * dvPrivSlotElems_,
                           vHeadDimAlign_, vHeadDim_, dvGm_, false);
        }
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_C5_FLAG);
    }

#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    // Dense packed D128 stages each 64-row half tile in two loads so both
    // out and dout fit in the UB space remaining after pipeline allocation.
    static constexpr bool shortDeltaLoad = INPUT_LAYOUT == FAGTiling950::Layout::TND && !IS_ATTEN_MASK;
    static constexpr uint32_t ownedDeltaLoadRows = HeadDim == 128 ? (shortDeltaLoad ? 32 : 64) : 16;

    CATLASS_DEVICE bool UseOwnedDelta() const
    {
        if constexpr (HeadDim == 128) {
            const uint32_t begin = FagUbLayout::PipelineBytes(qBlockSize_, SINGLE_VEC, false);
            return !tiling_->dkCastInUb &&
                   begin + 2 * ownedDeltaLoadRows * HeadDim * sizeof(DataType) <= tiling_->ubSize;
        }
        return partialDelta_ || (HeadDim != 0 && !earlyDkvCast_ && castChunkRows_ >= 16 && !tiling_->dkCastInUb);
    }

    CATLASS_DEVICE void PrepareOwnedDelta(FAGBlockInfo const& block, uint32_t subBlockIdx)
    {
        const uint32_t head = block.batchIdx * kvHeadNum_ + block.n2Idx;
        if (ownedDeltaHead_ != head) {
            ownedDeltaHead_ = head;
            ownedDeltaRows_ = 0;
        }
        const uint32_t bit = 1U << block.s1BlockIdx;
        if (ownedDeltaRows_ & bit)
            return;
        // Unpacked scalar slots provide 512 floats per AIV. Four 64-float
        // rows fit in slot zero without overlapping other pipeline buffers.
        auto delta = deltaUbTensor[0][block.s1BlockIdx * 64];
        auto scratch = castInUb_;
        if constexpr (HeadDim == 128 || HeadDim == 0) {
            // The reuse event orders this scratch space after the previous gradient cast.
            const uint32_t begin = FagUbLayout::PipelineBytes(qBlockSize_, SINGLE_VEC, false);
            scratch = resource.ubBuf.template GetBufferByByte<float>(begin);
        }
        // TND strides use a token offset into the entire packed tensor.
        constexpr bool packed = INPUT_LAYOUT == FAGTiling950::Layout::TND;
        const uint64_t token = packed ? block.totalS1Start : block.s1Start;
        const uint32_t firstRows = block.firstHalfRealS1;
        const uint32_t rows = subBlockIdx ? block.s1Extend - firstRows : firstRows;
        epilogueSoftmaxGradFront_.template FillOwnedRows<HeadDim ? HeadDim : 128, HeadDim ? ownedDeltaLoadRows : 32>(
            packed ? 0 : block.batchIdx, block.n2Idx, token + subBlockIdx * firstRows, rows, scratch, delta,
            castMte3ToMte2_, castMte2ToV_, deltaMte2WaitVPing, castVToMte3_);
        ownedDeltaRows_ |= bit;
    }
    CATLASS_DEVICE
    void PrefetchRowScalars(FAGBlockInfo const& block, uint32_t subBlockIdx)
    {
        const uint32_t rows = subBlockIdx ? block.s1Extend - block.firstHalfRealS1 : block.firstHalfRealS1;
        if (rows == 0)
            return;
        const uint32_t slot = block.taskId % TASK_PINGPONG;
        const uint64_t head = static_cast<uint64_t>(block.n2Idx) * groupNum_ + block.groupIdx;
        const uint64_t row = subBlockIdx * block.firstHalfRealS1;
        const uint64_t offset = INPUT_LAYOUT == FAGTiling950::Layout::TND
                                    ? head * tiling_->totalQ + block.totalS1Start + row
                                    : (block.batchIdx * qHeadNum_ + head) * qSeqlen_ + block.s1Start + row;
        AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot ? lseMte2WaitVPong : lseMte2WaitVPing);
        AscendC::DataCopyPad(lseUbTensor[slot], softmaxLseGm_[offset], copy, pad);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot ? deltaMte2WaitVPong : deltaMte2WaitVPing);
        epilogueSubMul_.PrefetchPacked(deltaUbTensor[slot], offset, rows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot ? vWaitMte2Pong : vWaitMte2Ping);
    }

#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
    CATLASS_DEVICE
    void ProcessV1Stage(FAGBlockInfo const& block, uint32_t subBlockIdx)
    {
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
        if constexpr (HeadDim != 0 || (INPUT_LAYOUT == FAGTiling950::Layout::TND && IS_ATTEN_MASK && !ColumnGroup &&
                                       !SINGLE_VEC && !IS_SOFTCAP)) {
            if (UseOwnedDelta())
                PrepareOwnedDelta(block, subBlockIdx);
        }
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
        const uint32_t flagSlot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_C1_TO_V1_FLAG[flagSlot]);

        // Before overwriting P in L1, C5 must return that ping-pong slot.
        // Depth-2: same slot was last used by taskId-2, so wait only from
        // taskId >= 2. shortBiDir/shortQ skip this (returnL1=false).
        if (cvDepth2_) {
            if (block.taskId >= TASK_PINGPONG) {
                AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_C5_TO_V1_FLAG);
            }
        } else if (block.taskId != 0 && !shortBiDir_ && !shortQ_) {
            AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_C5_TO_V1_FLAG);
        }

        auto attenMaskLayout = tla::MakeLayout<uint8_t, Catlass::layout::RowMajor>(256, 256);
        auto attenMaskGmTensor = tla::MakeTensor(attenMaskGm_, attenMaskLayout, Catlass::Arch::PositionGM{});

        uint64_t lseRows = 0;
        uint64_t lseColumns = 0;
        uint64_t lseRowOffset = 0;
        uint64_t lseColOffset = 0;
        const uint64_t n1Idx = static_cast<uint64_t>(block.n2Idx) * groupNum_ + block.groupIdx;
        const uint64_t subBlockS1Offset = subBlockIdx * block.firstHalfRealS1;
        const uint64_t subBlockRealS1 = subBlockIdx ? block.s1Extend - block.firstHalfRealS1 : block.firstHalfRealS1;
        if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND) {
            // TND:  [N1, totalS1]
            lseRows = qHeadNum_;
#ifdef FAG_DENSE_BSND_KERNEL
            lseColumns = denseTotalQ_;
#else
            lseColumns = tiling_->totalQ;
#endif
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
        auto softmaxLseGmTensor = tla::MakeTensor(
            softmaxLseGm_, softmaxLseLayout, tla::MakeCoord(lseRowOffset, lseColOffset), Catlass::Arch::PositionGM{});

        event_t mte2ToVEvent = flagSlot ? vWaitMte2Pong : vWaitMte2Ping;
        event_t vToMte2Event = flagSlot ? lseMte2WaitVPong : lseMte2WaitVPing;
        event_t vToMte3Event = flagSlot ? mte3WaitVPong : mte3WaitVPing;
        event_t mte3ToVEvent = flagSlot ? pVWaitMte3Pong : pVWaitMte3Ping;
        if (subBlockRealS1 != 0U) {
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event);
#else
            if constexpr (PREFETCH_COLUMN_ROWS) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(mte2ToVEvent);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event);
            }
#endif
            epilogueScaledMaskSoftmax_(block, attenMaskGmTensor, softmaxLseGmTensor, attenMaskUbTensor[flagSlot],
                                       lseUbTensor[flagSlot], ubMm1ResTensor[flagSlot], ubPTensor[flagSlot],
                                       l1PTensor[flagSlot], mte2ToVEvent, vToMte2Event, vToMte3Event, mte3ToVEvent,
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                                       softcapInputScale_, softcapValue_, subBlockRealS1, subBlockIdx);
#else
                                       softcapInputScale_, softcapValue_, subBlockRealS1, subBlockIdx,
                                       PREFETCH_COLUMN_ROWS, fag_det::IsWideDetTnd(detKind_));
#endif
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event);
        }

        // Notify C5 only after this vector sub-block has finished writing P.
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V1_TO_C5_FLAG);
    }

    CATLASS_DEVICE
    void ProcessV2Stage(FAGBlockInfo const& block, uint32_t subBlockIdx, bool releaseC12Ub = false)
    {
        const uint32_t flagSlot = static_cast<uint32_t>(block.taskId % TASK_PINGPONG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_C2_TO_V2_FLAG[flagSlot]);

        // Before overwriting dS in L1, C34 must return that ping-pong slot.
        if (cvDepth2_) {
            if (block.taskId >= TASK_PINGPONG) {
                AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_C34_TO_V2_FLAG);
            }
        } else if (block.taskId != 0 && !shortBiDir_ && !shortQ_) {
            AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_C34_TO_V2_FLAG);
        }
        const uint32_t bufferId = flagSlot;
        event_t mte2ToVEvent = flagSlot ? vWaitMte2Pong : vWaitMte2Ping;
        event_t vToMte2Event = flagSlot ? deltaMte2WaitVPong : deltaMte2WaitVPing;
        event_t vToMte3Event = flagSlot ? mte3WaitVPong : mte3WaitVPing;
        event_t mte3ToVEvent = flagSlot ? dSVWaitMte3Pong : dSVWaitMte3Ping;

        const uint32_t subBlockRealS1 = subBlockIdx ? block.s1Extend - block.firstHalfRealS1 : block.firstHalfRealS1;
        if (subBlockRealS1 != 0U) {
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event);
#else  /* FAG_COLUMN_SCHEDULE_KERNEL */
            if constexpr (!(PREFETCH_COLUMN_ROWS))
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event);
            auto delta = deltaUbTensor[bufferId];
            bool ready = PREFETCH_COLUMN_ROWS;
            if constexpr (HeadDim != 0 || (INPUT_LAYOUT == FAGTiling950::Layout::TND && IS_ATTEN_MASK && !ColumnGroup &&
                                           !SINGLE_VEC && !IS_SOFTCAP)) {
                if (UseOwnedDelta()) {
                    delta = deltaUbTensor[0][block.s1BlockIdx * 64];
                    ready = true;
                }
            }
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
            epilogueSubMul_(block, ubMm2ResTensor[bufferId], ubPTensor[bufferId], ubMm1ResTensor[bufferId],
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                            ubDSTensor[bufferId], deltaUbTensor[bufferId], l1dSTensor[bufferId], mte2ToVEvent,
                            vToMte3Event, mte3ToVEvent, subBlockIdx);
#else  /* FAG_COLUMN_SCHEDULE_KERNEL */
                            ubDSTensor[bufferId], delta, l1dSTensor[bufferId], mte2ToVEvent, vToMte3Event, mte3ToVEvent,
                            subBlockIdx, ready);
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event);
        }

        if (releaseC12Ub) {
            AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_V2_TO_FIX_UB_FREE[flagSlot]);
        }

        // Notify C3/C4 only after this vector sub-block has finished writing dS.
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V2_TO_C34_FLAG);
    }

    CATLASS_DEVICE
    void ProcessVecDTMStage(uint32_t issueRound)
    {
        epilogueDetAdd_(AscendC::GetBlockIdx(), issueRound, totalBlockNum_);
    }
#endif

  private:
    Catlass::Arch::Resource<Catlass::Arch::Ascend950> resource;
#ifdef __DAV_VEC__
    Catlass::Epilogue::Block::FagPre<Catlass::Arch::Ascend950, TilingData, PlannedKernel> epiloguePre_;
    Catlass::Epilogue::Block::FagSoftmaxGradFront<DataType, Catlass::Arch::Ascend950, TilingData>
        epilogueSoftmaxGradFront_;
    EpilogueScaledMaskSoftmax epilogueScaledMaskSoftmax_;
    EpilogueSubMul epilogueSubMul_;
    Catlass::Epilogue::Block::FagDeterministicAdd<DataType, Catlass::Arch::Ascend950, TilingData> epilogueDetAdd_;
    Catlass::Epilogue::Block::FagPost<DataType, Catlass::Arch::Ascend950, TilingData> epiloguePost_;
#endif

    const __gm__ TilingData* tiling_ = nullptr;

    AscendC::GlobalTensor<DataType> doutGm_;
    AscendC::GlobalTensor<DataType> qGm_;
    AscendC::GlobalTensor<DataType> kGm_;
    AscendC::GlobalTensor<DataType> vGm_;
    AscendC::GlobalTensor<uint8_t> attenMaskGm_;
    AscendC::GlobalTensor<float> softmaxLseGm_;
    AscendC::GlobalTensor<int32_t> cuSeqQGm_;
    AscendC::GlobalTensor<int32_t> cuSeqKvGm_;
    AscendC::GlobalTensor<int32_t> seqUsedQGm_;
    AscendC::GlobalTensor<int32_t> seqUsedKvGm_;
#ifdef FAG_DENSE_BSND_KERNEL
    static constexpr bool hasSeqUsedQ_ = false;
    static constexpr bool hasSeqUsedKv_ = false;
    bool denseSplit_ = false;
    bool denseNoClear_ = false;
    uint64_t denseTotalQ_ = 0;
#else
    bool hasSeqUsedQ_ = false;
    bool hasSeqUsedKv_ = false;
#endif
    __gm__ int32_t* cuSeqQPtr_ = nullptr;
    __gm__ int32_t* cuSeqKvPtr_ = nullptr;
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    AscendC::GlobalTensor<DataType> ownedDqGm_;
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
    AscendC::GlobalTensor<float> dqWorkspaceGm_;
    AscendC::GlobalTensor<float> dkWorkspaceGm_;
    AscendC::GlobalTensor<float> dvWorkspaceGm_;

    AscendC::GlobalTensor<float> dqDetWorkspaceGm_;
    AscendC::GlobalTensor<float> dkDetWorkspaceGm_;
    AscendC::GlobalTensor<float> dvDetWorkspaceGm_;
    AscendC::GlobalTensor<float> dkPrivGm_;
    AscendC::GlobalTensor<float> dvPrivGm_;
#ifdef FAG_WIDE_DET_TND_KERNEL
    AscendC::GlobalTensor<float> wideDeltaGm_;
    AscendC::GlobalTensor<DataType> dk0PrivBf16Gm_;
    AscendC::GlobalTensor<DataType> dvPrivBf16Gm_;
#endif
    AscendC::GlobalTensor<DataType> dkGm_;
    AscendC::GlobalTensor<DataType> dvGm_;

    // Det slot geometry (fp32 elements) and uniform round count (IS_DTM).
    uint64_t qkHeadDimAlign_ = 0;
    uint64_t vHeadDimAlign_ = 0;
    uint64_t dqDetSlotElems_ = 0;
    uint64_t dkDetSlotElems_ = 0;
    uint64_t dvDetSlotElems_ = 0;
    uint64_t totalBlockNum_ = 0;
    uint32_t totalRounds_ = 0;

    // BN2S2 deterministic schedule (detSchedule == BN2S2).
    bool detBn2s2_ = false;
    fag_det::Shape detShape_{};
    uint32_t detKind_ = 0;
    uint32_t detColumnRounds_ = 0;
    uint32_t detBufNum_ = 1;
    bool detPrivDkv_ = false;
#ifdef FAG_DENSE_BSND_KERNEL
    static constexpr bool earlyDkvCast_ = false;
    static constexpr bool dkUbPending_ = false;
#else
    bool earlyDkvCast_ = false;
    bool dkUbPending_ = false;
#endif
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    bool partialDelta_ = false;
    uint32_t ownedDeltaHead_ = ~0U;
    uint32_t ownedDeltaRows_ = 0;
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
    event_t inlineDkMte3ToV_{static_cast<event_t>(0)};
    AscendC::LocalTensor<float> inlineDkUb_;
    AscendC::LocalTensor<DataType> inlineDkOutUb_;
    // RunTasks D<=128: C5/C34 of t-2 overlaps C1/C2 of t (fusion ProcessPreloadTwoTimes).
#ifdef FAG_DENSE_BSND_KERNEL
    static constexpr bool cvDepth2_ = DenseDim == 128;
    static constexpr bool shortBiDir_ = false;
    static constexpr bool shortBiDirUniform_ = false;
    static constexpr bool shortQ_ = false;
    static constexpr bool shortQUniformS1_ = false;
#else
    bool cvDepth2_ = false;
    bool shortBiDir_ = false;
    bool shortBiDirUniform_ = false;
    bool shortQ_ = false;
    bool shortQUniformS1_ = false;
#endif
    uint64_t dkPrivSlotElems_ = 0;
    uint64_t dvPrivSlotElems_ = 0;
#ifdef FAG_COLUMN_SCHEDULE_KERNEL
    uint64_t laneTokenStart_ = 0;
    uint32_t laneLength_ = 0, laneRow_ = 0, laneGroup_ = 0;
    uint32_t laneCursor_ = 0, laneEndRound_ = 0, laneColumn_ = 0, laneTiles_ = 0, laneStart_ = 0, laneFirstRows_ = 0;
    uint32_t tailStart_ = ~0U, tailHead_ = 0;
    uint32_t ownedHead_ = 0, ownedRow_ = 0, ownedCol_ = 0;
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
    uint32_t coreIdxBn2s2_ = 0;
    uint32_t castChunkRows_ = 0;
    // Cube-side per-column private buffer state (open buffers + reuse gate).
    bool dkAnyOpen_ = false;
    bool dvAnyOpen_ = false;
    bool dkColumnStarted_ = false;
    bool dvColumnStarted_ = false;
    bool dkBufOpen_[2] = {false, false};
    bool dvBufOpen_[2] = {false, false};
    // Vector-side fold buffer tracking for the current column.
    bool dkHasData_[2] = {false, false};
    bool dvHasData_[2] = {false, false};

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
    // BN2S2 dk/dv cast tokens (AIV).
    event_t castMte3ToMte2_{static_cast<event_t>(0)};
    event_t castMte2ToV_{static_cast<event_t>(0)};
    event_t castVToMte3_{static_cast<event_t>(0)};
    AscendC::LocalTensor<float> castInUb_;
    AscendC::LocalTensor<DataType> castOutUb_;
#ifdef FAG_WIDE_DET_TND_KERNEL
    event_t castMte2ToMte3_{static_cast<event_t>(0)};
    AscendC::LocalTensor<float> wideDeltaUb_;
    AscendC::LocalTensor<float> wideDk1RecvUb_;
    AscendC::LocalTensor<float> wideDk1AccumUb_;
    AscendC::LocalTensor<float> wideColdDeltaUb_;
#endif

    uint32_t batchNum_ = 0;
    uint32_t qSeqlen_ = 0;
    uint32_t kvSeqlen_ = 0;
    FagInputStrides inputStrides_;
    uint64_t qHeadNum_ = 0;
    uint64_t kvHeadNum_ = 0;
    uint32_t groupNum_ = 0;
#ifdef FAG_DENSE_BSND_KERNEL
    static constexpr uint64_t qkHeadDim_ = DenseDim;
    static constexpr uint64_t vHeadDim_ = DenseDim;
    static constexpr uint32_t qBlockSize_ = 128;
#else
    uint64_t qkHeadDim_ = 0;
    uint64_t vHeadDim_ = 0;
    uint32_t qBlockSize_ = 0;
#endif
    uint32_t kvBlockSize_ = 0;
    uint32_t coreNum_ = 0;
    uint32_t continuousBlockNum_ = 0;
    uint32_t dtmVecCoreNum_ = 0; // IS_DTM: dqVecNum + dkVecNum + dvVecNum
    uint64_t waveSize_ = 0;
    float scaleValue_ = 1.0f;
    float softcapValue_ = 0.0f;
    float softcapInputScale_ = 1.0f;

    uint32_t decoderBatchIdx_ = 0;
    uint64_t decoderBatchBlockBegin_ = 0;
    uint64_t decoderBatchBlockNum_ = 0;
    uint64_t decoderQBatchStart_ = 0;
    uint64_t decoderKvBatchStart_ = 0;
    uint32_t decoderS1Length_ = 0;
    uint32_t decoderS2Length_ = 0;
    uint32_t decoderS1BlockNum_ = 0;
    uint32_t decoderS2BlockNum_ = 0;
    uint64_t decoderValidS1PerN2_ = 0;

    uint32_t decoderN2Idx_ = 0;
    uint32_t decoderS2BlockIdx_ = 0;
    uint64_t decoderS2BlockBegin_ = 0;
    uint32_t decoderS1BlockIdx_ = 0;
    uint64_t decoderS1BlockBegin_ = 0;
    uint64_t decoderValidS2PerN2_ = 0;

    FAGBlockInfo previousBlock_{};
};

template <typename DataType, FAGTiling950::Layout INPUT_LAYOUT, bool IS_CAUSAL, bool IS_DETERMINISTIC, bool IS_SOFTCAP,
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
#ifdef FAG_DENSE_BSND_KERNEL
          bool SINGLE_VEC = false, bool PlannedKernel = false, bool HeadOwned = false, unsigned DenseDim = 0>
#else
          bool SINGLE_VEC = false, bool PlannedKernel = false, bool HeadOwned = false>
#endif
#else
          bool SINGLE_VEC, bool PlannedKernel, bool ColumnSchedule, unsigned HeadDim = 0, unsigned ColumnGroup = 0,
          bool WideDenseSwizzle = false, unsigned PairGroups = 0>
#endif
// SyncAll<false> requires batch-mode scheduling to avoid multi-stream deadlocks.
__schedmode__(1) CATLASS_GLOBAL
    void FlashAttentionV3Bwd950(GM_ADDR dout, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out, GM_ADDR mask,
                                GM_ADDR softmax_lse, GM_ADDR cu_seqlens_q, GM_ADDR cu_seqlens_k, GM_ADDR seqUsedQ,
                                GM_ADDR seqUsedKv, GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR workspace,
                                GM_ADDR tiling)
{
    if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND && !IS_CAUSAL && !IS_DETERMINISTIC && !IS_SOFTCAP &&
                  !SINGLE_VEC && !PlannedKernel) {
        if (reinterpret_cast<const __gm__ FAGTiling950::FAGTilingData*>(tiling)->usedCoreNum == 0) {
            return;
        }
    }
    using ArchTag = Catlass::Arch::Ascend950;
    using L1TileShape = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<256>>;
    using L0TileShape = tla::Shape<tla::Int<128>, tla::Int<128>, tla::Int<128>>;

    // Unit flag on both SDP and dQKV: SLOT_DQ aliases SLOT_SDP_0, so both
    // paths must use the same L0C protocol (fusion ENABLE_UNITFLAG).
    using DispatchPolicySdP = Catlass::Gemm::MmadAscend950FagSdP<2, 2, true>;
    // shortQ/shortBiDir SINGLE_VEC: NO_SPLIT → AIV0; else SPLIT_M dual-AIV.
    constexpr auto kCopyMode =
        SINGLE_VEC ? Catlass::Gemm::Tile::CopyL0CToUBMode::NO_SPLIT : Catlass::Gemm::Tile::CopyL0CToUBMode::SPLIT_M;
    using TileCopySdP = Catlass::Gemm::Tile::PackedTileCopyTlaToUB<ArchTag, DataType, Catlass::layout::RowMajor,
                                                                   DataType, Catlass::layout::ColumnMajor, float,
                                                                   Catlass::layout::RowMajor, void, kCopyMode>;
    using BlockMmadSdP = Catlass::Gemm::Block::BlockMmadTla<DispatchPolicySdP, L1TileShape, L0TileShape, DataType,
                                                            DataType, float, void, TileCopySdP>;

    using DispatchPolicydQKV = Catlass::Gemm::MmadAscend950FagdQKV<2, 2, true>;
    using TileCopydQKV =
        Catlass::Gemm::Tile::PackedTileCopyTla<ArchTag, DataType, Catlass::layout::RowMajor, DataType,
                                               Catlass::layout::RowMajor, float, Catlass::layout::RowMajor>;
    using BlockMmaddQKV = Catlass::Gemm::Block::BlockMmadTla<DispatchPolicydQKV, L1TileShape, L0TileShape, DataType,
                                                             DataType, float, void, TileCopydQKV>;

    using DispatchPolicyScaledMaskSoftmax =
        Catlass::Epilogue::EpilogueAscend950FAGScaledMaskSoftmax<INPUT_LAYOUT, IS_CAUSAL, IS_SOFTCAP>;
    using EpilogueScaledMaskSoftmax = Catlass::Epilogue::Block::BlockEpilogue<DispatchPolicyScaledMaskSoftmax, DataType,
                                                                              float, FAGTiling950::FAGTilingData>;
    using DispatchPolicySubMul = Catlass::Epilogue::EpilogueAscend950FAGSubMul<INPUT_LAYOUT, IS_SOFTCAP>;
    using EpilogueSubMul = Catlass::Epilogue::Block::BlockEpilogue<DispatchPolicySubMul, DataType, DataType, float,
                                                                   FAGTiling950::FAGTilingData>;
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
    static_assert(!HeadOwned || (IS_DETERMINISTIC && INPUT_LAYOUT == FAGTiling950::Layout::TND && !IS_SOFTCAP &&
                                 !(PlannedKernel && SINGLE_VEC)));
#endif
    using FAGKernel950 =
        FlashAttentionScoreGrad950<DataType, BlockMmadSdP, BlockMmaddQKV, EpilogueScaledMaskSoftmax, EpilogueSubMul,
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
                                   INPUT_LAYOUT, IS_CAUSAL, IS_DETERMINISTIC && !HeadOwned, IS_SOFTCAP, SINGLE_VEC,
#ifdef FAG_DENSE_BSND_KERNEL
                                   PlannedKernel, DenseDim>;
#else
                                   PlannedKernel>;
#endif
#else
                                   INPUT_LAYOUT, IS_CAUSAL, IS_DETERMINISTIC, IS_SOFTCAP, SINGLE_VEC, PlannedKernel,
                                   HeadDim, ColumnGroup, WideDenseSwizzle, PairGroups>;
#endif
    FAGKernelParams params{dout,         q,        k,         v,  out, mask, softmax_lse, cu_seqlens_q,
                           cu_seqlens_k, seqUsedQ, seqUsedKv, dq, dk,  dv,   workspace,   tiling};
    FAGKernel950 fag;
    fag(params);
}

#endif // FAG_KERNEL_950_CPP_H
