// Copyright (c) 2026, Minghua Shen.
//
// Dedicated high-throughput D=256 uniform packed BF16/FP16 TND deterministic backward loops:
//   - RunTasksWideBand:       contiguous-column two-sided SWA (L >= 0, R >= 0, WL + WR <= 6) for
//                             any sequence length S >= 256 (aligned or non-128-aligned) with
//                             8-tile L2-hot dQ ring, inline 2KB UB delta ring (post-V2 prefetched),
//                             full double-buffered UB pipeline, contiguous L2-staged dV & dK_0
//                             (AIV-copied to strided TND HBM), L2-resident dK_1 + 16-row
//                             CastColumnDk, zero-reload colEnd l1KT & V^T prefetch, and spread
//                             dQ cast.
//   - RunTasksWidePairCausal: generalized paired / self-folded causal for any S >= 256 (aligned or
//                             non-128-aligned) and any B*H >= 1 (even or odd head count):
//       * Double-buffered pair dQ (detBufNum == 2, waves == 1): 0 inter-pair SyncAll, direct
//         BF16/FP16 dV & dK_0, V1-V2 direct L0C->UB FP32 dK_1 accumulation, spread dQ cast,
//         inline nextPairDelta.
//       * Single-buffered pair dQ (detBufNum == 1, general m, waves, and odd B*H): L2-resident
//         pair dQ, direct BF16/FP16 dV & dK_0, V1-V2 direct L0C->UB FP32 dK_1 accumulation,
//         optional overlapped Head-0 wave dQ cast and inline nextPairDelta, and self-folded
//         split-buffer reduction for the trailing odd head.

#ifdef FAG_WIDE_DET_TND_KERNEL

struct WideDk1Item {
    uint64_t totalS2Start = 0;
    uint32_t n2Idx = 0;
    uint32_t dkBuf = 0;
    uint32_t s2Extend = 128U;
    bool initDkv = false;
    bool flushDkv = false;
    bool castDq = false;
    uint64_t dqTotalStart = 0;
    uint64_t dqSrcOffset = 0;
    uint32_t dqExtend = 128U;
    uint32_t castBoundaryCount = 0;
    uint32_t boundaryBaseRow = 0;
    uint64_t boundaryBaseToken = 0;
    uint64_t boundaryBaseSlot = 0;
    uint32_t tailRingCount = 0;
    uint32_t tailRingBaseRow = 0;
    uint32_t tailRingHead = 0;
    uint64_t tailRingBatchTok = 0;
};

struct WideDqSpreadItem {
    uint64_t dqTotalStart = 0;
    uint64_t dqSrcOffset = 0;
    uint32_t dqExtend = 128U;
    uint32_t n2Idx = 0;
    uint32_t halfStep = 2U;    // 0, 1 pending (32 rows each); 2 = done
    uint32_t dkvCopyStep = 3U; // 0=dK0, 1=dV_hi, 2=dV_lo+signal V5->C34; 3=done
    uint64_t dkvTotalS2Start = 0;
    uint32_t dkvN2Idx = 0;
    uint32_t dkvSlot = 0;
    uint32_t dkvExtend = 128U;
    uint32_t castBoundaryCount = 0;
    uint32_t boundaryBaseRow = 0;
    uint64_t boundaryBaseToken = 0;
    uint64_t boundaryBaseSlot = 0;
    uint32_t tailRingCount = 0;
    uint32_t tailRingBaseRow = 0;
    uint32_t tailRingHead = 0;
    uint64_t tailRingBatchTok = 0;
};

struct WidePairDqItem {
    uint64_t tokBase0 = 0;
    uint64_t tokBase1 = 0;
    uint32_t n2_0 = 0;
    uint32_t n2_1 = 0;
    uint64_t dqBufBase = 0;
};

struct WidePending {
    FAGBlockInfo blk{};
    uint64_t dqOffset = 0;
    uint32_t dkSlot = 0;
    uint32_t dkvBf16Slot = 0;
    uint32_t deltaSlot = 0;
    uint32_t pairWaveRow = 0;
    uint64_t deltaRowTag = ~0ULL;
    bool dqUseBoundary = false;
    bool enAtomicDk1 = false;
    bool fixBarrierBefore = false;
    bool fixBarrierAfter = false;
    bool useInlineDelta = false;
    // SWA post-V2 delta prefetch for next column's new row (moves FillOwnedRows out of V1->V2 critical path!)
    bool prefetchNextDelta = false;
    uint32_t prefetchDeltaN2 = 0;
    uint64_t prefetchDeltaTok = 0;
    uint32_t prefetchDeltaSlot = 0;
    uint32_t prefetchDeltaExtend = 128U;
    uint64_t prefetchDeltaTag = ~0ULL;
    // Pair dQ cast + inline pair delta hooks:
    //   dblPairDq:  1..4=cast prevPairDq halves, 5..8=compute nextPairDelta halves + signal V6->C5
    //   !dblPairDq: 11..12=cast curPairDq Head-0 wave row halves, 15..18=compute nextPairDelta halves
    bool cubeSignalPrevPairDq = false;
    bool cubeWaitPrevPairDq = false;
    uint8_t pairVecOp = 0U;
    WideDk1Item dk1Item{};
};

CATLASS_DEVICE bool WideUsesInlineDelta() const
{
    return detKind_ == fag_det::KIND_BAND_COLUMN || detKind_ == fag_det::KIND_WIDE_PAIR_CAUSAL;
}

CATLASS_DEVICE bool WideUsesUbDk1() const
{
    return detKind_ == fag_det::KIND_WIDE_PAIR_CAUSAL;
}

#ifdef __DAV_VEC__
CATLASS_DEVICE
void ProcessWideV1Stage(FAGBlockInfo const& block, uint32_t subBlockIdx, bool compactUb)
{
    const uint32_t flagSlot = static_cast<uint32_t>(block.taskId & 1ULL);
    AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_C1_TO_V1_FLAG[flagSlot]);
    if (block.taskId != 0ULL) {
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_C5_TO_V1_FLAG);
    }
    const uint32_t subRows = (subBlockIdx == 0U) ? block.firstHalfRealS1 : (block.s1Extend - block.firstHalfRealS1);
    if (subRows != 0U) {
        auto attenMaskLayout = tla::MakeLayout<uint8_t, Catlass::layout::RowMajor>(256, 256);
        auto attenMaskGmTensor = tla::MakeTensor(attenMaskGm_, attenMaskLayout, Catlass::Arch::PositionGM{});
        const uint64_t totalQ = tiling_->totalQ;
        auto softmaxLseLayout = tla::MakeLayout<float, Catlass::layout::RowMajor>(qHeadNum_, totalQ);
        auto softmaxLseGmTensor =
            tla::MakeTensor(softmaxLseGm_, softmaxLseLayout,
                            tla::MakeCoord(static_cast<uint64_t>(block.n2Idx),
                                           block.totalS1Start + static_cast<uint64_t>(subBlockIdx) *
                                                                    static_cast<uint64_t>(block.firstHalfRealS1)),
                            Catlass::Arch::PositionGM{});
        const uint32_t bufIdx = compactUb ? 0U : flagSlot;
        const bool usePong = !compactUb && (flagSlot != 0U);
        event_t mte2ToVEvent = usePong ? vWaitMte2Pong : vWaitMte2Ping;
        event_t vToMte2Event = usePong ? lseMte2WaitVPong : lseMte2WaitVPing;
        event_t vToMte3Event = usePong ? mte3WaitVPong : mte3WaitVPing;
        event_t mte3ToVEvent = usePong ? pVWaitMte3Pong : pVWaitMte3Ping;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event);
        epilogueScaledMaskSoftmax_(
            block, attenMaskGmTensor, softmaxLseGmTensor, attenMaskUbTensor[bufIdx], lseUbTensor[bufIdx],
            ubMm1ResTensor[flagSlot], ubPTensor[bufIdx], l1PTensor[flagSlot], mte2ToVEvent, vToMte2Event, vToMte3Event,
            mte3ToVEvent, softcapInputScale_, softcapValue_, static_cast<uint64_t>(subRows), subBlockIdx, false, true);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event);
    }
    AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V1_TO_C5_FLAG);
}

CATLASS_DEVICE
void ProcessWideV2Stage(FAGBlockInfo const& block, uint32_t subBlockIdx, AscendC::LocalTensor<float> deltaUb,
                        bool deltaReady, bool compactUb)
{
    const uint32_t flagSlot = static_cast<uint32_t>(block.taskId & 1ULL);
    AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_C2_TO_V2_FLAG[flagSlot]);
    if (block.taskId != 0ULL) {
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_C34_TO_V2_FLAG);
    }
    const uint32_t subRows = (subBlockIdx == 0U) ? block.firstHalfRealS1 : (block.s1Extend - block.firstHalfRealS1);
    if (subRows != 0U) {
        const uint32_t bufIdx = compactUb ? 0U : flagSlot;
        const bool usePong = !compactUb && (flagSlot != 0U);
        event_t mte2ToVEvent = usePong ? vWaitMte2Pong : vWaitMte2Ping;
        event_t vToMte2Event = usePong ? deltaMte2WaitVPong : deltaMte2WaitVPing;
        event_t vToMte3Event = usePong ? mte3WaitVPong : mte3WaitVPing;
        event_t mte3ToVEvent = usePong ? dSVWaitMte3Pong : dSVWaitMte3Ping;
        if (!deltaReady) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event);
        }
        epilogueSubMul_(block, ubMm2ResTensor[flagSlot], ubPTensor[bufIdx], ubMm1ResTensor[flagSlot],
                        ubDSTensor[bufIdx], deltaUb, l1dSTensor[flagSlot], mte2ToVEvent, vToMte3Event, mte3ToVEvent,
                        subBlockIdx, deltaReady);
        if (!deltaReady) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(vToMte2Event);
        }
    }
    AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V2_TO_C34_FLAG);
}

// In compactUb mode, castInUb_ (16KB) aliases ubPTensor[0] (read by PIPE_V only -> auto-ordered
// before V1(next)), while castOutUb_ (8KB) is DISJOINT at 240640 (ZERO drain stall before V1(next)!).
// AcquirePostV2CastUb only orders V1's MTE3 / V2's PIPE_V before MTE2 writes into castInUb_.
CATLASS_DEVICE
void AcquirePostV2CastUb()
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(pVWaitMte3Ping);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPing);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPing);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPing);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPing);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(pVWaitMte3Ping);
}

// Disjoint castOutUb_ needs NO HBM MTE3 drain stall before V1(next)!
CATLASS_DEVICE
void ReleasePostV2CastUb() {}

// Fast 77ns V1->V2 idle-window step: consume Cube's L0C->UB dK_1 and immediately release wideDk1RecvUb_!
CATLASS_DEVICE
void AccumWideDk1UbStep(const WideDk1Item& item, uint32_t subBlockIdx)
{
    const uint32_t half = (item.s2Extend + 1U) / 2U;
    const uint32_t rows = (subBlockIdx == 0U) ? half : (item.s2Extend - half);
    AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_C34_TO_V5_FLAG);
    if (rows != 0U) {
        const uint32_t elems = rows * 128U;
        if (item.initDkv) {
            AscendC::Adds(wideDk1AccumUb_, wideDk1RecvUb_, 0.0f, elems);
        } else {
            AscendC::Add(wideDk1AccumUb_, wideDk1AccumUb_, wideDk1RecvUb_, elems);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_V5_TO_C34_FLAG);
}

// Scale + cast up to 64x128 FP32 wideDk1AccumUb_ -> BF16/FP16 dkGm_[:, 128:256] in <=32-row chunks
// via DISJOINT castOutUb_ (8KB at 240640) — NEVER touches ubPTensor[0] or pVWaitMte3Ping,
// so V1(next) starts IMMEDIATELY without waiting for the strided HBM write!
CATLASS_DEVICE
void CastDk1FromUbOneShot(uint64_t totalS2Start, uint32_t n2Idx, uint32_t s2Extend, uint32_t subBlockIdx)
{
    constexpr uint32_t HALF_D = 128U;
    constexpr uint32_t FULL_D = 256U;
    const uint32_t half = (s2Extend + 1U) / 2U;
    const uint32_t rowBegin = subBlockIdx * half;
    const uint32_t rows = (subBlockIdx == 0U) ? half : (s2Extend - half);
    if (rows == 0U) {
        return;
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
    for (uint32_t off = 0U; off < rows; off += 32U) {
        const uint32_t chunk = (rows - off < 32U) ? (rows - off) : 32U;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
        CastColumnDk(reinterpret_cast<__ubuf__ float*>(wideDk1AccumUb_[off * HALF_D].GetPhyAddr()),
                     reinterpret_cast<__ubuf__ DataType*>(castOutUb_.GetPhyAddr()), chunk * HALF_D, scaleValue_);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
        const uint64_t outOffset = (totalS2Start + rowBegin + off) * static_cast<uint64_t>(kvHeadNum_) * FULL_D +
                                   static_cast<uint64_t>(n2Idx) * FULL_D + HALF_D;
        AscendC::DataCopyExtParams outParams{
            static_cast<uint16_t>(chunk), static_cast<uint32_t>(HALF_D * sizeof(DataType)), 0,
            static_cast<int64_t>((static_cast<uint64_t>(kvHeadNum_) * FULL_D - HALF_D) * sizeof(DataType)), 0};
        AscendC::DataCopyPad(dkGm_[outOffset], castOutUb_, outParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
}

// Cast single <=128x128 FP32 L2-hot dK_1 buffer -> scaled BF16/FP16 dkGm_[:, 128:256] in <=32-row chunks (SWA).
CATLASS_DEVICE
void CastDk1Single(uint64_t totalS2Start, uint32_t n2Idx, uint32_t s2Extend, uint32_t subBlockIdx,
                   uint64_t dkBaseOffset)
{
    constexpr uint32_t HALF_D = 128U;
    constexpr uint32_t FULL_D = 256U;
    const uint32_t half = (s2Extend + 1U) / 2U;
    const uint32_t rowBegin = subBlockIdx * half;
    const uint32_t rowLimit = (subBlockIdx == 0U) ? half : s2Extend;
    if (rowBegin >= rowLimit) {
        return;
    }
    const uint32_t chunkRows = castChunkRows_ * 2U;
    uint32_t row = rowBegin;
    while (row < rowLimit) {
        const uint32_t rows = (rowLimit - row < chunkRows) ? (rowLimit - row) : chunkRows;
        const uint32_t elems = rows * HALF_D;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
        AscendC::DataCopyExtParams inParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(HALF_D * sizeof(float)),
                                            0, 0, 0};
        AscendC::DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(castInUb_, dkPrivGm_[dkBaseOffset + static_cast<uint64_t>(row) * HALF_D], inParams,
                             padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(castMte2ToV_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(castMte2ToV_);
        CastColumnDk(reinterpret_cast<__ubuf__ float*>(castInUb_.GetPhyAddr()),
                     reinterpret_cast<__ubuf__ DataType*>(castOutUb_.GetPhyAddr()), elems, scaleValue_);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
        const uint64_t outOffset = (totalS2Start + row) * static_cast<uint64_t>(kvHeadNum_) * FULL_D +
                                   static_cast<uint64_t>(n2Idx) * FULL_D + HALF_D;
        AscendC::DataCopyExtParams outParams{
            static_cast<uint16_t>(rows), static_cast<uint32_t>(HALF_D * sizeof(DataType)), 0,
            static_cast<int64_t>((static_cast<uint64_t>(kvHeadNum_) * FULL_D - HALF_D) * sizeof(DataType)), 0};
        AscendC::DataCopyPad(dkGm_[outOffset], castOutUb_, outParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
        row += rows;
    }
}

// Cast up to 16 rows from contiguous FP32 dqWorkspaceGm_ -> ownedDqGm_.
// In compactUb mode (Causal), uses disjoint castInUb_ (V_MTE2 lseMte2WaitVPong) and castOutUb_ (MTE3_V
// dSVWaitMte3Pong) so consecutive 16-row chunks overlap MTE2 with MTE3.
// In double-buffered UB mode (SWA), uses castMte3ToMte2_ so pong V1/V2 events are untouched.
CATLASS_DEVICE
void CastDqRowsChunk(uint64_t dqTotalStart, uint32_t n2Idx, uint32_t rowStart, uint32_t rows, uint64_t srcOffset,
                     bool compactUb)
{
    constexpr uint32_t FULL_D = 256U;
    if (rows == 0U) {
        return;
    }
    if (compactUb) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
    } else {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
    }
    AscendC::DataCopyExtParams inParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(FULL_D * sizeof(float)), 0,
                                        0, 0};
    AscendC::DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    AscendC::DataCopyPad(castInUb_, dqWorkspaceGm_[srcOffset + static_cast<uint64_t>(rowStart) * FULL_D], inParams,
                         padParams);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(castMte2ToV_);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(castMte2ToV_);
    if (compactUb) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
    }
    CastColumnDk(reinterpret_cast<__ubuf__ float*>(castInUb_.GetPhyAddr()),
                 reinterpret_cast<__ubuf__ DataType*>(castOutUb_.GetPhyAddr()), rows * FULL_D, scaleValue_);
    if (compactUb) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
    const uint64_t outOffset =
        (dqTotalStart + rowStart) * static_cast<uint64_t>(kvHeadNum_) * FULL_D + static_cast<uint64_t>(n2Idx) * FULL_D;
    AscendC::DataCopyExtParams outParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(FULL_D * sizeof(DataType)),
                                         0, static_cast<int64_t>((kvHeadNum_ - 1U) * FULL_D * sizeof(DataType)), 0};
    AscendC::DataCopyPad(ownedDqGm_[outOffset], castOutUb_, outParams);
    if (compactUb) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
    } else {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
    }
}

// Cast up to 32 rows (one half of an AIV's <=64-row dQ tile) with <=16-row chunks.
CATLASS_DEVICE
void CastDqHalf(uint64_t dqTotalStart, uint32_t n2Idx, uint32_t s1Extend, uint32_t subBlockIdx, uint64_t srcOffset,
                uint32_t halfIdx, bool compactUb = true)
{
    const uint32_t firstHalf = (s1Extend + 1U) / 2U;
    const uint32_t rowBase = subBlockIdx * firstHalf;
    const uint32_t subRows = (subBlockIdx == 0U) ? firstHalf : (s1Extend - firstHalf);
    const uint32_t hStart = halfIdx * 32U;
    if (hStart >= subRows) {
        return;
    }
    const uint32_t hEnd = (subRows < hStart + 32U) ? subRows : (hStart + 32U);
    for (uint32_t off = hStart; off < hEnd; off += 16U) {
        const uint32_t chunk = (hEnd - off < 16U) ? (hEnd - off) : 16U;
        CastDqRowsChunk(dqTotalStart, n2Idx, rowBase + off, chunk, srcOffset, compactUb);
    }
}

// Add two split FP32 dQ buffers (dqBuf0 + dqBuf1) and cast -> BF16/FP16 ownedDqGm_ (self-folded odd head).
// Uses 8-row chunks (8KB + 8KB = 16KB inside castInUb_) and disjoint castOutUb_ (4KB <= 8KB).
CATLASS_DEVICE
void CastDqSumRows(uint64_t dqTotalStart, uint32_t n2Idx, uint32_t s1Extend, uint32_t subBlockIdx, uint64_t srcOffset0,
                   uint64_t srcOffset1)
{
    constexpr uint32_t FULL_D = 256U;
    constexpr uint32_t CHUNK = 8U;
    const uint32_t firstHalf = (s1Extend + 1U) / 2U;
    const uint32_t rowBase = subBlockIdx * firstHalf;
    const uint32_t subRows = (subBlockIdx == 0U) ? firstHalf : (s1Extend - firstHalf);
    auto buf0 = castInUb_;
    auto buf1 = castInUb_[CHUNK * FULL_D];
    for (uint32_t off = 0U; off < subRows; off += CHUNK) {
        const uint32_t rows = (subRows - off < CHUNK) ? (subRows - off) : CHUNK;
        const uint32_t row = rowBase + off;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
        AscendC::DataCopyExtParams inParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(FULL_D * sizeof(float)),
                                            0, 0, 0};
        AscendC::DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(buf0, dqWorkspaceGm_[srcOffset0 + static_cast<uint64_t>(row) * FULL_D], inParams,
                             padParams);
        AscendC::DataCopyPad(buf1, dqWorkspaceGm_[srcOffset1 + static_cast<uint64_t>(row) * FULL_D], inParams,
                             padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(castMte2ToV_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(castMte2ToV_);
        AscendC::Add(buf0, buf0, buf1, rows * FULL_D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
        CastColumnDk(reinterpret_cast<__ubuf__ float*>(buf0.GetPhyAddr()),
                     reinterpret_cast<__ubuf__ DataType*>(castOutUb_.GetPhyAddr()), rows * FULL_D, scaleValue_);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(castVToMte3_);
        const uint64_t outOffset =
            (dqTotalStart + row) * static_cast<uint64_t>(kvHeadNum_) * FULL_D + static_cast<uint64_t>(n2Idx) * FULL_D;
        AscendC::DataCopyExtParams outParams{static_cast<uint16_t>(rows),
                                             static_cast<uint32_t>(FULL_D * sizeof(DataType)), 0,
                                             static_cast<int64_t>((kvHeadNum_ - 1U) * FULL_D * sizeof(DataType)), 0};
        AscendC::DataCopyPad(ownedDqGm_[outOffset], castOutUb_, outParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
    }
}

// Copy already-cast BF16/FP16 dK_0 (<=64x128 per AIV) from contiguous L2-hot dk0PrivBf16Gm_
// to strided HBM dkGm_[:, 0:128] using MTE2->MTE3 only (ZERO PIPE_V cycles!).
CATLASS_DEVICE
void CopyDk0Bf16(uint64_t totalS2Start, uint32_t n2Idx, uint32_t s2Extend, uint32_t subBlockIdx, uint32_t dkvSlot,
                 AscendC::GlobalTensor<DataType>& dk0PrivBf16Gm)
{
    constexpr uint32_t HALF_D = 128U;
    constexpr uint32_t FULL_D = 256U;
    const uint32_t half = (s2Extend + 1U) / 2U;
    const uint32_t rowBegin = subBlockIdx * half;
    const uint32_t rows = (subBlockIdx == 0U) ? half : (s2Extend - half);
    if (rows == 0U) {
        return;
    }
    auto copyUb = castInUb_.template ReinterpretCast<DataType>();
    const uint64_t srcOff = static_cast<uint64_t>(dkvSlot) * 128ULL * HALF_D + static_cast<uint64_t>(rowBegin) * HALF_D;
    const uint64_t outOff =
        (totalS2Start + rowBegin) * static_cast<uint64_t>(kvHeadNum_) * FULL_D + static_cast<uint64_t>(n2Idx) * FULL_D;
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
    AscendC::DataCopyExtParams inParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(HALF_D * sizeof(DataType)),
                                        0, 0, 0};
    AscendC::DataCopyPadExtParams<DataType> padParams{false, 0, 0, 0};
    AscendC::DataCopyPad(copyUb, dk0PrivBf16Gm[srcOff], inParams, padParams);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(castMte2ToMte3_);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(castMte2ToMte3_);
    AscendC::DataCopyExtParams outParams{
        static_cast<uint16_t>(rows), static_cast<uint32_t>(HALF_D * sizeof(DataType)), 0,
        static_cast<int64_t>((static_cast<uint64_t>(kvHeadNum_) * FULL_D - HALF_D) * sizeof(DataType)), 0};
    AscendC::DataCopyPad(dkGm_[outOff], copyUb, outParams);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
}

// Copy already-cast BF16/FP16 dV half (<=32x256 per AIV) from contiguous L2-hot dvPrivBf16Gm_
// to strided HBM dvGm_[:, 0:256] using full 512B bursts & MTE2->MTE3 only (ZERO PIPE_V cycles!).
CATLASS_DEVICE
void CopyDvBf16Half(uint64_t totalS2Start, uint32_t n2Idx, uint32_t s2Extend, uint32_t subBlockIdx, uint32_t dkvSlot,
                    uint32_t halfIdx, AscendC::GlobalTensor<DataType>& dvPrivBf16Gm)
{
    constexpr uint32_t FULL_D = 256U;
    const uint32_t half = (s2Extend + 1U) / 2U;
    const uint32_t subRows = (subBlockIdx == 0U) ? half : (s2Extend - half);
    const uint32_t hStart = halfIdx * 32U;
    if (hStart >= subRows) {
        return;
    }
    const uint32_t rows = (subRows - hStart < 32U) ? (subRows - hStart) : 32U;
    auto copyUb = castInUb_.template ReinterpretCast<DataType>();
    const uint32_t rowBegin = subBlockIdx * half + hStart;
    const uint64_t srcOff = static_cast<uint64_t>(dkvSlot) * 128ULL * FULL_D + static_cast<uint64_t>(rowBegin) * FULL_D;
    const uint64_t outOff =
        (totalS2Start + rowBegin) * static_cast<uint64_t>(kvHeadNum_) * FULL_D + static_cast<uint64_t>(n2Idx) * FULL_D;
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
    AscendC::DataCopyExtParams inParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(FULL_D * sizeof(DataType)),
                                        0, 0, 0};
    AscendC::DataCopyPadExtParams<DataType> padParams{false, 0, 0, 0};
    AscendC::DataCopyPad(copyUb, dvPrivBf16Gm[srcOff], inParams, padParams);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(castMte2ToMte3_);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(castMte2ToMte3_);
    AscendC::DataCopyExtParams outParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(FULL_D * sizeof(DataType)),
                                         0, static_cast<int64_t>((kvHeadNum_ - 1U) * FULL_D * sizeof(DataType)), 0};
    AscendC::DataCopyPad(dvGm_[outOff], copyUb, outParams);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
}

CATLASS_DEVICE
void StepDkvCopy(WideDqSpreadItem& dqItem, uint32_t subBlockIdx, bool compactUb,
                 AscendC::GlobalTensor<DataType>& dk0PrivBf16Gm, AscendC::GlobalTensor<DataType>& dvPrivBf16Gm)
{
    (void)compactUb;
    if (dqItem.dkvCopyStep == 0U) {
        CopyDk0Bf16(dqItem.dkvTotalS2Start, dqItem.dkvN2Idx, dqItem.dkvExtend, subBlockIdx, dqItem.dkvSlot,
                    dk0PrivBf16Gm);
        dqItem.dkvCopyStep = 1U;
    } else if (dqItem.dkvCopyStep == 1U) {
        CopyDvBf16Half(dqItem.dkvTotalS2Start, dqItem.dkvN2Idx, dqItem.dkvExtend, subBlockIdx, dqItem.dkvSlot, 0U,
                       dvPrivBf16Gm);
        dqItem.dkvCopyStep = 2U;
    } else if (dqItem.dkvCopyStep == 2U) {
        CopyDvBf16Half(dqItem.dkvTotalS2Start, dqItem.dkvN2Idx, dqItem.dkvExtend, subBlockIdx, dqItem.dkvSlot, 1U,
                       dvPrivBf16Gm);
        dqItem.dkvCopyStep = 3U;
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V5_TO_C34_FLAG);
    }
}

CATLASS_DEVICE
void DrainDqSpread(WideDqSpreadItem& dqItem, uint32_t coreIdx, uint32_t subBlockIdx, uint32_t m, uint32_t tailRows,
                   bool compactUb, AscendC::GlobalTensor<DataType>& dk0PrivBf16Gm,
                   AscendC::GlobalTensor<DataType>& dvPrivBf16Gm)
{
    constexpr uint64_t TILE_ELEMS = 128ULL * 256ULL;
    if (dqItem.dkvCopyStep >= 3U && dqItem.halfStep >= 2U && dqItem.castBoundaryCount == 0U &&
        dqItem.tailRingCount == 0U) {
        return;
    }
    while (dqItem.dkvCopyStep < 3U) {
        StepDkvCopy(dqItem, subBlockIdx, compactUb, dk0PrivBf16Gm, dvPrivBf16Gm);
    }
    if (dqItem.halfStep >= 2U && dqItem.castBoundaryCount == 0U && dqItem.tailRingCount == 0U) {
        return;
    }
    if (compactUb) {
        AcquirePostV2CastUb();
    }
    while (dqItem.halfStep < 2U) {
        CastDqHalf(dqItem.dqTotalStart, dqItem.n2Idx, dqItem.dqExtend, subBlockIdx, dqItem.dqSrcOffset, dqItem.halfStep,
                   compactUb);
        ++dqItem.halfStep;
    }
    if (dqItem.tailRingCount != 0U) {
        for (uint32_t t = 0U; t < dqItem.tailRingCount; ++t) {
            const uint32_t rTile = dqItem.tailRingBaseRow + t;
            const uint32_t rExt = (rTile + 1U == m) ? tailRows : 128U;
            const uint64_t rTok = dqItem.tailRingBatchTok + static_cast<uint64_t>(rTile) * 128ULL;
            const uint64_t rOff = (static_cast<uint64_t>(coreIdx) * 8ULL +
                                   ((static_cast<uint64_t>(dqItem.tailRingHead) * m + rTile) & 7ULL)) *
                                  TILE_ELEMS;
            CastDqHalf(rTok, dqItem.n2Idx, rExt, subBlockIdx, rOff, 0U, compactUb);
            CastDqHalf(rTok, dqItem.n2Idx, rExt, subBlockIdx, rOff, 1U, compactUb);
        }
        dqItem.tailRingCount = 0U;
    }
    if (dqItem.castBoundaryCount != 0U) {
        if (compactUb) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
            AscendC::PipeBarrier<PIPE_MTE3>();
        }
        for (uint32_t b = 0U; b < dqItem.castBoundaryCount; ++b) {
            const uint32_t rTile = dqItem.boundaryBaseRow + b;
            const uint32_t rExt = (rTile + 1U == m) ? tailRows : 128U;
            CastRegionRows(dqItem.boundaryBaseToken + static_cast<uint64_t>(b) * 128ULL, dqItem.n2Idx, rExt,
                           subBlockIdx, dqDetWorkspaceGm_, (dqItem.boundaryBaseSlot + b) * TILE_ELEMS, 256U, 256U,
                           ownedDqGm_, true);
        }
        dqItem.castBoundaryCount = 0U;
    }
    if (compactUb) {
        ReleasePostV2CastUb();
    }
}

CATLASS_DEVICE
void FlushDk1UbPostV2(const WideDk1Item& item, uint32_t coreIdx, uint32_t subBlockIdx, uint32_t m, uint32_t tailRows,
                      bool stageDkvBf16, WideDqSpreadItem& dqSpread, AscendC::GlobalTensor<DataType>& dk0PrivBf16Gm,
                      AscendC::GlobalTensor<DataType>& dvPrivBf16Gm)
{
    DrainDqSpread(dqSpread, coreIdx, subBlockIdx, m, tailRows, /*compactUb=*/true, dk0PrivBf16Gm, dvPrivBf16Gm);
    CastDk1FromUbOneShot(item.totalS2Start, item.n2Idx, item.s2Extend, subBlockIdx);
    dqSpread.dqTotalStart = item.dqTotalStart;
    dqSpread.dqSrcOffset = item.dqSrcOffset;
    dqSpread.dqExtend = item.dqExtend;
    dqSpread.n2Idx = item.n2Idx;
    dqSpread.halfStep = item.castDq ? 0U : 2U;
    dqSpread.dkvCopyStep = stageDkvBf16 ? 0U : 3U;
    dqSpread.dkvTotalS2Start = item.totalS2Start;
    dqSpread.dkvN2Idx = item.n2Idx;
    dqSpread.dkvSlot = coreIdx * 2U + item.dkBuf;
    dqSpread.dkvExtend = item.s2Extend;
    dqSpread.castBoundaryCount = item.castBoundaryCount;
    dqSpread.boundaryBaseRow = item.boundaryBaseRow;
    dqSpread.boundaryBaseToken = item.boundaryBaseToken;
    dqSpread.boundaryBaseSlot = item.boundaryBaseSlot;
    dqSpread.tailRingCount = item.tailRingCount;
    dqSpread.tailRingBaseRow = item.tailRingBaseRow;
    dqSpread.tailRingHead = item.tailRingHead;
    dqSpread.tailRingBatchTok = item.tailRingBatchTok;
}

CATLASS_DEVICE
void FlushWideCastDk(const WideDk1Item& item, uint32_t coreIdx, uint32_t subBlockIdx, uint32_t m, uint32_t tailRows,
                     WideDqSpreadItem& dqSpread, AscendC::GlobalTensor<DataType>& dk0PrivBf16Gm,
                     AscendC::GlobalTensor<DataType>& dvPrivBf16Gm)
{
    constexpr uint64_t DK1_SLOT_ELEMS = 128ULL * 128ULL;
    DrainDqSpread(dqSpread, coreIdx, subBlockIdx, m, tailRows, /*compactUb=*/false, dk0PrivBf16Gm, dvPrivBf16Gm);
    AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_C34_TO_V5_FLAG);
    const uint32_t dkvSlot = coreIdx * 2U + item.dkBuf;
    const uint64_t dkBase = static_cast<uint64_t>(dkvSlot) * DK1_SLOT_ELEMS;
    CastDk1Single(item.totalS2Start, item.n2Idx, item.s2Extend, subBlockIdx, dkBase);
    dqSpread.dkvCopyStep = 0U;
    dqSpread.dkvTotalS2Start = item.totalS2Start;
    dqSpread.dkvN2Idx = item.n2Idx;
    dqSpread.dkvSlot = dkvSlot;
    dqSpread.dkvExtend = item.s2Extend;
    dqSpread.dqTotalStart = item.dqTotalStart;
    dqSpread.dqSrcOffset = item.dqSrcOffset;
    dqSpread.dqExtend = item.dqExtend;
    dqSpread.n2Idx = item.n2Idx;
    dqSpread.halfStep = item.castDq ? 0U : 2U;
    dqSpread.castBoundaryCount = item.castBoundaryCount;
    dqSpread.boundaryBaseRow = item.boundaryBaseRow;
    dqSpread.boundaryBaseToken = item.boundaryBaseToken;
    dqSpread.boundaryBaseSlot = item.boundaryBaseSlot;
    dqSpread.tailRingCount = item.tailRingCount;
    dqSpread.tailRingBaseRow = item.tailRingBaseRow;
    dqSpread.tailRingHead = item.tailRingHead;
    dqSpread.tailRingBatchTok = item.tailRingBatchTok;
}

CATLASS_DEVICE
void CastPairDqRows(const WidePairDqItem& pairItem, uint32_t localCoreIdx, uint32_t subBlockIdx, uint32_t m,
                    uint32_t tailRows, uint32_t groupCols, bool head1Only = false)
{
    constexpr uint64_t TILE_ELEMS = 128ULL * 256ULL;
    for (uint32_t row = localCoreIdx; row < m; row += groupCols) {
        const uint32_t rowExt = (row + 1U == m) ? tailRows : 128U;
        if (!head1Only) {
            CastDqHalf(pairItem.tokBase0 + static_cast<uint64_t>(row) * 128ULL, pairItem.n2_0, rowExt, subBlockIdx,
                       pairItem.dqBufBase + static_cast<uint64_t>(row) * TILE_ELEMS, 0U);
            CastDqHalf(pairItem.tokBase0 + static_cast<uint64_t>(row) * 128ULL, pairItem.n2_0, rowExt, subBlockIdx,
                       pairItem.dqBufBase + static_cast<uint64_t>(row) * TILE_ELEMS, 1U);
        }
        CastDqHalf(pairItem.tokBase1 + static_cast<uint64_t>(row) * 128ULL, pairItem.n2_1, rowExt, subBlockIdx,
                   pairItem.dqBufBase + static_cast<uint64_t>(m + row) * TILE_ELEMS, 0U);
        CastDqHalf(pairItem.tokBase1 + static_cast<uint64_t>(row) * 128ULL, pairItem.n2_1, rowExt, subBlockIdx,
                   pairItem.dqBufBase + static_cast<uint64_t>(m + row) * TILE_ELEMS, 1U);
    }
}

CATLASS_DEVICE
void CastOddHeadDqRows(const WidePairDqItem& pairItem, uint32_t localCoreIdx, uint32_t subBlockIdx, uint32_t m,
                       uint32_t tailRows, uint32_t groupCols)
{
    constexpr uint64_t TILE_ELEMS = 128ULL * 256ULL;
    const uint32_t halfCols = (m + 1U) / 2U;
    for (uint32_t row = localCoreIdx; row < m; row += groupCols) {
        const uint32_t rowExt = (row + 1U == m) ? tailRows : 128U;
        const uint64_t tokStart = pairItem.tokBase0 + static_cast<uint64_t>(row) * 128ULL;
        const uint64_t off0 = pairItem.dqBufBase + static_cast<uint64_t>(row) * TILE_ELEMS;
        if (row < halfCols) {
            CastDqHalf(tokStart, pairItem.n2_0, rowExt, subBlockIdx, off0, 0U);
            CastDqHalf(tokStart, pairItem.n2_0, rowExt, subBlockIdx, off0, 1U);
        } else {
            const uint64_t off1 = pairItem.dqBufBase + static_cast<uint64_t>(m + row) * TILE_ELEMS;
            CastDqSumRows(tokStart, pairItem.n2_0, rowExt, subBlockIdx, off0, off1);
        }
    }
}

CATLASS_DEVICE
void ComputePairDeltaHalf(uint64_t tokBase, uint32_t n2, uint32_t row, uint32_t rowExt, uint32_t subBlockIdx,
                          uint32_t halfIdx, AscendC::LocalTensor<float> deltaScratchUb,
                          AscendC::GlobalTensor<float>& deltaGm)
{
    const uint32_t firstHalf = (rowExt + 1U) / 2U;
    const uint32_t subRows = (subBlockIdx == 0U) ? firstHalf : (rowExt - firstHalf);
    const uint32_t hStart = halfIdx * 32U;
    if (hStart >= subRows) {
        return;
    }
    const uint32_t hCnt = (subRows - hStart < 32U) ? (subRows - hStart) : 32U;
    const uint64_t totalQ = tiling_->totalQ;
    const uint64_t tokOff = static_cast<uint64_t>(row) * 128ULL + static_cast<uint64_t>(subBlockIdx) * firstHalf +
                            static_cast<uint64_t>(hStart);
    epilogueSoftmaxGradFront_.template FillOwnedRows<256U, 16U>(0U, n2, tokBase + tokOff, hCnt, castInUb_,
                                                                deltaScratchUb, castMte3ToMte2_, castMte2ToV_,
                                                                deltaMte2WaitVPing, castVToMte3_);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
    AscendC::DataCopyExtParams outParams{1, static_cast<uint32_t>(hCnt * sizeof(float)), 0, 0, 0};
    AscendC::DataCopyPad(deltaGm[static_cast<uint64_t>(n2) * totalQ + tokBase + tokOff], deltaScratchUb, outParams);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
}

CATLASS_DEVICE
void ComputePairDeltaRows(uint64_t tokBase0, uint32_t n2_0, uint64_t tokBase1, uint32_t n2_1, uint32_t localCoreIdx,
                          uint32_t subBlockIdx, uint32_t m, uint32_t tailRows, uint32_t groupCols, bool singleHead,
                          AscendC::LocalTensor<float> deltaScratchUb, AscendC::GlobalTensor<float>& deltaGm)
{
    const uint64_t totalQ = tiling_->totalQ;
    for (uint32_t row = localCoreIdx; row < m; row += groupCols) {
        const uint32_t rowExt = (row + 1U == m) ? tailRows : 128U;
        const uint32_t firstHalf = (rowExt + 1U) / 2U;
        const uint32_t subRows = (subBlockIdx == 0U) ? firstHalf : (rowExt - firstHalf);
        if (subRows == 0U) {
            continue;
        }
        const uint64_t tokOff = static_cast<uint64_t>(row) * 128ULL + static_cast<uint64_t>(subBlockIdx) * firstHalf;
        AscendC::DataCopyExtParams outParams{1, static_cast<uint32_t>(subRows * sizeof(float)), 0, 0, 0};
        epilogueSoftmaxGradFront_.template FillOwnedRows<256U, 16U>(0U, n2_0, tokBase0 + tokOff, subRows, castInUb_,
                                                                    deltaScratchUb, castMte3ToMte2_, castMte2ToV_,
                                                                    deltaMte2WaitVPing, castVToMte3_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
        AscendC::DataCopyPad(deltaGm[static_cast<uint64_t>(n2_0) * totalQ + tokBase0 + tokOff], deltaScratchUb,
                             outParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
        if (!singleHead) {
            epilogueSoftmaxGradFront_.template FillOwnedRows<256U, 16U>(0U, n2_1, tokBase1 + tokOff, subRows, castInUb_,
                                                                        deltaScratchUb, castMte3ToMte2_, castMte2ToV_,
                                                                        deltaMte2WaitVPing, castVToMte3_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
            AscendC::DataCopyPad(deltaGm[static_cast<uint64_t>(n2_1) * totalQ + tokBase1 + tokOff], deltaScratchUb,
                                 outParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
        }
    }
}
#endif /* __DAV_VEC__ */

#ifdef __DAV_CUBE__
CATLASS_DEVICE
void PrefetchWideQ(uint64_t qOffset, uint32_t sqActual, uint32_t slot, BlockMmadSdP& mm12)
{
    auto q = MakeGmTensor(qGm_, qOffset, sqActual, 256U, inputStrides_.q.sequence);
    mm12.PrefetchQ(q, Catlass::GemmCoord(sqActual, 128U, 256U), slot);
}

CATLASS_DEVICE
void PrefetchWideDY(FAGBlockInfo const& block, BlockMmadSdP& mm12)
{
    const uint32_t slot = static_cast<uint32_t>(block.taskId & 1ULL);
    auto dy = MakeGmTensor(doutGm_, block.doutOffset, block.s1Extend, 256U, inputStrides_.dout.sequence);
    mm12.PrefetchDY(dy, Catlass::GemmCoord(block.s1Extend, 128U, 256U), slot);
}
#endif /* __DAV_CUBE__ */

CATLASS_DEVICE
void FinishWidePending(const WidePending& pending, uint32_t coreIdx, uint32_t subBlockIdx, uint32_t tileM,
                       uint32_t tailRows, bool returnL1, bool dk1ToUb, bool stageDkvBf16, bool colEndPrefetchNext,
                       const FAGBlockInfo& nextBlk, bool waitRoundFence, uint16_t waitRoundFlag, bool setRoundFence,
                       uint16_t setRoundFlag, uint32_t& cubeColIdx, bool& cubeDk1Pending, bool& hasDeferredDk1,
                       WideDk1Item& deferredDk1, WideDqSpreadItem& dqSpread, uint64_t* deltaTags,
                       const WidePairDqItem& prevPairDq, const WidePairDqItem& curPairDq, bool hasNextPairDelta,
                       bool nextPairIsOdd, const WidePairDqItem& nextPairDelta, AscendC::GlobalTensor<float>& deltaGm,
                       AscendC::GlobalTensor<DataType>& dk0PrivBf16Gm, AscendC::GlobalTensor<DataType>& dvPrivBf16Gm
#ifdef __DAV_CUBE__
                       ,
                       BlockMmadSdP& mm12, BlockMmaddQKV& mm345
#endif
)
{
    constexpr uint64_t D = 256ULL;
    constexpr uint64_t DK1_SLOT_ELEMS = 128ULL * 128ULL;
#ifdef __DAV_CUBE__
    const uint32_t pSlot = static_cast<uint32_t>(pending.blk.taskId & 1ULL);
    const uint32_t sqActual = pending.blk.s1Extend;
    const uint32_t skvActual = pending.blk.s2Extend;
    const uint32_t nextSkvActual = nextBlk.s2Extend;
    mm345.SetL0ABStage(mm12.L0ABStage());
    if (!dk1ToUb && pending.blk.initDkv && cubeColIdx >= 2U) {
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V5_TO_C34_FLAG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V5_TO_C34_FLAG + V0_V1_FLAG_ID_OFFSET);
    }
    if (pending.cubeWaitPrevPairDq) {
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V6_TO_C5_FLAG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V6_TO_C5_FLAG + V0_V1_FLAG_ID_OFFSET);
    }
    auto kNext = MakeGmTensor(kGm_, nextBlk.kOffset, nextSkvActual, 256U, inputStrides_.k.sequence);
    auto vNext = MakeGmTensor(vGm_, nextBlk.vOffset, nextSkvActual, 256U, inputStrides_.v.sequence);
    const uint64_t dk1Off = static_cast<uint64_t>(pending.dkSlot) * DK1_SLOT_ELEMS;
    auto dk1Priv = MakeGmTensor(dkPrivGm_, dk1Off, skvActual, 128U, 128U);
    auto dk1UbLayout = tla::MakeLayout(tla::MakeShape(skvActual, 128U), tla::MakeStride(128U, tla::Int<1>{}));
    auto dk1UbTensor = tla::MakeTensor(wideDk1RecvUb_, dk1UbLayout, Catlass::Arch::PositionUB{});
    auto dvDirect = stageDkvBf16 ? MakeGmTensor(dvPrivBf16Gm, static_cast<uint64_t>(pending.dkvBf16Slot) * 128ULL * D,
                                                skvActual, D, D)
                                 : MakeGmTensor(dvGm_, pending.blk.vOffset, skvActual, D, kvHeadNum_ * D);
    auto dk0Direct = stageDkvBf16
                         ? MakeGmTensor(dk0PrivBf16Gm, static_cast<uint64_t>(pending.dkvBf16Slot) * 128ULL * 128ULL,
                                        skvActual, 128U, 128U)
                         : MakeGmTensor(dkGm_, pending.blk.kOffset, skvActual, 128U, kvHeadNum_ * D);
    if (pending.dqUseBoundary) {
        auto dq = MakeGmTensor(dqDetWorkspaceGm_, pending.dqOffset, sqActual, 256U, 256U);
        mm345.ComputeWideDvDqDk(l1PTensor[pSlot], l1dSTensor[pSlot], dq, dk0Direct, dk1Priv, dk1UbTensor, dvDirect,
                                sqActual, skvActual, nextSkvActual, pSlot, pending.blk.initDkv, pending.blk.flushDkv,
                                pending.blk.atomicDq, pending.enAtomicDk1, dk1ToUb, cubeDk1Pending, colEndPrefetchNext,
                                pending.fixBarrierBefore, scaleValue_, SYNC_V1_TO_C5_FLAG, SYNC_C5_TO_V1_FLAG,
                                SYNC_V2_TO_C34_FLAG, SYNC_C34_TO_V2_FLAG, SYNC_V5_TO_C34_FLAG, SYNC_C34_TO_V5_FLAG,
                                V0_V1_FLAG_ID_OFFSET, returnL1, waitRoundFence, waitRoundFlag, setRoundFence,
                                setRoundFlag, mm12, kNext, vNext);
    } else {
        auto dq = MakeGmTensor(dqWorkspaceGm_, pending.dqOffset, sqActual, 256U, 256U);
        mm345.ComputeWideDvDqDk(l1PTensor[pSlot], l1dSTensor[pSlot], dq, dk0Direct, dk1Priv, dk1UbTensor, dvDirect,
                                sqActual, skvActual, nextSkvActual, pSlot, pending.blk.initDkv, pending.blk.flushDkv,
                                pending.blk.atomicDq, pending.enAtomicDk1, dk1ToUb, cubeDk1Pending, colEndPrefetchNext,
                                pending.fixBarrierBefore, scaleValue_, SYNC_V1_TO_C5_FLAG, SYNC_C5_TO_V1_FLAG,
                                SYNC_V2_TO_C34_FLAG, SYNC_C34_TO_V2_FLAG, SYNC_V5_TO_C34_FLAG, SYNC_C34_TO_V5_FLAG,
                                V0_V1_FLAG_ID_OFFSET, returnL1, waitRoundFence, waitRoundFlag, setRoundFence,
                                setRoundFlag, mm12, kNext, vNext);
    }
    if (dk1ToUb) {
        cubeDk1Pending = true;
    }
    if (pending.cubeSignalPrevPairDq) {
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C5_TO_V6_FLAG);
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C5_TO_V6_FLAG + V0_V1_FLAG_ID_OFFSET);
    }
    if (!setRoundFence && pending.fixBarrierAfter) {
        AscendC::PipeBarrier<PIPE_FIX>();
    }
    if (!dk1ToUb && pending.blk.flushDkv) {
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C34_TO_V5_FLAG);
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C34_TO_V5_FLAG + V0_V1_FLAG_ID_OFFSET);
        ++cubeColIdx;
    }
    mm12.SetL0ABStage(mm345.L0ABStage());
#endif /* __DAV_CUBE__ */
#ifdef __DAV_VEC__
    const uint32_t flagSlot = static_cast<uint32_t>(pending.blk.taskId & 1ULL);
    // 1) V1 unblocks Cube C5 immediately.
    ProcessWideV1Stage(pending.blk, subBlockIdx, dk1ToUb);

    // 2) FREE V1->V2 IDLE WINDOW (AIV waiting ~1.2us for C2_TO_V2!):
    //    Consume previous tile's L0C->UB dK_1 (77ns) and release SYNC_V5_TO_C34_FLAG 1.5us EARLY!
    bool pendingDk1Flush = false;
    WideDk1Item flushItem{};
    if (dk1ToUb && hasDeferredDk1) {
        AccumWideDk1UbStep(deferredDk1, subBlockIdx);
        if (deferredDk1.flushDkv) {
            pendingDk1Flush = true;
            flushItem = deferredDk1;
        }
        hasDeferredDk1 = false;
    }

    // 3) Inline UB delta for SWA (0-cycle UB hit on 4/5 tiles; rare cold miss uses castInUb_ / wideColdDeltaUb_!).
    AscendC::LocalTensor<float> deltaUb = deltaUbTensor[dk1ToUb ? 0U : flagSlot];
    bool deltaReady = false;
    if (pending.useInlineDelta) {
        deltaUb = wideDeltaUb_[static_cast<uint64_t>(pending.deltaSlot) * 64ULL];
        deltaReady = true;
        if (deltaTags[pending.deltaSlot] != pending.deltaRowTag) {
            const uint32_t subRows = (subBlockIdx == 0U) ? pending.blk.firstHalfRealS1
                                                         : (pending.blk.s1Extend - pending.blk.firstHalfRealS1);
            if (subRows != 0U) {
                const uint64_t tokStart =
                    pending.blk.totalS1Start +
                    static_cast<uint64_t>(subBlockIdx) * static_cast<uint64_t>(pending.blk.firstHalfRealS1);
                if (dk1ToUb) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
                    epilogueSoftmaxGradFront_.template FillOwnedRows<256U, 8U>(
                        0U, pending.blk.n2Idx, tokStart, subRows, wideColdDeltaUb_, deltaUb, castMte3ToMte2_,
                        castMte2ToV_, deltaMte2WaitVPing, castVToMte3_);
                } else {
                    epilogueSoftmaxGradFront_.template FillOwnedRows<256U, 16U>(
                        0U, pending.blk.n2Idx, tokStart, subRows, castInUb_, deltaUb, castMte3ToMte2_, castMte2ToV_,
                        deltaMte2WaitVPing, castVToMte3_);
                }
            }
            deltaTags[pending.deltaSlot] = pending.deltaRowTag;
        }
    }

    // 4) V2 unblocks Cube C34 immediately.
    ProcessWideV2Stage(pending.blk, subBlockIdx, deltaUb, deltaReady, dk1ToUb);

    // 5) Post-V2 dK_1 flush (1-shot 16KB store in UB mode; L2 cast in SWA mode).
    bool didDk1Flush = false;
    if (pendingDk1Flush) {
        didDk1Flush = true;
        FlushDk1UbPostV2(flushItem, coreIdx, subBlockIdx, tileM, tailRows, stageDkvBf16, dqSpread, dk0PrivBf16Gm,
                         dvPrivBf16Gm);
    } else if (!dk1ToUb && hasDeferredDk1) {
        didDk1Flush = true;
        FlushWideCastDk(deferredDk1, coreIdx, subBlockIdx, tileM, tailRows, dqSpread, dk0PrivBf16Gm, dvPrivBf16Gm);
        hasDeferredDk1 = false;
    }

    // 6) Spread L2->HBM dK_0/dV copies + SWA dQ halves & delta prefetch!
    if (!didDk1Flush) {
        if (dqSpread.dkvCopyStep < 3U) {
            StepDkvCopy(dqSpread, subBlockIdx, dk1ToUb, dk0PrivBf16Gm, dvPrivBf16Gm);
        }
        if (dqSpread.halfStep < 2U) {
            if (dk1ToUb) {
                AcquirePostV2CastUb();
            }
            CastDqHalf(dqSpread.dqTotalStart, dqSpread.n2Idx, dqSpread.dqExtend, subBlockIdx, dqSpread.dqSrcOffset,
                       dqSpread.halfStep, dk1ToUb);
            ++dqSpread.halfStep;
            if (dk1ToUb) {
                ReleasePostV2CastUb();
            }
        } else if (pending.prefetchNextDelta && deltaTags[pending.prefetchDeltaSlot] != pending.prefetchDeltaTag) {
            const uint32_t pFirstHalf = (pending.prefetchDeltaExtend + 1U) / 2U;
            const uint32_t pSubRows = (subBlockIdx == 0U) ? pFirstHalf : (pending.prefetchDeltaExtend - pFirstHalf);
            if (pSubRows != 0U) {
                if (dk1ToUb) {
                    AcquirePostV2CastUb();
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
                }
                auto pDeltaUb = wideDeltaUb_[static_cast<uint64_t>(pending.prefetchDeltaSlot) * 64ULL];
                epilogueSoftmaxGradFront_.template FillOwnedRows<256U, 16U>(
                    0U, pending.prefetchDeltaN2,
                    pending.prefetchDeltaTok + static_cast<uint64_t>(subBlockIdx) * pFirstHalf, pSubRows, castInUb_,
                    pDeltaUb, castMte3ToMte2_, castMte2ToV_, deltaMte2WaitVPing, castVToMte3_);
                if (dk1ToUb) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
                    ReleasePostV2CastUb();
                }
            }
            deltaTags[pending.prefetchDeltaSlot] = pending.prefetchDeltaTag;
        }
    }

    // 7) Overlapped pair dQ cast & inline nextPairDelta (full 16-row chunks for Causal!).
    if (pending.pairVecOp != 0U) {
        constexpr uint64_t TILE_ELEMS = 128ULL * 256ULL;
        const uint8_t op = pending.pairVecOp;
        const uint32_t cRowExt = (coreIdx + 1U == tileM) ? tailRows : 128U;
        const uint32_t wRow = pending.pairWaveRow;
        const uint32_t wRowExt = (wRow + 1U == tileM) ? tailRows : 128U;
        if (op == 1U) {
            AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_C5_TO_V6_FLAG);
            AcquirePostV2CastUb();
            CastDqHalf(prevPairDq.tokBase0 + static_cast<uint64_t>(coreIdx) * 128ULL, prevPairDq.n2_0, cRowExt,
                       subBlockIdx, prevPairDq.dqBufBase + static_cast<uint64_t>(coreIdx) * TILE_ELEMS, 0U);
            ReleasePostV2CastUb();
        } else if (op == 2U) {
            AcquirePostV2CastUb();
            CastDqHalf(prevPairDq.tokBase0 + static_cast<uint64_t>(coreIdx) * 128ULL, prevPairDq.n2_0, cRowExt,
                       subBlockIdx, prevPairDq.dqBufBase + static_cast<uint64_t>(coreIdx) * TILE_ELEMS, 1U);
            ReleasePostV2CastUb();
        } else if (op == 3U) {
            AcquirePostV2CastUb();
            CastDqHalf(prevPairDq.tokBase1 + static_cast<uint64_t>(coreIdx) * 128ULL, prevPairDq.n2_1, cRowExt,
                       subBlockIdx, prevPairDq.dqBufBase + static_cast<uint64_t>(tileM + coreIdx) * TILE_ELEMS, 0U);
            ReleasePostV2CastUb();
        } else if (op == 4U) {
            AcquirePostV2CastUb();
            CastDqHalf(prevPairDq.tokBase1 + static_cast<uint64_t>(coreIdx) * 128ULL, prevPairDq.n2_1, cRowExt,
                       subBlockIdx, prevPairDq.dqBufBase + static_cast<uint64_t>(tileM + coreIdx) * TILE_ELEMS, 1U);
            ReleasePostV2CastUb();
        } else if (op == 5U && hasNextPairDelta) {
            AcquirePostV2CastUb();
            ComputePairDeltaHalf(nextPairDelta.tokBase0, nextPairDelta.n2_0, coreIdx, cRowExt, subBlockIdx, 0U,
                                 wideDeltaUb_, deltaGm);
            ReleasePostV2CastUb();
        } else if (op == 6U && hasNextPairDelta) {
            AcquirePostV2CastUb();
            ComputePairDeltaHalf(nextPairDelta.tokBase0, nextPairDelta.n2_0, coreIdx, cRowExt, subBlockIdx, 1U,
                                 wideDeltaUb_, deltaGm);
            ReleasePostV2CastUb();
        } else if (op == 7U && hasNextPairDelta && !nextPairIsOdd) {
            AcquirePostV2CastUb();
            ComputePairDeltaHalf(nextPairDelta.tokBase1, nextPairDelta.n2_1, coreIdx, cRowExt, subBlockIdx, 0U,
                                 wideDeltaUb_, deltaGm);
            ReleasePostV2CastUb();
        } else if (op == 8U) {
            if (hasNextPairDelta && !nextPairIsOdd) {
                AcquirePostV2CastUb();
                ComputePairDeltaHalf(nextPairDelta.tokBase1, nextPairDelta.n2_1, coreIdx, cRowExt, subBlockIdx, 1U,
                                     wideDeltaUb_, deltaGm);
                ReleasePostV2CastUb();
            }
            AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_C5_FLAG);
        } else if (op == 11U) {
            AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_C5_TO_V6_FLAG);
            AcquirePostV2CastUb();
            CastDqHalf(curPairDq.tokBase0 + static_cast<uint64_t>(wRow) * 128ULL, curPairDq.n2_0, wRowExt, subBlockIdx,
                       curPairDq.dqBufBase + static_cast<uint64_t>(wRow) * TILE_ELEMS, 0U);
        } else if (op == 12U) {
            AcquirePostV2CastUb();
            CastDqHalf(curPairDq.tokBase0 + static_cast<uint64_t>(wRow) * 128ULL, curPairDq.n2_0, wRowExt, subBlockIdx,
                       curPairDq.dqBufBase + static_cast<uint64_t>(wRow) * TILE_ELEMS, 1U);
        } else if (op == 15U && hasNextPairDelta) {
            AcquirePostV2CastUb();
            ComputePairDeltaHalf(nextPairDelta.tokBase0, nextPairDelta.n2_0, wRow, wRowExt, subBlockIdx, 0U,
                                 wideDeltaUb_, deltaGm);
        } else if (op == 16U && hasNextPairDelta) {
            AcquirePostV2CastUb();
            ComputePairDeltaHalf(nextPairDelta.tokBase0, nextPairDelta.n2_0, wRow, wRowExt, subBlockIdx, 1U,
                                 wideDeltaUb_, deltaGm);
        } else if (op == 17U && hasNextPairDelta && !nextPairIsOdd) {
            AcquirePostV2CastUb();
            ComputePairDeltaHalf(nextPairDelta.tokBase1, nextPairDelta.n2_1, wRow, wRowExt, subBlockIdx, 0U,
                                 wideDeltaUb_, deltaGm);
        } else if (op == 18U && hasNextPairDelta && !nextPairIsOdd) {
            AcquirePostV2CastUb();
            ComputePairDeltaHalf(nextPairDelta.tokBase1, nextPairDelta.n2_1, wRow, wRowExt, subBlockIdx, 1U,
                                 wideDeltaUb_, deltaGm);
        }
    }

    // 8) Defer dK_1 consumption to next tile's V1->V2 idle window (UB mode) or next tile (L2 mode).
    if (dk1ToUb || pending.blk.flushDkv) {
        deferredDk1 = pending.dk1Item;
        hasDeferredDk1 = true;
    }
#endif /* __DAV_VEC__ */
}

// ------------------------------------------------------------------
// 1) Two-sided SWA / BAND contiguous-column deterministic loop
//    Supports arbitrary S >= 256 (aligned or non-128-aligned) and L >= 0, R >= 0 (WL + WR <= 6)
// ------------------------------------------------------------------
CATLASS_DEVICE
void RunTasksWideBand(uint32_t coreIdx, uint32_t subBlockIdx)
{
    constexpr uint64_t D = 256ULL;
    constexpr uint64_t TILE_ELEMS = 128ULL * D;
    const uint32_t m = (qSeqlen_ + 127U) / 128U;
    const uint32_t tailRows = qSeqlen_ - (m - 1U) * 128U;
    const uint32_t WL = (static_cast<uint32_t>(tiling_->s1Token) + 127U) / 128U;
    const uint32_t WR = (static_cast<uint32_t>(tiling_->s2Token) + 127U) / 128U;
    const uint32_t W = detColumnRounds_; // == WL + WR
    const uint32_t cBegin = static_cast<uint32_t>(tiling_->tndCausalP1[coreIdx]);
    const uint32_t cEnd = static_cast<uint32_t>(tiling_->tndCausalP1[coreIdx + 1U]);
    const bool hasLeftSplit = (cBegin % m) != 0U;
    const bool hasRightSplit = (cEnd % m) != 0U;
    const bool hasAnySplit = tiling_->detDenseFirst != 0U;
    const uint32_t hFirst = cBegin / m;
    const uint32_t L0 = cBegin % m;
    const uint32_t R1 = cEnd % m;
    const uint32_t p1End = hasRightSplit ? (cEnd - W) : cEnd;

#ifdef __DAV_CUBE__
    BlockMmadSdP mm12(resource, Mm12L1Offset());
    BlockMmaddQKV mm345(resource, Mm12L1Offset());
    mm12.reserveSecondC = true;
    SetCubeEvents();
#endif
    AscendC::GlobalTensor<float> dummyDeltaGm;
    AscendC::GlobalTensor<DataType> dk0PrivBf16Gm = dk0PrivBf16Gm_;
    AscendC::GlobalTensor<DataType> dvPrivBf16Gm = dvPrivBf16Gm_;
    uint64_t deltaTags[8];
    for (uint32_t t = 0U; t < 8U; ++t) {
        deltaTags[t] = ~0ULL;
    }
#ifdef __DAV_VEC__
    SetVecEvents();
#endif
    coreIdxBn2s2_ = coreIdx;
    uint64_t taskId = 0;
    uint32_t colCounter = 0;
    uint32_t cubeColIdx = 0;
    bool cubeDk1Pending = false;
    bool hasPending = false;
    bool hasDeferredDk1 = false;
    bool ktResident = false;
    bool vtResident = false;
    bool qPrefetched = false;
    WidePending pending{};
    WideDk1Item deferredDk1{};
    WideDqSpreadItem dqSpread{};
    WidePairDqItem dummyPairDq{};

    const uint32_t phaseCount = hasAnySplit ? 2U : 1U;
    for (uint32_t phase = 0U; phase < phaseCount; ++phase) {
        const bool phase2 = (phase == 1U);
        const uint32_t colStart = phase2 ? p1End : cBegin;
        const uint32_t colStop = phase2 ? (hasRightSplit ? cEnd : p1End) : p1End;
        for (uint32_t gCol = colStart; gCol < colStop; ++gCol) {
            const uint32_t head = gCol / m;
            const uint32_t j = gCol % m;
            const uint32_t batch = head / kvHeadNum_;
            const uint32_t n2 = head % kvHeadNum_;
            const uint32_t rowBegin = (j > WR) ? (j - WR) : 0U;
            const uint32_t rowEnd = (j + WL + 1U < m) ? (j + WL + 1U) : m;
            const uint32_t skvExt = (j + 1U == m) ? tailRows : 128U;
            const uint64_t batchTokBase = static_cast<uint64_t>(batch) * qSeqlen_;
            const uint64_t colTokStart = batchTokBase + static_cast<uint64_t>(j) * 128ULL;
            const uint64_t kvOff = (colTokStart * kvHeadNum_ + n2) * D;
            const uint32_t dkBuf = colCounter & 1U;

            const bool castRing = (j >= WR) && (phase2 || !(hasLeftSplit && head == hFirst && j < L0 + W));
            const uint32_t ringCastRow = (j >= WR) ? (j - WR) : 0U;
            const uint32_t ringCastExt = (ringCastRow + 1U == m) ? tailRows : 128U;
            const uint64_t ringCastTok = batchTokBase + static_cast<uint64_t>(ringCastRow) * 128ULL;
            const uint64_t ringCastOff =
                (static_cast<uint64_t>(coreIdx) * 8ULL + ((static_cast<uint64_t>(head) * m + ringCastRow) & 7ULL)) *
                TILE_ELEMS;

            const uint32_t boundCount = (phase2 && j + 1U == R1) ? W : 0U;
            const uint32_t boundBaseRow = (phase2 && j + 1U == R1) ? (R1 - WR) : 0U;
            const uint64_t boundBaseTok = batchTokBase + static_cast<uint64_t>(boundBaseRow) * 128ULL;
            const uint32_t tailRingCnt = (j + 1U == m && WR > 0U) ? WR : 0U;
            const uint32_t tailRingBase = (tailRingCnt != 0U) ? (m - WR) : 0U;

            for (uint32_t i = rowBegin; i < rowEnd; ++i) {
                const uint32_t sqExt = (i + 1U == m) ? tailRows : 128U;
                WidePending cur{};
                cur.blk.blockId = taskId;
                cur.blk.taskId = taskId;
                cur.blk.batchIdx = batch;
                cur.blk.n2Idx = n2;
                cur.blk.groupIdx = 0;
                cur.blk.s1BlockIdx = i;
                cur.blk.s2BlockIdx = j;
                cur.blk.s1Start = i * 128U;
                cur.blk.s2Start = j * 128U;
                cur.blk.curBatchS1 = cur.blk.curBatchS2 = qSeqlen_;
                cur.blk.s1Extend = sqExt;
                cur.blk.s2Extend = skvExt;
                cur.blk.firstHalfRealS1 = (sqExt + 1U) / 2U;
                cur.blk.totalS1Start = batchTokBase + cur.blk.s1Start;
                cur.blk.totalS2Start = colTokStart;
                cur.blk.qOffset = cur.blk.doutOffset = (cur.blk.totalS1Start * kvHeadNum_ + n2) * D;
                cur.blk.kOffset = cur.blk.vOffset = kvOff;
                cur.blk.loadKv = (i == rowBegin);
                cur.blk.initDkv = (i == rowBegin);
                cur.blk.flushDkv = (i + 1U == rowEnd);
                cur.blk.detParity = 0;
                cur.blk.detBufNum = 1;

                const bool leftBound = !phase2 && hasLeftSplit && head == hFirst && i < L0 + WL;
                const bool rightBound = phase2 && (i + WR >= R1);
                cur.dqUseBoundary = leftBound || rightBound;
                if (leftBound) {
                    cur.dqOffset = (static_cast<uint64_t>(coreIdx) * W + (i + WR - L0)) * TILE_ELEMS;
                    cur.blk.atomicDq = (j != L0);
                } else if (rightBound) {
                    cur.dqOffset = (static_cast<uint64_t>(coreIdx + 1U) * W + (i + WR - R1)) * TILE_ELEMS;
                    cur.blk.atomicDq = true;
                } else {
                    cur.dqOffset =
                        (static_cast<uint64_t>(coreIdx) * 8ULL + ((static_cast<uint64_t>(head) * m + i) & 7ULL)) *
                        TILE_ELEMS;
                    cur.blk.atomicDq = !(j == 0U || i == j + WL);
                }
                const uint32_t dkvSlot = coreIdx * 2U + dkBuf;
                cur.dkvBf16Slot = dkvSlot;
                cur.dkSlot = dkvSlot;
                cur.enAtomicDk1 = (i != rowBegin);
                cur.fixBarrierBefore = false;
                cur.fixBarrierAfter = !cur.blk.flushDkv;
                cur.useInlineDelta = true;
                cur.deltaRowTag = static_cast<uint64_t>(head) * m + i;
                cur.deltaSlot = static_cast<uint32_t>(cur.deltaRowTag & 7ULL);
                if (i + 1U == rowEnd && j + 1U + WL < m && gCol + 1U < colStop) {
                    const uint32_t pRow = j + 1U + WL;
                    const uint64_t pTag = static_cast<uint64_t>(head) * m + pRow;
                    cur.prefetchNextDelta = true;
                    cur.prefetchDeltaN2 = n2;
                    cur.prefetchDeltaTok = batchTokBase + static_cast<uint64_t>(pRow) * 128ULL;
                    cur.prefetchDeltaExtend = (pRow + 1U == m) ? tailRows : 128U;
                    cur.prefetchDeltaTag = pTag;
                    cur.prefetchDeltaSlot = static_cast<uint32_t>(pTag & 7ULL);
                }

                cur.dk1Item.totalS2Start = colTokStart;
                cur.dk1Item.n2Idx = n2;
                cur.dk1Item.dkBuf = dkBuf;
                cur.dk1Item.s2Extend = skvExt;
                cur.dk1Item.initDkv = cur.blk.initDkv;
                cur.dk1Item.flushDkv = cur.blk.flushDkv;
                cur.dk1Item.castDq = castRing;
                cur.dk1Item.dqTotalStart = ringCastTok;
                cur.dk1Item.dqSrcOffset = ringCastOff;
                cur.dk1Item.dqExtend = ringCastExt;
                cur.dk1Item.castBoundaryCount = boundCount;
                cur.dk1Item.boundaryBaseRow = boundBaseRow;
                cur.dk1Item.boundaryBaseToken = boundBaseTok;
                cur.dk1Item.boundaryBaseSlot = static_cast<uint64_t>(coreIdx + 1U) * W;
                cur.dk1Item.tailRingCount = tailRingCnt;
                cur.dk1Item.tailRingBaseRow = tailRingBase;
                cur.dk1Item.tailRingHead = head;
                cur.dk1Item.tailRingBatchTok = batchTokBase;

                const bool hasNextSameCol = (i + 1U < rowEnd);
                const uint64_t nextQOff = cur.blk.qOffset + static_cast<uint64_t>(kvHeadNum_) * 128ULL * D;
                const uint32_t nextSqExt = (i + 2U == m) ? tailRows : 128U;

                if (!hasPending) {
#ifdef __DAV_CUBE__
                    if (cur.blk.loadKv) {
                        if (ktResident) {
                            mm12.ReleaseResidentKT();
                        }
                        if (vtResident) {
                            mm12.ReleaseResidentVT();
                        }
                        ktResident = true;
                        vtResident = true;
                    }
                    ProcessC1Stage(cur.blk, mm12, true, false, false);
                    if (hasNextSameCol) {
                        PrefetchWideQ(nextQOff, nextSqExt, static_cast<uint32_t>((taskId + 1ULL) & 1ULL), mm12);
                        qPrefetched = true;
                    }
                    ProcessC2Stage(cur.blk, mm12, true, false, true);
#endif
                } else if (!pending.blk.flushDkv) {
#ifdef __DAV_CUBE__
                    ProcessC1Stage(cur.blk, mm12, !qPrefetched, false, false);
                    qPrefetched = false;
                    PrefetchWideDY(cur.blk, mm12);
#endif
                    FinishWidePending(pending, coreIdx, subBlockIdx, m, tailRows, true, false, true, false, cur.blk,
                                      false, 0U, false, 0U, cubeColIdx, cubeDk1Pending, hasDeferredDk1, deferredDk1,
                                      dqSpread, deltaTags, dummyPairDq, dummyPairDq, false, false, dummyPairDq,
                                      dummyDeltaGm, dk0PrivBf16Gm, dvPrivBf16Gm
#ifdef __DAV_CUBE__
                                      ,
                                      mm12, mm345
#endif
                    );
                    hasPending = false;
#ifdef __DAV_CUBE__
                    if (hasNextSameCol) {
                        PrefetchWideQ(nextQOff, nextSqExt, static_cast<uint32_t>((taskId + 1ULL) & 1ULL), mm12);
                        qPrefetched = true;
                    }
                    ProcessC2Stage(cur.blk, mm12, false, false, false);
#endif
                } else {
                    // pending is colEnd, cur is colStart: keep l1KT resident for pending's dQ_0/dQ_1!
#ifdef __DAV_CUBE__
                    if (!qPrefetched) {
                        PrefetchWideQ(cur.blk.qOffset, cur.blk.s1Extend, static_cast<uint32_t>(taskId & 1ULL), mm12);
                    }
                    qPrefetched = false;
                    PrefetchWideDY(cur.blk, mm12);
#endif
                    FinishWidePending(pending, coreIdx, subBlockIdx, m, tailRows, true, false, true, true, cur.blk,
                                      false, 0U, false, 0U, cubeColIdx, cubeDk1Pending, hasDeferredDk1, deferredDk1,
                                      dqSpread, deltaTags, dummyPairDq, dummyPairDq, false, false, dummyPairDq,
                                      dummyDeltaGm, dk0PrivBf16Gm, dvPrivBf16Gm
#ifdef __DAV_CUBE__
                                      ,
                                      mm12, mm345
#endif
                    );
                    hasPending = false;
#ifdef __DAV_CUBE__
                    ProcessC1Stage(cur.blk, mm12, false, false, true);
                    if (hasNextSameCol) {
                        PrefetchWideQ(nextQOff, nextSqExt, static_cast<uint32_t>((taskId + 1ULL) & 1ULL), mm12);
                        qPrefetched = true;
                    }
                    ProcessC2Stage(cur.blk, mm12, false, false, true);
#endif
                }
                pending = cur;
                hasPending = true;
                ++taskId;
            }
            ++colCounter;
        }
        if (!phase2 && hasAnySplit) {
            if (hasPending) {
                FinishWidePending(pending, coreIdx, subBlockIdx, m, tailRows, hasRightSplit, false, true, false,
                                  pending.blk, false, 0U, false, 0U, cubeColIdx, cubeDk1Pending, hasDeferredDk1,
                                  deferredDk1, dqSpread, deltaTags, dummyPairDq, dummyPairDq, false, false, dummyPairDq,
                                  dummyDeltaGm, dk0PrivBf16Gm, dvPrivBf16Gm
#ifdef __DAV_CUBE__
                                  ,
                                  mm12, mm345
#endif
                );
                hasPending = false;
            }
#ifdef __DAV_VEC__
            if (hasDeferredDk1) {
                FlushWideCastDk(deferredDk1, coreIdx, subBlockIdx, m, tailRows, dqSpread, dk0PrivBf16Gm, dvPrivBf16Gm);
                hasDeferredDk1 = false;
            }
#endif
#ifdef __DAV_CUBE__
            AscendC::CrossCoreSetFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(SYNC_DQ_ROUND_FLAG[0]);
            AscendC::CrossCoreWaitFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(SYNC_DQ_ROUND_FLAG[0]);
#endif
        }
    }
    if (hasPending) {
        FinishWidePending(pending, coreIdx, subBlockIdx, m, tailRows, false, false, true, false, pending.blk, false, 0U,
                          false, 0U, cubeColIdx, cubeDk1Pending, hasDeferredDk1, deferredDk1, dqSpread, deltaTags,
                          dummyPairDq, dummyPairDq, false, false, dummyPairDq, dummyDeltaGm, dk0PrivBf16Gm, dvPrivBf16Gm
#ifdef __DAV_CUBE__
                          ,
                          mm12, mm345
#endif
        );
        hasPending = false;
    }
#ifdef __DAV_VEC__
    if (hasDeferredDk1) {
        FlushWideCastDk(deferredDk1, coreIdx, subBlockIdx, m, tailRows, dqSpread, dk0PrivBf16Gm, dvPrivBf16Gm);
        hasDeferredDk1 = false;
    }
    DrainDqSpread(dqSpread, coreIdx, subBlockIdx, m, tailRows, /*compactUb=*/false, dk0PrivBf16Gm, dvPrivBf16Gm);
    AscendC::PipeBarrier<PIPE_MTE3>();
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
    WaitVecEvents();
#endif
#ifdef __DAV_CUBE__
    const uint32_t tailDrains = (cubeColIdx >= 2U) ? 2U : cubeColIdx;
    for (uint32_t d = 0U; d < tailDrains; ++d) {
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V5_TO_C34_FLAG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V5_TO_C34_FLAG + V0_V1_FLAG_ID_OFFSET);
    }
    if (ktResident) {
        mm12.ReleaseResidentKT();
    }
    if (vtResident) {
        mm12.ReleaseResidentVT();
    }
    WaitCubeEvents();
#endif
}

// ------------------------------------------------------------------
// 2) Generalized paired / self-folded causal loop
//    Supports arbitrary S >= 256 (aligned or non-128-aligned) and any B*H >= 1 (even or odd)
// ------------------------------------------------------------------
CATLASS_DEVICE
void RunTasksWidePairCausal(uint32_t coreIdx, uint32_t subBlockIdx)
{
    constexpr uint64_t D = 256ULL;
    constexpr uint64_t TILE_ELEMS = 128ULL * D;
    const uint32_t m = detColumnRounds_;
    const uint32_t tailRows = qSeqlen_ - (m - 1U) * 128U;
    const uint32_t numGroups = (tiling_->detDenseFirst > 0U) ? tiling_->detDenseFirst : 1U;
    const uint32_t groupCols = coreNum_ / numGroups;
    const uint32_t groupIdx = coreIdx / groupCols;
    const uint32_t localCoreIdx = coreIdx % groupCols;
    const uint32_t totalHeads = batchNum_ * kvHeadNum_;
    const uint32_t numFullPairs = totalHeads / 2U;
    const bool hasOddHead = (totalHeads & 1U) != 0U;
    const uint32_t totalSlots = numFullPairs + (hasOddHead ? 1U : 0U);
    const uint32_t numSlots = totalSlots / numGroups;
    const uint32_t maxColsNeed = (totalHeads == 1U) ? ((m + 1U) / 2U) : m;
    const uint32_t waves = (maxColsNeed + groupCols - 1U) / groupCols;
    const uint32_t pairLen = waves * (m + 1U);
    const bool dblPairDq = (tiling_->detBufNum == 2U);
    const bool overlapHead0Cast = !dblPairDq && (m >= groupCols + 2U);
    const bool overlapNextDelta = !dblPairDq && (m >= groupCols + 12U);
    const bool dk1ToUb = true;
    const uint64_t pairDqElems = 2ULL * m * TILE_ELEMS;
    const uint64_t groupDqBase = static_cast<uint64_t>(groupIdx) * (dblPairDq ? 2ULL : 1ULL) * pairDqElems;

#ifdef __DAV_CUBE__
    BlockMmadSdP mm12(resource, Mm12L1Offset());
    BlockMmaddQKV mm345(resource, Mm12L1Offset());
    mm12.reserveSecondC = true;
    SetCubeEvents();
#endif
#ifdef __DAV_VEC__
    SetVecEvents();
    if (numSlots > 0U) {
        const bool initIsOdd = hasOddHead && (groupIdx == numFullPairs);
        const uint32_t initHead0 = 2U * groupIdx;
        const uint32_t initHead1 = initIsOdd ? initHead0 : (initHead0 + 1U);
        const uint32_t b0 = initHead0 / kvHeadNum_;
        const uint32_t h0 = initHead0 % kvHeadNum_;
        const uint32_t b1 = initHead1 / kvHeadNum_;
        const uint32_t h1 = initHead1 % kvHeadNum_;
        ComputePairDeltaRows(static_cast<uint64_t>(b0) * qSeqlen_, h0, static_cast<uint64_t>(b1) * qSeqlen_, h1,
                             localCoreIdx, subBlockIdx, m, tailRows, groupCols, initIsOdd, wideDeltaUb_, wideDeltaGm_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
    }
#endif
    if (numSlots > 0U) {
        AscendC::SyncAll<false>();
    }

    uint64_t dummyTags[1] = {~0ULL};
    AscendC::GlobalTensor<DataType> dk0PrivBf16Gm = dk0PrivBf16Gm_;
    AscendC::GlobalTensor<DataType> dvPrivBf16Gm = dvPrivBf16Gm_;
    coreIdxBn2s2_ = coreIdx;
    uint64_t taskId = 0;
    uint64_t globalStep = 0;
    uint32_t colCounter = 0;
    uint32_t cubeColIdx = 0;
    bool cubeDk1Pending = false;
    bool hasPending = false;
    bool hasDeferredDk1 = false;
    bool ktResident = false;
    bool vtResident = false;
    bool qPrefetched = false;
    WidePending pending{};
    WideDk1Item deferredDk1{};
    WideDqSpreadItem dqSpread{};
    WidePairDqItem prevPairDq{};
    WidePairDqItem curPairDq{};
    WidePairDqItem nextPairDelta{};

    for (uint32_t u = 0U; u < numSlots; ++u) {
        const uint32_t slotGlobalIdx = u * numGroups + groupIdx;
        const bool isOddSlot = hasOddHead && (slotGlobalIdx == numFullPairs);
        const uint32_t head0 = 2U * slotGlobalIdx;
        const uint32_t head1 = isOddSlot ? head0 : (head0 + 1U);
        const uint32_t batch0 = head0 / kvHeadNum_;
        const uint32_t n2_0 = head0 % kvHeadNum_;
        const uint32_t batch1 = head1 / kvHeadNum_;
        const uint32_t n2_1 = head1 % kvHeadNum_;
        const uint64_t tokBase0 = static_cast<uint64_t>(batch0) * qSeqlen_;
        const uint64_t tokBase1 = static_cast<uint64_t>(batch1) * qSeqlen_;
        const uint64_t dqBufBase = groupDqBase + (dblPairDq ? static_cast<uint64_t>(u & 1U) * pairDqElems : 0ULL);
        prevPairDq = curPairDq;
        curPairDq = {tokBase0, tokBase1, n2_0, n2_1, dqBufBase};

        const uint32_t colLimit = isOddSlot ? ((m + 1U) / 2U) : m;
        const uint32_t secondColLimit = isOddSlot ? (m / 2U) : m;
        const uint32_t jMaxW0 = ((colLimit < groupCols) ? colLimit : groupCols) - 1U;
        const bool slotOverlapHead0 = !isOddSlot && overlapHead0Cast;

        const bool hasNextPair = (u + 1U < numSlots);
        const uint32_t nextSlotGlobalIdx = (u + 1U) * numGroups + groupIdx;
        const bool nextSlotIsOdd = hasNextPair && hasOddHead && (nextSlotGlobalIdx == numFullPairs);
        if (hasNextPair) {
            const uint32_t nh0 = 2U * nextSlotGlobalIdx;
            const uint32_t nh1 = nextSlotIsOdd ? nh0 : (nh0 + 1U);
            nextPairDelta = {static_cast<uint64_t>(nh0 / kvHeadNum_) * qSeqlen_,
                             static_cast<uint64_t>(nh1 / kvHeadNum_) * qSeqlen_,
                             static_cast<uint32_t>(nh0 % kvHeadNum_), static_cast<uint32_t>(nh1 % kvHeadNum_), 0ULL};
        }

        uint32_t pairStep = 0U;
        if (!dblPairDq) {
            colCounter = 0U;
        }

        for (uint32_t w = 0U; w < waves; ++w) {
            const uint32_t j = w * groupCols + localCoreIdx;
            if (j >= colLimit) {
                for (uint32_t r = 0U; r <= m; ++r) {
                    if (hasPending) {
                        const bool waitFence = (pairStep >= 2U);
                        const uint16_t waitFlag = SYNC_DQ_ROUND_FLAG[(pairStep - 2U) & 1U];
                        const uint16_t setFlag = SYNC_DQ_ROUND_FLAG[(pairStep - 1U) & 1U];
                        FinishWidePending(pending, localCoreIdx, subBlockIdx, m, tailRows, hasNextPair, dk1ToUb, false,
                                          false, pending.blk, waitFence, waitFlag, true, setFlag, cubeColIdx,
                                          cubeDk1Pending, hasDeferredDk1, deferredDk1, dqSpread, dummyTags, prevPairDq,
                                          curPairDq, hasNextPair && overlapNextDelta, nextSlotIsOdd, nextPairDelta,
                                          wideDeltaGm_, dk0PrivBf16Gm, dvPrivBf16Gm
#ifdef __DAV_CUBE__
                                          ,
                                          mm12, mm345
#endif
                        );
                        hasPending = false;
                    } else {
#ifdef __DAV_CUBE__
                        if (pairStep >= 2U) {
                            AscendC::CrossCoreWaitFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(
                                SYNC_DQ_ROUND_FLAG[(pairStep - 2U) & 1U]);
                        }
                        if (pairStep >= 1U) {
                            AscendC::CrossCoreSetFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(
                                SYNC_DQ_ROUND_FLAG[(pairStep - 1U) & 1U]);
                        }
#endif
                    }
                    ++pairStep;
                    ++globalStep;
                }
                continue;
            }
            const uint32_t col0Height = m - j;
            const uint32_t dkBuf0 = colCounter & 1U;
            const uint32_t dkBuf1 = (colCounter + 1U) & 1U;
            const uint64_t colTok0 = tokBase0 + static_cast<uint64_t>(j) * 128ULL;
            const uint64_t kvOff0 = (colTok0 * kvHeadNum_ + n2_0) * D;
            const uint32_t skvExt0 = (j + 1U == m) ? tailRows : 128U;
            const uint32_t j1 = m - 1U - j;
            const uint64_t colTok1 = tokBase1 + static_cast<uint64_t>(j1) * 128ULL;
            const uint64_t kvOff1 = (colTok1 * kvHeadNum_ + n2_1) * D;
            const uint32_t skvExt1 = (j1 + 1U == m) ? tailRows : 128U;

            for (uint32_t r = 0U; r <= m; ++r) {
                const uint32_t pairTileIdx = w * (m + 1U) + r;
                const bool second = (r >= col0Height);
                if (second && j >= secondColLimit) {
                    // Self-folded odd head with odd m: middle column j == m/2 has no distinct second column.
                    if (hasPending) {
                        const bool waitFence = (pairStep >= 2U);
                        const uint16_t waitFlag = SYNC_DQ_ROUND_FLAG[(pairStep - 2U) & 1U];
                        const uint16_t setFlag = SYNC_DQ_ROUND_FLAG[(pairStep - 1U) & 1U];
                        FinishWidePending(pending, localCoreIdx, subBlockIdx, m, tailRows, hasNextPair, dk1ToUb, false,
                                          false, pending.blk, waitFence, waitFlag, true, setFlag, cubeColIdx,
                                          cubeDk1Pending, hasDeferredDk1, deferredDk1, dqSpread, dummyTags, prevPairDq,
                                          curPairDq, hasNextPair && overlapNextDelta, nextSlotIsOdd, nextPairDelta,
                                          wideDeltaGm_, dk0PrivBf16Gm, dvPrivBf16Gm
#ifdef __DAV_CUBE__
                                          ,
                                          mm12, mm345
#endif
                        );
                        hasPending = false;
                    } else {
#ifdef __DAV_CUBE__
                        if (pairStep >= 2U) {
                            AscendC::CrossCoreWaitFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(
                                SYNC_DQ_ROUND_FLAG[(pairStep - 2U) & 1U]);
                        }
                        if (pairStep >= 1U) {
                            AscendC::CrossCoreSetFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(
                                SYNC_DQ_ROUND_FLAG[(pairStep - 1U) & 1U]);
                        }
#endif
                    }
                    ++pairStep;
                    ++globalStep;
                    continue;
                }

                WidePending cur{};
                cur.blk.blockId = taskId;
                cur.blk.taskId = taskId;
                cur.blk.groupIdx = 0;
                cur.blk.curBatchS1 = cur.blk.curBatchS2 = qSeqlen_;
                cur.blk.detParity = 0;
                cur.blk.detBufNum = 1;
                cur.dqUseBoundary = false;
                cur.fixBarrierBefore = false;
                cur.fixBarrierAfter = false;
                cur.useInlineDelta = false;
                cur.pairWaveRow = j;
                if (dblPairDq) {
                    cur.cubeSignalPrevPairDq = (u > 0U && pairTileIdx == 0U);
                    if (u > 0U && pairTileIdx >= 1U && pairTileIdx <= 4U) {
                        cur.pairVecOp = static_cast<uint8_t>(pairTileIdx);
                    } else if (pairTileIdx >= 5U && pairTileIdx <= 8U) {
                        cur.pairVecOp = static_cast<uint8_t>(pairTileIdx);
                    }
                    cur.cubeWaitPrevPairDq = (pairTileIdx + 2U == pairLen);
                } else {
                    const uint32_t waveCastSig = groupCols;
                    cur.cubeSignalPrevPairDq = slotOverlapHead0 && (r == waveCastSig);
                    if (slotOverlapHead0 && r == waveCastSig + 1U) {
                        cur.pairVecOp = 11U;
                    } else if (slotOverlapHead0 && r == waveCastSig + 2U) {
                        cur.pairVecOp = 12U;
                    } else if (overlapNextDelta && hasNextPair && r >= waveCastSig + 8U && r <= waveCastSig + 11U) {
                        cur.pairVecOp = static_cast<uint8_t>(15U + (r - (waveCastSig + 8U)));
                    }
                }

                uint32_t nextSqExt = 128U;
                if (!second) {
                    const uint32_t row = j + r;
                    const uint32_t sqExt = (row + 1U == m) ? tailRows : 128U;
                    cur.blk.batchIdx = batch0;
                    cur.blk.n2Idx = n2_0;
                    cur.blk.s1BlockIdx = row;
                    cur.blk.s2BlockIdx = j;
                    cur.blk.s1Start = row * 128U;
                    cur.blk.s2Start = j * 128U;
                    cur.blk.s1Extend = sqExt;
                    cur.blk.s2Extend = skvExt0;
                    cur.blk.firstHalfRealS1 = (sqExt + 1U) / 2U;
                    cur.blk.totalS1Start = tokBase0 + cur.blk.s1Start;
                    cur.blk.totalS2Start = colTok0;
                    cur.blk.qOffset = cur.blk.doutOffset = (cur.blk.totalS1Start * kvHeadNum_ + n2_0) * D;
                    cur.blk.kOffset = cur.blk.vOffset = kvOff0;
                    cur.blk.loadKv = (r == 0U);
                    cur.blk.initDkv = (r == 0U);
                    cur.blk.flushDkv = (r + 1U == col0Height);
                    cur.blk.atomicDq = !(w == 0U && (j == jMaxW0 || j == row));
                    cur.dqOffset = dqBufBase + static_cast<uint64_t>(row) * TILE_ELEMS;
                    cur.dkSlot = coreIdx * 2U + dkBuf0;
                    cur.enAtomicDk1 = (r != 0U);
                    cur.dk1Item.totalS2Start = colTok0;
                    cur.dk1Item.n2Idx = n2_0;
                    cur.dk1Item.dkBuf = dkBuf0;
                    cur.dk1Item.s2Extend = skvExt0;
                    nextSqExt = (row + 2U == m) ? tailRows : 128U;
                } else {
                    const uint32_t localRow = r - col0Height;
                    const uint32_t row = 2U * m - 1U - j - r;
                    const uint32_t sqExt = (row + 1U == m) ? tailRows : 128U;
                    const uint32_t waveLastJ = ((m - 1U - row) / groupCols) * groupCols + (groupCols - 1U);
                    const uint32_t jFirst = (waveLastJ < secondColLimit) ? waveLastJ : (secondColLimit - 1U);
                    cur.blk.batchIdx = batch1;
                    cur.blk.n2Idx = n2_1;
                    cur.blk.s1BlockIdx = row;
                    cur.blk.s2BlockIdx = j1;
                    cur.blk.s1Start = row * 128U;
                    cur.blk.s2Start = j1 * 128U;
                    cur.blk.s1Extend = sqExt;
                    cur.blk.s2Extend = skvExt1;
                    cur.blk.firstHalfRealS1 = (sqExt + 1U) / 2U;
                    cur.blk.totalS1Start = tokBase1 + cur.blk.s1Start;
                    cur.blk.totalS2Start = colTok1;
                    cur.blk.qOffset = cur.blk.doutOffset = (cur.blk.totalS1Start * kvHeadNum_ + n2_1) * D;
                    cur.blk.kOffset = cur.blk.vOffset = kvOff1;
                    cur.blk.loadKv = (localRow == 0U);
                    cur.blk.initDkv = (localRow == 0U);
                    cur.blk.flushDkv = (r == m);
                    cur.blk.atomicDq = (j != jFirst);
                    cur.dqOffset = dqBufBase + static_cast<uint64_t>(m + row) * TILE_ELEMS;
                    cur.dkSlot = coreIdx * 2U + dkBuf1;
                    cur.enAtomicDk1 = (localRow != 0U);
                    cur.dk1Item.totalS2Start = colTok1;
                    cur.dk1Item.n2Idx = n2_1;
                    cur.dk1Item.dkBuf = dkBuf1;
                    cur.dk1Item.s2Extend = skvExt1;
                    nextSqExt = 128U;
                }
                cur.dk1Item.initDkv = cur.blk.initDkv;
                cur.dk1Item.flushDkv = cur.blk.flushDkv;
                cur.dk1Item.castDq = false;
                cur.dk1Item.castBoundaryCount = 0U;
                cur.dk1Item.tailRingCount = 0U;

                const bool hasNextSameCol = !cur.blk.flushDkv;
                const uint64_t qRowStride = static_cast<uint64_t>(kvHeadNum_) * 128ULL * D;
                const uint64_t nextQOff = second ? (cur.blk.qOffset - qRowStride) : (cur.blk.qOffset + qRowStride);

                if (!hasPending) {
#ifdef __DAV_CUBE__
                    if (cur.blk.loadKv) {
                        if (ktResident) {
                            mm12.ReleaseResidentKT();
                        }
                        if (vtResident) {
                            mm12.ReleaseResidentVT();
                        }
                        ktResident = true;
                        vtResident = true;
                    }
                    ProcessC1Stage(cur.blk, mm12, true, false, false);
                    if (hasNextSameCol) {
                        PrefetchWideQ(nextQOff, nextSqExt, static_cast<uint32_t>((taskId + 1ULL) & 1ULL), mm12);
                        qPrefetched = true;
                    }
                    ProcessC2Stage(cur.blk, mm12, true, false, true);
#endif
                } else if (!pending.blk.flushDkv) {
                    const uint64_t stepIdx = dblPairDq ? globalStep : static_cast<uint64_t>(pairStep);
                    const bool waitFence = (stepIdx >= 2ULL);
                    const uint16_t waitFlag = SYNC_DQ_ROUND_FLAG[(stepIdx - 2ULL) & 1ULL];
                    const uint16_t setFlag = SYNC_DQ_ROUND_FLAG[(stepIdx - 1ULL) & 1ULL];
#ifdef __DAV_CUBE__
                    ProcessC1Stage(cur.blk, mm12, !qPrefetched, false, false);
                    qPrefetched = false;
                    PrefetchWideDY(cur.blk, mm12);
#endif
                    FinishWidePending(pending, localCoreIdx, subBlockIdx, m, tailRows, true, dk1ToUb, false, false,
                                      cur.blk, waitFence, waitFlag, true, setFlag, cubeColIdx, cubeDk1Pending,
                                      hasDeferredDk1, deferredDk1, dqSpread, dummyTags, prevPairDq, curPairDq,
                                      hasNextPair && (dblPairDq || overlapNextDelta), nextSlotIsOdd, nextPairDelta,
                                      wideDeltaGm_, dk0PrivBf16Gm, dvPrivBf16Gm
#ifdef __DAV_CUBE__
                                      ,
                                      mm12, mm345
#endif
                    );
                    hasPending = false;
#ifdef __DAV_CUBE__
                    if (hasNextSameCol) {
                        PrefetchWideQ(nextQOff, nextSqExt, static_cast<uint32_t>((taskId + 1ULL) & 1ULL), mm12);
                        qPrefetched = true;
                    }
                    ProcessC2Stage(cur.blk, mm12, false, false, false);
#endif
                } else {
                    const uint64_t stepIdx = dblPairDq ? globalStep : static_cast<uint64_t>(pairStep);
                    const bool waitFence = (stepIdx >= 2ULL);
                    const uint16_t waitFlag = SYNC_DQ_ROUND_FLAG[(stepIdx - 2ULL) & 1ULL];
                    const uint16_t setFlag = SYNC_DQ_ROUND_FLAG[(stepIdx - 1ULL) & 1ULL];
#ifdef __DAV_CUBE__
                    if (!qPrefetched) {
                        PrefetchWideQ(cur.blk.qOffset, cur.blk.s1Extend, static_cast<uint32_t>(taskId & 1ULL), mm12);
                    }
                    qPrefetched = false;
                    PrefetchWideDY(cur.blk, mm12);
#endif
                    FinishWidePending(pending, localCoreIdx, subBlockIdx, m, tailRows, true, dk1ToUb, false, true,
                                      cur.blk, waitFence, waitFlag, true, setFlag, cubeColIdx, cubeDk1Pending,
                                      hasDeferredDk1, deferredDk1, dqSpread, dummyTags, prevPairDq, curPairDq,
                                      hasNextPair && (dblPairDq || overlapNextDelta), nextSlotIsOdd, nextPairDelta,
                                      wideDeltaGm_, dk0PrivBf16Gm, dvPrivBf16Gm
#ifdef __DAV_CUBE__
                                      ,
                                      mm12, mm345
#endif
                    );
                    hasPending = false;
#ifdef __DAV_CUBE__
                    ProcessC1Stage(cur.blk, mm12, false, false, true);
                    if (hasNextSameCol) {
                        PrefetchWideQ(nextQOff, nextSqExt, static_cast<uint32_t>((taskId + 1ULL) & 1ULL), mm12);
                        qPrefetched = true;
                    }
                    ProcessC2Stage(cur.blk, mm12, false, false, true);
#endif
                }
                pending = cur;
                hasPending = true;
                ++taskId;
                ++pairStep;
                ++globalStep;
            }
            colCounter += 2U;
        }

        if (!dblPairDq) {
            const bool morePairs = (u + 1U < numSlots);
            if (hasPending) {
                const bool waitFence = (pairStep >= 2U);
                const uint16_t waitFlag = SYNC_DQ_ROUND_FLAG[(pairStep - 2U) & 1U];
                const uint16_t setFlag = SYNC_DQ_ROUND_FLAG[(pairStep - 1U) & 1U];
                FinishWidePending(pending, localCoreIdx, subBlockIdx, m, tailRows, morePairs, true, false, false,
                                  pending.blk, waitFence, waitFlag, true, setFlag, cubeColIdx, cubeDk1Pending,
                                  hasDeferredDk1, deferredDk1, dqSpread, dummyTags, prevPairDq, curPairDq,
                                  morePairs && overlapNextDelta, nextSlotIsOdd, nextPairDelta, wideDeltaGm_,
                                  dk0PrivBf16Gm, dvPrivBf16Gm
#ifdef __DAV_CUBE__
                                  ,
                                  mm12, mm345
#endif
                );
                hasPending = false;
#ifdef __DAV_CUBE__
                AscendC::CrossCoreWaitFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(setFlag);
#endif
            } else if (pairStep >= 1U) {
#ifdef __DAV_CUBE__
                if (pairStep >= 2U) {
                    AscendC::CrossCoreWaitFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(SYNC_DQ_ROUND_FLAG[(pairStep - 2U) & 1U]);
                }
                const uint16_t setFlag = SYNC_DQ_ROUND_FLAG[(pairStep - 1U) & 1U];
                AscendC::CrossCoreSetFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(setFlag);
                AscendC::CrossCoreWaitFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(setFlag);
#endif
            }
#ifdef __DAV_VEC__
            if (hasDeferredDk1) {
                AccumWideDk1UbStep(deferredDk1, subBlockIdx);
                if (deferredDk1.flushDkv) {
                    FlushDk1UbPostV2(deferredDk1, coreIdx, subBlockIdx, m, tailRows, false, dqSpread, dk0PrivBf16Gm,
                                     dvPrivBf16Gm);
                }
                hasDeferredDk1 = false;
            }
            AscendC::PipeBarrier<PIPE_MTE3>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
#endif
#ifdef __DAV_CUBE__
            if (cubeDk1Pending) {
                AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V5_TO_C34_FLAG);
                AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V5_TO_C34_FLAG + V0_V1_FLAG_ID_OFFSET);
                cubeDk1Pending = false;
            }
#endif
            AscendC::SyncAll<false>();
#ifdef __DAV_VEC__
            AcquirePostV2CastUb();
            if (isOddSlot) {
                CastOddHeadDqRows(curPairDq, localCoreIdx, subBlockIdx, m, tailRows, groupCols);
            } else {
                CastPairDqRows(curPairDq, localCoreIdx, subBlockIdx, m, tailRows, groupCols,
                               /*head1Only=*/slotOverlapHead0);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(dSVWaitMte3Pong);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(lseMte2WaitVPong);
            AscendC::PipeBarrier<PIPE_MTE3>();
            if (morePairs && !overlapNextDelta) {
                ComputePairDeltaRows(nextPairDelta.tokBase0, nextPairDelta.n2_0, nextPairDelta.tokBase1,
                                     nextPairDelta.n2_1, localCoreIdx, subBlockIdx, m, tailRows, groupCols,
                                     nextSlotIsOdd, wideDeltaUb_, wideDeltaGm_);
            }
            AscendC::PipeBarrier<PIPE_MTE3>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
#endif
            if (morePairs) {
                AscendC::SyncAll<false>();
            }
        }
    }

    if (dblPairDq) {
        if (hasPending) {
            const bool waitFence = (globalStep >= 2ULL);
            const uint16_t waitFlag = SYNC_DQ_ROUND_FLAG[(globalStep - 2ULL) & 1ULL];
            const uint16_t setFlag = SYNC_DQ_ROUND_FLAG[(globalStep - 1ULL) & 1ULL];
            FinishWidePending(pending, localCoreIdx, subBlockIdx, m, tailRows, false, true, false, false, pending.blk,
                              waitFence, waitFlag, true, setFlag, cubeColIdx, cubeDk1Pending, hasDeferredDk1,
                              deferredDk1, dqSpread, dummyTags, prevPairDq, curPairDq, false, false, nextPairDelta,
                              wideDeltaGm_, dk0PrivBf16Gm, dvPrivBf16Gm
#ifdef __DAV_CUBE__
                              ,
                              mm12, mm345
#endif
            );
            hasPending = false;
#ifdef __DAV_CUBE__
            AscendC::CrossCoreWaitFlag<DETER_FIX_SYNC_MODE, PIPE_FIX>(setFlag);
            AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C5_TO_V6_FLAG);
            AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C5_TO_V6_FLAG + V0_V1_FLAG_ID_OFFSET);
#endif
        }
#ifdef __DAV_VEC__
        if (hasDeferredDk1) {
            AccumWideDk1UbStep(deferredDk1, subBlockIdx);
            if (deferredDk1.flushDkv) {
                FlushDk1UbPostV2(deferredDk1, coreIdx, subBlockIdx, m, tailRows, false, dqSpread, dk0PrivBf16Gm,
                                 dvPrivBf16Gm);
            }
            hasDeferredDk1 = false;
        }
        DrainDqSpread(dqSpread, coreIdx, subBlockIdx, m, tailRows, /*compactUb=*/true, dk0PrivBf16Gm, dvPrivBf16Gm);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_C5_TO_V6_FLAG);
        AcquirePostV2CastUb();
        CastPairDqRows(curPairDq, localCoreIdx, subBlockIdx, m, tailRows, groupCols, /*head1Only=*/false);
        ReleasePostV2CastUb();
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_V6_TO_C5_FLAG);
#endif
#ifdef __DAV_CUBE__
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V6_TO_C5_FLAG);
        AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V6_TO_C5_FLAG + V0_V1_FLAG_ID_OFFSET);
        if (cubeDk1Pending) {
            AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V5_TO_C34_FLAG);
            AscendC::CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V5_TO_C34_FLAG + V0_V1_FLAG_ID_OFFSET);
            cubeDk1Pending = false;
        }
#endif
    }
#ifdef __DAV_VEC__
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(castMte3ToMte2_);
    WaitVecEvents();
#endif
#ifdef __DAV_CUBE__
    if (ktResident) {
        mm12.ReleaseResidentKT();
    }
    if (vtResident) {
        mm12.ReleaseResidentVT();
    }
    WaitCubeEvents();
#endif
}

CATLASS_DEVICE
void RunTasksWideDetTnd(uint32_t coreIdx, uint32_t subBlockIdx)
{
    if (detKind_ == fag_det::KIND_BAND_COLUMN) {
        RunTasksWideBand(coreIdx, subBlockIdx);
    } else {
        RunTasksWidePairCausal(coreIdx, subBlockIdx);
    }
}
#endif /* FAG_WIDE_DET_TND_KERNEL */
