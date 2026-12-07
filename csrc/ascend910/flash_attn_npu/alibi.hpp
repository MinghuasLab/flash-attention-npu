/**
 * Copyright (c) 2026, Minghua Shen.
 */
#ifndef COMMON_ALIBI_BIAS_HPP
#define COMMON_ALIBI_BIAS_HPP

__aicore__ inline void RescaleBiasRow(AscendC::LocalTensor<float>& workUb, float slope, float preSlope, int32_t count)
{
    AscendC::Muls<float>(workUb, workUb, slope / preSlope, count);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void BuildAlibiBiasRow(AscendC::LocalTensor<float>& workUb, int64_t baseColIdx, float slope,
                                         int32_t count, AscendC::TEventID eventIdSToV, AscendC::TEventID eventIdVToS)
{
    AscendC::SetFlag<AscendC::HardEvent::V_S>(eventIdVToS);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(eventIdVToS);

    int n = 8; // FLOAT_PER_DATABLOCK，only use scalar operation for the first datablock
    for (int i = 0; i < n; i++) {
        workUb.SetValue(i, static_cast<float>(baseColIdx + i));
    }

    AscendC::SetFlag<AscendC::HardEvent::S_V>(eventIdSToV);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(eventIdSToV);

    while (n < count) {
        if (2 * n < count) {
            AscendC::Adds(workUb[n], workUb, static_cast<float>(n), n);
            AscendC::PipeBarrier<PIPE_V>();
            n *= 2;
        } else {
            AscendC::Adds(workUb[n], workUb, static_cast<float>(n), count - n);
            AscendC::PipeBarrier<PIPE_V>();
            break;
        }
    }

    // Build position differences before scaling. Adding already-scaled blocks
    // cancels rounded multiples of slope and leaves a nonzero bias on the
    // diagonal. Unscaled differences crossing zero are exact, so distance zero
    // remains zero after the single multiplication (including negative slopes).
    AscendC::Abs(workUb, workUb, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(workUb, workUb, slope, count);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void SubBiasToScoreRow(AscendC::LocalTensor<float>& scoreUb, uint32_t rowOff,
                                         AscendC::LocalTensor<float>& workUb, int32_t count)
{
    AscendC::Sub<float>(scoreUb[rowOff], scoreUb[rowOff], workUb, count);
    AscendC::PipeBarrier<PIPE_V>();
}

template <bool UseTPipe = true>
__aicore__ inline void ApplyAlibi(AscendC::LocalTensor<float>& scoreUb, uint32_t scoreOffset, uint32_t rowStride,
                                  uint32_t columnNum, int64_t absRowStart, uint32_t rowNumCurLoop, uint32_t qSBlockSize,
                                  int64_t qSBlockBaseIdx, int64_t qNBlockBaseIdx, int64_t alibiDiffS,
                                  AscendC::GlobalTensor<float>& slopesGm, int64_t slopesBatchOffset,
                                  AscendC::LocalTensor<float>& workUb, int64_t kvSStartIdx)
{
    if (rowNumCurLoop == 0 || columnNum == 0) {
        return;
    }

    // Reserve EVENT_ID2 for ALiBi S_V/V_S sync on TPipe-less ForwardResource910 cores;
    // TPipe-based callers (e.g. FAG backward) keep dynamic FetchEventID/ReleaseEventID.
    AscendC::TEventID eventIdSToV = EVENT_ID2;
    AscendC::TEventID eventIdVToS = EVENT_ID2;
    if constexpr (UseTPipe) {
        eventIdSToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V);
        eventIdVToS = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S);
    }

    for (uint32_t ri = 0; ri < rowNumCurLoop; ++ri) {
        int64_t absRow = absRowStart + static_cast<int64_t>(ri);
        int64_t qNIdx = qNBlockBaseIdx + absRow / qSBlockSize;
        float slope = slopesGm.GetValue(slopesBatchOffset + qNIdx);
        int64_t baseColIdx = kvSStartIdx - (alibiDiffS + qSBlockBaseIdx + (absRow % qSBlockSize));
        BuildAlibiBiasRow(workUb, baseColIdx, slope, columnNum, eventIdSToV, eventIdVToS);
        SubBiasToScoreRow(scoreUb, scoreOffset + ri * rowStride, workUb, columnNum);
    }

    if constexpr (UseTPipe) {
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::S_V>(eventIdSToV);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_S>(eventIdVToS);
    }
}

#endif
