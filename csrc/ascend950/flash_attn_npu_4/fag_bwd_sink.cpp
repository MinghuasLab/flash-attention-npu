// Copyright (c) 2026, Minghua Shen.

// Standalone Ascend 950 (arch35) FA4 backward learnable-sink gradient kernel.
//
// For each query head h:
//   dsink[h] = -sum_{(b, i) valid} exp(sink[h] - lse[b, h, i]) * (dO[b, h, i] . O[b, h, i])
//
// Pass 0: Clear partial[qHeadNum, vectorCores] in parallel across AIVs.
// Pass 1: Each AIV owns a contiguous range of (head, token) work so every head
//         is visited once per AIV and written once into partial[head, aivId].
// Pass 2: Each AIV reduces partial[head, 0..vectorCores-1] in fixed ascending
//         index order into dsink[head], guaranteeing bit-exact determinism.

#include "fag_bwd_sink.hpp"

#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "kernel_operator.h"

namespace {

using ArchTag = Catlass::Arch::Ascend950;

constexpr uint32_t FP32_LANES = 64U;
constexpr uint32_t CLEAR_CHUNK = 256U;

#ifdef __DAV_VEC__

template <typename DataType, bool HAS_SECOND_CHUNK>
__simd_vf__ inline void ComputeDeltaVF(__ubuf__ DataType* dout, __ubuf__ DataType* out, __ubuf__ float* delta,
                                       uint32_t rows, uint32_t realD, uint32_t rowStride)
{
    using namespace AscendC::MicroAPI;
    RegTensor<DataType> doutPacked0, outPacked0;
    RegTensor<DataType> doutPacked1, outPacked1;
    RegTensor<float> doutEven, doutOdd, outEven, outOdd;
    RegTensor<float> productEven, productOdd, productSum;
    RegTensor<float> reduced0, reduced1, reduced, zero;
    UnalignReg storeState;
    MaskReg packedMask = CreateMask<DataType, MaskPattern::ALL>();
    MaskReg fullFp32Mask = CreateMask<float, MaskPattern::ALL>();
    constexpr static CastTrait b16ToFp32Even = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                AscendC::RoundMode::UNKNOWN};
    constexpr static CastTrait b16ToFp32Odd = {RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                               AscendC::RoundMode::UNKNOWN};
    Duplicate(zero, 0.0f);

    const uint32_t firstValid = HAS_SECOND_CHUNK ? 128U : realD;
    uint32_t firstPairs = (firstValid + 1U) / 2U;
    uint32_t firstOdd = firstValid / 2U;
    MaskReg firstPairMask = UpdateMask<float>(firstPairs);
    MaskReg firstOddMask = UpdateMask<float>(firstOdd);

    const uint32_t secondValid = HAS_SECOND_CHUNK ? (realD - 128U) : 0U;
    uint32_t secondPairs = (secondValid + 1U) / 2U;
    uint32_t secondOdd = secondValid / 2U;
    MaskReg secondPairMask = UpdateMask<float>(secondPairs);
    MaskReg secondOddMask = UpdateMask<float>(secondOdd);

    for (uint16_t row = 0; row < static_cast<uint16_t>(rows); ++row) {
        LoadAlign(doutPacked0, dout + row * rowStride);
        LoadAlign(outPacked0, out + row * rowStride);
        Cast<float, DataType, b16ToFp32Even>(doutEven, doutPacked0, packedMask);
        Cast<float, DataType, b16ToFp32Odd>(doutOdd, doutPacked0, packedMask);
        Cast<float, DataType, b16ToFp32Even>(outEven, outPacked0, packedMask);
        Cast<float, DataType, b16ToFp32Odd>(outOdd, outPacked0, packedMask);
        Mul(productEven, doutEven, outEven, firstPairMask);
        Mul(productOdd, doutOdd, outOdd, firstOddMask);
        Select(productOdd, productOdd, zero, firstOddMask);
        Add(productSum, productEven, productOdd, firstPairMask);
        Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(reduced0, productSum, firstPairMask);

        Duplicate(reduced1, 0.0f);
        if constexpr (HAS_SECOND_CHUNK) {
            LoadAlign(doutPacked1, dout + row * rowStride + 128U);
            LoadAlign(outPacked1, out + row * rowStride + 128U);
            Cast<float, DataType, b16ToFp32Even>(doutEven, doutPacked1, packedMask);
            Cast<float, DataType, b16ToFp32Odd>(doutOdd, doutPacked1, packedMask);
            Cast<float, DataType, b16ToFp32Even>(outEven, outPacked1, packedMask);
            Cast<float, DataType, b16ToFp32Odd>(outOdd, outPacked1, packedMask);
            Mul(productEven, doutEven, outEven, secondPairMask);
            Mul(productOdd, doutOdd, outOdd, secondOddMask);
            Select(productOdd, productOdd, zero, secondOddMask);
            Add(productSum, productEven, productOdd, secondPairMask);
            Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(reduced1, productSum, secondPairMask);
        }
        Add(reduced, reduced0, reduced1, fullFp32Mask);
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(delta, reduced, storeState, 1);
    }
    StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(delta, storeState, 0);
}

template <typename DataType, bool HAS_TAIL>
__simd_vf__ inline void ComputeDeltaLargeDVF(__ubuf__ DataType* dout, __ubuf__ DataType* out, __ubuf__ float* delta,
                                             uint32_t rows, uint32_t fullChunkCount, uint32_t tailElements,
                                             uint32_t rowStride)
{
    using namespace AscendC::MicroAPI;
    RegTensor<DataType> doutPacked, outPacked;
    RegTensor<float> doutEven, doutOdd, outEven, outOdd;
    RegTensor<float> productEven, productOdd, productSum;
    RegTensor<float> chunkReduced, reduced, zero;
    UnalignReg storeState;
    MaskReg packedMask = CreateMask<DataType, MaskPattern::ALL>();
    MaskReg fullFp32Mask = CreateMask<float, MaskPattern::ALL>();
    constexpr static CastTrait b16ToFp32Even = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                AscendC::RoundMode::UNKNOWN};
    constexpr static CastTrait b16ToFp32Odd = {RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                               AscendC::RoundMode::UNKNOWN};
    Duplicate(zero, 0.0f);

    uint32_t tailPairs = (tailElements + 1U) / 2U;
    uint32_t tailOdd = tailElements / 2U;
    MaskReg tailPairMask = UpdateMask<float>(tailPairs);
    MaskReg tailOddMask = UpdateMask<float>(tailOdd);

    for (uint16_t row = 0; row < static_cast<uint16_t>(rows); ++row) {
        Duplicate(reduced, 0.0f);
        for (uint32_t chunk = 0; chunk < fullChunkCount; ++chunk) {
            const uint32_t off = row * rowStride + chunk * 128U;
            LoadAlign(doutPacked, dout + off);
            LoadAlign(outPacked, out + off);
            Cast<float, DataType, b16ToFp32Even>(doutEven, doutPacked, packedMask);
            Cast<float, DataType, b16ToFp32Odd>(doutOdd, doutPacked, packedMask);
            Cast<float, DataType, b16ToFp32Even>(outEven, outPacked, packedMask);
            Cast<float, DataType, b16ToFp32Odd>(outOdd, outPacked, packedMask);
            Mul(productEven, doutEven, outEven, fullFp32Mask);
            Mul(productOdd, doutOdd, outOdd, fullFp32Mask);
            Add(productSum, productEven, productOdd, fullFp32Mask);
            Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(chunkReduced, productSum, fullFp32Mask);
            Add(reduced, reduced, chunkReduced, fullFp32Mask);
        }
        if constexpr (HAS_TAIL) {
            const uint32_t off = row * rowStride + fullChunkCount * 128U;
            LoadAlign(doutPacked, dout + off);
            LoadAlign(outPacked, out + off);
            Cast<float, DataType, b16ToFp32Even>(doutEven, doutPacked, packedMask);
            Cast<float, DataType, b16ToFp32Odd>(doutOdd, doutPacked, packedMask);
            Cast<float, DataType, b16ToFp32Even>(outEven, outPacked, packedMask);
            Cast<float, DataType, b16ToFp32Odd>(outOdd, outPacked, packedMask);
            Mul(productEven, doutEven, outEven, tailPairMask);
            Mul(productOdd, doutOdd, outOdd, tailOddMask);
            Select(productOdd, productOdd, zero, tailOddMask);
            Add(productSum, productEven, productOdd, tailPairMask);
            Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(chunkReduced, productSum, tailPairMask);
            Add(reduced, reduced, chunkReduced, fullFp32Mask);
        }
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(delta, reduced, storeState, 1);
    }
    StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(delta, storeState, 0);
}

__simd_vf__ inline void AccumSinkChunkVF(__ubuf__ float* accUb, __ubuf__ float* deltaUb, __ubuf__ float* lseUb,
                                         uint32_t rows, float sinkVal)
{
    using namespace AscendC::MicroAPI;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    uint32_t rowCount = rows;
    MaskReg rowMask = (rows == FP32_LANES) ? all : UpdateMask<float>(rowCount);
    uint32_t oneLane = 1U;
    MaskReg maskOne = UpdateMask<float>(oneLane);

    RegTensor<float> sinkV, lseV, deltaV, probV, prodV, reduced, accV;
    Duplicate(sinkV, sinkVal);
    LoadAlign(lseV, lseUb);
    LoadAlign(deltaV, deltaUb);
    ExpSub(probV, sinkV, lseV, rowMask);
    Mul(prodV, probV, deltaV, rowMask);
    Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(reduced, prodV, rowMask);
    LoadAlign(accV, accUb);
    Sub(accV, accV, reduced, maskOne);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(accUb, accV, maskOne);
}

__simd_vf__ inline void SumPartialsAccumVF(__ubuf__ float* accUb, __ubuf__ float* srcUb, uint32_t count)
{
    using namespace AscendC::MicroAPI;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    uint32_t oneLane = 1U;
    MaskReg maskOne = UpdateMask<float>(oneLane);

    RegTensor<float> accV, termV, reduced;
    LoadAlign(accV, accUb);
    for (uint32_t off = 0; off < count; off += FP32_LANES) {
        uint32_t remaining = count - off;
        MaskReg mask = (remaining >= FP32_LANES) ? all : UpdateMask<float>(remaining);
        LoadAlign(termV, srcUb + off);
        Reduce<ReduceType::SUM, float, float, MaskMergeMode::ZEROING>(reduced, termV, mask);
        Add(accV, accV, reduced, maskOne);
    }
    StoreAlign<float, StoreDist::DIST_NORM_B32>(accUb, accV, maskOne);
}

template <typename DataType>
__aicore__ inline void ProcessSinkChunk(AscendC::LocalTensor<DataType>& doutUb, AscendC::LocalTensor<DataType>& outUb,
                                        AscendC::LocalTensor<float>& lseUb, AscendC::LocalTensor<float>& deltaUb,
                                        AscendC::LocalTensor<float>& accUb, AscendC::GlobalTensor<DataType>& gDout,
                                        AscendC::GlobalTensor<DataType>& gOut, AscendC::GlobalTensor<float>& gLse,
                                        uint64_t doOffset, uint64_t outOffset, uint64_t lseOffset, uint32_t rows,
                                        uint32_t realD, uint32_t alignedD, uint64_t doutSeqStride,
                                        uint64_t outSeqStride, float sinkVal)
{
    const uint32_t doGapBytes =
        (rows > 1U && doutSeqStride >= realD) ? static_cast<uint32_t>((doutSeqStride - realD) * sizeof(DataType)) : 0U;
    const uint32_t outGapBytes =
        (rows > 1U && outSeqStride >= realD) ? static_cast<uint32_t>((outSeqStride - realD) * sizeof(DataType)) : 0U;
    AscendC::DataCopyExtParams doCopy{static_cast<uint16_t>(rows), static_cast<uint32_t>(realD * sizeof(DataType)),
                                      doGapBytes, 0U, 0U};
    AscendC::DataCopyExtParams outCopy{static_cast<uint16_t>(rows), static_cast<uint32_t>(realD * sizeof(DataType)),
                                       outGapBytes, 0U, 0U};
    AscendC::DataCopyExtParams lseCopy{1U, static_cast<uint32_t>(rows * sizeof(float)), 0U, 0U, 0U};
    AscendC::DataCopyPadExtParams<DataType> padDtype{false, 0U, 0U, 0U};
    AscendC::DataCopyPadExtParams<float> padFloat{false, 0U, 0U, 0U};

    AscendC::DataCopyPad(doutUb, gDout[doOffset], doCopy, padDtype);
    AscendC::DataCopyPad(outUb, gOut[outOffset], outCopy, padDtype);
    AscendC::DataCopyPad(lseUb, gLse[lseOffset], lseCopy, padFloat);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    auto* doutPtr = reinterpret_cast<__ubuf__ DataType*>(doutUb.GetPhyAddr());
    auto* outPtr = reinterpret_cast<__ubuf__ DataType*>(outUb.GetPhyAddr());
    auto* deltaPtr = reinterpret_cast<__ubuf__ float*>(deltaUb.GetPhyAddr());
    auto* lsePtr = reinterpret_cast<__ubuf__ float*>(lseUb.GetPhyAddr());
    auto* accPtr = reinterpret_cast<__ubuf__ float*>(accUb.GetPhyAddr());

    if (realD > 256U) {
        const uint32_t fullChunks = realD / 128U;
        const uint32_t tail = realD % 128U;
        if (tail == 0U) {
            ComputeDeltaLargeDVF<DataType, false>(doutPtr, outPtr, deltaPtr, rows, fullChunks, 0U, alignedD);
        } else {
            ComputeDeltaLargeDVF<DataType, true>(doutPtr, outPtr, deltaPtr, rows, fullChunks, tail, alignedD);
        }
    } else if (realD > 128U) {
        ComputeDeltaVF<DataType, true>(doutPtr, outPtr, deltaPtr, rows, realD, alignedD);
    } else {
        ComputeDeltaVF<DataType, false>(doutPtr, outPtr, deltaPtr, rows, realD, alignedD);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AccumSinkChunkVF(accPtr, deltaPtr, lsePtr, rows, sinkVal);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
}

__aicore__ inline void FlushHeadPartial(AscendC::GlobalTensor<float>& gPartial, AscendC::LocalTensor<float>& accUb,
                                        uint32_t aivId, uint32_t vectorCores, bool hasCurHead, uint64_t curHead)
{
    if (!hasCurHead) {
        return;
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopyExtParams store{1U, static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
    AscendC::DataCopyPad(gPartial[curHead * static_cast<uint64_t>(vectorCores) + aivId], accUb, store);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
}

__aicore__ inline void SwitchHeadAccum(AscendC::GlobalTensor<float>& gPartial, AscendC::GlobalTensor<float>& gSink,
                                       AscendC::LocalTensor<float>& accUb, uint32_t aivId, uint32_t vectorCores,
                                       bool& hasCurHead, uint64_t& curHead, float& curSink, uint64_t head)
{
    if (hasCurHead && curHead == head) {
        return;
    }
    FlushHeadPartial(gPartial, accUb, aivId, vectorCores, hasCurHead, curHead);
    AscendC::Duplicate(accUb, 0.0f, static_cast<int32_t>(FP32_LANES));
    AscendC::PipeBarrier<PIPE_V>();
    curHead = head;
    curSink = gSink.GetValue(head);
    hasCurHead = true;
}

#endif

template <typename DataType>
__schedmode__(1) CATLASS_GLOBAL
    void FagSinkGrad950(GM_ADDR dout, GM_ADDR out, GM_ADDR softmaxLse, GM_ADDR sink, GM_ADDR dsink, GM_ADDR partial,
                        GM_ADDR cuSeqlensQ, GM_ADDR sequsedQ, uint64_t batch, uint64_t qSeqlen, uint64_t totalQ,
                        uint64_t qHeadNum, uint64_t vHeadDim, uint64_t doutBatchStride, uint64_t doutSeqStride,
                        uint64_t doutHeadStride, uint64_t outBatchStride, uint64_t outSeqStride, uint64_t outHeadStride,
                        uint32_t isTnd)
{
#ifdef __DAV_VEC__
    Catlass::Arch::Resource<ArchTag> resource;
    AscendC::SetAtomicNone();
    AscendC::SetMaskNorm();
    AscendC::SetVectorMask<int8_t>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    const uint32_t aivId = AscendC::GetBlockIdx();
    const uint32_t vectorCores = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
    const uint32_t realD = static_cast<uint32_t>(vHeadDim);
    const uint32_t tileRows = realD > 256U ? 32U : 64U;
    const uint32_t alignedD = (realD + 15U) / 16U * 16U;

    const uint32_t doutBytes = tileRows * alignedD * static_cast<uint32_t>(sizeof(DataType)) + 256U;
    const uint32_t lseBytes = FP32_LANES * static_cast<uint32_t>(sizeof(float));
    const uint32_t deltaBytes = FP32_LANES * static_cast<uint32_t>(sizeof(float));
    const uint32_t regBytes = FP32_LANES * static_cast<uint32_t>(sizeof(float));
    uint32_t ubOff = 0U;
    auto doutUb = resource.ubBuf.template GetBufferByByte<DataType>(ubOff);
    ubOff += doutBytes;
    auto outUb = resource.ubBuf.template GetBufferByByte<DataType>(ubOff);
    ubOff += doutBytes;
    auto lseUb = resource.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += lseBytes;
    auto deltaUb = resource.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += deltaBytes;
    auto accUb = resource.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += regBytes;
    auto workUb = resource.ubBuf.template GetBufferByByte<float>(ubOff);
    ubOff += CLEAR_CHUNK * static_cast<uint32_t>(sizeof(float));
    auto outScalarUb = resource.ubBuf.template GetBufferByByte<float>(ubOff);

    AscendC::GlobalTensor<DataType> gDout, gOut;
    AscendC::GlobalTensor<float> gLse, gSink, gDsink, gPartial;
    AscendC::GlobalTensor<int32_t> gCuSeqlensQ, gSeqUsedQ;
    gDout.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(dout));
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(out));
    gLse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(softmaxLse));
    gSink.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sink));
    gDsink.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dsink));
    gPartial.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial));
    if (cuSeqlensQ != nullptr) {
        gCuSeqlensQ.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuSeqlensQ));
    }
    if (sequsedQ != nullptr) {
        gSeqUsedQ.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sequsedQ));
    }

    // Pass 0: Clear partial[qHeadNum, vectorCores] in parallel.
    const uint64_t totalPartial = qHeadNum * static_cast<uint64_t>(vectorCores);
    if (vectorCores > 0U && totalPartial > 0U) {
        const uint64_t perCoreClear = (totalPartial + vectorCores - 1U) / vectorCores;
        const uint64_t clearBegin = static_cast<uint64_t>(aivId) * perCoreClear;
        const uint64_t clearEnd =
            clearBegin < totalPartial
                ? (totalPartial - clearBegin < perCoreClear ? totalPartial : clearBegin + perCoreClear)
                : clearBegin;
        if (clearBegin < clearEnd) {
            AscendC::Duplicate(workUb, 0.0f, static_cast<int32_t>(CLEAR_CHUNK));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            for (uint64_t off = clearBegin; off < clearEnd; off += CLEAR_CHUNK) {
                const uint32_t count =
                    static_cast<uint32_t>(clearEnd - off < CLEAR_CHUNK ? clearEnd - off : CLEAR_CHUNK);
                AscendC::DataCopyExtParams copy{1U, count * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
                AscendC::DataCopyPad(gPartial[off], workUb, copy);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
    AscendC::SyncAll<false>();

#ifdef __DAV_VEC__
    bool hasCurHead = false;
    uint64_t curHead = 0U;
    float curSink = 0.0f;

    // Pass 1: Parallel per-head accumulation.
    if (vectorCores > 0U && qHeadNum > 0U && batch > 0U) {
        if (isTnd == 0U) {
            // BSND / BNSD: iterate (head, batch, seq) so each head is contiguous.
            const uint64_t rowsPerHead = batch * qSeqlen;
            const uint64_t totalRows = qHeadNum * rowsPerHead;
            const uint64_t perCore = (totalRows + vectorCores - 1U) / vectorCores;
            const uint64_t rangeBegin = static_cast<uint64_t>(aivId) * perCore;
            const uint64_t rangeEnd = rangeBegin < totalRows
                                          ? (totalRows - rangeBegin < perCore ? totalRows : rangeBegin + perCore)
                                          : rangeBegin;
            uint64_t pos = rangeBegin;
            while (pos < rangeEnd) {
                const uint64_t head = pos / rowsPerHead;
                const uint64_t inHead = pos - head * rowsPerHead;
                const uint64_t b = inHead / qSeqlen;
                const uint64_t s = inHead - b * qSeqlen;
                uint64_t avail = rangeEnd - pos;
                const uint64_t toSeqEnd = qSeqlen - s;
                if (toSeqEnd < avail) {
                    avail = toSeqEnd;
                }
                const uint32_t rows = static_cast<uint32_t>(avail < tileRows ? avail : tileRows);
                SwitchHeadAccum(gPartial, gSink, accUb, aivId, vectorCores, hasCurHead, curHead, curSink, head);
                const uint64_t doOffset = b * doutBatchStride + s * doutSeqStride + head * doutHeadStride;
                const uint64_t outOffset = b * outBatchStride + s * outSeqStride + head * outHeadStride;
                const uint64_t lseOffset = (b * qHeadNum + head) * qSeqlen + s;
                ProcessSinkChunk<DataType>(doutUb, outUb, lseUb, deltaUb, accUb, gDout, gOut, gLse, doOffset, outOffset,
                                           lseOffset, rows, realD, alignedD, doutSeqStride, outSeqStride, curSink);
                pos += rows;
            }
            FlushHeadPartial(gPartial, accUb, aivId, vectorCores, hasCurHead, curHead);
        } else if (sequsedQ == nullptr) {
            // Packed TND without seqused_q: valid tokens are [0, cu_seqlens_q[batch]).
            const uint64_t validTotalQ = static_cast<uint64_t>(gCuSeqlensQ.GetValue(batch));
            const uint64_t totalRows = qHeadNum * validTotalQ;
            const uint64_t perCore = (totalRows + vectorCores - 1U) / vectorCores;
            const uint64_t rangeBegin = static_cast<uint64_t>(aivId) * perCore;
            const uint64_t rangeEnd = rangeBegin < totalRows
                                          ? (totalRows - rangeBegin < perCore ? totalRows : rangeBegin + perCore)
                                          : rangeBegin;
            uint64_t pos = rangeBegin;
            while (pos < rangeEnd) {
                const uint64_t head = pos / validTotalQ;
                const uint64_t tok = pos - head * validTotalQ;
                uint64_t avail = rangeEnd - pos;
                const uint64_t toHeadEnd = validTotalQ - tok;
                if (toHeadEnd < avail) {
                    avail = toHeadEnd;
                }
                const uint32_t rows = static_cast<uint32_t>(avail < tileRows ? avail : tileRows);
                SwitchHeadAccum(gPartial, gSink, accUb, aivId, vectorCores, hasCurHead, curHead, curSink, head);
                const uint64_t doOffset = tok * doutSeqStride + head * doutHeadStride;
                const uint64_t outOffset = tok * outSeqStride + head * outHeadStride;
                const uint64_t lseOffset = head * totalQ + tok;
                ProcessSinkChunk<DataType>(doutUb, outUb, lseUb, deltaUb, accUb, gDout, gOut, gLse, doOffset, outOffset,
                                           lseOffset, rows, realD, alignedD, doutSeqStride, outSeqStride, curSink);
                pos += rows;
            }
            FlushHeadPartial(gPartial, accUb, aivId, vectorCores, hasCurHead, curHead);
        } else {
            // Packed TND with seqused_q: iterate (head, batch) pairs so padded tail
            // tokens [cu_q[b] + seqused_q[b], cu_q[b+1]) are skipped cleanly.
            const uint64_t totalPairs = qHeadNum * batch;
            const uint64_t perCore = (totalPairs + vectorCores - 1U) / vectorCores;
            const uint64_t pairBegin = static_cast<uint64_t>(aivId) * perCore;
            const uint64_t pairEnd = pairBegin < totalPairs
                                         ? (totalPairs - pairBegin < perCore ? totalPairs : pairBegin + perCore)
                                         : pairBegin;
            for (uint64_t pair = pairBegin; pair < pairEnd; ++pair) {
                const uint64_t head = pair / batch;
                const uint64_t b = pair - head * batch;
                const int32_t usedRaw = gSeqUsedQ.GetValue(b);
                if (usedRaw <= 0) {
                    continue;
                }
                const uint64_t segStart = static_cast<uint64_t>(gCuSeqlensQ.GetValue(b));
                const uint64_t segUsed = static_cast<uint64_t>(usedRaw);
                SwitchHeadAccum(gPartial, gSink, accUb, aivId, vectorCores, hasCurHead, curHead, curSink, head);
                for (uint64_t off = 0U; off < segUsed; off += tileRows) {
                    const uint32_t rows = static_cast<uint32_t>(segUsed - off < tileRows ? segUsed - off : tileRows);
                    const uint64_t tok = segStart + off;
                    const uint64_t doOffset = tok * doutSeqStride + head * doutHeadStride;
                    const uint64_t outOffset = tok * outSeqStride + head * outHeadStride;
                    const uint64_t lseOffset = head * totalQ + tok;
                    ProcessSinkChunk<DataType>(doutUb, outUb, lseUb, deltaUb, accUb, gDout, gOut, gLse, doOffset,
                                               outOffset, lseOffset, rows, realD, alignedD, doutSeqStride, outSeqStride,
                                               curSink);
                }
            }
            FlushHeadPartial(gPartial, accUb, aivId, vectorCores, hasCurHead, curHead);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
    AscendC::SyncAll<false>();

#ifdef __DAV_VEC__
    // Pass 2: Deterministic ascending reduction across all AIV partial slots.
    if (vectorCores > 0U) {
        AscendC::DataCopyPadExtParams<float> padFloat{false, 0U, 0U, 0U};
        for (uint64_t head = aivId; head < qHeadNum; head += vectorCores) {
            AscendC::Duplicate(outScalarUb, 0.0f, static_cast<int32_t>(FP32_LANES));
            AscendC::PipeBarrier<PIPE_V>();
            const uint64_t headPartialBase = head * static_cast<uint64_t>(vectorCores);
            for (uint32_t cOff = 0U; cOff < vectorCores; cOff += CLEAR_CHUNK) {
                const uint32_t count = vectorCores - cOff < CLEAR_CHUNK ? vectorCores - cOff : CLEAR_CHUNK;
                AscendC::DataCopyExtParams load{1U, count * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
                AscendC::DataCopyPad(workUb, gPartial[headPartialBase + cOff], load, padFloat);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                SumPartialsAccumVF(reinterpret_cast<__ubuf__ float*>(outScalarUb.GetPhyAddr()),
                                   reinterpret_cast<__ubuf__ float*>(workUb.GetPhyAddr()), count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopyExtParams store{1U, static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
            AscendC::DataCopyPad(gDsink[head], outScalarUb, store);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

} // namespace

namespace fag_bwd {

void launch_fag_sink_grad_950(const FagSinkLaunchArgs& a)
{
    if (a.isBf16 != 0U) {
        FagSinkGrad950<bfloat16_t><<<a.blockDim, nullptr, a.stream>>>(
            a.dout, a.out, a.softmaxLse, a.sink, a.dsink, a.partial, a.cuSeqlensQ, a.sequsedQ, a.batch, a.qSeqlen,
            a.totalQ, a.qHeadNum, a.vHeadDim, a.doutBatchStride, a.doutSeqStride, a.doutHeadStride, a.outBatchStride,
            a.outSeqStride, a.outHeadStride, a.isTnd);
    } else {
        FagSinkGrad950<half><<<a.blockDim, nullptr, a.stream>>>(
            a.dout, a.out, a.softmaxLse, a.sink, a.dsink, a.partial, a.cuSeqlensQ, a.sequsedQ, a.batch, a.qSeqlen,
            a.totalQ, a.qHeadNum, a.vHeadDim, a.doutBatchStride, a.doutSeqStride, a.doutHeadStride, a.outBatchStride,
            a.outSeqStride, a.outHeadStride, a.isTnd);
    }
}

} // namespace fag_bwd
