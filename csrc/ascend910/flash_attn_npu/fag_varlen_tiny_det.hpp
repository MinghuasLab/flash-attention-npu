#pragma once

#include "kernel_operator.h"

namespace FAG {

// For packed MHA with one to four tokens per sequence, each task owns eight heads
// from one batch item and accumulates dQ, dK, and dV locally in FP32.
__aicore__ inline void TinyHeadDot(const AscendC::LocalTensor<float>& result, const AscendC::LocalTensor<float>& a,
                                   const AscendC::LocalTensor<float>& b, const AscendC::LocalTensor<float>& product,
                                   const AscendC::LocalTensor<float>& halves)
{
    AscendC::Mul(product, a, b, 1024);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(halves, product, product[64], 64, 8, {1, 1, 1, 8, 16, 16});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(result, halves, 64, 8, 1, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void TinyHeadAccumulate(const AscendC::LocalTensor<float>& output,
                                          const AscendC::LocalTensor<float>& input,
                                          const AscendC::LocalTensor<float>& factors,
                                          const AscendC::LocalTensor<float>& broadcast,
                                          const AscendC::LocalTensor<float>& temp)
{
    AscendC::Brcb(broadcast, factors, 1, {1, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(temp, input, broadcast, 64, 8, {1, 1, 0, 16, 16, 1});
    AscendC::Mul(temp[64], input[64], broadcast, 64, 8, {1, 1, 0, 16, 16, 1});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(output, output, temp, 1024);
    AscendC::PipeBarrier<PIPE_V>();
}

template <bool Causal>
__global__ __vector__ void FAGVarlenTinyDet(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR dout, GM_ADDR dqOut, GM_ADDR dkOut,
                                            GM_ADDR dvOut, uint32_t rows, uint32_t heads, uint32_t batch, float scale)
{
    using namespace AscendC;
    constexpr uint32_t HeadBlock = 8;
    constexpr uint32_t HeadDim = 128;
    constexpr uint32_t Width = HeadBlock * HeadDim;
    constexpr uint32_t MaxRows = 4;
    constexpr uint32_t InputCount = 4;
    constexpr uint32_t OutputCount = 3;
    constexpr uint32_t RawBytes = InputCount * MaxRows * Width * sizeof(bfloat16_t);
    constexpr uint32_t ValueBytes = (InputCount + OutputCount) * MaxRows * Width * sizeof(float);
    constexpr uint32_t ScratchCount = Width + Width / 2 + 64 + 2 * MaxRows * HeadBlock + 4 * HeadBlock;
    static_assert(RawBytes + ValueBytes + ScratchCount * sizeof(float) <= 192 * 1024);

    TPipe pipe;
    TBuf<> ub;
    pipe.InitBuffer(ub, RawBytes + ValueBytes + ScratchCount * sizeof(float));
    auto raw = ub.template GetWithOffset<bfloat16_t>(RawBytes / sizeof(bfloat16_t), 0);
    auto values = ub.template GetWithOffset<float>(ValueBytes / sizeof(float), RawBytes);
    auto scratch = ub.template GetWithOffset<float>(ScratchCount, RawBytes + ValueBytes);
    auto product = scratch;
    auto halves = scratch[Width];
    auto broadcast = scratch[Width + Width / 2];
    auto scores = broadcast[64];
    auto dp = scores[MaxRows * HeadBlock];
    auto peak = dp[MaxRows * HeadBlock];
    auto denominator = peak[HeadBlock];
    auto delta = denominator[HeadBlock];
    auto ds = delta[HeadBlock];

    GlobalTensor<bfloat16_t> in[InputCount], out[OutputCount];
    in[0].SetGlobalBuffer((__gm__ bfloat16_t*)q);
    in[1].SetGlobalBuffer((__gm__ bfloat16_t*)k);
    in[2].SetGlobalBuffer((__gm__ bfloat16_t*)v);
    in[3].SetGlobalBuffer((__gm__ bfloat16_t*)dout);
    out[0].SetGlobalBuffer((__gm__ bfloat16_t*)dqOut);
    out[1].SetGlobalBuffer((__gm__ bfloat16_t*)dkOut);
    out[2].SetGlobalBuffer((__gm__ bfloat16_t*)dvOut);

    const int64_t headBlocks = heads / HeadBlock;
    const int64_t stride = heads * HeadDim;
    const uint32_t elements = rows * Width;
    const event_t loadEvent = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    const event_t storeEvent = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    const event_t reuseEvent = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));

    for (int64_t block = GetBlockIdx(); block < batch * headBlocks; block += GetBlockNum()) {
        const int64_t gmBase = (block / headBlocks) * rows * stride + (block % headBlocks) * Width;
        for (uint32_t tensor = 0; tensor < InputCount; ++tensor) {
            for (uint32_t row = 0; row < rows; ++row) {
                DataCopy(raw[tensor * elements + row * Width], in[tensor][gmBase + row * stride], Width);
            }
        }
        SetFlag<HardEvent::MTE2_V>(loadEvent);
        WaitFlag<HardEvent::MTE2_V>(loadEvent);
        Cast(values, raw, RoundMode::CAST_NONE, InputCount * elements);
        auto dq = values[InputCount * elements];
        auto dk = dq[elements];
        auto dv = dk[elements];
        Duplicate(dq, 0.0f, OutputCount * elements);
        PipeBarrier<PIPE_V>();

        for (uint32_t qi = 0; qi < rows; ++qi) {
            const uint32_t keyCount = Causal ? qi + 1 : rows;
            auto query = values[qi * Width];
            auto dy = values[3 * elements + qi * Width];
            if (keyCount == 1) {
                // A single visible key has probability one and zero dS.
                Adds(dv, dy, 0.0f, Width);
                PipeBarrier<PIPE_V>();
                continue;
            }
            for (uint32_t kj = 0; kj < keyCount; ++kj) {
                auto score = scores[kj * HeadBlock];
                TinyHeadDot(score, query, values[elements + kj * Width], product, halves);
                TinyHeadDot(dp[kj * HeadBlock], dy, values[2 * elements + kj * Width], product, halves);
                Muls(score, score, scale, HeadBlock);
                PipeBarrier<PIPE_V>();
                if (kj == 0) {
                    Adds(peak, score, 0.0f, HeadBlock);
                } else {
                    Max(peak, peak, score, HeadBlock);
                }
                PipeBarrier<PIPE_V>();
            }
            Duplicate(denominator, 0.0f, HeadBlock);
            PipeBarrier<PIPE_V>();
            for (uint32_t kj = 0; kj < keyCount; ++kj) {
                auto prob = scores[kj * HeadBlock];
                Sub(prob, prob, peak, HeadBlock);
                PipeBarrier<PIPE_V>();
                Exp(prob, prob, HeadBlock);
                PipeBarrier<PIPE_V>();
                Add(denominator, denominator, prob, HeadBlock);
                PipeBarrier<PIPE_V>();
            }
            Duplicate(delta, 0.0f, HeadBlock);
            PipeBarrier<PIPE_V>();
            for (uint32_t kj = 0; kj < keyCount; ++kj) {
                auto prob = scores[kj * HeadBlock];
                Div(prob, prob, denominator, HeadBlock);
                PipeBarrier<PIPE_V>();
                Mul(ds, dp[kj * HeadBlock], prob, HeadBlock);
                PipeBarrier<PIPE_V>();
                Add(delta, delta, ds, HeadBlock);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t kj = 0; kj < keyCount; ++kj) {
                auto prob = scores[kj * HeadBlock];
                TinyHeadAccumulate(dv[kj * Width], dy, prob, broadcast, product);
                auto key = values[elements + kj * Width];
                Sub(ds, dp[kj * HeadBlock], delta, HeadBlock);
                PipeBarrier<PIPE_V>();
                Mul(ds, ds, prob, HeadBlock);
                PipeBarrier<PIPE_V>();
                TinyHeadAccumulate(dq[qi * Width], key, ds, broadcast, product);
                TinyHeadAccumulate(dk[kj * Width], query, ds, broadcast, product);
            }
        }

        Muls(dq, dq, scale, 2 * elements);
        PipeBarrier<PIPE_V>();
        Cast(raw, dq, RoundMode::CAST_RINT, OutputCount * elements);
        SetFlag<HardEvent::V_MTE3>(storeEvent);
        WaitFlag<HardEvent::V_MTE3>(storeEvent);
        for (uint32_t tensor = 0; tensor < OutputCount; ++tensor) {
            for (uint32_t row = 0; row < rows; ++row) {
                DataCopy(out[tensor][gmBase + row * stride], raw[tensor * elements + row * Width], Width);
            }
        }
        SetFlag<HardEvent::MTE3_MTE2>(reuseEvent);
        WaitFlag<HardEvent::MTE3_MTE2>(reuseEvent);
    }
    pipe.Destroy();
}

} // namespace FAG
