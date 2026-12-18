// Copyright (c) 2026, Minghua Shen.
#pragma once

#include "kernel_operator.h"

namespace fa3_mask {

// TND stores cumulative offsets. Paged KV stores one length per request.
template <class Length, bool Paged = false>
struct SequenceLength {
    AscendC::GlobalTensor<int32_t> actual;
    AscendC::GlobalTensor<int32_t> used;
    bool hasUsed;

    __aicore__ inline SequenceLength(GM_ADDR lengths, GM_ADDR seqUsed) : hasUsed(seqUsed != nullptr)
    {
        actual.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths));
        used.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(seqUsed));
    }

    __aicore__ inline Length Physical(uint32_t batch)
    {
        if constexpr (Paged) {
            return static_cast<Length>(actual.GetValue(batch));
        }
        return static_cast<Length>(actual.GetValue(batch + 1) - actual.GetValue(batch));
    }

    // seqused limits attention without changing the packed region offsets.
    __aicore__ inline Length Used(uint32_t batch)
    {
        if (hasUsed) {
            return static_cast<Length>(used.GetValue(batch));
        }
        return Physical(batch);
    }
};

} // namespace fa3_mask
