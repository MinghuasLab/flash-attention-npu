// Copyright (c) 2026, Minghua Shen.

#ifndef FLASH_ATTN_NPU_910_FWD_CORE_START_H
#define FLASH_ATTN_NPU_910_FWD_CORE_START_H

#include <cstdint>

namespace fa_forward {
inline constexpr uint32_t MAX_CORE_STARTS = 64;

inline constexpr uint32_t UNKNOWN_TOKEN_OFFSET = UINT32_MAX;

struct BatchStart {
    uint32_t qTokenOffset;
    uint32_t kvTokenOffset = UNKNOWN_TOKEN_OFFSET;
    uint32_t kvSeqlen = 0;
};

struct CoreStart {
    uint32_t batch;
    uint32_t beginTask;
    uint32_t endTask;
    uint32_t qSeqlen;
    BatchStart offsets;
};

// The initial task index is the core index. Batches with zero tasks publish no entries.
inline void RecordCoreStarts(CoreStart (&starts)[MAX_CORE_STARTS], uint32_t blockDim, uint32_t& nextCore,
                            uint32_t batch, uint32_t beginTask, uint32_t endTask, uint32_t qSeqlen,
                            BatchStart offsets)
{
    while (nextCore < blockDim && nextCore < MAX_CORE_STARTS && nextCore < endTask) {
        starts[nextCore++] = CoreStart{batch, beginTask, endTask, qSeqlen, offsets};
    }
}
} // namespace fa_forward

#endif
