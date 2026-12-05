// Copyright (c) 2026, Minghua Shen.

#ifndef FLASH_ATTN_NPU_910_FWD_CORE_START_H
#define FLASH_ATTN_NPU_910_FWD_CORE_START_H

#include <cstdint>

namespace fa_forward {
inline constexpr uint32_t MAX_CORE_STARTS = 64;

struct CoreStart {
    uint32_t batch;
    uint32_t beginTask;
    uint32_t endTask;
};

// The initial task index is the core index. Batches with zero tasks publish no entries.
inline void RecordCoreStarts(CoreStart (&starts)[MAX_CORE_STARTS], uint32_t blockDim, uint32_t& nextCore,
                            uint32_t batch, uint32_t beginTask, uint32_t endTask)
{
    while (nextCore < blockDim && nextCore < MAX_CORE_STARTS && nextCore < endTask) {
        starts[nextCore++] = CoreStart{batch, beginTask, endTask};
    }
}
} // namespace fa_forward

#endif
