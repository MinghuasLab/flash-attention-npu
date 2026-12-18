// Copyright (c) 2026, Minghua Shen.

#pragma once

#include <cstdint>

namespace fa_tree_mask {
struct BatchRange {
    uint32_t first;
    uint32_t last;
};

// Fixed splits skip empty KV batches. Each active core takes the gap before
// its first scheduled batch. Only the last active core takes the trailing gap.
// Adjacent cores can split the same batch, so never advance the original start.
template <typename TilingPtr>
#ifdef __CCE__
__forceinline__[host, aicore]
#else
inline
#endif
    BatchRange IncludeEmptyBatches(TilingPtr tiling, uint32_t coreIdx, uint32_t start, uint32_t end)
{
    const uint32_t afterPrevious =
        coreIdx == 0U ? 0U : static_cast<uint32_t>(tiling->coreInfo[coreIdx - 1U].endBIdx) + 1U;
    return {afterPrevious < start ? afterPrevious : start,
            coreIdx + 1U == tiling->needCoreNum ? tiling->batch - 1U : end};
}
} // namespace fa_tree_mask
