// Copyright (c) 2026, Minghua Shen.
#ifndef FLASH_ATTN_FAG_MLA_TILING_DATA_HPP
#define FLASH_ATTN_FAG_MLA_TILING_DATA_HPP

#include <cstddef>
#include "fag_common.h"

namespace FAGTiling950 {

enum class MlaSchedule : uint32_t {
    KV_COLUMNS = 0, // BAND/BNSD masked fallback
    INTERLEAVED = 1,
    CAUSAL_SWIZZLE = 2,
    TND_CAUSAL_SWIZZLE = 3,
    TND_WEIGHTED_COLUMNS = 4,
};

// Host-selected MLA policy. Device code decodes tasks and executes this plan;
// it does not repeat shape/coverage proofs or query hardware capabilities.
struct MlaPlan {
    MlaSchedule schedule = MlaSchedule::KV_COLUMNS;
    uint32_t contiguousTasks = 0;
    uint32_t enableDenseOpt = 1;
    uint32_t enableTilePost = 1;
    uint32_t finishTile = 0;
    uint32_t ownDq = 0;
    uint32_t ownDkv = 0;
    uint32_t causalPairStride = 1;
    uint32_t localHeads = 0;
    uint64_t weightedTaskStarts[LEGACY_VARLEN_CORES + 1] = {};
};

// The common prefix is consumed by the existing pre/post and vector epilogues.
// Only MLA launches copy the extension; generic FAG keeps its original ABI.
struct MlaTilingData {
    FAGTilingData common{};
    MlaPlan plan{};
};

static_assert(std::is_standard_layout_v<MlaTilingData>);
static_assert(std::is_trivially_copyable_v<MlaTilingData>);
static_assert(offsetof(MlaTilingData, common) == 0);
static_assert(offsetof(MlaTilingData, plan) == sizeof(FAGTilingData));

} // namespace FAGTiling950
#endif
