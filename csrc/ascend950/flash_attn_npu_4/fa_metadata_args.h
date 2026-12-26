// Copyright (c) 2026, Minghua Shen.

#ifndef CSRC_ASCEND950_FLASH_ATTN_NPU_4_FA_METADATA_ARGS_H
#define CSRC_ASCEND950_FLASH_ATTN_NPU_4_FA_METADATA_ARGS_H

#include <cstdint>
#include <type_traits>
#include "tilingdata.h"

static_assert(std::is_trivially_copyable<FAInferStaticTilingData>::value, "static tiling must be trivially copyable");
static_assert(std::is_standard_layout<FAInferStaticTilingData>::value, "static tiling must have a stable layout");
static_assert(sizeof(FAInferStaticTilingData) == 5976, "static metadata ABI changed; update Python fake size");
static_assert(std::is_trivially_copyable<FAInferRuntimeData>::value, "runtime tiling must be trivially copyable");
static_assert(std::is_standard_layout<FAInferRuntimeData>::value, "runtime tiling must have a stable layout");
static_assert(sizeof(FAInferRuntimeData) == 48, "runtime tiling ABI changed");
namespace fa_metadata {
// Scheduler metadata contains only tiling. Forward visibility uses Q/K positions.
inline uint64_t TilingOffset(bool /*has_mask*/)
{
    return 0;
}
inline uint64_t MetadataBytes(bool /*has_mask*/)
{
    return sizeof(FAInferStaticTilingData);
}
constexpr uint64_t WORKSPACE_BLOCK_SIZE_DB = uint64_t(128) * 512;
constexpr uint32_t PRELAUNCH_NUM = 3;
inline uint64_t Mm1OutSize(uint64_t n)
{
    return n * WORKSPACE_BLOCK_SIZE_DB * 4 * PRELAUNCH_NUM;
}
inline uint64_t SmOnlineOutSize(uint64_t n)
{
    return n * WORKSPACE_BLOCK_SIZE_DB * 2 * PRELAUNCH_NUM;
}
inline uint64_t Mm2OutSize(uint64_t n)
{
    return n * WORKSPACE_BLOCK_SIZE_DB * 4 * PRELAUNCH_NUM;
}
inline uint64_t UpdateOutSize(uint64_t n)
{
    return n * WORKSPACE_BLOCK_SIZE_DB * 4 * PRELAUNCH_NUM;
}
inline uint64_t WorkSpaceSize(uint64_t n)
{
    return Mm1OutSize(n) + SmOnlineOutSize(n) + Mm2OutSize(n) + UpdateOutSize(n);
}
} // namespace fa_metadata
struct FAMetadataArgs {
    // cuSeqlensQAddr: physical Q offsets [batch+1], also used to derive lengths when hasSequsedQ == 0
    // seqlensQAddr:   per-batch *used* Q lengths [batch] (used when hasSequsedQ != 0)
    uint64_t cuSeqlensQAddr, seqlensQAddr, seqlensKAddr, metaOutAddr;
    // Physical KV offsets for the current launch, independent of the KV length encoding.
    uint64_t cuSeqlensKAddr;
    uint32_t batch, numHeads, numHeadsK, embeddingSize, embeddingSizeV;
    uint32_t maxQSeqlen;
    uint32_t maskType, blockDim, isVarlen, isVarlenKv, numSplits;
    uint32_t hasSequsedQ;
    uint32_t quantMode;
    uint32_t layout;
    uint32_t pagedCacheFlag;
    uint64_t l2Bytes;
    int64_t windowSizeLeft, windowSizeRight;
    // Auto-scheduled FP16/BF16 forward also writes its private runtime data.
    uint64_t runtimeAddr;
    FAInferRuntimeData runtime;
};

// CPU-computed launch payload. AICPU writes only this small, private runtime
// buffer; reusable static metadata is neither read nor modified.
struct FARuntimeArgs {
    uint64_t runtimeAddr;
    FAInferRuntimeData runtime;
};
#endif
