#pragma once

#include "fag_tiling_abi.h"
#include <cstddef>

namespace fag_aicpu {
constexpr uint32_t MAX_BATCH = 512;
enum class Status : int32_t {
    Ok,
    InvalidBatch,
    InvalidStart,
    NonMonotonic,
    AboveMax,
    AbovePacked,
    TilingFailed,
    PackedMismatch,
    InvalidUsedQ,
    InvalidUsedK,
};

// Success flag and launch choices share one int32 with the validation error.
constexpr int32_t PLAN_READY = 1 << 8;
constexpr int32_t PLAN_KIND_MASK = 7;
constexpr int32_t PLAN_SINGLE_VEC = 1 << 3;
constexpr int32_t PLAN_D512 = 1 << 4;
constexpr int32_t PLAN_NO_DK_WORKSPACE = 1 << 5;
constexpr int32_t PLAN_CACHE_HIT = 1 << 6;
constexpr int32_t PLAN_NO_DV_WORKSPACE = 1 << 7;

struct Args {
    FAGTiling950::FAGInfo info{};
    uint64_t qPrefixes;
    uint64_t kPrefixes;
    uint64_t usedQ;
    uint64_t usedK;
    uint64_t output;
    uint32_t directDkv;
    uint32_t validateOnly;
    uint32_t asyncGeneric;
    uint32_t exactPacked;
    uint32_t cacheEnabled;
    FagInputStrides inputStrides;
    uint32_t wideDvCompatible;
    uint32_t wideDvNonAliased;
    uint32_t tinyVector;
    uint64_t baseWorkspace;
    uint64_t dkWorkspace;
    uint64_t dvWorkspace;
};

inline uint64_t WorkspaceSize(const Args& args, int32_t plan)
{
    return args.baseWorkspace + ((plan & PLAN_NO_DK_WORKSPACE) ? 0 : args.dkWorkspace) +
           ((plan & PLAN_NO_DV_WORKSPACE) ? 0 : args.dvWorkspace);
}

struct Result {
    FAGTiling950::FAGTilingData tiling;
    int32_t status;
};
struct CachedResult {
    Result result;
    Args key;
    int64_t qLengths[MAX_BATCH];
    int64_t kLengths[MAX_BATCH];
    int32_t readyState;
};
static_assert(offsetof(CachedResult, result) == 0);
static_assert(std::is_trivially_copyable_v<Args>);
static_assert(std::is_standard_layout_v<Result>);
static_assert(offsetof(Result, tiling) == 0);
} // namespace fag_aicpu
