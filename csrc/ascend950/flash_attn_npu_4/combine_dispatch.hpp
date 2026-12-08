// Copyright (c) 2026, Minghua Shen.

// Host-side ABI for the split-attention combine operator on Ascend 950.

#pragma once

#include <cstdint>
#include <cstddef>
#include <type_traits>

#include "acl/acl.h"

struct CombineLaunchArgs {
    aclrtStream aclStream{nullptr};
    uint64_t fftsAddr{0}; // unused on 950, kept for ABI parity with 910
    uint32_t launchBlockDim{0};

    uint32_t isDense{0};
    uint32_t writeLse{0};
    uint32_t numSplits{0};
    uint32_t batch{1};
    uint32_t seqlen{0};
    uint32_t numHeads{0};
    uint32_t headDim{0};
    uint32_t tileRows{0};

    uint8_t* outPartial{nullptr};
    uint8_t* lsePartial{nullptr};
    uint8_t* out{nullptr};
    uint8_t* lseOut{nullptr};
    uint8_t* virtualBatchIdx{nullptr};

    int64_t oSplit{0};
    int64_t oBatch{0};
    int64_t oSeq{0};
    int64_t oHead{0};

    int64_t lSplit{0};
    int64_t lBatch{0};
    int64_t lSeq{0};
    int64_t lHead{0};

    int64_t outBatch{0};
    int64_t outSeq{0};
    int64_t outHead{0};
    int64_t lseOutBatch{0};
    int64_t lseOutHead{0};
};

// Cross-frontend ABI guard: the host TU builds this struct and the ASC TU
// combine_kernel.cpp reads it; both toolchains compile this header, so the
// pinned offsets turn any layout divergence into a compile error instead of
// a silent cross-frontend mismatch.
static_assert(std::is_trivially_copyable<CombineLaunchArgs>::value, "cross-frontend launch ABI");
static_assert(std::is_standard_layout<CombineLaunchArgs>::value, "cross-frontend launch ABI");
static_assert(offsetof(CombineLaunchArgs, aclStream) == 0, "cross-frontend launch ABI");
static_assert(offsetof(CombineLaunchArgs, fftsAddr) == 8, "cross-frontend launch ABI");
static_assert(offsetof(CombineLaunchArgs, launchBlockDim) == 16, "cross-frontend launch ABI");
static_assert(offsetof(CombineLaunchArgs, isDense) == 20, "cross-frontend launch ABI");
static_assert(offsetof(CombineLaunchArgs, tileRows) == 48, "cross-frontend launch ABI");
static_assert(offsetof(CombineLaunchArgs, outPartial) == 56, "cross-frontend launch ABI");
static_assert(offsetof(CombineLaunchArgs, virtualBatchIdx) == 88, "cross-frontend launch ABI");
static_assert(offsetof(CombineLaunchArgs, oSplit) == 96, "cross-frontend launch ABI");
static_assert(offsetof(CombineLaunchArgs, lseOutHead) == 192, "cross-frontend launch ABI");
static_assert(sizeof(CombineLaunchArgs) == 200, "cross-frontend launch ABI");

void launch_combine_fp16(const CombineLaunchArgs& args);
void launch_combine_bf16(const CombineLaunchArgs& args);
void launch_combine_fp32(const CombineLaunchArgs& args);
