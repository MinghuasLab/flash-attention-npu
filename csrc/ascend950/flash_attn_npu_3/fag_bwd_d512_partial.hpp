/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Host launch ABI for the D>256 128x256 partial-resident bwd kernel.
 * Defined in fag_bwd_d512_partial.cpp; declared for mha_bwd dispatch only.
 */

#pragma once

#include <cstdint>
#include <cstddef>
#include <type_traits>

#include "acl/acl.h"

struct FagD512PartialLaunchArgs {
    aclrtStream aclStream{nullptr};
    uint32_t launchBlockDim{0};

    uint8_t* dout{nullptr};
    uint8_t* q{nullptr};
    uint8_t* k{nullptr};
    uint8_t* v{nullptr};
    uint8_t* out{nullptr};
    uint8_t* mask{nullptr};
    uint8_t* softmaxLse{nullptr};
    uint8_t* cuSeqQ{nullptr};
    uint8_t* cuSeqKv{nullptr};
    uint8_t* seqUsedQ{nullptr};
    uint8_t* seqUsedKv{nullptr};
    uint8_t* dq{nullptr};
    uint8_t* dk{nullptr};
    uint8_t* dv{nullptr};
    uint8_t* workspace{nullptr};
    uint8_t* tiling{nullptr};

    // 0=fp16, 1=bf16
    uint32_t dtypeCode{0};
    // FAGTiling950::Layout underlying value
    uint32_t layoutCode{0};
    bool isCausal{false};
    bool isSoftcap{false};
    bool useDetColumns{false};
    bool headOwned{false};
    bool detMlaColumns{false};
    bool plannedHeads{false};
    uint32_t fixedDetDim{0};
    bool groupedDkInUb{false};
    uint32_t groupedHeadCount{0};
    bool wideDenseSwizzle = false;
    bool shortPair{false};
    bool shortFoldGqa{false};
    // MLA template capabilities come from the same Host plan copied to device.
    bool mlaEnableDenseOpt{true};
    bool mlaEnableTilePost{true};
    // D128/2 or D256/2 selects the fixed-dimension dense BSND kernel.
    uint8_t denseHalfDim{0};
    bool wideDetTnd{false};
};

// Cross-frontend ABI guard: the host TU builds this struct and the ASC TU
// fag_bwd_d512_partial.cpp reads it; both toolchains compile this header, so
// the pinned offsets turn any layout divergence into a compile error instead
// of a silent cross-frontend mismatch.
static_assert(offsetof(FagD512PartialLaunchArgs, aclStream) == 0, "cross-frontend launch ABI");
static_assert(offsetof(FagD512PartialLaunchArgs, launchBlockDim) == 8, "cross-frontend launch ABI");
static_assert(offsetof(FagD512PartialLaunchArgs, dout) == 16, "cross-frontend launch ABI");
static_assert(offsetof(FagD512PartialLaunchArgs, tiling) == 136, "cross-frontend launch ABI");
static_assert(offsetof(FagD512PartialLaunchArgs, dtypeCode) == 144, "cross-frontend launch ABI");
static_assert(offsetof(FagD512PartialLaunchArgs, layoutCode) == 148, "cross-frontend launch ABI");
static_assert(offsetof(FagD512PartialLaunchArgs, isCausal) == 152, "cross-frontend launch ABI");
static_assert(offsetof(FagD512PartialLaunchArgs, isSoftcap) == 153, "cross-frontend launch ABI");
static_assert(offsetof(FagD512PartialLaunchArgs, headOwned) == 155, "cross-frontend launch ABI");
static_assert(offsetof(FagD512PartialLaunchArgs, fixedDetDim) == 160, "cross-frontend launch ABI");
static_assert(offsetof(FagD512PartialLaunchArgs, mlaEnableDenseOpt) == 175, "cross-frontend launch ABI");
static_assert(offsetof(FagD512PartialLaunchArgs, mlaEnableTilePost) == 176, "cross-frontend launch ABI");
static_assert(offsetof(FagD512PartialLaunchArgs, denseHalfDim) == 177, "cross-frontend launch ABI");
static_assert(offsetof(FagD512PartialLaunchArgs, wideDetTnd) == 178, "cross-frontend launch ABI");
static_assert(sizeof(FagD512PartialLaunchArgs) == 184, "cross-frontend launch ABI");

// This struct is the only type crossing the host/partial-TU boundary.  Being
// trivially copyable and standard-layout is what guarantees that the field
// offsets written by mha_bwd.cpp match the ones read by fag_bwd_d512_partial.cpp.
static_assert(std::is_trivially_copyable<FagD512PartialLaunchArgs>::value,
              "FagD512PartialLaunchArgs must stay trivially copyable (cross-TU launch ABI)");
static_assert(std::is_standard_layout<FagD512PartialLaunchArgs>::value,
              "FagD512PartialLaunchArgs must stay standard-layout (field offsets are part of the ABI)");

void launch_fag_d512_partial(const FagD512PartialLaunchArgs& args);
