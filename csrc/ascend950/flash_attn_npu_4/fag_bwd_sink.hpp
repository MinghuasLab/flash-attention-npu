// Copyright (c) 2026, Minghua Shen.

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "acl/acl.h"

namespace fag_bwd {

// Cross-frontend launch ABI for the shared Ascend 950 backward dsink kernel.
// Computes dsink[h] = -sum_{valid (b, i)} exp(sink[h] - lse[b, h, i]) * dot(dO[b, h, i], O[b, h, i])
// with fixed per-head reduction order so both deterministic and non-deterministic
// backward runs are bit-exact repeatable across BSND, BNSD, and TND/varlen.
struct FagSinkLaunchArgs {
    aclrtStream stream{nullptr};
    uint32_t blockDim{0};
    uint32_t aivNum{0};

    uint8_t* dout{nullptr};
    uint8_t* out{nullptr};
    uint8_t* softmaxLse{nullptr};
    uint8_t* sink{nullptr};
    uint8_t* dsink{nullptr};
    uint8_t* partial{nullptr};
    uint8_t* cuSeqlensQ{nullptr};
    uint8_t* sequsedQ{nullptr};

    uint64_t batch{0};
    uint64_t qSeqlen{0};
    uint64_t totalQ{0};
    uint64_t qHeadNum{0};
    uint64_t vHeadDim{0};

    uint64_t doutBatchStride{0};
    uint64_t doutSeqStride{0};
    uint64_t doutHeadStride{0};
    uint64_t outBatchStride{0};
    uint64_t outSeqStride{0};
    uint64_t outHeadStride{0};

    uint32_t isTnd{0};
    uint32_t isBf16{0};
};

static_assert(std::is_trivially_copyable<FagSinkLaunchArgs>::value,
              "FagSinkLaunchArgs must stay trivially copyable (cross-TU launch ABI)");
static_assert(std::is_standard_layout<FagSinkLaunchArgs>::value,
              "FagSinkLaunchArgs must stay standard-layout (cross-TU launch ABI)");
static_assert(offsetof(FagSinkLaunchArgs, stream) == 0, "cross-frontend sink launch ABI");
static_assert(offsetof(FagSinkLaunchArgs, blockDim) == 8, "cross-frontend sink launch ABI");
static_assert(offsetof(FagSinkLaunchArgs, aivNum) == 12, "cross-frontend sink launch ABI");
static_assert(offsetof(FagSinkLaunchArgs, dout) == 16, "cross-frontend sink launch ABI");
static_assert(offsetof(FagSinkLaunchArgs, batch) == 80, "cross-frontend sink launch ABI");
static_assert(offsetof(FagSinkLaunchArgs, isTnd) == 168, "cross-frontend sink launch ABI");
static_assert(offsetof(FagSinkLaunchArgs, isBf16) == 172, "cross-frontend sink launch ABI");
static_assert(sizeof(FagSinkLaunchArgs) == 176, "cross-frontend sink launch ABI");

void launch_fag_sink_grad_950(const FagSinkLaunchArgs& args);

} // namespace fag_bwd
