// Copyright (c) 2026, Minghua Shen.

#pragma once

#include <type_traits>

#include "fag_bwd_d512_partial.hpp"
#include "fag_tiling_abi.h"

namespace fag_bwd {

// All backward launchers take the same tensor pointers and stream as D512.
// The ABI's isCausal flag selects the masked variant for both causal and SWA.
using LaunchArgs = FagD512PartialLaunchArgs;
using Layout = FAGTiling950::Layout;

template <typename DType, Layout L>
void LaunchGeneric(const LaunchArgs& args, bool deterministic, bool singleVec);

template <typename DType>
void LaunchPlanned(const LaunchArgs& args, bool causalPlan);

template <typename DType>
void LaunchMla(const LaunchArgs& args);

template <typename DType>
void LaunchForLayout(const LaunchArgs& args, bool isMla, bool deterministic, bool singleVec)
{
    if (isMla) {
        return LaunchMla<DType>(args);
    }
    switch (static_cast<Layout>(args.layoutCode)) {
    case Layout::TND:
        return LaunchGeneric<DType, Layout::TND>(args, deterministic, singleVec);
    case Layout::BNSD:
        return LaunchGeneric<DType, Layout::BNSD>(args, deterministic, singleVec);
    case Layout::BSND:
        return LaunchGeneric<DType, Layout::BSND>(args, deterministic, singleVec);
    }
}

namespace detail {
template <typename Launch>
inline void WithBool(bool flag, Launch launch)
{
    if (flag) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
}
} // namespace detail

// Dtype-agnostic host entries (host TUs never name the ASC dtype types).
// Defined in fag_bwd_dispatch_entry.cpp (its own ASC TU, so the definitions
// are emitted once instead of in every autogen TU that includes this header
// — emitting them per TU made the ASC frontend generate several extra
// copies of the device kernels and ballooned both build time and .so size).
void launch_fag_backward_950(const LaunchArgs& a, bool isMla, bool deterministic, bool singleVec, bool isBf16);

#ifndef FLASH_ATTN_FA4_950
// The planned schedule only exists in the v3 extension: autogen TUs compiled
// with FLASH_ATTN_FA4_950 do not instantiate LaunchPlanned.
void launch_fag_backward_950_planned(const LaunchArgs& a, bool causalPlan, bool isBf16);
#endif

} // namespace fag_bwd
