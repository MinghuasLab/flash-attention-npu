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
void LaunchDetColumns(const LaunchArgs& args);

template <Layout L>
bool TryLaunchBf16Columns(const LaunchArgs& args);

template <typename DType, Layout L, bool Deterministic>
void LaunchGeneric(const LaunchArgs& args, bool singleVec);

template <typename DType, Layout L, unsigned Dim>
void LaunchDense(const LaunchArgs& args);

template <typename DType>
void LaunchPlanned(const LaunchArgs& args, bool causalPlan);

template <typename DType>
void LaunchMla(const LaunchArgs& args);

template <typename DType>
void LaunchWideDetTnd(const LaunchArgs& args);

template <typename DType, bool Deterministic>
void LaunchForLayout(const LaunchArgs& args, bool isMla, bool singleVec)
{
    if (isMla && (!Deterministic || args.detMlaColumns)) {
        return LaunchMla<DType>(args);
    }
    switch (static_cast<Layout>(args.layoutCode)) {
    case Layout::TND:
        return LaunchGeneric<DType, Layout::TND, Deterministic>(args, singleVec);
    case Layout::BNSD:
        return LaunchGeneric<DType, Layout::BNSD, Deterministic>(args, singleVec);
    case Layout::BSND:
        return LaunchGeneric<DType, Layout::BSND, Deterministic>(args, singleVec);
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

// Dtype-agnostic host entry (host TUs never name the ASC dtype types): the
// dtype-agnostic mirror of the per-dtype launch tree — planned / d512 /
// MLA / generic, with the d512 boundary kept on the host side so the
// TORCH_CHECK for the deterministic path stays in the host TU.
// Defined in fag_bwd_dispatch_entry.cpp (its own ASC TU, so the definition
// is emitted once instead of in every autogen TU that includes this header
// — emitting it per TU made the ASC frontend generate several extra copies
// of the device kernels and ballooned both build time and .so size).
void launch_fag_backward_950(const LaunchArgs& a, uint32_t columnPlanKind, bool isMla, bool deterministic,
                             bool singleVec, bool isBf16);

} // namespace fag_bwd
