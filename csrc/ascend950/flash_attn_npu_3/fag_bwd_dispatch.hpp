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

// Each declaration below is instantiated in a generated translation unit.
// The runtime dispatcher only sees declarations, so it cannot emit extra kernels.
template <typename T, Layout L, bool Deterministic, bool SingleVec, bool Softcap>
void LaunchGenericPair(const LaunchArgs& args);

template <typename T>
void LaunchHeadOwned(const LaunchArgs& args, bool singleVec);

template <typename T, Layout L, bool Softcap, unsigned HeadDim = 0, unsigned Group = 0, unsigned PairGroups = 0>
void LaunchColumnPair(const LaunchArgs& args);

template <Layout L>
void LaunchBf16Special(const LaunchArgs& args);

template <typename T>
void LaunchPlanned(const LaunchArgs& args, bool causalPlan);

template <typename T, Layout L>
void LaunchMla(const LaunchArgs& args);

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
