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
void LaunchDetColumns(const LaunchArgs& args, bool singleVec);

template <typename DType, Layout L>
void LaunchGeneric(const LaunchArgs& args, bool deterministic, bool singleVec);

template <typename DType>
void LaunchPlanned(const LaunchArgs& args, bool causalPlan);

template <typename DType>
void LaunchMla(const LaunchArgs& args);

template <typename DType>
void LaunchForLayout(const LaunchArgs& args, bool isMla, bool deterministic, bool singleVec)
{
    if (isMla && (!deterministic || args.detMlaColumns)) {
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

} // namespace fag_bwd
