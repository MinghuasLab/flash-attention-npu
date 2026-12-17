// Copyright (c) 2026, Minghua Shen.

#pragma once

#include "fag_bwd_dispatch.hpp"
#include "fag_kernel.cpp"

namespace fag_bwd {
namespace detail {

template <typename DType, Layout L, bool Masked, bool Deterministic, bool Softcap, bool SingleVec, bool Planned = false,
          bool HeadOwned = false>
void LaunchGenericKernel(const LaunchArgs& a)
{
    FlashAttentionV3Bwd950<DType, L, Masked, Deterministic, Softcap, SingleVec, Planned, HeadOwned>
        <<<a.launchBlockDim, nullptr, a.aclStream>>>(a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse, a.cuSeqQ,
                                                     a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq, a.dk, a.dv, a.workspace,
                                                     a.tiling);
}

} // namespace detail

template <typename DType, Layout L, bool Deterministic, bool SingleVec, bool Softcap>
void LaunchGenericPair(const LaunchArgs& a)
{
    detail::WithBool(a.isCausal, [&](auto mask) {
        detail::LaunchGenericKernel<DType, L, decltype(mask)::value, Deterministic, Softcap, SingleVec>(a);
    });
}

template <typename DType>
void LaunchHeadOwned(const LaunchArgs& a, bool singleVec)
{
    if (!singleVec)
        return detail::LaunchGenericKernel<DType, Layout::TND, false, true, false, false, true, true>(a);
    detail::WithBool(a.isCausal, [&](auto mask) {
        detail::LaunchGenericKernel<DType, Layout::TND, decltype(mask)::value, true, false, true, false, true>(a);
    });
}

template <typename DType>
void LaunchPlanned(const LaunchArgs& a, bool causalPlan)
{
    detail::WithBool(causalPlan, [&](auto causal) {
        detail::LaunchGenericKernel<DType, Layout::TND, decltype(causal)::value, false, false, false, true>(a);
    });
}

} // namespace fag_bwd
