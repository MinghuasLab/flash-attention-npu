// Copyright (c) 2026, Minghua Shen.

#pragma once

#include "fag_bwd_dispatch.hpp"
#include "fag_kernel.cpp"

namespace fag_bwd {
namespace detail {

template <typename DType, Layout L, bool Masked, bool Deterministic, bool Softcap, bool SingleVec, bool Planned = false,
          unsigned SwizzleRows = 0>
void LaunchGenericKernel(const LaunchArgs& a)
{
    FlashAttentionV3Bwd950<DType, L, Masked, Deterministic, Softcap, SingleVec, Planned, SwizzleRows>
        <<<a.launchBlockDim, nullptr, a.aclStream>>>(a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse, a.cuSeqQ,
                                                     a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq, a.dk, a.dv, a.workspace,
                                                     a.tiling);
}

} // namespace detail

template <typename DType, Layout L>
void LaunchGeneric(const LaunchArgs& a, bool deterministic, bool singleVec)
{
    if constexpr (L == Layout::BSND && std::is_same_v<DType, bfloat16_t>) {
        if (a.narrowDenseSwizzle) {
            detail::LaunchGenericKernel<DType, L, false, true, false, false, false, 32>(a);
            return;
        }
    }
    if constexpr (L == Layout::BSND || L == Layout::TND) {
        if (a.useDetColumns)
            return LaunchDetColumns<DType, L>(a, singleVec);
    }
    detail::WithBool(deterministic, [&](auto det) {
        detail::WithBool(singleVec, [&](auto single) {
            detail::WithBool(a.isCausal, [&](auto masked) {
                detail::WithBool(a.isSoftcap, [&](auto softcap) {
                    detail::LaunchGenericKernel<DType, L, decltype(masked)::value, decltype(det)::value,
                                                decltype(softcap)::value, decltype(single)::value>(a);
                });
            });
        });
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
