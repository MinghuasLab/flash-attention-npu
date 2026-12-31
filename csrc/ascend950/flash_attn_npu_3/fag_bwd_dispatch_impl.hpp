// Copyright (c) 2026, Minghua Shen.

#pragma once

#include "fag_bwd_dispatch.hpp"
// As in the column dispatcher, give kernels with a different task layout
// distinct device types. Keep the public launcher and tiling ABI unchanged.
#ifdef FAG_BAND_SCHEDULE_KERNEL
#define FAGBlockInfo FAGBandBlockInfo
#define FlashAttentionScoreGrad950 FlashAttentionBandScoreGrad950
#endif
#include "fag_kernel.cpp"
#ifdef FAG_BAND_SCHEDULE_KERNEL
#undef FlashAttentionScoreGrad950
#undef FAGBlockInfo
#endif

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

template <typename DType, Layout L, bool Deterministic>
void LaunchGeneric(const LaunchArgs& a, bool singleVec)
{
    if constexpr (Deterministic && L == Layout::TND) {
        if (a.headOwned) {
            if constexpr (std::is_same_v<DType, bfloat16_t>) {
                if (a.plannedHeads)
                    return detail::LaunchGenericKernel<DType, L, false, true, false, false, true, true>(a);
            }
            return detail::WithBool(singleVec, [&](auto single) {
                detail::WithBool(a.isCausal, [&](auto mask) {
                    detail::LaunchGenericKernel<DType, L, decltype(mask)::value, true, false, decltype(single)::value,
                                                false, true>(a);
                });
            });
        }
    }
    if constexpr (Deterministic && (L == Layout::BSND || L == Layout::TND)) {
        if (a.useDetColumns) {
            if constexpr (std::is_same_v<DType, bfloat16_t>) {
                if (!a.shortPair && TryLaunchBf16Columns<L>(a))
                    return;
            }
            return LaunchDetColumns<DType, L>(a);
        }
    }
    if constexpr (!Deterministic && (L == Layout::BSND || L == Layout::TND)) {
        if (a.denseHalfDim == 64) {
            return LaunchDense<DType, L, 128>(a);
        }
        if (a.denseHalfDim == 128) {
            return LaunchDense<DType, L, 256>(a);
        }
    }
    // Only HEAD_OWNED above can use one vector in deterministic mode.
    auto launch = [&](auto single) {
        detail::WithBool(a.isCausal, [&](auto masked) {
            detail::WithBool(a.isSoftcap, [&](auto softcap) {
                detail::LaunchGenericKernel<DType, L, decltype(masked)::value, Deterministic, decltype(softcap)::value,
                                            decltype(single)::value>(a);
            });
        });
    };
    if constexpr (Deterministic)
        launch(std::false_type{});
    else
        detail::WithBool(singleVec, launch);
}

template <typename DType>
void LaunchPlanned(const LaunchArgs& a, bool causalPlan)
{
    detail::WithBool(causalPlan, [&](auto causal) {
        detail::LaunchGenericKernel<DType, Layout::TND, decltype(causal)::value, false, false, false, true>(a);
    });
}

} // namespace fag_bwd
