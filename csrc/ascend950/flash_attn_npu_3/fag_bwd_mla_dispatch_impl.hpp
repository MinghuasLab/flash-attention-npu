// Copyright (c) 2026, Minghua Shen.

#pragma once

#include "fag_bwd_dispatch.hpp"
// The MLA MMAD specializations need the primary CATLASS templates first.
#include "catlass/gemm/block/block_mmad.hpp"
#include "fa_bwd_mla_kernel.cpp"

namespace fag_bwd {
template <typename DType, Layout L>
void LaunchMla(const LaunchArgs& a)
{
    if constexpr (L == Layout::TND) {
        if (a.detMlaColumns) {
            FlashAttentionV3BwdMla950<DType, Layout::TND, true, false, false, false, true>
                <<<a.launchBlockDim, nullptr, a.aclStream>>>(a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse,
                                                             a.cuSeqQ, a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq, a.dk,
                                                             a.dv, a.workspace, a.tiling);
            return;
        }
    }
    detail::WithBool(a.isCausal, [&](auto masked) {
        detail::WithBool(a.isSoftcap, [&](auto softcap) {
            const auto launch = [&](auto dense, auto post) {
                FlashAttentionV3BwdMla950<DType, L, decltype(masked)::value, decltype(softcap)::value,
                                          decltype(dense)::value, decltype(post)::value>
                    <<<a.launchBlockDim, nullptr, a.aclStream>>>(a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse,
                                                                 a.cuSeqQ, a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq,
                                                                 a.dk, a.dv, a.workspace, a.tiling);
            };
            if (!a.mlaEnableTilePost) {
                launch(std::false_type{}, std::false_type{});
            } else if (!a.mlaEnableDenseOpt) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::true_type{}, std::true_type{});
            }
        });
    });
}

} // namespace fag_bwd
