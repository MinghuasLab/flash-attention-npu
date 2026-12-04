// Copyright (c) 2026, Minghua Shen.

#pragma once

#include "fag_bwd_dispatch.hpp"
// The MLA MMAD specializations need the primary CATLASS templates first.
#include "catlass/gemm/block/block_mmad.hpp"
#include "fa_bwd_mla_kernel.cpp"

namespace fag_bwd {
namespace detail {

template <typename DType, Layout L>
void LaunchMlaLayout(const LaunchArgs& a)
{
    WithBool(a.isCausal, [&](auto masked) {
        WithBool(a.isSoftcap, [&](auto softcap) {
            FlashAttentionV3BwdMla950<DType, L, decltype(masked)::value, decltype(softcap)::value>
                <<<a.launchBlockDim, nullptr, a.aclStream>>>(a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse,
                                                             a.cuSeqQ, a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq, a.dk,
                                                             a.dv, a.workspace, a.tiling);
        });
    });
}

} // namespace detail

template <typename DType>
void LaunchMla(const LaunchArgs& a)
{
    if (a.detMlaColumns) {
        FlashAttentionV3BwdMla950<DType, Layout::TND, true, false, true><<<a.launchBlockDim, nullptr, a.aclStream>>>(
            a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse, a.cuSeqQ, a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq,
            a.dk, a.dv, a.workspace, a.tiling);
        return;
    }
    switch (static_cast<Layout>(a.layoutCode)) {
    case Layout::TND:
        return detail::LaunchMlaLayout<DType, Layout::TND>(a);
    case Layout::BNSD:
        return detail::LaunchMlaLayout<DType, Layout::BNSD>(a);
    case Layout::BSND:
        return detail::LaunchMlaLayout<DType, Layout::BSND>(a);
    }
}

} // namespace fag_bwd
