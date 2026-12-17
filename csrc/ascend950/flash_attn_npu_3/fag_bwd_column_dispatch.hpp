// Copyright (c) 2026, Minghua Shen.
#pragma once
#include "fag_bwd_dispatch.hpp"

// Device implementations with a different per-task layout have distinct types.
#define FAG_COLUMN_SCHEDULE_KERNEL
#define FAGBlockInfo FAGColumnBlockInfo
#define FagSoftmaxGradFront FagColumnSoftmaxGradFront
#define FagPre FagColumnPre
#define MmadAscend950FagSdP MmadAscend950FagColumnSdP
#define MmadAscend950FagdQKV MmadAscend950FagColumndQKV
#define EpilogueAscend950FAGSubMul EpilogueAscend950FAGColumnSubMul
#define FlashAttentionScoreGrad950 FlashAttentionColumnScoreGrad950
#include "fag_kernel.cpp"
#undef FlashAttentionScoreGrad950
#undef EpilogueAscend950FAGSubMul
#undef MmadAscend950FagdQKV
#undef MmadAscend950FagSdP
#undef FagSoftmaxGradFront
#undef FagPre
#undef FAGBlockInfo
#undef FAG_COLUMN_SCHEDULE_KERNEL

namespace fag_bwd {
template <typename T, Layout L, bool Masked, bool Softcap = false, unsigned HeadDim = 0, unsigned Group = 0,
          bool Wide = false, unsigned PairGroups = 0>
void LaunchColumnKernel(const LaunchArgs& a)
{
    FlashAttentionV3Bwd950<T, L, Masked, true, Softcap, false, false, true, HeadDim, Group, Wide, PairGroups>
        <<<a.launchBlockDim, nullptr, a.aclStream>>>(a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse, a.cuSeqQ,
                                                     a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq, a.dk, a.dv, a.workspace,
                                                     a.tiling);
}

template <Layout L>
void LaunchBf16Special(const LaunchArgs& a)
{
    if (a.shortFoldGqa)
        return LaunchColumnKernel<bfloat16_t, L, true, false, 0, 0, false, 2>(a);
    LaunchColumnKernel<bfloat16_t, L, false, false, 0, 0, true>(a);
}

template <typename T, Layout L, bool Softcap, unsigned HeadDim, unsigned Group, unsigned PairGroups>
void LaunchColumnPair(const LaunchArgs& a)
{
    detail::WithBool(a.isCausal, [&](auto masked) {
        LaunchColumnKernel<T, L, decltype(masked)::value, Softcap, HeadDim, Group, false, PairGroups>(a);
    });
}
} // namespace fag_bwd
