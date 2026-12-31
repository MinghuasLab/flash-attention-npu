// Copyright (c) 2026, Minghua Shen.
#pragma once
#include "fag_bwd_dispatch.hpp"

// Dedicated single-instantiation TU for D=256 uniform packed BF16 TND deterministic backward.
// Isolated device symbols avoid ODR collisions with fag_bwd_column_dispatch.hpp and keep
// compile time fast.
#define FAG_COLUMN_SCHEDULE_KERNEL
#define FAG_WIDE_DET_TND_KERNEL
#define FAGBlockInfo FAGWideDetBlockInfo
#define FagSoftmaxGradFront FagWideDetSoftmaxGradFront
#define FagPre FagWideDetPre
#define MmadAscend950FagSdP MmadAscend950FagWideDetSdP
#define MmadAscend950FagdQKV MmadAscend950FagWideDetdQKV
#define EpilogueAscend950FAGSubMul EpilogueAscend950FAGWideDetSubMul
#define FlashAttentionScoreGrad950 FlashAttentionWideDetScoreGrad950
#define FlashAttentionV3Bwd950 FlashAttentionV3Bwd950WideDet
#include "fag_kernel.cpp"
#undef FlashAttentionV3Bwd950
#undef FlashAttentionScoreGrad950
#undef EpilogueAscend950FAGSubMul
#undef MmadAscend950FagdQKV
#undef MmadAscend950FagSdP
#undef FagPre
#undef FagSoftmaxGradFront
#undef FAGBlockInfo
#undef FAG_WIDE_DET_TND_KERNEL
#undef FAG_COLUMN_SCHEDULE_KERNEL

namespace fag_bwd {

template <typename DType>
void LaunchWideDetTnd(const LaunchArgs& a)
{
    FlashAttentionV3Bwd950WideDet<DType, Layout::TND, true, true, false, false, false, true>
        <<<a.launchBlockDim, nullptr, a.aclStream>>>(a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse, a.cuSeqQ,
                                                     a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq, a.dk, a.dv, a.workspace,
                                                     a.tiling);
}

template void LaunchWideDetTnd<bfloat16_t>(const LaunchArgs& a);
template void LaunchWideDetTnd<half>(const LaunchArgs& a);

} // namespace fag_bwd
