// Copyright (c) 2026, Minghua Shen.

#pragma once

#include "fag_bwd_dispatch.hpp"

// The fixed-dimension BSND and TND kernels live in their own translation unit, leaving
// the generic kernel instantiations unchanged.
#define FAG_DENSE_BSND_KERNEL
#include "fag_kernel.cpp"
#undef FAG_DENSE_BSND_KERNEL

namespace fag_bwd {

template <typename DType, Layout L, unsigned Dim>
void LaunchDense(const LaunchArgs& a)
{
    FlashAttentionV3Bwd950<DType, L, false, false, false, false, false, false, Dim>
        <<<a.launchBlockDim, nullptr, a.aclStream>>>(a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse, a.cuSeqQ,
                                                     a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq, a.dk, a.dv, a.workspace,
                                                     a.tiling);
}

} // namespace fag_bwd
