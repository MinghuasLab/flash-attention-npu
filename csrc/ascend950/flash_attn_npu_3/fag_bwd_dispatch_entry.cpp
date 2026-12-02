// Copyright (c) 2026, Minghua Shen.
//
// Definitions of the dtype-agnostic backward dispatch entries declared in
// fag_bwd_dispatch.hpp. Kept in their own ASC TU (compiled once per
// extension) so the entries are not emitted in every autogen backward TU:
// an earlier variant defined them inline in fag_bwd_dispatch_impl.hpp, and
// the ASC frontend then generated extra copies of the device kernels in each
// of those TUs, inflating both build time and the .aicore_binary section.
//
// With FLASH_ATTN_FA4_950 defined (v4 builds reuse this TU) the planned
// entry is not emitted, matching the autogen TUs that skip the LaunchPlanned
// instantiations.

// ASC dtype types (half / bfloat16_t); only the ASC frontend compiles this
// TU in real builds.
#if defined(__CCE__)
#include <kernel_operator.h>
#endif
#include "fag_bwd_dispatch.hpp"

namespace fag_bwd {

void launch_fag_backward_950(const LaunchArgs& a, bool isMla, bool deterministic, bool singleVec, bool isBf16)
{
    if (isBf16) {
        LaunchForLayout<bfloat16_t>(a, isMla, deterministic, singleVec);
    } else {
        LaunchForLayout<half>(a, isMla, deterministic, singleVec);
    }
}

#ifndef FLASH_ATTN_FA4_950
void launch_fag_backward_950_planned(const LaunchArgs& a, bool causalPlan, bool isBf16)
{
    if (isBf16) {
        LaunchPlanned<bfloat16_t>(a, causalPlan);
    } else {
        LaunchPlanned<half>(a, causalPlan);
    }
}
#endif

} // namespace fag_bwd
