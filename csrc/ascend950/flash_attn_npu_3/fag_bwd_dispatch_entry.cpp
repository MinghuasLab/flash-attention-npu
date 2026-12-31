// Copyright (c) 2026, Minghua Shen.
//
// Definition of the dtype-agnostic backward dispatch entry declared in
// fag_bwd_dispatch.hpp. Kept in its own ASC TU (compiled once per extension)
// so the entry is not emitted in every autogen backward TU: an earlier
// variant defined it inline in fag_bwd_dispatch_impl.hpp, and the ASC
// frontend then generated extra copies of the device kernels in each of
// those TUs, inflating both build time and the .aicore_binary section.
//
// The dispatch tree below mirrors the per-dtype launch tree of the
// autogen TUs (fag_bwd_dispatch_impl.hpp): planned / d512 / MLA / generic.

// ASC dtype types (half / bfloat16_t); only the ASC frontend compiles this
// TU in real builds.
#if defined(__CCE__)
#include <kernel_operator.h>
#endif
#include "fag_bwd_dispatch.hpp"

namespace fag_bwd {

// The planned schedule only exists in the v3 extension: the v4 build defines
// FLASH_ATTN_FA4_950 and its autogen TUs do not instantiate LaunchPlanned,
// and the v4 host code never selects the planned path.
template <typename DType>
inline void LaunchFagBackwardImpl(const LaunchArgs& a, uint32_t columnPlanKind, bool isMla, bool deterministic,
                                  bool singleVec)
{
#ifndef FLASH_ATTN_FA4_950
    if (columnPlanKind != 0U && !a.headOwned) {
        return LaunchPlanned<DType>(a, columnPlanKind == 4U);
    }
#endif
    if (deterministic && a.wideDetTnd) {
        return LaunchWideDetTnd<DType>(a);
    }
    detail::WithBool(deterministic,
                     [&](auto det) { LaunchForLayout<DType, decltype(det)::value>(a, isMla, singleVec); });
}

void launch_fag_backward_950(const LaunchArgs& a, uint32_t columnPlanKind, bool isMla, bool deterministic,
                             bool singleVec, bool isBf16)
{
    if (isBf16) {
        LaunchFagBackwardImpl<bfloat16_t>(a, columnPlanKind, isMla, deterministic, singleVec);
    } else {
        LaunchFagBackwardImpl<half>(a, columnPlanKind, isMla, deterministic, singleVec);
    }
}

} // namespace fag_bwd
