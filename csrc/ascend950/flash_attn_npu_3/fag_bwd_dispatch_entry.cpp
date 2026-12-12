// Copyright (c) 2026, Minghua Shen.
//
// Definition of the dtype-agnostic backward dispatch entry declared in
// fag_bwd_dispatch.hpp. Kept in its own ASC TU (compiled once per extension)
// so the entry is not emitted in every autogen backward TU: an earlier
// variant defined it inline in fag_bwd_dispatch_impl.hpp, and the ASC
// frontend then generated extra copies of the device kernels in each of
// those TUs, inflating both build time and the .aicore_binary section.
//
// Select a small explicit instantiation before entering the kernel headers.
// A generic/column pair compiles just the masked and unmasked launches.

// ASC dtype types (half / bfloat16_t); only the ASC frontend compiles this
// TU in real builds.
#if defined(__CCE__)
#include <kernel_operator.h>
#endif
#include "fag_bwd_dispatch.hpp"

namespace fag_bwd {

namespace {
template <typename T, Layout L>
void LaunchDetColumns(const LaunchArgs& a)
{
    if constexpr (L == Layout::TND) {
        if (a.shortPair)
            return LaunchColumnPair<T, L, false, 0, 0, 4>(a);
    }
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        if (!a.shortPair) {
            if (a.shortFoldGqa || a.wideDenseSwizzle)
                return LaunchBf16Special<L>(a);
            if (a.groupedDkInUb) {
                if (a.groupedHeadCount == 1)
                    return LaunchColumnPair<T, L, false, 0, 1>(a);
                return LaunchColumnPair<T, L, false, 0, 4>(a);
            }
            if (a.fixedDetDim == 128)
                return LaunchColumnPair<T, L, false, 128>(a);
            if (a.fixedDetDim)
                return LaunchColumnPair<T, L, false, 256>(a);
        }
    }
    detail::WithBool(a.isSoftcap, [&](auto sc) { LaunchColumnPair<T, L, decltype(sc)::value>(a); });
}

template <typename T, Layout L>
void LaunchForLayout(const LaunchArgs& a, bool isMla, bool deterministic, bool singleVec)
{
    if (isMla && (!deterministic || a.detMlaColumns))
        return LaunchMla<T, L>(a);
    if (deterministic) {
        if constexpr (L == Layout::TND && std::is_same_v<T, bfloat16_t>) {
            if (a.headOwned)
                return LaunchHeadOwned<T>(a, singleVec);
        }
        if constexpr (L == Layout::BSND || L == Layout::TND) {
            if (a.useDetColumns)
                return LaunchDetColumns<T, L>(a);
        }
        // Only HEAD_OWNED above can use one vector in deterministic mode.
        return detail::WithBool(a.isSoftcap,
                                [&](auto sc) { LaunchGenericPair<T, L, true, false, decltype(sc)::value>(a); });
    }
    detail::WithBool(singleVec, [&](auto single) {
        detail::WithBool(a.isSoftcap, [&](auto sc) {
            LaunchGenericPair<T, L, false, decltype(single)::value, decltype(sc)::value>(a);
        });
    });
}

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
    // Deterministic MLA always launches the TND specialization.
    const auto layout = isMla && a.detMlaColumns ? Layout::TND : static_cast<Layout>(a.layoutCode);
    switch (layout) {
    case Layout::TND:
        return LaunchForLayout<DType, Layout::TND>(a, isMla, deterministic, singleVec);
    case Layout::BNSD:
        return LaunchForLayout<DType, Layout::BNSD>(a, isMla, deterministic, singleVec);
    case Layout::BSND:
        return LaunchForLayout<DType, Layout::BSND>(a, isMla, deterministic, singleVec);
    }
}
} // namespace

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
