// Copyright (c) 2026, Minghua Shen.
// v3 (950) backward dispatch, bf16 x TND variant.

#include "../fag_bwd_dispatch_impl.hpp"

template void fag_bwd::LaunchGeneric<bfloat16_t, fag_bwd::Layout::TND>(
    const fag_bwd::LaunchArgs&, bool, bool);
#ifndef FLASH_ATTN_FA4_950
template void fag_bwd::LaunchPlanned<bfloat16_t>(const fag_bwd::LaunchArgs&, bool);
#endif
