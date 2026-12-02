// Copyright (c) 2026, Minghua Shen.
// v3 (950) backward dispatch, fp16 x TND variant.

#include "../fag_bwd_dispatch_impl.hpp"

template void fag_bwd::LaunchGeneric<half, fag_bwd::Layout::TND>(
    const fag_bwd::LaunchArgs&, bool, bool);
#ifndef FLASH_ATTN_FA4_950
template void fag_bwd::LaunchPlanned<half>(const fag_bwd::LaunchArgs&, bool);
#endif
