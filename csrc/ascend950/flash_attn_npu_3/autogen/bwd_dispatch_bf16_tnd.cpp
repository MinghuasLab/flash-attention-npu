// Copyright (c) 2026, Minghua Shen.
// v3 (950) backward dispatch, bf16 x TND variant.

#include "../fag_bwd_dispatch_impl.hpp"

template void fag_bwd::LaunchGeneric<bfloat16_t, fag_bwd::Layout::TND, false>(
    const fag_bwd::LaunchArgs&, bool);
