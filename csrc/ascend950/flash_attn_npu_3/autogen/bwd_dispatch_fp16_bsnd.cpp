// Copyright (c) 2026, Minghua Shen.
// v3 (950) backward dispatch, fp16 x BSND variant.

#include "../fag_bwd_dispatch_impl.hpp"

template void fag_bwd::LaunchGeneric<half, fag_bwd::Layout::BSND, false>(
    const fag_bwd::LaunchArgs&, bool);
