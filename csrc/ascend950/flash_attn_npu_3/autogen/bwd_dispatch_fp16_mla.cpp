// Copyright (c) 2026, Minghua Shen.
// v3 (950) MLA backward dispatch, fp16 variant.

#include "../fag_bwd_mla_dispatch_impl.hpp"

template void fag_bwd::LaunchMla<half>(const fag_bwd::LaunchArgs&);
