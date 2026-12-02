// Copyright (c) 2026, Minghua Shen.
// v3 (950) MLA backward dispatch, bf16 variant.

#include "../fag_bwd_mla_dispatch_impl.hpp"

template void fag_bwd::LaunchMla<bfloat16_t>(const fag_bwd::LaunchArgs&);
