// Copyright (c) 2026, Minghua Shen.
// v4 backward FAGGeneral dispatch for BSND with softcap=true.

#include "../bwd_dispatch_common.hpp"

template void bwd_dispatch_run<bfloat16_t, BSND, true>(const BwdLaunchArgs &);
