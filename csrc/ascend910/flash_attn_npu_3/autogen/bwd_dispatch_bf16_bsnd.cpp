// Copyright (c) 2026, Minghua Shen.
// v3 backward FAGGeneral dispatch for BSND with softcap=false.

#include "../bwd_dispatch_common.hpp"

template void bwd_dispatch_run<bfloat16_t, BSND, false>(const BwdLaunchArgs &);
