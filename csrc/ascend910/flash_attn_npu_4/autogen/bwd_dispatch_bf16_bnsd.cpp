// Copyright (c) 2026, Minghua Shen.
// v4 backward FAGGeneral dispatch for BNSD with softcap=false.

#include "../bwd_dispatch_common.hpp"

template void bwd_dispatch_run<bfloat16_t, BNSD, false>(const BwdLaunchArgs &);
