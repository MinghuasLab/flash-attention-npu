// Copyright (c) 2026, Minghua Shen.
#include "../fag_bwd_column_dispatch.hpp"
template void fag_bwd::LaunchDetColumns<half, fag_bwd::Layout::BSND>(const fag_bwd::LaunchArgs&, bool);
