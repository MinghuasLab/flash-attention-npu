#include "../fag_bwd_column_dispatch.hpp"
template void fag_bwd::LaunchDetColumns<bfloat16_t, fag_bwd::Layout::TND>(const fag_bwd::LaunchArgs&, bool);
