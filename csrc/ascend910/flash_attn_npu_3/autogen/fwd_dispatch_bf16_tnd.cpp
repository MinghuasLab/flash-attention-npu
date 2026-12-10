// Copyright (c) 2026, Minghua Shen.
// v3 forward FAInfer dispatch, TND variant. One explicit instantiation per
// translation unit so the kernel templates compile in parallel across
// cores; head_dim is a runtime axis (switch/tiling inside the impl), not a
// template parameter, so it is not a generation axis.

#include "../fwd_dispatch_impl.hpp"

// TND is the only layout with custom attn_mask (FaiKenel::MaskType::MASK_TREE)
// instances; fwd_dispatch_impl.hpp guards them with `if constexpr (TND)` so this
// TU alone carries the FAInfer<..., MASK_TREE, TND, ...> specializations.
template void launch_fwd_dtype<bfloat16_t, FaiKenel::inputLayout::TND>(const FwdLaunchArgs &);  // TND
