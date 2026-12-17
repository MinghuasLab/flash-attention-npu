// Copyright (c) 2026, Minghua Shen.

#include "../../ascend950/flash_attn_npu_3/fwd_dispatch.hpp"
#include "../common/tree_launch.hpp"
#include "tree_kernel.hpp"
#include "../common/width_kernel.hpp"

namespace fa3_mask {
namespace {

// Only TND half/bfloat16 can reach this path. Keep the ordinary DN, FP8
// and dense-layout instantiations in the original dispatch units.
template <class DType, bool Paged, bool Lse, bool Softcap>
void Launch(const FwdLaunchArgs& a, const TreeArgs& t)
{
    constexpr auto cache = Paged ? CacheMode::pagedCache : CacheMode::normalCache;
    constexpr auto page = Paged ? PageShape::BnBsND : PageShape::normalShape;
    TreeFAInfer<DType, cache, page, Lse, Softcap>
        <<<a.block_dim, nullptr, a.stream>>>(a.q_device, a.k_device, a.v_device, a.mask_device, a.block_table_device,
                                             a.o_device, a.lse_device, a.q_seq_device, a.kv_seq_device,
                                             a.seq_used_q_device, a.seq_used_kv_device, a.workspace_device,
                                             a.tiling_device, a.scale_value, a.softcap_value, a.num_blocks,
                                             a.max_num_blocks_per_batch, a.kv_seqlen_allocated, a.storage, t.mask,
                                             t.packed, t.maskStride, t.packedStride);
}

template <class DType, bool Paged, bool Lse>
void LaunchSoftcap(const FwdLaunchArgs& a, const TreeArgs& t)
{
    if (a.has_softcap) {
        Launch<DType, Paged, Lse, true>(a, t);
    } else {
        Launch<DType, Paged, Lse, false>(a, t);
    }
}

template <class DType, bool Paged>
void LaunchLse(const FwdLaunchArgs& a, const TreeArgs& t)
{
    if (a.lse_mode) {
        LaunchSoftcap<DType, Paged, true>(a, t);
    } else {
        LaunchSoftcap<DType, Paged, false>(a, t);
    }
}

template <class DType>
void LaunchCache(const FwdLaunchArgs& a, const TreeArgs& t)
{
    if (a.paged_kv) {
        LaunchLse<DType, true>(a, t);
    } else {
        LaunchLse<DType, false>(a, t);
    }
}

} // namespace

void launch_tree_fwd(const FwdLaunchArgs& a, const TreeArgs& t)
{
    if (a.is_bf16) {
        LaunchCache<bfloat16_t>(a, t);
    } else {
        LaunchCache<half>(a, t);
    }
}

} // namespace fa3_mask
