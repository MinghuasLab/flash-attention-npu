// Copyright (c) 2026, Minghua Shen.

#include "../../ascend910/flash_attn_npu_3/fwd_dispatch.hpp"
#include "../common/tree_launch.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "tree_kernel.hpp"
#include "../common/width_kernel.hpp"

namespace fa3_mask {
namespace {

template <class DType, bool Paged, bool HasSoftcap>
void LaunchTree(const FwdLaunchArgs& a, const TreeArgs& t)
{
    Fa3Tree910::TreeInfer<DType, Paged, HasSoftcap><<<a.launchBlockDim, nullptr, a.aclStream>>>(
        a.fftsAddr, a.qDevice, a.kDevice, a.vDevice, a.blockTableDevice, a.oDevice, a.softmaxLseDevice, a.qSeqDevice,
        a.kvSeqDevice, a.workspaceDevice, a.tiling, a.sequsedQDevice, a.sequsedKVDevice, a.kv_seqlen_allocated,
        a.qvDevice, t.mask, t.packed, t.maskStride, t.packedStride);
}

template <class DType, bool Paged>
void LaunchTreeSoftcap(const FwdLaunchArgs& a, const TreeArgs& t)
{
    if (a.has_softcap) {
        LaunchTree<DType, Paged, true>(a, t);
    } else {
        LaunchTree<DType, Paged, false>(a, t);
    }
}

template <class DType>
void LaunchTreeTyped(const FwdLaunchArgs& a, const TreeArgs& t)
{
    if (a.paged_KV) {
        LaunchTreeSoftcap<DType, true>(a, t);
    } else {
        LaunchTreeSoftcap<DType, false>(a, t);
    }
}

} // namespace

void launch_tree_fwd(const FwdLaunchArgs& a, const TreeArgs& t)
{
    if (a.is_bf16) {
        LaunchTreeTyped<bfloat16_t>(a, t);
    } else {
        LaunchTreeTyped<half>(a, t);
    }
}

} // namespace fa3_mask
