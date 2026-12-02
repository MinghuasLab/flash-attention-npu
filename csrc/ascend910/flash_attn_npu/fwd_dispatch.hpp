/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 */

#pragma once

#include <cstdint>
#include <cstddef>
#include <type_traits>
#include "acl/acl.h"

// The layout enum (KernelCommon::FaiKenel::inputLayout) must be visible here so
// FwdLaunchArgs can carry it and launch_fwd can dispatch on it. kernel_common.hpp
// needs kernel_operator.h for __aicore__ / GM_ADDR: kernel TUs take it from
// kernel_operator.h, host TUs from this extension's host_compat.hpp, so this adds no new
// CATLASS/kernel-template cost.
#if defined(__CCE__)
#include "kernel_operator.h"
#endif
#include "kernel_common.hpp"

struct FwdLaunchArgs {
    uint32_t blockDim;
    aclrtStream aclStream;
    uint64_t fftsAddr;
    bool is_bf16;
    bool paged_KV;
    bool is_causal;
    bool is_local;        // sliding-window attention (MASK_SWA)
    bool flashDecodeFlag; // only meaningful for the BSND (kvcache) path
    bool has_softcap;
    bool return_softmax = false;
    bool has_dropout = false;
    KernelCommon::FaiKenel::inputLayout layout = KernelCommon::FaiKenel::inputLayout::BSND;
    int64_t kv_seqlen_allocated = 0; // Dense cache capacity, or BNSD fixed-attention KV head-plane width.
    uint8_t* alibiSlopesDevice;
    uint8_t* qDevice;
    uint8_t* kDevice;
    uint8_t* vDevice;
    uint8_t* kNewDevice;       // may be nullptr when append-KV is disabled
    uint8_t* vNewDevice;       // may be nullptr when append-KV is disabled
    uint8_t* maskDevice;       // may be nullptr when is_causal is false
    uint8_t* blockTableDevice; // may be nullptr when paged_KV is false
    uint8_t* oDevice;
    uint8_t* softmaxLseDevice;
    uint8_t* qSeqDevice;
    uint8_t* kvSeqDevice;
    uint8_t* workspaceDevice;
    uint8_t* tilingDevice;
};

// Cross-frontend ABI guard: the host TU builds FwdLaunchArgs and ASC TUs
// consume it; both toolchains compile this header (-std=c++17 on the ASC
// side, C++17/C++20 on the host side), so these pinned offsets turn any
// header-region layout divergence into a compile error instead of a silent
// cross-frontend mismatch.
static_assert(std::is_trivially_copyable<FwdLaunchArgs>::value, "cross-frontend launch ABI");
static_assert(std::is_standard_layout<FwdLaunchArgs>::value, "cross-frontend launch ABI");
static_assert(offsetof(FwdLaunchArgs, alibiSlopesDevice) == 48, "cross-frontend launch ABI");

// Per-(dtype, layout) implementation, defined in autogen/fwd_dispatch_<dtype>_<layout>.cpp.
// Each TU instantiates one launch_fwd_impl<DType, kLayout> (BSND: 6 FAInfer variants,
// TND: 4, BNSD: 6) via fwd_dispatch_impl.hpp.
template <typename DType, KernelCommon::FaiKenel::inputLayout kLayout>
void launch_fwd_impl(const FwdLaunchArgs& a);

// Dtype/layout-agnostic entry, defined in fwd_dispatch_impl.hpp. Host TUs
// call this so they never name the ASC dtype types (unavailable to the host
// frontend that compiles flash_api.cpp for torch >= 2.14).
void launch_fwd_dispatch(const FwdLaunchArgs& a);

// Runtime entry: pick the layout carried by a.layout, then the dtype, then dispatch
// to the matching (dtype, layout) TU.
inline void launch_fwd(const FwdLaunchArgs& a)
{
    launch_fwd_dispatch(a);
}
