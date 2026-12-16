// Copyright (c) 2026, Minghua Shen.

// Keep kernel definitions in the generated dtype/layout/softcap
// translation units. The Python binding only needs this launch interface.

#pragma once

#include <cstdint>
#include <cstddef>
#include <type_traits>
#include "acl/acl.h"

struct BwdLaunchArgs {
    uint32_t blockDim;
    aclrtStream aclStream;
    uint64_t fftsAddr;
    bool is_bf16;
    bool is_softcap;
    bool has_attn_mask;
    bool deterministic;
    bool original_qk_gt_v;      // Semantic head dimensions before API padding.
    uint32_t qk_headdim_kernel; // 64 / 128 / 192 / 256 / 512
    uint32_t v_headdim_kernel;  // v/dout headdim 桶值；qk > v 时走 MLA 专用配置（host 保证 qk<=192、v<=128）
    uint8_t* dOutDevice;
    uint8_t* qDevice;
    uint8_t* kDevice;
    uint8_t* vDevice;
    uint8_t* outDevice;
    uint8_t* attenMaskDevice; // may be nullptr when has_attn_mask is false
    uint8_t* softMaxLseDevice;
    uint8_t* cuSeqQlenDevice;  // may be nullptr in BSND mode
    uint8_t* cuSeqKvlenDevice; // may be nullptr in BSND mode
    uint8_t* seqUsedQDevice;   // per-batch used Q lengths (seqused_q); nullptr when absent
    uint8_t* seqUsedKvDevice;  // per-batch used KV lengths (seqused_k); nullptr when absent
    uint8_t* dqDevice;
    uint8_t* dkDevice;
    uint8_t* dvDevice;
    uint8_t* workspaceDevice;
    uint8_t* tilingDevice;
};

// Cross-frontend ABI guard: the host TU builds this struct and the autogen
// ASC TUs consume it; both toolchains compile this header, so the pinned
// offsets turn any layout divergence into a compile error instead of a
// silent cross-frontend mismatch.
static_assert(std::is_trivially_copyable<BwdLaunchArgs>::value, "cross-frontend launch ABI");
static_assert(std::is_standard_layout<BwdLaunchArgs>::value, "cross-frontend launch ABI");
static_assert(offsetof(BwdLaunchArgs, blockDim) == 0, "cross-frontend launch ABI");
static_assert(offsetof(BwdLaunchArgs, aclStream) == 8, "cross-frontend launch ABI");
static_assert(offsetof(BwdLaunchArgs, fftsAddr) == 16, "cross-frontend launch ABI");
static_assert(offsetof(BwdLaunchArgs, is_bf16) == 24, "cross-frontend launch ABI");
static_assert(offsetof(BwdLaunchArgs, is_softcap) == 25, "cross-frontend launch ABI");
static_assert(offsetof(BwdLaunchArgs, has_attn_mask) == 26, "cross-frontend launch ABI");
static_assert(offsetof(BwdLaunchArgs, deterministic) == 27, "cross-frontend launch ABI");
static_assert(offsetof(BwdLaunchArgs, original_qk_gt_v) == 28, "cross-frontend launch ABI");
static_assert(offsetof(BwdLaunchArgs, qk_headdim_kernel) == 32, "cross-frontend launch ABI");
static_assert(offsetof(BwdLaunchArgs, v_headdim_kernel) == 36, "cross-frontend launch ABI");
static_assert(offsetof(BwdLaunchArgs, dOutDevice) == 40, "cross-frontend launch ABI");
static_assert(offsetof(BwdLaunchArgs, tilingDevice) == 160, "cross-frontend launch ABI");
// Per-(dtype, layout) implementation, defined in
// autogen/bwd_dispatch_<dtype>_<layout>(_<softcap>).cpp via
// bwd_dispatch_common.hpp. Each TU instantiates its own (dtype, layout,
// softcap) triple. kInputLayout is BSND (0), TND (1), or BNSD (2) from
// fag_kernel_common.hpp.

void launch_bwd_dense(const BwdLaunchArgs&, uint8_t*, bool);
void launch_bwd_paired_kv(const BwdLaunchArgs& args, uint8_t* scoreWorkspace, bool isTnd);

template <typename DType, uint32_t kInputLayout, bool HasSoftcap>
void bwd_dispatch_run(const BwdLaunchArgs& a);

// Dtype-agnostic entry (is_bf16 x softcap x layout selection happens
// device-side), defined in bwd_dispatch_common.hpp. Host TUs call this so they
// never name the ASC dtype types (unavailable to the host frontend for
// torch >= 2.14 builds).
void launch_bwd_dispatch(uint32_t layout, const BwdLaunchArgs& a);

// Runtime entry: kInputLayout is fixed at the call site.
template <uint32_t kInputLayout>
inline void launch_bwd(const BwdLaunchArgs& a)
{
    launch_bwd_dispatch(kInputLayout, a);
}
