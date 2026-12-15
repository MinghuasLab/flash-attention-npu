// Copyright (c) 2026, Minghua Shen.

#pragma once

#include "fwd_dispatch.hpp"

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

#include "mha_fwd_kvcache.cpp"

// 8-parameter FAInfer: Q/KV/accumulator types, paged, mask/layout, LSE mode, softcap.
#define FWD_LAUNCH(DTYPE, PAGED, MASK_TYPE, LAYOUT_TYPE, SOFTCAP)                                                      \
    SplitFuse::FAInfer<DTYPE, DTYPE, float, PAGED, MASK_TYPE, LAYOUT_TYPE, Catlass::Epilogue::LseModeT::OUT_ONLY,      \
                       SOFTCAP><<<launchBlockDim, nullptr, aclStream>>>(                                               \
        fftsAddr, qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, softmaxLseDevice, qSeqDevice,      \
        kvSeqDevice, workspaceDevice, tiling, kNewDevice, vNewDevice, sequsedQDevice, sequsedKVDevice,                 \
        kvSeqlenAllocated, qvDevice, maskPackedDevice)

// BOOL_SWITCH-style helper (idea from static_switch.h in flash-attention): each
// branch fixes the runtime bool as a named constexpr flag, so the dispatch
// below reads named flags instead of bare true/false literals. Statement-form
// (no lambda/return) to match the statement-style macros already used here;
// both branches are compiled, so the set of FAInfer instantiations is
// unchanged.
#define FWD_BOOL_SWITCH(COND, CONST_NAME, ...)                                                                         \
    do {                                                                                                               \
        if (COND) {                                                                                                    \
            constexpr bool CONST_NAME = true;                                                                          \
            __VA_ARGS__                                                                                                \
        } else {                                                                                                       \
            constexpr bool CONST_NAME = false;                                                                         \
            __VA_ARGS__                                                                                                \
        }                                                                                                              \
    } while (0)

#define FWD_MASK_SWITCH(IS_LOCAL, IS_CAUSAL, IS_TREE, CONST_NAME, ...)                                                 \
    do {                                                                                                               \
        if constexpr (LAYOUT != FaiKenel::inputLayout::TND) {                                                          \
            if (IS_LOCAL) {                                                                                            \
                constexpr auto CONST_NAME = FaiKenel::MaskType::MASK_SWA;                                              \
                __VA_ARGS__                                                                                            \
            } else if (IS_CAUSAL) {                                                                                    \
                constexpr auto CONST_NAME = FaiKenel::MaskType::MASK_CAUSAL;                                           \
                __VA_ARGS__                                                                                            \
            } else {                                                                                                   \
                constexpr auto CONST_NAME = FaiKenel::MaskType::NO_MASK;                                               \
                __VA_ARGS__                                                                                            \
            }                                                                                                          \
        } else {                                                                                                       \
            if (IS_TREE) {                                                                                             \
                constexpr auto CONST_NAME = FaiKenel::MaskType::MASK_TREE;                                             \
                __VA_ARGS__                                                                                            \
            } else if (IS_LOCAL) {                                                                                     \
                constexpr auto CONST_NAME = FaiKenel::MaskType::MASK_SWA;                                              \
                __VA_ARGS__                                                                                            \
            } else if (IS_CAUSAL) {                                                                                    \
                constexpr auto CONST_NAME = FaiKenel::MaskType::MASK_CAUSAL;                                           \
                __VA_ARGS__                                                                                            \
            } else {                                                                                                   \
                constexpr auto CONST_NAME = FaiKenel::MaskType::NO_MASK;                                               \
                __VA_ARGS__                                                                                            \
            }                                                                                                          \
        }                                                                                                              \
    } while (0)

template <typename DType, FaiKenel::inputLayout kLayout>
void launch_fwd_dtype(const FwdLaunchArgs& a)
{
    constexpr auto LAYOUT = kLayout;

    const uint32_t launchBlockDim = a.launchBlockDim;
    const aclrtStream aclStream = a.aclStream;
    const uint64_t fftsAddr = a.fftsAddr;
    const bool paged_KV = a.paged_KV;
    const bool is_causal = a.is_causal;
    const bool is_local = a.is_local;
    const bool has_softcap = a.has_softcap;
    uint8_t* qDevice = a.qDevice;
    uint8_t* kDevice = a.kDevice;
    uint8_t* vDevice = a.vDevice;
    uint8_t* kNewDevice = a.kNewDevice;
    uint8_t* vNewDevice = a.vNewDevice;
    uint8_t* maskDevice = a.maskDevice;
    uint8_t* blockTableDevice = a.blockTableDevice;
    uint8_t* oDevice = a.oDevice;
    uint8_t* softmaxLseDevice = a.softmaxLseDevice;
    uint8_t* qSeqDevice = a.qSeqDevice;
    uint8_t* kvSeqDevice = a.kvSeqDevice;
    uint8_t* workspaceDevice = a.workspaceDevice;
    const FAInferTilingParams tiling = a.tiling;
    uint8_t* sequsedQDevice = a.sequsedQDevice;
    uint8_t* sequsedKVDevice = a.sequsedKVDevice;
    const int64_t kvSeqlenAllocated = a.kv_seqlen_allocated;
    uint8_t* qvDevice = a.qvDevice;
    uint8_t* maskPackedDevice = a.maskPackedDevice;
    const bool has_tree_mask = a.hasTreeMask && (a.maskDevice != nullptr || a.maskPackedDevice != nullptr);
    // Both native entry points reject paged KV for BNSD.
    FWD_BOOL_SWITCH(paged_KV, Paged, {
        constexpr bool IsPaged = Paged && kLayout != FaiKenel::inputLayout::BNSD;
        FWD_MASK_SWITCH(is_local, is_causal, has_tree_mask, MaskType, {
            FWD_BOOL_SWITCH(has_softcap, HasSoftcap, { FWD_LAUNCH(DType, IsPaged, MaskType, LAYOUT, HasSoftcap); });
        });
    });
}

#undef FWD_MASK_SWITCH
#undef FWD_BOOL_SWITCH
#undef FWD_LAUNCH

// Each autogen TU ends with the explicit instantiation definition of its own
// (dtype, layout) pair. Declaring every pair extern here keeps
// launch_fwd_dispatch() below from instantiating all six of them in every TU
// that includes this header, which would undo the per-TU split.
extern template void launch_fwd_dtype<bfloat16_t, KernelCommon::FaiKenel::inputLayout::BSND>(const FwdLaunchArgs& a);
extern template void launch_fwd_dtype<bfloat16_t, KernelCommon::FaiKenel::inputLayout::TND>(const FwdLaunchArgs& a);
extern template void launch_fwd_dtype<bfloat16_t, KernelCommon::FaiKenel::inputLayout::BNSD>(const FwdLaunchArgs& a);
extern template void launch_fwd_dtype<half, KernelCommon::FaiKenel::inputLayout::BSND>(const FwdLaunchArgs& a);
extern template void launch_fwd_dtype<half, KernelCommon::FaiKenel::inputLayout::TND>(const FwdLaunchArgs& a);
extern template void launch_fwd_dtype<half, KernelCommon::FaiKenel::inputLayout::BNSD>(const FwdLaunchArgs& a);

// Dtype-agnostic host entry (declared in fwd_dispatch.hpp): the is_bf16 x
// layout selection happens here, device-side, so host TUs never name the ASC
// dtype types. References the per-(dtype, layout) instantiations spread
// across the autogen TUs; resolved at link time.
[[gnu::used]] inline void launch_fwd_dispatch(uint32_t layout, const FwdLaunchArgs& a)
{
    using Layout = KernelCommon::FaiKenel::inputLayout;
    if (a.is_bf16) {
        if (layout == static_cast<uint32_t>(Layout::BSND)) {
            launch_fwd_dtype<bfloat16_t, Layout::BSND>(a);
        } else if (layout == static_cast<uint32_t>(Layout::TND)) {
            launch_fwd_dtype<bfloat16_t, Layout::TND>(a);
        } else {
            launch_fwd_dtype<bfloat16_t, Layout::BNSD>(a);
        }
    } else {
        if (layout == static_cast<uint32_t>(Layout::BSND)) {
            launch_fwd_dtype<half, Layout::BSND>(a);
        } else if (layout == static_cast<uint32_t>(Layout::TND)) {
            launch_fwd_dtype<half, Layout::TND>(a);
        } else {
            launch_fwd_dtype<half, Layout::BNSD>(a);
        }
    }
}
