// Copyright (c) 2026, Minghua Shen.

//
// Shared implementation of the v2 varlen backward FAGVarlenOpt dispatch. Included
// by the generated autogen/varlen_bwd_dispatch_<dtype>.cpp stubs, each of which
// explicitly instantiates launch_varlen_bwd_impl<DType> for its dtype only.
//
// ADAPTATION vs opt_compiler: main wraps the FAGVarlenOpt launch in an
// at_npu::native::OpCommand::RunOpApiV2("ascendc_fag", ...) context (for aicpu
// op tracking). That wrapper is preserved here — no semantic change.

#pragma once

#include "varlen_bwd_dispatch.hpp"

// Standard headers the CATLASS/FAG headers assume visible.
#include <algorithm>
#include <cstring>
#include <limits>

// The varlen-bwd launch is wrapped in an OpCommand context through the
// host-implemented bridge below; this kernel-side header must stay free of
// torch/torch_npu includes (the ASC frontend cannot parse torch >= 2.14's
// C++20 headers).
#include <functional>

namespace fa_bridge {
void run_op_api_v2(const char* op_name, const std::function<int()>& func);
// Both toolchains compile this header against the same libstdc++; pin the
// std::function size so a representation divergence between the ASC and host
// frontends becomes a compile error instead of a callback corruption.
static_assert(sizeof(std::function<int()>) == 32, "cross-frontend std::function ABI");
} // namespace fa_bridge

// mha_varlen_bwd.cpp provides the FAG::FAGVarlenOpt kernel template, the FAG
// namespace, and MaskType / InputLayout (via fag_common/common_header.h).
#include "mha_varlen_bwd.cpp"

template <typename DType, MaskType maskType, bool HasSoftcap, bool HasAlibi, bool HasDropout = false,
          uint32_t FixedHeadDim = 0>
inline void LaunchVarlenBwdKernel(const VarlenBwdLaunchArgs& a, uint8_t* ptrDump)
{
    FAG::FAGVarlenOpt<DType, maskType, InputLayout::TND, HasSoftcap, HasAlibi, FixedHeadDim, HasDropout>
        <<<a.blockDim, nullptr, a.aclStream>>>(
            a.fftsAddr, a.qDevice, a.kDevice, a.vDevice, a.dOutDevice, nullptr, nullptr, nullptr,
            HasDropout ? a.dropMaskDevice : nullptr, nullptr, a.attenMaskDevice, a.softMaxLseDevice, nullptr,
            a.outDevice, nullptr, a.cuSeqQlenDevice, a.cuSeqKvlenDevice, nullptr, nullptr, a.dqDevice, a.dkDevice,
            a.dvDevice, a.alibiSlopesDevice, a.workspaceDevice, a.tilingDevice, ptrDump);
}

template <typename DType, bool HasSoftcap, bool HasAlibi, bool HasDropout = false, uint32_t FixedHeadDim = 0>
inline void LaunchVarlenBwdMaskVariant(const VarlenBwdLaunchArgs& a, uint8_t* ptrDump)
{
    if (a.is_causal) {
        LaunchVarlenBwdKernel<DType, MaskType::MASK_CAUSAL, HasSoftcap, HasAlibi, HasDropout, FixedHeadDim>(a, ptrDump);
    } else {
        LaunchVarlenBwdKernel<DType, MaskType::NO_MASK, HasSoftcap, HasAlibi, HasDropout, FixedHeadDim>(a, ptrDump);
    }
}

template <typename DType>
void launch_varlen_bwd_impl(const VarlenBwdLaunchArgs& a)
{
    auto fag_varlen_opt_call = [=]() -> int {
        uint8_t* ptrDump = nullptr;
#if defined(ENABLE_ASCENDC_DUMP)
        aclCheck(aclrtMalloc(reinterpret_cast<void**>(&ptrDump), ALL_DUMPSIZE, ACL_MEM_MALLOC_HUGE_FIRST));
#else
        if constexpr (std::is_same_v<DType, bfloat16_t>) {
            if (!a.has_dropout && !a.is_softcap && !a.has_alibi) {
                if (a.fixed_head_dim == 128) {
                    LaunchVarlenBwdMaskVariant<DType, false, false, false, 128>(a, ptrDump);
                    return 0;
                }
                if (a.fixed_head_dim == 256) {
                    LaunchVarlenBwdMaskVariant<DType, false, false, false, 256>(a, ptrDump);
                    return 0;
                }
            }
        }
#endif
        if (a.has_dropout) {
            LaunchVarlenBwdMaskVariant<DType, false, false, true>(a, ptrDump);
#if defined(ENABLE_ASCENDC_DUMP)
        } else {
            LaunchVarlenBwdKernel<DType, MaskType::NO_MASK, false, false>(a, ptrDump);
        }
        aclCheck(aclrtSynchronizeStream(a.aclStream));
        Adx::AdumpPrintWorkSpace(ptrDump, ALL_DUMPSIZE, a.aclStream, "device_fag");
        aclCheck(aclrtFree(ptrDump));
#else
        } else if (a.is_softcap && a.has_alibi) {
            LaunchVarlenBwdMaskVariant<DType, true, true>(a, ptrDump);
        } else if (a.has_alibi) {
            LaunchVarlenBwdMaskVariant<DType, false, true>(a, ptrDump);
        } else if (a.is_softcap) {
            LaunchVarlenBwdMaskVariant<DType, true, false>(a, ptrDump);
        } else {
            LaunchVarlenBwdMaskVariant<DType, false, false>(a, ptrDump);
        }
#endif
        return 0;
    };
    fa_bridge::run_op_api_v2("ascendc_fag", fag_varlen_opt_call);
}

// Each autogen TU ends with the explicit instantiation definition of its own
// dtype. Declaring both extern here keeps launch_varlen_bwd_dispatch() below from
// instantiating the two of them in every TU that includes this header,
// which would undo the per-TU split.
extern template void launch_varlen_bwd_impl<bfloat16_t>(const VarlenBwdLaunchArgs& a);
extern template void launch_varlen_bwd_impl<half>(const VarlenBwdLaunchArgs& a);

// Dtype-agnostic host entry (declared in varlen_bwd_dispatch.hpp): the
// is_bf16 selection happens here, device-side, so host TUs never name the
// ASC dtype types. gnu::used forces emission (no device TU calls it
// directly); references the per-dtype instantiations in the autogen TUs.
[[gnu::used]] inline void launch_varlen_bwd_dispatch(const VarlenBwdLaunchArgs& a)
{
    if (a.is_bf16) {
        launch_varlen_bwd_impl<bfloat16_t>(a);
    } else {
        launch_varlen_bwd_impl<half>(a);
    }
}
