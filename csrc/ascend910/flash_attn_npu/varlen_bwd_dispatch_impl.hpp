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

// OpCommand: main wraps the varlen-bwd launch in an OpCommand context for aicpu
// op tracking (RunOpApiV2("ascendc_fag", ...)); preserved through extraction.
#include "torch_npu/csrc/framework/OpCommand.h"

// mha_varlen_bwd.cpp provides the FAG::FAGVarlenOpt kernel template, the FAG
// namespace, and MaskType / InputLayout (via fag_common/common_header.h).
#include "mha_varlen_bwd.cpp"

template <typename DType, MaskType maskType, bool HasSoftcap, bool HasAlibi, bool HasDropout = false>
inline void LaunchVarlenBwdKernel(const VarlenBwdLaunchArgs& a, uint8_t* ptrDump)
{
    FAG::FAGVarlenOpt<DType, maskType, InputLayout::TND, HasSoftcap, HasAlibi, HasDropout>
        <<<a.blockDim, nullptr, a.aclStream>>>(
            a.fftsAddr, a.qDevice, a.kDevice, a.vDevice, a.dOutDevice, nullptr, nullptr, nullptr,
            HasDropout ? a.dropMaskDevice : nullptr, nullptr, a.attenMaskDevice, a.softMaxLseDevice, nullptr,
            a.outDevice, nullptr, a.cuSeqQlenDevice, a.cuSeqKvlenDevice, nullptr, nullptr, a.dqDevice, a.dkDevice,
            a.dvDevice, a.alibiSlopesDevice, a.workspaceDevice, a.tilingDevice, ptrDump,
            HasDropout ? a.dropMaskMaxQ : 0, HasDropout ? a.dropMaskRowBytes : 0, HasDropout ? a.dropoutScale : 1.0f);
}

template <typename DType, bool HasSoftcap, bool HasAlibi, bool HasDropout = false>
inline void LaunchVarlenBwdMaskVariant(const VarlenBwdLaunchArgs& a, uint8_t* ptrDump)
{
    if (a.is_causal) {
        LaunchVarlenBwdKernel<DType, MaskType::MASK_CAUSAL, HasSoftcap, HasAlibi, HasDropout>(a, ptrDump);
    } else {
        LaunchVarlenBwdKernel<DType, MaskType::NO_MASK, HasSoftcap, HasAlibi, HasDropout>(a, ptrDump);
    }
}

template <typename DType>
void launch_varlen_bwd_impl(const VarlenBwdLaunchArgs& a)
{
    auto fag_varlen_opt_call = [=]() -> int {
        uint8_t* ptrDump = nullptr;
#if defined(ENABLE_ASCENDC_DUMP)
        aclCheck(aclrtMalloc(reinterpret_cast<void**>(&ptrDump), ALL_DUMPSIZE, ACL_MEM_MALLOC_HUGE_FIRST));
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
    at_npu::native::OpCommand::RunOpApiV2("ascendc_fag", fag_varlen_opt_call);
}
