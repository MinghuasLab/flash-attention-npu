// Copyright (c) 2026, Minghua Shen.

// Backward dispatch for full-tile D192 and D256 GQA.
#define FAGGeneral FAGGeneralDense
#define FAG_DENSE_PIPE
#define MmadAtlasA2FagSdp MmadAtlasA2FagSdpDense
// Keep the dense template instantiations separate from the standard backward kernels.
#define FlashAttentionScoreGrad FlashAttentionScoreGradDense
#define TypeSelector DenseTypeSelector
#define MmadAtlasA2FagdQKV MmadAtlasA2FagdQKVDense
#define EpilogueAtlasA2FAGPost EpilogueAtlasA2FAGPostPacked
#include "bwd_dispatch_common.hpp"
#undef EpilogueAtlasA2FAGPost
#undef MmadAtlasA2FagdQKV
#undef TypeSelector
#undef FlashAttentionScoreGrad
#undef MmadAtlasA2FagSdp
#undef FAG_DENSE_PIPE
#undef FAGGeneral

namespace {
template <class Element, uint32_t Layout, DTemplateType Dim>
void LaunchDense(const BwdLaunchArgs& a, uint8_t* scoreWorkspace)
{
    auto launch = [a, scoreWorkspace]() -> int {
        FAGGeneralDense<Dim, Element, Layout, false, 0, 0, false, false, false><<<a.blockDim, nullptr, a.aclStream>>>(
            a.fftsAddr, a.dOutDevice, a.qDevice, a.kDevice, a.vDevice, a.outDevice, nullptr, a.attenMaskDevice,
            a.softMaxLseDevice, a.cuSeqQlenDevice, a.cuSeqKvlenDevice, a.seqUsedQDevice, a.seqUsedKvDevice, a.dqDevice,
            a.dkDevice, a.dvDevice, scoreWorkspace, a.workspaceDevice, a.tilingDevice);
        return 0;
    };
    fa_bridge::run_op_api_v2("ascendc_fag_general", launch);
}
} // namespace

void launch_bwd_dense(const BwdLaunchArgs& a, uint8_t* scoreWorkspace, bool isTnd)
{
    if (a.qk_headdim_kernel == 192) {
        if (a.is_bf16)
            LaunchDense<bfloat16_t, TND, DTemplateType::Aligned192>(a, nullptr);
        else
            LaunchDense<half, TND, DTemplateType::Aligned192>(a, nullptr);
    } else if (isTnd) {
        if (a.is_bf16)
            LaunchDense<bfloat16_t, TND, DTemplateType::Aligned256>(a, nullptr);
        else
            LaunchDense<half, TND, DTemplateType::Aligned256>(a, nullptr);
    } else if (a.is_bf16)
        LaunchDense<bfloat16_t, BSND, DTemplateType::Aligned256>(a, nullptr);
    else
        LaunchDense<half, BSND, DTemplateType::Aligned256>(a, nullptr);
}
