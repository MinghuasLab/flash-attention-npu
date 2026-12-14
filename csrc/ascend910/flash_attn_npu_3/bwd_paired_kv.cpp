// Copyright (c) 2026, Minghua Shen.

// Backward dispatch for dense D128 GQA with paired query tiles.
#define FAGGeneral FAGGeneralCube1Experiment
#define FAG_KV_OWNER_PAIR
// Keep the paired KV template instantiations separate from the standard backward kernels.
#define FlashAttentionScoreGrad FlashAttentionScoreGradPairedKv
#define TypeSelector PairedKvTypeSelector
#define MmadAtlasA2FagdQKV MmadAtlasA2FagdQKVPairs
#define EpilogueAtlasA2FAGPost EpilogueAtlasA2FAGPostPacked
#include "bwd_dispatch_common.hpp"
#undef EpilogueAtlasA2FAGPost
#undef MmadAtlasA2FagdQKV
#undef TypeSelector
#undef FlashAttentionScoreGrad
#undef FAG_KV_OWNER_PAIR
#undef FAGGeneral

namespace {
template <class Element, uint32_t Layout>
void LaunchPairedKv(const BwdLaunchArgs& a, uint8_t* scoreWorkspace)
{
    auto launch = [a, scoreWorkspace]() -> int {
        FAGGeneralCube1Experiment<DTemplateType::Aligned128, Element, Layout, false, 0, 0, false, false, false>
            <<<a.blockDim, nullptr, a.aclStream>>>(
                a.fftsAddr, a.dOutDevice, a.qDevice, a.kDevice, a.vDevice, a.outDevice, nullptr, a.attenMaskDevice,
                a.softMaxLseDevice, a.cuSeqQlenDevice, a.cuSeqKvlenDevice, a.seqUsedQDevice, a.seqUsedKvDevice,
                a.dqDevice, a.dkDevice, a.dvDevice, scoreWorkspace, a.workspaceDevice, a.tilingDevice);
        return 0;
    };
    fa_bridge::run_op_api_v2("ascendc_fag_general", launch);
}
} // namespace

void launch_bwd_paired_kv(const BwdLaunchArgs& a, uint8_t* scoreWorkspace, bool isTnd)
{
    if (isTnd) {
        if (a.is_bf16) {
            LaunchPairedKv<bfloat16_t, TND>(a, scoreWorkspace);
        } else {
            LaunchPairedKv<half, TND>(a, scoreWorkspace);
        }
    } else if (a.is_bf16) {
        LaunchPairedKv<bfloat16_t, BSND>(a, scoreWorkspace);
    } else {
        LaunchPairedKv<half, BSND>(a, scoreWorkspace);
    }
}
