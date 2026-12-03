#pragma once
#include "fag_bwd_dispatch.hpp"

// Device implementations with a different per-task layout have distinct types.
#define FAG_COLUMN_SCHEDULE_KERNEL
#define FAGBlockInfo FAGColumnBlockInfo
#define FagPost FagColumnPost
#define FagPre FagColumnPre
#define FagSoftmaxGradFront FagColumnSoftmaxGradFront
#define MmadAscend950FagSdP MmadAscend950FagColumnSdP
#define MmadAscend950FagdQKV MmadAscend950FagColumndQKV
#define EpilogueAscend950FAGSubMul EpilogueAscend950FAGColumnSubMul
#define FlashAttentionScoreGrad950 FlashAttentionColumnScoreGrad950
#include "fag_kernel.cpp"
#undef FlashAttentionScoreGrad950
#undef EpilogueAscend950FAGSubMul
#undef MmadAscend950FagdQKV
#undef MmadAscend950FagSdP
#undef FagSoftmaxGradFront
#undef FagPre
#undef FagPost
#undef FAGBlockInfo
#undef FAG_COLUMN_SCHEDULE_KERNEL

namespace fag_bwd {
template <typename T, Layout L>
void LaunchDetColumns(const LaunchArgs& a, bool singleVec)
{
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        if (a.groupedDkInUb) {
            detail::WithBool(a.isCausal, [&](auto masked) {
                const auto launchGroup = [&](auto group) {
                    FlashAttentionV3Bwd950<T, L, decltype(masked)::value, true, false, false, false, true, 0,
                                           decltype(group)::value><<<a.launchBlockDim, nullptr, a.aclStream>>>(
                        a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse, a.cuSeqQ, a.cuSeqKv, a.seqUsedQ,
                        a.seqUsedKv, a.dq, a.dk, a.dv, a.workspace, a.tiling);
                };
                if (a.groupedHeadCount == 1)
                    launchGroup(std::integral_constant<unsigned, 1>{});
                else
                    launchGroup(std::integral_constant<unsigned, 4>{});
            });
            return;
        }
    }
    if constexpr ((L == Layout::TND || L == Layout::BSND) && std::is_same_v<T, bfloat16_t>) {
        if (a.shortFoldGqa) {
            FlashAttentionV3Bwd950<T, L, true, true, false, false, false, true, 0, 0, 0, false, true>
                <<<a.launchBlockDim, nullptr, a.aclStream>>>(a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse,
                                                             a.cuSeqQ, a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq, a.dk,
                                                             a.dv, a.workspace, a.tiling);
            return;
        }
        if (a.wideDenseSwizzle) {
            FlashAttentionV3Bwd950<T, L, false, true, false, false, false, true, 0, 0, 0, true>
                <<<a.launchBlockDim, nullptr, a.aclStream>>>(a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse,
                                                             a.cuSeqQ, a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq, a.dk,
                                                             a.dv, a.workspace, a.tiling);
            return;
        }
        if (a.sharedTileCount != 0) {
            const auto launchShared = [&](auto tiles) {
                FlashAttentionV3Bwd950<T, L, false, true, false, false, false, true, 0, 0, decltype(tiles)::value>
                    <<<a.launchBlockDim, nullptr, a.aclStream>>>(a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse,
                                                                 a.cuSeqQ, a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq,
                                                                 a.dk, a.dv, a.workspace, a.tiling);
            };
            if (a.sharedTileCount == 4)
                launchShared(std::integral_constant<unsigned, 4>{});
            else
                launchShared(std::integral_constant<unsigned, 8>{});
            return;
        }
        if (a.fixedDetDim) {
            detail::WithBool(a.isCausal, [&](auto masked) {
                if (a.fixedDetDim == 128) {
                    FlashAttentionV3Bwd950<T, L, decltype(masked)::value, true, false, false, false, true, 128>
                        <<<a.launchBlockDim, nullptr, a.aclStream>>>(a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse,
                                                                     a.cuSeqQ, a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq,
                                                                     a.dk, a.dv, a.workspace, a.tiling);
                } else {
                    FlashAttentionV3Bwd950<T, L, decltype(masked)::value, true, false, false, false, true, 256>
                        <<<a.launchBlockDim, nullptr, a.aclStream>>>(a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse,
                                                                     a.cuSeqQ, a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq,
                                                                     a.dk, a.dv, a.workspace, a.tiling);
                }
            });
            return;
        }
    }
    detail::WithBool(singleVec, [&](auto sv) {
        detail::WithBool(a.isCausal, [&](auto masked) {
            detail::WithBool(a.isSoftcap, [&](auto softcap) {
                FlashAttentionV3Bwd950<T, L, decltype(masked)::value, true, decltype(softcap)::value,
                                       decltype(sv)::value, false, true><<<a.launchBlockDim, nullptr, a.aclStream>>>(
                    a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse, a.cuSeqQ, a.cuSeqKv, a.seqUsedQ, a.seqUsedKv,
                    a.dq, a.dk, a.dv, a.workspace, a.tiling);
            });
        });
    });
}
} // namespace fag_bwd
