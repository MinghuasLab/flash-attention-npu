/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 */

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "fag_epilogue_pre.hpp"
#include "fag_epilogue_sfmg.hpp"
#include "fag_epilogue_op.hpp"
#include "fag_epilogue_post.hpp"
#include "fag_kernel_common.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "fag_mmad_cube1.hpp"
#include "fag_mmad_cube2.hpp"
#include "fag_mmad_cube3.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "fag_block.h"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#include "kernel_operator.h"
#include "fag_common/common_header.h"
#include "fag_common/cube_addr.h"
#include "fag_common/vector_addr.h"
using namespace Catlass;

namespace FAG {

template <class BlockMmadFAGCube1_, class BlockMmadFAGCube2_, class BlockMmadFAGCube3_, class EpilogueFAGPre_,
          class EpilogueFAGSfmg_, class EpilogueFAGOp_, class EpilogueFAGPost_, MaskType maskType = MaskType::NO_MASK,
          InputLayout inputLayout = InputLayout::TND, uint32_t FixedHeadDim = 0>
class FAGKernel {
  public:
    using BlockMmadFAGCube1 = BlockMmadFAGCube1_;
    using ArchTag = typename BlockMmadFAGCube1::ArchTag;
    using L1TileShape = typename BlockMmadFAGCube1::L1TileShape;
    using ElementA1 = typename BlockMmadFAGCube1::ElementA;
    using LayoutA1 = typename BlockMmadFAGCube1::LayoutA;
    using ElementB1 = typename BlockMmadFAGCube1::ElementB;
    using LayoutB1 = typename BlockMmadFAGCube1::LayoutB;
    using ElementC1 = typename BlockMmadFAGCube1::ElementC;
    using LayoutC1 = typename BlockMmadFAGCube1::LayoutC;

    using BlockMmadFAGCube2 = BlockMmadFAGCube2_;
    using ElementA2 = typename BlockMmadFAGCube2::ElementA;
    using LayoutA2 = typename BlockMmadFAGCube2::LayoutA;
    using ElementB2 = typename BlockMmadFAGCube2::ElementB;
    using LayoutB2 = typename BlockMmadFAGCube2::LayoutB;
    using ElementC2 = typename BlockMmadFAGCube2::ElementC;
    using LayoutC2 = typename BlockMmadFAGCube2::LayoutC;

    using BlockMmadFAGCube3 = BlockMmadFAGCube3_;
    using ElementA3 = typename BlockMmadFAGCube3::ElementA;
    using LayoutA3 = typename BlockMmadFAGCube3::LayoutA;
    using ElementB3 = typename BlockMmadFAGCube3::ElementB;
    using LayoutB3 = typename BlockMmadFAGCube3::LayoutB;
    using ElementC3 = typename BlockMmadFAGCube3::ElementC;
    using LayoutC3 = typename BlockMmadFAGCube3::LayoutC;

    using EpilogueFAGPre = EpilogueFAGPre_;
    using EpilogueFAGSfmg = EpilogueFAGSfmg_;
    using EpilogueFAGOp = EpilogueFAGOp_;
    using EpilogueFAGPost = EpilogueFAGPost_;

    /// Parameters structure
    struct Params {
        // Data members
        GM_ADDR q;
        GM_ADDR k;
        GM_ADDR v;
        GM_ADDR dout;
        GM_ADDR q_right;
        GM_ADDR k_right;
        GM_ADDR pse_shift;
        GM_ADDR drop_mask;
        GM_ADDR padding_mask;
        GM_ADDR atten_mask;
        GM_ADDR row_lse;
        GM_ADDR row_in;
        GM_ADDR out;
        GM_ADDR prefix;
        GM_ADDR cu_seq_qlen;
        GM_ADDR cu_seq_kvlen;
        GM_ADDR q_start_idx;
        GM_ADDR kv_start_idx;
        GM_ADDR dq;
        GM_ADDR dk;
        GM_ADDR dv;
        GM_ADDR alibi_slopes;
        GM_ADDR workspace;
        GM_ADDR tiling_data;
        GM_ADDR ptrDump;
        int64_t dropMaskMaxQ;
        int64_t dropMaskRowBytes;
        float dropoutScale;

        // Methods
        CATLASS_DEVICE
        Params() {}

        CATLASS_DEVICE
        Params(GM_ADDR q_, GM_ADDR k_, GM_ADDR v_, GM_ADDR dout_, GM_ADDR q_right_, GM_ADDR k_right_,
               GM_ADDR pse_shift_, GM_ADDR drop_mask_, GM_ADDR padding_mask_, GM_ADDR atten_mask_, GM_ADDR row_lse_,
               GM_ADDR row_in_, GM_ADDR out_, GM_ADDR prefix_, GM_ADDR cu_seq_qlen_, GM_ADDR cu_seq_kvlen_,
               GM_ADDR q_start_idx_, GM_ADDR kv_start_idx_, GM_ADDR dq_, GM_ADDR dk_, GM_ADDR dv_,
               GM_ADDR alibi_slopes_, GM_ADDR workspace_, GM_ADDR tiling_data_, GM_ADDR ptrDump_, int64_t dropMaskMaxQ_,
               int64_t dropMaskRowBytes_, float dropoutScale_)
            : q(q_), k(k_), v(v_), dout(dout_), q_right(q_right_), k_right(k_right_), pse_shift(pse_shift_),
              drop_mask(drop_mask_), padding_mask(padding_mask_), atten_mask(atten_mask_), row_lse(row_lse_),
              row_in(row_in_), out(out_), prefix(prefix_), cu_seq_qlen(cu_seq_qlen_), cu_seq_kvlen(cu_seq_kvlen_),
              q_start_idx(q_start_idx_), kv_start_idx(kv_start_idx_), dq(dq_), dk(dk_), dv(dv_),
              alibi_slopes(alibi_slopes_), workspace(workspace_), tiling_data(tiling_data_), ptrDump(ptrDump_),
              dropMaskMaxQ(dropMaskMaxQ_), dropMaskRowBytes(dropMaskRowBytes_), dropoutScale(dropoutScale_)
        {}
    };

    // Methods
    CATLASS_DEVICE
    FAGKernel() {}

    CATLASS_DEVICE
    void operator()(Params const& params)
    {
#ifdef __DAV_C220_CUBE__
        __gm__ FAGv2TilingData* tilingData = reinterpret_cast<__gm__ FAGv2TilingData*>(params.tiling_data);

        int64_t batch = tilingData->batch;
        const int64_t g = FixedHeadDim == 128 ? 4 : tilingData->g;
        const int64_t nheads_k = FixedHeadDim == 128 ? 2 : tilingData->kvHeadNum;
        int64_t nheads = nheads_k * g;
        const int64_t headdim = FixedHeadDim == 0 ? tilingData->qkHeadDim : FixedHeadDim;
        int64_t dqWorkSpaceOffset = tilingData->dqWorkSpaceOffset;
        int64_t dkWorkSpaceOffset = tilingData->dkWorkSpaceOffset;
        int64_t dvWorkSpaceOffset = tilingData->dvWorkSpaceOffset;
        int64_t mm1WorkspaceOffset = tilingData->mm1WorkSpaceOffset;
        int64_t mm2WorkspaceOffset = tilingData->mm2WorkSpaceOffset;
        int64_t pWorkSpaceOffset = tilingData->pWorkSpaceOffset;
        int64_t dsWorkSpaceOffset = tilingData->dsWorkSpaceOffset;

        uint32_t coreNum = tilingData->coreNum;
        int64_t mixCoreNum = (coreNum + 1) / 2;
        uint32_t seq_q_len = 0;
        uint32_t seq_k_len = 0;
        // Dual ping-pong lists: cubeAddr for Cube1/Cube2, cube3Addr for Cube3 (ROW_4).
        struct CubeAddrInfo cubeAddrInfo[2];
        struct CubeAddrInfo cube3AddrInfo[2];
        int32_t taskId = 0;
        bool running = true;
        __gm__ uint8_t* actucal_seq_q_addr = params.cu_seq_qlen;
        __gm__ uint8_t* actucal_seq_k_addr = params.cu_seq_kvlen;

        if constexpr (inputLayout == InputLayout::TND) {
            actucal_seq_q_addr = (__gm__ uint8_t*)((__gm__ int32_t*)params.cu_seq_qlen + 1);
            actucal_seq_k_addr = (__gm__ uint8_t*)((__gm__ int32_t*)params.cu_seq_kvlen + 1);
        } else {
            seq_q_len = tilingData->t1 / batch;
            seq_k_len = tilingData->t2 / batch;
        }

        const bool columnOwnership = inputLayout == InputLayout::TND && maskType == MaskType::NO_MASK &&
                                     tilingData->deterministic && !tilingData->balanceFull &&
                                     tilingData->writeFirstDq && tilingData->writeFirstDkv && g == 1 &&
                                     (headdim == 128 || headdim == 256) && tilingData->qSeqlen >= 4096 &&
                                     batch * nheads >= (headdim == 256 ? mixCoreNum : 2 * mixCoreNum);
        const bool partitionColumns = tilingData->balanceFull && tilingData->qSeqlen >= 4096 &&
                                      ((maskType == MaskType::MASK_CAUSAL && headdim == 128 && g > 1) ||
                                       (maskType == MaskType::NO_MASK && headdim == 256));
        const bool earlyPair = tilingData->balanceFull && maskType == MaskType::MASK_CAUSAL && headdim == 128 &&
                               g > 1 && tilingData->qSeqlen >= 4096;
        CubeAddr<maskType, inputLayout> cubeAddr;
        cubeAddr.init(batch, nheads, g, headdim, GetBlockIdx(), seq_q_len, seq_k_len, actucal_seq_q_addr,
                      actucal_seq_k_addr, mixCoreNum, tilingData->deterministic, tilingData->kvPartitions > 1,
                      tilingData->balanceFull, tilingData->directDq,
                      tilingData->deterministic && tilingData->qSeqlen >= 1024 &&
                          (headdim > 128 || (g == 1 && tilingData->qSeqlen >= 2048)),
                      columnOwnership, partitionColumns,
                      tilingData->causalCutCount == mixCoreNum + 1 ? tilingData->causalCuts : nullptr);

        uint32_t pingpongFlagL1A = 0;
        uint32_t pingpongFlagL1B = 0;
        uint32_t pingpongFlagL0A = 0;
        uint32_t pingpongFlagL0B = 0;
        uint32_t pingpongFlagC = 0;

        const bool keyCacheMode = columnOwnership || (partitionColumns && headdim == 256) ||
                                  (tilingData->deterministic && headdim == 128 && tilingData->qSeqlen >= 2048 &&
                                   batch * nheads < 2 * mixCoreNum);
        // Cache dS tiles in L1 between dQ and dK. Wide tasks also reuse this region
        // to retain P for the second dV head slice.
        uint32_t scoreCacheCount = 0;
        if (tilingData->deterministic && tilingData->qSeqlen >= 2048) {
            if (headdim == 256 && maskType == MaskType::NO_MASK && !columnOwnership && !partitionColumns &&
                tilingData->writeFirstDq && tilingData->writeFirstDkv && tilingData->qSeqlen % 512 == 0 &&
                (tilingData->t2 / batch) % 512 == 0) {
                scoreCacheCount = 10;
            } else if (headdim == 128 && g > 1 && keyCacheMode && !partitionColumns) {
                scoreCacheCount = 4;
            }
        }
        bool savedKey[2] = {};
        uint64_t retainedRight[2] = {};
        uint32_t retainedKLengths[2] = {};
        const bool sharedKeyPanels = (columnOwnership || partitionColumns) && headdim == 256;
        BlockMmadFAGCube1 blockMmadFAGCube1(resource, nheads, nheads_k, headdim, keyCacheMode);
        BlockMmadFAGCube2 blockMmadFAGCube2(resource, nheads, nheads_k, headdim, tilingData->writeFirstDq,
                                            tilingData->balanceFull ? tilingData->qSize : 0, keyCacheMode,
                                            scoreCacheCount);
        BlockMmadFAGCube3 blockMmadFAGCube3(resource, nheads, nheads_k, headdim, tilingData->kvPartitions,
                                            tilingData->kvSize, tilingData->writeFirstDkv, keyCacheMode,
                                            scoreCacheCount);

        while (running) {
            cubeAddrInfo[taskId % 2].taskId = taskId;
            cube3AddrInfo[taskId % 2].taskId = taskId;
            cubeAddr.addr_mapping(&cubeAddrInfo[taskId % 2], &cube3AddrInfo[taskId % 2]);
            if (cubeAddrInfo[taskId % 2].blockLength > 0) {
                const auto& shape = cube3AddrInfo[taskId % 2];
                savedKey[taskId % 2] = keyCacheMode && shape.blockLength == 1 &&
                                       (shape.addrInfo[0].ky == 256 || shape.addrInfo[0].ky == 512) &&
                                       shape.addrInfo[0].kx % 128 == 0;
                const uint32_t slot = taskId % 2;
                bool retainKeys = false;
                if (sharedKeyPanels && savedKey[slot]) {
                    const auto right = shape.addrInfo[0].right;
                    const auto columns = shape.addrInfo[0].kx;
                    retainKeys = right == retainedRight[0] && columns == retainedKLengths[0];
                    // Keep the shared L1 bank intact until the previous task finishes dQ.
                    const bool previousOwnsBank = taskId > 0 && savedKey[(taskId - 1) % 2];
                    savedKey[slot] = retainKeys || !previousOwnsBank;
                    if (savedKey[slot]) {
                        retainedRight[0] = right;
                        retainedKLengths[0] = columns;
                    }
                } else if (!sharedKeyPanels && (columnOwnership || partitionColumns)) {
                    if (savedKey[slot]) {
                        const auto right = shape.addrInfo[0].right;
                        const auto columns = shape.addrInfo[0].kx;
                        retainKeys = right == retainedRight[slot] && columns == retainedKLengths[slot];
                        retainedRight[slot] = right;
                        retainedKLengths[slot] = columns;
                    } else {
                        retainedKLengths[slot] = 0;
                    }
                }
                SetFlag();
                blockMmadFAGCube1(cubeAddrInfo[taskId % 2], (__gm__ ElementA1*)(params.q),
                                  (__gm__ ElementB1*)(params.k), (__gm__ float*)(params.workspace + mm2WorkspaceOffset),
                                  pingpongFlagL1A, pingpongFlagL0A, pingpongFlagL1B, pingpongFlagL0B, pingpongFlagC,
                                  savedKey[taskId % 2], false, retainKeys);
                blockMmadFAGCube1(cubeAddrInfo[taskId % 2], (__gm__ ElementA1*)(params.dout),
                                  (__gm__ ElementB1*)(params.v), (__gm__ float*)(params.workspace + mm1WorkspaceOffset),
                                  pingpongFlagL1A, pingpongFlagL0A, pingpongFlagL1B, pingpongFlagL0B, pingpongFlagC,
                                  false,
                                  savedKey[taskId % 2] && g > 1 && tilingData->qSeqlen >= 4096 &&
                                      cubeAddrInfo[taskId % 2].blockLength > 1);
                WaitFlag();
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(CUBE2VEC);
            }
            if (taskId > 0 && cubeAddrInfo[(taskId - 1) % 2].blockLength > 0) {
                // Match basic non-mix path: no outer WaitEvent(VEC2CUBE) — Cube2 waits after
                // first L1B copy so K load overlaps vec; then one SetFlag/WaitFlag around
                // Cube3(dk)+Cube3(dv) back-to-back (basic order: dk then dv).
                SetFlag();
                // Cube2 uses cubeAddrInfo; Cube3 uses cube3AddrInfo (ROW packing / dual list).
                blockMmadFAGCube2(
                    cubeAddrInfo[(taskId - 1) % 2], (__gm__ ElementA2*)(params.workspace + dsWorkSpaceOffset),
                    (__gm__ ElementB2*)(params.k), (__gm__ float*)(params.workspace + dqWorkSpaceOffset),
                    pingpongFlagL1A, pingpongFlagL0A, pingpongFlagL1B, pingpongFlagL0B,
                    tilingData->directDq ? reinterpret_cast<__gm__ ElementA2*>(params.dq) : nullptr,
                    savedKey[(taskId - 1) % 2], earlyPair && cubeAddrInfo[(taskId - 1) % 2].blockLength == 2);
                WaitFlag();
                SetFlag();
                blockMmadFAGCube3(
                    cube3AddrInfo[(taskId - 1) % 2], (__gm__ ElementA3*)(params.workspace + dsWorkSpaceOffset),
                    (__gm__ ElementB3*)(params.q), (__gm__ float*)(params.workspace + dkWorkSpaceOffset),
                    pingpongFlagL1A, pingpongFlagL0A, pingpongFlagL1B, pingpongFlagL0B, pingpongFlagC,
                    tilingData->directDkv ? reinterpret_cast<__gm__ ElementA3*>(params.dk) : nullptr, true);
                blockMmadFAGCube3(
                    cube3AddrInfo[(taskId - 1) % 2], (__gm__ ElementA3*)(params.workspace + pWorkSpaceOffset),
                    (__gm__ ElementB3*)(params.dout), (__gm__ float*)(params.workspace + dvWorkSpaceOffset),
                    pingpongFlagL1A, pingpongFlagL0A, pingpongFlagL1B, pingpongFlagL0B, pingpongFlagC,
                    tilingData->directDkv ? reinterpret_cast<__gm__ ElementA3*>(params.dv) : nullptr);
                WaitFlag();
            }
            if (cubeAddrInfo[taskId % 2].blockLength == 0) {
                running = false;
            }
            taskId++;
        }
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(CUBE2POST);
#endif

#ifdef __DAV_C220_VEC__

        __gm__ FAGv2TilingData* tilingData = reinterpret_cast<__gm__ FAGv2TilingData*>(params.tiling_data);

        int64_t batch = tilingData->batch;
        const int64_t g = FixedHeadDim == 128 ? 4 : tilingData->g;
        const int64_t nheads_k = FixedHeadDim == 128 ? 2 : tilingData->kvHeadNum;
        int64_t nheads = nheads_k * g;
        const int64_t headdim = FixedHeadDim == 0 ? tilingData->qkHeadDim : FixedHeadDim;
        uint32_t coreNum = tilingData->coreNum;
        int64_t mixCoreNum = (coreNum + 1) / 2;

        uint32_t seq_q_len = 0;
        uint32_t seq_k_len = 0;
        __gm__ uint8_t* actucal_seq_q_addr = params.cu_seq_qlen;
        __gm__ uint8_t* actucal_seq_k_addr = params.cu_seq_kvlen;

        if constexpr (inputLayout == InputLayout::TND) {
            actucal_seq_q_addr = (__gm__ uint8_t*)((__gm__ int32_t*)params.cu_seq_qlen + 1);
            actucal_seq_k_addr = (__gm__ uint8_t*)((__gm__ int32_t*)params.cu_seq_kvlen + 1);
        } else {
            seq_q_len = tilingData->t1 / batch;
            seq_k_len = tilingData->t2 / batch;
        }

        struct VecAddrInfo vecAddrInfo;
        if (!tilingData->writeFirstDq || !tilingData->writeFirstDkv || tilingData->balanceFull) {
            AscendC::TPipe pipePre;
            EpilogueFAGPre epilogueFagPre(resource, &pipePre, params.dq, params.dk, params.dv, nullptr,
                                          params.workspace, params.tiling_data);
            epilogueFagPre();
            pipePre.Destroy();
        }

        // vec SoftmaxGrad
        AscendC::TPipe pipeSoftmaxGrad;
        EpilogueFAGSfmg epilogueFagSfmg(resource, &pipeSoftmaxGrad, params.dout, params.out, actucal_seq_q_addr,
                                        params.workspace, params.tiling_data);
        epilogueFagSfmg();
        pipeSoftmaxGrad.Destroy();

        AscendC::SyncAll();

        // vector process
        AscendC::TPipe pipeVec;
        EpilogueFAGOp epilogueFagOp(resource, &pipeVec, params.row_lse, params.atten_mask, actucal_seq_q_addr,
                                    actucal_seq_k_addr, params.alibi_slopes, params.workspace, batch,
                                    params.tiling_data, params.drop_mask, params.dropMaskMaxQ, params.dropMaskRowBytes,
                                    params.dropoutScale);

        const bool columnOwnership = inputLayout == InputLayout::TND && maskType == MaskType::NO_MASK &&
                                     tilingData->deterministic && !tilingData->balanceFull &&
                                     tilingData->writeFirstDq && tilingData->writeFirstDkv && g == 1 &&
                                     (headdim == 128 || headdim == 256) && tilingData->qSeqlen >= 4096 &&
                                     batch * nheads >= (headdim == 256 ? mixCoreNum : 2 * mixCoreNum);
        const bool partitionColumns = tilingData->balanceFull && tilingData->qSeqlen >= 4096 &&
                                      ((maskType == MaskType::MASK_CAUSAL && headdim == 128 && g > 1) ||
                                       (maskType == MaskType::NO_MASK && headdim == 256));
        const bool earlyPair = tilingData->balanceFull && maskType == MaskType::MASK_CAUSAL && headdim == 128 &&
                               g > 1 && tilingData->qSeqlen >= 4096;
        VectorAddr<maskType, inputLayout> vector_addr;
        vector_addr.init(batch, nheads, g, headdim, GetBlockIdx() / 2, seq_q_len, seq_k_len, actucal_seq_q_addr,
                         actucal_seq_k_addr, mixCoreNum, tilingData->deterministic, tilingData->kvPartitions > 1,
                         tilingData->balanceFull, tilingData->directDq,
                         tilingData->deterministic && tilingData->qSeqlen >= 1024 &&
                             (headdim > 128 || (g == 1 && tilingData->qSeqlen >= 2048)),
                         columnOwnership, partitionColumns,
                         tilingData->causalCutCount == mixCoreNum + 1 ? tilingData->causalCuts : nullptr);
        int32_t taskId = 0;
        bool running = true;
        while (running) {
            vector_addr.addr_mapping(&vecAddrInfo);
            if (vecAddrInfo.blockLength > 0) {
                AscendC::WaitEvent(CUBE2VEC);
                vecAddrInfo.taskId = taskId;
                const uint32_t firstPair =
                    earlyPair && vecAddrInfo.firstQueryPair < vecAddrInfo.blockLength ? vecAddrInfo.firstQueryPair : 0;
                epilogueFagOp.template operator()<FixedHeadDim == 128 && maskType == MaskType::NO_MASK>(vecAddrInfo,
                                                                                                        firstPair);
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(VEC2CUBE);
            }
            if (vecAddrInfo.blockLength == 0) {
                running = false;
            }
            taskId++;
        }
        pipeVec.Destroy();
        AscendC::WaitEvent(CUBE2POST);
        AscendC::SyncAll();

        // vector post process
        AscendC::TPipe pipePost;
        EpilogueFAGPost epilogueFagPost(resource, &pipePost, params.dq, params.dk, params.dv, params.workspace,
                                        params.tiling_data);
        epilogueFagPost();
        pipePost.Destroy();
#endif
    }

    CATLASS_DEVICE
    void SetFlag()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);

        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID6);
    }

    CATLASS_DEVICE
    void WaitFlag()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID6);
    }

  private:
    Arch::Resource<ArchTag> resource;
};

template <typename InputDtype = half, MaskType maskType = MaskType::NO_MASK, InputLayout inputLayout = InputLayout::TND,
          bool HAS_SOFTCAP = false, bool HAS_ALIBI = false, uint32_t FixedHeadDim = 0, bool HAS_DROPOUT = false>
__global__ __aicore__ void FAGVarlenOpt(uint64_t fftsAddr, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR dout,
                                        GM_ADDR q_right, GM_ADDR k_right, GM_ADDR pse_shift, GM_ADDR drop_mask,
                                        GM_ADDR padding_mask, GM_ADDR atten_mask, GM_ADDR row_lse, GM_ADDR row_in,
                                        GM_ADDR out, GM_ADDR prefix, GM_ADDR cu_seq_qlen, GM_ADDR cu_seq_kvlen,
                                        GM_ADDR q_start_idx, GM_ADDR kv_start_idx, GM_ADDR dq, GM_ADDR dk, GM_ADDR dv,
                                        GM_ADDR alibi_slopes, GM_ADDR workspace, GM_ADDR tiling_data, GM_ADDR ptrDump,
                                        int64_t dropMaskMaxQ, int64_t dropMaskRowBytes, float dropoutScale)
{
    // Set FFTS address
    AscendC::SetSyncBaseAddr(fftsAddr);

#if defined(ENABLE_ASCENDC_DUMP)
    AscendC::InitDump(false, ptrDump, ALL_DUMPSIZE);
#endif

    using ArchTag = Arch::AtlasA2;
    // Cube1 计算：左矩阵不转置，右矩阵转置。实现 (Q * K^T) 和 dP = dOut * V^T
    using ElementA1 = InputDtype; // q和dout
    using LayoutA1 = layout::RowMajor;
    using ElementB1 = InputDtype; // k和v
    using LayoutB1 = layout::ColumnMajor;
    using ElementC1 = float;
    using LayoutC1 = layout::RowMajor;
    using A1Type = Catlass::Gemm::GemmType<ElementA1, LayoutA1>;
    using B1Type = Catlass::Gemm::GemmType<ElementB1, LayoutB1>;
    using C1Type = Catlass::Gemm::GemmType<ElementC1, LayoutC1>;
    using DispatchPolicyCube1 = Catlass::Gemm::MmadAtlasA2FAGCube1;
    using L1TileShapeCube1 = GemmShape<256, 128, 256>;
    using L0TileShapeCube1 = L1TileShapeCube1;
    using BlockMmadFAGCube1 = Catlass::Gemm::Block::BlockMmad<DispatchPolicyCube1, L1TileShapeCube1, L0TileShapeCube1,
                                                              A1Type, B1Type, C1Type>;

    // Cube2 计算：左矩阵不转置，右矩阵不转置。实现 dQ = dS * K
    using ElementA2 = InputDtype; // ds
    using LayoutA2 = layout::RowMajor;
    using ElementB2 = InputDtype; // k
    using LayoutB2 = layout::RowMajor;
    using ElementC2 = float;
    using LayoutC2 = layout::RowMajor;

    using A2Type = Catlass::Gemm::GemmType<ElementA2, LayoutA2>;
    using B2Type = Catlass::Gemm::GemmType<ElementB2, LayoutB2>;
    using C2Type = Catlass::Gemm::GemmType<ElementC2, LayoutC2>;
    using DispatchPolicyCube2 = Catlass::Gemm::MmadAtlasA2FAGCube2;
    using L1TileShapeCube2 = GemmShape<128, 128, 128>;
    using L0TileShapeCube2 = L1TileShapeCube2;

    using BlockMmadFAGCube2 = Catlass::Gemm::Block::BlockMmad<DispatchPolicyCube2, L1TileShapeCube2, L0TileShapeCube2,
                                                              A2Type, B2Type, C2Type>;

    // Cube3 计算：左矩阵转置，右矩阵不转置。 实现 dK = dS^T * Q 和 dV = P^T * dOut
    using ElementA3 = InputDtype; // ds和p
    using LayoutA3 = layout::ColumnMajor;
    using ElementB3 = InputDtype; // q和dout
    using LayoutB3 = layout::RowMajor;
    using ElementC3 = float;
    using LayoutC3 = layout::RowMajor;

    using A3Type = Catlass::Gemm::GemmType<ElementA3, LayoutA3>;
    using B3Type = Catlass::Gemm::GemmType<ElementB3, LayoutB3>;
    using C3Type = Catlass::Gemm::GemmType<ElementC3, LayoutC3>;
    using DispatchPolicyCube3 = Catlass::Gemm::MmadAtlasA2FAGCube3;
    using L1TileShapeCube3 = GemmShape<256, 128, 256>;
    using L0TileShapeCube3 = L1TileShapeCube3;

    using BlockMmadFAGCube3 = Catlass::Gemm::Block::BlockMmad<DispatchPolicyCube3, L1TileShapeCube3, L0TileShapeCube3,
                                                              A3Type, B3Type, C3Type>;

    // Epilogue
    using ElementVecDtype = InputDtype;

    // VEC_Pre ：dQ/dOut/dV的workspace清零
    using EpilogueAtlasA2FAGPre = Catlass::Epilogue::EpilogueAtlasA2FAGPre;
    using EpilogueFAGPre =
        Catlass::Epilogue::Block::BlockEpilogue<EpilogueAtlasA2FAGPre, ElementVecDtype, FAGv2TilingData>;

    // VEC_Sfmg ：计算 SoftmaxGrad(dOut, atten_in)
    using EpilogueAtlasA2FAGSfmg = Catlass::Epilogue::EpilogueAtlasA2FAGSfmg<static_cast<uint32_t>(inputLayout)>;
    using EpilogueFAGSfmg =
        Catlass::Epilogue::Block::BlockEpilogue<EpilogueAtlasA2FAGSfmg, ElementVecDtype, FAGv2TilingData>;

    // VEC_Op：计算S = Mask(Q*K^T)，并完成重计算 P = Softmax(S)，再计算dS = P * Sub(dP, Sfmg)
    using EpilogueAtlasA2FAGOp =
        Catlass::Epilogue::EpilogueAtlasA2FAGOp<static_cast<uint32_t>(maskType), HAS_SOFTCAP, HAS_ALIBI>;
    using EpilogueFAGOp = Catlass::Epilogue::Block::BlockEpilogue<EpilogueAtlasA2FAGOp, ElementVecDtype,
                                                                  std::integral_constant<InputLayout, inputLayout>,
                                                                  FAGv2TilingData, std::bool_constant<HAS_DROPOUT>>;

    // VEC_Post：dQ*scale和dK*scale，并搬运输出dQ/dK/dV
    using EpilogueAtlasA2FAGPost = Catlass::Epilogue::EpilogueAtlasA2FAGPost;
    using EpilogueFAGPost = Catlass::Epilogue::Block::BlockEpilogue<EpilogueAtlasA2FAGPost, ElementVecDtype,
                                                                    FAGv2TilingData, std::false_type>;

    // Kernel level
    using FAGKernel = FAGKernel<BlockMmadFAGCube1, BlockMmadFAGCube2, BlockMmadFAGCube3, EpilogueFAGPre,
                                EpilogueFAGSfmg, EpilogueFAGOp, EpilogueFAGPost, maskType, inputLayout, FixedHeadDim>;
    typename FAGKernel::Params params{q,
                                      k,
                                      v,
                                      dout,
                                      q_right,
                                      k_right,
                                      pse_shift,
                                      drop_mask,
                                      padding_mask,
                                      atten_mask,
                                      row_lse,
                                      row_in,
                                      out,
                                      prefix,
                                      cu_seq_qlen,
                                      cu_seq_kvlen,
                                      q_start_idx,
                                      kv_start_idx,
                                      dq,
                                      dk,
                                      dv,
                                      alibi_slopes,
                                      workspace,
                                      tiling_data,
                                      ptrDump,
                                      dropMaskMaxQ,
                                      dropMaskRowBytes,
                                      dropoutScale};

    // call kernel
    FAGKernel fag;
    fag(params);
}
} // namespace FAG
