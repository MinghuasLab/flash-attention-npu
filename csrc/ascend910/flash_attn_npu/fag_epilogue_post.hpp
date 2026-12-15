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

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FAG_POST_HPP
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FAG_POST_HPP

#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "fag_block.h"
#include "kernel_operator.h"
#include "fag_kernel_common.hpp"

using AscendC::CopyRepeatParams;
using AscendC::DataCopyExtParams;
using AscendC::DataCopyParams;
using AscendC::GetBlockIdx;
using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::QuePosition;
using AscendC::RoundMode;
using AscendC::TBuf;
using AscendC::TQue;

namespace Catlass::Epilogue::Block {

template <class ElementVecDtype, class TilingData, bool DoubleBuffer>
class BlockEpilogue<EpilogueAtlasA2FAGPost, ElementVecDtype, TilingData, std::bool_constant<DoubleBuffer>> {
  public:
    using DispatchPolicy = EpilogueAtlasA2FAGPost;
    using ArchTag = typename DispatchPolicy::ArchTag;

    constexpr static uint32_t POST_BUFFER_NUM = 1;

    AscendC::TPipe* pipe;
    TBuf<QuePosition::VECIN> inBuffer;
    TBuf<QuePosition::VECOUT> outBuffer;

    // input
    AscendC::GlobalTensor<float> dqWorkSpaceGm, dkWorkSpaceGm, dvWorkSpaceGm;
    // output
    AscendC::GlobalTensor<ElementVecDtype> dqGm, dkGm, dvGm;

    int64_t cBlockIdx;
    int64_t ubBaseSize;
    int64_t qPostBlockFactor;
    uint64_t qPostBlockTotal;
    int64_t qPostBaseNum;
    int64_t qPostTailNum;
    int64_t kvPostBlockFactor;
    uint64_t kvPostBlockTotal;
    int64_t kvPostBaseNum;
    int64_t kvPostTailNum;
    int64_t vPostBlockFactor;
    uint64_t vPostBlockTotal;
    int64_t vPostBaseNum;
    int64_t vPostTailNum;
    float scaleValue;
#if defined(FAG_KV_OWNER_PAIR) || defined(FAG_DENSE_PIPE)
    uint32_t headDim, qHeads, kvHeads;
#endif

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag>& resource, AscendC::TPipe* pipe_in, __gm__ uint8_t* dq, __gm__ uint8_t* dk,
                  __gm__ uint8_t* dv, __gm__ uint8_t* workspace, __gm__ uint8_t* tiling_in)
    {
        cBlockIdx = GetBlockIdx();
        pipe = pipe_in;

        __gm__ TilingData* tilingData = reinterpret_cast<__gm__ TilingData*>(tiling_in);
        int64_t dqWorkSpaceOffset = tilingData->dqWorkSpaceOffset;
        int64_t dkWorkSpaceOffset = tilingData->dkWorkSpaceOffset;
        int64_t dvWorkSpaceOffset = tilingData->dvWorkSpaceOffset;
        int64_t qSize = tilingData->qSize;
        int64_t kvSize = tilingData->kvSize;
        uint32_t coreNum = tilingData->coreNum;
        scaleValue = tilingData->scaleValue;
#if defined(FAG_KV_OWNER_PAIR) || defined(FAG_DENSE_PIPE)
        headDim = tilingData->qkHeadDim;
        kvHeads = tilingData->kvHeadNum;
        qHeads = kvHeads * tilingData->g;
#endif

        dqGm.SetGlobalBuffer((__gm__ ElementVecDtype*)dq);
        dkGm.SetGlobalBuffer((__gm__ ElementVecDtype*)dk);
        dvGm.SetGlobalBuffer((__gm__ ElementVecDtype*)dv);

        dqWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace + tilingData->dqWorkSpaceOffset / sizeof(float));
        dkWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace + tilingData->dkWorkSpaceOffset / sizeof(float));
        dvWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace + tilingData->dvWorkSpaceOffset / sizeof(float));

        // compute tiling
        constexpr static uint32_t POST_COEX_NODE = 3;
        constexpr static uint32_t WORKSPACE_NUM_ALIGN = 256;
        uint32_t curPostCoexNode = POST_COEX_NODE;
        uint32_t ubSize = ArchTag::UB_SIZE;
        ubBaseSize = ubSize / curPostCoexNode / POST_BUFFER_NUM;
        ubBaseSize = ubBaseSize / WORKSPACE_NUM_ALIGN * WORKSPACE_NUM_ALIGN;

        // dq
        qPostBaseNum = ubBaseSize / sizeof(float);
        qPostBlockTotal = qSize;

        int64_t qPostTailNumTmp = qPostBlockTotal % qPostBaseNum;
        int64_t qPostBlockOuterTotal = (qPostBlockTotal + qPostBaseNum - 1) / qPostBaseNum;

        qPostTailNum = qPostTailNumTmp == 0 ? qPostBaseNum : qPostTailNumTmp;
        qPostBlockFactor = (qPostBlockOuterTotal + coreNum - 1) / coreNum;

        // dkv
        kvPostBaseNum = qPostBaseNum;
        kvPostBlockTotal = kvSize;

        int64_t kvPostTailNumTmp = kvPostBlockTotal % kvPostBaseNum;
        int64_t kvPostBlockOuterTotal = (kvPostBlockTotal + kvPostBaseNum - 1) / kvPostBaseNum;

        kvPostTailNum = kvPostTailNumTmp == 0 ? kvPostBaseNum : kvPostTailNumTmp;
        kvPostBlockFactor = (kvPostBlockOuterTotal + coreNum - 1) / coreNum;

        // dv workspace and output follow vHeadDim. Equal head dims keep vSize == kvSize.
        int64_t vSize = kvSize;
        if constexpr (!std::is_same_v<TilingData, FAGv2TilingData>) {
            vSize = tilingData->vSize;
        }
        vPostBaseNum = qPostBaseNum;
        vPostBlockTotal = vSize;
        int64_t vPostTailNumTmp = vPostBlockTotal % vPostBaseNum;
        int64_t vPostBlockOuterTotal = (vPostBlockTotal + vPostBaseNum - 1) / vPostBaseNum;
        vPostTailNum = vPostTailNumTmp == 0 ? vPostBaseNum : vPostTailNumTmp;
        vPostBlockFactor = (vPostBlockOuterTotal + coreNum - 1) / coreNum;

        pipe->InitBuffer(inBuffer, ubBaseSize * 2);
        pipe->InitBuffer(outBuffer, ubBaseSize);
    }

    CATLASS_DEVICE
    ~BlockEpilogue() {}

    template <bool Scale>
    CATLASS_DEVICE void CopyPostTiles(GlobalTensor<float> src, GlobalTensor<ElementVecDtype> dst, uint64_t total,
#if defined(FAG_KV_OWNER_PAIR) || defined(FAG_DENSE_PIPE)
                                      uint64_t base, uint64_t factor, uint32_t heads)
#else
                                      uint64_t base, uint64_t factor)
#endif
    {
        const uint64_t begin = cBlockIdx * factor * base;
        const uint64_t coreEnd = begin + factor * base;
        const uint64_t end = coreEnd < total ? coreEnd : total;
        if (begin >= end) {
            return;
        }

        auto* postPipe = GetTPipePtr();
        const event_t inputSlots[2] = {
            static_cast<event_t>(postPipe->AllocEventID<AscendC::HardEvent::V_MTE2>()),
            static_cast<event_t>(postPipe->AllocEventID<AscendC::HardEvent::V_MTE2>()),
        };
        const event_t outputSlots[2] = {
            static_cast<event_t>(postPipe->AllocEventID<AscendC::HardEvent::MTE3_V>()),
            static_cast<event_t>(postPipe->AllocEventID<AscendC::HardEvent::MTE3_V>()),
        };
        const event_t inputReady = static_cast<event_t>(postPipe->FetchEventID(AscendC::HardEvent::MTE2_V));
        const event_t outputReady = static_cast<event_t>(postPipe->FetchEventID(AscendC::HardEvent::V_MTE3));
        uint64_t tile = 0;
        for (uint64_t offset = begin; offset < end; offset += base, ++tile) {
            const auto slot = tile % 2;
            const uint64_t count = end - offset < base ? end - offset : base;
            auto vecIn = inBuffer.Get<float>()[slot * base];
            auto vecOut = outBuffer.Get<ElementVecDtype>()[slot * base];

            // MTE2 and Vector wait only for the previous user of their own slot.
            if (tile >= 2) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inputSlots[slot]);
            }
            DataCopy(vecIn, src[offset], (count + 7) / 8 * 8);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReady);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReady);
            if constexpr (Scale) {
                Muls(vecIn, vecIn, scaleValue, count);
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (tile >= 2) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputSlots[slot]);
            }
            Cast(vecOut, vecIn, AscendC::RoundMode::CAST_RINT, count);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputSlots[slot]);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady);
#if defined(FAG_KV_OWNER_PAIR) || defined(FAG_DENSE_PIPE)
            if (headDim == 128 || headDim == 256) {
                const uint64_t row = offset / headDim;
                const uint64_t chunk = row / 512;
                const uint64_t beginRow = (chunk / heads * 512 + row % 512) * heads + chunk % heads;
                DataCopyParams scatter{static_cast<uint16_t>(count / headDim), static_cast<uint16_t>(headDim / 16), 0,
                                       static_cast<uint16_t>((heads - 1) * headDim / 16)};
                DataCopy(dst[beginRow * headDim], vecOut, scatter);
            } else {
                DataCopy(dst[offset], vecOut, (count + 15) / 16 * 16);
            }
#else
            DataCopy(dst[offset], vecOut, (count + 15) / 16 * 16);
#endif
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputSlots[slot]);
        }

        // Drain events before dK/dV reuse the UB or the Post pipe is destroyed.
        for (uint32_t slot = 0; slot < 2; ++slot) {
            if (slot < tile) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inputSlots[slot]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputSlots[slot]);
            }
            postPipe->ReleaseEventID<AscendC::HardEvent::V_MTE2>(inputSlots[slot]);
            postPipe->ReleaseEventID<AscendC::HardEvent::MTE3_V>(outputSlots[slot]);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CATLASS_DEVICE
    void operator()()
    {
        if constexpr (DoubleBuffer) {
#if defined(FAG_KV_OWNER_PAIR) || defined(FAG_DENSE_PIPE)
            CopyPostTiles<true>(dqWorkSpaceGm, dqGm, qPostBlockTotal, qPostBaseNum, qPostBlockFactor, qHeads);
            CopyPostTiles<true>(dkWorkSpaceGm, dkGm, kvPostBlockTotal, kvPostBaseNum, kvPostBlockFactor, kvHeads);
            CopyPostTiles<false>(dvWorkSpaceGm, dvGm, vPostBlockTotal, vPostBaseNum, vPostBlockFactor, kvHeads);
#else
            CopyPostTiles<true>(dqWorkSpaceGm, dqGm, qPostBlockTotal, qPostBaseNum, qPostBlockFactor);
            CopyPostTiles<true>(dkWorkSpaceGm, dkGm, kvPostBlockTotal, kvPostBaseNum, kvPostBlockFactor);
            CopyPostTiles<false>(dvWorkSpaceGm, dvGm, vPostBlockTotal, vPostBaseNum, vPostBlockFactor);
#endif
        } else {
            CopyPostTilesSingleBuffer();
        }
    }

    CATLASS_DEVICE
    void CopyPostTilesSingleBuffer()
    {
        uint64_t qBegin = cBlockIdx * qPostBlockFactor * qPostBaseNum;
        uint64_t qEnd = (cBlockIdx + 1) * qPostBlockFactor * qPostBaseNum;

        if (((cBlockIdx + 1) * qPostBlockFactor * qPostBaseNum) > qPostBlockTotal) {
            qEnd = qPostBlockTotal;
        }
        event_t Mte2WaitMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
        for (uint64_t i = qBegin; i < qEnd; i = i + qPostBaseNum) {

            AscendC::LocalTensor<float> vecIn = inBuffer.Get<float>();
            AscendC::LocalTensor<ElementVecDtype> vecOut = outBuffer.Get<ElementVecDtype>();
            uint64_t dataSize = i + qPostBaseNum < qPostBlockTotal ? qPostBaseNum : qPostTailNum;
            DataCopy(vecIn, dqWorkSpaceGm[i], (dataSize + 7) / 8 * 8); // dataSize(fp32) align 32B

            event_t vWaitMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(vWaitMte2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(vWaitMte2);
            Muls(vecIn, vecIn, scaleValue, dataSize);
            AscendC::PipeBarrier<PIPE_V>();
            Cast(vecOut, vecIn, AscendC::RoundMode::CAST_RINT, dataSize);
            event_t Mte3WaitV = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Mte3WaitV);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Mte3WaitV);

            DataCopy(dqGm[i], vecOut, (dataSize + 15) / 16 * 16); // dataSize(fp16) align 32B

            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(Mte2WaitMte3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(Mte2WaitMte3);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        uint64_t kvBegin = cBlockIdx * kvPostBlockFactor * kvPostBaseNum;
        uint64_t kvEnd = (cBlockIdx + 1) * kvPostBlockFactor * kvPostBaseNum;
        if (((cBlockIdx + 1) * kvPostBlockFactor * kvPostBaseNum) > kvPostBlockTotal) {
            kvEnd = kvPostBlockTotal;
        }

        for (uint64_t i = kvBegin; i < kvEnd; i = i + kvPostBaseNum) {
            AscendC::LocalTensor<float> vecIn = inBuffer.Get<float>();
            AscendC::LocalTensor<ElementVecDtype> vecOut = outBuffer.Get<ElementVecDtype>();
            uint64_t dataSize = i + kvPostBaseNum < kvPostBlockTotal ? kvPostBaseNum : kvPostTailNum;
            DataCopy(vecIn, dkWorkSpaceGm[i], (dataSize + 7) / 8 * 8); // dataSize(fp32) align 32B
            event_t vWaitMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(vWaitMte2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(vWaitMte2);

            Muls(vecIn, vecIn, scaleValue, dataSize);
            AscendC::PipeBarrier<PIPE_V>();
            Cast(vecOut, vecIn, AscendC::RoundMode::CAST_RINT, dataSize);

            event_t Mte3WaitV = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Mte3WaitV);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Mte3WaitV);

            DataCopy(dkGm[i], vecOut, (dataSize + 15) / 16 * 16); // dataSize(fp16) align 32B
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(Mte2WaitMte3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(Mte2WaitMte3);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        uint64_t vBegin = cBlockIdx * vPostBlockFactor * vPostBaseNum;
        uint64_t vEnd = (cBlockIdx + 1) * vPostBlockFactor * vPostBaseNum;
        if (((cBlockIdx + 1) * vPostBlockFactor * vPostBaseNum) > vPostBlockTotal) {
            vEnd = vPostBlockTotal;
        }

        for (uint64_t i = vBegin; i < vEnd; i = i + vPostBaseNum) {
            AscendC::LocalTensor<float> vecIn = inBuffer.Get<float>();
            AscendC::LocalTensor<ElementVecDtype> vecOut = outBuffer.Get<ElementVecDtype>();
            uint64_t dataSize = i + vPostBaseNum < vPostBlockTotal ? vPostBaseNum : vPostTailNum;
            DataCopy(vecIn, dvWorkSpaceGm[i], (dataSize + 7) / 8 * 8); // dataSize(fp32) align 32B
            event_t vWaitMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(vWaitMte2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(vWaitMte2);

            Cast(vecOut, vecIn, AscendC::RoundMode::CAST_RINT, dataSize);
            event_t Mte3WaitV = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Mte3WaitV);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Mte3WaitV);

            DataCopy(dvGm[i], vecOut, (dataSize + 15) / 16 * 16); // dataSize(fp16) align 32B
            if (i + vPostBaseNum < vEnd) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(Mte2WaitMte3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(Mte2WaitMte3);
            }
        }
    }
};

// FAGv2 uses its own workspace layout and fixed-order gradient reduction.
template <class ElementVecDtype>
class BlockEpilogue<EpilogueAtlasA2FAGPost, ElementVecDtype, FAGv2TilingData, std::false_type> {
  public:
    using TilingData = FAGv2TilingData;
    using DispatchPolicy = EpilogueAtlasA2FAGPost;
    using ArchTag = typename DispatchPolicy::ArchTag;

    constexpr static uint32_t POST_BUFFER_NUM = 1;

    AscendC::TPipe* pipe;
    TBuf<QuePosition::VECIN> inBuffer;
    TBuf<QuePosition::VECOUT> outBuffer;

    // input
    AscendC::GlobalTensor<float> dqWorkSpaceGm, dkWorkSpaceGm, dvWorkSpaceGm;
    // output
    AscendC::GlobalTensor<ElementVecDtype> dqGm, dkGm, dvGm;

    int64_t cBlockIdx;
    int64_t ubBaseSize;
    int64_t qPostBlockFactor;
    uint64_t qPostBlockTotal;
    int64_t qPostBaseNum;
    int64_t qPostTailNum;
    int64_t kvPostBlockFactor;
    uint64_t kvPostBlockTotal;
    uint32_t kvPartitions;
    bool directDkv;
    bool balanceFull;
    __gm__ const TilingData* headwiseDqTiling = nullptr;
    int64_t kvPostBaseNum;
    int64_t kvPostTailNum;
    float scaleValue;

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag>& resource, AscendC::TPipe* pipe_in, __gm__ uint8_t* dq, __gm__ uint8_t* dk,
                  __gm__ uint8_t* dv, __gm__ uint8_t* workspace, __gm__ uint8_t* tiling_in)
    {
        cBlockIdx = GetBlockIdx();
        pipe = pipe_in;

        __gm__ TilingData* tilingData = reinterpret_cast<__gm__ TilingData*>(tiling_in);
        int64_t dqWorkSpaceOffset = tilingData->dqWorkSpaceOffset;
        int64_t dkWorkSpaceOffset = tilingData->dkWorkSpaceOffset;
        int64_t dvWorkSpaceOffset = tilingData->dvWorkSpaceOffset;
        int64_t qSize = tilingData->qSize;
        int64_t kvSize = tilingData->kvSize;
        uint32_t coreNum = tilingData->coreNum;
        scaleValue = tilingData->directDq ? 1.0f : tilingData->scaleValue;
        kvPartitions = tilingData->kvPartitions;
        directDkv = tilingData->directDkv;
        balanceFull = tilingData->balanceFull;
        if (FagV2UsesCausalCuts(tilingData->coreNum, tilingData->causalCutCount) && tilingData->qkHeadDim == 128) {
            headwiseDqTiling = tilingData;
        }

        dqGm.SetGlobalBuffer((__gm__ ElementVecDtype*)dq);
        dkGm.SetGlobalBuffer((__gm__ ElementVecDtype*)dk);
        dvGm.SetGlobalBuffer((__gm__ ElementVecDtype*)dv);

        dqWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace + tilingData->dqWorkSpaceOffset / sizeof(float));
        dkWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace + tilingData->dkWorkSpaceOffset / sizeof(float));
        dvWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace + tilingData->dvWorkSpaceOffset / sizeof(float));

        // compute tiling
        constexpr static uint32_t WORKSPACE_NUM_ALIGN = 256;
        const uint32_t stagedPlanes = kvPartitions == 4 ? 4 : 2;
        const uint32_t curPostCoexNode = stagedPlanes + 1;
        uint32_t ubSize = ArchTag::UB_SIZE;
        ubBaseSize = ubSize / curPostCoexNode / POST_BUFFER_NUM;
        ubBaseSize = ubBaseSize / WORKSPACE_NUM_ALIGN * WORKSPACE_NUM_ALIGN;

        // dq
        qPostBaseNum = ubBaseSize / sizeof(float);
        qPostBlockTotal = tilingData->directDq ? 0 : qSize;

        int64_t qPostTailNumTmp = qPostBlockTotal % qPostBaseNum;
        int64_t qPostBlockOuterTotal = (qPostBlockTotal + qPostBaseNum - 1) / qPostBaseNum;

        qPostTailNum = qPostTailNumTmp == 0 ? qPostBaseNum : qPostTailNumTmp;
        qPostBlockFactor = (qPostBlockOuterTotal + coreNum - 1) / coreNum;

        // dkv
        kvPostBaseNum = qPostBaseNum;
        kvPostBlockTotal = kvSize;

        int64_t kvPostTailNumTmp = kvPostBlockTotal % kvPostBaseNum;
        int64_t kvPostBlockOuterTotal = (kvPostBlockTotal + kvPostBaseNum - 1) / kvPostBaseNum;

        kvPostTailNum = kvPostTailNumTmp == 0 ? kvPostBaseNum : kvPostTailNumTmp;
        kvPostBlockFactor = (kvPostBlockOuterTotal + coreNum - 1) / coreNum;

        pipe->InitBuffer(inBuffer, ubBaseSize * stagedPlanes);
        pipe->InitBuffer(outBuffer, ubBaseSize);
    }

    CATLASS_DEVICE
    ~BlockEpilogue() {}

    CATLASS_DEVICE
    void operator()()
    {
        if (!balanceFull && kvPartitions == 1 && !directDkv && qPostBlockTotal >= 16 * 1024 * 1024 &&
            kvPostBlockTotal >= 16 * 1024 * 1024) {
            WritePipelined(dqWorkSpaceGm, dqGm, qPostBlockTotal, qPostBlockFactor, true);
            WritePipelined(dkWorkSpaceGm, dkGm, kvPostBlockTotal, kvPostBlockFactor, true);
            WritePipelined(dvWorkSpaceGm, dvGm, kvPostBlockTotal, kvPostBlockFactor, false);
            return;
        }
        if (headwiseDqTiling != nullptr) {
            WriteHeadwiseDq();
        } else {
            uint64_t qBegin = cBlockIdx * qPostBlockFactor * qPostBaseNum;
            uint64_t qEnd = (cBlockIdx + 1) * qPostBlockFactor * qPostBaseNum;

            if (((cBlockIdx + 1) * qPostBlockFactor * qPostBaseNum) > qPostBlockTotal) {
                qEnd = qPostBlockTotal;
            }
            event_t Mte2WaitMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
            for (uint64_t i = qBegin; i < qEnd; i = i + qPostBaseNum) {

                AscendC::LocalTensor<float> vecIn = inBuffer.Get<float>();
                AscendC::LocalTensor<ElementVecDtype> vecOut = outBuffer.Get<ElementVecDtype>();
                uint64_t dataSize = i + qPostBaseNum < qPostBlockTotal ? qPostBaseNum : qPostTailNum;
                LoadAndReduce(vecIn, dqWorkSpaceGm, i, dataSize, qPostBlockTotal, balanceFull ? 2 : 1);
                Muls(vecIn, vecIn, scaleValue, dataSize);
                AscendC::PipeBarrier<PIPE_V>();
                Cast(vecOut, vecIn, AscendC::RoundMode::CAST_RINT, dataSize);
                event_t Mte3WaitV = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Mte3WaitV);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Mte3WaitV);

                DataCopy(dqGm[i], vecOut, (dataSize + 15) / 16 * 16); // dataSize(fp16) align 32B

                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(Mte2WaitMte3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(Mte2WaitMte3);
            }
        }
        event_t Mte2WaitMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
        AscendC::PipeBarrier<PIPE_ALL>();
        if (directDkv) {
            return;
        }
        uint64_t kvBegin = cBlockIdx * kvPostBlockFactor * kvPostBaseNum;
        uint64_t kvEnd = (cBlockIdx + 1) * kvPostBlockFactor * kvPostBaseNum;
        if (((cBlockIdx + 1) * kvPostBlockFactor * kvPostBaseNum) > kvPostBlockTotal) {
            kvEnd = kvPostBlockTotal;
        }

        for (uint64_t i = kvBegin; i < kvEnd; i = i + kvPostBaseNum) {
            AscendC::LocalTensor<float> vecIn = inBuffer.Get<float>();
            AscendC::LocalTensor<ElementVecDtype> vecOut = outBuffer.Get<ElementVecDtype>();
            uint64_t dataSize = i + kvPostBaseNum < kvPostBlockTotal ? kvPostBaseNum : kvPostTailNum;
            LoadAndReduce(vecIn, dkWorkSpaceGm, i, dataSize, kvPostBlockTotal, kvPartitions);
            Muls(vecIn, vecIn, scaleValue, dataSize);
            AscendC::PipeBarrier<PIPE_V>();
            Cast(vecOut, vecIn, AscendC::RoundMode::CAST_RINT, dataSize);

            event_t Mte3WaitV = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Mte3WaitV);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Mte3WaitV);

            DataCopy(dkGm[i], vecOut, (dataSize + 15) / 16 * 16); // dataSize(fp16) align 32B
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(Mte2WaitMte3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(Mte2WaitMte3);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint64_t i = kvBegin; i < kvEnd; i = i + kvPostBaseNum) {
            AscendC::LocalTensor<float> vecIn = inBuffer.Get<float>();
            AscendC::LocalTensor<ElementVecDtype> vecOut = outBuffer.Get<ElementVecDtype>();
            uint64_t dataSize = i + kvPostBaseNum < kvPostBlockTotal ? kvPostBaseNum : kvPostTailNum;
            LoadAndReduce(vecIn, dvWorkSpaceGm, i, dataSize, kvPostBlockTotal, kvPartitions);
            Cast(vecOut, vecIn, AscendC::RoundMode::CAST_RINT, dataSize);
            event_t Mte3WaitV = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Mte3WaitV);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Mte3WaitV);

            DataCopy(dvGm[i], vecOut, (dataSize + 15) / 16 * 16); // dataSize(fp16) align 32B
            if (i + kvPostBaseNum < kvEnd) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(Mte2WaitMte3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(Mte2WaitMte3);
            }
        }
    }

  private:
    CATLASS_DEVICE
    void WritePipelined(GlobalTensor<float> source, GlobalTensor<ElementVecDtype> destination, uint64_t total,
                        uint64_t blocksPerCore, bool applyScale)
    {
        static_assert(2 * sizeof(ElementVecDtype) == sizeof(float), "Output buffer must fit two cast tiles");
        const uint64_t base = qPostBaseNum;
        const uint64_t begin = cBlockIdx * blocksPerCore * base;
        const uint64_t limit = begin + blocksPerCore * base;
        const uint64_t end = limit < total ? limit : total;
        if (begin >= end) {
            return;
        }
        const event_t reuse[2] = {static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>()),
                                  static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>())};
        const auto loaded = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        const auto converted = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
        uint32_t slot = 0;
        for (uint64_t offset = begin; offset < end; offset += base) {
            const uint64_t size = offset + base <= end ? base : end - offset;
            LocalTensor<float> input = inBuffer.Get<float>()[slot * base];
            LocalTensor<ElementVecDtype> output = outBuffer.Get<ElementVecDtype>()[slot * base];
            if (offset >= begin + 2 * base) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(reuse[slot]);
            }
            DataCopy(input, source[offset], (size + 7) / 8 * 8);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loaded);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loaded);
            if (applyScale) {
                Muls(input, input, scaleValue, size);
                AscendC::PipeBarrier<PIPE_V>();
            }
            Cast(output, input, AscendC::RoundMode::CAST_RINT, size);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(converted);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(converted);
            DataCopy(destination[offset], output, (size + 15) / 16 * 16);
            if (offset + 2 * base < end) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(reuse[slot]);
            }
            slot ^= 1;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(reuse[0]);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(reuse[1]);
    }

    CATLASS_DEVICE
    void WriteHeadwiseDq()
    {
        constexpr uint32_t headDim = 128;
        constexpr uint16_t inputBlocks = headDim * sizeof(float) / 32;
        constexpr uint16_t outputBlocks = headDim * sizeof(ElementVecDtype) / 32;
        const uint32_t heads = headwiseDqTiling->kvHeadNum * headwiseDqTiling->g;
        const uint32_t sequence = headwiseDqTiling->qSeqlen;
        const uint32_t rowsPerTile = qPostBaseNum / headDim;
        const uint32_t tilesPerHead = (sequence + rowsPerTile - 1) / rowsPerTile;
        const uint32_t totalTiles = headwiseDqTiling->batch * heads * tilesPerHead;
        const uint32_t cores = headwiseDqTiling->coreNum;
        const uint32_t tilesPerCore = (totalTiles + cores - 1) / cores;
        const uint32_t endTile = AscendC::Std::min(totalTiles, (static_cast<uint32_t>(cBlockIdx) + 1) * tilesPerCore);
        const uint16_t inputStride = (heads - 1) * inputBlocks;
        const uint16_t outputStride = (heads - 1) * outputBlocks;
        const auto loaded = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        const auto cast = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
        const auto stored = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));

        for (uint32_t tile = cBlockIdx * tilesPerCore; tile < endTile; ++tile) {
            const uint32_t head = tile / tilesPerHead;
            const uint32_t firstRow = (tile % tilesPerHead) * rowsPerTile;
            const uint32_t endRow = AscendC::Std::min(sequence, firstRow + rowsPerTile);
            const uint32_t splitRow = headwiseDqTiling->dqSecondPlaneStart[head];
            const uint64_t headOffset =
                (static_cast<uint64_t>(head / heads) * sequence * heads + head % heads) * headDim;

            for (uint32_t row = firstRow; row < endRow;) {
                // Earlier rows have no second-plane contribution and its workspace is uninitialized.
                const bool reduce = row >= splitRow;
                const uint32_t regionEnd = reduce ? endRow : AscendC::Std::min(endRow, splitRow);
                const uint16_t rows = regionEnd - row;
                const uint32_t dataSize = rows * headDim;
                const uint64_t offset = headOffset + static_cast<uint64_t>(row) * heads * headDim;
                auto vecIn = inBuffer.Get<float>();
                auto vecOut = outBuffer.Get<ElementVecDtype>();
                const AscendC::DataCopyParams inParams{rows, inputBlocks, inputStride, 0};
                DataCopy(vecIn, dqWorkSpaceGm[offset], inParams);
                if (reduce) {
                    DataCopy(vecIn[qPostBaseNum], dqWorkSpaceGm[qPostBlockTotal + offset], inParams);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loaded);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loaded);
                if (reduce) {
                    Add(vecIn, vecIn, vecIn[qPostBaseNum], dataSize);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                Muls(vecIn, vecIn, scaleValue, dataSize);
                AscendC::PipeBarrier<PIPE_V>();
                Cast(vecOut, vecIn, AscendC::RoundMode::CAST_RINT, dataSize);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(cast);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(cast);
                const AscendC::DataCopyParams outParams{rows, outputBlocks, 0, outputStride};
                DataCopy(dqGm[offset], vecOut, outParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(stored);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(stored);
                row = regionEnd;
            }
        }
    }

    CATLASS_DEVICE
    void LoadAndReduce(LocalTensor<float> sum, GlobalTensor<float> partials, uint64_t offset, uint32_t size,
                       uint64_t planeSize, uint32_t planes)
    {
        const uint32_t aligned = (size + 7) / 8 * 8;
        const uint32_t stride = ubBaseSize / sizeof(float);
        if (planes <= 2 || planes == 4) {
            for (uint32_t partition = 0; partition < planes; ++partition) {
                DataCopy(sum[partition * stride], partials[offset + partition * planeSize], aligned);
            }
            auto ready = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ready);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ready);
            for (uint32_t partition = 1; partition < planes; ++partition) {
                Add(sum, sum, sum[partition * stride], size);
                AscendC::PipeBarrier<PIPE_V>();
            }
            return;
        }
        DataCopy(sum, partials[offset], aligned);
        auto loaded = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loaded);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loaded);
        LocalTensor<float> next = sum[ubBaseSize / sizeof(float)];
        for (uint32_t partition = 1; partition < planes; ++partition) {
            DataCopy(next, partials[offset + partition * planeSize], (size + 7) / 8 * 8);
            auto ready = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ready);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ready);
            Add(sum, sum, next, size);
            auto consumed = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(consumed);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(consumed);
        }
    }
};

} // namespace Catlass::Epilogue::Block

#endif // CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FAG_POST_HPP
