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

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FAG_PRE_HPP
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FAG_PRE_HPP

#include <type_traits>

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "fag_block.h"
#include "kernel_operator.h"
#include "fag_kernel_common.hpp"

namespace Catlass::Epilogue::Block {

template <class ElementVecDtype, class TilingData>
class BlockEpilogue<EpilogueAtlasA2FAGPre, ElementVecDtype, TilingData> {
  public:
    using DispatchPolicy = EpilogueAtlasA2FAGPre;
    using ArchTag = typename DispatchPolicy::ArchTag;

    AscendC::TPipe* pipe;
    AscendC::GlobalTensor<float> dqWorkSpaceGm, dkWorkSpaceGm, dvWorkSpaceGm;

    uint32_t cBlockIdx;
    uint32_t qPreBlockFactor;
    uint32_t qPreBlockTotal;
    uint32_t qPreBlockTail;
    uint32_t kvPreBlockFactor;
    uint32_t kvPreBlockTotal;
    uint32_t kvPreBlockTail;

    uint32_t vPreBlockFactor;
    uint32_t vPreBlockTotal;
    uint32_t vPreBlockTail;

    int64_t initdqSize;
    int64_t dqOffset;
    int64_t initdkSize;
    int64_t dkvOffset;
    int64_t initdvSize;
    int64_t dvOffset;

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag>& resource, AscendC::TPipe* pipe_in, __gm__ uint8_t* dq, __gm__ uint8_t* dk,
                  __gm__ uint8_t* dv, __gm__ uint8_t* drop_mask, __gm__ uint8_t* workspace, __gm__ uint8_t* tiling_in)
    {
        cBlockIdx = AscendC::GetBlockIdx();
        pipe = pipe_in;
        (void)drop_mask;

        __gm__ TilingData* tilingData = reinterpret_cast<__gm__ TilingData*>(tiling_in);
        int64_t dqWorkSpaceOffset = tilingData->dqWorkSpaceOffset;
        int64_t dkWorkSpaceOffset = tilingData->dkWorkSpaceOffset;
        int64_t dvWorkSpaceOffset = tilingData->dvWorkSpaceOffset;
        int64_t qSize = tilingData->qSize;
        int64_t kvSize = tilingData->kvSize;

        uint32_t coreNum = tilingData->coreNum;

        // compute tiling params
        qPreBlockFactor = (qSize + coreNum - 1) / coreNum;
        qPreBlockTotal = (qSize + qPreBlockFactor - 1) / qPreBlockFactor;
        int64_t qPreTailNumTmp = qSize % qPreBlockFactor;
        qPreBlockTail = qPreTailNumTmp == 0 ? qPreBlockFactor : qPreTailNumTmp;

        kvPreBlockFactor = (kvSize + coreNum - 1) / coreNum;
        kvPreBlockTotal = (kvSize + kvPreBlockFactor - 1) / kvPreBlockFactor;
        int64_t kvPreTailNumTmp = kvSize % kvPreBlockFactor;
        kvPreBlockTail = kvPreTailNumTmp == 0 ? kvPreBlockFactor : kvPreTailNumTmp;

        if constexpr (!std::is_same_v<TilingData, FAGv2TilingData>) {
            const int64_t vSize = tilingData->vSize;
            vPreBlockFactor = (vSize + coreNum - 1) / coreNum;
            vPreBlockTotal = (vSize + vPreBlockFactor - 1) / vPreBlockFactor;
            const int64_t tail = vSize % vPreBlockFactor;
            vPreBlockTail = tail == 0 ? vPreBlockFactor : tail;
        }

        dqWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace + dqWorkSpaceOffset / sizeof(float));
        dkWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace + dkWorkSpaceOffset / sizeof(float));
        dvWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace + dvWorkSpaceOffset / sizeof(float));

        initdqSize = cBlockIdx == qPreBlockTotal - 1 ? qPreBlockTail : qPreBlockFactor;
        dqOffset = ((int64_t)cBlockIdx) * qPreBlockFactor;
        initdkSize = cBlockIdx == kvPreBlockTotal - 1 ? kvPreBlockTail : kvPreBlockFactor;
        dkvOffset = ((int64_t)cBlockIdx) * kvPreBlockFactor;
        if constexpr (!std::is_same_v<TilingData, FAGv2TilingData>) {
            initdvSize = cBlockIdx == vPreBlockTotal - 1 ? vPreBlockTail : vPreBlockFactor;
            dvOffset = ((int64_t)cBlockIdx) * vPreBlockFactor;
        }
    }

    CATLASS_DEVICE
    ~BlockEpilogue() {}

    CATLASS_DEVICE
    void StoreZeros(AscendC::GlobalTensor<float> dst, uint32_t size,
                    const AscendC::LocalTensor<float>& zeros, uint32_t chunkSize)
    {
        for (uint32_t offset = 0; offset < size;) {
            const uint32_t remaining = size - offset;
            const uint32_t count = remaining < chunkSize ? remaining : chunkSize;
            AscendC::DataCopyPad(dst[offset], zeros,
                                 AscendC::DataCopyExtParams{1, count * static_cast<uint32_t>(sizeof(float)), 0, 0, 0});
            offset += count;
        }
    }

    CATLASS_DEVICE
    void operator()()
    {
        if (g_coreType != AscendC::AIV) {
            return;
        }

        const bool clearQ = cBlockIdx < qPreBlockTotal;
        const bool clearK = cBlockIdx < kvPreBlockTotal;
        bool clearV = clearK;
        if constexpr (!std::is_same_v<TilingData, FAGv2TilingData>) {
            clearV = cBlockIdx < vPreBlockTotal;
        }
        if (!clearQ && !clearK && !clearV) {
            return;
        }

        // Use the same UB stack buffer as InitOutput, but keep it read-only
        // across all three workspace stores.
        AscendC::LocalTensor<float> zeros;
        AscendC::PopStackBuffer<float, AscendC::TPosition::LCM>(zeros);
        constexpr uint32_t maxChunkSize = 255 * 32 / sizeof(float);
        const uint32_t bufferSize = zeros.GetSize();
        const uint32_t chunkSize = bufferSize < maxChunkSize ? bufferSize : maxChunkSize;
        AscendC::Duplicate(zeros, 0.0f, chunkSize);

        const auto zerosReady = pipe->FetchEventID(AscendC::HardEvent::V_MTE3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(zerosReady);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(zerosReady);

        if (clearQ) {
            StoreZeros(dqWorkSpaceGm[dqOffset], initdqSize, zeros, chunkSize);
        }
        if (clearK) {
            StoreZeros(dkWorkSpaceGm[dkvOffset], initdkSize, zeros, chunkSize);
        }
        if (clearV) {
            if constexpr (std::is_same_v<TilingData, FAGv2TilingData>) {
                StoreZeros(dvWorkSpaceGm[dkvOffset], initdkSize, zeros, chunkSize);
            } else {
                StoreZeros(dvWorkSpaceGm[dvOffset], initdvSize, zeros, chunkSize);
            }
        }

        const auto storeDone = pipe->FetchEventID(AscendC::HardEvent::MTE3_V);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(storeDone);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(storeDone);
    }
};

// FAGv2 uses its own workspace layout and fixed-order gradient reduction.
template <class ElementVecDtype>
class BlockEpilogue<EpilogueAtlasA2FAGPre, ElementVecDtype, FAGv2TilingData> {
  public:
    using TilingData = FAGv2TilingData;
    using DispatchPolicy = EpilogueAtlasA2FAGPre;
    using ArchTag = typename DispatchPolicy::ArchTag;

    AscendC::TPipe* pipe;
    AscendC::GlobalTensor<float> dqWorkSpaceGm, dkWorkSpaceGm, dvWorkSpaceGm;

    uint32_t cBlockIdx;
    uint64_t qPreBlockFactor;
    uint32_t qPreBlockTotal;
    uint32_t qPreBlockTail;
    uint64_t kvPreBlockFactor;
    uint32_t kvPreBlockTotal;
    uint32_t kvPreBlockTail;

    bool initDq;
    bool initDkv;
    int64_t initdqSize;
    int64_t dqOffset;
    int64_t initdkSize;
    int64_t dkvOffset;

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag>& resource, AscendC::TPipe* pipe_in, __gm__ uint8_t* dq, __gm__ uint8_t* dk,
                  __gm__ uint8_t* dv, __gm__ uint8_t* drop_mask, __gm__ uint8_t* workspace, __gm__ uint8_t* tiling_in)
    {
        cBlockIdx = AscendC::GetBlockIdx();
        pipe = pipe_in;
        (void)drop_mask;

        __gm__ TilingData* tilingData = reinterpret_cast<__gm__ TilingData*>(tiling_in);
        int64_t dqWorkSpaceOffset = tilingData->dqWorkSpaceOffset;
        int64_t dkWorkSpaceOffset = tilingData->dkWorkSpaceOffset;
        int64_t dvWorkSpaceOffset = tilingData->dvWorkSpaceOffset;
        int64_t qSize = tilingData->qSize;
        int64_t kvSize = tilingData->kvSize * tilingData->kvPartitions;
        uint32_t coreNum = tilingData->coreNum;
        const bool headwiseDq =
            FagV2UsesCausalCuts(tilingData->coreNum, tilingData->causalCutCount) && tilingData->qkHeadDim == 128;
        initDq = !tilingData->writeFirstDq || (tilingData->balanceFull && !headwiseDq);
        initDkv = !tilingData->writeFirstDkv;

        // compute tiling params
        qPreBlockFactor = (qSize == 0 ? 8 : (qSize + 8 * coreNum - 1) / (8 * coreNum) * 8);
        qPreBlockTotal = (qSize + qPreBlockFactor - 1) / qPreBlockFactor;
        int64_t qPreTailNumTmp = qSize % qPreBlockFactor;
        qPreBlockTail = qPreTailNumTmp == 0 ? qPreBlockFactor : qPreTailNumTmp;

        kvPreBlockFactor = (kvSize == 0 ? 8 : (kvSize + 8 * coreNum - 1) / (8 * coreNum) * 8);
        kvPreBlockTotal = (kvSize + kvPreBlockFactor - 1) / kvPreBlockFactor;
        int64_t kvPreTailNumTmp = kvSize % kvPreBlockFactor;
        kvPreBlockTail = kvPreTailNumTmp == 0 ? kvPreBlockFactor : kvPreTailNumTmp;

        dqWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace + dqWorkSpaceOffset / sizeof(float));
        dkWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace + dkWorkSpaceOffset / sizeof(float));
        dvWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace + dvWorkSpaceOffset / sizeof(float));

        initdqSize = cBlockIdx == qPreBlockTotal - 1 ? qPreBlockTail : qPreBlockFactor;
        dqOffset = ((int64_t)cBlockIdx) * qPreBlockFactor + (tilingData->balanceFull ? qSize : 0);
        initdkSize = cBlockIdx == kvPreBlockTotal - 1 ? kvPreBlockTail : kvPreBlockFactor;
        dkvOffset = ((int64_t)cBlockIdx) * kvPreBlockFactor;
    }

    CATLASS_DEVICE
    ~BlockEpilogue() {}

    CATLASS_DEVICE
    void operator()()
    {
        if (g_coreType == AscendC::AIV && initDq && cBlockIdx < qPreBlockTotal) {
            AscendC::InitOutput<float>(dqWorkSpaceGm[dqOffset], initdqSize, 0);
        }

        if (g_coreType == AscendC::AIV && initDkv && cBlockIdx < kvPreBlockTotal) {
            AscendC::InitOutput<float>(dkWorkSpaceGm[dkvOffset], initdkSize, 0);
            AscendC::InitOutput<float>(dvWorkSpaceGm[dkvOffset], initdkSize, 0);
        }
    }
};

} // namespace Catlass::Epilogue::Block

#endif // CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FAG_PRE_HPP
