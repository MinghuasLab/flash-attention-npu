/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 */

#pragma once

#include "../../ascend950/flash_attn_npu_3/rescale_o.hpp"

namespace fa3_mask {

// Delayed PV may belong to a different task than the current QK tile.
// Use the producer's statistics slot for the adjustment and the original rescale.
template <class Rescale>
class TreeRescaleO {
  public:
    template <class Resource>
    __aicore__ inline TreeRescaleO(Resource& resource, const fa950_plan::UbPlan& ub) : rescale_(resource, ub)
    {
        const auto base = resource.ubBuf.template GetBufferByByte<float>(0).GetPhyAddr();
        sumBase_ = base + ub.gl;
        maxBase_ = base + ub.gm;
    }

    template <bool LseMode, class TensorDst, class Tile>
    __aicore__ inline void operator()(TensorDst& output, AscendC::GlobalTensor<float> lse, Catlass::GemmCoord shape,
                                      uint32_t tileMod, Catlass::Arch::CrossCoreFlag pvReadyFlag, const Tile& tile,
                                      AscendC::GlobalTensor<float> partialO, AscendC::GlobalTensor<float> partialLse,
                                      uint32_t fdRowCapacity, uint32_t fdLseSubStride)
    {
        rescale_.SetStatsSlot(tile.statsSlot);
        const bool last = tile.relIdx == tile.kvSLoopCount - 1U;
        if (tile.writePartial && last) {
            const uint32_t rows = tile.qSBlockSize * tile.qNBlockSize;
            const uint32_t split = (rows + 7U) / 8U * 8U / AscendC::GetSubBlockNum();
            const uint32_t first = split < rows ? split : rows;
            const uint32_t localRows = AscendC::GetSubBlockIdx() == 0U ? first : rows - first;
            if (localRows > 0U) {
                const uint32_t offset = tile.statsSlot * fa950_plan::STATS_SLOT_BYTES;
                SetMaskedPartialDivisor((__ubuf__ float*)(sumBase_ + offset), (__ubuf__ float*)(maxBase_ + offset),
                                        localRows, static_cast<float>(tile.fullKvLength));
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        rescale_.template operator()<LseMode>(
            output, lse, shape, tileMod, tile.pipelineTileSeq, tile.relIdx == 0U, last, pvReadyFlag, false, 0U,
            tile.qSBlockSize, tile.qNBlockSize, tile.lseHeadStride, tile.strideO, tile.oHeadStride, 0, 0, 0U, 0U,
            partialO, partialLse, tile.writePartial, tile.partialId, fdRowCapacity, fdLseSubStride, 1.0f, false);
    }

  private:
    // A fully blocked split has unit softmax numerators and an LSE of
    // -FLT_MAX, which loses log(split length). Store sum(V_split) / KV
    // instead of a local mean, so even a short tail has the correct weight.
    __simd_vf__ static inline void SetMaskedPartialDivisor(__ubuf__ float* sums, __ubuf__ float* maxima,
                                                           uint32_t rowCount, float fullKvLength)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> sumReg, maxReg, lengthReg;
        MaskReg mask = UpdateMask<float>(rowCount);
        MaskReg blocked;
        LoadAlign<float, LoadDist::DIST_NORM>(sumReg, sums);
        LoadAlign<float, LoadDist::DIST_NORM>(maxReg, maxima);
        Compares<float, AscendC::CMPMODE::EQ>(blocked, maxReg, -std::numeric_limits<float>::max(), mask);
        Duplicate<float, MaskMergeMode::ZEROING, float>(lengthReg, fullKvLength, mask);
        Select(sumReg, lengthReg, sumReg, blocked);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(sums, sumReg, mask);
    }

    Rescale rescale_;
    uint64_t sumBase_;
    uint64_t maxBase_;
};
} // namespace fa3_mask
