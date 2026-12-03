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
#ifndef FLASH_ATTN_NPU_ASCEND950_V3_FAG_EPILOGUE_PRE_HPP
#define FLASH_ATTN_NPU_ASCEND950_V3_FAG_EPILOGUE_PRE_HPP

#include "catlass/arch/resource.hpp"
#include "fag_common.h"
#include "fag_det_schedule.hpp"

namespace Catlass::Epilogue::Block {

template <class ArchTag, class TilingData, bool PlannedKernel = false>
class FagPre {
  public:
    CATLASS_DEVICE void Init(Catlass::Arch::Resource<ArchTag>& resource, GM_ADDR workspace, GM_ADDR tiling)
    {
        tiling_ = reinterpret_cast<const __gm__ TilingData*>(tiling);
        dqWorkspace_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + tiling_->dqOffset));
        dkWorkspace_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + tiling_->dkOffset));
        dvWorkspace_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + tiling_->dvOffset));
        zeroUb_ = resource.ubBuf.template GetBufferByByte<float>(0);
        workspace_ = workspace;
    }

    CATLASS_DEVICE void operator()(uint32_t vectorCoreId, uint32_t vectorCoreNum, event_t vToMte3Event,
                                   bool skipDqClear = false)
    {
        // A head-owned deterministic lane overwrites every dQ row in column zero.
        // Its private KV slots also initialize on first use.
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
        const bool grouped = tiling_->detKind == fag_det::KIND_GQA_CAUSAL ||
                             tiling_->detKind == fag_det::KIND_PADDED_COLUMN ||
#else  /* FAG_COLUMN_SCHEDULE_KERNEL */
        const bool causalPlan = tiling_->detKind == fag_det::KIND_BALANCED_COLUMN &&
                                tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::CAUSAL);
        const bool grouped = tiling_->detDqPlanes == 2 || tiling_->detDenseFirst || causalPlan ||
                             tiling_->detKind == fag_det::KIND_GQA_CAUSAL ||
                             tiling_->detKind == fag_det::KIND_PADDED_COLUMN ||
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
                             (tiling_->layout != static_cast<uint32_t>(FAGTiling950::Layout::TND) &&
                              tiling_->detKind == fag_det::KIND_TND_GQA_COLUMN);
#ifndef FAG_COLUMN_SCHEDULE_KERNEL
        if (tiling_->wideHeadOwn != 0 || fag_det::OwnsHead(tiling_->detKind) || grouped) {
#else  /* FAG_COLUMN_SCHEDULE_KERNEL */
        if (tiling_->detKind == fag_det::KIND_SMALL_TABLE || tiling_->detKind == fag_det::KIND_DENSE_SEGMENTS ||
            tiling_->wideHeadOwn != 0 || fag_det::OwnsHead(tiling_->detKind) || grouped) {
#endif /* FAG_COLUMN_SCHEDULE_KERNEL */
            return;
        }
        constexpr uint32_t tileElements = 20U * 1024U;
        AscendC::Duplicate(zeroUb_, 0.0F, tileElements);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vToMte3Event);

        // dqPostAbsorb=1 (deterministic): the dq workspace is a single rolling
        // tile (qTile x RoundUp(qkHeadDim,8) floats, see fag_tiling.cpp), NOT
        // the full S1*N1 region.  Clearing the full count here would overrun
        // into the dk/dv/delta regions and race with FagSoftmaxGradFront's
        // delta writes (no barrier between the two epilogue calls).
        const uint64_t dqCount = tiling_->dqPostAbsorb
                                     ? static_cast<uint64_t>(tiling_->qTile) * ((tiling_->qkHeadDim + 7U) / 8U * 8U)
                                     : static_cast<uint64_t>(tiling_->totalQ) * tiling_->qHeadNum * tiling_->qkHeadDim;
        const uint64_t dkCount = static_cast<uint64_t>(tiling_->totalKv) * tiling_->kvHeadNum * tiling_->qkHeadDim;
        const uint64_t dvCount = static_cast<uint64_t>(tiling_->totalKv) * tiling_->kvHeadNum * tiling_->vHeadDim;
        if (!skipDqClear && (!PlannedKernel || tiling_->columnPlanKind != 3U)) {
            ClearRegion(dqWorkspace_, dqCount, vectorCoreId, vectorCoreNum);
        }
        // Skip dk/dv workspace clear when those regions are unused or overwritten:
        //   - detPrivDkv: first write overwrites the private column buffer
        //   - earlyDkvCast: Fixpipe writes bf16 outputs; dk/dv WS size is 0
        //   - skipDkvClear: D<=128 full-coverage; first Fixpipe overwrites each column
        if (tiling_->detPrivDkv == 0 && tiling_->earlyDkvCast == 0 && tiling_->skipDkvClear == 0) {
            ClearRegion(dkWorkspace_, dkCount, vectorCoreId, vectorCoreNum);
            if (tiling_->wideDvResident == 0 || tiling_->legacyVarlenSchedule == 2U) {
                ClearRegion(dvWorkspace_, dvCount, vectorCoreId, vectorCoreNum);
            }
        }
        // readyCounter/doneCounter live at workspace_[0..15]. The non-det
        // tiler sets dqOffset=0 so ClearRegion already zeros that range;
        // Only reset when a dedicated sync region was reserved (deterministic
        // layouts use MULTI_CORE_SYNC_BYTES before dq).
        if (vectorCoreId == 0 && tiling_->dqOffset >= FAGTiling950::MULTI_CORE_SYNC_BYTES) {
            // Use atomics so the zeroing is visible at L2 — a scalar store
            // could sit in this core's DCache and never reach the L2 where
            // AtomicAdd/poll operate.
            AscendC::AtomicExch(reinterpret_cast<__gm__ uint64_t*>(workspace_), (uint64_t)0); // readyCounter
            AscendC::AtomicExch(reinterpret_cast<__gm__ uint64_t*>(workspace_ + sizeof(uint64_t)),
                                (uint64_t)0); // doneCounter
        }
    }

  private:
    CATLASS_DEVICE void ClearRegion(AscendC::GlobalTensor<float>& dst, uint64_t elementCount, uint32_t vectorCoreId,
                                    uint32_t vectorCoreNum)
    {
        constexpr uint32_t tileElements = 20U * 1024U;
        if (vectorCoreNum == 0U)
            return;
        const uint64_t perCore = (elementCount + vectorCoreNum - 1U) / vectorCoreNum;
        const uint64_t rangeBegin = static_cast<uint64_t>(vectorCoreId) * perCore;
        if (rangeBegin >= elementCount)
            return;
        const uint64_t rangeCount = elementCount - rangeBegin < perCore ? elementCount - rangeBegin : perCore;
        uint64_t done = 0;
        while (done < rangeCount) {
            const uint64_t remaining = rangeCount - done;
            const uint32_t current = static_cast<uint32_t>(remaining < tileElements ? remaining : tileElements);
            const uint64_t gmOffset = rangeBegin + done;
            const uint32_t aligned = current / 8U * 8U;
            if (aligned != 0U) {
                AscendC::DataCopy(dst[gmOffset], zeroUb_, aligned);
            }
            const uint32_t tail = current - aligned;
            if (tail != 0U) {
                AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(tail * sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPad(dst[gmOffset + aligned], zeroUb_, copyParams);
            }
            done += current;
        }
    }

    const __gm__ TilingData* tiling_ = nullptr;
    GM_ADDR workspace_ = nullptr;
    AscendC::GlobalTensor<float> dqWorkspace_;
    AscendC::GlobalTensor<float> dkWorkspace_;
    AscendC::GlobalTensor<float> dvWorkspace_;
    AscendC::LocalTensor<float> zeroUb_;
};

} // namespace Catlass::Epilogue::Block

#endif
