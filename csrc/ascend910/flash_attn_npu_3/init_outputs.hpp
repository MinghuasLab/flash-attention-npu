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

#ifndef EPILOGUE_BLOCK_BLOCK_EPILOGUE_INIT_OUTPUTS_HPP_T
#define EPILOGUE_BLOCK_BLOCK_EPILOGUE_INIT_OUTPUTS_HPP_T

#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "fa_block.h"

namespace Catlass::Epilogue::Block {

template <class AttnOutType_, class LseOutType_, LseModeT LSE_MODE_>
class BlockEpilogue<EpilogueAtlasA2InitOutWhenZero<LSE_MODE_>, AttnOutType_, LseOutType_> {
  public:
    using DispatchPolicy = EpilogueAtlasA2InitOutWhenZero<LSE_MODE_>;
    using ArchTag = typename DispatchPolicy::ArchTag;

    using ElementAttnOut = typename AttnOutType_::Element;
    using ElementLseOut = typename LseOutType_::Element;

    using LayoutAttnOut = typename AttnOutType_::Layout;
    using LayoutLseOut = typename LseOutType_::Layout;

    static constexpr LseModeT LSE_MODE = DispatchPolicy::LSE_MODE;
    static constexpr float ATTN_OUT_INI = 0;
    static constexpr float LSE_OUT_INI = 3e+99;
    static constexpr uint32_t HALF_ELEM_NUM_PER_BLK = 16;
    static constexpr uint32_t FLOAT_ELEM_NUM_PER_BLK = 8;
    static constexpr uint32_t HALF_ELEM_NUM_PER_RPT = 128;
    static constexpr uint32_t FLOAT_ELEM_NUM_PER_RPT = 64;
    static constexpr uint32_t UB_UINT8_BLOCK_SIZE = 16384;
    static constexpr uint32_t FLOAT_BLOCK_SIZE = 8;

    template <class Resource>
    __aicore__ inline BlockEpilogue(Resource& resource)
    {
        // Allocate UB space
        constexpr uint32_t ATTN_OUT_INIT_UB_TENSOR_OFFSET = 0;
        constexpr uint32_t LSE_OUT_INIT_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE;

        attnOutUbTensor = resource.ubBuf.template GetBufferByByte<ElementAttnOut>(ATTN_OUT_INIT_UB_TENSOR_OFFSET);
        lseOutUbTensor = resource.ubBuf.template GetBufferByByte<ElementLseOut>(LSE_OUT_INIT_UB_TENSOR_OFFSET);
    }

    __aicore__ inline void SubCoreCompute(AscendC::GlobalTensor<ElementAttnOut> gOutput,
                                          AscendC::GlobalTensor<ElementLseOut> gLse, const LayoutAttnOut& layoutOutput,
                                          const LayoutLseOut& layoutLse, uint32_t qSThisSubBlock,
                                          uint32_t qNThisSubBlock, uint32_t outputStride, uint32_t oHeadStride)
    {
        // layoutOutput.shape(1) is the contiguous BSND O token stride (qHeads*embedV)
        // for every input layout, so dividing it by qHeads recovers embedV.
        uint32_t oHiddenSize = layoutOutput.shape(1);
        uint32_t qHeads = layoutLse.shape(0);
        uint32_t embedV = oHiddenSize / qHeads;
        uint32_t embedRoundV = RoundUp(embedV, HALF_ELEM_NUM_PER_BLK);
        // Reuse scratch only after local pipes finish; task-state flags belong to delayed rescale.
        AscendC::PipeBarrier<PIPE_ALL>();
        // init attnOut with 0
        AscendC::Duplicate(attnOutUbTensor, static_cast<ElementAttnOut>(ATTN_OUT_INI), embedRoundV * qSThisSubBlock);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID6);
        for (uint32_t qNIdx = 0; qNIdx < qNThisSubBlock; qNIdx++) {
            AscendC::DataCopyPad(gOutput[qNIdx * oHeadStride], attnOutUbTensor,
                                 AscendC::DataCopyExtParams(qSThisSubBlock, embedV * sizeof(ElementAttnOut), 0,
                                                            (outputStride - embedV) * sizeof(ElementAttnOut), 0));
        }
        if constexpr (LSE_MODE_ == LseModeT::OUT_ONLY) {
            // init lseOut with inf
            uint32_t lseHeadStride = layoutLse.shape(1);
            AscendC::Duplicate(lseOutUbTensor, LSE_OUT_INI, qSThisSubBlock);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID7);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID7);
            for (uint32_t qNIdx = 0; qNIdx < qNThisSubBlock; qNIdx++) {
                AscendC::DataCopyPad(gLse[qNIdx * lseHeadStride], lseOutUbTensor,
                                     AscendC::DataCopyExtParams(1, qSThisSubBlock * sizeof(float), 0, 0, 0));
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementAttnOut> gOutput,
                                      AscendC::GlobalTensor<ElementLseOut> gLse, const LayoutAttnOut& layoutOutput,
                                      const LayoutLseOut& layoutLse, uint32_t qSBlockSize, uint32_t qNBlockSize,
                                      uint32_t outputStride, uint32_t oHeadStride)
    {
        uint32_t rowNum = qSBlockSize * qNBlockSize;

        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();

        uint32_t qNSplitSubBlock = qNBlockSize / subBlockNum;
        uint32_t qNThisSubBlock = (qNBlockSize == 1U)   ? 1
                                  : (subBlockIdx == 1U) ? (qNBlockSize - qNSplitSubBlock)
                                                        : qNSplitSubBlock;
        uint32_t rowSplitSubBlock = (qNBlockSize == 1U) ? (qSBlockSize / subBlockNum) : (qSBlockSize * qNSplitSubBlock);
        uint32_t rowActualSubBlock = (subBlockIdx == 1U) ? (rowNum - rowSplitSubBlock) : rowSplitSubBlock;
        uint32_t rowOffsetSubBlock = subBlockIdx * rowSplitSubBlock;
        uint32_t outRowOffsetSubBlock = (qNBlockSize == 1U) ? rowOffsetSubBlock : 0;
        uint32_t outHeadOffsetSubBlock = (qNBlockSize == 1U) ? 0 : subBlockIdx * qNSplitSubBlock;
        uint32_t qSThisSubBlock = (qNBlockSize == 1U) ? rowActualSubBlock : qSBlockSize;
        // Rows step by the contiguous BSND token stride (qHeads*embedV) and heads
        // by the per-head plane pitch (embedV), for every input layout.
        int64_t outOffsetSubBlock = static_cast<int64_t>(outRowOffsetSubBlock) * outputStride +
                                    static_cast<int64_t>(outHeadOffsetSubBlock) * oHeadStride;
        auto gOutputSubBlock = gOutput[outOffsetSubBlock];
        auto layoutOutputSubBlock = layoutOutput;

        uint32_t outLseRowOffsetSubBlock = (qNBlockSize == 1U) ? 0 : subBlockIdx * qNSplitSubBlock;
        uint32_t outLseColOffsetSubBlock = (qNBlockSize == 1U) ? rowOffsetSubBlock : 0;
        int64_t lseOffsetSubBlock = layoutLse.GetOffset(MatrixCoord(outLseRowOffsetSubBlock, outLseColOffsetSubBlock));
        auto gLseThisSubBlock = gLse[lseOffsetSubBlock];
        auto layoutLseThisSubBlock = layoutLse;

        if (rowActualSubBlock > 0U) {
            SubCoreCompute(gOutputSubBlock, gLseThisSubBlock, layoutOutputSubBlock, layoutLseThisSubBlock,
                           qSThisSubBlock, qNThisSubBlock, outputStride, oHeadStride);
        }
    }

  private:
    AscendC::LocalTensor<ElementAttnOut> attnOutUbTensor;
    AscendC::LocalTensor<ElementLseOut> lseOutUbTensor;
};
} // namespace Catlass::Epilogue::Block
#endif // EPILOGUE_BLOCK_BLOCK_EPILOGUE_INIT_OUTPUTS_HPP_T
