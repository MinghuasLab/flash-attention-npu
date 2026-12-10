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

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_ONLINE_SOFTMAX_NO_MASK_HPP_T
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_ONLINE_SOFTMAX_NO_MASK_HPP_T

#include "catlass/catlass.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "kernel_common.hpp"
#include "fa_block.h"

namespace Catlass::Epilogue::Block {

template <class OutputType_, class InputType_, class MaskType_, LseModeT LSE_MODE_, bool HAS_SOFTCAP_>
class BlockEpilogue<EpilogueAtlasA2OnlineSoftmaxT<LSE_MODE_, float, HAS_SOFTCAP_>, OutputType_, InputType_, MaskType_> {
  public:
    struct TaskPlan {
        uint32_t subBlockIdx;
        uint32_t rowActualThisSubBlock;
        uint32_t rowOffsetThisSubBlock;
    };

    using DispatchPolicy = EpilogueAtlasA2OnlineSoftmaxT<LSE_MODE_, float, HAS_SOFTCAP_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementOutput = typename OutputType_::Element;
    using ElementInput = typename InputType_::Element;
    using ElementMask = typename MaskType_::Element;

    using LayoutOutput = typename OutputType_::Layout;
    using LayoutInput = typename InputType_::Layout;
    using LayoutMask = typename MaskType_::Layout;

    static constexpr LseModeT LSE_MODE = DispatchPolicy::LSE_MODE;

    static constexpr uint32_t BLOCK_SIZE_IN_BYTE = 32;
    static constexpr uint32_t REPEAT_SIZE_IN_BYTE = 256;
    static constexpr uint32_t FLOAT_BLOCK_SIZE = 8;
    static constexpr uint32_t FLOAT_VECTOR_SIZE = 64;
    static constexpr uint32_t BLOCK_SIZE = 16;
    static constexpr uint32_t UB_UINT8_VECTOR_SIZE = 1024;
    static constexpr uint32_t UB_UINT8_BLOCK_SIZE = 16384;
    static constexpr uint32_t VECTOR_SIZE = 128;
    static constexpr uint32_t MAX_UB_S_ELEM_NUM = 8192;

    static constexpr uint32_t DIRECT_REDUCED_OFFSET = 6 * UB_UINT8_VECTOR_SIZE / sizeof(float);
    static constexpr uint32_t MAX_ROW_NUM_SUB_CORE = 256;
    static constexpr int64_t UB_FLOAT_LINE_SIZE = 64;
    static constexpr uint32_t TASK_STATE_SLOTS = 3;
    static constexpr uint32_t TASK_GM_UB_TENSOR_OFFSET =
        11 * UB_UINT8_BLOCK_SIZE + 4 * UB_UINT8_VECTOR_SIZE + 2 * REPEAT_SIZE_IN_BYTE;
    static constexpr uint32_t TASK_GL_UB_TENSOR_OFFSET =
        TASK_GM_UB_TENSOR_OFFSET + TASK_STATE_SLOTS * MAX_ROW_NUM_SUB_CORE * sizeof(float);

    static constexpr uint32_t CAUSAL_MAX_COLUMN_NUM = KernelCommon::MAX_KV_STACK_LEN;
    static constexpr uint32_t CAUSAL_MAX_ROWS_PER_LOOP = FLOAT_VECTOR_SIZE;
    static constexpr uint32_t CAUSAL_KEEP_STRIDE = CAUSAL_MAX_COLUMN_NUM / 8;
    // Reuse the first 4 KiB of the raw GM-mask scratch; it does not alias P.
    static constexpr uint32_t CAUSAL_KEEP_UB_OFFSET = 11 * UB_UINT8_BLOCK_SIZE;
    // Tree-mask staging ring (P-B: 1 byte per S column). Three 1 KiB int8
    // staging slots at +0/+1 KiB/+2 KiB inside the 4.5 KiB keep scratch
    // (CAUSAL_KEEP_UB_OFFSET .. TASK_GM_UB_TENSOR_OFFSET); the 1 KiB fp16
    // cast buffer sits at +3 KiB and the two 64B predicate slots at +4 KiB
    // (384 B stay spare; nothing aliases P or the task slots). Each slot
    // pairs with its OWN hard event ID (V_MTE2 / MTE2_V directions), mirroring
    // the S-tile ping-pong's one-ID-per-buffer idiom: hardware event flags
    // hold at most ONE outstanding token per (direction, ID), so a shared ID
    // cannot credit multiple in-flight copies.
    static constexpr uint32_t TREE_STAGE_RING_DEPTH = 3U;
    // Slot bases in halves of the keep scratch (1 KiB = 512 halves each).
    static constexpr uint32_t TREE_STAGE_RING_HALVES[TREE_STAGE_RING_DEPTH] = {0U, 512U, 1024U};
    // fp16 target of the UB-local int8->half row cast: 1 KiB at +3 KiB.
    static constexpr uint32_t TREE_CAST_UB_HALVES = 1536U;
    // Numeric values 5/6/7 (the EVENT_IDn macros are not yet defined at class
    // scope in every TU; the IDs are ABI-fixed small ints).
    static constexpr uint32_t TREE_STAGE_RING_EVENT[TREE_STAGE_RING_DEPTH] = {5U, 6U, 7U};
    // Tree-mask predicate slots live 4 KiB into the keep scratch, after the
    // three staging slots and the cast buffer (region holds 4.5 KiB before
    // the task slots). Two 64B slots cover a chunk of at most 2 rows.
    static constexpr uint32_t TREE_BITS_UB_OFFSET = 4096;
    static constexpr uint32_t SELECT_SCALAR_UB_OFFSET =
        TASK_GL_UB_TENSOR_OFFSET + TASK_STATE_SLOTS * MAX_ROW_NUM_SUB_CORE * sizeof(float);

    __aicore__ inline BlockEpilogue() {}

    __aicore__ inline ~BlockEpilogue() {}

    __aicore__ inline static TaskPlan MakeTaskPlan(uint32_t rowNum, uint32_t qSBlockSize, uint32_t qNBlockSize)
    {
        TaskPlan plan{};
        plan.subBlockIdx = AscendC::GetSubBlockIdx();
        const uint32_t subBlockNum = AscendC::GetSubBlockNum();
        const uint32_t qNSplitSubBlock = qNBlockSize / subBlockNum;
        const uint32_t rowSplitSubBlock = (qNBlockSize == 1U) ? qSBlockSize / 2U : qSBlockSize * qNSplitSubBlock;
        plan.rowActualThisSubBlock = (plan.subBlockIdx == 1U) ? rowNum - rowSplitSubBlock : rowSplitSubBlock;
        plan.rowOffsetThisSubBlock = plan.subBlockIdx * rowSplitSubBlock;
        return plan;
    }

    template <class Resource>
    __aicore__ inline void init(Resource& resource, float scaleValue_, float softcapValue_)
    {
        // Allocate UB space
        constexpr uint32_t LS_UB_TENSOR_OFFSET = 0;
        constexpr uint32_t LP_UB_TENSOR_OFFSET = 4 * UB_UINT8_BLOCK_SIZE;

        constexpr uint32_t TV_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t SOFTCAP_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t LM_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE + 8 * UB_UINT8_VECTOR_SIZE;
        constexpr uint32_t HM_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE;
        constexpr uint32_t LL_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + REPEAT_SIZE_IN_BYTE;
        constexpr uint32_t GM_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + 2 * REPEAT_SIZE_IN_BYTE;
        constexpr uint32_t GL_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + 5 * REPEAT_SIZE_IN_BYTE;
        constexpr uint32_t DM_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + 8 * REPEAT_SIZE_IN_BYTE;

        scaleValue = scaleValue_;
        softcapValue = softcapValue_;

        lsUbTensor = resource.ubBuf.template GetBufferByByte<float>(LS_UB_TENSOR_OFFSET);
        lpUbTensor = resource.ubBuf.template GetBufferByByte<ElementOutput>(LP_UB_TENSOR_OFFSET);
        softcapUbTensor = resource.ubBuf.template GetBufferByByte<float>(SOFTCAP_UB_TENSOR_OFFSET);
        lmUbTensor = resource.ubBuf.template GetBufferByByte<float>(LM_UB_TENSOR_OFFSET);
        hmUbTensor = resource.ubBuf.template GetBufferByByte<float>(HM_UB_TENSOR_OFFSET);
        gmUbTensor = resource.ubBuf.template GetBufferByByte<float>(GM_UB_TENSOR_OFFSET);
        dmUbTensor = resource.ubBuf.template GetBufferByByte<float>(DM_UB_TENSOR_OFFSET);
        llUbTensor = resource.ubBuf.template GetBufferByByte<float>(LL_UB_TENSOR_OFFSET);
        tvUbTensor = resource.ubBuf.template GetBufferByByte<float>(TV_UB_TENSOR_OFFSET);
        glUbTensor = resource.ubBuf.template GetBufferByByte<float>(GL_UB_TENSOR_OFFSET);
    }

    template <class Resource>
    __aicore__ inline void InitArithMask(Resource& resource)
    {
        keepUbTensor = resource.ubBuf.template GetBufferByByte<uint8_t>(CAUSAL_KEEP_UB_OFFSET);
        selectScalarUbTensor = resource.ubBuf.template GetBufferByByte<float>(SELECT_SCALAR_UB_OFFSET);
        // ForwardResource910 constructs no TPipe; reserve EVENT_ID2 exclusively for SWA
        // arith-mask S_V/V_S scalar sync and do not reuse it for other S_V/V_S waits on this core.
        maskSToVEventId = EVENT_ID2;
        maskVToSEventId = EVENT_ID2;
        AscendC::Duplicate(selectScalarUbTensor, -3.0e38f, FLOAT_BLOCK_SIZE);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ReleaseArithMaskEvents() {}

    __aicore__ inline void ApplyArithMask(uint32_t sUbOffset, uint32_t rowNumCurLoop, uint32_t columnNum,
                                          uint32_t columnNumRound, int64_t diagS0, uint32_t rowOffset,
                                          uint32_t qSBlockSize)
    {
        auto sTile = lsUbTensor[sUbOffset];
        AscendC::SetMaskNorm();
        uint32_t token = rowOffset % qSBlockSize;
        uint32_t r = 0;
        while (r < rowNumCurLoop) {
            const uint32_t segLen = AscendC::Std::min(rowNumCurLoop - r, qSBlockSize - token);
            const int64_t v0 = diagS0 + static_cast<int64_t>(token) + 1;
            const int64_t vLast = v0 + static_cast<int64_t>(segLen) - 1;
            const int32_t maxV = vLast <= 0
                                     ? 0
                                     : (vLast >= static_cast<int64_t>(columnNum) ? static_cast<int32_t>(columnNum)
                                                                                 : static_cast<int32_t>(vLast));
            const uint32_t rectStart = AscendC::Std::min(static_cast<uint32_t>((maxV + 7) & ~7), columnNumRound);
            for (uint32_t c = rectStart; c < columnNumRound; c += 64U) {
                const uint32_t lanes = AscendC::Std::min(64U, columnNumRound - c);
                uint64_t bits[2] = {(lanes >= 64U ? ~uint64_t{0} : ((uint64_t{1} << lanes) - uint64_t{1})),
                                    uint64_t{0}};
                AscendC::Duplicate<float, true>(sTile[r * columnNumRound + c], -3.0e38f, bits,
                                                static_cast<uint8_t>(segLen), 1,
                                                static_cast<uint8_t>(columnNumRound / 8));
            }
            if (rectStart != 0U) {
                for (uint32_t i = 0; i < segLen; ++i) {
                    const int64_t rowVisible = v0 + static_cast<int64_t>(i);
                    const int32_t visible = rowVisible <= 0 ? 0
                                                            : (rowVisible >= static_cast<int64_t>(columnNum)
                                                                   ? static_cast<int32_t>(columnNum)
                                                                   : static_cast<int32_t>(rowVisible));
                    const uint32_t start = static_cast<uint32_t>(visible);
                    if (start < rectStart) {
                        const uint32_t pos = start & ~7U;
                        const uint32_t shift = start - pos;
                        const uint32_t lanes = AscendC::Std::min(rectStart - start, 64U - shift);
                        uint64_t bits[2] = {(lanes >= 64U ? ~uint64_t{0} : ((uint64_t{1} << lanes) - uint64_t{1}))
                                                << shift,
                                            uint64_t{0}};
                        AscendC::Duplicate<float, true>(sTile[(r + i) * columnNumRound + pos], -3.0e38f, bits, 1, 1, 8);
                        if (rectStart > pos + 64U) {
                            uint64_t tail[2] = {0xFFULL, uint64_t{0}};
                            AscendC::Duplicate<float, true>(sTile[(r + i) * columnNumRound + pos + 64U], -3.0e38f, tail,
                                                            1, 1, 8);
                        }
                    }
                }
            }
            token = 0;
            r += segLen;
        }
        AscendC::SetVectorMask<int8_t>(~uint64_t{0}, ~uint64_t{0});
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ApplySwaArithMask(uint32_t sUbOffset, uint32_t rowNumCurLoop, uint32_t columnNum,
                                             uint32_t columnNumRound, int64_t diagS0, uint32_t rowOffset,
                                             uint32_t qSBlockSize, int64_t leftS0, bool applyLeft, bool applyRight)
    {
        // The previous Select must finish reading keep before Scalar overwrites it.
        AscendC::SetFlag<AscendC::HardEvent::V_S>(maskVToSEventId);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(maskVToSEventId);
        auto keepWords = keepUbTensor.ReinterpretCast<uint64_t>();
        const uint32_t wordCount = CeilDiv(columnNumRound, 64U);
        uint32_t token = rowOffset % qSBlockSize;
        for (uint32_t r = 0; r < rowNumCurLoop; ++r) {
            const int64_t rowVisible = applyRight ? diagS0 + static_cast<int64_t>(token) + 1 : columnNum;
            const int64_t rowLeft = applyLeft ? leftS0 + static_cast<int64_t>(token) : 0;
            const int32_t visible =
                rowVisible <= 0 ? 0
                                : (rowVisible >= static_cast<int64_t>(columnNum) ? static_cast<int32_t>(columnNum)
                                                                                 : static_cast<int32_t>(rowVisible));
            for (uint32_t j = 0; j < wordCount; ++j) {
                const int32_t bits = visible - static_cast<int32_t>(j * 64);
                // LSB-first prefix; guard both endpoints to avoid invalid shifts.
                const uint64_t word =
                    bits >= 64 ? UINT64_MAX : (bits <= 0 ? uint64_t{0} : ((uint64_t{1} << bits) - uint64_t{1}));
                const int64_t leftBits = rowLeft - static_cast<int64_t>(j * 64);
                const uint64_t leftWord =
                    leftBits >= 64 ? UINT64_MAX
                                   : (leftBits <= 0 ? uint64_t{0} : ((uint64_t{1} << leftBits) - uint64_t{1}));
                keepWords.SetValue(r * (CAUSAL_KEEP_STRIDE / sizeof(uint64_t)) + j, word & ~leftWord);
            }
            if (++token == qSBlockSize) {
                token = 0;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(maskSToVEventId);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(maskSToVEventId);
        AscendC::SetCmpMask(selectScalarUbTensor);
        AscendC::PipeBarrier<PIPE_V>();

        // Predicate rows are 32B-aligned slots, not a flat rows*W bitstream.
        // Count mode handles W's partial repeat without touching the next row.
        // The low-level overload emits vsel without scalar setup or mask resets.
        AscendC::SetMaskCount();
        AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(columnNumRound);
        for (uint32_t r = 0; r < rowNumCurLoop; ++r) {
            const uint32_t offset = sUbOffset + r * columnNumRound;
            AscendC::Select(lsUbTensor[offset], keepUbTensor[r * CAUSAL_KEEP_STRIDE], lsUbTensor[offset],
                            static_cast<uint8_t>(1), AscendC::BinaryRepeatParams{});
        }
        AscendC::SetMaskNorm();
        AscendC::ResetMask();
        AscendC::PipeBarrier<PIPE_V>();
    }

    // MASK_TREE: stage raw int8 mask rows (the user's 1=blocked bytes, padded
    // to a 32B row stride by the host; B3 removed the at::eq inversion) into a
    // three-slot UB staging ring, convert them to LSB-first bit-packed
    // predicate slots with a vector cast + scalar compare (half EQ 0: raw
    // byte 0 = visible -> bit 1 -> keep), and overwrite the blocked lanes of
    // the S tile with -3.0e38f via the Select/cmp-mask primitive (vsel reads
    // its sel operand as packed BITS, one per S column -- the same format the
    // SWA path packs into uint64 prefix words). UB budget: the ring (three 1
    // KiB int8 staging slots) and the predicate slots reuse the SWA keep
    // scratch region (no persistent full-tile mask buffer), and all MTE2
    // transfers are aligned 32B block copies.
    //
    // Staging handshake (one hard event ID per ring slot, both directions):
    // V_MTE2(ID) == the slot is free for MTE2 to overwrite, MTE2_V(ID) == the
    // slot's copy has landed. IDs 0-4 are owned by the S-tile ping-pong,
    // softcap and FD syncs on this core; the tree-mask path exclusively owns
    // ID5/6/7 for the V<->MTE2 directions (verified: no other user). Each ID
    // carries at most one outstanding token per direction at any time, so the
    // accounting below is boolean-exact. InitTreeMaskEvents presets one free
    // token per slot; TreeMaskStageChunk spends it before the overwriting
    // DataCopy and returns a filled token; the chunk loop spends the filled
    // token before convert/apply and returns a free token on release. Every
    // ApplyTreeMask call returns all three IDs to (filled: none, free: set),
    // and the kernel-exit drain waits exactly those three free tokens back.
    // An unmatched preset/drain pair keeps the core from retiring (AICore
    // wait with the launch never completing -- the fix1 history), so the two
    // must stay mirrored.
    __aicore__ inline void InitTreeMaskEvents()
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ReleaseTreeMaskEvents()
    {
        // Kernel-exit drain: wait out the one free-slot token preset on each
        // ring ID (untouched presets when no chunk ever ran, otherwise the
        // last release of each slot -- each ID is left set by the final
        // consume of its slot), balancing every init preset the same way the
        // drain of IDs 0-4 does.
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
        AscendC::PipeBarrier<PIPE_V>();
    }

    template <class Resource>
    __aicore__ inline void InitTreeMask(Resource& resource)
    {
        // Reuse the SWA keep scratch (the raw GM-mask region between
        // CAUSAL_KEEP_UB_OFFSET and the task-state slots; never aliases P):
        // three 1 KiB int8 ring slots stage the raw mask rows (offsets
        // +0/+1 KiB/+2 KiB), a 1 KiB fp16 buffer at +3 KiB receives the
        // UB-local int8->half cast, two 64B predicate slots sit at +4 KiB,
        // and the SWA select-scalar slot provides the -3.0e38f cmp-mask
        // source.
        treeMaskUbTensor8 = resource.ubBuf.template GetBufferByByte<uint8_t>(CAUSAL_KEEP_UB_OFFSET);
        treeCastUbTensor = resource.ubBuf.template GetBufferByByte<half>(CAUSAL_KEEP_UB_OFFSET + 3072U);
        treeBitsUbTensor =
            resource.ubBuf.template GetBufferByByte<uint8_t>(CAUSAL_KEEP_UB_OFFSET + TREE_BITS_UB_OFFSET);
        treeSelectUbTensor = resource.ubBuf.template GetBufferByByte<float>(SELECT_SCALAR_UB_OFFSET);
        AscendC::Duplicate(treeSelectUbTensor, -3.0e38f, FLOAT_BLOCK_SIZE);
        InitTreeMaskEvents();
    }

    // Issue one staging DataCopy into the next ring slot (a chunk is up to
    // rowsPerChunk consecutive token rows, clamped at the head-block wrap),
    // unless every row was already issued. The slot's own event ID carries
    // the handshake: spends the V_MTE2 free-slot token before the
    // overwriting copy, returns an MTE2_V filled-slot token after it.
    __aicore__ inline void TreeMaskStageChunk(AscendC::GlobalTensor<uint8_t>& gMask, uint32_t& rIssue,
                                              uint32_t& tokenIssue, uint32_t& ringIssue, uint32_t rowNumCurLoop,
                                              uint32_t rowsPerChunk, uint32_t qSBlockSize, uint64_t maskTokenBase,
                                              uint32_t maskColBase, uint64_t maskRowStride, uint32_t copyBytes,
                                              uint32_t copyBlocks)
    {
        if (rIssue >= rowNumCurLoop) {
            return;
        }
        // Consecutive S-tile rows are consecutive tokens until the head block
        // wraps; a run shares one 2D block copy. Offsets are plain bytes
        // (1 raw mask byte per S column, 32B-aligned row stride and tile
        // origin).
        const uint32_t chunkRows =
            AscendC::Std::min(AscendC::Std::min(rowsPerChunk, rowNumCurLoop - rIssue), qSBlockSize - tokenIssue);
        const uint64_t srcOffset = (maskTokenBase + tokenIssue) * maskRowStride + maskColBase;
        const uint32_t eventId = TREE_STAGE_RING_EVENT[ringIssue];
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventId);
        AscendC::DataCopy(treeMaskUbTensor8[TREE_STAGE_RING_HALVES[ringIssue] * 2U], gMask[srcOffset],
                          AscendC::DataCopyParams(static_cast<uint16_t>(chunkRows), static_cast<uint16_t>(copyBlocks),
                                                  static_cast<uint16_t>((maskRowStride - copyBytes) / 32U), 0));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventId);
        rIssue += chunkRows;
        tokenIssue += chunkRows;
        if (tokenIssue >= qSBlockSize) {
            tokenIssue = 0;
        }
        ringIssue = (ringIssue + 1U) % TREE_STAGE_RING_DEPTH;
    }

    __aicore__ inline void ApplyTreeMask(AscendC::GlobalTensor<uint8_t>& gMask, uint32_t sUbOffset,
                                         uint32_t rowNumCurLoop, uint32_t columnNum, uint32_t columnNumRound,
                                         uint32_t rowOffset, uint32_t qSBlockSize, uint64_t maskTokenBase,
                                         uint32_t maskColBase, uint64_t maskRowStride)
    {
        // Geometry is in bytes of the B3 raw int8 mask row (1B per S column;
        // the host uploads the user's 1=blocked mask directly with a
        // 32B-aligned row stride, no at::eq). Each 1 KiB ring slot covers TWO
        // full 512-lane rows
        // (512 B each), clamped only to the bytes this mask row still
        // provides (both are 32B multiples because the row stride and the KV
        // stack origin are 32B aligned). Truncating wide tiles would fabricate
        // predicate bits for the unstaged tail lanes out of stale scratch
        // bytes. Lanes past columnNum only ever land in numerically excluded
        // S padding lanes; the host pad bytes are 1 = blocked, giving those
        // lanes -3.0e38f exactly as the old 0-pad did.
        const uint32_t availBytes = static_cast<uint32_t>(maskRowStride) - maskColBase;
        const uint32_t copyBytes = AscendC::Std::min(RoundUp(columnNumRound, 32U), availBytes);
        const uint32_t copyBlocks = copyBytes / 32U;
        // Ring segments: at most 2 staged rows per 1 KiB slot, and the two
        // 64B predicate slots plus the single shared 1 KiB fp16 cast buffer
        // all assume a chunk of at most 2 rows. Narrow tiles would allow more
        // rows per slot, but clamping to 2 keeps the consume batch bounded
        // (narrow tiles are negligible shapes).
        const uint32_t rowsPerChunk = AscendC::Std::min(AscendC::Std::max(1U, 1024U / copyBytes), 2U);
        // One vector compare covers 256B (128 fp16 lanes) per repeat; a whole
        // row is CeilDiv(columnNumRound, 128) repeats of one Compares call
        // with DEFAULT repeat strides, and the Select reads the packed bits
        // with default strides too -- CANN's own SelectWithBytesMask pairs
        // exactly these two intrinsics this way (adv_api/select/selectwithbytesmask),
        // and the SWA keep rows prove the vsel sel stream is LSB-first
        // contiguous, 16B per 128 lanes. Predicate slots use the SWA 64B row
        // stride, which covers the 4 repeats of the widest 512-lane tile.
        constexpr uint32_t TREE_BITS_SLOT_STRIDE = 64U;
        const uint32_t compareRepeats = (columnNumRound + 127U) / 128U;
        uint32_t rIssue = 0;
        uint32_t rConsume = 0;
        uint32_t tokenIssue = rowOffset % qSBlockSize;
        uint32_t tokenConsume = tokenIssue;
        uint32_t ringIssue = 0;
        uint32_t ringConsume = 0;
        AscendC::SetCmpMask(treeSelectUbTensor);
        AscendC::PipeBarrier<PIPE_V>();
        // Fill the ring: chunk j stages into slot j%DEPTH, so up to DEPTH-1
        // later chunk copies stay in flight while the vector core converts
        // and applies chunk j. The per-chunk MTE2 round trip hides behind the
        // convert/apply vector work of the preceding chunks instead of
        // stalling the core between DataCopy and Compares.
        TreeMaskStageChunk(gMask, rIssue, tokenIssue, ringIssue, rowNumCurLoop, rowsPerChunk, qSBlockSize,
                           maskTokenBase, maskColBase, maskRowStride, copyBytes, copyBlocks);
        TreeMaskStageChunk(gMask, rIssue, tokenIssue, ringIssue, rowNumCurLoop, rowsPerChunk, qSBlockSize,
                           maskTokenBase, maskColBase, maskRowStride, copyBytes, copyBlocks);
        TreeMaskStageChunk(gMask, rIssue, tokenIssue, ringIssue, rowNumCurLoop, rowsPerChunk, qSBlockSize,
                           maskTokenBase, maskColBase, maskRowStride, copyBytes, copyBlocks);
        while (rConsume < rowNumCurLoop) {
            const uint32_t chunkRows = AscendC::Std::min(AscendC::Std::min(rowsPerChunk, rowNumCurLoop - rConsume),
                                                         qSBlockSize - tokenConsume);
            // Staged row(s) landed: this slot's own MTE2_V token (its last
            // copy's token was consumed at this slot's previous visit, so at
            // most one is ever outstanding per ID).
            const uint32_t eventId = TREE_STAGE_RING_EVENT[ringConsume];
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventId);
            const auto staging = treeMaskUbTensor8[TREE_STAGE_RING_HALVES[ringConsume] * 2U];

            // vsel reads the sel operand as LSB-first packed BITS (one per S
            // column), not one byte per lane. B3 stages the user's RAW int8
            // mask (0 = visible, 1 = blocked) and converts each row to fp16 in
            // the shared 1 KiB cast buffer with ONE UB-local Cast (the armed
            // counter mask / explicit count caps the work at columnNumRound
            // lanes), then builds the packed predicate row with ONE
            // multi-repeat scalar compare under the counter mask (half EQ
            // 0.0: bit=1 where the raw byte was 0 = visible; dav_2201 has no
            // native int8/uint8 scalar compare -- CheckVcmpvsDtype restricts
            // Compares to half/float (+int32 EQ) -- so the half cast stays,
            // and this remains exactly the Cast+CompareScalar+Select triple
            // CANN's own SelectWithBytesMask lowers to). The cast buffer is
            // rewritten per row: the row's Compares reads complete before the
            // next Cast issues (same V pipe, program order). Bits past
            // columnNumRound are never read by the Select below.
            AscendC::SetMaskCount();
            AscendC::SetVectorMask<half, AscendC::MaskMode::COUNTER>(columnNumRound);
            for (uint32_t i = 0; i < chunkRows; ++i) {
                AscendC::Cast<half, uint8_t>(treeCastUbTensor, staging[i * copyBytes], AscendC::RoundMode::CAST_NONE,
                                             columnNumRound);
                AscendC::Compares<half, uint8_t, false>(treeBitsUbTensor[i * TREE_BITS_SLOT_STRIDE], treeCastUbTensor,
                                                        static_cast<half>(0), AscendC::CMPMODE::EQ,
                                                        AscendC::MASK_PLACEHOLDER, static_cast<uint8_t>(compareRepeats),
                                                        AscendC::UnaryRepeatParams{});
            }
            AscendC::PipeBarrier<PIPE_V>();

            // Predicate rows are 64B slots like the SWA keep rows, not a flat
            // rows*W bitstream. Count mode handles W's partial repeat without
            // touching the next row. The low-level overload emits vsel without
            // scalar setup or mask resets.
            AscendC::SetMaskCount();
            AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(columnNumRound);
            for (uint32_t i = 0; i < chunkRows; ++i) {
                const uint32_t offset = sUbOffset + rConsume * columnNumRound + i * columnNumRound;
                AscendC::Select(lsUbTensor[offset], treeBitsUbTensor[i * TREE_BITS_SLOT_STRIDE], lsUbTensor[offset],
                                static_cast<uint8_t>(1), AscendC::BinaryRepeatParams{});
            }
            // Release the ring slot back to MTE2 (its own V_MTE2 token) and
            // immediately refill it with the next chunk while the remaining
            // slots keep the pipeline full. Program order already guarantees
            // this chunk's Compares reads of the slot finished; the token is
            // spent inside TreeMaskStageChunk before the overwriting
            // DataCopy.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventId);
            AscendC::PipeBarrier<PIPE_V>();
            rConsume += chunkRows;
            tokenConsume += chunkRows;
            if (tokenConsume >= qSBlockSize) {
                tokenConsume = 0;
            }
            ringConsume = (ringConsume + 1U) % TREE_STAGE_RING_DEPTH;
            TreeMaskStageChunk(gMask, rIssue, tokenIssue, ringIssue, rowNumCurLoop, rowsPerChunk, qSBlockSize,
                               maskTokenBase, maskColBase, maskRowStride, copyBytes, copyBlocks);
        }
        // Mask-mode restore is loop-invariant: hoisted out of the chunk loop
        // (each chunk re-arms its own counter mask, so norm mode is only
        // needed once, before SubCoreCompute runs).
        AscendC::SetMaskNorm();
        AscendC::ResetMask();
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void SetVecMask(int32_t len)
    {
        const uint64_t temp = static_cast<uint64_t>(len) % static_cast<uint64_t>(FLOAT_VECTOR_SIZE);
        const uint64_t mask = (uint64_t{1} << temp) - uint64_t{1};

        if (len == VECTOR_SIZE || len == 0) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        } else if (len >= FLOAT_VECTOR_SIZE) {
            AscendC::SetVectorMask<int8_t>(mask, (uint64_t)-1);
        } else {
            AscendC::SetVectorMask<int8_t>(0x0, mask);
        }
    }

    __aicore__ inline void SetBlockReduceMask(int32_t len)
    {
        if (len > 8 || len < 1) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            return;
        }
        uint64_t subMask = ((uint64_t)1 << len) - 1;
        uint64_t maskValue = (subMask << 48) + (subMask << 32) + (subMask << 16) + subMask + (subMask << 56) +
                             (subMask << 40) + (subMask << 24) + (subMask << 8);
        AscendC::SetVectorMask<int8_t>(maskValue, maskValue);
    }

    __aicore__ inline void Rowsum(const AscendC::LocalTensor<float>& srcUb, const AscendC::LocalTensor<float>& outUb,
                                  const AscendC::LocalTensor<float>& partial, uint32_t numRowsRound, uint32_t numElems,
                                  uint32_t numElemsAligned)
    {
        const uint32_t partialRowBlocks = CeilDiv(numElems, FLOAT_VECTOR_SIZE);
        const auto reduced = partial[DIRECT_REDUCED_OFFSET];
        for (uint32_t v = 0; v < numElems; v += FLOAT_VECTOR_SIZE) {
            const uint32_t valid = AscendC::Std::min(numElems - v, FLOAT_VECTOR_SIZE);
            const uint64_t mask = valid == FLOAT_VECTOR_SIZE ? UINT64_MAX : ((1ULL << valid) - 1ULL);
            AscendC::SetVectorMask<int8_t>(0, mask);
            AscendC::BlockReduceSum<float, false>(partial[v / FLOAT_BLOCK_SIZE], srcUb[v], numRowsRound, 0,
                                                  partialRowBlocks, 1, numElemsAligned / FLOAT_BLOCK_SIZE);
        }
        AscendC::PipeBarrier<PIPE_V>();
        // Exclude unwritten tail slots instead of initializing shared scratch.
        const uint32_t validSlots = (partialRowBlocks - 1) * FLOAT_BLOCK_SIZE +
                                    CeilDiv(numElems - (partialRowBlocks - 1) * FLOAT_VECTOR_SIZE, FLOAT_BLOCK_SIZE);
        SetVecMask(validSlots);
        AscendC::BlockReduceSum<float, false>(reduced, partial, numRowsRound, 0, 1, 1, partialRowBlocks);
        AscendC::PipeBarrier<PIPE_V>();
        SetBlockReduceMask(partialRowBlocks);
        AscendC::BlockReduceSum<float, false>(outUb, reduced, numRowsRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
    }

    __aicore__ inline void Rowsum512(const AscendC::LocalTensor<float>& srcUb, const AscendC::LocalTensor<float>& outUb,
                                     const AscendC::LocalTensor<float>& scratch, uint32_t numRowsRound,
                                     uint32_t numElemsAligned)
    {
        const auto reduced = scratch[UB_UINT8_VECTOR_SIZE];
        AscendC::BlockReduceSum<float, false>(scratch, srcUb, numRowsRound * numElemsAligned / FLOAT_VECTOR_SIZE, 0, 1,
                                              1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum<float, false>(
            reduced, scratch, numRowsRound * numElemsAligned / FLOAT_BLOCK_SIZE / FLOAT_VECTOR_SIZE, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum<float, false>(
            outUb, reduced, numRowsRound * numElemsAligned / FLOAT_VECTOR_SIZE / FLOAT_VECTOR_SIZE, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Rowmax(const AscendC::LocalTensor<float>& srcUb, const AscendC::LocalTensor<float>& outUb,
                                  const AscendC::LocalTensor<float>& partial, uint32_t numRowsRound, uint32_t numElems,
                                  uint32_t numElemsAligned)
    {
        const uint32_t partialRowBlocks = CeilDiv(numElems, FLOAT_VECTOR_SIZE);
        const auto reduced = partial[DIRECT_REDUCED_OFFSET];
        for (uint32_t v = 0; v < numElems; v += FLOAT_VECTOR_SIZE) {
            const uint32_t valid = AscendC::Std::min(numElems - v, FLOAT_VECTOR_SIZE);
            const uint64_t mask = valid == FLOAT_VECTOR_SIZE ? UINT64_MAX : ((1ULL << valid) - 1ULL);
            AscendC::SetVectorMask<int8_t>(0, mask);
            AscendC::BlockReduceMax<float, false>(partial[v / FLOAT_BLOCK_SIZE], srcUb[v], numRowsRound, 0,
                                                  partialRowBlocks, 1, numElemsAligned / FLOAT_BLOCK_SIZE);
        }
        AscendC::PipeBarrier<PIPE_V>();
        // Exclude unwritten tail slots instead of initializing shared scratch.
        const uint32_t validSlots = (partialRowBlocks - 1) * FLOAT_BLOCK_SIZE +
                                    CeilDiv(numElems - (partialRowBlocks - 1) * FLOAT_VECTOR_SIZE, FLOAT_BLOCK_SIZE);
        SetVecMask(validSlots);
        AscendC::BlockReduceMax<float, false>(reduced, partial, numRowsRound, 0, 1, 1, partialRowBlocks);
        AscendC::PipeBarrier<PIPE_V>();
        SetBlockReduceMask(partialRowBlocks);
        AscendC::BlockReduceMax<float, false>(outUb, reduced, numRowsRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
    }

    __aicore__ inline void Rowmax512(const AscendC::LocalTensor<float>& srcUb, const AscendC::LocalTensor<float>& outUb,
                                     const AscendC::LocalTensor<float>& scratch, uint32_t numRowsRound,
                                     uint32_t numElemsAligned)
    {
        const auto reduced = scratch[UB_UINT8_VECTOR_SIZE];
        AscendC::BlockReduceMax<float, false>(scratch, srcUb, numRowsRound * numElemsAligned / FLOAT_VECTOR_SIZE, 0, 1,
                                              1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceMax<float, false>(
            reduced, scratch, numRowsRound * numElemsAligned / FLOAT_BLOCK_SIZE / FLOAT_VECTOR_SIZE, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceMax<float, false>(
            outUb, reduced, numRowsRound * numElemsAligned / FLOAT_VECTOR_SIZE / FLOAT_VECTOR_SIZE, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopySGmToUb(AscendC::GlobalTensor<ElementInput> gInput, uint32_t sUbOffset,
                                       uint32_t rowNumCurLoop, uint32_t columnNumRound, uint32_t columnNumPad)
    {
        AscendC::DataCopy(lsUbTensor[sUbOffset], gInput,
                          AscendC::DataCopyParams(rowNumCurLoop, columnNumRound / FLOAT_BLOCK_SIZE,
                                                  (columnNumPad - columnNumRound) / FLOAT_BLOCK_SIZE, 0));
    }

    __aicore__ inline void ScaleS(uint32_t sUbOffset, uint32_t rowNumCurLoop, uint32_t columnNumRound)
    {
        auto sTile = lsUbTensor[sUbOffset];
        AscendC::Muls<float, false>(sTile, sTile, scaleValue, (uint64_t)0,
                                    CeilDiv(rowNumCurLoop * columnNumRound, FLOAT_VECTOR_SIZE),
                                    AscendC::UnaryRepeatParams(1, 1, 8, 8));

        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ApplySoftcap(uint32_t sUbOffset, uint32_t rowNumCurLoop, uint32_t columnNumRound)
    {
        uint32_t repeatTimes = CeilDiv(rowNumCurLoop * columnNumRound, FLOAT_VECTOR_SIZE);
        AscendC::UnaryRepeatParams repeatParams(1, 1, 8, 8);
        AscendC::BinaryRepeatParams binaryParams(1, 1, 1, 8, 8, 8);
        auto sTile = lsUbTensor[sUbOffset];
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        AscendC::Mins<float, false>(sTile, sTile, 17.6f, (uint64_t)0, repeatTimes, repeatParams);
        AscendC::Exp<float, false>(sTile, sTile, (uint64_t)0, repeatTimes, repeatParams);
        AscendC::Adds<float, false>(softcapUbTensor, sTile, -1.0f, (uint64_t)0, repeatTimes, repeatParams);
        AscendC::Adds<float, false>(sTile, sTile, 1.0f, (uint64_t)0, repeatTimes, repeatParams);
        AscendC::Div<float, false>(sTile, softcapUbTensor, sTile, (uint64_t)0, repeatTimes, binaryParams);
        AscendC::Muls<float, false>(sTile, sTile, softcapValue, (uint64_t)0, repeatTimes, repeatParams);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
    }

    __aicore__ inline void CalcLocalRowMax(uint32_t sUbOffset, uint32_t rowNumCurLoopRound, uint32_t columnNum,
                                           uint32_t columnNumRound, uint32_t rowOffset)
    {
        if (columnNum == 512U) {
            Rowmax512(lsUbTensor[sUbOffset], lmUbTensor[rowOffset], tvUbTensor, rowNumCurLoopRound, columnNumRound);
        } else {
            Rowmax(lsUbTensor[sUbOffset], lmUbTensor[rowOffset], tvUbTensor, rowNumCurLoopRound, columnNum,
                   columnNumRound);
        }
    }

    __aicore__ inline void UpdateGlobalRowMax(uint32_t rowNumCurLoop, uint32_t rowNumCurLoopRound, uint32_t columnNum,
                                              uint32_t columnNumRound, uint32_t dmUbOffsetCurCycle,
                                              uint32_t stateRowOffset, uint32_t rowOffset, uint32_t isFirstStackTile)
    {
        if (isFirstStackTile) {
            AscendC::DataCopy(hmUbTensor[rowOffset], lmUbTensor[rowOffset],
                              AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::DataCopy(gmUbTensor[stateRowOffset], lmUbTensor[rowOffset],
                              AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::PipeBarrier<PIPE_V>();
            return;
        } else {
            SetVecMask(rowNumCurLoop);
            // *** hm = vmax(lm, gm)
            AscendC::Max<float, false>(hmUbTensor[rowOffset], lmUbTensor[rowOffset], gmUbTensor[stateRowOffset],
                                       (uint64_t)0, 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            // *** dm = gm - hm
            AscendC::Sub<float, false>(dmUbTensor[dmUbOffsetCurCycle], gmUbTensor[stateRowOffset],
                                       hmUbTensor[rowOffset], (uint64_t)0, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            // *** dm = exp(dm)
            AscendC::Exp<float, false>(dmUbTensor[dmUbOffsetCurCycle], dmUbTensor[dmUbOffsetCurCycle], (uint64_t)0, 1,
                                       AscendC::UnaryRepeatParams(1, 1, 8, 8));
        }
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        AscendC::PipeBarrier<PIPE_V>();
        // *** gm = hm
        AscendC::DataCopy(gmUbTensor[stateRowOffset], hmUbTensor[rowOffset],
                          AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CalcExp(uint32_t sUbOffset, uint32_t rowNumCurLoop, uint32_t rowNumCurLoopRound,
                                   uint32_t columnNum, uint32_t columnNumRound, uint32_t rowOffset)
    {
        // *** hm_block = expand_to_block(hm), 存放于 tv
        AscendC::Brcb(tvUbTensor.template ReinterpretCast<uint32_t>(),
                      hmUbTensor[rowOffset].template ReinterpretCast<uint32_t>(), rowNumCurLoopRound / FLOAT_BLOCK_SIZE,
                      AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        auto sTile = lsUbTensor[sUbOffset];
        // *** ls = ls - hm_block
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        for (uint32_t subIdx = 0; subIdx < columnNum / FLOAT_VECTOR_SIZE; ++subIdx) {
            AscendC::Sub<float, false>(sTile[subIdx * FLOAT_VECTOR_SIZE], sTile[subIdx * FLOAT_VECTOR_SIZE], tvUbTensor,
                                       (uint64_t)0, rowNumCurLoop,
                                       AscendC::BinaryRepeatParams(1, 1, 0, columnNumRound / FLOAT_BLOCK_SIZE,
                                                                   columnNumRound / FLOAT_BLOCK_SIZE, 1));
        }
        if (columnNum % FLOAT_VECTOR_SIZE > 0) {
            SetVecMask(columnNum % FLOAT_VECTOR_SIZE);
            AscendC::Sub<float, false>(sTile[columnNum / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE],
                                       sTile[columnNum / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], tvUbTensor,
                                       (uint64_t)0, rowNumCurLoop,
                                       AscendC::BinaryRepeatParams(1, 1, 0, columnNumRound / FLOAT_BLOCK_SIZE,
                                                                   columnNumRound / FLOAT_BLOCK_SIZE, 1));
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        }
        AscendC::PipeBarrier<PIPE_V>();
        // *** ls = exp(ls)
        AscendC::Exp<float, false>(sTile, sTile, (uint64_t)0,
                                   CeilDiv(rowNumCurLoop * columnNumRound, FLOAT_VECTOR_SIZE),
                                   AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CalcLocalRowSum(uint32_t sUbOffset, uint32_t rowNumCurLoopRound, uint32_t columnNum,
                                           uint32_t columnNumRound, uint32_t rowOffset)
    {
        if (columnNum == 512U) {
            Rowsum512(lsUbTensor[sUbOffset], llUbTensor[rowOffset], tvUbTensor, rowNumCurLoopRound, columnNumRound);
        } else {
            Rowsum(lsUbTensor[sUbOffset], llUbTensor[rowOffset], tvUbTensor, rowNumCurLoopRound, columnNum,
                   columnNumRound);
        }
    }

    __aicore__ inline void UpdateGlobalRowSum(uint32_t sUbOffset, uint32_t rowNumCurLoop, uint32_t rowNumCurLoopRound,
                                              uint32_t dmUbOffsetCurCycle, uint32_t stateRowOffset, uint32_t rowOffset,
                                              uint32_t isFirstStackTile)
    {
        if (isFirstStackTile) {
            // *** gl = ll
            AscendC::DataCopy(glUbTensor[stateRowOffset], llUbTensor[rowOffset],
                              AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            SetVecMask(rowNumCurLoop);
            auto glTile = glUbTensor[stateRowOffset];
            auto dmTile = dmUbTensor[dmUbOffsetCurCycle];
            auto llTile = llUbTensor[rowOffset];
            // *** gl = dm * gl
            AscendC::Mul<float, false>(glTile, dmTile, glTile, (uint64_t)0, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            // *** gl = ll + gl
            AscendC::Add<float, false>(glTile, glTile, llTile, (uint64_t)0, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        }
    }

    __aicore__ inline void DownCastP(uint32_t sUbOffset, uint32_t rowNumCurLoop, uint32_t columnNumRound)
    {
        // *** lp = castfp32to16(ls)
        if (std::is_same<ElementOutput, bfloat16_t>::value) {
            AscendC::Cast<ElementOutput, float, false>(
                lpUbTensor[sUbOffset], lsUbTensor[sUbOffset], AscendC::RoundMode::CAST_RINT, (uint64_t)0,
                CeilDiv(rowNumCurLoop * columnNumRound, FLOAT_VECTOR_SIZE), AscendC::UnaryRepeatParams(1, 1, 4, 8));
        } else {
            AscendC::Cast<ElementOutput, float, false>(
                lpUbTensor[sUbOffset], lsUbTensor[sUbOffset], AscendC::RoundMode::CAST_NONE, (uint64_t)0,
                CeilDiv(rowNumCurLoop * columnNumRound, FLOAT_VECTOR_SIZE), AscendC::UnaryRepeatParams(1, 1, 4, 8));
        }
    }

    __aicore__ inline void CopyPUbToGm(AscendC::GlobalTensor<ElementOutput> gOutput, uint32_t sUbOffset,
                                       uint32_t rowNumCurLoop, uint32_t columnNumRound, uint32_t columnNumPad)
    {
        AscendC::DataCopy(gOutput, lpUbTensor[sUbOffset],
                          AscendC::DataCopyParams(rowNumCurLoop, columnNumRound / BLOCK_SIZE, 0,
                                                  (columnNumPad - columnNumRound) / BLOCK_SIZE));
    }

    enum class BufferSyncMode : uint32_t {
        NoMask = 0,
        Masked = 1,
    };

    __aicore__ inline void SubCoreCompute(AscendC::GlobalTensor<ElementOutput> gOutput,
                                          const LayoutOutput& layoutOutput, uint32_t rowOffset,
                                          uint32_t isFirstStackTile, uint32_t isLastNoMaskStackTile,
                                          uint32_t isFirstRowLoop, uint32_t isLastRowLoop, uint32_t columnNumRound,
                                          uint32_t pingpongFlag, uint32_t curStackTileMod, uint32_t taskStateSlot,
                                          bool isSplitKV, BufferSyncMode syncMode,
                                          bool startsWithMaskThenNomaskFlag = false)
    {
        uint32_t rowNumCurLoop = layoutOutput.shape(0);
        uint32_t rowNumCurLoopRound = RoundUp(rowNumCurLoop, FLOAT_BLOCK_SIZE);
        uint32_t columnNum = layoutOutput.shape(1);
        uint32_t columnNumPad = layoutOutput.stride(0);
        uint32_t sUbOffset = pingpongFlag * MAX_UB_S_ELEM_NUM;
        uint32_t dmUbOffsetCurCycle = curStackTileMod * MAX_ROW_NUM_SUB_CORE + rowOffset;
        uint32_t stateRowOffset = taskStateSlot * 64 + rowOffset;

        if (syncMode == BufferSyncMode::NoMask) {
            if (isLastNoMaskStackTile && isLastRowLoop) {
                if (!startsWithMaskThenNomaskFlag) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
            }
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
        }

        CalcLocalRowMax(sUbOffset, rowNumCurLoopRound, columnNum, columnNumRound, rowOffset);
        UpdateGlobalRowMax(rowNumCurLoop, rowNumCurLoopRound, columnNum, columnNumRound, dmUbOffsetCurCycle,
                           stateRowOffset, rowOffset, isFirstStackTile);

        CalcExp(sUbOffset, rowNumCurLoop, rowNumCurLoopRound, columnNum, columnNumRound, rowOffset);
        if (syncMode == BufferSyncMode::NoMask) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(pingpongFlag);
        }

        DownCastP(sUbOffset, rowNumCurLoop, columnNumRound);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(pingpongFlag);

        CalcLocalRowSum(sUbOffset, rowNumCurLoopRound, columnNum, columnNumRound, rowOffset);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(pingpongFlag);

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(pingpongFlag);
        CopyPUbToGm(gOutput, sUbOffset, rowNumCurLoop, columnNumRound, columnNumPad);

        if (syncMode == BufferSyncMode::Masked) {
            // Mask conversion aliases both P buffers; release both after the P store.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(pingpongFlag);
        }
        UpdateGlobalRowSum(sUbOffset, rowNumCurLoop, rowNumCurLoopRound, dmUbOffsetCurCycle, stateRowOffset, rowOffset,
                           isFirstStackTile);
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementOutput> gOutput,
                                      AscendC::GlobalTensor<ElementInput> gInput, const LayoutOutput& layoutOutput,
                                      const LayoutInput& layoutInput, GemmCoord actualBlockShape,
                                      const TaskPlan& taskPlan, uint32_t isFirstStackTile,
                                      uint32_t isLastNoMaskStackTile, uint32_t qSBlockSize, uint32_t qNBlockSize,
                                      uint32_t curStackTileMod, uint32_t taskStateSlot, Arch::CrossCoreFlag qkReady,
                                      uint32_t& softmaxPingPongFlag, bool isSplitKV = false,
                                      bool startsWithMaskTile = false, bool startsWithMaskThenNomaskFlag = false)
    {
        uint32_t rowNum = actualBlockShape.m();
        uint32_t columnNum = actualBlockShape.n();
        uint32_t columnNumRound = RoundUp(columnNum, BLOCK_SIZE);
        uint32_t columnNumPad = layoutInput.stride(0);

        const uint32_t subBlockIdx = taskPlan.subBlockIdx;
        const uint32_t rowActualThisSubBlock = taskPlan.rowActualThisSubBlock;
        const uint32_t rowOffsetThisSubBlock = taskPlan.rowOffsetThisSubBlock;
        uint32_t maxRowNumPerLoop = MAX_UB_S_ELEM_NUM / columnNumRound;
        uint32_t rowNumTile = RoundDown(maxRowNumPerLoop, FLOAT_BLOCK_SIZE);
        rowNumTile = AscendC::Std::min(rowNumTile, FLOAT_VECTOR_SIZE);
        uint32_t rowLoopNum = CeilDiv(rowActualThisSubBlock, rowNumTile);
        uint32_t preLoad = 1;

        // The idle vector core must still consume this stack's QK-ready flag.
        if (rowActualThisSubBlock == 0) {
            Arch::CrossCoreWaitFlag(qkReady);
            return;
        }

        for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowLoopNum + preLoad; rowLoopIdx++) {
            if (rowLoopIdx < rowLoopNum) {
                uint32_t pingpongFlag = softmaxPingPongFlag % 2;
                uint32_t rowOffsetCurLoop = rowLoopIdx * rowNumTile;
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                uint32_t rowNumCurLoop =
                    (rowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;

                int64_t offsetInput = layoutInput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gInputCurLoop = gInput[offsetInput];

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pingpongFlag);
                if (startsWithMaskTile && rowLoopIdx == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
                }
                // Delay QK-ready until the first S load to overlap scalar setup.
                if (rowLoopIdx == 0) {
                    Arch::CrossCoreWaitFlag(qkReady);
                }
                CopySGmToUb(gInputCurLoop, (pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound,
                            columnNumPad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
            }
            if (rowLoopIdx >= preLoad) {
                uint32_t delayedRowLoopIdx = rowLoopIdx - preLoad;
                uint32_t pingpongFlag = (softmaxPingPongFlag - 1) % 2;
                uint32_t rowOffsetCurLoop = delayedRowLoopIdx * rowNumTile;
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                uint32_t rowNumCurLoop =
                    (delayedRowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;

                int64_t offsetOutput = layoutOutput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gOutputCurLoop = gOutput[offsetOutput];
                auto layoutOutputCurLoop = layoutOutput.GetTileLayout(MatrixCoord(rowNumCurLoop, columnNum));
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
                ScaleS((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                if constexpr (HAS_SOFTCAP_) {
                    ApplySoftcap((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                }
                SubCoreCompute(gOutputCurLoop, layoutOutputCurLoop, rowOffsetCurLoop, isFirstStackTile,
                               isLastNoMaskStackTile, (delayedRowLoopIdx == 0), (delayedRowLoopIdx == rowLoopNum - 1),
                               columnNumRound, pingpongFlag, curStackTileMod, taskStateSlot, isSplitKV,
                               BufferSyncMode::NoMask, startsWithMaskThenNomaskFlag);
            }
            if (rowLoopIdx < rowLoopNum) {
                softmaxPingPongFlag++;
            }
        }
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementOutput> gOutput,
                                      AscendC::GlobalTensor<ElementInput> gInput, const LayoutOutput& layoutOutput,
                                      const LayoutInput& layoutInput, GemmCoord actualBlockShape,
                                      const TaskPlan& taskPlan, uint32_t isFirstStackTile, uint32_t qSBlockSize,
                                      uint32_t curStackTileMod, uint32_t taskStateSlot, Arch::CrossCoreFlag qkReady,
                                      uint32_t& softmaxPingPongFlag, int64_t diagS0, bool isSplitKV = false)
    {
        uint32_t rowNum = actualBlockShape.m();
        uint32_t columnNum = actualBlockShape.n();
        uint32_t columnNumRound = RoundUp(columnNum, BLOCK_SIZE);
        uint32_t columnNumPad = layoutInput.stride(0);
        const uint32_t subBlockIdx = taskPlan.subBlockIdx;
        const uint32_t rowActualThisSubBlock = taskPlan.rowActualThisSubBlock;
        const uint32_t rowOffsetThisSubBlock = taskPlan.rowOffsetThisSubBlock;

        uint32_t maxRowNumPerLoop = MAX_UB_S_ELEM_NUM / columnNumRound;
        uint32_t rowNumTile = RoundDown(maxRowNumPerLoop, FLOAT_BLOCK_SIZE);
        rowNumTile = AscendC::Std::min(rowNumTile, FLOAT_VECTOR_SIZE);
        uint32_t rowLoopNum = CeilDiv(rowActualThisSubBlock, rowNumTile);
        uint32_t preLoad = 1;

        if (rowActualThisSubBlock == 0) {
            Arch::CrossCoreWaitFlag(qkReady);
            return;
        }
        for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowLoopNum + preLoad; rowLoopIdx++) {
            if (rowLoopIdx < rowLoopNum) {
                uint32_t pingpongFlag = softmaxPingPongFlag % 2;
                uint32_t rowOffsetCurLoop = rowLoopIdx * rowNumTile;
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                uint32_t rowNumCurLoop =
                    (rowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;
                if (rowLoopIdx == 0) {
                    Arch::CrossCoreWaitFlag(qkReady);
                }
                int64_t offsetInput = layoutInput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gInputCurLoop = gInput[offsetInput];
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pingpongFlag);
                CopySGmToUb(gInputCurLoop, (pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound,
                            columnNumPad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
            }
            if (rowLoopIdx >= preLoad) {
                uint32_t delayedRowLoopIdx = rowLoopIdx - preLoad;
                uint32_t pingpongFlag = (softmaxPingPongFlag - 1) % 2;
                uint32_t rowOffsetCurLoop = delayedRowLoopIdx * rowNumTile;
                uint32_t rowNumCurLoop =
                    (delayedRowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
                ScaleS((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                if constexpr (HAS_SOFTCAP_) {
                    ApplySoftcap((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                }
                ApplyArithMask(pingpongFlag * MAX_UB_S_ELEM_NUM, rowNumCurLoop, columnNum, columnNumRound, diagS0,
                               rowOffsetThisSubBlock + rowOffsetCurLoop, qSBlockSize);
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                int64_t offsetOutput = layoutOutput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gOutputCurLoop = gOutput[offsetOutput];
                auto layoutOutputCurLoop = layoutOutput.GetTileLayout(MatrixCoord(rowNumCurLoop, columnNum));
                SubCoreCompute(gOutputCurLoop, layoutOutputCurLoop, rowOffsetCurLoop, isFirstStackTile, 0,
                               (delayedRowLoopIdx == 0), (delayedRowLoopIdx == rowLoopNum - 1), columnNumRound,
                               pingpongFlag, curStackTileMod, taskStateSlot, isSplitKV,
                               // Arithmetic predicates do not alias P; both causal tile modes use ping-pong sync.
                               BufferSyncMode::NoMask);
            }
            if (rowLoopIdx < rowLoopNum) {
                softmaxPingPongFlag++;
            }
        }
    }

    // MASK_TREE: custom raw-int8 tree mask (1=blocked) applied between ScaleS/Softcap and
    // the row max/exp, exactly like the causal arithmetic-mask overload.
    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementOutput> gOutput,
                                      AscendC::GlobalTensor<ElementInput> gInput, const LayoutOutput& layoutOutput,
                                      const LayoutInput& layoutInput, GemmCoord actualBlockShape,
                                      const TaskPlan& taskPlan, uint32_t isFirstStackTile, uint32_t qSBlockSize,
                                      uint32_t curStackTileMod, uint32_t taskStateSlot, Arch::CrossCoreFlag qkReady,
                                      uint32_t& softmaxPingPongFlag, AscendC::GlobalTensor<uint8_t> gMask,
                                      uint64_t maskTokenBase, uint32_t maskColBase, uint64_t maskRowStride,
                                      bool isSplitKV)
    {
        uint32_t rowNum = actualBlockShape.m();
        uint32_t columnNum = actualBlockShape.n();
        uint32_t columnNumRound = RoundUp(columnNum, BLOCK_SIZE);
        uint32_t columnNumPad = layoutInput.stride(0);
        const uint32_t subBlockIdx = taskPlan.subBlockIdx;
        const uint32_t rowActualThisSubBlock = taskPlan.rowActualThisSubBlock;
        const uint32_t rowOffsetThisSubBlock = taskPlan.rowOffsetThisSubBlock;

        uint32_t maxRowNumPerLoop = MAX_UB_S_ELEM_NUM / columnNumRound;
        uint32_t rowNumTile = RoundDown(maxRowNumPerLoop, FLOAT_BLOCK_SIZE);
        rowNumTile = AscendC::Std::min(rowNumTile, FLOAT_VECTOR_SIZE);
        uint32_t rowLoopNum = CeilDiv(rowActualThisSubBlock, rowNumTile);
        uint32_t preLoad = 1;

        if (rowActualThisSubBlock == 0) {
            Arch::CrossCoreWaitFlag(qkReady);
            return;
        }
        for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowLoopNum + preLoad; rowLoopIdx++) {
            if (rowLoopIdx < rowLoopNum) {
                uint32_t pingpongFlag = softmaxPingPongFlag % 2;
                uint32_t rowOffsetCurLoop = rowLoopIdx * rowNumTile;
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                uint32_t rowNumCurLoop =
                    (rowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;
                if (rowLoopIdx == 0) {
                    Arch::CrossCoreWaitFlag(qkReady);
                }
                int64_t offsetInput = layoutInput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gInputCurLoop = gInput[offsetInput];
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pingpongFlag);
                CopySGmToUb(gInputCurLoop, (pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound,
                            columnNumPad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
            }
            if (rowLoopIdx >= preLoad) {
                uint32_t delayedRowLoopIdx = rowLoopIdx - preLoad;
                uint32_t pingpongFlag = (softmaxPingPongFlag - 1) % 2;
                uint32_t rowOffsetCurLoop = delayedRowLoopIdx * rowNumTile;
                uint32_t rowNumCurLoop =
                    (delayedRowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
                ScaleS((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                if constexpr (HAS_SOFTCAP_) {
                    ApplySoftcap((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                }
                ApplyTreeMask(gMask, pingpongFlag * MAX_UB_S_ELEM_NUM, rowNumCurLoop, columnNum, columnNumRound,
                              rowOffsetThisSubBlock + rowOffsetCurLoop, qSBlockSize, maskTokenBase, maskColBase,
                              maskRowStride);
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                int64_t offsetOutput = layoutOutput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gOutputCurLoop = gOutput[offsetOutput];
                auto layoutOutputCurLoop = layoutOutput.GetTileLayout(MatrixCoord(rowNumCurLoop, columnNum));
                SubCoreCompute(gOutputCurLoop, layoutOutputCurLoop, rowOffsetCurLoop, isFirstStackTile, 0,
                               (delayedRowLoopIdx == 0), (delayedRowLoopIdx == rowLoopNum - 1), columnNumRound,
                               pingpongFlag, curStackTileMod, taskStateSlot, isSplitKV,
                               // The tree overwrite happens in the S tile itself (no P aliasing),
                               // so both tree tile modes keep the ping-pong sync.
                               BufferSyncMode::NoMask);
            }
            if (rowLoopIdx < rowLoopNum) {
                softmaxPingPongFlag++;
            }
        }
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementOutput> gOutput,
                                      AscendC::GlobalTensor<ElementInput> gInput, const LayoutOutput& layoutOutput,
                                      const LayoutInput& layoutInput, GemmCoord actualBlockShape,
                                      const TaskPlan& taskPlan, uint32_t isFirstStackTile, uint32_t qSBlockSize,
                                      uint32_t curStackTileMod, uint32_t taskStateSlot, Arch::CrossCoreFlag qkReady,
                                      uint32_t& softmaxPingPongFlag, int64_t diagS0, bool isSplitKV, int64_t leftS0,
                                      bool applyLeft, bool applyRight)
    {
        uint32_t rowNum = actualBlockShape.m();
        uint32_t columnNum = actualBlockShape.n();
        uint32_t columnNumRound = RoundUp(columnNum, BLOCK_SIZE);
        uint32_t columnNumPad = layoutInput.stride(0);
        const uint32_t subBlockIdx = taskPlan.subBlockIdx;
        const uint32_t rowActualThisSubBlock = taskPlan.rowActualThisSubBlock;
        const uint32_t rowOffsetThisSubBlock = taskPlan.rowOffsetThisSubBlock;

        uint32_t maxRowNumPerLoop = MAX_UB_S_ELEM_NUM / columnNumRound;
        uint32_t rowNumTile = RoundDown(maxRowNumPerLoop, FLOAT_BLOCK_SIZE);
        rowNumTile = AscendC::Std::min(rowNumTile, FLOAT_VECTOR_SIZE);
        uint32_t rowLoopNum = CeilDiv(rowActualThisSubBlock, rowNumTile);
        uint32_t preLoad = 1;

        if (rowActualThisSubBlock == 0) {
            Arch::CrossCoreWaitFlag(qkReady);
            return;
        }
        for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowLoopNum + preLoad; rowLoopIdx++) {
            if (rowLoopIdx < rowLoopNum) {
                uint32_t pingpongFlag = softmaxPingPongFlag % 2;
                uint32_t rowOffsetCurLoop = rowLoopIdx * rowNumTile;
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                uint32_t rowNumCurLoop =
                    (rowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;
                if (rowLoopIdx == 0) {
                    Arch::CrossCoreWaitFlag(qkReady);
                }
                int64_t offsetInput = layoutInput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gInputCurLoop = gInput[offsetInput];
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pingpongFlag);
                CopySGmToUb(gInputCurLoop, (pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound,
                            columnNumPad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
            }
            if (rowLoopIdx >= preLoad) {
                uint32_t delayedRowLoopIdx = rowLoopIdx - preLoad;
                uint32_t pingpongFlag = (softmaxPingPongFlag - 1) % 2;
                uint32_t rowOffsetCurLoop = delayedRowLoopIdx * rowNumTile;
                uint32_t rowNumCurLoop =
                    (delayedRowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
                ScaleS((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                if constexpr (HAS_SOFTCAP_) {
                    ApplySoftcap((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                }
                ApplySwaArithMask(pingpongFlag * MAX_UB_S_ELEM_NUM, rowNumCurLoop, columnNum, columnNumRound, diagS0,
                                  rowOffsetThisSubBlock + rowOffsetCurLoop, qSBlockSize, leftS0, applyLeft, applyRight);
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                int64_t offsetOutput = layoutOutput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gOutputCurLoop = gOutput[offsetOutput];
                auto layoutOutputCurLoop = layoutOutput.GetTileLayout(MatrixCoord(rowNumCurLoop, columnNum));
                SubCoreCompute(gOutputCurLoop, layoutOutputCurLoop, rowOffsetCurLoop, isFirstStackTile, 0,
                               (delayedRowLoopIdx == 0), (delayedRowLoopIdx == rowLoopNum - 1), columnNumRound,
                               pingpongFlag, curStackTileMod, taskStateSlot, isSplitKV,
                               // Arithmetic predicates do not alias P; both SWA tile modes use ping-pong sync.
                               BufferSyncMode::NoMask);
            }
            if (rowLoopIdx < rowLoopNum) {
                softmaxPingPongFlag++;
            }
        }
    }

  private:
    float scaleValue;
    float softcapValue;

    AscendC::TEventID maskSToVEventId;
    AscendC::TEventID maskVToSEventId;
    AscendC::LocalTensor<uint8_t> keepUbTensor;
    AscendC::LocalTensor<float> selectScalarUbTensor;
    // MASK_TREE: int8 row staging (keep-scratch reuse) and the -3.0e38f select source.
    AscendC::LocalTensor<uint8_t> treeMaskUbTensor8;
    AscendC::LocalTensor<half> treeCastUbTensor;
    AscendC::LocalTensor<uint8_t> treeBitsUbTensor;
    AscendC::LocalTensor<float> treeSelectUbTensor;

    AscendC::LocalTensor<float> lsUbTensor;
    AscendC::LocalTensor<ElementOutput> lpUbTensor;
    AscendC::LocalTensor<float> lmUbTensor;
    AscendC::LocalTensor<float> hmUbTensor;
    AscendC::LocalTensor<float> gmUbTensor;
    AscendC::LocalTensor<float> dmUbTensor;
    AscendC::LocalTensor<float> llUbTensor;
    AscendC::LocalTensor<float> tvUbTensor;
    AscendC::LocalTensor<float> glUbTensor;
    AscendC::LocalTensor<float> softcapUbTensor;
};

} // namespace Catlass::Epilogue::Block

#endif
