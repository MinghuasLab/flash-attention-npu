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
#ifndef FA950_FWD_TILING_POLICY_H
#define FA950_FWD_TILING_POLICY_H
#include <algorithm>
#include "fused_task.h"
#include "fwd_resource_plan.h"
#include "tilingdata.h"

namespace fa950_plan {
// D512 L1 tiling fields, shared by Host tiling and AICPU metadata so the
// device-side address plan always matches. Q/K/V use one slot each, P keeps
// three; QK N is 128 (one KV tile) and K covers the full D.
inline void ApplyD512ResourceFields(FAInferTilingData& t)
{
    t.qkL1TileM = 128U;
    t.qkL1TileN = 128U;
    t.qkL1TileKLeft = 512U;
    t.qkL1TileKRight = 512U;
    t.pvL1TileM = 128U;
    t.pvL1TileN = 512U;
    t.pvL1TileKLeft = 128U;
    t.pvL1TileKRight = 128U;
    t.qL1BufNum = 1U;
    t.kL1BufNum = 1U;
    t.vL1BufNum = 1U;
    t.pL1BufNum = 3U;
    t.kvBaseTile = 128U;
}

// Contiguous per-core prefill ranges (TASK_ORDER_CONTIGUOUS): share each K/V stream across ceil(coreNum/(batch*kvHeads)) cores.
constexpr uint32_t CONTIGUOUS_MAX_HEAD_DIM = 256U; // DN template covers D <= 256
constexpr uint64_t CONTIGUOUS_ROW_ALIGN_BYTES = 128ULL;
constexpr uint64_t CONTIGUOUS_DTYPE_BYTES = 2ULL; // fp16/bf16; FP8 rejected by caller
// Residual sharing must be 4x smaller than default and <= 5 cores per stream (7 measured 20% slower).
constexpr uint32_t CONTIGUOUS_COLLISION_GAIN = 4U;
constexpr uint32_t CONTIGUOUS_MAX_CORES_PER_STREAM = 5U;

inline bool UseContiguousPrefill(const FAInferTilingData& t, const fa950_task::Shape& shape, uint32_t coreNum,
                                 uint64_t l2Bytes)
{
    if (coreNum < 2U || t.batch == 0U || t.kvHeads < 2U || t.qBaseTile == 0U || shape.fullBlocks == 0U ||
        shape.fullHeadTasks < t.kvHeads || t.embeddingSize == 0U || t.embeddingSize != t.embeddingSizeV ||
        t.embeddingSize > CONTIGUOUS_MAX_HEAD_DIM || t.maxQSeqlen == 0U || t.maxKvSeqlen == 0U || l2Bytes == 0U) {
        return false;
    }
    // Cache-line-aligned K/V rows (D64/D128) are already regular.
    if (CONTIGUOUS_DTYPE_BYTES * t.embeddingSize % CONTIGUOUS_ROW_ALIGN_BYTES == 0U) {
        return false;
    }
    // Default (auto) order: cores landing on one K/V stream in a wave of coreNum ids.
    const uint64_t blocksPerKv = static_cast<uint64_t>(shape.fullBlocks) * (shape.fullHeadTasks / t.kvHeads);
    const uint32_t autoMode = fa950_task::TaskOrderMode(0U, t.maxQSeqlen, t.maxKvSeqlen, t.embeddingSize);
    const uint64_t autoCoresPerStream =
        (autoMode & fa950_task::TASK_ORDER_S_MAJOR) != 0U
            ? std::min<uint64_t>(coreNum, blocksPerKv)
            : std::min<uint64_t>(blocksPerKv, fa950_task::CeilDiv(coreNum, shape.fullHeadTasks));
    // Contiguous ranges: ceil(coreNum / (batch * kvHeads)) cores per stream.
    const uint64_t streams = static_cast<uint64_t>(t.batch) * t.kvHeads;
    const uint64_t residualCoresPerStream = (coreNum + streams - 1ULL) / streams;
    if (residualCoresPerStream > CONTIGUOUS_MAX_CORES_PER_STREAM ||
        residualCoresPerStream * CONTIGUOUS_COLLISION_GAIN > autoCoresPerStream) {
        return false;
    }
    // All-stream K+V + one Q/O tile per core must fit half of L2 (128 MiB on Ascend950PR_9579).
    const uint64_t kvPerStream = 2ULL * CONTIGUOUS_DTYPE_BYTES * t.embeddingSize * t.maxKvSeqlen;
    const uint64_t qoTileBytes = 2ULL * CONTIGUOUS_DTYPE_BYTES * t.embeddingSize * t.qBaseTile * coreNum;
    return (streams * kvPerStream + qoTileBytes) * 2ULL <= l2Bytes;
}

constexpr uint32_t FD_COMBINE_TAX_PERCENT = 15U;
constexpr uint32_t FD_MIN_GAIN_PERCENT = 10U;
constexpr uint32_t FD_MAX_AUTO_KV_TILES = 128U;
constexpr uint32_t FD_PARTIAL_BUDGET = 4096U;
constexpr uint32_t FD_MIN_AUTO_KV_TILES = 16U;
constexpr uint32_t FD_SINGLE_WAVE_KV_TILES = 32U;
constexpr uint32_t FD_HEAVY_ROW_MIN_ROWS = 5U;
constexpr uint32_t FD_HEAVY_ROW_MAX_SEGMENTS = 16U;
constexpr uint32_t FD_ROUND_PENALTY_PERCENT = 25U;
constexpr uint32_t FD_SINGLE_ROW_ROUND_PENALTY_PERCENT = 10U;
constexpr uint32_t FD_MIN_TILES_PER_SEGMENT = 4U;
constexpr uint32_t FD_MIN_TILES_PER_SEGMENT_FEW_ROWS = 2U;
constexpr uint32_t FD_HEAVY_ROW_GRID_MIN_ROWS = 4U;
constexpr uint32_t FD_HEAVY_ROW_GATE_MIN_BASES = 3U;
constexpr uint32_t FD_SPLIT_CAP_UNLIMITED = 0xFFFFFFFFU;

inline uint64_t FdPlanCost(uint32_t segments, uint32_t coreNum, uint32_t tiles, uint32_t roundPenalty)
{
    const uint32_t cores = std::min(coreNum, segments);
    const uint64_t rounds = (segments + cores - 1U) / cores;
    const uint64_t perRound = rounds * static_cast<uint64_t>(tiles);
    return perRound + (rounds - 1U) * static_cast<uint64_t>(tiles) * roundPenalty / 100U;
}

inline uint32_t FdModelSplit(uint32_t baseNum, uint32_t coreNum, uint32_t kvTiles, uint32_t rowNum, bool singleWaveOnly,
                             uint32_t splitCap)
{
    if (baseNum == 0U || coreNum < 2U || kvTiles < FD_MIN_AUTO_KV_TILES) {
        return 1U;
    }
    const uint32_t roundPenalty =
        baseNum > coreNum ? 0U : (rowNum <= 1U ? FD_SINGLE_ROW_ROUND_PENALTY_PERCENT : FD_ROUND_PENALTY_PERCENT);
    const bool fewRows = rowNum <= 1U || rowNum >= FD_HEAVY_ROW_MIN_ROWS;
    const uint32_t minTilesPerSegment = fewRows ? FD_MIN_TILES_PER_SEGMENT_FEW_ROWS : FD_MIN_TILES_PER_SEGMENT;
    const auto planCost = [&](uint32_t split) -> uint64_t {
        return FdPlanCost(baseNum * split, coreNum, (kvTiles + split - 1U) / split, roundPenalty);
    };
    const uint64_t baseline = planCost(1U);
    const uint64_t tax = std::max<uint64_t>(1U, static_cast<uint64_t>(kvTiles) * FD_COMBINE_TAX_PERCENT / 100U);
    uint32_t splitCapModel = std::max<uint32_t>(
        2U, std::min<uint32_t>(kvTiles / minTilesPerSegment,
                               std::min<uint32_t>(std::max<uint32_t>(coreNum, 2U), FD_PARTIAL_BUDGET / baseNum)));
    if (splitCap < splitCapModel) {
        splitCapModel = splitCap < 1U ? 1U : splitCap;
    }
    uint32_t bestSplit = 0U;
    uint64_t bestCost = 0U;
    for (uint32_t split = 2U; split <= splitCapModel; ++split) {
        const uint32_t segments = baseNum * split;
        if (singleWaveOnly) {
            const uint32_t cores = std::min(coreNum, segments);
            if (segments > cores) {
                continue;
            }
            if (rowNum >= FD_HEAVY_ROW_MIN_ROWS && segments > FD_HEAVY_ROW_MAX_SEGMENTS) {
                continue;
            }
        }
        const uint64_t cost = planCost(split) + tax;
        if (bestSplit == 0U || cost * 100U < bestCost * 98U) {
            bestSplit = split;
            bestCost = cost;
        }
    }
    if (bestSplit == 0U || bestCost * 100U > baseline * (100U - FD_MIN_GAIN_PERCENT)) {
        return 1U;
    }
    const uint32_t budgetCap = std::max<uint32_t>(FD_PARTIAL_BUDGET / baseNum, 1U);
    const uint32_t totalCap = std::min<uint32_t>(budgetCap, splitCap < 1U ? 1U : splitCap);
    return std::min<uint32_t>(bestSplit, totalCap);
}

// One Q row per base task: the auto schedule only has to balance KV tiles.
inline uint32_t FdSplitCount(uint32_t baseNum, uint32_t coreNum, uint32_t kvTiles, uint32_t rowNum,
                             uint32_t splitCap = FD_SPLIT_CAP_UNLIMITED)
{
    const bool singleWaveOnly = kvTiles < FD_SINGLE_WAVE_KV_TILES && baseNum <= coreNum;
    return FdModelSplit(baseNum, coreNum, kvTiles, rowNum, singleWaveOnly, splitCap);
}

// Several Q rows per base task: keep the heavy-row gate of the host tiler.
inline uint32_t FdMultiRowSplitCount(uint32_t baseNum, uint32_t coreNum, uint32_t kvTiles, uint32_t rowNum,
                                     uint32_t splitCap = FD_SPLIT_CAP_UNLIMITED)
{
    if (baseNum == 0U || coreNum < 4U || kvTiles < FD_MIN_AUTO_KV_TILES) {
        return 1U;
    }
    if (rowNum >= FD_HEAVY_ROW_GRID_MIN_ROWS && kvTiles < FD_SINGLE_WAVE_KV_TILES &&
        baseNum >= FD_HEAVY_ROW_GATE_MIN_BASES) {
        if (baseNum * 4U > coreNum) {
            return 1U;
        }
        return std::min<uint32_t>(2U, splitCap < 1U ? 1U : splitCap);
    }
    return FdModelSplit(baseNum, coreNum, kvTiles, rowNum, kvTiles < FD_SINGLE_WAVE_KV_TILES && baseNum <= coreNum,
                        splitCap);
}

inline uint32_t FdAutoSplit(uint32_t baseNum, uint32_t coreNum, uint32_t kvTiles, uint32_t rowNum, bool singleRowDecode,
                            uint32_t splitCap = FD_SPLIT_CAP_UNLIMITED)
{
    return singleRowDecode ? FdSplitCount(baseNum, coreNum, kvTiles, rowNum, splitCap)
                           : FdMultiRowSplitCount(baseNum, coreNum, kvTiles, rowNum, splitCap);
}
} // namespace fa950_plan

namespace fa950_fd {
constexpr uint32_t MAX_FD_BASE_TASKS = MAX_FD_COMBINE_TASK_NUM;
constexpr uint32_t MAX_FD_CANDIDATES = 1024;
constexpr uint64_t FD_WORKSPACE_ALIGNMENT = 512;
struct FdBaseTask {
    uint32_t kvTiles;
    uint32_t rowNum;
    uint32_t batchIdx;
    uint32_t qStart;
    uint32_t qRows;
    uint32_t qHeadStart;
};

struct FdCandidate {
    uint32_t baseTask;
    uint32_t kvBegin;
    uint32_t kvEnd;
    uint64_t cost;
};

inline uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return alignment == 0 ? value : ((value + alignment - 1) / alignment) * alignment;
}

inline bool FillFdCombineCoreSchedules(FAInferTilingData& tiling)
{
    struct SourcePartition {
        uint32_t task;
        uint32_t subBlock;
        uint32_t rows;
    };
    SourcePartition partitions[MAX_FD_COMBINE_AIV_NUM]{};
    uint32_t partitionCount = 0;
    uint64_t totalLoad = 0U;
    for (uint32_t task = 0U; task < tiling.fdCombineTaskNum; ++task) {
        const uint32_t rows = tiling.fdCombineTaskInfo[task].rowNum;
        const uint32_t sourceSplit = std::min(
            rows, static_cast<uint32_t>(AlignUp(rows, tiling.quantMode == 1 ? 32U : 8U)) / FD_SOURCE_SUB_BLOCK_NUM);
        const uint32_t sourceRows[FD_SOURCE_SUB_BLOCK_NUM] = {sourceSplit, rows - sourceSplit};
        for (uint32_t sub = 0U; sub < FD_SOURCE_SUB_BLOCK_NUM; ++sub) {
            if (sourceRows[sub] != 0U) {
                partitions[partitionCount++] = {task, sub, sourceRows[sub]};
            }
        }
        totalLoad += static_cast<uint64_t>(rows) * tiling.fdCombineSchedules[task].partialCount;
    }

    const uint32_t aivNum = tiling.fdActiveCoreNum * FD_SOURCE_SUB_BLOCK_NUM;
    // FD has fewer base tasks than active AICs, hence every nonempty
    // source partition can reserve at least one AIV.
    if (aivNum == 0U || partitionCount > aivNum) {
        return false;
    }
    const uint64_t averageLoad = std::max<uint64_t>(1U, (totalLoad + aivNum - 1U) / aivNum);
    uint32_t extraAivs = aivNum - static_cast<uint32_t>(partitionCount);
    uint32_t nextAiv = 0U;
    for (uint32_t p = 0; p < partitionCount; ++p) {
        const auto& partition = partitions[p];
        const uint64_t load =
            static_cast<uint64_t>(partition.rows) * tiling.fdCombineSchedules[partition.task].partialCount;
        // Reserve one AIV for every remaining partition before deriving
        // the row extent. Recompute the actual count after ceil rounding.
        const uint32_t initialAivs = static_cast<uint32_t>(
            std::min<uint64_t>(std::max<uint64_t>(1U, load / averageLoad), std::min(partition.rows, extraAivs + 1U)));
        const uint32_t rowsPerAiv = (partition.rows + initialAivs - 1U) / initialAivs;
        const uint32_t usedAivs = (partition.rows + rowsPerAiv - 1U) / rowsPerAiv;
        for (uint32_t i = 0U; i < usedAivs; ++i) {
            const uint32_t row = i * rowsPerAiv;
            tiling.fdCombineCoreSchedules[nextAiv++] = {partition.task, partition.subBlock, row,
                                                        std::min(rowsPerAiv, partition.rows - row)};
        }
        extraAivs -= usedAivs - 1U;
    }
    tiling.fdCombineAivNum = nextAiv;

    // One combine task has no inter-task imbalance to remove. For the
    // no-LSE path, also retain uniform dispatch when its busiest AIV's
    // aggregate partial O fits the existing input buffer: extra metadata
    // and per-AIV rounds can cost more than the small reduction in work.
    // Derive this from actual partials/rows, never the requested splits.
    tiling.fdCombineUseUniform = 0U;
    if (tiling.fdCombineTaskNum == 1U) {
        tiling.fdCombineUseUniform = FD_COMBINE_UNIFORM_NO_LSE | FD_COMBINE_UNIFORM_WITH_LSE;
    } else {
        const uint32_t rowTile =
            std::min(FD_COMBINE_ROW_TILE, std::max(1U, (tiling.fdCombineRowNum + aivNum - 1U) / aivNum));
        uint64_t uniformLoads[MAX_FD_COMBINE_AIV_NUM]{};
        uint32_t uniformRounds[MAX_FD_COMBINE_AIV_NUM]{};
        uint32_t tile = 0U;
        for (uint32_t p = 0; p < partitionCount; ++p) {
            const auto& partition = partitions[p];
            for (uint32_t row = 0U; row < partition.rows; row += rowTile) {
                const uint32_t core = tile++ % aivNum;
                ++uniformRounds[core];
                uniformLoads[core] += static_cast<uint64_t>(std::min(rowTile, partition.rows - row)) *
                                      tiling.fdCombineSchedules[partition.task].partialCount;
            }
        }
        const uint64_t maxInputElems =
            *std::max_element(uniformLoads, uniformLoads + aivNum) * AlignUp(tiling.embeddingSizeV, 8U);
        if (maxInputElems <= FD_COMBINE_O_INPUT_ELEMS) {
            tiling.fdCombineUseUniform = FD_COMBINE_UNIFORM_NO_LSE;
            uint32_t balancedRounds = 0U;
            for (uint32_t core = 0U; core < tiling.fdCombineAivNum; ++core) {
                balancedRounds =
                    std::max(balancedRounds, (tiling.fdCombineCoreSchedules[core].rowCount + FD_COMBINE_ROW_TILE - 1U) /
                                                 FD_COMBINE_ROW_TILE);
            }
            // With no multi-buffer input to remove, adding a whole extra
            // row round can also outweigh balancing the LSE stores.
            if (balancedRounds > *std::max_element(uniformRounds, uniformRounds + aivNum)) {
                tiling.fdCombineUseUniform |= FD_COMBINE_UNIFORM_WITH_LSE;
            }
        }
    }
    return true;
}

inline void ResetFdSchedules(FAInferTilingData* tilingData)
{
    tilingData->fdCombineTaskNum = 0U;
    tilingData->fdCombineRowNum = 0U;
    tilingData->fdCombineAivNum = 0U;
    tilingData->fdCombineUseUniform = 0U;
    for (auto& schedule : tilingData->fdCombineCoreSchedules) {
        schedule = {};
    }
    for (uint32_t i = 0U; i < MAX_FD_ACTIVE_CORE_NUM; ++i) {
        // Empty schedules keep inactive cores out of the task loop without
        // unsigned -1 casts.
        tilingData->fdDecodeSchedules[i] = {0, 0, 0, 0};
    }
    for (uint32_t i = 0U; i < MAX_FD_COMBINE_TASK_NUM; ++i) {
        tilingData->fdCombineSchedules[i] = {-1, -1, -1, 0};
        tilingData->fdCombineTaskInfo[i] = {};
    }
}

inline void FinalizeFdWorkspace(FAInferTilingData* tilingData, uint32_t maxFdRows, uint32_t embeddingSizeV)
{
    tilingData->fdRowCapacity = static_cast<uint32_t>(AlignUp(maxFdRows, 8));
    tilingData->fdLseSubStride = tilingData->quantMode == 1
                                     ? static_cast<uint32_t>(AlignUp(tilingData->fdRowCapacity, 32U) / 2U)
                                     : static_cast<uint32_t>(AlignUp((tilingData->fdRowCapacity + 1U) / 2U, 8U));
    // The FD pipeline keeps QK/softmax/PV/rescale buffers on chip.
    tilingData->qkOutSize = 0;
    tilingData->smOnlineOutSize = 0;
    tilingData->pvOutSize = 0;
    tilingData->UpdateSize = 0;
    tilingData->fdPartialLseOffset = 0;
    const uint64_t partialLseSize =
        static_cast<uint64_t>(tilingData->fdPartialCapacity) * 2 * tilingData->fdLseSubStride * sizeof(float);
    tilingData->fdPartialOOffset = AlignUp(tilingData->fdPartialLseOffset + partialLseSize, FD_WORKSPACE_ALIGNMENT);
    const uint64_t partialOSize = static_cast<uint64_t>(tilingData->fdPartialCapacity) * tilingData->fdRowCapacity *
                                  embeddingSizeV * sizeof(float);
    tilingData->fdWorkspaceEnd = tilingData->fdPartialOOffset + partialOSize;
    tilingData->workSpaceSize = tilingData->fdWorkspaceEnd;
    tilingData->flashDecodeFlag = 1;
}

inline bool Schedule(FAInferTilingData* tilingData, const FdBaseTask* bases, uint32_t baseTaskCount, uint32_t coreCount,
                     uint32_t numSplits)
{
    const uint32_t activeCoreCapacity = std::min(coreCount, MAX_FD_ACTIVE_CORE_NUM);
    const uint32_t combineCapacity = MAX_FD_COMBINE_TASK_NUM;
    tilingData->fdBaseTaskNum = baseTaskCount;
    if (baseTaskCount == 0 || baseTaskCount > combineCapacity || activeCoreCapacity < 2) {
        return false;
    }

    uint32_t splitCounts[MAX_FD_BASE_TASKS]{};
    uint32_t totalSegments = baseTaskCount;
    for (uint32_t base = 0; base < baseTaskCount; ++base) {
        splitCounts[base] = 1;
    }
    if (numSplits > 1) {
        totalSegments = 0;
        for (uint32_t base = 0; base < baseTaskCount; ++base) {
            splitCounts[base] = numSplits < bases[base].kvTiles ? numSplits : bases[base].kvTiles;
            totalSegments += splitCounts[base];
        }
    } else {
        // An extra KV split can balance a partially filled final wave.
        uint32_t repKvTiles = 0;
        uint32_t repRowNum = 0;
        bool singleRowDecode = true;
        for (uint32_t base = 0; base < baseTaskCount; ++base) {
            repKvTiles = repKvTiles > bases[base].kvTiles ? repKvTiles : bases[base].kvTiles;
            repRowNum = repRowNum > bases[base].rowNum ? repRowNum : bases[base].rowNum;
            singleRowDecode = singleRowDecode && bases[base].qRows == 1U;
        }
        const uint32_t fdSplitCap = MAX_FD_PARTIAL_NUM / baseTaskCount;
        const uint32_t fdSplit = fa950_plan::FdAutoSplit(baseTaskCount, activeCoreCapacity, repKvTiles, repRowNum,
                                                         singleRowDecode, fdSplitCap);
        if (fdSplit < 2U) {
            return false;
        }
        totalSegments = 0;
        for (uint32_t base = 0; base < baseTaskCount; ++base) {
            splitCounts[base] = fdSplit < bases[base].kvTiles ? fdSplit : bases[base].kvTiles;
            totalSegments += splitCounts[base];
        }
        if (totalSegments > tilingData->fdPartialCapacity) {
            return false;
        }
    }

    FdCandidate candidates[MAX_FD_CANDIDATES]{};
    uint32_t candidateCount = 0;
    for (uint32_t base = 0; base < baseTaskCount; ++base) {
        for (uint32_t split = 0; split < splitCounts[base]; ++split) {
            if (candidateCount >= MAX_FD_CANDIDATES) {
                return false;
            }
            const uint32_t begin =
                static_cast<uint32_t>(static_cast<uint64_t>(bases[base].kvTiles) * split / splitCounts[base]);
            const uint32_t end =
                static_cast<uint32_t>(static_cast<uint64_t>(bases[base].kvTiles) * (split + 1) / splitCounts[base]);
            candidates[candidateCount++] = {base, begin, end,
                                            static_cast<uint64_t>(bases[base].rowNum) * (end - begin)};
        }
    }

    const uint32_t activeCores = activeCoreCapacity < candidateCount ? activeCoreCapacity : candidateCount;
    // Host parity: the veto is "splitting produced no extra segments", not
    // "there are more base tasks than cores" (that case still balances waves).
    if (activeCores < 2U || candidateCount <= baseTaskCount) {
        return false;
    }

    uint64_t totalCost = 0;
    for (uint32_t i = 0; i < candidateCount; ++i) {
        totalCost += candidates[i].cost;
    }
    uint32_t coreBegin[MAX_FD_ACTIVE_CORE_NUM]{};
    uint32_t candidateBegin = 0;
    uint64_t consumedCost = 0;
    for (uint32_t core = 0; core < activeCores; ++core) {
        coreBegin[core] = candidateBegin;
        const uint32_t coresLeft = activeCores - core;
        const uint32_t maxEnd = candidateCount - (coresLeft - 1);
        uint32_t end = candidateBegin + 1;
        const uint64_t target = totalCost * (core + 1) / activeCores;
        while (end < maxEnd && consumedCost + candidates[end - 1].cost < target) {
            consumedCost += candidates[end - 1].cost;
            ++end;
        }
        consumedCost += candidates[end - 1].cost;
        candidateBegin = end;
        const FdCandidate& first = candidates[coreBegin[core]];
        const FdCandidate& last = candidates[end - 1];
        tilingData->fdDecodeSchedules[core] = {static_cast<int32_t>(first.baseTask),
                                               static_cast<int32_t>(last.baseTask + 1),
                                               static_cast<int32_t>(first.kvBegin), static_cast<int32_t>(last.kvEnd)};
    }

    uint32_t partialStart = 0;
    uint32_t combineCount = 0;
    for (uint32_t base = 0; base < baseTaskCount; ++base) {
        int32_t firstCore = -1;
        uint32_t partialCount = 0;
        for (uint32_t core = 0; core < activeCores; ++core) {
            const FdDecodeSchedule& schedule = tilingData->fdDecodeSchedules[core];
            if (schedule.baseTaskStart <= static_cast<int32_t>(base) &&
                static_cast<int32_t>(base) < schedule.baseTaskEnd) {
                if (firstCore < 0) {
                    firstCore = static_cast<int32_t>(core);
                }
                ++partialCount;
            }
        }
        if (partialCount > 1) {
            if (combineCount >= MAX_FD_COMBINE_TASK_NUM) {
                return false;
            }
            tilingData->fdCombineSchedules[combineCount] = {static_cast<int32_t>(base), firstCore,
                                                            static_cast<int32_t>(partialStart),
                                                            static_cast<int32_t>(partialCount)};
            const auto& info = bases[base];
            tilingData->fdCombineTaskInfo[combineCount++] = {info.batchIdx, info.qStart, info.qRows, info.qHeadStart,
                                                             info.rowNum};
            tilingData->fdCombineRowNum += info.rowNum;
            partialStart += partialCount;
        }
    }

    if (combineCount == 0 || partialStart > tilingData->fdPartialCapacity) {
        return false;
    }
    tilingData->fdActiveCoreNum = activeCores;
    tilingData->fdCombineTaskNum = combineCount;
    tilingData->fdPartialTaskNum = partialStart;
    if (!FillFdCombineCoreSchedules(*tilingData)) {
        return false;
    }

    uint32_t maxFdRows = 0;
    for (uint32_t base = 0; base < baseTaskCount; ++base) {
        maxFdRows = maxFdRows > bases[base].rowNum ? maxFdRows : bases[base].rowNum;
    }
    FinalizeFdWorkspace(tilingData, maxFdRows, tilingData->embeddingSizeV);
    return true;
}

template <class QueryLength, class KvLength>
inline void Build(FAInferTilingData& tiling, uint32_t cores, uint32_t splits, QueryLength queryLength,
                  KvLength kvLength)
{
    tiling.flashDecodeFlag = 0U;
    if (splits == 1U || tiling.batch > MAX_FD_BASE_TASKS || tiling.maxKvSeqlen < 1024U || tiling.maxQSeqlen > 16U ||
        tiling.kvHeads == 0U || tiling.maxQSeqlen * (tiling.numHeads / tiling.kvHeads) > 128U) {
        return;
    }

    FdBaseTask bases[MAX_FD_BASE_TASKS]{};
    uint32_t count = 0U;
    for (uint32_t batch = 0; batch < tiling.batch; ++batch) {
        const uint32_t q = queryLength(batch);
        const uint32_t kv = kvLength(batch);
        if (q == 0U || kv == 0U) {
            return;
        }
        const auto shape =
            fa950_task::FdShape(q, tiling.numHeads, tiling.kvHeads, tiling.qBaseTile, tiling.quantMode != 0U);
        if (shape.totalTasks > MAX_FD_BASE_TASKS - count) {
            return;
        }
        const uint32_t tiles = fa950_task::CeilDiv(kv, tiling.kvBaseTile);
        for (uint32_t i = 0; i < shape.totalTasks; ++i) {
            const auto task = fa950_task::Decode(shape, i, q, tiling.numHeads, tiling.kvHeads, tiling.qBaseTile,
                                                 tiling.taskOrderMode, cores, batch);
            bases[count++] = {tiles, task.qRows * task.heads, batch, task.qStart, task.qRows, task.headStart};
        }
    }
    ResetFdSchedules(&tiling);
    tiling.fdPartialCapacity = MAX_FD_PARTIAL_NUM;
    Schedule(&tiling, bases, count, cores, splits);
}
} // namespace fa950_fd
#endif
