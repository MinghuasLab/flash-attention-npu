// Copyright (c) 2026, Minghua Shen.
#ifndef FA950_FWD_TILING_POLICY_H
#define FA950_FWD_TILING_POLICY_H
#include <algorithm>
#include "fused_task.h"
#include "fwd_resource_plan.h"
#include "tilingdata.h"

namespace fa950_plan {
// D512 L1 tiling shared by Host and AICPU metadata: Q/K/V 1 slot, P 3 slots, QK N 128, K full D.
template <class TilingData>
inline void ApplyD512ResourceFields(TilingData& t)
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

// Contiguous per-core prefill ranges (TASK_ORDER_CONTIGUOUS): share each K/V stream across ceil(coreNum/(batch*kvHeads)) cores.
constexpr uint32_t CONTIGUOUS_MAX_HEAD_DIM = 256U; // DN template covers D <= 256
constexpr uint64_t CONTIGUOUS_ROW_ALIGN_BYTES = 128ULL;
constexpr uint64_t CONTIGUOUS_DTYPE_BYTES = 2ULL; // fp16/bf16; FP8 rejected by caller
// Residual sharing must be 4x smaller than default and <= 5 cores per stream (7 measured 20% slower).
constexpr uint32_t CONTIGUOUS_COLLISION_GAIN = 4U;
constexpr uint32_t CONTIGUOUS_MAX_CORES_PER_STREAM = 5U;

inline bool UseContiguousPrefill(const FAInferStaticTilingData& t, const fa950_task::Shape& shape, uint32_t coreNum,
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

struct TailSplitLayout {
    uint32_t enabled;     // 0: keep round-robin, 1: split the remainder
    uint32_t headTaskNum; // base tasks covered by the untouched round-robin head
    uint32_t tailTaskNum; // split remainder, 1 .. coreNum - 1
    uint32_t coreNum;     // cores that own a remainder slice (sum of tailCores)
    uint32_t tailCores[MAX_FD_ACTIVE_CORE_NUM];
};

// Split the remainder over the cores
inline void TailSplitGroup(const TailSplitLayout& layout, uint32_t tail, uint32_t* firstCore, uint32_t* coreCount)
{
    uint32_t first = 0U;
    for (uint32_t i = 0U; i < tail && i < MAX_FD_ACTIVE_CORE_NUM; ++i) {
        first += layout.tailCores[i];
    }
    *firstCore = first;
    *coreCount = tail < MAX_FD_ACTIVE_CORE_NUM ? layout.tailCores[tail] : 0U;
}

// Which remainder task a core works on, and which slice of it
inline bool TailSplitSliceOf(const TailSplitLayout& layout, uint32_t core, uint32_t* tailIndex, uint32_t* sliceIndex,
                             uint32_t* sliceCount)
{
    for (uint32_t tail = 0U; tail < layout.tailTaskNum; ++tail) {
        uint32_t firstCore = 0U;
        uint32_t coreCount = 0U;
        TailSplitGroup(layout, tail, &firstCore, &coreCount);
        if (core >= firstCore && core < firstCore + coreCount) {
            *tailIndex = tail;
            *sliceIndex = core - firstCore;
            *sliceCount = coreCount;
            return true;
        }
    }
    return false;
}

class TailSplitAccumulator {
  public:
    // Two-pass form: the caller counted the tasks first.
    TailSplitAccumulator(uint32_t totalTasks, uint32_t coreNum) : coreNum_(coreNum)
    {
        Clear();
        Resolve(totalTasks);
    }

    explicit TailSplitAccumulator(uint32_t coreNum) : coreNum_(coreNum)
    {
        Clear();
        deferred_ = true;
    }

    // `task` is the global base task id (kernel walk order).
    void Add(uint32_t task, uint32_t kvTiles, uint32_t rowNum)
    {
        if (coreNum_ < 2U || coreNum_ > MAX_FD_ACTIVE_CORE_NUM) {
            return;
        }
        const uint64_t cost = static_cast<uint64_t>(kvTiles) * rowNum;
        rrLoad_[task % coreNum_] += cost;
        if (deferred_) {
            const uint32_t slot = task % MAX_FD_ACTIVE_CORE_NUM;
            ringTiles_[slot] = kvTiles;
            ringRows_[slot] = rowNum;
            return;
        }
        if (tailTasks_ == 0U) {
            return;
        }
        if (task < headTasks_) {
            headLoad_[task % coreNum_] += cost;
        }
        if (task >= headTasks_ && task - headTasks_ < MAX_FD_ACTIVE_CORE_NUM) {
            const uint32_t tail = task - headTasks_;
            tailTiles_[tail] = kvTiles;
            tailRows_[tail] = rowNum;
        }
    }

    // End of the single stream: resolve the remainder out of the running
    // round-robin load, so the head load is what the head tasks left behind.
    void Finish(uint32_t totalTasks)
    {
        Resolve(totalTasks);
        if (!deferred_ || tailTasks_ == 0U) {
            return;
        }
        for (uint32_t core = 0U; core < coreNum_; ++core) {
            headLoad_[core] = rrLoad_[core];
        }
        for (uint32_t tail = 0U; tail < tailTasks_; ++tail) {
            const uint32_t task = headTasks_ + tail;
            const uint32_t slot = task % MAX_FD_ACTIVE_CORE_NUM;
            tailTiles_[tail] = ringTiles_[slot];
            tailRows_[tail] = ringRows_[slot];
            headLoad_[task % coreNum_] -= static_cast<uint64_t>(ringTiles_[slot]) * ringRows_[slot];
        }
    }

    // Where a remainder task's base-task record can be read back after Finish.
    // Valid until the caller streams more tasks (it is the same ring).
    uint32_t RingSlot(uint32_t task) const
    {
        return task % MAX_FD_ACTIVE_CORE_NUM;
    }

    TailSplitLayout Decide() const
    {
        TailSplitLayout none{};
        none.coreNum = coreNum_;
        if (tailTasks_ == 0U) {
            return none;
        }
        uint64_t maxKvTiles = 0U;
        for (uint32_t tail = 0U; tail < tailTasks_; ++tail) {
            maxKvTiles = std::max<uint64_t>(maxKvTiles, tailTiles_[tail]);
        }
        if (maxKvTiles < FD_MIN_AUTO_KV_TILES) {
            return none;
        }
        TailSplitLayout layout{};
        layout.enabled = 1U;
        layout.headTaskNum = headTasks_;
        layout.tailTaskNum = tailTasks_;
        if (!AllocateCores(&layout)) {
            return none;
        }

        uint64_t splitLoad[MAX_FD_ACTIVE_CORE_NUM] = {0U};
        const uint32_t totalCores = layout.coreNum;
        for (uint32_t core = 0U; core < totalCores; ++core) {
            splitLoad[core] = headLoad_[core];
        }
        for (uint32_t tail = 0U; tail < tailTasks_; ++tail) {
            uint32_t firstCore = 0U;
            uint32_t coreCount = 0U;
            TailSplitGroup(layout, tail, &firstCore, &coreCount);
            const uint64_t tiles = tailTiles_[tail];
            const uint64_t rows = tailRows_[tail];
            for (uint32_t slice = 0U; slice < coreCount; ++slice) {
                const uint64_t begin = tiles * slice / coreCount;
                const uint64_t end = tiles * (slice + 1U) / coreCount;
                splitLoad[firstCore + slice] += (end - begin) * rows;
            }
        }
        uint64_t rrMakespan = 0U;
        uint64_t splitMakespan = 0U;
        for (uint32_t core = 0U; core < coreNum_; ++core) {
            rrMakespan = std::max(rrMakespan, rrLoad_[core]);
            if (core < totalCores) {
                splitMakespan = std::max(splitMakespan, splitLoad[core]);
            }
        }
        if (splitMakespan * 100U >= rrMakespan * (100U - FD_MIN_GAIN_PERCENT)) {
            return none;
        }
        return layout;
    }

  private:
    void Clear()
    {
        totalTasks_ = 0U;
        headTasks_ = 0U;
        tailTasks_ = 0U;
        for (uint32_t i = 0U; i < MAX_FD_ACTIVE_CORE_NUM; ++i) {
            rrLoad_[i] = 0U;
            headLoad_[i] = 0U;
            tailTiles_[i] = 0U;
            tailRows_[i] = 0U;
            ringTiles_[i] = 0U;
            ringRows_[i] = 0U;
        }
    }

    void Resolve(uint32_t totalTasks)
    {
        totalTasks_ = totalTasks;
        tailTasks_ = 0U;
        headTasks_ = 0U;
        // The per-core decode schedule is indexed by core id, so the split only
        // makes sense while every core still owns a slot in it.
        if (coreNum_ >= 2U && coreNum_ <= MAX_FD_ACTIVE_CORE_NUM && totalTasks_ > coreNum_) {
            tailTasks_ = totalTasks_ % coreNum_;
            // A single remainder task is the common case, but never exceed the
            // limits the combine side already enforces.
            if (tailTasks_ > MAX_FD_COMBINE_TASK_NUM) {
                tailTasks_ = 0U;
            }
            headTasks_ = totalTasks_ - tailTasks_;
        }
    }

    bool AllocateCores(TailSplitLayout* layout) const
    {
        uint32_t cores[MAX_FD_ACTIVE_CORE_NUM] = {0U};
        uint32_t assigned = 0U;
        for (uint32_t tail = 0U; tail < tailTasks_; ++tail) {
            if (tailTiles_[tail] == 0U) {
                return false;
            }
            cores[tail] = 1U;
            ++assigned;
        }
        while (assigned < coreNum_) {
            uint32_t best = MAX_FD_ACTIVE_CORE_NUM;
            for (uint32_t tail = 0U; tail < tailTasks_; ++tail) {
                if (cores[tail] >= tailTiles_[tail]) {
                    continue;
                }
                if (best == MAX_FD_ACTIVE_CORE_NUM) {
                    best = tail;
                    continue;
                }
                const uint64_t bestLoad = static_cast<uint64_t>(tailTiles_[best]) * tailRows_[best];
                const uint64_t load = static_cast<uint64_t>(tailTiles_[tail]) * tailRows_[tail];
                // load/tailCores > bestLoad/bestCores, compared exactly.
                if (load * cores[best] > bestLoad * cores[tail]) {
                    best = tail;
                }
            }
            if (best == MAX_FD_ACTIVE_CORE_NUM) {
                break; // Every remainder task already has one core per KV tile.
            }
            ++cores[best];
            ++assigned;
        }
        layout->coreNum = assigned;
        for (uint32_t tail = 0U; tail < tailTasks_; ++tail) {
            layout->tailCores[tail] = cores[tail];
        }
        return true;
    }

    uint32_t coreNum_;
    uint32_t totalTasks_;
    uint32_t headTasks_;
    uint32_t tailTasks_;
    bool deferred_{false};
    uint64_t rrLoad_[MAX_FD_ACTIVE_CORE_NUM];
    uint64_t headLoad_[MAX_FD_ACTIVE_CORE_NUM];
    uint32_t tailTiles_[MAX_FD_ACTIVE_CORE_NUM];
    uint32_t tailRows_[MAX_FD_ACTIVE_CORE_NUM];
    // Single-pass ring: the last MAX_FD_ACTIVE_CORE_NUM tasks, by task id.
    uint32_t ringTiles_[MAX_FD_ACTIVE_CORE_NUM];
    uint32_t ringRows_[MAX_FD_ACTIVE_CORE_NUM];
};

// Convenience wrapper for callers that already own the base task vector.
template <class BaseTaskVec>
inline TailSplitLayout PlanTailSplit(uint32_t totalTasks, uint32_t coreNum, const BaseTaskVec& bases)
{
    TailSplitAccumulator acc(totalTasks, coreNum);
    for (uint32_t task = 0U; task < totalTasks; ++task) {
        acc.Add(task, bases[task].kvTiles, static_cast<uint32_t>(bases[task].rowNum));
    }
    return acc.Decide();
}
} // namespace fa950_plan
#endif
