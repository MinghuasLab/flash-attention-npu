// Copyright (c) 2026, Minghua Shen.
#pragma once

#include <cstdint>

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#define FA950_TASK_INLINE __forceinline__[host, aicore]
#else
#define FA950_TASK_INLINE inline
#endif

namespace fa950_task {
// Nonempty FP16/BF16 segments are bounded in both metadata producers.
constexpr uint32_t MAX_Q_ROWS = 128U;
constexpr uint32_t KV_TILE = 128U;

struct QkL1Layout {
    uint32_t qSlots;
    uint32_t kRows;
    uint32_t kDepth;
};

// Each K slot holds one KV tile. For equal-width 16-bit inputs at D=256,
// Q/K/V use 128 KiB each and P uses 96 KiB (480 KiB of the 512 KiB L1).
inline QkL1Layout MakeQkL1Layout(uint32_t dq, uint32_t dv, uint32_t kvTile, bool fp8)
{
    if (dq == dv && dq > 0U && dq <= 256U) {
        return {2U, kvTile, (dq + 15U) / 16U * 16U};
    }
    return {1U, 256U, fp8 ? 128U : 192U};
}

FA950_TASK_INLINE uint32_t CeilDiv(uint32_t n, uint32_t d)
{
    return (n + d - 1U) / d;
}

FA950_TASK_INLINE uint32_t HeadTile(uint32_t rows, uint32_t groupSize, uint32_t qTile, bool allowOddHeadTile)
{
    uint32_t tile = rows == 0U ? MAX_Q_ROWS : (MAX_Q_ROWS / rows) / 2U * 2U;
    if (qTile < MAX_Q_ROWS && rows != 0U) {
        const uint32_t capacity = qTile / rows;
        tile = tile < capacity ? tile : capacity;
    }
    tile = tile < groupSize ? tile : groupSize;
    if (tile > 2U) {
        const uint32_t even = tile / 2U * 2U;
        // A decode task is dominated by one full K/V sweep, so splitting an odd
        // group into (even, 1) streams the whole K/V twice for almost no extra
        // work. Keep the odd tile only for the single-row decode shape (rows==1,
        // where the odd row is pure padding inside one 16-row fractal) and only
        // when it does not add a head task. Every multi-row shape keeps the even
        // split bit-exactly: its M loop and the D=192 / paged-KV / split-KV paths
        // are built around an even head count.
        if (rows == 1U && allowOddHeadTile) {
            // Fewer head tasks stay fewer: keep the odd tile, otherwise the
            // (even, 1) split would stream the whole K/V one extra time.
            if (CeilDiv(groupSize, tile) >= CeilDiv(groupSize, even)) {
                tile = even;
            }
        } else {
            tile = even;
        }
    }
    return tile == 0U ? 1U : tile;
}

struct Shape {
    uint32_t fullBlocks;
    uint32_t headsPerFullTask;
    uint32_t fullHeadTasks;
    uint32_t fullTasks;
    uint32_t headsPerTailTask;
    uint32_t totalTasks;
};

// Cap the number of distinct KV heads one task may own without losing a core wave.
//
// Fusing KV heads is only free when the fused grid still fills whole core waves.
// With batch = cores + 1 the fat grid needs a second wave for one leftover task
// and that core then runs two tasks while every other core idles: measured
// B=28 -> 29 decode (GQA 4 KV heads) 25us -> 36us. Walk down from the fat end and
// keep the grid with the best wave fill; ties keep the fatter task, and the fat
// grid is kept outright once it fills a wave (or when narrowing does not buy
// enough fill to pay the extra per-task fixed cost).
// Percent of the launched slots that carry a task (100 == whole core waves).
FA950_TASK_INLINE uint32_t HeadGroupFillPercent(uint32_t batch, uint32_t kvHeads, uint32_t cores, uint32_t groups)
{
    const uint64_t tasks = static_cast<uint64_t>(batch) * CeilDiv(kvHeads, groups);
    const uint64_t waves = (tasks + cores - 1U) / cores;
    return static_cast<uint32_t>(tasks * 100U / (waves * cores));
}

FA950_TASK_INLINE uint32_t HeadGroupBudget(uint32_t batch, uint32_t kvHeads, uint32_t cores)
{
    if (batch == 0U || kvHeads <= 1U || cores < 2U) {
        return 1U;
    }
    const uint64_t parallel = static_cast<uint64_t>(batch) * kvHeads;
    const uint32_t fatGroups = static_cast<uint32_t>(parallel / cores);
    if (fatGroups < 2U) {
        return 1U;
    }
    const uint32_t fat = fatGroups < kvHeads ? fatGroups : kvHeads;
    constexpr uint32_t kFullFillPercent = 90U;
    constexpr uint32_t kMinFillGainPercent = 15U;
    const uint32_t fatFill = HeadGroupFillPercent(batch, kvHeads, cores, fat);
    if (fatFill >= kFullFillPercent) {
        return fat;
    }
    uint32_t best = fat;
    uint32_t bestFill = fatFill;
    for (uint32_t groups = fat - 1U; groups >= 1U; --groups) {
        const uint32_t fill = HeadGroupFillPercent(batch, kvHeads, cores, groups);
        if (fill > bestFill) {
            best = groups;
            bestFill = fill;
        }
        if (groups == 1U) {
            break;
        }
    }
    if (bestFill < fatFill + kMinFillGainPercent) {
        return fat;
    }
    return best;
}

inline uint32_t MultiTileBudget(uint32_t budget, uint32_t groupSize, bool multipleKvTiles)
{
    if (groupSize != 1U || !multipleKvTiles || budget <= 4U) {
        return budget;
    }
    // Retain four independent waves of head work on multi-panel MHA. Each
    // distinct KV head in a task is issued serially, even when its Q is short.
    const uint32_t perWave = CeilDiv(budget, 4U);
    return perWave < 4U ? perWave : 4U;
}

FA950_TASK_INLINE Shape MakeShape(uint32_t qLength, uint32_t groupSize, uint32_t kvHeads, uint32_t qTile,
                                  uint32_t headGroupBudget, bool allowOddHeadTile = true)
{
    const uint32_t tailRows = qLength % qTile;
    const bool separateTail = tailRows != 0U && (headGroupBudget > 1U || (headGroupBudget == 1U && qLength > qTile));
    Shape shape{};
    shape.fullBlocks = separateTail ? qLength / qTile : CeilDiv(qLength, qTile);
    shape.headsPerFullTask = HeadTile(qLength, groupSize, qTile, allowOddHeadTile);
    shape.fullHeadTasks = kvHeads * CeilDiv(groupSize, shape.headsPerFullTask);
    shape.fullTasks = shape.fullBlocks * shape.fullHeadTasks;
    shape.totalTasks = shape.fullTasks;
    if (separateTail) {
        shape.headsPerTailTask = HeadTile(tailRows, groupSize, qTile, allowOddHeadTile);
        // Q and P in L1 need an independently aligned slice per KV head.
        // Groups which do not fit together keep the original within-head schedule.
        uint32_t groups = 1U;
        if (headGroupBudget > 1U && groupSize <= qTile / tailRows) {
            const uint32_t paddedRows = CeilDiv(tailRows * groupSize, 16U) * 16U;
            const uint32_t capacity = qTile / paddedRows;
            const uint32_t limit = capacity < headGroupBudget ? capacity : headGroupBudget;
            groups = CeilDiv(kvHeads, CeilDiv(kvHeads, limit));
        }
        if (groups > 1U) {
            shape.headsPerTailTask = groups * groupSize;
            shape.totalTasks += CeilDiv(kvHeads, groups);
        } else {
            shape.totalTasks += kvHeads * CeilDiv(groupSize, shape.headsPerTailTask);
        }
    }
    return shape;
}

// Flash-decode base tasks. One full Q tile per task and no tail split: the
// split-KV schedule and the combine kernel index these tasks by number, so
// Host, AICPU and the kernel must enumerate them through this one function.
// `rowCap` is the head-tile row budget (a reduced tile for FP8 large-D), and
// `quantized` keeps the even head tile because the FP8 kernel derives its own
// task grid with GetQNBlockTile.
FA950_TASK_INLINE Shape FdShape(uint32_t qLength, uint32_t groupSize, uint32_t kvHeads, uint32_t rowCap, bool quantized)
{
    return MakeShape(qLength, groupSize, kvHeads, rowCap, 0U, !quantized);
}

// Old cached metadata stores a boolean fusedCrossGroup in this word. Its
// producer used a different tail policy, even when no KV heads were fused.
namespace legacy {
FA950_TASK_INLINE uint32_t Min(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}
FA950_TASK_INLINE uint32_t Align16(uint32_t a)
{
    return CeilDiv(a, 16U) * 16U;
}

FA950_TASK_INLINE uint32_t LegacyHeadTile(uint32_t rows, uint32_t group, uint32_t qTile)
{
    uint32_t tile = rows == 0U ? 128U : 128U / rows;
    if (qTile < 128U && rows != 0U) {
        uint32_t cap = 64U / rows;
        tile = Min(tile, cap > 0U ? cap : 1U);
    }
    tile = Min(tile, group);
    return tile > 0U ? tile : 1U;
}

struct Shape {
    uint32_t fullBlocks, fullHeadTile, fullHeadTasks, fullTasks;
    uint32_t tailRows, tailHeadTile, tailHeadTasks, totalTasks;
};

FA950_TASK_INLINE uint32_t HeadTasks(uint32_t heads, uint32_t group, uint32_t tile)
{
    // tile >= group merges whole KV groups (or several of them) into one task, so
    // every task owns `tile` consecutive heads and the group arithmetic drops
    // out. This also keeps the per-task decode free of the extra divisions on the
    // single-KV-head-tile path.
    return tile >= group ? CeilDiv(heads, tile) : (heads / group) * CeilDiv(group, tile);
}

FA950_TASK_INLINE Shape MakeShape(uint32_t q, uint32_t heads, uint32_t kvHeads, uint32_t qTile, uint32_t batch,
                                  uint32_t cores, bool fixedLayout, bool quantized = false, bool allowCrossGroup = true,
                                  bool tinyKv = false)
{
    const uint32_t group = heads / kvHeads;
    Shape s{};
    s.fullBlocks = quantized ? CeilDiv(q, qTile) : q / qTile;
    s.fullHeadTile = quantized ? LegacyHeadTile(q, group, qTile) : 1U;
    s.fullHeadTasks = HeadTasks(heads, group, s.fullHeadTile);
    s.fullTasks = s.fullBlocks * s.fullHeadTasks;
    s.tailRows = quantized ? 0U : q % qTile;
    s.tailHeadTile = s.tailRows ? LegacyHeadTile(s.tailRows, group, qTile) : 1U;
    // On 950, serial segment GEMMs can outweigh vector fusion for a long-Q
    // tail. Keep cross-group fusion for short Q; GQA tails still merge within
    // their KV group. Cross-group fusion merges *distinct* KV heads, so for
    // MHA (group == 1) it only pays off when a task carries a single KV tile:
    // then the per-task fixed cost (offsets, mask setup, task bookkeeping) is
    // what dominates, and merging heads cuts the task count instead of turning
    // a load-bound kernel into a slower serial-segment one (measured 0.73 ->
    // 1.02 ms for short-Q x long-KV MHA). Long-KV MHA keeps one head per task.
    if (s.tailRows && q < qTile && batch >= cores && allowCrossGroup && (group > 1U || tinyKv)) {
        // Each KV segment has its own 16-row-aligned Q/P storage. Effective
        // rows remain compact in UB; both AIVs are bounded by 64 state rows.
        const uint32_t groups = Min(kvHeads, qTile / Align16(s.tailRows * group));
        if (groups > 1U) {
            // Task size trades per-task fixed cost against last-wave fill: a
            // task always reads every KV head it owns exactly once, so tile
            // granularity changes nothing but quantisation. Walk from the
            // largest tile the 128-row budget allows down to one KV group and
            // keep the first size whose launch fills at least 90% of the slots.
            // Ragged tiles (heads not a multiple of the tile) are skipped: the
            // short last task leaves its core idle for a whole wave.
            const uint32_t maxGroups = CeilDiv(kvHeads, CeilDiv(kvHeads, groups));
            uint32_t tile = group;
            for (uint32_t k = maxGroups; k >= 1U; --k) {
                const uint32_t cand = k * group;
                if (k > 1U && heads % cand != 0U) {
                    continue;
                }
                const uint32_t tasks = batch * CeilDiv(heads, cand);
                const uint32_t waves = CeilDiv(tasks, cores);
                if (static_cast<uint64_t>(tasks) * 10U >= static_cast<uint64_t>(waves) * cores * 9U) {
                    tile = cand;
                    break;
                }
            }
            s.tailHeadTile = tile;
        }
    }
    s.tailHeadTasks = s.tailRows ? HeadTasks(heads, group, s.tailHeadTile) : 0U;
    if (fixedLayout && group == 1U && s.tailHeadTasks && s.fullTasks + s.tailHeadTasks <= cores + 2U) {
        s.tailHeadTile = Min(s.tailHeadTile, 2U);
        s.tailHeadTasks = HeadTasks(heads, group, s.tailHeadTile);
    }
    s.totalTasks = s.fullTasks + s.tailHeadTasks;
    return s;
}

} // namespace legacy

FA950_TASK_INLINE Shape DecodeShape(uint32_t q, uint32_t group, uint32_t kvHeads, uint32_t qTile,
                                    uint32_t encodedBudget, uint32_t batch, uint32_t cores, bool fixedLayout,
                                    bool tinyKv, bool allowOddHeadTile = true)
{
    if (encodedBudget > 1U) {
        return MakeShape(q, group, kvHeads, qTile, encodedBudget - 2U, allowOddHeadTile);
    }
    const auto s = legacy::MakeShape(q, group * kvHeads, kvHeads, qTile, batch, cores, fixedLayout, false,
                                     encodedBudget != 0U, tinyKv);
    return {s.fullBlocks, s.fullHeadTile, s.fullHeadTasks, s.fullTasks, s.tailHeadTile, s.totalTasks};
}

struct Task {
    uint32_t qTileIndex, firstHead, heads;
    uint32_t batch;
};

// Task walk over one batch, stateless in the tile index:
//   bit0 S_MAJOR: S-major order (head inner), head-major otherwise
//   bit1 SNAKE:   causal walk from the heaviest Q tile down, with odd waves reversed
//   bit2 CONTIGUOUS: dense unmasked prefill, per-core contiguous task ranges with heads fastest inside a range
//   bit3 LOCAL:  causal walk that keeps the head-major K/V stream (see TaskOrderMode)
constexpr uint32_t TASK_ORDER_S_MAJOR = 1U;
constexpr uint32_t TASK_ORDER_SNAKE = 2U;
constexpr uint32_t TASK_ORDER_CONTIGUOUS = 4U;
constexpr uint32_t TASK_ORDER_LOCAL = 8U;

constexpr uint64_t TASK_ORDER_HEAD_FAST_MAX_KV_BYTES = 128ULL << 20; // K+V of all batches and KV heads

constexpr uint64_t TASK_ORDER_HEAD_MAJOR_MAX_KV_BYTES = 4ULL << 20; // K+V per KV head
constexpr uint32_t TASK_ORDER_HEAD_MAJOR_MIN_Q_OVER_KV = 4U;

// maskType: 0 = none, 1 = causal, 2 = band.
FA950_TASK_INLINE uint32_t TaskOrderMode(uint32_t maskType, uint32_t maxQSeqlen, uint32_t maxKvSeqlen,
                                         uint32_t embeddingSize, uint32_t kvHeads = 0U, uint32_t qTile = 128U,
                                         uint32_t cores = 0U, uint32_t batch = 1U)
{
    if (maskType > 1U) {
        return 0U;
    }
    const uint64_t kvBytesPerHead = 4ULL * maxKvSeqlen * embeddingSize;
    const bool headMajor =
        kvBytesPerHead <= TASK_ORDER_HEAD_MAJOR_MAX_KV_BYTES &&
        static_cast<uint64_t>(maxQSeqlen) > static_cast<uint64_t>(TASK_ORDER_HEAD_MAJOR_MIN_Q_OVER_KV) * maxKvSeqlen;
    if (headMajor) {
        return 0U;
    }
    uint32_t mode = TASK_ORDER_S_MAJOR | (maskType == 1U ? TASK_ORDER_SNAKE : 0U);
    if (maskType == 1U && kvHeads != 0U && cores > 1U) {
        const uint64_t totalKvBytes = kvBytesPerHead * kvHeads * (batch == 0U ? 1U : batch);
        const uint32_t qTiles = qTile == 0U ? 1U : CeilDiv(maxQSeqlen, qTile);
        uint32_t width = (cores + qTiles / 2U) / qTiles;
        width = width < 1U ? 1U : (width > kvHeads ? kvHeads : width);
        const uint32_t waveHeads = cores < kvHeads ? cores : kvHeads;
        if (totalKvBytes >= TASK_ORDER_HEAD_FAST_MAX_KV_BYTES && (cores % kvHeads) != 0U && waveHeads > width) {
            mode |= TASK_ORDER_LOCAL;
        }
    }
    return mode;
}

// One div/mod pair serves both walks: the stride is the fast axis of the chosen
// order (head-major: heads per Q tile, S-major: Q tiles per head) and the two
// quotients are swapped instead of dividing twice.
FA950_TASK_INLINE Task Decode(const Shape& shape, uint32_t index, uint32_t group, uint32_t kvHeads,
                              uint32_t orderMode = 0U, uint32_t cores = 0U, uint32_t batchIndex = 0U,
                              uint32_t batchCount = 1U)
{
    bool tail = batchCount == 1U && index >= shape.fullTasks;
    uint32_t headIndex = 0U;
    uint32_t qTileIndex = 0U;
    uint32_t batch = batchIndex;
    if (tail) {
        headIndex = index - shape.fullTasks;
        qTileIndex = shape.fullBlocks;
    } else if (shape.fullTasks < cores && cores > 1U && shape.fullBlocks > 1U && group == 1U &&
               (orderMode & (TASK_ORDER_SNAKE | TASK_ORDER_LOCAL)) != 0U) {
        // MHA below one wave: keep the S-major ascending walk (direction flipped
        // on odd batches). With so few tasks per batch the descending walks
        // concentrate the heavy tiles on the first cores of a wave and the light
        // ones on the cores that straddle into the next batch; measured -0.10
        // speedup on 2198/2637/2826 (fullTasks 16/16/24 on 28 cores).
        headIndex = index / shape.fullBlocks;
        qTileIndex = index - headIndex * shape.fullBlocks;
        if ((batchIndex & 1U) != 0U) {
            qTileIndex = shape.fullBlocks - 1U - qTileIndex;
        }
    } else if ((orderMode & TASK_ORDER_LOCAL) != 0U && cores > 1U && shape.fullBlocks > 1U) {
        // LOCAL: longest-Q-first walk that keeps each wave's K/V in a small
        // head slab. Tasks are grouped into slabs of W = round(cores/fullBlocks)
        // head tasks (about one wave worth of q tiles per head), and inside a
        // slab the heads are the fast axis with q tiles descending. A wave then
        // covers ~fullBlocks*W tasks over W heads instead of min(cores, heads)
        // heads, so the K/V read of a head stays resident across the q tiles of
        // the same wave while the triangular work per core stays balanced.
        // Odd-wave lane mirroring pairs a heavy q tile with a light one, exactly
        // as in SNAKE.
        uint32_t p = index;
        const uint32_t wave = p / cores;
        const uint32_t lane = p - wave * cores;
        if ((wave & 1U) != 0U && (wave + 1U) * cores <= shape.fullTasks) {
            p = wave * cores + (cores - 1U - lane);
        }
        const uint32_t fullBlocks = shape.fullBlocks;
        const uint32_t headTasks = shape.fullHeadTasks;
        uint32_t width = (cores + fullBlocks / 2U) / fullBlocks;
        if (width < 1U) {
            width = 1U;
        }
        if (width > headTasks) {
            width = headTasks;
        }
        const uint32_t slabSize = fullBlocks * width;
        const uint32_t fullSlabs = headTasks / width;
        const uint32_t fullTasks = fullSlabs * slabSize;
        if (p < fullTasks) {
            const uint32_t slab = p / slabSize;
            const uint32_t inSlab = p - slab * slabSize;
            qTileIndex = fullBlocks - 1U - inSlab / width;
            headIndex = slab * width + inSlab % width;
        } else {
            const uint32_t rem = p - fullTasks;
            const uint32_t firstHead = fullSlabs * width;
            const uint32_t remHeads = headTasks - firstHead;
            if (remHeads != 0U) {
                qTileIndex = fullBlocks - 1U - rem / remHeads;
                headIndex = firstHead + rem % remHeads;
            }
        }
        // fullTasks < cores: alternate Q-tile direction across adjacent batches.
        if (shape.fullTasks < cores && (batchIndex & 1U) != 0U) {
            qTileIndex = fullBlocks - 1U - qTileIndex;
        }
    } else if ((orderMode & TASK_ORDER_SNAKE) != 0U && cores > 1U && shape.fullBlocks > 1U) {
        // SNAKE (causal/work-skewed walks): hand the heaviest Q tiles out first.
        // Walking qTile descending with the head-task index fastest makes the
        // round-robin launch (taskIdx = core + k*cores) a longest-processing-
        // time-first walk: every full wave holds one descending rank per core.
        //
        // fullTasks >= cores: the round-robin launch spans batches, so a batch
        // boundary lands in the middle of a core wave. The old per-batch lane
        // mirroring assumed every batch started on core 0, so with a non-multiple
        // batch size (e.g. 32 tasks on 28 cores, batch 2) the heavy ranks of
        // batch 1 landed on the same cores that already owned batch 0's heavy
        // ranks (measured core work 64 vs 37.7 average). Rank the slots by the
        // core they actually land on: the slot's global position is
        // batchIndex*fullTasks + index, its core is that position % cores and
        // its layer is index / cores (a slot's position inside its core is
        // index % cores). Directions alternate per layer and per batch so each
        // core pairs a heavy layer with a light one both inside one batch and
        // across adjacent batches; the partial last layer keeps its own order.
        // On 28 cores / fullTasks 32 this cuts the worst core from 64 to 41
        // (average 37.7); shapes whose batch fits a core multiple are unchanged.
        //
        // fullTasks < cores: keep the plain lane walk (one partial wave), with
        // the Q-tile direction flipped on odd batches as before.
        uint32_t p = index;
        if (shape.fullTasks >= cores) {
            const uint32_t layers = shape.fullTasks / cores;
            const uint32_t rem = shape.fullTasks - layers * cores;
            const uint32_t layer = index / cores;
            const uint32_t lane = index - layer * cores;
            const bool reverse = ((layer + batchIndex) & 1U) != 0U;
            if (layer < layers) {
                const uint32_t shift = (batchIndex % cores) * rem % cores;
                const uint32_t core = (shift + lane) % cores;
                const uint32_t pos = reverse ? cores - 1U - core : core;
                p = layer * cores + pos;
            } else {
                // Partial last layer: only the rem slots with lane in [0, rem)
                // exist. Run it in reverse so its heaviest rank pairs with the
                // core that just took the heaviest full layer.
                const uint32_t pos = rem - 1U - lane;
                p = layer * cores + pos;
            }
        } else {
            const uint32_t wave = p / cores;
            const uint32_t lane = p - wave * cores;
            if ((wave & 1U) != 0U && (wave + 1U) * cores <= shape.fullTasks) {
                p = wave * cores + (cores - 1U - lane);
            }
        }
        headIndex = p % shape.fullHeadTasks;
        qTileIndex = shape.fullBlocks - 1U - p / shape.fullHeadTasks;
        // fullTasks < cores: alternate Q-tile direction across adjacent batches.
        if (shape.fullTasks < cores && (batchIndex & 1U) != 0U) {
            qTileIndex = shape.fullBlocks - 1U - qTileIndex;
        }
    } else {
        const bool qFirst = (orderMode & TASK_ORDER_S_MAJOR) != 0U && shape.fullBlocks > 1U;
        const uint32_t stride = qFirst ? shape.fullBlocks : shape.fullHeadTasks;
        const uint32_t major = index / stride;
        const uint32_t minor = index - major * stride;
        headIndex = qFirst ? major : minor;
        qTileIndex = qFirst ? minor : major;
    }
    const uint32_t tile = tail ? shape.headsPerTailTask : shape.headsPerFullTask;
    if (tile > group) {
        const uint32_t first = headIndex * tile;
        const uint32_t remaining = kvHeads * group - first;
        return {qTileIndex, first, remaining < tile ? remaining : tile, batch};
    }
    const uint32_t tasksPerGroup = CeilDiv(group, tile);
    const uint32_t offset = headIndex % tasksPerGroup * tile;
    const uint32_t remaining = group - offset;
    return {qTileIndex, headIndex / tasksPerGroup * group + offset, remaining < tile ? remaining : tile, batch};
}
} // namespace fa950_task

#undef FA950_TASK_INLINE
