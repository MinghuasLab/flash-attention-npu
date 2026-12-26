/*
 * Copyright (c) 2026, Minghua Shen.
 */
#pragma once
#include <cstdint>

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#define FA950_TASK_INLINE __forceinline__[host, aicore]
#else
#define FA950_TASK_INLINE inline
#endif

namespace fa950_task {
FA950_TASK_INLINE uint32_t Min(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}
FA950_TASK_INLINE uint32_t CeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1U) / b;
}
FA950_TASK_INLINE uint32_t Align16(uint32_t a)
{
    return CeilDiv(a, 16U) * 16U;
}

FA950_TASK_INLINE uint32_t LegacyHeadTile(uint32_t rows, uint32_t group, uint32_t qTile)
{
    uint32_t tile = rows == 0U ? 128U : (128U / rows) / 2U * 2U;
    if (qTile < 128U && rows != 0U) {
        uint32_t cap = 64U / rows;
        tile = Min(tile, cap > 0U ? cap : 1U);
    }
    tile = Min(tile, group);
    if (tile > 2U)
        tile = tile / 2U * 2U;
    return tile > 0U ? tile : 1U;
}

// Use wider head tiles for small-Q decode to avoid repeating a full KV sweep
// for every query head. Odd tiles are useful only for a one-row decode when
// they do not increase the number of head tasks.
FA950_TASK_INLINE uint32_t HeadTile(uint32_t rows, uint32_t group, uint32_t qTile, bool allowOddHeadTile)
{
    uint32_t tile = rows == 0U ? 128U : (128U / rows) / 2U * 2U;
    if (qTile < 128U && rows != 0U) {
        const uint32_t capacity = qTile / rows;
        tile = Min(tile, capacity);
    }
    tile = Min(tile, group);
    if (tile > 2U) {
        const uint32_t even = tile / 2U * 2U;
        if (rows == 1U && allowOddHeadTile) {
            if (CeilDiv(group, tile) >= CeilDiv(group, even)) {
                tile = even;
            }
        } else {
            tile = even;
        }
    }
    return tile > 0U ? tile : 1U;
}

struct Task {
    uint32_t qStart, qRows, headStart, heads;
};

struct Shape {
    uint32_t fullBlocks, fullHeadTile, fullHeadTasks, fullTasks;
    uint32_t tailRows, tailHeadTile, tailHeadTasks, totalTasks;
};

// Task walk order flags shared by host tiling, AICPU metadata and the AICore loop.
//   bit0 S_MAJOR: S-major order (head inner), head-major otherwise
//   bit1 SNAKE:   causal walk from the heaviest Q tile down, with odd waves reversed
//   bit2 CONTIGUOUS: dense unmasked prefill, per-core contiguous task ranges with heads fastest inside a range
constexpr uint32_t TASK_ORDER_S_MAJOR = 1U;
constexpr uint32_t TASK_ORDER_SNAKE = 2U;
constexpr uint32_t TASK_ORDER_CONTIGUOUS = 4U;
constexpr uint64_t TASK_ORDER_HEAD_MAJOR_MAX_KV_BYTES = 4ULL << 20;
constexpr uint32_t TASK_ORDER_HEAD_MAJOR_MIN_Q_OVER_KV = 4U;

FA950_TASK_INLINE uint32_t TaskOrderMode(uint32_t maskType, uint32_t maxQSeqlen, uint32_t maxKvSeqlen,
                                         uint32_t embeddingSize)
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
    return TASK_ORDER_S_MAJOR | (maskType == 1U ? TASK_ORDER_SNAKE : 0U);
}

FA950_TASK_INLINE uint32_t HeadTasks(uint32_t heads, uint32_t group, uint32_t tile)
{
    return tile > group ? CeilDiv(heads, tile) : (heads / group) * CeilDiv(group, tile);
}

FA950_TASK_INLINE Shape MakeShape(uint32_t q, uint32_t heads, uint32_t kvHeads, uint32_t qTile, uint32_t batch,
                                  uint32_t cores, bool fixedLayout, bool quantized = false, bool allowCrossGroup = true,
                                  bool tinyKv = false)
{
    const uint32_t group = heads / kvHeads;
    Shape s{};
    s.fullBlocks = quantized ? CeilDiv(q, qTile) : q / qTile;
    s.fullHeadTile = quantized ? LegacyHeadTile(q, group, qTile) : HeadTile(q, group, qTile, true);
    s.fullHeadTasks = HeadTasks(heads, group, s.fullHeadTile);
    s.fullTasks = s.fullBlocks * s.fullHeadTasks;
    s.tailRows = quantized ? 0U : q % qTile;
    s.tailHeadTile =
        s.tailRows ? (quantized ? LegacyHeadTile(s.tailRows, group, qTile) : HeadTile(s.tailRows, group, qTile, true))
                   : 1U;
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

FA950_TASK_INLINE Shape FdShape(uint32_t q, uint32_t heads, uint32_t kvHeads, uint32_t qTile, bool quantized)
{
    // Each split reads one KV head. Keep the base grid independent of the active core count.
    return MakeShape(q, heads, kvHeads, qTile, 1U, 1U, false, quantized, false);
}

FA950_TASK_INLINE Task Decode(const Shape& s, uint32_t index, uint32_t q, uint32_t heads, uint32_t kvHeads,
                              uint32_t qTile, uint32_t orderMode = 0U, uint32_t cores = 0U, uint32_t batchIndex = 0U)
{
    const uint32_t group = heads / kvHeads;
    const bool tail = index >= s.fullTasks;
    const uint32_t tile = tail ? s.tailHeadTile : s.fullHeadTile;
    uint32_t headTask = 0U;
    uint32_t qBlock = 0U;
    if (tail) {
        headTask = index - s.fullTasks;
        qBlock = s.fullBlocks;
    } else if ((orderMode & TASK_ORDER_SNAKE) != 0U && cores > 1U && s.fullBlocks > 1U) {
        // Causal tasks cost one extra KV tile per Q-tile step, so walk Q tiles from the
        // heaviest down and reverse the lane order on odd waves. Every core gets one task
        // per wave (index % cores), so pairing a light wave with a heavy one evens the
        // per-core total; waves that straddle the task count are left in order.
        uint32_t p = index;
        const uint32_t wave = p / cores;
        if ((wave + 1U) * cores <= s.fullTasks) {
            const uint32_t lane = p - wave * cores;
            p = wave * cores + ((wave & 1U) != 0U ? (cores - 1U - lane) : lane);
        }
        // fullTasks < cores: alternate Q-tile direction per batch so adjacent batches balance load.
        const uint32_t qStep = p / s.fullHeadTasks;
        const bool reverse = s.fullTasks < cores ? (batchIndex & 1U) != 0U : true;
        qBlock = reverse ? s.fullBlocks - 1U - qStep : qStep;
        headTask = p % s.fullHeadTasks;
    } else {
        const bool qFirst = (orderMode & TASK_ORDER_S_MAJOR) != 0U && s.fullBlocks > 1U;
        headTask = qFirst ? index / s.fullBlocks : index % s.fullHeadTasks;
        qBlock = qFirst ? index % s.fullBlocks : index / s.fullHeadTasks;
    }
    Task t{};
    t.qStart = qBlock * qTile;
    t.qRows = Min(qTile, q - t.qStart);
    if (tile > group) {
        t.headStart = headTask * tile;
        t.heads = Min(tile, heads - t.headStart);
    } else {
        const uint32_t perGroup = CeilDiv(group, tile);
        const uint32_t inGroup = headTask % perGroup * tile;
        t.headStart = headTask / perGroup * group + inGroup;
        t.heads = Min(tile, group - inGroup);
    }
    return t;
}
} // namespace fa950_task
#undef FA950_TASK_INLINE
