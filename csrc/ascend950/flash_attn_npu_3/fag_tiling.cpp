#include <array>
#include <vector>
// Copyright (c) 2026, Minghua Shen.

// Ascend950-specific host tiling and workspace calculation for FA v3 bwd.

#ifndef FAG_TILING_950_CPP_H
#define FAG_TILING_950_CPP_H

#include "fag_tiling_abi.h"
#include "fag_ub_layout.hpp"
#include "fag_cast_ub_plan.hpp"
#include "fag_det_schedule_host.hpp"
#include "fag_causal_columns_host.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>

namespace FAGTiling950 {
namespace {

constexpr uint64_t FP32_BYTES = sizeof(float);
constexpr uint64_t FP32_ROW_ALIGN = 8; // 32B alignment in float elements

uint64_t RoundUpU64(uint64_t value, uint64_t align)
{
    return (value + align - 1) / align * align;
}

uint64_t CeilDivU64(uint64_t value, uint64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

// A seven-core cohort handles two KV heads. Every cohort repeats the same
// collision-free row/column schedule; only the head base changes on device.
void PlanShortPairs(FAGTilingData& t, bool causal, uint32_t cores)
{
    struct Tile {
        int head, col, row;
    };
    static constexpr Tile triangles[7][3] = {{{0, 0, 1}, {0, 0, 0}, {0, 0, 2}}, {{0, 1, 2}, {0, 1, 3}, {0, 1, 1}},
                                             {{0, 2, 3}, {0, 2, 2}, {0, 3, 3}}, {{1, 0, 2}, {1, 0, 0}, {1, 0, 3}},
                                             {{1, 1, 3}, {1, 1, 2}, {1, 1, 1}}, {{1, 3, 3}, {1, 2, 3}, {1, 2, 2}},
                                             {{0, 0, 3}, {1, 0, 1}, {-1, 0, 0}}};
    // Cuts bound the number of tasks per lane. Rotations separate simultaneous
    // dQ writers while preserving a contiguous run of each KV column.
    constexpr int cuts4[] = {0, 18, 37, 56, 74, 93, 112, 128}, cuts8[] = {0, 73, 146, 220, 293, 366, 438, 512};
    constexpr int rotations4[] = {0, 10, 15, 0, 13, 15, 0, 1};
    constexpr int rotations8[] = {1, 30, 31, 30, 30, 30, 30, 29, 0, 30, 31, 30, 31, 30, 0, 29};
    const int tiles = t.qSeqlen / 128, rounds = causal ? 12 : (8 * tiles * tiles + 6) / 7;
    const int* cuts = tiles == 4 ? cuts4 : cuts8;
    const int* rotations = tiles == 4 ? rotations4 : rotations8;
    for (int lane = 0; lane < 7; ++lane) {
        for (int step = 0; step < rounds; ++step) {
            auto& entry = t.columnPlan[lane][step];
            entry = 0;
            Tile x{};
            int group;
            if (causal) {
                x = triangles[lane][step / 4];
                if (x.head < 0)
                    continue;
                group = (step + x.col) % 4;
            } else {
                const int id = cuts[lane] + step;
                if (id >= cuts[lane + 1])
                    continue;
                const int column = id / (4 * tiles), query = (id + rotations[column]) % (4 * tiles);
                group = tiles == 4 ? query % 4 : query / tiles;
                x = {column / tiles, column % tiles, tiles == 4 ? query / 4 : query % tiles};
            }
            entry = PairTile::Valid | (x.head << 8) | (x.col << 5) | (group << 3) | x.row;
        }
    }
    // Track the owner of each dQ row and each flushed dK/dV column. A change
    // of owner starts a new cross-core epoch. Same-owner revisits use a FIX fence.
    std::array<int, 80> owners;
    owners.fill(-1);
    std::array<bool, 80> written{};
    unsigned epoch = 0;
    for (int step = 0; step < rounds; ++step) {
        std::array<int, 80> writers;
        writers.fill(-1);
        for (int lane = 0; lane < 7; ++lane) {
            auto& e = t.columnPlan[lane][step];
            if (!(e & PairTile::Valid))
                continue;
            const int head = (e >> 8) & 1, col = (e >> 5) & 7, query = head * 32 + (e & 31);
            writers[query] = lane;
            const bool flush = step + 1 == rounds || ((e ^ t.columnPlan[lane][step + 1]) & PairTile::ColumnKey) != 0;
            const int kv = 64 + head * 8 + col;
            if (flush)
                writers[kv] = lane;
            if (!flush || owners[kv] < 0)
                e |= (owners[query] < 0 ? 2U : 1U) << PairTile::WaitShift;
        }
        bool sync = false;
        for (size_t i = 0; i < writers.size(); ++i)
            sync |= writers[i] >= 0 && owners[i] >= 0 && writers[i] != owners[i];
        t.tndPrefix[step] = sync ? 1 + (epoch++ & 1) : 0;
        if (sync)
            owners.fill(-1);
        for (size_t i = 0; i < writers.size(); ++i) {
            const int lane = writers[i];
            if (lane < 0)
                continue;
            auto& entry = t.columnPlan[lane][step];
            if (owners[i] == lane)
                entry |= PairTile::LocalFence;
            if (!written[i])
                entry |= i < 64 ? PairTile::FirstDq : PairTile::FirstKv;
            owners[i] = lane;
            written[i] = true;
        }
    }
    t.detKind = fag_det_host::KIND_SHORT_PAIR;
    t.detDenseFirst = 0;
    t.detMaxRound = rounds;
    t.usedCoreNum = cores;
    t.detBufNum = 1;
    t.detPrivDkv = 0;
}

// The existing greedy assignment is a fallback. For a small number of
// distinct full-mask column lengths, search for a packing at the lower bound.
template <typename Column>
void TryTightFullColumnPacking(const Column* columns, size_t count, uint32_t coreCount, uint32_t totalTasks,
                               uint8_t* owners)
{
    constexpr size_t maxShapes = 4;
    constexpr size_t maxPatterns = 4096;
    constexpr uint32_t searchBudget = 2048;
    const uint32_t capacity = static_cast<uint32_t>(CeilDivU64(totalTasks, coreCount));
    if (capacity > 64U || columns[0].tasks > capacity || columns[count - 1].tasks < 4U) {
        return;
    }

    using Counts = std::array<uint16_t, maxShapes>;
    Counts remaining{};
    std::array<uint32_t, maxShapes> weights{};
    std::array<size_t, maxShapes> nextColumn{};
    size_t shapes = 0;
    for (size_t i = 0; i < count; ++i) {
        if (i == 0 || columns[i].tasks != columns[i - 1].tasks) {
            if (shapes == maxShapes) {
                return;
            }
            weights[shapes] = columns[i].tasks;
            nextColumn[shapes++] = i;
        }
        ++remaining[shapes - 1];
    }

    struct Pattern {
        Counts counts;
        uint32_t load;
    };
    std::vector<Pattern> patterns;
    Counts pattern{};
    const auto enumerate = [&](auto& self, size_t shape, uint32_t load) -> void {
        if (patterns.size() == maxPatterns) {
            return;
        }
        if (shape == shapes) {
            if (load > 0) {
                patterns.push_back({pattern, load});
            }
            return;
        }
        const uint32_t limit = std::min<uint32_t>(remaining[shape], (capacity - load) / weights[shape]);
        for (uint32_t n = 0; n <= limit; ++n) {
            pattern[shape] = static_cast<uint16_t>(n);
            self(self, shape + 1, load + n * weights[shape]);
        }
    };
    enumerate(enumerate, 0, 0);
    if (patterns.size() == maxPatterns) {
        return;
    }
    std::stable_sort(patterns.begin(), patterns.end(),
                     [](const Pattern& a, const Pattern& b) { return a.load > b.load; });

    Counts chosen[LEGACY_VARLEN_CORES] = {};
    uint32_t searches = 0;
    const auto pack = [&](auto& self, uint32_t core, uint32_t todo) -> bool {
        if (todo == 0) {
            return true;
        }
        if (core == coreCount || todo > capacity * (coreCount - core) || searches++ >= searchBudget) {
            return false;
        }
        const size_t largest =
            std::find_if(remaining.begin(), remaining.end(), [](uint16_t n) { return n != 0; }) - remaining.begin();
        const uint32_t roomAfterCore = capacity * (coreCount - core - 1);
        for (const auto& candidate : patterns) {
            if (candidate.load + roomAfterCore < todo) {
                break;
            }
            if (candidate.counts[largest] == 0) {
                continue;
            }
            bool fits = true;
            for (size_t i = 0; i < shapes; ++i) {
                fits &= candidate.counts[i] <= remaining[i];
            }
            if (!fits) {
                continue;
            }
            for (size_t i = 0; i < shapes; ++i) {
                remaining[i] -= candidate.counts[i];
            }
            if (self(self, core + 1, todo - candidate.load)) {
                chosen[core] = candidate.counts;
                return true;
            }
            for (size_t i = 0; i < shapes; ++i) {
                remaining[i] += candidate.counts[i];
            }
        }
        return false;
    };
    if (!pack(pack, 0, totalTasks)) {
        return;
    }

    for (uint32_t core = 0; core < coreCount; ++core) {
        for (size_t shape = 0; shape < shapes; ++shape) {
            for (uint16_t i = 0; i < chosen[core][shape]; ++i) {
                owners[nextColumn[shape]++] = static_cast<uint8_t>(core);
            }
        }
    }
}

// Divide eight Q heads into two sets of four. A set can own a KV head (GQA) or half of one (MQA).
// The existing two-segment decoder accumulates both dK/dV contributions in FP32.
bool PlanDenseGrouped(const FAGInfo& info, FAGTilingData& t)
{
    if (info.deterministic || info.hasUsedLengths || info.softcapValue != 0 ||
        (info.layout != Layout::TND && info.layout != Layout::BSND) || info.maskType != MaskType::NO_MASK ||
        !((info.kvHeadNum == 1 && t.groupSize == 8) || (info.kvHeadNum == 2 && t.groupSize == 4 && info.batch == 2 &&
                                                        (info.qSeqlen % 128 != 0 || info.layout == Layout::BSND))) ||
        info.qkHeadDim != 128 || info.vHeadDim != 128 || info.qSeqlen != info.kvSeqlen || info.qSeqlen < 1024 ||
        t.qTile != 128 || t.kvTile != 128 || t.usedCoreNum > LEGACY_VARLEN_CORES || info.batch == 0 ||
        info.batch > LEGACY_VARLEN_HEADS / 2 || t.usedCoreNum != LEGACY_VARLEN_CORES) {
        return false;
    }
    const uint64_t cols = CeilDivU64(info.qSeqlen, t.kvTile);
    // One full wave of half-head segments, optionally followed by a short tail per batch.
    const uint64_t fullCols = info.qSeqlen / t.kvTile;
    if (cols > LEGACY_VARLEN_COLUMNS || 2 * fullCols * info.batch != t.usedCoreNum ||
        info.qSeqlen % t.kvTile > t.kvTile / 16) {
        return false;
    }
    if (info.layout == Layout::TND) {
        for (uint32_t b = 0; b < info.batch; ++b) {
            if (!info.actualSeqQ || !info.actualSeqKv || info.actualSeqQ[b] != info.qSeqlen ||
                info.actualSeqKv[b] != info.kvSeqlen) {
                return false;
            }
        }
    }
    // Each core owns one full column segment. Mark the short final column
    // on every owner of that segment; the device partitions its Q rows/heads.
    for (uint32_t j = 0; j < fullCols; ++j) {
        for (uint32_t h = 0; h < 2 * info.batch; ++h) {
            const uint32_t lane = (j * 2 * info.batch + h) % t.usedCoreNum;
            t.legacyVarlenColumns[lane][h] |= 1U << j;
            if (cols > fullCols) {
                t.legacyVarlenColumns[lane][h] |= 1U << fullCols;
            }
        }
    }
    // Schedule 3 keeps full KV columns exclusive but shares the last column.
    t.legacyVarlenSchedule = info.kvHeadNum == 1 ? 2U : 3U;
    return true;
}

void PlanLegacyVarlenColumns(const FAGInfo& info, FAGTilingData& tiling)
{
    const bool shortWide = info.qkHeadDim == 192 && info.vHeadDim == 192 && info.qSeqlen <= 256;
    if (info.layout != Layout::TND || info.hasUsedLengths || info.actualSeqQ == nullptr ||
        info.actualSeqKv == nullptr || tiling.usedCoreNum > LEGACY_VARLEN_CORES ||
        info.batch * info.kvHeadNum > LEGACY_VARLEN_HEADS || tiling.qTile != tiling.kvTile ||
        (!shortWide && (info.qkHeadDim > 128 || info.vHeadDim > 128)) ||
        (info.maskType != MaskType::NO_MASK && info.maskType != MaskType::CAUSAL)) {
        return;
    }

    const bool causal = info.maskType == MaskType::CAUSAL;
    bool mixed = false;
    uint32_t columnsPerHead = 0;
    for (uint64_t b = 0; b < info.batch; ++b) {
        const int64_t length = info.actualSeqQ[b];
        if (length <= 0 || length != info.actualSeqKv[b] || length % tiling.qTile != 0 ||
            static_cast<uint64_t>(length) / tiling.qTile > LEGACY_VARLEN_COLUMNS) {
            return;
        }
        mixed |= length != info.actualSeqQ[0];
        columnsPerHead += static_cast<uint32_t>(length) / tiling.qTile;
    }
    const uint64_t groups = info.qHeadNum / info.kvHeadNum;
    const bool splitSmallGqa = !shortWide && !mixed && causal && info.actualSeqQ[0] == 4 * tiling.qTile &&
                               groups >= 4 && groups % 2 == 0 &&
                               info.batch * info.kvHeadNum * 2 <= LEGACY_VARLEN_HEADS &&
                               info.batch * info.kvHeadNum * 2 * 4 >= tiling.usedCoreNum &&
                               info.batch * info.kvHeadNum * 4 <= tiling.usedCoreNum;
    const bool splitWide = shortWide && groups >= 2 && groups % 2 == 0 &&
                           info.batch * info.kvHeadNum * 2 <= LEGACY_VARLEN_HEADS &&
                           columnsPerHead * info.kvHeadNum < tiling.usedCoreNum &&
                           columnsPerHead * info.kvHeadNum * 2 >= tiling.usedCoreNum;
    const bool split = splitSmallGqa || splitWide;
    if (!split && (!mixed || shortWide)) {
        return;
    }
    const uint32_t segments = split ? 2U : 1U;
    const uint32_t logicalHeads = static_cast<uint32_t>(info.kvHeadNum) * segments;

    struct Column {
        uint32_t head;
        uint32_t index;
        uint32_t tasks;
    };
    Column columns[LEGACY_VARLEN_HEADS * LEGACY_VARLEN_COLUMNS];
    size_t count = 0;
    for (uint32_t b = 0; b < info.batch; ++b) {
        const uint32_t tiles = static_cast<uint32_t>(info.actualSeqQ[b]) / tiling.qTile;
        for (uint32_t head = 0; head < logicalHeads; ++head) {
            for (uint32_t column = 0; column < tiles; ++column) {
                columns[count++] = {b * logicalHeads + head, column, causal ? tiles - column : tiles};
            }
        }
    }
    std::stable_sort(columns, columns + count, [](const Column& a, const Column& b) { return a.tasks > b.tasks; });
    uint32_t tasks[LEGACY_VARLEN_CORES] = {};
    uint8_t owners[LEGACY_VARLEN_HEADS * LEGACY_VARLEN_COLUMNS];
    uint32_t totalTasks = 0;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t core = static_cast<uint32_t>(std::min_element(tasks, tasks + tiling.usedCoreNum) - tasks);
        tasks[core] += columns[i].tasks;
        owners[i] = static_cast<uint8_t>(core);
        totalTasks += columns[i].tasks;
    }

    // Full columns from shorter batches can pack into the slack left by
    // long columns. Try tight capacities before accepting the greedy peak.
    if (!causal) {
        const uint32_t peak = *std::max_element(tasks, tasks + tiling.usedCoreNum);
        const uint32_t minimum = static_cast<uint32_t>(CeilDivU64(totalTasks, tiling.usedCoreNum));
        for (uint32_t capacity = std::max(minimum, columns[0].tasks); capacity < peak; ++capacity) {
            uint32_t load[LEGACY_VARLEN_CORES] = {};
            uint8_t packed[LEGACY_VARLEN_HEADS * LEGACY_VARLEN_COLUMNS];
            size_t i = 0;
            for (; i < count; ++i) {
                uint32_t core = 0;
                while (core < tiling.usedCoreNum && load[core] + columns[i].tasks > capacity) {
                    ++core;
                }
                if (core == tiling.usedCoreNum) {
                    break;
                }
                load[core] += columns[i].tasks;
                packed[i] = static_cast<uint8_t>(core);
            }
            if (i == count) {
                std::copy_n(packed, count, owners);
                break;
            }
        }
    }
    if (!causal && mixed && groups > 1 && !split) {
        uint32_t peakLoads[LEGACY_VARLEN_CORES] = {};
        for (size_t i = 0; i < count; ++i) {
            peakLoads[owners[i]] += columns[i].tasks;
        }
        const auto currentPeak = *std::max_element(peakLoads, peakLoads + tiling.usedCoreNum);
        if (currentPeak > CeilDivU64(totalTasks, tiling.usedCoreNum)) {
            TryTightFullColumnPacking(columns, count, tiling.usedCoreNum, totalTasks, owners);
        }
    }
    for (size_t i = 0; i < count; ++i) {
        const Column& column = columns[i];
        tiling.legacyVarlenColumns[owners[i]][column.head] |= 1U << column.index;
    }
    tiling.legacyVarlenSchedule = segments;
}

void PlanColumnTasks(const FAGInfo& info, FAGTilingData& tiling, bool staggerBatches)
{
    const bool causal = info.maskType == MaskType::CAUSAL;
    if (info.layout != Layout::TND || (!causal && info.maskType != MaskType::NO_MASK) ||
        (info.deterministic && info.detSchedule != static_cast<uint32_t>(DetSchedule::HEAD_OWNED)) ||
        info.softcapValue != 0 || info.hasUsedLengths || info.actualSeqQ == nullptr || info.actualSeqKv == nullptr ||
        info.qkHeadDim != 128 || info.vHeadDim != 128 || tiling.qTile != 128 || tiling.kvTile != 128 ||
        tiling.usedCoreNum == 0 || tiling.usedCoreNum > LEGACY_VARLEN_CORES || info.kvHeadNum > 8U) {
        return;
    }
    const bool encoder = !causal && tiling.groupSize == 1 && info.batch >= 64 && info.batch <= 512 &&
                         info.qSeqlen > 128 && info.qSeqlen <= 384 && tiling.legacyVarlenSchedule == 0;
    const bool split = causal && tiling.legacyVarlenSchedule == 2U;
    const uint32_t logicalHeads = static_cast<uint32_t>(info.kvHeadNum) * (split ? 2U : 1U);
    const bool gqa =
        tiling.groupSize > 1 && info.batch <= 32 && logicalHeads <= 8 && (tiling.legacyVarlenSchedule == 1U || split);
    if (!encoder && !gqa) {
        return;
    }
    uint64_t packed = 0;
    for (uint64_t b = 0; b < info.batch; ++b) {
        const int64_t length = info.actualSeqQ[b];
        if (length <= 0 || length != info.actualSeqKv[b]) {
            return;
        }
        const uint64_t cols = CeilDivU64(static_cast<uint64_t>(length), 128);
        if (encoder && (cols > 8 || cols * info.kvHeadNum > tiling.usedCoreNum)) {
            return;
        }
        packed += static_cast<uint64_t>(length);
    }
    if (packed != info.totalQ || packed != info.totalKv) {
        return;
    }
    uint32_t scheduledWork[LEGACY_VARLEN_CORES] = {};
    for (uint32_t b = 0; b < info.batch; ++b) {
        const auto cols = static_cast<uint32_t>(CeilDivU64(info.actualSeqQ[b], 128));
        for (uint32_t head = 0; head < logicalHeads; ++head) {
            uint32_t headOwner = 0;
            if (encoder) {
                headOwner = static_cast<uint32_t>(std::min_element(scheduledWork, scheduledWork + tiling.usedCoreNum) -
                                                  scheduledWork);
                scheduledWork[headOwner] += cols * cols;
            }
            for (uint32_t col = 0; col < cols; ++col) {
                uint32_t core = headOwner;
                if (gqa) {
                    core = 0;
                    const uint32_t headId = b * logicalHeads + head;
                    while (core < tiling.usedCoreNum && (tiling.legacyVarlenColumns[core][headId] & (1U << col)) == 0) {
                        ++core;
                    }
                    if (core == tiling.usedCoreNum) {
                        return;
                    }
                }
                const uint16_t count = tiling.columnPlanCount[core];
                if (count == FAGTilingData::MAX_PLANNED_COLUMNS) {
                    return;
                }
                const uint32_t entry = encoder ? ((b << 6) | (head << 3) | col) : ((b << 8) | (head << 5) | col);
                tiling.columnPlan[core][count] = static_cast<uint16_t>(entry);
                tiling.columnPlanCount[core] = count + 1;
            }
        }
    }
    // Stagger starting batches to reduce simultaneous atomic dQ updates.
    if (staggerBatches && !encoder && !causal) {
        for (uint32_t core = 1; core < tiling.usedCoreNum; core += 2) {
            auto* begin = tiling.columnPlan[core];
            auto* end = begin + tiling.columnPlanCount[core];
            if (begin != end) {
                const auto split = std::find_if(
                    begin + 1, end, [batch = *begin >> 8U](uint16_t entry) { return (entry >> 8U) != batch; });
                if (split != end) {
                    std::rotate(begin, split, end);
                }
            }
        }
    }
    tiling.columnPlanKind = encoder ? 3U : (causal ? 4U : 2U);
}

// BN2S2 UB budget: the main pipeline owns two ping/pong halves and the dk/dv
// cast owns a chunked tail region (mirrors the kernel Init formula).
int64_t CheckBn2s2CastUb(FAGTilingData& tiling, const FAGInfo& info)
{
    const CastUbPlan plan = PlanBn2s2CastUb(tiling.qTile, tiling.kvTile, info.qkHeadDim, info.vHeadDim, info.ubSize);
    tiling.detCastChunkRows = plan.chunkRows;
    if (plan.chunkRows == 0) {
        fprintf(stderr, "FAG950 det bn2s2: UB too small for one cast row: pipeline %llu, UB %llu\n",
                (unsigned long long)plan.pipelineBytes, (unsigned long long)info.ubSize);
        return -1;
    }
    return 0;
}

// The legacy AIV pipeline keeps a 128-element physical UB row stride even
// when the L1 task width is 64. This preserves the existing VF kernels.
int64_t CheckLegacyUb(const FAGTilingData& tiling, bool singleVec = false, uint32_t extraBytes = 0,
                      bool packedScalars = false)
{
    const uint32_t pipelineUb = FagUbLayout::PipelineBytes(tiling.qTile, singleVec, packedScalars) + extraBytes;
    const uint32_t deltaUb = 2 * FagUbLayout::DeltaSlotBytes(tiling.vHeadDim);
    if (pipelineUb > tiling.ubSize || deltaUb > tiling.ubSize) {
        fprintf(stderr, "FAG950 bwd: UB too small: pipeline %llu, delta %llu, capacity %llu\n",
                (unsigned long long)pipelineUb, (unsigned long long)deltaUb, (unsigned long long)tiling.ubSize);
        return -1;
    }
    return 0;
}

} // namespace

int64_t GetFAGTilingParam(const FAGInfo& info, FAGTilingData& tiling, bool canWriteDkvDirect, bool optimizeGqaColumns)
{
    if (info.batch == 0 || info.qSeqlen == 0 || info.kvSeqlen == 0 || info.totalQ == 0 || info.totalKv == 0 ||
        info.qHeadNum == 0 || info.kvHeadNum == 0 || info.qHeadNum % info.kvHeadNum != 0 || info.qkHeadDim == 0 ||
        info.vHeadDim == 0 || info.aicNum == 0 || info.aivNum == 0 || info.continuousBlockNum == 0 ||
        info.ubSize == 0) {
        return -1;
    }

    tiling = FAGTilingData{};
    tiling.layout = static_cast<uint32_t>(info.layout);
    tiling.s1Token = info.window_size_left;
    tiling.s2Token = info.window_size_right;
    tiling.maskType = static_cast<uint32_t>(info.maskType);

    if (info.maskType == MaskType::NO_MASK) {
        tiling.s1Token = INT32_MAX;
        tiling.s2Token = INT32_MAX;
    } else if (info.maskType == MaskType::CAUSAL) {
        tiling.s1Token = INT32_MAX;
        tiling.s2Token = 0;
    } else if (info.maskType == MaskType::BAND) {
        tiling.s1Token = (info.window_size_left < 0) ? INT32_MAX : info.window_size_left;
        tiling.s2Token = (info.window_size_right < 0) ? INT32_MAX : info.window_size_right;
    }

    tiling.deterministic = info.deterministic;
    tiling.detSchedule = info.deterministic ? info.detSchedule : static_cast<uint32_t>(DetSchedule::LEGACY);
    tiling.aicNum = info.aicNum;
    tiling.aivNum = info.aivNum;
    // tiling.
    tiling.continuousBlockNum = info.continuousBlockNum;
    tiling.ubSize = info.ubSize;
    tiling.batch = info.batch;
    tiling.qSeqlen = info.qSeqlen;
    tiling.kvSeqlen = info.kvSeqlen;
    tiling.totalQ = info.totalQ;   // B * S
    tiling.totalKv = info.totalKv; // B * S
    tiling.qHeadNum = info.qHeadNum;
    tiling.kvHeadNum = info.kvHeadNum;
    tiling.groupSize = info.qHeadNum / info.kvHeadNum;
    tiling.qkHeadDim = info.qkHeadDim;
    tiling.vHeadDim = info.vHeadDim;
    tiling.scaleValue = info.scaleValue;
    tiling.softcapValue = info.softcapValue;

    // The default and short-query schedules use 128-column KV tiles.
    // VF epilogues use a 128-col chunk loop with row pitch = kvTile.
    // qTile shrinks for short S1. D>256 uses the 128x256 partial schedule.
    const uint64_t maxHeadDim = std::max(info.qkHeadDim, info.vHeadDim);
    const uint64_t alignedQk = RoundUpU64(info.qkHeadDim, 16);
    const uint64_t alignedV = RoundUpU64(info.vHeadDim, 16);
    tiling.d512Partial = 0;
    tiling.qTile = 128;
    tiling.kvTile = DEFAULT_KV_TILE;
    if (info.deterministic && info.layout == Layout::TND && info.batch == 1 && info.qkHeadDim == 192 &&
        info.vHeadDim == 128 && info.qHeadNum == 2 * info.kvHeadNum && info.qSeqlen == 256 && info.kvSeqlen == 256 &&
        info.maskType == MaskType::CAUSAL && !info.hasUsedLengths && info.totalQ == 256 && info.totalKv == 256) {
        tiling.kvTile = 64;
    }
    tiling.shortBiDir = 0;
    tiling.shortBiDirUniform = 0;
    tiling.shortQ = 0;
    tiling.shortQUniformS1 = 0;
    if (maxHeadDim > 256) {
        // Precondition for the 128x256 partial schedule: Q/Dy keep a 256-wide
        // half in one 64KB slot and the high halves stream through the 128KB
        // scratch (RES_KT + RES_VT). Both budgets hold once the aligned head
        // dim is <= 512:
        //   full K[s2, D]  : 128 * 512 * 2B = 128KB <= scratch
        //   Q/dY high half : 128 * 256 * 2B =  64KB <= slot
        constexpr uint64_t MAX_ALIGNED_D = 512;
        if (alignedQk > MAX_ALIGNED_D || alignedV > MAX_ALIGNED_D) {
            fprintf(stderr,
                    "FAG950 bwd: D>256 partial path requires aligned head dim <= %llu, "
                    "got qk=%llu v=%llu\n",
                    (unsigned long long)MAX_ALIGNED_D, (unsigned long long)alignedQk, (unsigned long long)alignedV);
            return -1;
        }
        tiling.d512Partial = 1;
    }

    // Head ownership fixes all three reduction orders without inter-core rounds.
    const bool orderedRounds = info.deterministic && info.detSchedule != static_cast<uint32_t>(DetSchedule::HEAD_OWNED);
    if (!orderedRounds && tiling.d512Partial == 0) {
        uint64_t maxS1 = info.qSeqlen;
        uint64_t maxS2 = info.kvSeqlen;
        bool uniformS1 = true;
        bool uniformS2 = true;
        if (info.layout == Layout::TND && info.batch > 0) {
            if (info.actualSeqQ != nullptr) {
                maxS1 = 0;
                for (uint64_t b = 0; b < info.batch; ++b) {
                    const uint64_t s = static_cast<uint64_t>(info.actualSeqQ[b] > 0 ? info.actualSeqQ[b] : 0);
                    if (s > maxS1) {
                        maxS1 = s;
                    }
                    if (b > 0 && s != static_cast<uint64_t>(info.actualSeqQ[0] > 0 ? info.actualSeqQ[0] : 0)) {
                        uniformS1 = false;
                    }
                }
            }
            if (info.actualSeqKv != nullptr) {
                maxS2 = 0;
                for (uint64_t b = 0; b < info.batch; ++b) {
                    const uint64_t s = static_cast<uint64_t>(info.actualSeqKv[b] > 0 ? info.actualSeqKv[b] : 0);
                    if (s > maxS2) {
                        maxS2 = s;
                    }
                    if (b > 0 && s != static_cast<uint64_t>(info.actualSeqKv[0] > 0 ? info.actualSeqKv[0] : 0)) {
                        uniformS2 = false;
                    }
                }
            }
        }
        if (maxS1 > 0 && maxS1 <= 16) {
            tiling.qTile = 16;
        } else if (maxS1 <= 32) {
            tiling.qTile = 32;
        } else if (maxS1 <= 64) {
            tiling.qTile = 64;
        }
        // Uniform shortcuts use packed region lengths directly. Used-length
        // caps require the per-batch decoder even when those regions are equal.
        // Short bidirectional: one S1/S2 tile per (b,n2,g). Isolate the
        // scalar-oriented schedule so longer S1/S2 shapes stay on legacy.
        if (maxS1 > 0 && maxS1 <= 16 && maxS2 > 0 && maxS2 <= 16) {
            tiling.shortBiDir = 1;
            if (!info.hasUsedLengths && uniformS1 && uniformS2 && info.batch > 0 && maxS1 > 0 && maxS2 > 0 &&
                info.totalQ == info.batch * maxS1 && info.totalKv == info.batch * maxS2) {
                tiling.shortBiDirUniform = 1;
            }
        } else if (maxS1 > 0 && maxS1 <= 16 && maxS2 > 16 && info.batch > 0) {
            // Short-Q long-KV scene: core-strided (b,n2); S2 inner.
            // Gate on maxS1/S2 only (from actualSeq or max_seqlen). Runtime
            // maps gid → (b,n2) as gid/kvHeadNum (kvHeadNum is global).
            // kvTile stays 128 (256 N-split wiped the win).
            tiling.shortQ = 1;
            if (!info.hasUsedLengths && uniformS1 && info.totalQ == info.batch * maxS1) {
                tiling.shortQUniformS1 = 1;
            }
        }
    }

    constexpr uint64_t L1_SIZE = 512 * 1024;
    constexpr uint64_t L1_CUBE_SLOT_BYTES = 64 * 1024;
    // Full-residency path budgets the full D column into one cube slot.
    // Partial path only keeps a 256-wide half in Q/Dy; scratch holds the rest.
    const uint64_t residentCols = tiling.d512Partial ? 256ULL : std::max(alignedQk, alignedV);
    const uint64_t maxOperandBytes = residentCols * std::max(tiling.qTile, tiling.kvTile) * sizeof(uint16_t);
    const uint64_t pdsBytes = 4ULL * tiling.qTile * tiling.kvTile * sizeof(uint16_t);
    if (maxOperandBytes > L1_CUBE_SLOT_BYTES || 6 * L1_CUBE_SLOT_BYTES + pdsBytes > L1_SIZE) {
        fprintf(stderr, "FAG950 bwd: invalid L1 tiling: operand %llu, P/dS %llu\n", (unsigned long long)maxOperandBytes,
                (unsigned long long)pdsBytes);
        return -1;
    }
    const bool singleVec = tiling.shortQ != 0 || tiling.shortBiDir != 0;
    if (CheckLegacyUb(tiling, singleVec) != 0) {
        return -1;
    }
    if (!orderedRounds && !singleVec) {
        // Match CANN dense interleaving granularity (fusion arch35 mid-seq).
        // shortQ/shortBiDir keep DEFAULT_CONTINUOUS_BLOCK_NUM.
        // MLA chunk policy is owned by BuildMlaPlan.
        if (info.qkHeadDim <= 128 && info.vHeadDim <= 128) {
            tiling.continuousBlockNum = info.qSeqlen < 16384 ? 6 : (info.qSeqlen / 16384) * 8;
        }
    }

    tiling.usedCoreNum = info.aicNum;
    if (!orderedRounds && !singleVec && !PlanDenseGrouped(info, tiling)) {
        PlanLegacyVarlenColumns(info, tiling);
        PlanColumnTasks(info, tiling, optimizeGqaColumns);
    }

    // Deterministic knobs are only meaningful when the deterministic path is
    // enabled; keep them zeroed otherwise so the legacy layout is untouched.
    tiling.dqPostAbsorb = orderedRounds ? info.dqPostAbsorb : 0;
    tiling.dqVecNum = orderedRounds ? info.dqVecNum : 0;
    tiling.dkVecNum = orderedRounds ? info.dkVecNum : 0;
    tiling.dvVecNum = orderedRounds ? info.dvVecNum : 0;
    tiling.earlyDkvCast = 0;
    tiling.skipDkvClear = 0;
    tiling.detCastChunkRows = 0;

    const uint64_t dAlign = RoundUpU64(info.qkHeadDim, FP32_ROW_ALIGN);
    const uint64_t dvAlign = RoundUpU64(info.vHeadDim, FP32_ROW_ALIGN);

    if (!orderedRounds) {
        // Short-Q schedules avoid a separate dK/dV post pass. On the
        // regular schedule, require four full KV tiles per AIC to amortize
        // the strided Fixpipe stores.
        constexpr uint64_t MIN_KV_TILES_PER_CORE = 4;
        const uint64_t kvRows = tiling.totalKv * tiling.kvHeadNum;
        const bool largeDkv = kvRows >= MIN_KV_TILES_PER_CORE * info.aicNum * tiling.kvTile;
        const bool directDkvEligible = canWriteDkvDirect && (singleVec || largeDkv) && tiling.legacyVarlenSchedule < 2U;
        const bool earlyDkv = directDkvEligible && info.fixpipeDkScaleExact;
        tiling.earlyDkvCast = earlyDkv ? 1 : 0;
        // dV has no scale. Keep its direct store when dK needs FP32 post scaling.
        tiling.wideDvDirect = directDkvEligible && !earlyDkv;
        // D<=128 Fixpipe overwrites each visited column (enAtomicDk/Dv=false).
        // When every column is covered, skip the fp32 dk/dv Pre clear.
        tiling.skipDkvClear = (!earlyDkv && canWriteDkvDirect && info.qkHeadDim <= 128 && info.vHeadDim <= 128 &&
                               tiling.legacyVarlenSchedule < 2U)
                                  ? 1
                                  : 0;

        // A full or square causal TND schedule visits every KV column.
        // For sliced 256D dK/dV the first contribution overwrites both slices.
        bool uniform512 = true;
        if (info.layout == Layout::TND && info.qkHeadDim == 256 && info.vHeadDim == 256 && info.qSeqlen >= 512 &&
            !info.hasUsedLengths && info.actualSeqQ != nullptr && info.actualSeqKv != nullptr &&
            (info.maskType == MaskType::NO_MASK || info.maskType == MaskType::CAUSAL)) {
            bool covered = true;
            uint64_t coveredTokens = 0;
            for (uint64_t b = 0; b < info.batch; ++b) {
                const int64_t qLength = info.actualSeqQ[b];
                if (qLength <= 0 || qLength != info.actualSeqKv[b]) {
                    covered = false;
                    break;
                }
                coveredTokens += static_cast<uint64_t>(qLength);
                uniform512 &= qLength == 512;
            }
            tiling.skipDkvClear = covered && coveredTokens == info.totalQ && coveredTokens == info.totalKv ? 1U : 0U;
        }

        // At least one complete balanced wave. A head owns all its dQ contributions.
        const uint64_t heads = info.batch * info.qHeadNum;
        tiling.wideHeadOwn = uniform512 && tiling.skipDkvClear && !earlyDkv && info.qkHeadDim == 256 &&
                             info.vHeadDim == 256 && tiling.groupSize == 1 && info.softcapValue == 0 &&
                             info.qSeqlen == 512 && info.kvSeqlen == 512 && info.totalQ == info.batch * 512 &&
                             info.totalKv == info.batch * 512 && tiling.legacyVarlenSchedule == 0 &&
                             heads >= info.aicNum && heads % info.aicNum == 0;

        if (tiling.wideHeadOwn == 0 && tiling.skipDkvClear && !earlyDkv && info.layout == Layout::TND &&
            info.qkHeadDim == 256 && info.vHeadDim == 256 && info.maskType == MaskType::NO_MASK &&
            info.softcapValue == 0 && tiling.groupSize == 1 && info.qSeqlen == 1024 && info.kvSeqlen == 1024 &&
            heads >= info.aicNum && heads % info.aicNum == 0 && tiling.legacyVarlenSchedule == 0 &&
            std::all_of(info.actualSeqQ, info.actualSeqQ + info.batch,
                        [&](int64_t length) { return static_cast<uint64_t>(length) == info.qSeqlen; })) {
            tiling.wideHeadOwn = 1;
        }

        // Each KV column is assigned to a single core and visited in order.
        // The existing clear-elision proof gives full coverage and equal Q/KV lengths.
        tiling.wideDvResident = tiling.skipDkvClear && info.layout == Layout::TND && info.qkHeadDim == 256 &&
                                info.vHeadDim == 256 && info.softcapValue == 0 && tiling.groupSize == 1 &&
                                info.qSeqlen >= 512 && tiling.legacyVarlenSchedule == 0;

        const bool canKeepD192Dv = info.layout == Layout::TND && info.qkHeadDim == 192 && info.vHeadDim == 192 &&
                                   info.softcapValue == 0 && !info.hasUsedLengths &&
                                   (info.maskType == MaskType::NO_MASK || info.maskType == MaskType::CAUSAL) &&
                                   info.qSeqlen == 256 && info.kvSeqlen == 256 && info.totalQ == info.batch * 256 &&
                                   info.totalKv == info.batch * 256 && info.actualSeqQ != nullptr &&
                                   info.actualSeqKv != nullptr && tiling.legacyVarlenSchedule == 0;
        if (canKeepD192Dv) {
            bool exact = true;
            for (uint64_t b = 0; b < info.batch; ++b) {
                exact &= info.actualSeqQ[b] == 256 && info.actualSeqKv[b] == 256;
            }
            tiling.wideDvResident = exact;
        }
        if (info.qkHeadDim == 192 && info.vHeadDim == 192 && tiling.legacyVarlenSchedule == 2U) {
            // Each segment accumulates in L0C and atomically contributes once at flush.
            tiling.wideDvResident = 1;
        }

        // Reserve one 64-row FP32 slab and a 16-row conversion buffer per AIV.
        constexpr uint32_t dkUbBytes = 64U * 128U * sizeof(float) + 16U * 128U * sizeof(uint16_t);
        // Column ownership and full packed coverage allow dK and dV to bypass workspace.
        const bool columnDirectEligible = optimizeGqaColumns && canWriteDkvDirect && !earlyDkv && !singleVec;
        const bool plannedDirect = columnDirectEligible && tiling.legacyVarlenSchedule == 1U &&
                                   (tiling.columnPlanKind == 2U || tiling.columnPlanKind == 4U);
        const bool uniformGroupedDirect =
            columnDirectEligible && tiling.legacyVarlenSchedule == 0 && tiling.columnPlanKind == 0 &&
            tiling.groupSize > 1 && info.layout == Layout::TND && !info.hasUsedLengths && info.qkHeadDim == 128 &&
            info.vHeadDim == 128 && tiling.qTile == 128 && tiling.kvTile == 128 && info.qSeqlen >= 1024 &&
            info.qSeqlen == info.kvSeqlen && info.qSeqlen % tiling.qTile == 0 &&
            info.totalQ == info.batch * info.qSeqlen && info.totalKv == info.totalQ &&
            (info.maskType == MaskType::NO_MASK || info.maskType == MaskType::CAUSAL) && info.actualSeqQ != nullptr &&
            info.actualSeqKv != nullptr &&
            std::all_of(info.actualSeqQ, info.actualSeqQ + info.batch,
                        [&](int64_t length) { return static_cast<uint64_t>(length) == info.qSeqlen; }) &&
            std::all_of(info.actualSeqKv, info.actualSeqKv + info.batch,
                        [&](int64_t length) { return static_cast<uint64_t>(length) == info.kvSeqlen; });
        if (plannedDirect || uniformGroupedDirect) {
            tiling.wideDvDirect = 1;
        }
        const bool shortMhaTail = info.layout == Layout::TND && info.batch == 2 && info.qHeadNum == 8 &&
                                  info.kvHeadNum == 8 && info.maskType == MaskType::NO_MASK && !info.hasUsedLengths &&
                                  info.softcapValue == 0 && info.qkHeadDim == 128 && info.vHeadDim == 128 &&
                                  info.qSeqlen > 1024 && info.qSeqlen <= 1032 && info.qSeqlen == info.kvSeqlen &&
                                  !earlyDkv && tiling.wideDvDirect && tiling.skipDkvClear;
        const bool uniformSmallMha =
            tiling.wideDvDirect != 0 && tiling.columnPlanKind == 0 && tiling.legacyVarlenSchedule == 0 &&
            tiling.groupSize == 1 && !singleVec && info.qkHeadDim == 128 && info.vHeadDim == 128 &&
            tiling.qTile == 128 && tiling.kvTile == 128 &&
            (info.qSeqlen >= 256 && (info.qSeqlen <= 1024 || shortMhaTail)) && info.qSeqlen == info.kvSeqlen &&
            info.totalQ == info.batch * info.qSeqlen && info.totalKv == info.totalQ && info.actualSeqQ != nullptr &&
            info.actualSeqKv != nullptr && CheckLegacyUb(tiling, false, dkUbBytes, true) == 0;
        const bool plannedInlineDk =
            (plannedDirect || uniformGroupedDirect) && CheckLegacyUb(tiling, false, dkUbBytes, true) == 0;
        tiling.dkCastInUb =
            plannedInlineDk ||
            (uniformSmallMha &&
             std::all_of(info.actualSeqQ, info.actualSeqQ + info.batch,
                         [&](int64_t length) { return static_cast<uint64_t>(length) == info.qSeqlen; }) &&
             std::all_of(info.actualSeqKv, info.actualSeqKv + info.batch,
                         [&](int64_t length) { return static_cast<uint64_t>(length) == info.kvSeqlen; }));

        // Dense cross-attention with too few KV columns to occupy the AICs.
        // The kernel walks actual KV blocks across packed batches. Counting
        // max-length padding here would leave lanes assigned to absent columns.
        uint64_t columns = info.batch * info.kvHeadNum * CeilDivU64(info.kvSeqlen, tiling.kvTile);
        constexpr uint64_t compactKv = 112;
        bool compact = false;
        if (info.layout == Layout::TND && (info.batch == 1 || info.batch == 2) && info.actualSeqKv &&
            !info.hasUsedLengths && info.actualSeqKv[0] > 0 && (info.batch == 1 || info.actualSeqKv[1] > 0)) {
            uint64_t tiles = 0;
            uint64_t compactTiles = 0;
            uint64_t longest = 0;
            for (uint64_t b = 0; b < info.batch; ++b) {
                const auto length = static_cast<uint64_t>(info.actualSeqKv[b]);
                tiles += CeilDivU64(length, tiling.kvTile);
                compactTiles += CeilDivU64(length, compactKv);
                longest = std::max(longest, length);
            }
            columns = info.kvHeadNum * tiles;
            // Redistribute a short tail of the longest KV sequence over its
            // preceding tiles. A smaller width cannot reduce any segment's
            // tile count, so equal totals preserve the assignment of every
            // column. UB rows stay 128 wide and L1 receives seven NZ blocks.
            const auto tail = longest % tiling.kvTile;
            const bool supportsCompactKv = info.qkHeadDim == 128 || info.qkHeadDim == 256;
            compact = supportsCompactKv && tiling.kvTile == DEFAULT_KV_TILE && tiles >= 4 && compactTiles == tiles &&
                      tail > 0 && tail <= tiling.kvTile / 4;
        }
        // D512 already atomically adds dK/dV on every task, so Q-row split can
        // occupy idle cores whenever KV columns leave cores unused.
        const bool d512Split = tiling.d512Partial != 0 && columns < tiling.usedCoreNum && info.qSeqlen >= 1024;
        if (!info.deterministic && info.maskType == MaskType::NO_MASK &&
            (info.qSeqlen >= 2 * info.kvSeqlen || d512Split) && info.qSeqlen >= 1024 &&
            info.qkHeadDim == info.vHeadDim && (columns <= tiling.usedCoreNum / 2 || d512Split) && !singleVec &&
            !earlyDkv && !tiling.wideDvDirect && !tiling.dkCastInUb && !tiling.wideDvResident && !tiling.wideHeadOwn &&
            !tiling.legacyVarlenSchedule && !tiling.columnPlanKind) {
            tiling.splitQColumns = static_cast<uint32_t>(columns);
            if (compact) {
                tiling.kvTile = compactKv;
            }
            // Multiple writers must add to zeroed FP32 dK/dV, including the first stripe.
            tiling.skipDkvClear = 0;
        }

        uint64_t dqWsSize = tiling.totalQ * tiling.qHeadNum * tiling.qkHeadDim * FP32_BYTES;
        uint64_t dkWsSize = (earlyDkv || tiling.dkCastInUb != 0)
                                ? 0ULL
                                : tiling.totalKv * tiling.kvHeadNum * tiling.qkHeadDim * FP32_BYTES;
        uint64_t dvWsSize = (earlyDkv || tiling.wideDvDirect != 0)
                                ? 0ULL
                                : tiling.totalKv * tiling.kvHeadNum * tiling.vHeadDim * FP32_BYTES;
        uint64_t deltaWsSize = tiling.totalQ * tiling.qHeadNum * 8;

        tiling.dqOffset = 0;
        tiling.dkOffset = tiling.dqOffset + dqWsSize;
        tiling.dvOffset = tiling.dkOffset + dkWsSize;
        tiling.deltaOffset = tiling.dvOffset + dvWsSize;
        tiling.workspaceSize = tiling.deltaOffset + deltaWsSize;
        tiling.dkPrivOffset = 0;
        tiling.dvPrivOffset = 0;
        return 0;
    }

    // ------------------------------------------------------------------
    // BN2S2 deterministic schedule (opst arch35 column-private accumulation).
    // ------------------------------------------------------------------
    if (tiling.detSchedule == static_cast<uint32_t>(DetSchedule::BN2S2)) {
        // Dedicated uniform packed D=256 MHA BF16/FP16 TND deterministic schedules
        // (contiguous-column two-sided SWA band and paired/self-folded causal for arbitrary S >= 256).
        if (optimizeGqaColumns && info.layout == Layout::TND && !info.hasUsedLengths && info.softcapValue == 0.0f &&
            info.fixpipeDkScaleExact && info.actualSeqQ && info.actualSeqKv && tiling.groupSize == 1 &&
            info.qkHeadDim == 256 && info.vHeadDim == 256 && tiling.qTile == 128 && tiling.kvTile == 128 &&
            info.qSeqlen == info.kvSeqlen && info.qSeqlen >= 256 && info.totalQ == info.batch * info.qSeqlen &&
            info.totalKv == info.batch * info.kvSeqlen && info.aicNum > 0 && info.aicNum < TND_SWIZZLE_PREFIX_NUM) {
            bool uniformWideTnd = true;
            for (uint32_t b = 0; uniformWideTnd && b < info.batch; ++b) {
                uniformWideTnd = (static_cast<uint64_t>(info.actualSeqQ[b]) == info.qSeqlen &&
                                  static_cast<uint64_t>(info.actualSeqKv[b]) == info.kvSeqlen);
            }
            const uint64_t m = CeilDivU64(info.qSeqlen, 128ULL);
            const uint64_t totalHeads = info.batch * info.kvHeadNum;

            // 1) Contiguous-column band/SWA schedule (supports arbitrary S >= 256, L >= 0, R >= 0
            //    with WL + WR in [1, 6]): 8-tile L2-hot per-core dQ ring, inline 2KB UB delta ring,
            //    double-buffered L2 dK_1 + contiguous L2-staged dV/dK_0, and spread inline dQ cast.
            if (uniformWideTnd && info.maskType == MaskType::BAND && tiling.s1Token >= 0 &&
                tiling.s1Token < std::numeric_limits<int32_t>::max() && tiling.s2Token >= 0 &&
                tiling.s2Token < std::numeric_limits<int32_t>::max()) {
                const uint64_t WL = (static_cast<uint64_t>(tiling.s1Token) + 127ULL) / 128ULL;
                const uint64_t WR = (static_cast<uint64_t>(tiling.s2Token) + 127ULL) / 128ULL;
                const uint64_t W = WL + WR;
                if (W >= 1 && W <= 6 && W < m && info.ubSize >= 252928ULL) {
                    const uint64_t totalCols = totalHeads * m;
                    const uint32_t maxK = static_cast<uint32_t>(std::min<uint64_t>(info.aicNum, totalCols));
                    const uint32_t minK = static_cast<uint32_t>(std::min<uint64_t>(
                        maxK, std::max<uint64_t>(totalHeads, static_cast<uint64_t>(info.aicNum) / 2ULL)));
                    uint32_t chosenK = 0U;
                    bool chosenAnySplit = false;
                    uint64_t chosenCuts[TND_SWIZZLE_PREFIX_NUM] = {};
                    for (uint32_t k = maxK; k >= minK && k > 0U; --k) {
                        bool validPartition = true;
                        bool hasAnySplit = false;
                        uint64_t cuts[TND_SWIZZLE_PREFIX_NUM] = {};
                        for (uint32_t c = 0; c <= k; ++c) {
                            cuts[c] = (static_cast<uint64_t>(c) * totalCols) / k;
                        }
                        for (uint32_t c = 0; validPartition && c < k; ++c) {
                            const uint64_t cBegin = cuts[c];
                            const uint64_t cEnd = cuts[c + 1];
                            if (cBegin >= cEnd) {
                                validPartition = false;
                                break;
                            }
                            const bool hasLeft = (cBegin % m) != 0;
                            const bool hasRight = (cEnd % m) != 0;
                            hasAnySplit |= (hasLeft || hasRight);
                            const uint64_t hFirst = cBegin / m;
                            const uint64_t hLast = (cEnd - 1) / m;
                            if (hFirst == hLast) {
                                const uint64_t span = cEnd - cBegin;
                                if (hasLeft && hasRight) {
                                    validPartition &= (span >= 2 * W);
                                } else if (hasLeft || hasRight) {
                                    validPartition &= (span >= W);
                                }
                            } else {
                                if (hasLeft) {
                                    validPartition &= ((hFirst + 1) * m - cBegin >= W);
                                }
                                if (hasRight) {
                                    validPartition &= (cEnd - hLast * m >= W);
                                }
                            }
                            if (hasRight) {
                                validPartition &= (m - (cEnd % m) >= W);
                            }
                        }
                        if (validPartition) {
                            chosenK = k;
                            chosenAnySplit = hasAnySplit;
                            for (uint32_t c = 0; c <= k; ++c) {
                                chosenCuts[c] = cuts[c];
                            }
                            break;
                        }
                    }
                    if (chosenK > 0U) {
                        for (uint32_t c = 0; c <= chosenK; ++c) {
                            tiling.tndCausalP1[c] = static_cast<int64_t>(chosenCuts[c]);
                        }
                        tiling.detKind = fag_det_host::KIND_BAND_COLUMN;
                        tiling.detColumnRounds = static_cast<uint32_t>(W);
                        tiling.detDenseFirst = chosenAnySplit ? 1U : 0U;
                        tiling.detBufNum = 1;
                        tiling.detPrivDkv = 1;
                        tiling.wideDvResident = 1;
                        tiling.usedCoreNum = chosenK;
                        tiling.detMaxRound = 1;
                        tiling.detCastChunkRows = 16;
                        tiling.dqPostAbsorb = 0;
                        tiling.continuousBlockNum = 1;
                        tiling.dqVecNum = 0;
                        tiling.dkVecNum = 0;
                        tiling.dvVecNum = 0;

                        const uint64_t ringSize =
                            static_cast<uint64_t>(chosenK) * 8ULL * tiling.qTile * dAlign * FP32_BYTES;
                        const uint64_t boundSize =
                            chosenAnySplit ? static_cast<uint64_t>(chosenK) * W * tiling.qTile * dAlign * FP32_BYTES
                                           : 0ULL;
                        // 2 double-buffers x 128x128 FP32 per core for dK_1 (4MB in L2)
                        const uint64_t dkPrivSize =
                            static_cast<uint64_t>(chosenK) * 2ULL * tiling.kvTile * 128ULL * FP32_BYTES;
                        // 2 double-buffers x (128x256 dV + 128x128 dK_0) per core (6MB in L2)
                        const uint64_t dvPrivSize =
                            static_cast<uint64_t>(chosenK) * 2ULL * tiling.kvTile * (256ULL + 128ULL) * 2ULL;

                        tiling.dqOffset = MULTI_CORE_SYNC_BYTES;
                        tiling.dqDetOffset = tiling.dqOffset + RoundUpU64(ringSize, GM_ALIGNMENT);
                        tiling.deltaOffset = tiling.dqDetOffset + RoundUpU64(boundSize, GM_ALIGNMENT);
                        tiling.dkPrivOffset = tiling.deltaOffset;
                        tiling.dvPrivOffset = tiling.dkPrivOffset + RoundUpU64(dkPrivSize, GM_ALIGNMENT);
                        tiling.workspaceSize = tiling.dvPrivOffset + RoundUpU64(dvPrivSize, GM_ALIGNMENT);
                        tiling.dkOffset = 0;
                        tiling.dvOffset = 0;
                        tiling.dkDetOffset = 0;
                        tiling.dvDetOffset = 0;
                        return 0;
                    }
                }
            }

            // 2) Generalized paired/self-folded causal schedule for any S >= 256 and any B*H >= 1:
            //    folds head pairs (2u, 2u+1) (and self-folds the trailing odd head when B*H is odd)
            //    into uniform (m+1)-tile columns, with direct BF16/FP16 dV/dK_0, V1-V2 direct
            //    L0C->UB dK_1 accumulation, and inline dQ cast + pair delta.
            const bool preferShortPackedHeads = (info.qSeqlen == 512 && totalHeads >= 4ULL * info.aicNum);
            if (uniformWideTnd && info.maskType == MaskType::CAUSAL && !preferShortPackedHeads && m >= 2 &&
                totalHeads >= 1 && info.ubSize >= 252928ULL) {
                const bool hasOddHead = (totalHeads & 1ULL) != 0ULL;
                const uint64_t totalSlots = (totalHeads + 1ULL) / 2ULL;
                const uint32_t maxCores = static_cast<uint32_t>(info.aicNum);
                constexpr uint64_t MAX_L2_PAIR_DQ_BYTES = 64ULL * 1024ULL * 1024ULL;
                const uint64_t onePairDqBytes = 2ULL * m * tiling.qTile * dAlign * FP32_BYTES;
                const uint64_t maxColsNeed = (totalHeads == 1ULL) ? ((m + 1ULL) / 2ULL) : m;

                uint32_t bestG = 0U;
                uint32_t bestGroupCols = 0U;
                uint32_t bestDbl = 1U;
                uint64_t bestWaveSteps = std::numeric_limits<uint64_t>::max();
                uint32_t bestTotalCores = 0U;

                const uint32_t maxG = static_cast<uint32_t>(std::min<uint64_t>(maxCores, totalSlots));
                for (uint32_t g = 1U; g <= maxG; ++g) {
                    if (totalSlots % g != 0ULL) {
                        continue;
                    }
                    const uint32_t maxColsPerGroup = maxCores / g;
                    if (maxColsPerGroup < 1U || (totalHeads >= 2ULL && maxColsPerGroup < 2U)) {
                        continue;
                    }
                    if (g > 1U && static_cast<uint64_t>(g) * onePairDqBytes > MAX_L2_PAIR_DQ_BYTES) {
                        continue;
                    }
                    const uint32_t groupCols = static_cast<uint32_t>(std::min<uint64_t>(maxColsNeed, maxColsPerGroup));
                    const uint64_t waves = (maxColsNeed + groupCols - 1ULL) / groupCols;
                    const uint64_t waveSteps = (totalSlots / g) * waves;
                    const uint32_t totalCores = g * groupCols;
                    const uint32_t dbl = (!hasOddHead && waves == 1ULL && m == groupCols && m >= 10ULL &&
                                          static_cast<uint64_t>(g) * 2ULL * onePairDqBytes <= MAX_L2_PAIR_DQ_BYTES)
                                             ? 2U
                                             : 1U;
                    const bool better =
                        (bestG == 0U) || (waveSteps < bestWaveSteps) || (waveSteps == bestWaveSteps && dbl > bestDbl) ||
                        (waveSteps == bestWaveSteps && dbl == bestDbl && totalCores > bestTotalCores) ||
                        (waveSteps == bestWaveSteps && dbl == bestDbl && totalCores == bestTotalCores && g < bestG);
                    if (better) {
                        bestG = g;
                        bestGroupCols = groupCols;
                        bestDbl = dbl;
                        bestWaveSteps = waveSteps;
                        bestTotalCores = totalCores;
                    }
                }
                if (bestG > 0U) {
                    tiling.detKind = fag_det_host::KIND_WIDE_PAIR_CAUSAL;
                    tiling.detColumnRounds = static_cast<uint32_t>(m);
                    tiling.detDenseFirst = bestG;
                    tiling.detBufNum = bestDbl;
                    tiling.detPrivDkv = 1;
                    tiling.wideDvResident = 1;
                    tiling.usedCoreNum = bestTotalCores;
                    tiling.detMaxRound = 1;
                    tiling.detCastChunkRows = 16;
                    tiling.dqPostAbsorb = 0;
                    tiling.continuousBlockNum = 1;
                    tiling.dqVecNum = 0;
                    tiling.dkVecNum = 0;
                    tiling.dvVecNum = 0;

                    const uint64_t dqPairSize = static_cast<uint64_t>(bestG) * bestDbl * onePairDqBytes;
                    const uint64_t deltaWsSize = tiling.totalQ * tiling.qHeadNum * 8ULL;

                    tiling.dqOffset = MULTI_CORE_SYNC_BYTES;
                    tiling.deltaOffset = tiling.dqOffset + RoundUpU64(dqPairSize, GM_ALIGNMENT);
                    tiling.dkPrivOffset = 0;
                    tiling.dvPrivOffset = 0;
                    tiling.workspaceSize = tiling.deltaOffset + RoundUpU64(deltaWsSize, GM_ALIGNMENT);
                    tiling.dqDetOffset = 0;
                    tiling.dkOffset = 0;
                    tiling.dvOffset = 0;
                    tiling.dkDetOffset = 0;
                    tiling.dvDetOffset = 0;
                    return 0;
                }
            }
        }
        // A mildly ragged square batch can share a padded column grid. The
        // decoder drops absent tiles before forming addresses or publishing a cast.
        const bool wideMha = tiling.groupSize == 1 && info.qkHeadDim == 256 && info.vHeadDim == 256;
        const auto heads = info.batch * info.kvHeadNum;
        const bool d128 = info.qkHeadDim == 128 && info.vHeadDim == 128;
        const bool tiles128 = tiling.qTile == 128 && tiling.kvTile == 128;
        const bool packedSquare = info.layout == Layout::TND && !info.hasUsedLengths && info.actualSeqQ &&
                                  info.actualSeqKv && info.maskType != MaskType::BAND && info.qSeqlen == info.kvSeqlen;
        const bool fullPacked = packedSquare && tiles128 && info.softcapValue == 0 &&
                                info.totalQ == info.batch * info.qSeqlen && info.totalKv == info.batch * info.kvSeqlen;
        const bool bounded = packedSquare && info.batch > 0 && info.batch < TND_SWIZZLE_PREFIX_NUM;
        const bool shortGroupedShape =
            info.aicNum == 28 && d128 &&
            ((tiling.groupSize == 4 && info.qSeqlen == 512 && heads == 8) ||
             (tiling.groupSize == 2 && info.maskType == MaskType::CAUSAL && info.qSeqlen == 256 && heads == 32));
        const bool shortShape = (tiling.groupSize == 1 && info.qSeqlen == 512) || shortGroupedShape;
        const bool shortPackedTriangle = d128 && tiles128 && info.maskType == MaskType::CAUSAL && info.qSeqlen > 256 &&
                                         info.qSeqlen < 384 && (tiling.groupSize == 1 || tiling.groupSize == 4) &&
                                         info.totalQ == info.batch * info.qSeqlen &&
                                         info.totalKv == info.batch * info.kvSeqlen;
        bool uniformTnd = true, paddedLengths = true;
        if (bounded && (shortShape || info.qSeqlen >= 1024 || shortPackedTriangle)) {
            for (uint32_t b = 0; b < info.batch; ++b) {
                const int64_t q = info.actualSeqQ[b], kv = info.actualSeqKv[b];
                uniformTnd &= q == kv && static_cast<uint64_t>(q) == info.qSeqlen;
                paddedLengths &= q > 0 && q == kv && static_cast<uint64_t>(q) * 2 >= info.qSeqlen &&
                                 static_cast<uint64_t>(q) <= info.qSeqlen;
            }
        }
        const bool uniformShort = fullPacked && bounded && shortShape && uniformTnd;
        const bool shortUniformMha = uniformShort && tiling.groupSize == 1;
        const bool shortPackedGqa = uniformShort && tiling.groupSize == 2;
        const bool shortUniformGqa = uniformShort && tiling.groupSize == 4;
        const bool shortCausalMha =
            shortUniformMha && info.maskType == MaskType::CAUSAL && heads == 32 && info.aicNum == 28;
        bool paddedTnd = bounded && paddedLengths && (wideMha || d128) && tiling.qTile == tiling.kvTile &&
                         (info.qSeqlen >= 1024 || shortPackedTriangle || shortCausalMha || shortPackedGqa);
        const bool raggedColumn = paddedTnd && !uniformTnd &&
                                  (tiling.groupSize > 1 || wideMha || info.maskType == MaskType::NO_MASK) &&
                                  info.kvHeadNum % 2 == 0 &&
                                  CeilDivU64(info.batch * info.kvHeadNum * CeilDivU64(info.qSeqlen, tiling.qTile),
                                             info.aicNum) < TND_SWIZZLE_PREFIX_NUM;
        // Fixed-length packed wide heads can share the folded triangular
        // column schedule. Actual TND offsets remain available to the kernel.
        const bool wideUniformFold =
            wideMha && uniformTnd && info.maskType == MaskType::CAUSAL &&
            (shortCausalMha || info.qSeqlen == 1024 || info.qSeqlen == 2048 || info.qSeqlen == 4096) &&
            info.kvHeadNum % 2 == 0;
        paddedTnd = paddedTnd && (!wideMha || raggedColumn || wideUniformFold) &&
                    (raggedColumn || uniformTnd || (tiling.groupSize == 1 && info.maskType == MaskType::CAUSAL));
        if (paddedTnd) {
            const int64_t m = CeilDivU64(info.qSeqlen, tiling.qTile);
            const int64_t bh = info.batch * info.kvHeadNum;
            paddedTnd = info.maskType == MaskType::CAUSAL
                            ? (bh % 2 == 0 && m > 1 &&
                               fag_det_host::LeftUpCausalSwizzleMaxRound(info.aicNum, m, m, bh) * tiling.groupSize <
                                   fag_det_host::GqaDenseMaxRound(info.aicNum, m, m, bh, tiling.groupSize))
                            : bh * m >= 2 * info.aicNum;
        }
        // Four full blocks per sequence and enough independent MHA heads:
        // keep every gradient for a head on the same core. Both input tensors
        // still use their original packed offsets in FillBlockInfoBn2s2.
        const bool shortPackedHeads = fullPacked && tiling.groupSize == 1 && (d128 || wideMha) && info.qSeqlen == 512 &&
                                      heads >= 4ULL * info.aicNum;
        const bool shortDenseCohorts = shortUniformMha && info.maskType == MaskType::NO_MASK && d128 &&
                                       info.aicNum == 28 && heads == 32 && info.kvHeadNum <= 16;
        const bool uniformWideDense =
            fullPacked && wideMha && uniformTnd && info.maskType == MaskType::NO_MASK &&
            info.aicNum <= LEGACY_VARLEN_CORES &&
            (info.qSeqlen == 4096 || (shortUniformMha && heads < 4ULL * info.aicNum) ||
             (info.qSeqlen == 1024 && heads == 32 && info.aicNum == 28 && info.kvHeadNum <= 16));
        const bool shortMlaGqa = fullPacked && info.qkHeadDim == 192 && info.vHeadDim == 128 && info.qSeqlen == 256 &&
                                 tiling.groupSize == 2 && info.batch <= 16 && info.kvHeadNum <= 16 &&
                                 heads >= info.aicNum && heads <= TND_SWIZZLE_PREFIX_NUM &&
                                 info.aicNum <= LEGACY_VARLEN_CORES && info.maskType == MaskType::CAUSAL &&
                                 info.kvHeadNum % 2 == 0;
        paddedTnd |= shortMlaGqa;
        // A physical buffer can include unused tail rows. For large TND batches use the
        // actual lengths even when the allocated shape looks like a uniform packed grid.
        const bool groupedPrefix = info.batch >= TND_DENSE_PREFIX_NUM;
        if (info.layout == Layout::TND && (groupedPrefix || (!paddedTnd && !uniformWideDense && !shortPackedHeads &&
                                                             !shortDenseCohorts && !shortUniformGqa))) {
            if (info.actualSeqQ == nullptr || info.actualSeqKv == nullptr) {
                fprintf(stderr, "FAG950 det bn2s2 tnd: unsupported TND shape (B=%llu)\n",
                        (unsigned long long)info.batch);
                return -1;
            }
            const bool gqa = tiling.groupSize != 1;
            // Causal TND with per-batch sq == sk: opst's left-up causal schedule
            // (CalTNDCausalIndex) then covers exactly the same block triangle as
            // the right-down element mask, so it can replace dense+mask without
            // changing semantics (the mask epilogue still handles the diagonal
            // tiles).  Any batch with sq != sk keeps the dense schedule + mask,
            // which is the only correct choice under right-down alignment.
            // Grouped passes use the even-head segment of the causal decoder.
            const bool groupedCausal = gqa && info.kvHeadNum % 2 == 0 && info.aicNum % 2 == 0;
            if (info.maskType == MaskType::CAUSAL && (!gqa || (groupedCausal && tiling.qTile == tiling.kvTile))) {
                bool allSquare = true;
                uint64_t denseTiles = 0;
                uint64_t maxQTiles = 0;
                uint64_t maxKvTiles = 0;
                for (uint32_t b = 0; b < info.batch; ++b) {
                    const int64_t length = info.actualSeqQ[b];
                    if (length <= 0 || length != info.actualSeqKv[b]) {
                        allSquare = false;
                        break;
                    }
                    if (groupedCausal) {
                        const uint64_t qTiles = CeilDivU64(length, tiling.qTile);
                        const uint64_t kvTiles = CeilDivU64(length, tiling.kvTile);
                        denseTiles += qTiles * kvTiles;
                        maxQTiles = std::max(maxQTiles, qTiles);
                        maxKvTiles = std::max(maxKvTiles, kvTiles);
                    }
                }
                if (allSquare) {
                    const fag_det_host::TndCausalParams tc = fag_det_host::ComputeTndCausalParams(
                        static_cast<int64_t>(info.batch), info.actualSeqQ, info.actualSeqKv,
                        static_cast<int64_t>(info.kvHeadNum), static_cast<int64_t>(info.aicNum), tiling.qTile,
                        tiling.kvTile);
                    const uint64_t causalRounds = static_cast<uint64_t>(tc.maxRound) * tiling.groupSize;
                    // A small triangle can spend more rounds padding its separate group passes.
                    const uint64_t denseRounds = groupedCausal
                                                     ? std::max({CeilDivU64(denseTiles * info.qHeadNum, info.aicNum),
                                                                 maxQTiles * tiling.groupSize, maxKvTiles})
                                                     : 0;
                    if (tc.supported && (!gqa || causalRounds < denseRounds)) {
                        for (int64_t b = 0; b <= static_cast<int64_t>(info.batch) + 2 &&
                                            b < static_cast<int64_t>(TND_SWIZZLE_PREFIX_NUM);
                             ++b) {
                            tiling.tndPrefix[b] = tc.p0[b];
                        }
                        for (int64_t b = 0; b <= static_cast<int64_t>(info.batch) + 1 &&
                                            b < static_cast<int64_t>(TND_SWIZZLE_PREFIX_NUM);
                             ++b) {
                            tiling.tndCausalP1[b] = tc.p1[b];
                            tiling.tndCausalP2[b] = tc.p2[b];
                        }
                        tiling.detKind = fag_det_host::KIND_TND_CAUSAL;
                        tiling.detColumnRounds = 0;
                        tiling.detBufNum = 1;
                        // Columns may be covered by different lanes in
                        // disjoint rounds, so dk/dv must be shared across lanes
                        // (round barrier supplies the deterministic order).
                        tiling.detPrivDkv = 0;
                        tiling.detMaxRound = causalRounds;
                        tiling.dqPostAbsorb = 0;
                        tiling.continuousBlockNum = 1;
                        tiling.dqVecNum = 0;
                        tiling.dkVecNum = 0;
                        tiling.dvVecNum = 0;
                        const uint64_t dqWsSize = tiling.totalQ * tiling.qHeadNum * dAlign * FP32_BYTES;
                        const uint64_t deltaWsSize = tiling.totalQ * tiling.qHeadNum * 8;
                        tiling.dqOffset = MULTI_CORE_SYNC_BYTES;
                        const uint64_t dkWsSize = tiling.totalKv * tiling.kvHeadNum * dAlign * FP32_BYTES;
                        const uint64_t dvWsSize = tiling.totalKv * tiling.kvHeadNum * dvAlign * FP32_BYTES;
                        tiling.dkOffset = tiling.dqOffset + RoundUpU64(dqWsSize, GM_ALIGNMENT);
                        tiling.dvOffset = tiling.dkOffset + RoundUpU64(dkWsSize, GM_ALIGNMENT);
                        tiling.deltaOffset = tiling.dvOffset + RoundUpU64(dvWsSize, GM_ALIGNMENT);
                        tiling.workspaceSize = tiling.deltaOffset + RoundUpU64(deltaWsSize, GM_ALIGNMENT);
                        tiling.dqDetOffset = 0;
                        tiling.dkDetOffset = 0;
                        tiling.dvDetOffset = 0;
                        tiling.dkPrivOffset = 0;
                        tiling.dvPrivOffset = 0;
                        return 0;
                    }
                }
            }
            // A uniform GQA grid can assign complete KV columns to AICs.
            const int64_t firstLength = info.actualSeqQ[0];
            const uint64_t tilesPerColumn = CeilDivU64(firstLength, tiling.qTile);
            const uint64_t columns = info.batch * info.kvHeadNum * tilesPerColumn;
            bool columnGqa = gqa && info.maskType == MaskType::NO_MASK && tiling.qTile == tiling.kvTile &&
                             info.qkHeadDim == 128 && info.vHeadDim == 128 && firstLength >= 1024 &&
                             columns >= 2 * info.aicNum;
            for (uint32_t b = 0; columnGqa && b < info.batch; ++b) {
                columnGqa = info.actualSeqQ[b] == firstLength && info.actualSeqKv[b] == firstLength;
            }
            // The MHA swizzle requires distinct dQ tiles within a round.
            // The flat fallback allows shared dK/dV across AICs.
            // Avoid leaving over half the lanes idle on each round of a large MHA batch.
            const bool sparseWave =
                groupedPrefix && 2 * info.qHeadNum * CeilDivU64(info.kvSeqlen, tiling.kvTile) < info.aicNum;
            const bool flat =
                !columnGqa &&
                (gqa || sparseWave ||
                 !fag_det_host::TndDenseSafe(static_cast<int64_t>(info.batch), info.actualSeqQ, info.actualSeqKv,
                                             static_cast<int64_t>(info.kvHeadNum), static_cast<int64_t>(info.aicNum),
                                             tiling.qTile, tiling.kvTile));
            const uint64_t roundsPerColumn = columnGqa ? tilesPerColumn * tiling.groupSize : 0;
            const int64_t maxRound = columnGqa
                                         ? static_cast<int64_t>(CeilDivU64(columns, info.aicNum) * roundsPerColumn)
                                         : fag_det_host::TndDensePrefix(info, tiling, flat);
            if (maxRound <= 0 || maxRound > std::numeric_limits<uint32_t>::max()) {
                fprintf(stderr, "FAG950 det bn2s2 tnd: invalid round count\n");
                return -1;
            }
            tiling.detKind = columnGqa ? fag_det_host::KIND_TND_GQA_COLUMN
                                       : (flat ? fag_det_host::KIND_TND_GQA_DENSE : fag_det_host::KIND_TND_DENSE);
            tiling.detColumnRounds = static_cast<uint32_t>(roundsPerColumn);
            tiling.detBufNum = 1;
            tiling.detPrivDkv = flat ? 0U : 1U;
            tiling.detMaxRound = static_cast<uint64_t>(maxRound);
            tiling.dqPostAbsorb = 0;
            tiling.continuousBlockNum = 1;
            tiling.dqVecNum = 0;
            tiling.dkVecNum = 0;
            tiling.dvVecNum = 0;

            const uint64_t dqWsSize = tiling.totalQ * tiling.qHeadNum * dAlign * FP32_BYTES;
            const uint64_t deltaWsSize = tiling.totalQ * tiling.qHeadNum * 8;
            tiling.dqOffset = MULTI_CORE_SYNC_BYTES;
            if (flat) {
                // Shared dk/dv workspaces (same as the BSND GQA path).
                const uint64_t dkWsSize = tiling.totalKv * tiling.kvHeadNum * dAlign * FP32_BYTES;
                const uint64_t dvWsSize = tiling.totalKv * tiling.kvHeadNum * dvAlign * FP32_BYTES;
                tiling.dkOffset = tiling.dqOffset + RoundUpU64(dqWsSize, GM_ALIGNMENT);
                tiling.dvOffset = tiling.dkOffset + RoundUpU64(dkWsSize, GM_ALIGNMENT);
                tiling.deltaOffset = tiling.dvOffset + RoundUpU64(dvWsSize, GM_ALIGNMENT);
                tiling.workspaceSize = tiling.deltaOffset + RoundUpU64(deltaWsSize, GM_ALIGNMENT);
                tiling.dqDetOffset = 0;
                tiling.dkDetOffset = 0;
                tiling.dvDetOffset = 0;
                tiling.dkPrivOffset = 0;
                tiling.dvPrivOffset = 0;
                return 0;
            }
            const uint64_t dkPrivSize = static_cast<uint64_t>(info.aicNum) * tiling.kvTile * dAlign * FP32_BYTES;
            const uint64_t dvPrivSize = static_cast<uint64_t>(info.aicNum) * tiling.kvTile * dvAlign * FP32_BYTES;
            tiling.deltaOffset = tiling.dqOffset + RoundUpU64(dqWsSize, GM_ALIGNMENT);
            tiling.dkPrivOffset = tiling.deltaOffset + RoundUpU64(deltaWsSize, GM_ALIGNMENT);
            tiling.dvPrivOffset = tiling.dkPrivOffset + RoundUpU64(dkPrivSize, GM_ALIGNMENT);
            tiling.workspaceSize = tiling.dvPrivOffset + RoundUpU64(dvPrivSize, GM_ALIGNMENT);
            tiling.dkOffset = 0;
            tiling.dvOffset = 0;
            tiling.dqDetOffset = 0;
            tiling.dkDetOffset = 0;
            tiling.dvDetOffset = 0;
            return CheckBn2s2CastUb(tiling, info);
        }
        if (!paddedTnd && !uniformWideDense && !shortPackedHeads && !shortDenseCohorts && !shortUniformGqa &&
            info.layout != Layout::BSND && info.layout != Layout::BNSD) {
            fprintf(stderr, "FAG950 det bn2s2: only BSND/TND are supported\n");
            return -1;
        }
        const int64_t bh = static_cast<int64_t>(info.batch) * static_cast<int64_t>(info.kvHeadNum);
        const int64_t m = (static_cast<int64_t>(info.qSeqlen) + static_cast<int64_t>(tiling.qTile) - 1) /
                          static_cast<int64_t>(tiling.qTile);
        const int64_t n = (static_cast<int64_t>(info.kvSeqlen) + static_cast<int64_t>(tiling.kvTile) - 1) /
                          static_cast<int64_t>(tiling.kvTile);
        const int64_t g = static_cast<int64_t>(tiling.groupSize);
        const int64_t k = static_cast<int64_t>(info.aicNum);

        const bool causal = info.maskType == MaskType::CAUSAL;
        const bool squareGqa = info.qSeqlen == info.kvSeqlen && tiling.qTile == tiling.kvTile;
        // LEFT_UP / GQA causal folds walk a top-left triangle on the tile grid.
        // Bottom-right causal matches that triangle only when Q and KV lengths
        // are equal. Equal tile counts with unequal sequence lengths must keep
        // the dense schedule and apply the right-down mask.
        const bool equalSeq = info.qSeqlen == info.kvSeqlen;
        fag_det_host::Selection sel =
            fag_det_host::SelectSchedule(causal && equalSeq && (g == 1 || squareGqa), bh, m, n, g, k);
        // With enough independent heads, one lane can own all three gradients.
        // With many independent heads, extending ownership helps medium-length D256
        // and long causal D128. Long D256 benefits from distributing its KV columns.
        // Uniform packed sequences can keep all three gradients on their
        // owning head while the TND decoder keeps its cumulative offsets.
        const bool packedHead = paddedTnd && uniformTnd && !causal && g == 1 &&
                                info.totalQ == info.batch * info.qSeqlen &&
                                info.totalKv == info.batch * info.kvSeqlen && info.qkHeadDim == 128 &&
                                info.vHeadDim == 128 && bh >= 4 * k && m >= 2 && m <= 16;
        const bool longHead = info.layout == Layout::BSND &&
                              ((m <= 16 && info.qkHeadDim == 256 && info.vHeadDim == 256) ||
                               (m > 16 && m <= 32 && causal && info.qkHeadDim == 128 && info.vHeadDim == 128));
        if (g == 1 && squareGqa && m >= 2 && (m <= 8 || longHead || packedHead) && bh >= 4 * k &&
            info.maskType != MaskType::BAND && info.qkHeadDim <= 256 && info.vHeadDim <= 256) {
            sel.kind = causal ? fag_det_host::KIND_HEAD_CAUSAL : fag_det_host::KIND_HEAD_DENSE;
        }
        // BNSD uses the same packed [B,S,N,D] task coordinates as BSND; the
        // generic kernel already reads BNSD inputs through tensor strides.
        const bool foldMha = (info.layout == Layout::BSND || info.layout == Layout::BNSD) && causal && squareGqa &&
                             g == 1 && bh % 2 == 0 && m >= 2 &&
                             ((m >= 32 && bh >= 4 * k && info.qkHeadDim == 256 && info.vHeadDim == 256) ||
                              (bh < 4 * k && info.qkHeadDim == 128 && info.vHeadDim == 128) ||
                              (bh >= k && bh < 4 * k && m <= 32 && !info.hasUsedLengths && info.qkHeadDim == 256 &&
                               info.vHeadDim == 256));
        if ((paddedTnd && causal) || foldMha) {
            sel.kind = fag_det_host::KIND_GQA_CAUSAL;
        }
        const bool groupedColumn = (g > 1 || (paddedTnd && !packedHead)) && info.maskType == MaskType::NO_MASK &&
                                   squareGqa && info.qkHeadDim == 128 && info.vHeadDim == 128 && info.qSeqlen >= 1024 &&
                                   bh * n >= 2 * k;
        if (groupedColumn) {
            sel.kind = paddedTnd ? fag_det_host::KIND_PADDED_COLUMN : fag_det_host::KIND_TND_GQA_COLUMN;
        }
        if (!sel.supported) {
            fprintf(stderr,
                    "FAG950 det bn2s2: no schedule for causal=%d B=%llu N2=%llu "
                    "m=%lld n=%lld g=%lld k=%d\n",
                    causal ? 1 : 0, (unsigned long long)info.batch, (unsigned long long)info.kvHeadNum, (long long)m,
                    (long long)n, (long long)g, info.aicNum);
            return -1;
        }
        tiling.detKind = sel.kind;
        const bool groupedFold = sel.kind == fag_det_host::KIND_GQA_CAUSAL;
        tiling.detColumnRounds = (groupedColumn || groupedFold)
                                     ? static_cast<uint32_t>(m * g)
                                     : static_cast<uint32_t>(fag_det_host::ScheduleColumnRounds(sel.kind, m, n));
        tiling.detBufNum = fag_det_host::ScheduleBufNum(sel.kind);
        // The grouped schedules assign every query head of each KV column
        // to a single core. Other GQA schedules use shared gradient buffers.
        tiling.detPrivDkv = (g == 1 || groupedColumn || groupedFold) ? 1U : 0U;
        // Idle-core trim: small shapes need far fewer cores than the device
        // has, yet every launched core pays the deterministic prologue
        // (event/flag init, private dk/dv slot setup) plus one grid barrier
        // per round.  Keep the round count identical and launch only the
        // smallest core count that sustains it; the per-core task assignment
        // for the kept cores is unchanged because the decode is a function of
        // (round, core) and the core index stays 0..activeCore-1.
        const int64_t maxRound = fag_det_host::ScheduleMaxRound(sel.kind, bh, m, n, g, k);
        int64_t activeCore = k;
        for (int64_t c = 1; c < k; ++c) {
            if (fag_det_host::ScheduleMaxRound(sel.kind, bh, m, n, g, c) == maxRound) {
                activeCore = c;
                break;
            }
        }
        // The fixed four-column head kernel can share a partial last wave.
        if ((sel.kind == fag_det_host::KIND_HEAD_CAUSAL || sel.kind == fag_det_host::KIND_HEAD_DENSE) &&
            (info.layout == Layout::BSND || (shortPackedHeads && shortUniformMha)) && !info.hasUsedLengths && m == 4 &&
            n == 4 && info.qSeqlen == 512 && info.kvSeqlen == 512 && bh % k && 4 * (bh % k) <= k) {
            activeCore = k;
        }
        tiling.usedCoreNum = static_cast<uint32_t>(activeCore);
        tiling.detMaxRound = static_cast<uint64_t>(maxRound);
        const auto setBalanced = [&](uint32_t first, int64_t rounds, int64_t cores) {
            tiling.detKind = fag_det_host::KIND_BALANCED_COLUMN;
            tiling.detDenseFirst = first;
            tiling.detMaxRound = rounds;
            tiling.usedCoreNum = cores;
            tiling.detPrivDkv = 1;
            tiling.detBufNum = 1;
        };
        const bool denseFixed = ((info.layout == Layout::BSND && m >= 16 && m <= 32) ||
                                 (shortUniformGqa || (paddedTnd && uniformTnd && bh == 8 && (m == 8 || m == 16)))) &&
                                !info.hasUsedLengths && info.maskType == MaskType::NO_MASK && squareGqa && g == 4 &&
                                info.qkHeadDim == 128 && info.vHeadDim == 128 && info.batch <= 16 &&
                                info.kvHeadNum <= 16 && bh * n <= 4 * TND_SWIZZLE_PREFIX_NUM &&
                                k + 1 <= TND_SWIZZLE_PREFIX_NUM;
        if ((raggedColumn && paddedTnd) || denseFixed) {
            if (denseFixed) {
                tiling.tndPrefix[0] = 0;
                tiling.tndCausalP1[0] = 0;
            }
            const auto queryTiles = [&](uint32_t b) -> int64_t {
                return denseFixed ? m : static_cast<int64_t>(CeilDivU64(info.actualSeqQ[b], tiling.qTile));
            };
            const int64_t heads = causal ? info.kvHeadNum / 2 : info.kvHeadNum;
            int64_t columns = 0;
            for (uint32_t b = 0; b < info.batch; ++b) {
                const int64_t tiles = queryTiles(b);
                columns += tiles * heads;
                tiling.tndPrefix[b + 1] = columns;
            }
            const int64_t cores = std::min<int64_t>(k, columns);
            const int64_t waves = CeilDivU64(columns, cores);
            uint32_t batch = 0;
            int64_t rounds = 0;
            for (int64_t wave = 0; wave < waves; ++wave) {
                int64_t span = 0;
                for (int64_t col = wave * cores; col < std::min(columns, (wave + 1) * cores); ++col) {
                    while (col >= tiling.tndPrefix[batch + 1])
                        ++batch;
                    span = std::max<int64_t>(span, queryTiles(batch));
                }
                rounds += (span + (causal ? 1 : 0)) * g;
                tiling.tndCausalP1[wave + 1] = rounds;
            }
            tiling.detKind = fag_det_host::KIND_RAGGED_COLUMN;
            tiling.usedCoreNum = cores;
            tiling.detMaxRound = rounds;
            if (!causal && info.batch <= 16 && info.kvHeadNum <= 16 && CeilDivU64(info.qSeqlen, tiling.qTile) <= 256 &&
                columns <= 4 * TND_SWIZZLE_PREFIX_NUM && cores + 1 <= TND_SWIZZLE_PREFIX_NUM && cores <= 256) {
                struct Column {
                    uint32_t tasks;
                    uint16_t key;
                };
                std::vector<Column> tasks;
                for (uint32_t b = 0; b < info.batch; ++b) {
                    const uint32_t tiles = queryTiles(b);
                    for (uint32_t h = 0; h < info.kvHeadNum; ++h)
                        for (uint32_t col = 0; col < tiles; ++col)
                            tasks.push_back({tiles, static_cast<uint16_t>((b << 12) | (h << 8) | col)});
                }
                std::stable_sort(tasks.begin(), tasks.end(), [](auto a, auto b) { return a.tasks > b.tasks; });
                std::vector<int> load(cores);
                std::vector<uint8_t> owners;
                uint32_t work = 0;
                for (const auto& task : tasks) {
                    const int core = std::min_element(load.begin(), load.end()) - load.begin();
                    owners.push_back(core);
                    load[core] += task.tasks;
                    work += task.tasks;
                }
                const bool tight = g == 4 && m <= 16 && cores <= LEGACY_VARLEN_CORES;
                if (tight)
                    TryTightFullColumnPacking(tasks.data(), tasks.size(), cores, work, owners.data());
                std::vector<std::vector<uint16_t>> lanes(cores);
                std::fill(load.begin(), load.end(), 0);
                for (size_t i = 0; i < tasks.size(); ++i) {
                    lanes[owners[i]].push_back(tasks[i].key);
                    load[owners[i]] += tasks[i].tasks;
                }
                if (tight) {
                    // Stagger starting batches to spread simultaneous dQ writes.
                    for (size_t lane = 0; lane < lanes.size(); ++lane) {
                        auto& list = lanes[lane];
                        if (!list.empty())
                            std::rotate(list.begin(), list.begin() + lane % list.size(), list.end());
                    }
                }
                const int64_t balancedRounds = g * *std::max_element(load.begin(), load.end());
                if (balancedRounds <= rounds) {
                    std::vector<int> first;
                    tiling.detDenseFirst = m <= 16;
                    if (tiling.detDenseFirst) {
                        first.assign(bh * 16, balancedRounds);
                        for (const auto& lane : lanes) {
                            int step = 0;
                            for (auto task : lane) {
                                const int b = task >> 12, h = (task >> 8) & 15, col = task & 255;
                                const int tiles = queryTiles(b);
                                for (int t = 0; t < tiles; ++t, ++step) {
                                    auto& value = first[(b * info.kvHeadNum + h) * 16 + (step + col) % tiles];
                                    value = std::min(value, step);
                                }
                            }
                        }
                    }
                    uint32_t pos = 0;
                    for (int c = 0; c < cores; ++c) {
                        int step = 0;
                        tiling.tndCausalP1[c] = pos;
                        for (auto task : lanes[c]) {
                            const uint32_t idx = pos / 4, bits = 16 * (pos % 4);
                            uint64_t word = bits ? static_cast<uint64_t>(tiling.tndCausalP2[idx]) : 0;
                            tiling.tndCausalP2[idx] = word | (static_cast<uint64_t>(task) << bits);
                            if (tiling.detDenseFirst) {
                                const int b = task >> 12, h = (task >> 8) & 15, col = task & 255;
                                const int tiles = queryTiles(b);
                                uint32_t mask = 0;
                                for (int t = 0; t < tiles; ++t, ++step) {
                                    const int row = (step + col) % tiles;
                                    if (first[(b * info.kvHeadNum + h) * 16 + row] == step)
                                        mask |= 1U << row;
                                }
                                const uint64_t old = bits ? static_cast<uint64_t>(tiling.tndPrefix[idx]) : 0;
                                tiling.tndPrefix[idx] = old | (static_cast<uint64_t>(mask) << bits);
                            }
                            ++pos;
                        }
                    }
                    tiling.tndCausalP1[cores] = pos;
                    tiling.detKind = fag_det_host::KIND_BALANCED_COLUMN;
                    tiling.detMaxRound = balancedRounds;
                }
            }
            tiling.detPrivDkv = 1;
            tiling.detBufNum = 1;
        }
        // Store each lane's triangular columns, their start rounds and first dQ writers.
        const bool causalHeads = g == 1 ? (m >= 4 && bh == 32) : bh * m <= 2 * TND_SWIZZLE_PREFIX_NUM;
        if (causal && squareGqa && causalHeads && !info.hasUsedLengths &&
            (info.layout == Layout::BSND || paddedTnd || shortUniformGqa) && (d128 || shortMlaGqa) &&
            info.batch <= 16 && info.kvHeadNum <= 16 && m <= 32 && k <= LEGACY_VARLEN_CORES &&
            k + 1 <= TND_SWIZZLE_PREFIX_NUM) {
            std::vector<int> lengths;
            for (uint32_t b = 0; b < info.batch; ++b) {
                const int tiles = paddedTnd ? CeilDivU64(info.actualSeqQ[b], tiling.qTile) : m;
                lengths.insert(lengths.end(), info.kvHeadNum, tiles);
            }
            const bool fillGaps =
                shortUniformGqa || (paddedTnd && uniformTnd && g == 4 && bh == 8 && m == 32 && k == 28);
            const auto plan = fag_causal_columns::Make(lengths, k, fillGaps);
            const bool fits = std::all_of(plan.lanes.begin(), plan.lanes.end(), [](const auto& lane) {
                return 4 * lane.size() <= FAGTilingData::MAX_PLANNED_COLUMNS;
            });
            if (fits && plan.steps > 0 && plan.steps < 65536 &&
                static_cast<uint64_t>(plan.steps * g) <= tiling.detMaxRound) {
                uint32_t cursor = 0;
                for (int core = 0; core < k; ++core) {
                    tiling.tndCausalP1[core] = cursor;
                    uint16_t* entry = tiling.columnPlan[core];
                    for (const auto& col : plan.lanes[core]) {
                        const uint32_t b = col.head / info.kvHeadNum, h = col.head % info.kvHeadNum;
                        *entry++ = (b << 12) | (h << 8) | col.col;
                        *entry++ = col.start;
                        *entry++ = static_cast<uint16_t>(col.firstRows);
                        *entry++ = static_cast<uint16_t>(col.firstRows >> 16);
                        ++cursor;
                    }
                }
                tiling.tndCausalP1[k] = cursor;
                setBalanced(g == 1 ? 2 : 0, plan.steps * g, k);
            }
        }
        const bool denseBsndHeads =
            info.layout == Layout::BSND && info.maskType == MaskType::NO_MASK && info.qkHeadDim == info.vHeadDim &&
            ((info.qkHeadDim == 128 && (m == 8 || m == 16)) || (info.qkHeadDim == 256 && m == 8));
        const bool dense = (packedHead || denseBsndHeads) && !causal && !info.hasUsedLengths &&
                           info.softcapValue == 0 && squareGqa && g == 1 && bh >= 4 * k && bh % k && m >= 8 &&
                           m <= 32 && info.qSeqlen == m * tiling.qTile && info.batch <= 255 && info.kvHeadNum <= 16 &&
                           k + 1 <= TND_SWIZZLE_PREFIX_NUM;
        const bool triangular =
            (info.layout == Layout::BSND || (paddedTnd && uniformTnd && shortPackedTriangle)) && causal &&
            !info.hasUsedLengths && info.softcapValue == 0 && squareGqa && g == 1 && bh >= 4 * k && bh % k &&
            ((m == 3 && info.qSeqlen < m * tiling.qTile && info.qkHeadDim == 128) ||
             (info.qSeqlen == m * tiling.qTile &&
              ((m == 16 && (info.qkHeadDim == 128 || info.qkHeadDim == 256)) || (m == 8 && info.qkHeadDim == 256)))) &&
            info.qkHeadDim == info.vHeadDim && info.batch <= 255 && info.kvHeadNum <= 16 &&
            k + 1 <= TND_SWIZZLE_PREFIX_NUM;
        if (dense || triangular) {
            const int64_t headWeight = causal ? m * (m + 1) / 2 : m * m;
            const auto weight = [&](int64_t id) -> int64_t {
                const int64_t col = id % m;
                return id / m * headWeight + (causal ? col * (2 * m - col + 1) / 2 : col * m);
            };
            // A partial 128-token tail occupies fewer 16x16 MMAD blocks.
            // Split by padded matrix work; keep kernel rounds in task units.
            std::vector<int64_t> columnCost(m + 1, 0);
            const int64_t tailBlocks = CeilDivU64(info.qSeqlen - (m - 1) * tiling.qTile, 16);
            const int64_t fullBlocks = CeilDivU64(tiling.qTile, 16);
            for (int64_t col = 0; col < m; ++col) {
                const int64_t width = col + 1 == m ? tailBlocks : fullBlocks;
                const int64_t height = (causal ? m - col - 1 : m - 1) * fullBlocks + tailBlocks;
                columnCost[col + 1] = columnCost[col] + width * height;
            }
            const auto cost = [&](int64_t id) -> int64_t { return id / m * columnCost[m] + columnCost[id % m]; };
            int64_t id = 0, previousWeight = 0, maxLane = 0;
            tiling.tndCausalP1[0] = 0;
            for (int64_t core = 1; core <= k; ++core) {
                const int64_t target = core * bh * columnCost[m];
                while (id < bh * m && (cost(id) + cost(id + 1)) * k <= 2 * target)
                    ++id;
                tiling.tndCausalP1[core] = id;
                maxLane = std::max(maxLane, weight(id) - previousWeight);
                previousWeight = weight(id);
            }
            tiling.detColumnRounds = headWeight;
            setBalanced(5, maxLane, k);
        }
        // Each lane owns one full head. Transfer the leftover heads between
        // cohorts at column boundaries, while other lanes compute their own heads.
        const int64_t extraHeads = bh - k;
        if ((info.layout == Layout::BSND || shortDenseCohorts || (uniformWideDense && m == 8)) &&
            info.maskType == MaskType::NO_MASK && !info.hasUsedLengths && info.softcapValue == 0 && g == 1 &&
            squareGqa && k == 28 && extraHeads == 4 && (m == 4 || m == 8 || m == 16) &&
            info.qSeqlen == m * tiling.qTile && tiling.qTile == 128 && info.qkHeadDim == info.vHeadDim &&
            ((info.qkHeadDim == 256 && m >= 8) || info.qkHeadDim == 128) && info.batch <= 255 && info.kvHeadNum <= 16 &&
            k + 1 <= TND_SWIZZLE_PREFIX_NUM) {
            const int lanes = k / extraHeads;
            uint32_t columns = 0, largest = 0;
            for (int col = 0; col <= m; ++col)
                tiling.tndPrefix[col] = 0;
            for (int lane = 0; lane < k; ++lane) {
                const int rank = lane % lanes;
                const uint32_t first = rank * m / lanes;
                const uint32_t end = (rank + 1) * m / lanes;
                const uint32_t tail = k + lane / lanes;
                tiling.tndCausalP1[lane] = columns;
                tiling.tndCausalP2[lane] = (tail << 16) | (end << 8) | first;
                if (first > 0 && end > first) {
                    // Fewer columns than lanes leaves empty assignments. Toggle
                    // the event only when a new nonempty owner actually starts.
                    const int transfer = m < lanes ? first : rank;
                    tiling.tndPrefix[first] = 1 + ((transfer - 1) & 1);
                }
                columns += m + end - first;
                largest = std::max<uint32_t>(largest, m + end - first);
            }
            tiling.tndCausalP1[k] = columns;
            tiling.detColumnRounds = m;
            setBalanced(6, largest * m, k);
        }
        const bool densePair8 = fullPacked && uniformTnd && d128 && !causal && g == 4 && m == 8 && info.qSeqlen == 1024;
        if ((shortUniformGqa || densePair8) && k == 7 * (bh / 2) && bh % 2 == 0)
            PlanShortPairs(tiling, causal, k);
        const bool wideDenseColumns =
            (info.layout == Layout::BSND || uniformWideDense) && (info.qSeqlen <= 512 || info.qSeqlen >= 4096) &&
            (sel.kind == fag_det_host::KIND_DENSE_INDEX || sel.kind == fag_det_host::KIND_DENSE_SWIZZLE);
        tiling.wideDvResident =
            info.qkHeadDim == 256 && info.vHeadDim == 256 && tiling.detPrivDkv && tiling.detBufNum == 1 &&
            (wideDenseColumns || tiling.detKind == fag_det_host::KIND_HEAD_DENSE ||
             tiling.detKind == fag_det_host::KIND_HEAD_CAUSAL || tiling.detKind == fag_det_host::KIND_GQA_CAUSAL ||
             tiling.detKind == fag_det_host::KIND_RAGGED_COLUMN ||
             tiling.detKind == fag_det_host::KIND_BALANCED_COLUMN);
        tiling.dqPostAbsorb = 0;
        // One scheduled task per cube core per round; the paired AIVs are
        // driven by the existing V1/V2 pipeline plus the per-column dk/dv
        // cast, and the VecDTM group split is unused.
        tiling.continuousBlockNum = 1;
        tiling.dqVecNum = 0;
        tiling.dkVecNum = 0;
        tiling.dvVecNum = 0;

        const uint64_t dqWsSize = tiling.totalQ * tiling.qHeadNum * dAlign * FP32_BYTES;
        const uint64_t deltaWsSize = tiling.totalQ * tiling.qHeadNum * 8;
        if (!tiling.detPrivDkv) {
            // Stage-1 layout (GQA): dq/dk/dv use the full fp32 workspaces.
            const uint64_t dkWsSize = tiling.totalKv * tiling.kvHeadNum * dAlign * FP32_BYTES;
            const uint64_t dvWsSize = tiling.totalKv * tiling.kvHeadNum * dvAlign * FP32_BYTES;
            tiling.dqOffset = MULTI_CORE_SYNC_BYTES;
            tiling.dkOffset = tiling.dqOffset + RoundUpU64(dqWsSize, GM_ALIGNMENT);
            tiling.dvOffset = tiling.dkOffset + RoundUpU64(dkWsSize, GM_ALIGNMENT);
            tiling.deltaOffset = tiling.dvOffset + RoundUpU64(dvWsSize, GM_ALIGNMENT);
            tiling.workspaceSize = tiling.deltaOffset + RoundUpU64(deltaWsSize, GM_ALIGNMENT);
            tiling.dqDetOffset = 0;
            tiling.dkDetOffset = 0;
            tiling.dvDetOffset = 0;
            tiling.dkPrivOffset = 0;
            tiling.dvPrivOffset = 0;
            return 0;
        }

        // Stage-2 layout (MHA): [sync 64KB][dq fp32 full][delta][dk priv][dv
        // priv].  dq still uses the full fp32 workspace (ordered atomic
        // accumulation); dk/dv accumulate in per-core private regions and are
        // converted to the bf16 outputs as soon as a column completes.
        const uint64_t dkPrivSize =
            static_cast<uint64_t>(info.aicNum) * tiling.detBufNum * tiling.kvTile * dAlign * FP32_BYTES;
        const uint64_t dvPrivSize =
            static_cast<uint64_t>(info.aicNum) * tiling.detBufNum * tiling.kvTile * dvAlign * FP32_BYTES;

        tiling.dqOffset = MULTI_CORE_SYNC_BYTES;
        tiling.deltaOffset = tiling.dqOffset + RoundUpU64(dqWsSize, GM_ALIGNMENT);
        tiling.dkPrivOffset = tiling.deltaOffset + RoundUpU64(deltaWsSize, GM_ALIGNMENT);
        tiling.dvPrivOffset = tiling.dkPrivOffset + RoundUpU64(dkPrivSize, GM_ALIGNMENT);
        tiling.workspaceSize = tiling.dvPrivOffset + RoundUpU64(dvPrivSize, GM_ALIGNMENT);
        tiling.dkOffset = 0;
        tiling.dvOffset = 0;
        tiling.dqDetOffset = 0;
        tiling.dkDetOffset = 0;
        tiling.dvDetOffset = 0;

        return CheckBn2s2CastUb(tiling, info);
    }

    // Deterministic layout:
    //   [sync 64KB][dq][dk][dv][delta][dqDet][dkDet][dvDet]
    // dq accumulates into a single rolling tile when dqPostAbsorb=1, into the
    // full S1*N1 region otherwise. det slots reserve two complete issue
    // rounds (aicNum * continuousBlockNum tiles per round) per gradient.
    // Alternating the round bank lets VecDTM(r) read one bank while C345(r+1)
    // writes the other, without a done-counter gate on slot reuse.

    // UB budget check.  The main pipeline owns two ping/pong halves starting
    // at UB+0 (formula mirrors fag_kernel.cpp Init); the VecDTM epilogue owns
    // a dedicated tail region (mirrors fag_epilogue_deterministic_add.hpp
    // Init).  Borrowing is NOT allowed: v2 overlaps VecDTM(r) with the next
    // round's C12 SPLIT_M fixpipe, which writes the ping/pong halves.
    // The VecDTM group mapping assumes the three vec groups all exist as
    // physical AIVs.
    if (info.dqVecNum == 0 || info.dkVecNum == 0 || info.dvVecNum == 0 ||
        info.dqVecNum + info.dkVecNum + info.dvVecNum > info.aivNum) {
        fprintf(stderr, "FAG950 det bwd: bad vec groups %u/%u/%u (aivNum %u)\n", info.dqVecNum, info.dkVecNum,
                info.dvVecNum, info.aivNum);
        return -1;
    }
    const uint64_t rowsPerSub = RoundUpU64(tiling.qTile, 16) / 2;
    const uint64_t mmResBytes = rowsPerSub * tiling.kvTile * FP32_BYTES;
    const uint64_t attenMaskBytes = rowsPerSub * tiling.kvTile;
    const uint64_t lseBytes = RoundUpU64(rowsPerSub, 8) * 8 * FP32_BYTES;
    const uint64_t pBytes = (rowsPerSub + 1) * tiling.kvTile * 2;
    const uint64_t deltaBytes = rowsPerSub * 8 * FP32_BYTES;
    const uint64_t lseOff = RoundUpU64(2 * mmResBytes + attenMaskBytes, 32);
    const uint64_t pOff = RoundUpU64(lseOff + lseBytes, 32);
    const uint64_t dSOff = RoundUpU64(pOff + pBytes, 32);
    const uint64_t deltaOff = RoundUpU64(dSOff + pBytes, 32);
    const uint64_t halfUb = RoundUpU64(deltaOff + deltaBytes, 32);
    const uint64_t pipelineUb = 2 * halfUb; // TASK_PINGPONG
    const uint64_t rowCapDq = CeilDivU64(tiling.qTile, info.dqVecNum);
    const uint64_t rowCapDk = CeilDivU64(tiling.kvTile, info.dkVecNum);
    const uint64_t rowCapDv = CeilDivU64(tiling.kvTile, info.dvVecNum);
    uint64_t rowCap = rowCapDq;
    if (rowCapDk > rowCap) {
        rowCap = rowCapDk;
    }
    if (rowCapDv > rowCap) {
        rowCap = rowCapDv;
    }
    const uint64_t colCap = dAlign > dvAlign ? dAlign : dvAlign;
    const uint64_t accUbBytes = RoundUpU64(rowCap * colCap * FP32_BYTES, 32);
    const uint64_t castUbBytes = RoundUpU64(rowCap * info.qkHeadDim * 2, 32);
    const uint64_t detAddUb = 2 * accUbBytes + castUbBytes;
    if (pipelineUb + detAddUb > info.ubSize) {
        fprintf(stderr, "FAG950 det bwd: UB too small: pipeline %llu + VecDTM %llu > %llu\n",
                (unsigned long long)pipelineUb, (unsigned long long)detAddUb, (unsigned long long)info.ubSize);
        return -1;
    }

    const uint64_t dqWsSize = tiling.dqPostAbsorb ? static_cast<uint64_t>(tiling.qTile) * dAlign * FP32_BYTES
                                                  : tiling.totalQ * tiling.qHeadNum * dAlign * FP32_BYTES;
    const uint64_t dkWsSize = tiling.totalKv * tiling.kvHeadNum * dAlign * FP32_BYTES;
    const uint64_t dvWsSize = tiling.totalKv * tiling.kvHeadNum * dvAlign * FP32_BYTES;
    const uint64_t deltaWsSize = tiling.totalQ * tiling.qHeadNum * 8;

    constexpr uint64_t detSlotBanks = 2;
    const uint64_t slotNum = detSlotBanks * static_cast<uint64_t>(info.aicNum) * info.continuousBlockNum;
    const uint64_t dqDetSize = RoundUpU64(slotNum * tiling.qTile * dAlign * FP32_BYTES, GM_ALIGNMENT);
    const uint64_t dkDetSize = RoundUpU64(slotNum * tiling.kvTile * dAlign * FP32_BYTES, GM_ALIGNMENT);
    const uint64_t dvDetSize = RoundUpU64(slotNum * tiling.kvTile * dvAlign * FP32_BYTES, GM_ALIGNMENT);

    tiling.dqOffset = MULTI_CORE_SYNC_BYTES;
    tiling.dkOffset = tiling.dqOffset + RoundUpU64(dqWsSize, GM_ALIGNMENT);
    tiling.dvOffset = tiling.dkOffset + RoundUpU64(dkWsSize, GM_ALIGNMENT);
    tiling.deltaOffset = tiling.dvOffset + RoundUpU64(dvWsSize, GM_ALIGNMENT);
    tiling.dqDetOffset = tiling.deltaOffset + RoundUpU64(deltaWsSize, GM_ALIGNMENT);
    tiling.dkDetOffset = tiling.dqDetOffset + dqDetSize;
    tiling.dvDetOffset = tiling.dkDetOffset + dkDetSize;
    tiling.workspaceSize = tiling.dvDetOffset + dvDetSize;
    return 0;
}

} // namespace FAGTiling950

#endif // FAG_TILING_950_CPP_H
