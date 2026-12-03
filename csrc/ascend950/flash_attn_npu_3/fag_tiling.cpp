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
#define FAG_HOST_TABLE_DECODE
#include "fag_det_schedule.hpp"
#undef FAG_HOST_TABLE_DECODE
#include "fag_causal_columns_host.hpp"
#include "fag_short_columns_host.hpp"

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

// Reassign equal-length columns in order of start time. Every phase is even,
// so adjacent rows of one epoch address a disjoint pair for each live column.
bool PairDenseColumnRows(std::vector<std::vector<uint16_t>>& lanes, const std::vector<int>& lengths, uint32_t heads)
{
    struct Interval {
        int start;
        uint16_t* column;
    };
    std::vector<std::vector<Interval>> intervals(lengths.size());
    for (auto& lane : lanes) {
        int start = 0;
        for (auto& column : lane) {
            const auto batch = column >> 12;
            intervals[batch].push_back({start, &column});
            start += lengths[batch];
        }
    }
    for (size_t b = 0; b < lengths.size(); ++b) {
        const int tiles = lengths[b];
        auto& jobs = intervals[b];
        if (jobs.empty())
            continue;
        if ((tiles & 1) || jobs.size() != size_t(tiles) * heads)
            return false;
        std::stable_sort(jobs.begin(), jobs.end(), [](const auto& a, const auto& b) { return a.start < b.start; });
        const size_t slots = size_t(tiles / 2) * heads;
        for (size_t i = slots; i < jobs.size(); ++i) {
            if (jobs[i].start < jobs[i - slots].start + tiles)
                return false;
        }
    }
    for (size_t b = 0; b < lengths.size(); ++b) {
        for (size_t i = 0; i < intervals[b].size(); ++i) {
            *intervals[b][i].column = (b << 12) | ((i % heads) << 8) | (i / heads);
        }
    }
    return true;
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
    if (info.layout != Layout::TND || (!causal && info.maskType != MaskType::NO_MASK) || info.deterministic ||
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
    tiling.kvTile = 128;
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

    // shortQ/shortBiDir only on the non-det full-residency path (not d512Partial).
    if (!info.deterministic && tiling.d512Partial == 0) {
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
    if (!info.deterministic && !singleVec) {
        // Match CANN dense interleaving granularity (fusion arch35 mid-seq).
        // shortQ/shortBiDir keep DEFAULT_CONTINUOUS_BLOCK_NUM; MLA D192/Dv128
        // and plain D<=128 both benefit from coarser core-strided waves.
        if ((info.qkHeadDim == 192 && info.vHeadDim == 128) || (info.qkHeadDim <= 128 && info.vHeadDim <= 128)) {
            tiling.continuousBlockNum = info.qSeqlen < 16384 ? 6 : (info.qSeqlen / 16384) * 8;
        }
    }

    tiling.usedCoreNum = info.aicNum; // TODO: 是否需要和实际task取min
    if (!info.deterministic && !singleVec) {
        PlanLegacyVarlenColumns(info, tiling);
        PlanColumnTasks(info, tiling, optimizeGqaColumns);
    }

    // Deterministic knobs are only meaningful when the deterministic path is
    // enabled; keep them zeroed otherwise so the legacy layout is untouched.
    tiling.dqPostAbsorb = info.deterministic ? info.dqPostAbsorb : 0;
    tiling.dqVecNum = info.deterministic ? info.dqVecNum : 0;
    tiling.dkVecNum = info.deterministic ? info.dkVecNum : 0;
    tiling.dvVecNum = info.deterministic ? info.dvVecNum : 0;
    tiling.earlyDkvCast = 0;
    tiling.skipDkvClear = 0;
    tiling.detCastChunkRows = 0;

    const uint64_t dAlign = RoundUpU64(info.qkHeadDim, FP32_ROW_ALIGN);
    const uint64_t dvAlign = RoundUpU64(info.vHeadDim, FP32_ROW_ALIGN);

    if (!info.deterministic) {
        // Short-Q schedules avoid a separate dK/dV post pass. On the
        // regular schedule, require four full KV tiles per AIC to amortize
        // the strided Fixpipe stores.
        constexpr uint64_t MIN_KV_TILES_PER_CORE = 4;
        const uint64_t kvRows = tiling.totalKv * tiling.kvHeadNum;
        const bool largeDkv = kvRows >= MIN_KV_TILES_PER_CORE * info.aicNum * tiling.kvTile;
        const bool directDkvEligible =
            canWriteDkvDirect && (singleVec || largeDkv) && tiling.legacyVarlenSchedule != 2U;
        const bool earlyDkv = directDkvEligible && info.fixpipeDkScaleExact;
        tiling.earlyDkvCast = earlyDkv ? 1 : 0;
        // dV has no scale. Keep its direct store when dK needs FP32 post scaling.
        tiling.wideDvDirect = directDkvEligible && !earlyDkv;
        // D<=128 Fixpipe overwrites each visited column (enAtomicDk/Dv=false).
        // When every column is covered, skip the fp32 dk/dv Pre clear.
        tiling.skipDkvClear = (!earlyDkv && canWriteDkvDirect && info.qkHeadDim <= 128 && info.vHeadDim <= 128 &&
                               tiling.legacyVarlenSchedule != 2U)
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
        const bool uniformSmallMha = tiling.wideDvDirect != 0 && tiling.columnPlanKind == 0 &&
                                     tiling.legacyVarlenSchedule == 0 && tiling.groupSize == 1 && !singleVec &&
                                     info.qkHeadDim == 128 && info.vHeadDim == 128 && tiling.qTile == 128 &&
                                     tiling.kvTile == 128 && (info.qSeqlen >= 256 && info.qSeqlen <= 1024) &&
                                     info.qSeqlen == info.kvSeqlen && info.totalQ == info.batch * info.qSeqlen &&
                                     info.totalKv == info.totalQ && info.actualSeqQ != nullptr &&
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
        // A mildly ragged square batch can share a padded column grid. The
        // decoder drops absent tiles before forming addresses or publishing a cast.
        const bool wideMha = tiling.groupSize == 1 && info.qkHeadDim == 256 && info.vHeadDim == 256;
        // Three query tiles form a six-tile causal triangle. Uniform packed
        // inputs can use the fixed triangular schedule while retaining TND
        // offsets for Q, KV, LSE, and gradients.
        const bool shortPackedTriangle =
            info.layout == Layout::TND && info.maskType == MaskType::CAUSAL && info.qkHeadDim == 128 &&
            info.vHeadDim == 128 && tiling.qTile == 128 && tiling.kvTile == 128 && info.qSeqlen > 256 &&
            info.qSeqlen < 384 && info.qSeqlen == info.kvSeqlen && info.totalQ == info.batch * info.qSeqlen &&
            info.totalKv == info.batch * info.kvSeqlen && (tiling.groupSize == 1 || tiling.groupSize == 4);
        const auto heads = info.batch * info.kvHeadNum;
        const bool shortGroupedShape =
            info.aicNum == 28 && info.qkHeadDim == 128 && info.vHeadDim == 128 &&
            ((tiling.groupSize == 4 && info.qSeqlen == 512 && heads == 8) ||
             (tiling.groupSize == 2 && info.maskType == MaskType::CAUSAL && info.qSeqlen == 256 && heads == 32));
        // Only use a rectangular schedule when every packed Q and KV span is full.
        bool uniformShort = info.layout == Layout::TND && info.maskType != MaskType::BAND &&
                            ((tiling.groupSize == 1 && info.qSeqlen == 512) || shortGroupedShape) &&
                            !info.hasUsedLengths && info.softcapValue == 0 && info.actualSeqQ && info.actualSeqKv &&
                            info.batch > 0 && info.batch < TND_SWIZZLE_PREFIX_NUM && info.qSeqlen == info.kvSeqlen &&
                            tiling.qTile == 128 && tiling.kvTile == 128 && info.totalQ == info.batch * info.qSeqlen &&
                            info.totalKv == info.batch * info.kvSeqlen;
        for (uint32_t b = 0; uniformShort && b < info.batch; ++b) {
            uniformShort = info.actualSeqQ[b] == static_cast<int64_t>(info.qSeqlen) &&
                           info.actualSeqKv[b] == static_cast<int64_t>(info.kvSeqlen);
        }
        const bool shortUniformMha = uniformShort && tiling.groupSize == 1;
        const bool shortPackedGqa = uniformShort && shortGroupedShape && tiling.groupSize == 2;
        const bool shortGroupTable = uniformShort && shortGroupedShape && tiling.groupSize == 4;
        const bool shortCausalMha = shortUniformMha && info.maskType == MaskType::CAUSAL &&
                                    info.batch * info.kvHeadNum == 32 && info.aicNum == 28;
        bool paddedTnd = info.layout == Layout::TND && !info.hasUsedLengths && info.actualSeqQ && info.actualSeqKv &&
                         info.qSeqlen == info.kvSeqlen &&
                         (info.qSeqlen >= 1024 || shortPackedTriangle || shortCausalMha || shortPackedGqa) &&
                         (wideMha || (info.qkHeadDim == 128 && info.vHeadDim == 128)) &&
                         tiling.qTile == tiling.kvTile && info.maskType != MaskType::BAND && info.batch > 0 &&
                         info.batch + 1 <= TND_SWIZZLE_PREFIX_NUM;
        bool uniformTnd = true;
        for (uint32_t b = 0; paddedTnd && b < info.batch; ++b) {
            const int64_t len = info.actualSeqQ[b];
            uniformTnd = uniformTnd && static_cast<uint64_t>(len) == info.qSeqlen;
            paddedTnd = len > 0 && len == info.actualSeqKv[b] && static_cast<uint64_t>(len) * 2 >= info.qSeqlen &&
                        static_cast<uint64_t>(len) <= info.qSeqlen;
        }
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
        const bool shortPackedHeads =
            info.layout == Layout::TND && !info.hasUsedLengths && info.maskType != MaskType::BAND &&
            info.softcapValue == 0 && tiling.groupSize == 1 && info.qkHeadDim == info.vHeadDim &&
            (info.qkHeadDim == 128 || info.qkHeadDim == 256) && tiling.qTile == 128 && tiling.kvTile == 128 &&
            info.qSeqlen == 512 && info.kvSeqlen == 512 && info.actualSeqQ != nullptr && info.actualSeqKv != nullptr &&
            info.totalQ == info.batch * info.qSeqlen && info.totalKv == info.batch * info.kvSeqlen &&
            info.batch * info.kvHeadNum >= 4ULL * info.aicNum;
        const bool shortDenseCohorts = shortUniformMha && info.maskType == MaskType::NO_MASK && info.qkHeadDim == 128 &&
                                       info.vHeadDim == 128 && info.aicNum == 28 && info.batch * info.kvHeadNum == 32 &&
                                       info.kvHeadNum <= 16;
        const bool uniformWideDense =
            info.layout == Layout::TND && wideMha && uniformTnd && info.maskType == MaskType::NO_MASK &&
            !info.hasUsedLengths && info.softcapValue == 0 && info.actualSeqQ && info.actualSeqKv &&
            ((info.qSeqlen == 4096 && info.kvSeqlen == 4096) ||
             (shortUniformMha && info.batch * info.kvHeadNum < 4ULL * info.aicNum) ||
             (info.qSeqlen == 1024 && info.kvSeqlen == 1024 && info.batch * info.kvHeadNum == 32 && info.aicNum == 28 &&
              info.kvHeadNum <= 16)) &&
            tiling.qTile == 128 && tiling.kvTile == 128 && info.aicNum <= 32 &&
            info.totalQ == info.batch * info.qSeqlen && info.totalKv == info.batch * info.kvSeqlen;
        if (info.layout == Layout::TND && !paddedTnd && !uniformWideDense && !shortPackedHeads && !shortDenseCohorts &&
            !shortGroupTable) {
            // TND schedule metadata uses fixed-size per-batch prefix arrays.
            if (info.batch + 1 > TND_SWIZZLE_PREFIX_NUM || info.actualSeqQ == nullptr || info.actualSeqKv == nullptr) {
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
            if (info.maskType == MaskType::CAUSAL && (!gqa || groupedCausal)) {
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
            const bool flat =
                !columnGqa &&
                (gqa || !fag_det_host::TndDenseSafe(static_cast<int64_t>(info.batch), info.actualSeqQ, info.actualSeqKv,
                                                    static_cast<int64_t>(info.kvHeadNum),
                                                    static_cast<int64_t>(info.aicNum), tiling.qTile, tiling.kvTile));
            int64_t prefix[TND_SWIZZLE_PREFIX_NUM] = {0};
            int64_t maxRound = 0;
            const uint64_t roundsPerColumn = columnGqa ? tilesPerColumn * tiling.groupSize : 0;
            if (columnGqa) {
                maxRound = static_cast<int64_t>(CeilDivU64(columns, info.aicNum) * roundsPerColumn);
            } else if (flat) {
                int64_t s1Max = 0;
                int64_t s2Max = 0;
                for (int64_t b = 0; b < static_cast<int64_t>(info.batch); ++b) {
                    const int64_t s1Outer = (info.actualSeqQ[b] + tiling.qTile - 1) / tiling.qTile;
                    const int64_t s2Outer = (info.actualSeqKv[b] + tiling.kvTile - 1) / tiling.kvTile;
                    if (s1Outer <= 0 || s2Outer <= 0) {
                        fprintf(stderr, "FAG950 det bn2s2 tnd: empty sequence\n");
                        return -1;
                    }
                    prefix[b + 1] = prefix[b] + s1Outer * s2Outer;
                    s1Max = s1Outer > s1Max ? s1Outer : s1Max;
                    s2Max = s2Outer > s2Max ? s2Outer : s2Max;
                }
                const int64_t k = static_cast<int64_t>(info.aicNum);
                const int64_t g = static_cast<int64_t>(tiling.groupSize);
                const int64_t total = prefix[info.batch] * static_cast<int64_t>(info.kvHeadNum) * g;
                maxRound = static_cast<int64_t>(
                    std::max({CeilDivU64(total, k), static_cast<uint64_t>(s1Max * g), static_cast<uint64_t>(s2Max)}));
            } else {
                maxRound = fag_det_host::TndDensePrefix(
                    static_cast<int64_t>(info.batch), info.actualSeqQ, info.actualSeqKv,
                    static_cast<int64_t>(info.kvHeadNum), // g == 1
                    static_cast<int64_t>(info.aicNum), tiling.qTile, tiling.kvTile, prefix);
            }
            if (maxRound <= 0) {
                fprintf(stderr, "FAG950 det bn2s2 tnd: empty schedule\n");
                return -1;
            }
            for (uint32_t b = 0; b <= info.batch && b < TND_SWIZZLE_PREFIX_NUM; ++b) {
                tiling.tndPrefix[b] = prefix[b];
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
        if (!paddedTnd && !uniformWideDense && !shortPackedHeads && !shortDenseCohorts && !shortGroupTable &&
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
        fag_det_host::Selection sel = fag_det_host::SelectSchedule(causal && (g == 1 || squareGqa), bh, m, n, g, k);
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
        const bool foldMha = info.layout == Layout::BSND && causal && squareGqa && g == 1 && bh % 2 == 0 && m >= 2 &&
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
        // BSND leaves the TND prefix banks unused. Pack a short schedule
        // into those banks, two 32-bit entries per word.
        const int64_t tableCores = std::min(k, bh * n);
        const bool shortGroups = !causal && g == 4 && m == 4 && n == 4 && bh * n >= k;
        const bool causalPairs = causal && info.qSeqlen == 512 && info.kvSeqlen == 512 && m == 4 && n == 4 && g == 4 &&
                                 bh % 2 == 0 && tableCores == 7 * (bh / 2);
        const bool shortPairs =
            shortGroups && info.qSeqlen == 512 && info.kvSeqlen == 512 && bh % 2 == 0 && tableCores == 7 * (bh / 2);
        const int64_t tableRounds = causalPairs   ? 12
                                    : shortPairs  ? 19
                                    : shortGroups ? ((bh * n * m + tableCores - 1) / tableCores) * g
                                    : causal      ? m * g
                                                  : (bh * n * m * g + tableCores - 1) / tableCores;
        const int64_t slots = tableCores * tableRounds;
        if ((info.layout == Layout::BSND || shortGroupTable) && sel.kind == fag_det_host::KIND_GQA_DENSE &&
            !tiling.detPrivDkv && squareGqa && info.maskType != MaskType::BAND && !info.hasUsedLengths &&
            info.qkHeadDim == 128 && info.vHeadDim == 128 && info.batch <= 255 && info.kvHeadNum <= 16 && g <= 16 &&
            m <= 16 && n <= 16 && m == 4 && n == 4 && bh * n >= k && slots > 0 && slots <= 6 * TND_SWIZZLE_PREFIX_NUM) {
            std::vector<uint32_t> entries(slots);
            std::vector<bool> wroteQ(bh * g * m), wroteKv(bh * n);
            constexpr uint32_t valid = 1U << 24;
            bool supported = true;
            if (shortGroups || causalPairs) {
                entries = causalPairs  ? fag_short_columns::MakeCausalPairs(bh, info.kvHeadNum, tableCores)
                          : shortPairs ? fag_short_columns::MakeNineteenRoundPairs(bh, info.kvHeadNum, tableCores)
                                       : fag_short_columns::Make(bh, info.kvHeadNum, g, tableCores);
                supported = entries.size() == static_cast<size_t>(slots);
                if (!supported)
                    entries.assign(slots, 0);
                for (auto& e : entries) {
                    if (!(e & valid))
                        continue;
                    const int head = ((e >> 16) & 255U) * info.kvHeadNum + ((e >> 12) & 15U);
                    const int q = (head * g + ((e >> 8) & 15U)) * m + (e & 15U);
                    if (!wroteQ[q])
                        e |= 1U << 25;
                    wroteQ[q] = true;
                }
            } else {
                std::vector<std::vector<uint32_t>> byRound(tableRounds);
                int64_t denseSlot = 0;
                for (int64_t step = 0; step < m * g; ++step) {
                    for (int64_t head = 0; head < bh; ++head) {
                        for (int64_t col = 0; col < n; ++col) {
                            const int64_t group = step % g;
                            const int64_t row = (step / g + col + (causal ? head % m : 0)) % m;
                            if (causal && row < col)
                                continue;
                            const uint32_t entry = valid | ((head / info.kvHeadNum) << 16) |
                                                   ((head % info.kvHeadNum) << 12) | (group << 8) | (col << 4) | row;
                            const int64_t r = causal ? step : denseSlot++ / tableCores;
                            byRound[r].push_back(entry);
                        }
                    }
                }

                std::vector<int> lastLane(bh * n, -1);
                for (int64_t r = 0; r < tableRounds; ++r) {
                    if (byRound[r].size() > static_cast<size_t>(tableCores)) {
                        supported = false;
                        break;
                    }
                    std::vector<int> nextLane(bh * n, -1);
                    std::vector<bool> assigned(tableCores), qTouched(bh * g * m), kvTouched(bh * n);
                    std::vector<std::pair<uint32_t, int>> pending;
                    for (uint32_t e : byRound[r]) {
                        const int h = ((e >> 16) & 255U) * info.kvHeadNum + ((e >> 12) & 15U);
                        const int kv = h * n + ((e >> 4) & 15U), q = (h * g + ((e >> 8) & 15U)) * m + (e & 15U);
                        if (kvTouched[kv] || qTouched[q]) {
                            supported = false;
                            break;
                        }
                        kvTouched[kv] = qTouched[q] = true;
                        if (!wroteQ[q])
                            e |= 1U << 25;
                        wroteQ[q] = true;
                        const int lane = lastLane[kv];
                        if (lane >= 0) {
                            nextLane[kv] = lane;
                            assigned[lane] = true;
                            entries[r * tableCores + lane] = e;
                        } else {
                            pending.emplace_back(e, kv);
                        }
                    }
                    if (!supported)
                        break;
                    int lane = 0;
                    for (auto task : pending) {
                        while (assigned[lane])
                            ++lane;
                        nextLane[task.second] = lane;
                        entries[r * tableCores + lane] = task.first;
                        assigned[lane++] = true;
                    }
                    lastLane.swap(nextLane);
                }
            }
            constexpr uint32_t columnMask = 0x1fff0f0U;
            for (int64_t i = 0; i < slots; ++i) {
                uint32_t e = entries[i];
                if (!(e & valid))
                    continue;
                if (i + tableCores < slots && ((e ^ entries[i + tableCores]) & columnMask) == 0)
                    continue;
                const int64_t col = (((e >> 16) & 255U) * info.kvHeadNum + ((e >> 12) & 15U)) * n + ((e >> 4) & 15U);
                if (!wroteKv[col])
                    entries[i] |= 1U << 26;
                wroteKv[col] = true;
            }
            if (supported && std::all_of(wroteQ.begin(), wroteQ.end(), [](bool x) { return x; }) &&
                std::all_of(wroteKv.begin(), wroteKv.end(), [](bool x) { return x; })) {
                // Independent lanes may advance inside an epoch when all
                // revisits to a given output still belong to the same lane.
                std::vector<int> owner(bh * g * m + bh * n, -1);
                uint32_t generation = 0;
                for (int64_t r = 0; r < tableRounds; ++r) {
                    std::vector<std::pair<int, int>> writers;
                    bool conflict = false;
                    for (int64_t c = 0; c < tableCores; ++c) {
                        const int64_t i = r * tableCores + c;
                        const uint32_t e = entries[i];
                        if (!(e & valid))
                            continue;
                        const int head = ((e >> 16) & 255U) * info.kvHeadNum + ((e >> 12) & 15U);
                        const int q = (head * g + ((e >> 8) & 15U)) * m + (e & 15U);
                        writers.emplace_back(q, c);
                        if (i + tableCores >= slots || ((e ^ entries[i + tableCores]) & columnMask) != 0) {
                            writers.emplace_back(bh * g * m + head * n + ((e >> 4) & 15U), c);
                        }
                    }
                    for (auto w : writers)
                        conflict |= owner[w.first] >= 0 && owner[w.first] != w.second;
                    if (conflict) {
                        const uint32_t tag = 1U + (generation++ & 1U);
                        for (int64_t c = 0; c < tableCores; ++c) {
                            const int64_t i = r * tableCores + c;
                            uint32_t& e = entries[i];
                            e |= tag << 27;
                            if (!(e & valid))
                                continue;
                            const int head = ((e >> 16) & 255U) * info.kvHeadNum + ((e >> 12) & 15U);
                            const int q = (head * g + ((e >> 8) & 15U)) * m + (e & 15U);
                            const int kv = bh * g * m + head * n + ((e >> 4) & 15U);
                            const bool publishKv =
                                i + tableCores >= slots || ((e ^ entries[i + tableCores]) & columnMask) != 0;
                            if (!publishKv || owner[kv] < 0) {
                                // dV/dK either stay in L0C or write a previously untouched column.
                                e |= 1U << 30;
                                if (owner[q] < 0)
                                    e |= 1U << 31;
                            }
                        }
                        std::fill(owner.begin(), owner.end(), -1);
                    }
                    for (auto w : writers) {
                        if (owner[w.first] == w.second)
                            entries[r * tableCores + w.second] |= 1U << 29;
                        owner[w.first] = w.second;
                    }
                }
                for (int64_t i = 0; i < slots; i += 2) {
                    const uint64_t lo = entries[i], hi = i + 1 < slots ? entries[i + 1] : 0;
                    const int64_t w = i / 2;
                    int64_t* bank = w < TND_SWIZZLE_PREFIX_NUM       ? tiling.tndPrefix
                                    : w < 2 * TND_SWIZZLE_PREFIX_NUM ? tiling.tndCausalP1
                                                                     : tiling.tndCausalP2;
                    bank[w % TND_SWIZZLE_PREFIX_NUM] = lo | (hi << 32);
                }
                tiling.usedCoreNum = tableCores;
                tiling.detMaxRound = tableRounds;
                tiling.detKind = fag_det::KIND_SMALL_TABLE;
            }
        }
        // Divide (KV column, query group) units evenly across lanes.
        // Distinct columns rotate onto distinct dQ rows each round.
        const int64_t units = bh * n * g;
        const bool packedSegments = info.softcapValue == 0 && paddedTnd && uniformTnd && bh == 8 &&
                                    info.qSeqlen == 1024 && info.kvSeqlen == 1024;
        if ((info.layout == Layout::BSND || packedSegments) && info.maskType == MaskType::NO_MASK && squareGqa &&
            !info.hasUsedLengths && g == 4 && m == 8 && bh * n >= k && info.qkHeadDim == 128 && info.vHeadDim == 128 &&
            bh * g * m <= 16 * TND_SWIZZLE_PREFIX_NUM) {
            tiling.detKind = fag_det_host::KIND_DENSE_SEGMENTS;
            tiling.detBufNum = 1;
            tiling.detPrivDkv = 0;
            tiling.usedCoreNum = k;
            tiling.detMaxRound = ((units + k - 1) / k) * m;
            if (k <= 32 && g <= 16 && tiling.detMaxRound <= TND_SWIZZLE_PREFIX_NUM) {
                const int rounds = tiling.detMaxRound;
                const int qs = bh * g * m;
                int best = std::numeric_limits<int>::max();
                for (int shift = 0; shift < g; ++shift) {
                    std::vector<int> owner(qs + bh * n, -1), tags(rounds);
                    std::vector<uint32_t> local(rounds);
                    int barriers = 0, localFences = 0;
                    for (int r = 0; r < rounds; ++r) {
                        std::vector<std::pair<int, int>> writers;
                        for (int c = 0; c < k; ++c) {
                            const int first = c * units / k, end = (c + 1) * units / k, u = first + r / m;
                            if (u >= end)
                                continue;
                            const int col = u / g, head = col / n, j = col % n, group = (u % g + shift * j) % g;
                            writers.emplace_back((head * g + group) * m + (r + j) % m, c);
                            if ((r + 1) % m == 0 && (u + 1 == end || (u + 1) % g == 0))
                                writers.emplace_back(qs + col, c);
                        }
                        bool conflict = false;
                        for (auto w : writers)
                            conflict |= owner[w.first] >= 0 && owner[w.first] != w.second;
                        if (conflict) {
                            tags[r] = 1 + (barriers++ & 1);
                            std::fill(owner.begin(), owner.end(), -1);
                        }
                        for (auto w : writers) {
                            if (owner[w.first] == w.second)
                                local[r] |= uint32_t{1} << w.second;
                            owner[w.first] = w.second;
                        }
                        localFences += __builtin_popcount(local[r]);
                    }
                    const int cost = barriers * 4 * k + localFences;
                    if (cost < best) {
                        best = cost;
                        tiling.detSegmentEpochs = 1;
                        tiling.detGroupShift = shift;
                        for (int r = 0; r < rounds; ++r) {
                            tiling.tndCausalP1[r] = tags[r];
                            tiling.tndCausalP2[r] = local[r];
                        }
                    }
                }
            }
            // Four bits encode the column that initializes each query row.
            for (int64_t h = 0; h < bh; ++h)
                for (int64_t group = 0; group < g; ++group)
                    for (int64_t row = 0; row < m; ++row) {
                        int64_t earliest = tiling.detMaxRound, first = -1;
                        for (int64_t col = 0; col < n; ++col) {
                            const int64_t physical = (group + g - (tiling.detGroupShift * col) % g) % g;
                            const int64_t u = (h * n + col) * g + physical;
                            const int64_t lane = ((u + 1) * k - 1) / units;
                            const int64_t tick = (u - lane * units / k) * m + (row - col + m) % m;
                            if (tick < earliest) {
                                earliest = tick;
                                first = col;
                            }
                        }
                        const int64_t id = (h * g + group) * m + row;
                        uint64_t word = id % 16 ? static_cast<uint64_t>(tiling.tndPrefix[id / 16]) : 0;
                        tiling.tndPrefix[id / 16] = word | (static_cast<uint64_t>(first) << (4 * (id % 16)));
                    }
        }
        // Split the flattened (head, column, query group, row) range at tile
        // boundaries. Each split column flushes twice, first on the lane
        // starting mid-column and last on the lane ending mid-column.
        if (tiling.detKind == fag_det_host::KIND_DENSE_SEGMENTS && k <= 32 && units * m / k >= g * m) {
            const int total = units * m;
            const int rounds = (total + k - 1) / k;
            const int queries = bh * g * m;
            if (rounds <= TND_SWIZZLE_PREFIX_NUM) {
                // Rotating the flattened (query head, row tile) order can let
                // another lane use its existing FIX epoch for more columns.
                const bool canRotate = info.qSeqlen == 1024 && info.kvSeqlen == 1024 && tiling.qTile == 128 &&
                                       tiling.kvTile == 128 && g == 4;
                int bestCost = std::numeric_limits<int>::max();
                for (int rotate = 0; rotate <= static_cast<int>(canRotate); ++rotate) {
                    std::vector<int> first(queries, -1), owner(queries + bh * n, -1);
                    std::vector<int> tags(rounds);
                    std::vector<uint32_t> fences(rounds);
                    bool valid = true;
                    int epochs = 0;
                    for (int r = 0; valid && r < rounds; ++r) {
                        std::vector<std::pair<int, int>> writes;
                        std::vector<int> current(owner.size(), -1);
                        for (int lane = 0; lane < k; ++lane) {
                            const int t = lane * total / k + r, end = (lane + 1) * total / k;
                            if (t >= end)
                                continue;
                            const int unit = t / m, column = unit / g;
                            const int offset = rotate ? (column % n) / 2 : 0;
                            const int rowGroup = (t % (g * m) + g * m - offset) % (g * m);
                            const int q = (column / n) * g * m + rowGroup;
                            if (current[q] >= 0) {
                                valid = false;
                                break;
                            }
                            writes.emplace_back(q, lane);
                            current[q] = lane;
                            if (first[q] < 0)
                                first[q] = column % n;
                            if (t + 1 == end || (t + 1) % (g * m) == 0) {
                                const int kv = queries + column;
                                if (current[kv] >= 0) {
                                    valid = false;
                                    break;
                                }
                                writes.emplace_back(kv, lane);
                                current[kv] = lane;
                            }
                        }
                        bool shared = false;
                        for (auto w : writes)
                            shared |= owner[w.first] >= 0 && owner[w.first] != w.second;
                        if (shared) {
                            tags[r] = 1 + (epochs++ & 1);
                            std::fill(owner.begin(), owner.end(), -1);
                        }
                        for (auto w : writes) {
                            if (owner[w.first] == w.second)
                                fences[r] |= uint32_t{1} << w.second;
                            owner[w.first] = w.second;
                        }
                    }
                    if (valid && std::find(first.begin(), first.end(), -1) == first.end()) {
                        int cost = 4 * k * epochs;
                        for (uint32_t local : fences)
                            cost += __builtin_popcount(local);
                        if (cost >= bestCost)
                            continue;
                        bestCost = cost;
                        tiling.detTileSegments = rotate ? 2 : 1;
                        tiling.detSegmentEpochs = 1;
                        tiling.detGroupShift = 0;
                        tiling.detMaxRound = rounds;
                        for (int r = 0; r < rounds; ++r) {
                            tiling.tndCausalP1[r] = tags[r];
                            tiling.tndCausalP2[r] = fences[r];
                        }
                        for (int q = 0; q < queries; ++q) {
                            const uint64_t word = q % 16 ? static_cast<uint64_t>(tiling.tndPrefix[q / 16]) : 0;
                            tiling.tndPrefix[q / 16] = word | (static_cast<uint64_t>(first[q]) << (4 * (q % 16)));
                        }
                    }
                }
            }
        }
        const bool denseFixed =
            ((info.layout == Layout::BSND && m >= 16 && m <= 32) || (paddedTnd && uniformTnd && bh == 8 && m == 16)) &&
            !info.hasUsedLengths && info.maskType == MaskType::NO_MASK && squareGqa && g == 4 &&
            info.qkHeadDim == 128 && info.vHeadDim == 128 && info.batch <= 16 && info.kvHeadNum <= 16 &&
            bh * n <= 4 * TND_SWIZZLE_PREFIX_NUM && k + 1 <= TND_SWIZZLE_PREFIX_NUM;
        if ((raggedColumn && paddedTnd) || denseFixed) {
            if (denseFixed) {
                tiling.detSegmentEpochs = 0;
                tiling.detTileSegments = 0;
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
                columns <= 4 * TND_SWIZZLE_PREFIX_NUM && cores + 1 <= TND_SWIZZLE_PREFIX_NUM) {
                std::vector<std::pair<int, uint16_t>> tasks;
                for (uint32_t b = 0; b < info.batch; ++b) {
                    const int tiles = queryTiles(b);
                    for (uint32_t h = 0; h < info.kvHeadNum; ++h) {
                        for (int col = 0; col < tiles; ++col)
                            tasks.emplace_back(tiles, (b << 12) | (h << 8) | col);
                    }
                }
                std::stable_sort(tasks.begin(), tasks.end(), [](auto a, auto b) { return a.first > b.first; });
                std::vector<int> load(cores);
                std::vector<std::vector<uint16_t>> lanes(cores);
                for (auto task : tasks) {
                    const int c = std::min_element(load.begin(), load.end()) - load.begin();
                    lanes[c].push_back(task.second);
                    load[c] += task.first;
                }
                if (g == 4 && m <= 16 && cores <= LEGACY_VARLEN_CORES) {
                    struct WeightedColumn {
                        uint32_t tasks;
                    };
                    std::vector<WeightedColumn> weights;
                    std::vector<uint8_t> owners;
                    std::vector<uint32_t> initial(cores);
                    uint32_t work = 0;
                    for (auto task : tasks) {
                        const uint32_t w = task.first;
                        const auto core = std::min_element(initial.begin(), initial.end()) - initial.begin();
                        owners.push_back(core);
                        weights.push_back({w});
                        initial[core] += w;
                        work += w;
                    }
                    TryTightFullColumnPacking(weights.data(), tasks.size(), cores, work, owners.data());
                    for (auto& lane : lanes)
                        lane.clear();
                    std::fill(load.begin(), load.end(), 0);
                    for (size_t i = 0; i < tasks.size(); ++i) {
                        lanes[owners[i]].push_back(tasks[i].second);
                        load[owners[i]] += tasks[i].first;
                    }
                    // Stagger starting batches to spread simultaneous dQ writes.
                    for (size_t lane = 0; lane < lanes.size(); ++lane) {
                        auto& list = lanes[lane];
                        if (!list.empty())
                            std::rotate(list.begin(), list.begin() + lane % list.size(), list.end());
                    }
                }
                bool planePlan = false;
                if (g == 1 && bh >= k && m <= 16 && info.qkHeadDim == 128 && info.vHeadDim == 128) {
                    std::vector<int> sizes(info.batch);
                    for (uint32_t b = 0; b < info.batch; ++b)
                        sizes[b] = queryTiles(b);
                    if (*std::min_element(sizes.begin(), sizes.end()) >= 2) {
                        std::array<int, 17> cuts{};
                        for (int n : sizes)
                            cuts[n] = n / 2;
                        struct Span {
                            int cost, b, h, first, end;
                        };
                        auto pack = [&](bool save) {
                            std::vector<Span> spans;
                            for (int b = 0; b < static_cast<int>(sizes.size()); ++b) {
                                const int n = sizes[b], cut = cuts[n];
                                for (int h = 0; h < static_cast<int>(info.kvHeadNum); ++h) {
                                    spans.push_back({cut * n, b, h, 0, cut});
                                    spans.push_back({(n - cut) * n, b, h, cut, n});
                                }
                            }
                            std::stable_sort(spans.begin(), spans.end(),
                                             [](auto a, auto b) { return a.cost > b.cost; });
                            std::vector<int> busy(cores);
                            if (save)
                                for (auto& lane : lanes)
                                    lane.clear();
                            for (auto span : spans) {
                                const int lane = std::min_element(busy.begin(), busy.end()) - busy.begin();
                                busy[lane] += span.cost;
                                if (save)
                                    for (int col = span.first; col < span.end; ++col)
                                        lanes[lane].push_back((span.b << 12) | (span.h << 8) | col);
                            }
                            if (save)
                                load = busy;
                            int64_t sum = 0;
                            for (int time : busy)
                                sum += time * time;
                            return std::make_pair(*std::max_element(busy.begin(), busy.end()), sum);
                        };
                        for (int pass = 0; pass < 2; ++pass)
                            for (int n = 16; n >= 2; --n) {
                                if (!cuts[n])
                                    continue;
                                auto score = pack(false);
                                int best = cuts[n];
                                for (int cut = 1; cut <= n / 2; ++cut) {
                                    cuts[n] = cut;
                                    const auto trial = pack(false);
                                    if (trial < score) {
                                        best = cut;
                                        score = trial;
                                    }
                                }
                                cuts[n] = best;
                            }
                        const auto cost = pack(false);
                        if (static_cast<int64_t>(cost.first) * g <= rounds + rounds / 16) {
                            pack(true);
                            planePlan = true;
                            for (int n : sizes)
                                tiling.dqPlaneSplit[n] = cuts[n];
                        }
                    }
                }
                const int64_t balancedRounds = g * *std::max_element(load.begin(), load.end());
                if (planePlan || balancedRounds <= rounds) {
                    std::vector<int> first;
                    tiling.detDqPlanes = planePlan ? 2 : 1;
                    tiling.detDenseFirst = m <= 16 && !planePlan;
                    bool pairedRows = false;
                    if (tiling.detDenseFirst && g == 4) {
                        std::vector<int> lengths(info.batch);
                        for (uint32_t b = 0; b < info.batch; ++b) {
                            lengths[b] = queryTiles(b);
                        }
                        pairedRows = PairDenseColumnRows(lanes, lengths, info.kvHeadNum);
                        if (pairedRows)
                            tiling.detDenseFirst = 3;
                    }
                    if (tiling.detDenseFirst) {
                        first.assign(bh * 16, balancedRounds);
                        for (const auto& lane : lanes) {
                            int step = 0;
                            for (auto task : lane) {
                                const int b = task >> 12, h = (task >> 8) & 15, col = task & 255;
                                const int tiles = queryTiles(b);
                                for (int t = 0; t < tiles; ++t, ++step) {
                                    auto& value = first[(b * info.kvHeadNum + h) * 16 +
                                                        (step + (pairedRows ? 2 * col : col)) % tiles];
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
                                    const int row = (step + (pairedRows ? 2 * col : col)) % tiles;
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
        // Assign complete triangular KV columns to cores. The stored first-row mask
        // identifies the first writer of each dQ tile across all owners of the head.
        if (causal && squareGqa && (info.layout == Layout::BSND || paddedTnd) && !info.hasUsedLengths && g == 1 &&
            m >= 4 && m <= 32 && bh == 32 && info.batch <= 16 && info.kvHeadNum <= 16 && info.qkHeadDim == 128 &&
            info.vHeadDim == 128 && k <= LEGACY_VARLEN_CORES) {
            std::vector<int> lengths;
            for (uint32_t batch = 0; batch < info.batch; ++batch) {
                const int tiles = paddedTnd ? CeilDivU64(info.actualSeqQ[batch], tiling.qTile) : m;
                lengths.insert(lengths.end(), info.kvHeadNum, tiles);
            }
            const auto plan = fag_causal_columns::Make(lengths, k);
            const bool fits = std::all_of(plan.lanes.begin(), plan.lanes.end(), [](const auto& lane) {
                return 4 * lane.size() <= FAGTilingData::MAX_PLANNED_COLUMNS;
            });
            if (fits && plan.steps > 0 && plan.steps <= tiling.detMaxRound) {
                int cursor = 0;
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
                tiling.detKind = fag_det_host::KIND_BALANCED_COLUMN;
                tiling.detDenseFirst = 2;
                tiling.detMaxRound = plan.steps;
                tiling.usedCoreNum = k;
                tiling.detPrivDkv = 1;
                tiling.detBufNum = 1;
            }
        }
        if (tiling.detKind != fag_det_host::KIND_SMALL_TABLE && causal && squareGqa && g > 1 && !info.hasUsedLengths &&
            (info.layout == Layout::BSND || paddedTnd) && info.qkHeadDim == 128 && info.vHeadDim == 128 &&
            info.batch <= 16 && info.kvHeadNum <= 16 && m <= 32 && bh * m <= 2 * TND_SWIZZLE_PREFIX_NUM &&
            k + 1 <= TND_SWIZZLE_PREFIX_NUM) {
            std::vector<int> lengths;
            for (uint32_t b = 0; b < info.batch; ++b) {
                const int nt = paddedTnd ? CeilDivU64(info.actualSeqQ[b], tiling.qTile) : m;
                lengths.insert(lengths.end(), info.kvHeadNum, nt);
            }
            const bool fillGaps = paddedTnd && uniformTnd && g == 4 && bh == 8 && m == 32 && k == 28;
            const auto plan = fag_causal_columns::Make(lengths, k, fillGaps);
            if (plan.steps > 0 && plan.steps < 65536 && static_cast<uint64_t>(plan.steps * g) <= tiling.detMaxRound) {
                uint32_t id = 0;
                for (int lane = 0; lane < k; ++lane) {
                    tiling.tndCausalP1[lane] = id;
                    for (const auto& task : plan.lanes[lane]) {
                        const uint32_t h = task.head % info.kvHeadNum, b = task.head / info.kvHeadNum;
                        const uint32_t desc =
                            (static_cast<uint32_t>(task.start) << 16) | (b << 12) | (h << 8) | task.col;
                        const uint32_t shift = (id % 2) * 32;
                        uint64_t prior = shift ? static_cast<uint64_t>(tiling.tndCausalP2[id / 2]) : 0;
                        tiling.tndCausalP2[id / 2] = prior | (static_cast<uint64_t>(desc) << shift);
                        prior = shift ? static_cast<uint64_t>(tiling.tndPrefix[id / 2]) : 0;
                        tiling.tndPrefix[id / 2] = prior | (static_cast<uint64_t>(task.firstRows) << shift);
                        ++id;
                    }
                }
                tiling.tndCausalP1[k] = id;
                tiling.detKind = fag_det_host::KIND_BALANCED_COLUMN;
                tiling.detMaxRound = plan.steps * g;
                tiling.usedCoreNum = k;
                tiling.detPrivDkv = 1;
                tiling.detBufNum = 1;
            }
        }
        // Divide the dense tile count by weight, retaining whole KV columns.
        // A lane runs its highest head first and its lowest head last. The two
        // pieces of a split head meet across one ordered FIX epoch.
        const bool denseBsndHeads =
            info.layout == Layout::BSND && info.maskType == MaskType::NO_MASK && info.qkHeadDim == info.vHeadDim &&
            ((info.qkHeadDim == 128 && (m == 8 || m == 16)) || (info.qkHeadDim == 256 && m == 8));
        if ((packedHead || denseBsndHeads) && !causal && !info.hasUsedLengths && info.softcapValue == 0 && squareGqa &&
            g == 1 && bh >= 4 * k && bh % k && m >= 8 && m <= 32 && info.qSeqlen == m * tiling.qTile &&
            info.batch <= 255 && info.kvHeadNum <= 16 && k + 1 <= TND_SWIZZLE_PREFIX_NUM) {
            const int64_t headWeight = m * m;
            const auto weight = [&](int64_t id) -> int64_t {
                const int64_t col = id % m;
                return id / m * headWeight + col * m;
            };
            int64_t id = 0, previousWeight = 0, maxLane = 0;
            tiling.tndCausalP1[0] = 0;
            for (int64_t core = 1; core <= k; ++core) {
                const int64_t target = core * bh * headWeight;
                while (id < bh * m && (weight(id) + weight(id + 1)) * k <= 2 * target)
                    ++id;
                tiling.tndCausalP1[core] = id;
                maxLane = std::max(maxLane, weight(id) - previousWeight);
                previousWeight = weight(id);
            }
            tiling.detDenseFirst = 5;
            tiling.detKind = fag_det::KIND_BALANCED_COLUMN;
            tiling.detColumnRounds = headWeight;
            tiling.detMaxRound = maxLane;
            tiling.usedCoreNum = k;
            tiling.detPrivDkv = 1;
            tiling.detBufNum = 1;
        }
        // Divide the triangular tile count by weight, retaining whole KV columns.
        // A lane runs its highest head first and its lowest head last. The two
        // pieces of a split head meet across one ordered FIX epoch.
        if ((info.layout == Layout::BSND || (paddedTnd && uniformTnd && shortPackedTriangle)) && causal &&
            !info.hasUsedLengths && info.softcapValue == 0 && squareGqa && g == 1 && bh >= 4 * k && bh % k &&
            ((m == 3 && info.qSeqlen < m * tiling.qTile && info.qkHeadDim == 128) ||
             (info.qSeqlen == m * tiling.qTile &&
              ((m == 16 && (info.qkHeadDim == 128 || info.qkHeadDim == 256)) || (m == 8 && info.qkHeadDim == 256)))) &&
            info.qkHeadDim == info.vHeadDim && info.batch <= 255 && info.kvHeadNum <= 16 &&
            k + 1 <= TND_SWIZZLE_PREFIX_NUM) {
            const int64_t headWeight = m * (m + 1) / 2;
            const auto weight = [&](int64_t id) -> int64_t {
                const int64_t col = id % m;
                return id / m * headWeight + col * (2 * m - col + 1) / 2;
            };
            // A partial 128-token tail occupies fewer 16x16 MMAD blocks.
            // Split by padded matrix work; keep kernel rounds in task units.
            std::vector<int64_t> columnCost(m + 1, 0);
            const int64_t tailBlocks = CeilDivU64(info.qSeqlen - (m - 1) * tiling.qTile, 16);
            const int64_t fullBlocks = CeilDivU64(tiling.qTile, 16);
            for (int64_t col = 0; col < m; ++col) {
                const int64_t width = col + 1 == m ? tailBlocks : fullBlocks;
                const int64_t height = (m - col - 1) * fullBlocks + tailBlocks;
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
            tiling.detDenseFirst = 5;
            tiling.detKind = fag_det::KIND_BALANCED_COLUMN;
            tiling.detColumnRounds = headWeight;
            tiling.detMaxRound = maxLane;
            tiling.usedCoreNum = k;
            tiling.detPrivDkv = 1;
            tiling.detBufNum = 1;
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
            tiling.detDenseFirst = 6;
            tiling.detKind = fag_det::KIND_BALANCED_COLUMN;
            tiling.detColumnRounds = m;
            tiling.detMaxRound = largest * m;
            tiling.usedCoreNum = k;
            tiling.detPrivDkv = 1;
            tiling.detBufNum = 1;
        }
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
        tiling.deltaOffset = tiling.dqOffset + RoundUpU64(dqWsSize * tiling.detDqPlanes, GM_ALIGNMENT);
        tiling.dkPrivOffset = tiling.deltaOffset + RoundUpU64(deltaWsSize, GM_ALIGNMENT);
        tiling.dvPrivOffset = tiling.dkPrivOffset + RoundUpU64(dkPrivSize, GM_ALIGNMENT);
        tiling.workspaceSize = tiling.dvPrivOffset + RoundUpU64(dvPrivSize, GM_ALIGNMENT);
        if ((info.layout == Layout::BSND || (shortPackedHeads && shortUniformMha)) && !info.hasUsedLengths && g == 1 &&
            m == 4 && n == 4 && info.qSeqlen == 512 && info.kvSeqlen == 512 && info.qkHeadDim == info.vHeadDim &&
            (info.qkHeadDim == 128 || info.qkHeadDim == 256) && bh % k && 4 * (bh % k) <= k &&
            (sel.kind == fag_det_host::KIND_HEAD_DENSE || sel.kind == fag_det_host::KIND_HEAD_CAUSAL)) {
            tiling.tailDqOffset = tiling.workspaceSize;
            tiling.workspaceSize += 4 * (bh % k) * info.qSeqlen * info.qkHeadDim * FP32_BYTES;
        }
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
