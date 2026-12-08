// Copyright (c) 2026, Minghua Shen.
#ifndef FA950_FWD_TILING_POLICY_H
#define FA950_FWD_TILING_POLICY_H
#include <algorithm>
#include "fwd_resource_plan.h"
#include "tilingdata.h"

namespace fa950_plan {
// Host/AICPU policy: fully masked query rows do not provide Cube work. With
// bottom-right alignment, a finite right bound makes the first Q-K-right rows
// empty. Unlimited-right windows and unmasked attention keep every query row.
inline uint32_t ActiveQueryRows(uint32_t q, uint32_t kv, bool hasMask, int64_t right)
{
    if (kv == 0U)
        return 0U;
    if (!hasMask || right < 0)
        return q;
    const uint64_t rows = uint64_t(kv) + uint64_t(right);
    return rows < q ? static_cast<uint32_t>(rows) : q;
}

// D512 L1 tiling fields, shared by Host tiling and AICPU metadata so the
// device-side address plan always matches. Q/K/V use one slot each, P keeps
// three; QK N is 128 (one KV tile) and K covers the full D.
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

inline uint32_t SelectQueryTile(uint32_t d, uint32_t dv, uint32_t maxQ, uint64_t fullTasks, uint32_t cores,
                                bool isLocal, int64_t left, int64_t right)
{
    // D512 has one legal profile (Q128); skip every small-input or windowed
    // fallback that would select the legacy fixed UB layout.
    if (IsD512(d, dv)) {
        return 128U;
    }
    // A narrow finite window adds masked KV work when Q doubles. Single PV
    // storage also serializes Fixpipe/rescale: use a conservative four-KV-tile
    // window floor there, versus two tiles when both PV stages fit in UB.
    const uint32_t minWindowTiles = OTmpStages(dv) == 1U ? 4U : 2U;
    if (dv > 128U && isLocal && left >= 0 && right >= 0 && uint64_t(left) + right + 1U < minWindowTiles * 128U)
        return 64U;
    return QueryTileForTasks(d, dv, maxQ, fullTasks, cores);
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
    return FdModelSplit(baseNum, coreNum, kvTiles, rowNum,
                        kvTiles < FD_SINGLE_WAVE_KV_TILES && baseNum <= coreNum, splitCap);
}

inline uint32_t FdAutoSplit(uint32_t baseNum, uint32_t coreNum, uint32_t kvTiles, uint32_t rowNum, bool singleRowDecode,
                            uint32_t splitCap = FD_SPLIT_CAP_UNLIMITED)
{
    return singleRowDecode ? FdSplitCount(baseNum, coreNum, kvTiles, rowNum, splitCap)
                           : FdMultiRowSplitCount(baseNum, coreNum, kvTiles, rowNum, splitCap);
}
} // namespace fa950_plan
#endif
