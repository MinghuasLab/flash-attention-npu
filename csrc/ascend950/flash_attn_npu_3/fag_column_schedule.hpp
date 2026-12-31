// Copyright (c) 2026, Minghua Shen.
#pragma once
#include "fag_det_schedule.hpp"
#include "fag_det_schedule_host.hpp"

namespace fag_det {
using fag_det_host::KIND_BALANCED_COLUMN;
using fag_det_host::KIND_BAND_COLUMN;
using fag_det_host::KIND_GQA_CAUSAL;
using fag_det_host::KIND_HEAD_CAUSAL;
using fag_det_host::KIND_HEAD_DENSE;
using fag_det_host::KIND_PADDED_COLUMN;
using fag_det_host::KIND_RAGGED_COLUMN;
using fag_det_host::KIND_SHORT_PAIR;
using fag_det_host::KIND_WIDE_PAIR_CAUSAL;

CATLASS_DEVICE bool IsWideDetTnd(uint32_t kind)
{
    return kind == KIND_BAND_COLUMN || kind == KIND_WIDE_PAIR_CAUSAL;
}
using fag_det_host::KIND_TND_GQA_COLUMN;

FAG_DET_AICORE bool OwnsHead(uint32_t kind)
{
    return kind == KIND_HEAD_DENSE || kind == KIND_HEAD_CAUSAL;
}

FAG_DET_AICORE bool SetSingleColumn(Coord& c)
{
    c.valid = true;
    c.foldCount = 1;
    c.foldValid[0] = 1;
    c.foldBatch[0] = c.batch;
    c.foldN2[0] = c.n2;
    c.foldG[0] = c.g;
    c.foldS2[0] = c.s2;
    return true;
}
FAG_DET_AICORE bool CalTNDGqaColumnIndex(const Shape& s, int64_t sequence, int64_t roundsPerColumn, int64_t core,
                                         int64_t round, Coord& out)
{
    out = Coord{};
    const int64_t columns = DetCeil(sequence, s.kvTile);
    const int64_t columnsPerBatch = columns * s.kvHeadNum;
    const int64_t column = (round / roundsPerColumn) * s.coreNum + core;
    if (column >= s.batch * columnsPerBatch) {
        return false;
    }
    const int64_t withinBatch = column % columnsPerBatch;
    const int64_t step = round % roundsPerColumn;
    out.batch = column / columnsPerBatch;
    out.n2 = withinBatch / columns;
    out.g = step / columns;
    out.s2 = withinBatch % columns;
    // Rotate the query tiles so each core writes a distinct dQ tile per round.
    out.s1 = (step + out.s2) % columns;
    return SetSingleColumn(out);
}

template <typename CuPtr, typename PrefixPtr>
FAG_DET_AICORE bool CalTNDGroupedCausalIndex(const Shape& s, CuPtr cuQ, CuPtr cuK, PrefixPtr p0, PrefixPtr p1,
                                             PrefixPtr p2, int64_t maxRound, int64_t core, int64_t round, Coord& out)
{
    if (s.groupNum == 1) {
        return CalTNDCausalIndex(s, cuQ, cuK, p0, p1, p2, maxRound, core, round, out);
    }
    if (s.groupNum <= 0 || maxRound < s.groupNum || round < 1 || round > maxRound) {
        return false;
    }
    // Each pass uses the MHA triangle for one group, so same-round dQ and dKV
    // destinations are distinct. The existing round barrier orders the passes.
    const int64_t roundsPerGroup = maxRound / s.groupNum;
    const int64_t group = (round - 1) / roundsPerGroup;
    Shape oneGroup = s;
    oneGroup.groupNum = 1;
    if (!CalTNDCausalIndex(oneGroup, cuQ, cuK, p0, p1, p2, roundsPerGroup, core, round - group * roundsPerGroup, out)) {
        return false;
    }
    out.g = group;
    out.foldG[0] = group;
    return true;
}

FAG_DET_AICORE bool DecodeWideSwizzle32(uint32_t heads, uint32_t kvHeads, uint32_t cores, uint32_t lane, uint32_t round,
                                        Coord& c)
{
    const uint32_t ordinal = (round / 32U) * cores + lane;
    const uint32_t head = ordinal / 32U;
    if (head >= heads)
        return false;
    c.batch = head / kvHeads;
    c.n2 = head % kvHeads;
    c.s2 = ordinal % 32U;
    c.s1 = (round + c.s2) % 32U;
    return SetSingleColumn(c);
}

// A pair of two-tile causal heads occupies three folded columns.
FAG_DET_AICORE bool DecodeShortFoldGqa(uint32_t heads, uint32_t kvHeads, uint32_t cores, uint32_t lane, uint32_t round,
                                       Coord& c)
{
    const uint32_t ordinal = (round / 4U) * cores + lane;
    const uint32_t pair = ordinal / 3U;
    if (pair >= heads / 2U)
        return false;
    const uint32_t y = ordinal % 3U;
    const uint32_t x = (y + round / 2U) & 1U;
    const bool second = y > x;
    const uint32_t head = 2U * pair + second;
    c.batch = head / kvHeads;
    c.n2 = head % kvHeads;
    c.g = round & 1U;
    c.s1 = second ? 1U - x : x;
    c.s2 = second ? 2U - y : y;
    return SetSingleColumn(c);
}

// Find the first column that reaches this dQ row in the earliest active wave.
FAG_DET_AICORE bool FirstGroupedDq(uint32_t kind, const Shape& shape, int64_t head, int64_t row, int64_t col)
{
    const int64_t m = shape.M();
    const bool folded = kind == KIND_GQA_CAUSAL;
    const bool second = folded && (head & 1) != 0;
    const int64_t width = folded ? m + 1 : m;
    const int64_t start = (folded ? head / 2 : head) * width;
    const int64_t lo = second ? m - row : 0;
    const int64_t hi = second ? m : row;
    const int64_t waveEnd = lo + shape.coreNum - 1 - (start + lo) % shape.coreNum;
    const int64_t first = DetMin(hi, waveEnd);
    return (second ? m - col : col) == first;
}

FAG_DET_AICORE bool DecodeColumnOrLegacy(uint32_t kind, const Shape& s, int64_t round, int64_t core, Coord& out)
{
    RawCoord raw{};
    switch (kind) {
    case KIND_HEAD_DENSE:
    case KIND_HEAD_CAUSAL: {
        const int64_t m = s.M();
        const bool causal = kind == KIND_HEAD_CAUSAL;
        const int64_t tiles = causal ? m * (m + 1) / 2 : m * s.N();
        raw.w = ((round - 1) / tiles) * s.coreNum + core;
        int64_t step = (round - 1) % tiles;
        if (causal) {
            int64_t col = 0;
            while (step >= m - col) {
                step -= m - col;
                ++col;
            }
            raw.s2 = col + 1;
            raw.s1 = col + step + 1;
        } else {
            raw.s1 = step % m + 1;
            raw.s2 = step / m + 1;
        }
        break;
    }
    case KIND_GQA_CAUSAL: {
        // Complete one collision-free folded triangle per query group.
        const int64_t group = (round - 1) % s.groupNum;
        const int64_t foldedRound = (round - 1) / s.groupNum + 1;
        CalLeftUpCausalSwizzleIndex(s.coreNum, s.M(), s.N(), s.Bh(), core, foldedRound, raw, nullptr);
        if (raw.w > 0) {
            raw.w = (raw.w - 1) * s.groupNum + group + 1;
        }
        break;
    }
    default:
        return Decode(static_cast<Kind>(kind), s, round, core, out);
    }
    out = {};
    RawToCoord(s, raw, out);
    return out.valid && SetSingleColumn(out);
}
} // namespace fag_det
