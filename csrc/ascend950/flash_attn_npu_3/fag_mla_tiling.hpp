// Copyright (c) 2026, Minghua Shen.
#ifndef FLASH_ATTN_FAG_MLA_TILING_HPP
#define FLASH_ATTN_FAG_MLA_TILING_HPP

#include <algorithm>
#include <cmath>
#include "fag_mla_tiling_data.hpp"

namespace FAGTiling950 {

// CPU lengths validated by the public Host entry. Region lengths describe
// packed offsets; used lengths describe the effective attention problem.
struct MlaSequenceInfo {
    uint64_t batch = 0;
    const int64_t* regionQ = nullptr;
    const int64_t* regionKv = nullptr;
    const int32_t* usedQ = nullptr;
    const int32_t* usedKv = nullptr;
};

inline uint64_t MlaQueryLength(const FAGInfo& info, const MlaSequenceInfo& seq, uint64_t batch)
{
    return seq.usedQ ? seq.usedQ[batch] : (seq.regionQ ? seq.regionQ[batch] : info.qSeqlen);
}

inline uint64_t MlaKvLength(const FAGInfo& info, const MlaSequenceInfo& seq, uint64_t batch)
{
    return seq.usedKv ? seq.usedKv[batch] : (seq.regionKv ? seq.regionKv[batch] : info.kvSeqlen);
}

inline bool MlaUsesFullSequences(const FAGInfo& info, const MlaSequenceInfo& seq)
{
    if (info.layout != Layout::TND) {
        return true;
    }
    for (uint64_t b = 0; b < seq.batch; ++b) {
        if (MlaQueryLength(info, seq, b) != static_cast<uint64_t>(seq.regionQ[b]) ||
            MlaKvLength(info, seq, b) != static_cast<uint64_t>(seq.regionKv[b])) {
            return false;
        }
    }
    return true;
}

inline bool MlaHasFullRegions(const FAGInfo& info, const MlaSequenceInfo& seq)
{
    if (info.layout != Layout::TND) {
        return true;
    }
    uint64_t totalQ = 0, totalKv = 0;
    for (uint64_t b = 0; b < info.batch; ++b) {
        if (MlaQueryLength(info, seq, b) != static_cast<uint64_t>(seq.regionQ[b]) ||
            MlaKvLength(info, seq, b) != static_cast<uint64_t>(seq.regionKv[b])) {
            return false;
        }
        totalQ += seq.regionQ[b];
        totalKv += seq.regionKv[b];
    }
    return totalQ == info.totalQ && totalKv == info.totalKv;
}

// Layouts supported by the paired-head rectangular mapper.
inline bool MlaHasUniformSwizzleLayout(const FAGInfo& info, const MlaSequenceInfo& seq)
{
    if (info.maskType != MaskType::CAUSAL || !MlaUsesFullSequences(info, seq)) {
        return false;
    }
    if (info.layout == Layout::BSND) {
        return true;
    }
    if (info.layout != Layout::TND || seq.regionQ == nullptr || seq.regionKv == nullptr) {
        return false;
    }
    for (uint64_t b = 0; b < info.batch; ++b) {
        if (static_cast<uint64_t>(seq.regionQ[b]) != info.qSeqlen ||
            static_cast<uint64_t>(seq.regionKv[b]) != info.kvSeqlen) {
            return false;
        }
    }
    return true;
}

inline bool MlaCanWriteDkvDirect(const FAGInfo& info, const FAGTilingData& tiling)
{
    if ((info.maskType != MaskType::NO_MASK && info.maskType != MaskType::CAUSAL) ||
        (info.layout != Layout::TND && info.layout != Layout::BSND) || info.qHeadNum != info.kvHeadNum ||
        info.batch == 0 ||
        (info.layout == Layout::TND && (info.actualSeqQ == nullptr || info.actualSeqKv == nullptr))) {
        return false;
    }
    bool singleQueryTile = true, alignedColumns = true;
    uint64_t tasks = 0, totalQ = 0, totalKv = 0;
    for (uint64_t b = 0; b < info.batch; ++b) {
        const uint64_t q = info.actualSeqQ ? info.actualSeqQ[b] : info.qSeqlen;
        const uint64_t kv = info.actualSeqKv ? info.actualSeqKv[b] : info.kvSeqlen;
        if (q == 0 || kv == 0) {
            return false;
        }
        const uint64_t qTiles = (q + tiling.qTile - 1) / tiling.qTile;
        const uint64_t kvTiles = (kv + tiling.kvTile - 1) / tiling.kvTile;
        singleQueryTile = singleQueryTile && qTiles == 1;
        alignedColumns =
            alignedColumns && tasks % tiling.continuousBlockNum == 0 && tiling.continuousBlockNum % qTiles == 0;
        tasks += info.qHeadNum * qTiles * kvTiles;
        totalQ += q;
        totalKv += kv;
    }
    // Direct output requires complete, exclusive ownership, including tails.
    return totalQ == info.totalQ && totalKv == info.totalKv &&
           (singleQueryTile || (info.maskType == MaskType::NO_MASK && alignedColumns &&
                                tasks % (tiling.usedCoreNum * tiling.continuousBlockNum) == 0));
}

// Bound the packed Q/dO/O/dQ and K/V/dK/dV working set before any direct stores.
inline uint64_t MlaWorkingSetBytes(const FAGInfo& info)
{
    constexpr uint64_t inputBytes = sizeof(uint16_t); // FP16/BF16 MLA only
    const uint64_t qBytes = (info.qkHeadDim + 2 * info.vHeadDim) * inputBytes + info.qkHeadDim * sizeof(float);
    const uint64_t kvBytes = (info.qkHeadDim + info.vHeadDim) * (inputBytes + sizeof(float));
    return info.totalQ * info.qHeadNum * qBytes + info.totalKv * info.kvHeadNum * kvBytes;
}

inline bool MlaUseCausalSwizzle(const FAGInfo& info, const FAGTilingData& t, uint64_t l2Bytes)
{
    if ((info.layout != Layout::TND && info.layout != Layout::BSND) || info.maskType != MaskType::CAUSAL ||
        l2Bytes == 0 || t.qTile != t.kvTile || t.qTile == 0 || info.qSeqlen != info.kvSeqlen ||
        info.qSeqlen % t.qTile != 0 || info.qHeadNum % 2 != 0) {
        return false;
    }
    const uint64_t tiles = info.qSeqlen / t.qTile;
    const uint64_t pairs = info.batch * info.qHeadNum / 2;
    if (tiles < 2 || t.usedCoreNum == 0 || t.usedCoreNum != t.aicNum || pairs * (tiles + 1) < t.usedCoreNum) {
        return false;
    }
    return MlaWorkingSetBytes(info) > l2Bytes;
}

inline bool MlaUseTndCausalSwizzle(const FAGInfo& info, const MlaSequenceInfo& seq, const FAGTilingData& t)
{
    if (info.layout != Layout::TND || info.maskType != MaskType::CAUSAL || t.qTile != 128 || t.kvTile != 128 ||
        info.qSeqlen < 1024 || info.qHeadNum % 2 != 0 || t.groupSize != 1 || info.batch == 0) {
        return false;
    }
    for (uint64_t b = 0; b < info.batch; ++b) {
        const uint64_t q = MlaQueryLength(info, seq, b), kv = MlaKvLength(info, seq, b);
        if (q == 0 || q != kv || q % t.qTile != 0) {
            return false;
        }
    }
    return true;
}

inline bool MlaNeedsL2Size(const FAGInfo& info, const MlaSequenceInfo& seq, const FAGTilingData& t)
{
    return MlaHasUniformSwizzleLayout(info, seq) || MlaUseTndCausalSwizzle(info, seq, t);
}

// The swizzle's partial round starts at core zero in every packed region.
// Prefer whole-column partitions when the excess is larger than a virtual column.
inline bool PlanMlaWeightedTndColumns(const FAGInfo& info, const MlaSequenceInfo& seq, const FAGTilingData& t,
                                      MlaPlan& plan)
{
    if (info.batch < 2 || t.usedCoreNum == 0 || t.usedCoreNum > LEGACY_VARLEN_CORES) {
        return false;
    }
    uint64_t swizzlePeak = 0;
    uint64_t totalTiles = 0;
    uint64_t totalColumns = 0;
    uint64_t maxColumnTiles = 0;
    for (uint64_t b = 0; b < info.batch; ++b) {
        const uint64_t tiles = MlaQueryLength(info, seq, b) / t.qTile;
        const uint64_t virtualColumns = (tiles + 1) * (info.qHeadNum / 2);
        swizzlePeak += (virtualColumns + t.usedCoreNum - 1) / t.usedCoreNum * tiles;
        totalTiles += virtualColumns * tiles;
        totalColumns += info.qHeadNum * tiles;
        maxColumnTiles = std::max(maxColumnTiles, tiles);
    }
    const uint64_t ideal = (totalTiles + t.usedCoreNum - 1) / t.usedCoreNum;
    if (swizzlePeak <= ideal + maxColumnTiles) {
        return false;
    }

    // Charge once for loading each KV column in addition to its valid Q tiles.
    auto partition = [&](uint64_t limit, bool record) {
        uint32_t core = 0;
        uint64_t weight = 0, task = 0, start = 0, peak = 0;
        for (uint64_t b = 0; b < info.batch; ++b) {
            const uint64_t tiles = MlaQueryLength(info, seq, b) / t.qTile;
            for (uint64_t head = 0; head < info.qHeadNum; ++head) {
                for (uint64_t valid = tiles; valid != 0; --valid) {
                    if (weight + valid + 1 > limit) {
                        peak = std::max(peak, task - start);
                        if (++core == t.usedCoreNum) {
                            return uint64_t{0};
                        }
                        start = task;
                        weight = 0;
                        if (record) {
                            plan.weightedTaskStarts[core] = task;
                        }
                    }
                    weight += valid + 1;
                    task += valid;
                }
            }
        }
        if (record) {
            for (uint32_t c = core + 1; c <= t.usedCoreNum; ++c) {
                plan.weightedTaskStarts[c] = task;
            }
        }
        return std::max(peak, task - start);
    };
    uint64_t lo = maxColumnTiles + 1;
    uint64_t hi = totalTiles + totalColumns;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (partition(mid, false) != 0) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    const uint64_t weightedPeak = partition(lo, true);
    if (weightedPeak >= swizzlePeak) {
        return false;
    }
    return true;
}

inline bool MlaUseTileGradientPost(const FAGInfo& info, const MlaSequenceInfo& seq, const FAGTilingData& t)
{
    if ((info.layout != Layout::TND && info.layout != Layout::BSND) || info.softcapValue != 0 ||
        (info.maskType != MaskType::NO_MASK && info.maskType != MaskType::CAUSAL) || t.groupSize != 1 ||
        info.qSeqlen > t.qTile || info.kvSeqlen > t.kvTile || info.batch == 0 || !MlaHasFullRegions(info, seq)) {
        return false;
    }
    for (uint64_t b = 0; b < info.batch; ++b) {
        const uint64_t q = MlaQueryLength(info, seq, b), kv = MlaKvLength(info, seq, b);
        if (q == 0 || kv == 0 || q > t.qTile || kv > t.kvTile) {
            return false;
        }
    }
    return true;
}

inline void PlanMlaGradientOwnership(const FAGInfo& info, const MlaSequenceInfo& seq, const FAGTilingData& t,
                                     MlaPlan& plan)
{
    if (!plan.enableDenseOpt || plan.finishTile || (t.groupSize != 1 && info.qSeqlen <= t.qTile) ||
        info.softcapValue != 0 || (info.layout != Layout::TND && info.layout != Layout::BSND)) {
        return;
    }
    if (info.maskType != MaskType::NO_MASK) {
        plan.ownDkv = info.maskType == MaskType::CAUSAL && t.earlyDkvCast != 0;
        return;
    }
    if (info.batch == 0 || t.usedCoreNum == 0 || t.continuousBlockNum == 0 ||
        (t.groupSize > 1 && (info.qSeqlen <= t.qTile || info.kvSeqlen > t.kvTile)) ||
        (info.qSeqlen > t.continuousBlockNum * t.qTile && info.kvSeqlen > t.kvTile) || !MlaHasFullRegions(info, seq)) {
        return;
    }
    bool singleKvTile = true, singleQueryTile = true, alignedColumns = t.groupSize == 1;
    uint64_t tasks = 0;
    for (uint64_t b = 0; b < info.batch; ++b) {
        const uint64_t q = MlaQueryLength(info, seq, b), kv = MlaKvLength(info, seq, b);
        if (q == 0 || kv == 0) {
            return;
        }
        const uint64_t qTiles = (q + t.qTile - 1) / t.qTile;
        const uint64_t kvTiles = (kv + t.kvTile - 1) / t.kvTile;
        singleKvTile = singleKvTile && kvTiles == 1;
        singleQueryTile = singleQueryTile && qTiles == 1;
        alignedColumns = alignedColumns && tasks % t.continuousBlockNum == 0 && t.continuousBlockNum % qTiles == 0;
        tasks += info.qHeadNum * qTiles * kvTiles;
    }
    alignedColumns = alignedColumns && tasks % (static_cast<uint64_t>(t.usedCoreNum) * t.continuousBlockNum) == 0;
    plan.ownDq = singleKvTile;
    plan.ownDkv = t.groupSize == 1 && (singleQueryTile || alignedColumns);
}

// Called only for non-deterministic Dqk=192/Dv=128 MLA, after common tiling.
// This owns all static choices shared by the v3 and v4 Host entries.
inline MlaPlan BuildMlaPlan(const FAGInfo& info, const MlaSequenceInfo& seq, FAGTilingData& t, uint64_t l2Bytes)
{
    MlaPlan plan{};
    // Keep the upstream KV-column pairing stride for masked fallback layouts.
    for (uint64_t b = 0; b < info.batch; ++b) {
        const uint64_t kvTiles = (MlaKvLength(info, seq, b) + t.kvTile - 1) / t.kvTile;
        const uint32_t pairs = static_cast<uint32_t>((kvTiles + 1) / 2);
        if (pairs > plan.causalPairStride) {
            plan.causalPairStride = pairs;
        }
    }
    t.continuousBlockNum = info.qSeqlen < 16384 ? 6 : (info.qSeqlen / 16384) * 8;
    if ((info.layout == Layout::TND || info.layout == Layout::BSND) && info.maskType == MaskType::NO_MASK &&
        info.qSeqlen >= 4096) {
        t.continuousBlockNum = 32;
    }
    // Scaled Fixpipe can add scalar rounding relative to FP32 Post scaling.
    // Reuse the common path's precision contract for direct scaled stores.
    if (info.fixpipeDkScaleExact && info.softcapValue == 0 && MlaUsesFullSequences(info, seq) &&
        MlaCanWriteDkvDirect(info, t)) {
        t.earlyDkvCast = 1;
    }
    if (info.maskType == MaskType::NO_MASK && t.groupSize > 1 && info.qSeqlen <= t.qTile) {
        plan.enableDenseOpt = 0;
        plan.enableTilePost = 0;
    } else if (t.groupSize == 1 && info.qSeqlen <= t.qTile && info.kvSeqlen <= t.kvTile) {
        plan.enableDenseOpt = 0;
    }
    plan.finishTile = info.fixpipeDkScaleExact && plan.enableTilePost && MlaUseTileGradientPost(info, seq, t);
    if (info.maskType == MaskType::NO_MASK) {
        plan.schedule = MlaSchedule::INTERLEAVED;
    } else if (MlaUseTndCausalSwizzle(info, seq, t)) {
        // Physical columns spread batch/head working sets across cores. Keep
        // the swizzle's cross-core reuse when they do not fit in L2.
        const bool fitsL2 = l2Bytes != 0 && MlaWorkingSetBytes(info) <= l2Bytes;
        plan.schedule = fitsL2 && PlanMlaWeightedTndColumns(info, seq, t, plan) ? MlaSchedule::TND_WEIGHTED_COLUMNS
                                                                                : MlaSchedule::TND_CAUSAL_SWIZZLE;
    } else if (MlaUseCausalSwizzle(info, t, MlaHasUniformSwizzleLayout(info, seq) ? l2Bytes : 0)) {
        plan.schedule = MlaSchedule::CAUSAL_SWIZZLE;
    } else if (info.maskType == MaskType::CAUSAL && (info.layout == Layout::TND || info.layout == Layout::BSND)) {
        plan.schedule = MlaSchedule::INTERLEAVED;
        plan.contiguousTasks = (t.groupSize == 1 && info.qSeqlen <= t.qTile && info.kvSeqlen <= t.kvTile) ||
                               (info.layout == Layout::BSND && t.groupSize > 1 && info.qSeqlen > t.qTile &&
                                info.qSeqlen < 2 * t.qTile && info.batch <= 2);
    }
    // For a single shared KV head assign an integral number of Q heads to each lane.
    // The decoder traverses all local heads of a column before replacing K and V.
    if (plan.schedule == MlaSchedule::INTERLEAVED && info.maskType == MaskType::CAUSAL && info.batch == 1 &&
        info.kvHeadNum == 1 && !info.hasUsedLengths && info.softcapValue == 0 && info.qSeqlen > t.qTile &&
        info.qSeqlen <= 2 * t.qTile && info.kvSeqlen >= info.qSeqlen && info.kvSeqlen <= 3 * t.kvTile &&
        t.usedCoreNum && t.groupSize >= 2 * t.usedCoreNum && t.groupSize % t.usedCoreNum == 0 &&
        MlaHasFullRegions(info, seq)) {
        plan.contiguousTasks = 1;
        plan.localHeads = t.groupSize / t.usedCoreNum;
    }
    const bool ownsCompleteColumns =
        plan.schedule == MlaSchedule::TND_CAUSAL_SWIZZLE || plan.schedule == MlaSchedule::TND_WEIGHTED_COLUMNS;
    // Each of these schedules visits a full KV column on one AIC. Fixpipe accepts
    // a normal FP32 scale and uses its leading ten mantissa bits.
    if (ownsCompleteColumns && !info.hasUsedLengths && info.softcapValue == 0 && info.scaleValue > 0 &&
        std::isnormal(info.scaleValue) && MlaHasFullRegions(info, seq)) {
        t.earlyDkvCast = 1;
    }
    PlanMlaGradientOwnership(info, seq, t, plan);
    return plan;
}

} // namespace FAGTiling950
#endif
