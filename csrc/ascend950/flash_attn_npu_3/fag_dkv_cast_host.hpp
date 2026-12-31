// Copyright (c) 2026, Minghua Shen.

#ifndef FLASH_ATTN_NPU_ASCEND950_FAG_DKV_CAST_HOST_HPP
#define FLASH_ATTN_NPU_ASCEND950_FAG_DKV_CAST_HOST_HPP

#include "fag_common.h"
#include "fag_bwd_d512_partial.hpp"
#include "fag_ub_layout.hpp"
#include "fag_det_schedule_host.hpp"

#include <algorithm>
#include <initializer_list>
#include <vector>
#include <ATen/core/Tensor.h>

namespace FAGTiling950 {

inline bool CanCastDetDkInUb(const FAGTilingData& t)
{
    constexpr uint32_t slab = 64 * 128 * sizeof(float) + 16 * 128 * sizeof(uint16_t);
    return t.detPrivDkv && t.detBufNum == 1 && t.wideDvDirect && !t.earlyDkvCast && t.qkHeadDim == 128 &&
           t.vHeadDim == 128 && t.qTile == 128 && t.kvTile == 128 && !t.shortQ && !t.shortBiDir &&
           FagUbLayout::PipelineBytes(t.qTile, false, true) + slab <= t.ubSize;
}

inline uint32_t OwnedHeadDimension(const FAGTilingData& t)
{
    const bool packedTail =
        t.layout == static_cast<uint32_t>(Layout::TND) && t.totalQ == t.batch * 512 && t.totalKv == t.batch * 512;
    if ((!packedTail && t.layout != static_cast<uint32_t>(Layout::BSND)) ||
        (t.detKind != fag_det_host::KIND_HEAD_DENSE && t.detKind != fag_det_host::KIND_HEAD_CAUSAL) || t.qTile != 128 ||
        t.kvTile != 128 || t.qSeqlen != 512 || t.kvSeqlen != 512 || t.groupSize != 1 || t.qkHeadDim != t.vHeadDim)
        return 0;
    return t.qkHeadDim == 128 || t.qkHeadDim == 256 ? t.qkHeadDim : 0;
}

inline bool CanReuseHeadDpForDk(const FAGInfo& info, const FAGTilingData& t)
{
    const bool uniform =
        !info.hasUsedLengths && info.totalQ == info.batch * info.qSeqlen && info.totalKv == info.batch * info.kvSeqlen;
    const bool causalHead = t.detKind == fag_det_host::KIND_HEAD_CAUSAL && t.groupSize == 1 && t.qSeqlen >= 1024 &&
                            t.qSeqlen <= 4096 && t.qSeqlen % 128 == 0;
    const bool shortGrouped = t.detKind == fag_det_host::KIND_GQA_CAUSAL && (t.groupSize == 2 || t.groupSize == 4) &&
                              t.qSeqlen >= 128 && t.qSeqlen <= 512;
    const bool partialCausal = t.detKind == fag_det_host::KIND_BALANCED_COLUMN && t.detDenseFirst == 5 &&
                               t.groupSize == 1 && t.qSeqlen > 256 && t.qSeqlen < 384 && t.detColumnRounds == 6 &&
                               !t.dkCastInUb;
    const bool denseCohort = info.maskType == MaskType::NO_MASK && t.detKind == fag_det_host::KIND_BALANCED_COLUMN &&
                             t.detDenseFirst == 6 && t.groupSize == 1 && (t.qSeqlen == 512 || t.qSeqlen == 2048);
    return uniform &&
           (info.layout == Layout::BSND ||
            (info.layout == Layout::TND &&
             (partialCausal || (shortGrouped && t.qSeqlen == 256 && t.groupSize == 2)))) &&
           ((info.maskType == MaskType::CAUSAL && (causalHead || shortGrouped || partialCausal)) || denseCohort) &&
           t.qSeqlen == t.kvSeqlen && t.wideDvDirect && !t.earlyDkvCast && t.softcapValue == 0 && t.detBufNum == 1 &&
           t.detPrivDkv && t.qTile == 128 && t.kvTile == 128 && t.qkHeadDim == 128 && t.vHeadDim == 128;
}

inline bool IsUniformWideDenseTnd(const FAGTilingData& t)
{
    return t.layout == static_cast<uint32_t>(Layout::TND) && t.maskType == static_cast<uint32_t>(MaskType::NO_MASK) &&
           t.detKind == fag_det_host::KIND_DENSE_SWIZZLE && t.wideDvResident && t.qkHeadDim == 256 &&
           t.vHeadDim == 256 && t.groupSize == 1 && (t.qSeqlen == 512 || t.qSeqlen == 4096) &&
           t.kvSeqlen == t.qSeqlen && t.totalQ == t.batch * t.qSeqlen && t.totalKv == t.batch * t.kvSeqlen;
}

inline bool UseWideDenseSwizzle(const FAGTilingData& t)
{
    return (t.layout == static_cast<uint32_t>(Layout::BSND) || IsUniformWideDenseTnd(t)) &&
           t.maskType == static_cast<uint32_t>(MaskType::NO_MASK) && t.groupSize == 1 &&
           t.detKind == fag_det_host::KIND_DENSE_SWIZZLE && t.detPrivDkv && t.detBufNum == 1 && t.wideDvResident &&
           t.qSeqlen == 4096 && t.kvSeqlen == 4096 && t.qTile == 128 && t.kvTile == 128 && t.qkHeadDim == 256 &&
           t.vHeadDim == 256 && t.detColumnRounds == 32;
}

inline bool UseShortFoldGqa(const FAGTilingData& t)
{
    const bool packed = t.layout == static_cast<uint32_t>(Layout::TND) && t.totalQ == t.batch * t.qSeqlen &&
                        t.totalKv == t.batch * t.kvSeqlen;
    return (t.layout == static_cast<uint32_t>(Layout::BSND) || packed) &&
           t.maskType == static_cast<uint32_t>(MaskType::CAUSAL) && t.groupSize == 2 &&
           t.detKind == fag_det_host::KIND_GQA_CAUSAL && t.detPrivDkv && t.detBufNum == 1 && t.detHeadDkToUb &&
           t.wideDvDirect && t.qSeqlen == 256 && t.kvSeqlen == 256 && t.qTile == 128 && t.kvTile == 128 &&
           t.qkHeadDim == 128 && t.vHeadDim == 128 && t.detColumnRounds == 4 && t.usedCoreNum != 0 &&
           t.usedCoreNum % 3 == 0 && t.batch * t.kvHeadNum % 2 == 0 && t.usedCoreNum <= t.batch * t.kvHeadNum;
}

inline bool UseDetColumns(const FAGTilingData& t)
{
    if (t.layout != static_cast<uint32_t>(Layout::BSND) && t.layout != static_cast<uint32_t>(Layout::TND))
        return false;
    const bool longDenseWide =
        (t.layout == static_cast<uint32_t>(Layout::BSND) || IsUniformWideDenseTnd(t)) &&
        t.maskType == static_cast<uint32_t>(MaskType::NO_MASK) && t.detPrivDkv && t.detBufNum == 1 &&
        t.wideDvResident && t.qkHeadDim == 256 && t.vHeadDim == 256 && t.groupSize == 1 && t.qSeqlen >= 4096 &&
        t.qSeqlen == t.kvSeqlen && t.qTile == 128 && t.kvTile == 128 &&
        (t.detKind == fag_det_host::KIND_DENSE_INDEX || t.detKind == fag_det_host::KIND_DENSE_SWIZZLE);
    return longDenseWide || t.detHeadDkToUb || t.detKind == fag_det_host::KIND_SHORT_PAIR ||
           t.detKind == fag_det_host::KIND_BALANCED_COLUMN || t.detKind == fag_det_host::KIND_RAGGED_COLUMN ||
           fag_det_host::IsWideDetTnd(t.detKind) ||
           (t.detKind == fag_det_host::KIND_GQA_CAUSAL && (t.groupSize == 1 || t.qkHeadDim == 256)) ||
           (t.wideDvResident && t.qSeqlen <= 512);
}

inline bool CanUseTinyCausal(const FAGInfo& info, const FAGTilingData& t, const at::Tensor& q, const at::Tensor& lse,
                             std::initializer_list<const at::Tensor*> reads,
                             std::initializer_list<const at::Tensor*> writes)
{
    if (!info.deterministic || info.maskType != MaskType::CAUSAL || info.softcapValue > 0 || info.qSeqlen != 3 ||
        info.kvSeqlen != 3 || info.batch < 64 || info.qHeadNum != info.kvHeadNum || info.qkHeadDim != 128 ||
        info.vHeadDim != 128 ||
        (q.scalar_type() != at::kBFloat16 && !(info.layout == Layout::TND && q.scalar_type() == at::kHalf)) ||
        !lse.is_contiguous() || lse.scalar_type() != at::kFloat) {
        return false;
    }
    const bool bsnd = info.layout == Layout::BSND && lse.dim() == 3 && lse.size(0) == q.size(0) &&
                      lse.size(1) == q.size(2) && lse.size(2) == 3;
    const bool tnd = info.layout == Layout::TND && t.shortBiDirUniform && info.totalQ == 3 * info.batch &&
                     info.totalKv == info.totalQ && lse.dim() == 2 && lse.size(0) == q.size(1) &&
                     lse.size(1) == q.size(0);
    if (!bsnd && !tnd)
        return false;
    const auto dense = [&](const at::Tensor* t) {
        return t->is_contiguous() && t->sizes() == q.sizes() && t->dtype() == q.dtype();
    };
    for (const auto* w : writes) {
        if (!dense(w) || w->is_alias_of(lse) ||
            std::any_of(reads.begin(), reads.end(), [&](const auto* r) { return w->is_alias_of(*r); }) ||
            std::any_of(writes.begin(), writes.end(), [&](const auto* t) { return w != t && w->is_alias_of(*t); })) {
            return false;
        }
    }
    return std::all_of(reads.begin(), reads.end(), dense);
}

inline bool CanStoreDetColumns(const FAGTilingData& tiling, const at::Tensor& k, const at::Tensor& v,
                               const at::Tensor& dk, const at::Tensor& dv,
                               std::initializer_list<const at::Tensor*> reads, const at::Tensor* cuQ,
                               const at::Tensor* cuKv)
{
    const bool owned =
        tiling.detKind == fag_det_host::KIND_HEAD_DENSE || tiling.detKind == fag_det_host::KIND_HEAD_CAUSAL;
    const bool small = tiling.qkHeadDim == 128 && tiling.vHeadDim == 128;
    const bool denseColumn =
        (tiling.layout == static_cast<uint32_t>(Layout::BSND) || IsUniformWideDenseTnd(tiling)) &&
        (tiling.qSeqlen >= 4096 || tiling.qSeqlen <= 512) &&
        (tiling.detKind == fag_det_host::KIND_DENSE_INDEX || tiling.detKind == fag_det_host::KIND_DENSE_SWIZZLE);
    const bool wide =
        (owned || denseColumn || tiling.detKind == fag_det_host::KIND_GQA_CAUSAL ||
         tiling.detKind == fag_det_host::KIND_RAGGED_COLUMN || tiling.detKind == fag_det_host::KIND_BALANCED_COLUMN ||
         fag_det_host::IsWideDetTnd(tiling.detKind)) &&
        tiling.qkHeadDim == 256 && tiling.vHeadDim == 256;
    // The wide resident kernel casts its final dV tile to either 16-bit output type.
    const bool storeType = k.scalar_type() == at::kBFloat16 || (k.scalar_type() == at::kHalf && tiling.wideDvResident);
    if ((!small && !wide) || !tiling.detPrivDkv ||
        (tiling.detBufNum != 1 && tiling.detKind != fag_det_host::KIND_WIDE_PAIR_CAUSAL) || !storeType ||
        dk.dtype() != k.dtype() || dv.dtype() != v.dtype() || dk.sizes() != k.sizes() || dv.sizes() != v.sizes() ||
        !dk.is_contiguous() || !dv.is_contiguous() || dk.is_alias_of(dv)) {
        return false;
    }
    if ((cuQ && (dk.is_alias_of(*cuQ) || dv.is_alias_of(*cuQ))) ||
        (cuKv && (dk.is_alias_of(*cuKv) || dv.is_alias_of(*cuKv)))) {
        return false;
    }
    return std::none_of(reads.begin(), reads.end(),
                        [&](const at::Tensor* r) { return dk.is_alias_of(*r) || dv.is_alias_of(*r); });
}

// Large batches can assign whole sequences to a core without a column table.
inline bool MayPartitionTnd(const FAGInfo& info)
{
    if (info.layout != Layout::TND || !info.deterministic || info.hasUsedLengths || info.softcapValue != 0 ||
        info.batch < TND_DENSE_PREFIX_NUM || info.aicNum >= TND_DENSE_PREFIX_NUM || info.vHeadDim != 128 ||
        info.qSeqlen <= 128 || info.qSeqlen > 384 || info.kvSeqlen > 384) {
        return false;
    }
    if (info.maskType == MaskType::NO_MASK) {
        return info.qHeadNum == info.kvHeadNum && info.qkHeadDim == 128;
    }
    return info.maskType == MaskType::CAUSAL && info.qHeadNum == 2 * info.kvHeadNum &&
           (info.qkHeadDim == 128 || info.qkHeadDim == 192);
}

// Partition by tile count, so periodic length patterns do not overload a
// subset of cores. A core visits every column and group of each assigned head.
inline bool PlanTndRanges(const FAGInfo& info, FAGTilingData& t)
{
    if (t.legacyVarlenSchedule || t.columnPlanKind || t.qTile != 128 || t.kvTile != 128) {
        return false;
    }
    const auto tiles = [&](uint64_t b) {
        return ((info.actualSeqQ[b] + 127) / 128) * ((info.actualSeqKv[b] + 127) / 128);
    };
    uint64_t total = 0;
    uint64_t totalQ = 0;
    uint64_t totalKv = 0;
    for (uint64_t b = 0; b < info.batch; ++b) {
        const int64_t q = info.actualSeqQ[b];
        const int64_t kv = info.actualSeqKv[b];
        // The first column initializes dQ and every KV column must be visited.
        if (q <= 0 || q > kv || (info.maskType == MaskType::NO_MASK && q != kv)) {
            return false;
        }
        totalQ += q;
        totalKv += kv;
        total += tiles(b);
    }
    if (totalQ != info.totalQ || totalKv != info.totalKv) {
        return false;
    }
    uint64_t done = 0;
    uint64_t b = 0;
    t.tndPrefix[0] = 0;
    for (uint32_t core = 1; core <= t.usedCoreNum; ++core) {
        const uint64_t target = (total * core + t.usedCoreNum - 1) / t.usedCoreNum;
        while (b < info.batch && done < target) {
            done += tiles(b++);
        }
        t.tndPrefix[core] = b;
    }
    t.wideHeadOwn = 1;
    // The checks above ensure column zero covers all dQ rows and every KV column
    // has a first task. For Dqk=192 that task overwrites both dK slices (128 + 64)
    // before any atomic adds. Dv=128 is accumulated in L0C and stored once.
    t.skipDkvClear = 1;
    return true;
}

inline bool MayOwnTndHeads(const FAGInfo& info)
{
    // Short-Q kernels map (batch, head) arithmetically. Only the encoder plan
    // needs a bounded column table.
    const bool canPlan = info.qSeqlen <= 16 || info.batch < TND_DENSE_PREFIX_NUM;
    return info.layout == Layout::TND && info.deterministic && !info.hasUsedLengths && info.batch > 128 && canPlan &&
           info.qHeadNum == info.kvHeadNum && info.qkHeadDim == 128 && info.vHeadDim == 128 && info.softcapValue == 0 &&
           info.maskType != MaskType::BAND && info.qSeqlen <= 384;
}

// Plans the fixed-dimension unmasked BSND/TND kernel. TND passes actual lengths.
inline void PlanDenseBackward(FAGTilingData& t, const FAGInfo& info, const int64_t* seqQ, const int64_t* seqKv)
{
    const bool tnd = info.layout == Layout::TND;
    const bool residentWide = tnd && t.wideDvResident != 0 && t.qkHeadDim == 256 && !t.wideHeadOwn;
    const bool packedColumns = tnd && t.legacyVarlenSchedule == 1U && (t.columnPlanKind == 0 || t.columnPlanKind == 2U);
    const bool dense = (tnd || info.layout == Layout::BSND) && !info.deterministic && !info.hasUsedLengths &&
                       info.maskType == MaskType::NO_MASK && t.softcapValue <= 0 && t.qkHeadDim == t.vHeadDim &&
                       (t.qkHeadDim == 128 || t.qkHeadDim == 256) && t.qTile >= 32 && t.usedCoreNum != 0 && !t.shortQ &&
                       !t.shortBiDir && !t.earlyDkvCast && !t.dkCastInUb &&
                       (residentWide || packedColumns || (!t.wideDvDirect && !t.wideDvResident)) && !t.wideHeadOwn &&
                       (packedColumns || (!t.legacyVarlenSchedule && !t.columnPlanKind)) && !t.d512Partial &&
                       !t.tinyVector;
    const uint64_t kvBytes = t.totalKv * t.kvHeadNum * t.qkHeadDim * sizeof(float);
    const bool fullWorkspace = t.dvOffset - t.dkOffset == kvBytes && t.deltaOffset - t.dvOffset == kvBytes;
    if (!dense || !fullWorkspace || (tnd && (!seqQ || !seqKv)) || FagUbLayout::PipelineBytes(128) > t.ubSize) {
        return;
    }
    const auto ceilDiv = [](uint64_t x, uint64_t y) { return (x + y - 1) / y; };
    const auto qLen = [&](uint64_t b) { return tnd ? static_cast<uint64_t>(seqQ[b]) : t.qSeqlen; };
    const auto kvLen = [&](uint64_t b) { return tnd ? static_cast<uint64_t>(seqKv[b]) : t.kvSeqlen; };
    const uint64_t segments = tnd ? t.batch : 1;
    const uint64_t repeat = tnd ? 1 : t.batch;

    uint64_t columns = 0;
    uint64_t tasks = 0;
    uint64_t coveredKv = 0;
    uint64_t longestKv = 0;
    bool uniformKv = true;
    for (uint64_t b = 0; b < segments; ++b) {
        const uint64_t q = qLen(b);
        const uint64_t kv = kvLen(b);
        uniformKv &= kv == kvLen(0);
        if (q == 0 || kv == 0) {
            continue;
        }
        const uint64_t cols = repeat * t.kvHeadNum * ceilDiv(kv, DEFAULT_KV_TILE);
        columns += cols;
        tasks += cols * t.groupSize * ceilDiv(q, 128);
        coveredKv += repeat * kv;
        longestKv = std::max(longestKv, kv);
    }
    if (tasks == 0 || columns > UINT32_MAX) {
        return;
    }

    const uint64_t wanted = t.qkHeadDim == 128 ? ceilDiv(tasks, 3) + 6 : tasks;
    const uint64_t minCores = std::max<uint64_t>(1, t.usedCoreNum / 4);
    const uint64_t cores = std::min<uint64_t>(t.usedCoreNum, std::max(minCores, wanted));

    std::vector<uint64_t> load(cores, 0);
    uint64_t column = 0;
    for (uint64_t b = 0; b < segments; ++b) {
        const uint64_t q = qLen(b);
        const uint64_t kv = kvLen(b);
        if (q == 0 || kv == 0) {
            continue;
        }
        const uint64_t cols = repeat * t.kvHeadNum * ceilDiv(kv, DEFAULT_KV_TILE);
        const uint64_t perCol = t.groupSize * ceilDiv(q, 128);
        for (uint64_t c = 0; c < cores; ++c) {
            const uint64_t offset = (c + cores - column % cores) % cores;
            if (offset < cols) {
                load[c] += perCol * ceilDiv(cols - offset, cores);
            }
        }
        column += cols;
    }
    const uint64_t whole = *std::max_element(load.begin(), load.end());
    const uint64_t saved = whole - ceilDiv(tasks, cores);
    const bool split =
        tasks > columns && (packedColumns || (columns < cores ? saved >= 1 : saved >= 2 && saved * 10 >= whole));

    if (residentWide && !split) {
        return;
    }
    t.legacyVarlenSchedule = 0;
    t.columnPlanKind = 0;
    t.wideDvResident = 0;
    t.wideDvDirect = 0;
    t.qTile = 128;
    t.kvTile = DEFAULT_KV_TILE;
    t.usedCoreNum = static_cast<uint32_t>(cores);
    t.splitQColumns = split ? static_cast<uint32_t>(columns) : 0;
    if (split && uniformKv && longestKv > DEFAULT_KV_TILE) {
        const uint64_t tiles = ceilDiv(longestKv, DEFAULT_KV_TILE);
        t.kvTile = static_cast<uint32_t>(std::max<uint64_t>(96, ceilDiv(ceilDiv(longestKv, tiles), 16) * 16));
    }
    t.skipDkvClear = !split && coveredKv == t.totalKv;
    t.detMaxRound = tasks;
}

inline uint8_t DenseHalfDim(const FAGTilingData& t)
{
    return !t.deterministic && t.detMaxRound != 0 ? static_cast<uint8_t>(t.qkHeadDim / 2) : 0;
}

inline bool HeadOwned(const FAGTilingData& t)
{
    return t.detSchedule == static_cast<uint32_t>(DetSchedule::HEAD_OWNED);
}

inline int64_t GetBackwardTiling(const FAGInfo& info, FAGTilingData& t, bool direct, bool bf16)
{
    const bool partition = MayPartitionTnd(info);
    const bool shortHalf = info.batch >= TND_DENSE_PREFIX_NUM && info.qSeqlen <= 16 && info.kvSeqlen <= 16;
    if (info.actualSeqQ && info.actualSeqKv && (partition || ((bf16 || shortHalf) && direct && MayOwnTndHeads(info)))) {
        // Build the private-workspace plan. Accept it only when every contribution to
        // a (batch, head) stays on one core, in the same traversal order on each launch.
        FAGInfo privatePlan = info;
        privatePlan.detSchedule = static_cast<uint32_t>(DetSchedule::HEAD_OWNED);
        if (GetFAGTilingParam(privatePlan, t, direct) == 0) {
            if (partition ? PlanTndRanges(info, t) : (t.columnPlanKind == 3 || t.shortQ || t.shortBiDir)) {
                return 0;
            }
        }
    }
    const bool wideDetColumns = info.deterministic && info.layout == Layout::TND &&
                                info.detSchedule == static_cast<uint32_t>(DetSchedule::BN2S2);
    const auto status = GetFAGTilingParam(info, t, direct, wideDetColumns);
    if (status == 0 && info.deterministic && info.qkHeadDim == 192 && info.vHeadDim == 128) {
        // The generic BN2S2 kernel handles independent QK and V dimensions.
        // Head-owned MLA returned above. Check the fallback before dispatch.
        TORCH_CHECK(info.layout == Layout::TND && t.detSchedule == static_cast<uint32_t>(DetSchedule::BN2S2) &&
                        (t.detKind == fag_det_host::KIND_TND_GQA_DENSE || t.detKind == fag_det_host::KIND_TND_DENSE ||
                         t.detKind == fag_det_host::KIND_TND_CAUSAL || t.detKind == fag_det_host::KIND_GQA_CAUSAL ||
                         t.detKind == fag_det_host::KIND_BALANCED_COLUMN),
                    "Unsupported A5 deterministic MLA backward schedule: ", t.detKind);
    }
    if (status == 0 && info.deterministic && info.layout == Layout::TND && info.qkHeadDim == 192 &&
        info.vHeadDim == 128 && info.qHeadNum == 16 && info.kvHeadNum == 8 && info.batch <= 4 &&
        info.maskType == MaskType::CAUSAL && !info.hasUsedLengths && info.softcapValue == 0 && info.qSeqlen == 256 &&
        info.kvSeqlen == 256 && info.actualSeqQ && info.actualSeqKv &&
        std::all_of(info.actualSeqQ, info.actualSeqQ + info.batch, [](auto s) { return s == 256; }) &&
        std::all_of(info.actualSeqKv, info.actualSeqKv + info.batch, [](auto s) { return s == 256; })) {
        t.detKind = fag_det_host::KIND_MLA_COLUMNS;
        t.qTile = t.kvTile = 128;
        t.usedCoreNum = info.aicNum;
        t.detPrivDkv = 0;
        // Each dQ plane belongs to one KV column. The two dK/dV planes
        // belong to the two query groups sharing a KV head.
        const uint64_t qBytes = info.totalQ * info.qHeadNum * 192 * sizeof(float);
        const uint64_t kBytes = info.totalKv * info.kvHeadNum * 192 * sizeof(float);
        const uint64_t vBytes = info.totalKv * info.kvHeadNum * 128 * sizeof(float);
        t.dqOffset = GM_ALIGNMENT;
        t.dkOffset = t.dqOffset + 2 * qBytes;
        t.dvOffset = t.dkOffset + 2 * kBytes;
        t.deltaOffset = t.dvOffset + 2 * vBytes;
        t.workspaceSize = t.deltaOffset + info.totalQ * info.qHeadNum * 8;
    }
    return status;
}

// A direct Fixpipe store must initialize every element of both outputs.
// Dense and right-aligned causal TND visit every KV column for nonempty Q.
// A band, a used-length cap, or an unused packed tail can leave holes.
inline bool AllowsDirectDkvSchedule(const FAGInfo& info)
{
    return info.layout == Layout::TND && (!info.deterministic || MayOwnTndHeads(info) || MayPartitionTnd(info)) &&
           info.maskType != MaskType::BAND && info.softcapValue <= 0.0f && !info.hasUsedLengths &&
           info.qkHeadDim <= 128 && info.vHeadDim <= 128 && info.qkHeadDim % 16 == 0 && info.vHeadDim % 16 == 0;
}

inline void CheckBackwardGradientOutputs(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                         const at::Tensor& dq, const at::Tensor& dk, const at::Tensor& dv,
                                         std::initializer_list<const at::Tensor*> inputs)
{
    TORCH_CHECK(dq.sizes() == q.sizes() && dk.sizes() == k.sizes() && dv.sizes() == v.sizes(),
                "mha_bwd: dq/dk/dv must match q/k/v shapes");
    TORCH_CHECK(dq.dtype() == q.dtype() && dk.dtype() == q.dtype() && dv.dtype() == q.dtype(),
                "mha_bwd: dq/dk/dv must match q dtype");
    TORCH_CHECK(!dq.is_alias_of(dk) && !dq.is_alias_of(dv) && !dk.is_alias_of(dv),
                "mha_bwd: dq/dk/dv must not share storage with each other");
    for (const auto* grad : {&dq, &dk, &dv}) {
        TORCH_CHECK(grad->is_contiguous() && grad->device() == q.device(),
                    "mha_bwd: gradients must be contiguous and on the q device");
        TORCH_CHECK(std::none_of(inputs.begin(), inputs.end(),
                                 [&](const at::Tensor* input) { return input && grad->is_alias_of(*input); }),
                    "mha_bwd: dq/dk/dv must not share storage with backward inputs");
    }
}

inline bool MayWriteDkvDirect(const FAGInfo& info, const at::Tensor& k, const at::Tensor& v, const at::Tensor& dk,
                              const at::Tensor& dv, std::initializer_list<const at::Tensor*> otherTensors)
{
    const bool ineligibleForDirectCast = !AllowsDirectDkvSchedule(info) || dk.sizes() != k.sizes() ||
                                         dv.sizes() != v.sizes() || dk.dtype() != k.dtype() || dv.dtype() != v.dtype();
    if (ineligibleForDirectCast || dk.is_alias_of(k) || dk.is_alias_of(v) || dv.is_alias_of(k) || dv.is_alias_of(v) ||
        dk.is_alias_of(dv)) {
        return false;
    }

    return std::none_of(otherTensors.begin(), otherTensors.end(),
                        [&](const at::Tensor* tensor) { return dk.is_alias_of(*tensor) || dv.is_alias_of(*tensor); });
}

inline bool CanWriteDkvDirect(const FAGInfo& info, const std::vector<int64_t>& queryLengths, int64_t kvEnd,
                              const at::Tensor& k, const at::Tensor& v, const at::Tensor& dk, const at::Tensor& dv,
                              std::initializer_list<const at::Tensor*> otherTensors)
{
    return kvEnd == k.size(0) && kvEnd == v.size(0) &&
           std::none_of(queryLengths.begin(), queryLengths.end(), [](int64_t length) { return length == 0; }) &&
           MayWriteDkvDirect(info, k, v, dk, dv, otherTensors);
}

inline void ConfigureDetStores(FAGTilingData& t, const FAGInfo& info, bool softcap, const at::Tensor& q,
                               const at::Tensor& k, const at::Tensor& v, const at::Tensor& out, const at::Tensor& dout,
                               const at::Tensor& lse, const at::Tensor& dq, const at::Tensor& dk, const at::Tensor& dv,
                               const at::Tensor* cuQ, const at::Tensor* cuKv)
{
    if (HeadOwned(t)) {
        t.tinyVector = CanUseTinyCausal(info, t, q, lse, {&q, &k, &v, &out, &dout}, {&dq, &dk, &dv}) &&
                       (!cuQ || !dq.is_alias_of(*cuQ)) && (!cuKv || !dq.is_alias_of(*cuKv));
        return;
    }
    if (!info.deterministic)
        return;
    const bool uniformHead =
        info.layout == Layout::TND && !info.hasUsedLengths && info.totalQ == info.batch * info.qSeqlen &&
        info.totalKv == info.batch * info.kvSeqlen &&
        ((info.maskType == MaskType::NO_MASK && t.detKind == fag_det_host::KIND_HEAD_DENSE) ||
         (info.maskType == MaskType::CAUSAL && info.qSeqlen == 512 && t.detKind == fag_det_host::KIND_HEAD_CAUSAL));
    if (info.layout != Layout::BSND && !uniformHead && !IsUniformWideDenseTnd(t) &&
        t.detKind != fag_det_host::KIND_GQA_CAUSAL && t.detKind != fag_det_host::KIND_BALANCED_COLUMN &&
        t.detKind != fag_det_host::KIND_RAGGED_COLUMN && t.detKind != fag_det_host::KIND_PADDED_COLUMN &&
        !fag_det_host::IsWideDetTnd(t.detKind))
        return;
    t.wideDvDirect = CanStoreDetColumns(t, k, v, dk, dv, {&q, &k, &v, &out, &dout, &dq, &lse}, cuQ, cuKv);
    t.earlyDkvCast =
        t.wideDvDirect && info.fixpipeDkScaleExact && (info.qkHeadDim == 128 || fag_det_host::IsWideDetTnd(t.detKind));
    t.detHeadDkToUb = CanReuseHeadDpForDk(info, t);
    if (!softcap && (t.groupSize == 4 || t.detDenseFirst == 2) && t.detKind == fag_det_host::KIND_BALANCED_COLUMN &&
        CanCastDetDkInUb(t))
        t.dkCastInUb = 1;
    t.tinyVector = CanUseTinyCausal(info, t, q, lse, {&q, &k, &v, &out, &dout}, {&dq, &dk, &dv});
}

inline void ConfigureDetColumns(FagD512PartialLaunchArgs& args, const FAGTilingData& t, bool singleVec,
                                const at::Tensor& q)
{
    // GetFAGTilingParam enables shortQ/shortBiDir only outside ordered rounds.
    // Keep the launchers in sync if a future deterministic schedule changes this.
    TORCH_CHECK(!singleVec || HeadOwned(t), "FAG950 deterministic single-vector launch requires HEAD_OWNED");
    args.detMlaColumns = t.detKind == fag_det_host::KIND_MLA_COLUMNS;
    if (args.detMlaColumns)
        return;
    args.headOwned = HeadOwned(t);
    if (args.headOwned) {
        args.plannedHeads = t.columnPlanKind == 3;
        return;
    }
    const bool bf16 = q.scalar_type() == at::kBFloat16;
    const bool fp16 = q.scalar_type() == at::kHalf;
    const bool full = bf16 && !singleVec && !args.isSoftcap;
    const bool uniform = full && !args.seqUsedQ && !args.seqUsedKv;
    const bool wideDetUniform = (bf16 || fp16) && !singleVec && !args.isSoftcap && !args.seqUsedQ && !args.seqUsedKv;
    args.groupedDkInUb = full && t.dkCastInUb && (t.groupSize == 4 || t.detDenseFirst == 2) &&
                         t.detKind == fag_det_host::KIND_BALANCED_COLUMN;
    args.groupedHeadCount = t.groupSize;
    args.wideDenseSwizzle = uniform && UseWideDenseSwizzle(t);
    args.shortPair = t.detKind == fag_det_host::KIND_SHORT_PAIR;
    TORCH_CHECK(!args.shortPair || t.layout == static_cast<uint32_t>(Layout::TND),
                "FAG950 short-pair tiling requires TND layout");
    args.shortFoldGqa = uniform && UseShortFoldGqa(t);
    args.fixedDetDim = uniform ? OwnedHeadDimension(t) : 0;
    args.wideDetTnd = wideDetUniform && fag_det_host::IsWideDetTnd(t.detKind) && t.wideDvDirect && t.earlyDkvCast;
    TORCH_CHECK(!fag_det_host::IsWideDetTnd(t.detKind) || args.wideDetTnd,
                "FAG950 wide deterministic TND tiling requires direct BF16/FP16 dK/dV outputs");
    args.useDetColumns = args.wideDetTnd || args.fixedDetDim || UseDetColumns(t);
}

} // namespace FAGTiling950

#endif
