#pragma once

#include "fag_aicpu_probe.h"
#include "fag_tiling.cpp"

#include <cstring>
#include <new>
#include <tuple>

namespace fag_aicpu {
static Status ReadPrefixes(FAGTiling950::FAGInfo& info, const Args& args, int64_t* actualQ, int64_t* actualK)
{
    const auto* q = reinterpret_cast<const int32_t*>(args.qPrefixes);
    const auto* k = reinterpret_cast<const int32_t*>(args.kPrefixes);
    if (info.batch == 0 || info.batch > MAX_BATCH) {
        return Status::InvalidBatch;
    }
    if (q[0] != 0 || k[0] != 0) {
        return Status::InvalidStart;
    }
    bool allNonempty = true;
    for (uint64_t i = 0; i < info.batch; ++i) {
        const int64_t qLen = static_cast<int64_t>(q[i + 1]) - q[i];
        const int64_t kLen = static_cast<int64_t>(k[i + 1]) - k[i];
        if (qLen < 0 || kLen < 0) {
            return Status::NonMonotonic;
        }
        if (static_cast<uint64_t>(qLen) > info.qSeqlen || static_cast<uint64_t>(kLen) > info.kvSeqlen) {
            return Status::AboveMax;
        }
        actualQ[i] = qLen;
        actualK[i] = kLen;
        allNonempty &= qLen != 0 && kLen != 0;
    }
    const auto endQ = static_cast<uint64_t>(q[info.batch]);
    const auto endK = static_cast<uint64_t>(k[info.batch]);
    if (args.exactPacked) {
        if (endQ != info.totalQ || endK != info.totalKv) {
            return Status::PackedMismatch;
        }
    } else if (endQ > info.totalQ || endK > info.totalKv) {
        return Status::AbovePacked;
    }
    const auto* usedQ = reinterpret_cast<const int32_t*>(args.usedQ);
    const auto* usedK = reinterpret_cast<const int32_t*>(args.usedK);
    if (usedQ != nullptr || usedK != nullptr) {
        for (uint64_t i = 0; i < info.batch; ++i) {
            if (usedQ != nullptr && (usedQ[i] < 0 || usedQ[i] > actualQ[i])) {
                return Status::InvalidUsedQ;
            }
            if (usedK != nullptr && (usedK[i] < 0 || usedK[i] > actualK[i])) {
                return Status::InvalidUsedK;
            }
        }
    }
    info.actualSeqQ = allNonempty ? actualQ : nullptr;
    info.actualSeqKv = allNonempty ? actualK : nullptr;
    return Status::Ok;
}
static Args PlanKey(const Args& args)
{
    auto key = args;
    key.qPrefixes = 0;
    key.kPrefixes = 0;
    key.output = 0;
    return key;
}
static auto NumericInfoKey(const FAGTiling950::FAGInfo& info)
{
    return std::tie(info.fixpipeDkScaleExact, info.layout, info.maskType, info.deterministic, info.dqPostAbsorb,
                    info.detSchedule, info.batch, info.qSeqlen, info.kvSeqlen, info.totalQ, info.totalKv, info.qHeadNum,
                    info.kvHeadNum, info.qkHeadDim, info.vHeadDim, info.window_size_left, info.window_size_right,
                    info.aicNum, info.aivNum, info.dqVecNum, info.dkVecNum, info.dvVecNum, info.continuousBlockNum,
                    info.ubSize, info.hasUsedLengths);
}

static auto NumericStridesKey(const FagInputStrides& s)
{
    return std::tie(s.q.batch, s.q.sequence, s.q.head, s.k.batch, s.k.sequence, s.k.head, s.v.batch, s.v.sequence,
                    s.v.head, s.dout.batch, s.dout.sequence, s.dout.head, s.out.batch, s.out.sequence, s.out.head,
                    s.enabled);
}

static auto NumericLaunchKey(const Args& args)
{
    return std::tie(args.directDkv, args.validateOnly, args.exactPacked, args.wideDvCompatible, args.wideDvNonAliased,
                    args.tinyVector, args.baseWorkspace, args.dkWorkspace, args.dvWorkspace);
}

static bool SamePlan(const Args& cached, const Args& current)
{
    return NumericInfoKey(cached.info) == NumericInfoKey(current.info) &&
           std::memcmp(&cached.info.scaleValue, &current.info.scaleValue, sizeof(float)) == 0 &&
           std::memcmp(&cached.info.softcapValue, &current.info.softcapValue, sizeof(float)) == 0 &&
           NumericStridesKey(cached.inputStrides) == NumericStridesKey(current.inputStrides) &&
           NumericLaunchKey(cached) == NumericLaunchKey(current);
}
} // namespace fag_aicpu

__global__ __aicpu__ uint32_t ComputeFAGTilingProbe(void* packed)
{
    const auto& args = *static_cast<const fag_aicpu::Args*>(packed);
    auto info = args.info;
    int64_t qLengths[fag_aicpu::MAX_BATCH];
    int64_t kLengths[fag_aicpu::MAX_BATCH];
    auto status = fag_aicpu::ReadPrefixes(info, args, qLengths, kLengths);
    if (args.validateOnly) {
        *reinterpret_cast<int32_t*>(args.output) = static_cast<int32_t>(status);
        return 0;
    }
    auto* result = reinterpret_cast<fag_aicpu::Result*>(args.output);
    // Async launches always use the generic two-vector entry. Zero is a
    // non-launchable plan, tested by all AIC and AIV before initialization.
    if (args.asyncGeneric) {
        result->tiling.usedCoreNum = 0;
    }
    int32_t state = static_cast<int32_t>(status);
    if (status == fag_aicpu::Status::Ok) {
        const auto* q = reinterpret_cast<const int32_t*>(args.qPrefixes);
        const auto* k = reinterpret_cast<const int32_t*>(args.kPrefixes);
        const auto* usedQ = reinterpret_cast<const int32_t*>(args.usedQ);
        const auto* usedK = reinterpret_cast<const int32_t*>(args.usedK);
        const auto packedQ = static_cast<uint64_t>(q[info.batch]);
        const auto packedK = static_cast<uint64_t>(k[info.batch]);
        if (info.hasUsedLengths) {
            while (info.batch > 1) {
                const auto i = info.batch - 1;
                if ((usedQ ? usedQ[i] : qLengths[i]) != 0 || (usedK ? usedK[i] : kLengths[i]) != 0) {
                    break;
                }
                --info.batch;
            }
        }
        auto* cache = args.cacheEnabled ? reinterpret_cast<fag_aicpu::CachedResult*>(args.output) : nullptr;
        if (cache != nullptr && info.hasUsedLengths) {
            cache->readyState = 0;
            cache = nullptr;
        }
        const auto key = fag_aicpu::PlanKey(args);
        const auto lengthBytes = info.batch * sizeof(int64_t);
        if (cache != nullptr) {
            if (cache->readyState != 0 && fag_aicpu::SamePlan(cache->key, key) &&
                std::memcmp(cache->qLengths, qLengths, lengthBytes) == 0 &&
                std::memcmp(cache->kLengths, kLengths, lengthBytes) == 0) {
                result->status = cache->readyState | fag_aicpu::PLAN_CACHE_HIT;
                return 0;
            }
            cache->readyState = 0;
        }
        const bool direct = args.directDkv && packedK == info.totalKv &&
                            std::none_of(qLengths, qLengths + info.batch, [](int64_t length) { return length == 0; });
        std::memset(&result->tiling, 0, sizeof(result->tiling));
        auto& tiling = *new (&result->tiling) FAGTiling950::FAGTilingData{};
        if (FAGTiling950::GetFAGTilingParam(info, tiling, direct, /*optimizeGqaColumns=*/true) != 0 ||
            tiling.usedCoreNum != info.aicNum) {
            state = static_cast<int32_t>(fag_aicpu::Status::TilingFailed);
        } else {
            tiling.inputStrides = args.inputStrides;
            tiling.wideDvDirect = tiling.wideDvDirect != 0 || (direct && tiling.columnPlanKind == 2U &&
                                                               tiling.earlyDkvCast == 0 && tiling.skipDkvClear != 0);
            if (tiling.wideDvResident != 0 && tiling.legacyVarlenSchedule != 2U && args.wideDvCompatible) {
                tiling.wideDvDirect = args.wideDvNonAliased;
            }
            tiling.tinyVector = args.tinyVector && direct && tiling.shortBiDirUniform != 0 && qLengths[0] == 3 &&
                                kLengths[0] == 3 && packedQ == info.totalQ;
            state = fag_aicpu::PLAN_READY | tiling.columnPlanKind;
            if (tiling.shortQ != 0 || tiling.shortBiDir != 0) {
                state |= fag_aicpu::PLAN_SINGLE_VEC;
            }
            if (tiling.d512Partial != 0) {
                state |= fag_aicpu::PLAN_D512;
            }
            if (tiling.dvOffset == tiling.dkOffset) {
                state |= fag_aicpu::PLAN_NO_DK_WORKSPACE;
            }
            if (tiling.deltaOffset == tiling.dvOffset) {
                state |= fag_aicpu::PLAN_NO_DV_WORKSPACE;
            }
            if (tiling.workspaceSize != fag_aicpu::WorkspaceSize(args, state) ||
                (args.asyncGeneric &&
                 (tiling.columnPlanKind || tiling.shortQ || tiling.shortBiDir || tiling.d512Partial))) {
                result->tiling.usedCoreNum = 0;
                result->status = static_cast<int32_t>(fag_aicpu::Status::TilingFailed);
                return 0;
            }
            if (cache != nullptr) {
                std::memcpy(&cache->key, &key, sizeof(key));
                std::memcpy(cache->qLengths, qLengths, lengthBytes);
                std::memcpy(cache->kLengths, kLengths, lengthBytes);
                cache->readyState = state;
            }
        }
    }
    if (args.asyncGeneric && !(state & fag_aicpu::PLAN_READY)) {
        result->tiling.usedCoreNum = 0;
    }
    result->status = state;
    return 0;
}
