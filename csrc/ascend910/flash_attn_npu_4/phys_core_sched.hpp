// SPDX-License-Identifier: Apache-2.0
// Optional FA4 physical-core scheduler. The 40 KiB control tail holds the
// mode and packed headers, timing records, one 64-byte AIC/AIV mailbox per
// logical core, and up to 256 job indices per physical core.
// Only use a table if calibration observed the same physical core set on
// every pass and the runtime guarantees that set for subsequent launches.
#pragma once

#include <cstdint>
#ifdef __CCE__
#include "kernel_operator.h"
#else
#include <algorithm>
#include <cmath>
#include <cstring>
#endif

namespace fa4_phys_sched {

constexpr uint32_t kMaxPhysCores = 32U;
constexpr uint32_t kMaxJobsPerCore = 256U;
constexpr uint32_t kCtrlHdrOffset = 0U;
constexpr uint32_t kCtrlTimingOffset = 256U;
constexpr uint32_t kCtrlCvPhysOffset = 2304U;
constexpr uint32_t kCtrlTableOffset = 8192U;
constexpr uint32_t kCtrlTailBytes = 40960U;
constexpr uint32_t kL2CoreStridePadElements = 16384U; // 64 KiB for FP32 workspace buffers
constexpr uint16_t kCvPhysSyncMode = 0x0C21U;         // CV_CORE_SYNC=2, flag=12
constexpr uint32_t kCvPhysWaitFlag = 12U;

enum SchedMode : uint32_t {
    kModeUniform = 0U,
    kModePhysTable = 1U,
    kModeCalUniform = 2U,
    kModeCalPhysTable = 3U,
};

#ifdef __CCE__
#define FA4_SCHED_INLINE __aicore__ inline
#else
#define FA4_SCHED_INLINE inline
#endif

FA4_SCHED_INLINE uint32_t PackCoreHeader(uint32_t wsCoreIdx, uint32_t jobCount)
{
    return (wsCoreIdx << 16U) | (jobCount & 0xFFFFU);
}

FA4_SCHED_INLINE uint32_t UnpackWsCoreIdx(uint32_t packed)
{
    return packed >> 16U;
}

FA4_SCHED_INLINE uint32_t UnpackJobCount(uint32_t packed)
{
    return packed & 0xFFFFU;
}

FA4_SCHED_INLINE uint64_t AlignedCoreWorkspaceBase(uint32_t wsCoreIdx, uint32_t slotsPerCore, uint64_t slotElements)
{
    return static_cast<uint64_t>(wsCoreIdx) *
           (static_cast<uint64_t>(slotsPerCore) * slotElements + static_cast<uint64_t>(kL2CoreStridePadElements));
}

#undef FA4_SCHED_INLINE

#ifndef __CCE__
// Both arrays contain numCores entries. weights[i] belongs to activePhysIds[i],
// even when physical IDs are sparse. Only the serialized table uses physical
// IDs as indices. The caller supplies kCtrlTailBytes of writable host memory.
// True means the requested mode was installed, including explicit uniform
// modes. False indicates an invalid request. A writable tail then holds
// a safe uniform fallback, preserving calibration for kModeCalPhysTable.
inline bool BuildDeficitWeightedJobTable(uint8_t* ctrlTail, uint32_t numCores, const uint32_t* activePhysIds,
                                         const double* weights, uint32_t fullJobs, uint32_t tailJobs, double tailWeight,
                                         uint32_t mode)
{
    if (ctrlTail == nullptr) {
        return false;
    }
    std::memset(ctrlTail, 0, kCtrlTailBytes);
    const auto writeWord = [ctrlTail](uint32_t offset, uint32_t value) {
        std::memcpy(ctrlTail + offset, &value, sizeof(value));
    };
    if (mode == kModeCalUniform || mode == kModeCalPhysTable) {
        writeWord(kCtrlHdrOffset, kModeCalUniform);
    }
    if (mode == kModeUniform || mode == kModeCalUniform) {
        return true;
    }
    const uint64_t totalJobs = static_cast<uint64_t>(fullJobs) + tailJobs;
    if ((mode != kModePhysTable && mode != kModeCalPhysTable) || !activePhysIds || !weights || numCores == 0U ||
        numCores > kMaxPhysCores || totalJobs == 0U || totalJobs > numCores * kMaxJobsPerCore ||
        !std::isfinite(tailWeight)) {
        return false;
    }

    bool seen[kMaxPhysCores] = {};
    for (uint32_t i = 0; i < numCores; ++i) {
        const uint32_t p = activePhysIds[i];
        if (p >= kMaxPhysCores || seen[p] || !std::isfinite(weights[i]) || weights[i] <= 0.0) {
            return false;
        }
        seen[p] = true;
    }

    uint32_t count[kMaxPhysCores] = {};
    double work[kMaxPhysCores] = {};
    const double tail = std::clamp(tailWeight, 0.25, 1.0);
    for (uint32_t j = 0; j < totalJobs; ++j) {
        const double cost = j < fullJobs ? 1.0 : tail;
        // Capacity was checked above. Select the first available slot even
        // if every ratio overflows to infinity for very small weights.
        uint32_t best = numCores;
        double bestScore = 0.0;
        for (uint32_t i = 0; i < numCores; ++i) {
            if (count[i] >= kMaxJobsPerCore) {
                continue;
            }
            const double score = (work[i] + 0.5 * cost) / weights[i];
            if (best == numCores || score < bestScore) {
                bestScore = score;
                best = i;
            }
        }
        const uint32_t index = activePhysIds[best] * kMaxJobsPerCore + count[best];
        writeWord(kCtrlTableOffset + index * sizeof(uint32_t), j);
        ++count[best];
        work[best] += cost;
    }
    for (uint32_t i = 0; i < numCores; ++i) {
        writeWord(kCtrlHdrOffset + (1U + activePhysIds[i]) * sizeof(uint32_t), PackCoreHeader(i, count[i]));
    }
    writeWord(kCtrlHdrOffset, mode);
    return true;
}
#else
// Each logical AIC owns a separate aligned 64-byte GM cache line. Both
// paired AIVs only read it. CACHELINE_OUT maintains DCache/GM coherence.
// The flag orders the handoff but does not evict a previous consumer load.
// https://asc.gitcode.com/api/SIMD-API/basic_api/cache_control/DataCacheCleanAndInvalid.html
__aicore__ inline void SyncPhysSlot(__gm__ volatile uint32_t* slot)
{
    AscendC::GlobalTensor<uint32_t> line;
    line.SetGlobalBuffer(const_cast<__gm__ uint32_t*>(slot), 16);
    AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(
        line);
}

__aicore__ inline uint32_t ResolvePhysicalCoreId(__gm__ volatile uint32_t* cvPhysSlot, uint32_t logicalCoreIdx,
                                                 bool syncToAiv)
{
#ifdef __DAV_C220_CUBE__
    (void)logicalCoreIdx;
    const uint32_t physId = static_cast<uint32_t>(get_coreid() & 0x7fU);
    if (syncToAiv) {
        cvPhysSlot[0] = physId;
        SyncPhysSlot(cvPhysSlot);
        dsb(DSB_DDR);
        ffts_cross_core_sync(PIPE_MTE2, kCvPhysSyncMode);
    }
    return physId;
#else
    uint32_t physId = logicalCoreIdx;
    if (syncToAiv) {
        wait_flag_dev(kCvPhysWaitFlag);
        SyncPhysSlot(cvPhysSlot);
        physId = cvPhysSlot[0];
    }
    return physId;
#endif
}

__aicore__ inline void RecordPhysCoreCycles(__gm__ uint64_t* timingBase, uint32_t logicalCoreIdx, uint32_t physId,
                                            uint64_t startCycles)
{
#ifdef __DAV_C220_CUBE__
    const uint64_t endCycles = get_sys_cnt();
    auto* slot = timingBase + static_cast<uint64_t>(logicalCoreIdx) * 8ULL;
    slot[0] = endCycles - startCycles;
    slot[1] = static_cast<uint64_t>(physId);
    dcci(slot, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
#else
    (void)timingBase;
    (void)logicalCoreIdx;
    (void)physId;
    (void)startCycles;
#endif
}
#endif // __CCE__

} // namespace fa4_phys_sched
