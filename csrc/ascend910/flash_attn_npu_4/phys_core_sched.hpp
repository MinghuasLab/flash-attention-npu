/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Hardware physical-core-ID self-calibrating scheduler primitives for Ascend 910C/A3 FA4.
 *
 * Motivation:
 *   On Ascend 910C/A3 dies (both 24C Ascend910_9382 and 20C Ascend910_9362), long-sequence
 *   non-causal BF16 attention exhibits persistent straggler tails (+3.4-3.5 ms at S=16504,
 *   H=56, D=128) caused by fixed physical slow-core clusters combined with STARS logical
 *   block-ID rotation across kernel launches. Weighting by logical ``GetBlockIdx()`` fails
 *   whenever STARS rotates the logical-to-physical mapping.
 *
 * Design:
 *   1. Each AIC reads its immutable hardware physical core ID (``get_coreid() & 0x7f``) and
 *      hands it off to its paired AIVs via a 64B-aligned workspace slot + ``dcci`` +
 *      ``dsb(DSB_DDR)`` + ``ffts_cross_core_sync(PIPE_MTE2, 0x0C21)`` / ``wait_flag_dev(12)``.
 *   2. A 40 KiB control tail appended to workspace carries:
 *        +0..255     : uint32_t hdr[64] -> hdr[0] = schedMode,
 *                      hdr[1 + physId] = (wsCoreIdx << 16) | jobCount
 *        +256..2303  : uint64_t timing[32][8] -> [0] = dt_cycles, [1] = physId
 *        +2304..4351 : uint32_t cvPhys[32][16] -> 64B-aligned AIC->AIV handoff
 *        +8192..40959: uint32_t jobTable[32][256] -> job indices indexed by physId
 *   3. Binding per-core scratch space to ``wsCoreIdx`` (1-to-1 per active physical core) and
 *      padding each core's workspace stride by 64 KiB eliminates both STARS slot collisions
 *      and inter-core L2 bank-group aliasing.
 *   4. A host-side 2-pass frequency-independent Deficit-Weighted Round-Robin builder derives
 *      relative per-physical-core throughput weights from ``get_sys_cnt()`` deltas and falls
 *      back cleanly to uniform round-robin if the active physical core set is not stable
 *      across calibration passes (e.g., rotating vNPU/sub-die allocations).
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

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

inline uint32_t PackCoreHeader(uint32_t wsCoreIdx, uint32_t jobCount)
{
    return (wsCoreIdx << 16U) | (jobCount & 0xFFFFU);
}

inline uint32_t UnpackWsCoreIdx(uint32_t packed)
{
    return packed >> 16U;
}

inline uint32_t UnpackJobCount(uint32_t packed)
{
    return packed & 0xFFFFU;
}

inline uint64_t AlignedCoreWorkspaceBase(uint32_t wsCoreIdx, uint32_t slotsPerCore, uint64_t slotElements)
{
    return static_cast<uint64_t>(wsCoreIdx) * (static_cast<uint64_t>(slotsPerCore) * slotElements +
                                               static_cast<uint64_t>(kL2CoreStridePadElements));
}

// Host-side Deficit-Weighted Round-Robin (Bresenham) job table packer.
// Fills ``ctrlTail[kCtrlTailBytes]`` (must be zero-initialized by caller).
// Returns true if a valid physical-core table was populated; false falls back to uniform RR.
inline bool BuildDeficitWeightedJobTable(uint8_t* ctrlTail, uint32_t numCores, const uint32_t* activePhysIds,
                                         const double* physWeights, uint32_t fullJobs, uint32_t tailJobs,
                                         double tailWeight, uint32_t mode)
{
    if (ctrlTail == nullptr) {
        return false;
    }
    auto* hdr = reinterpret_cast<uint32_t*>(ctrlTail + kCtrlHdrOffset);
    auto* tab = reinterpret_cast<uint32_t*>(ctrlTail + kCtrlTableOffset);
    const uint32_t totalJobs = fullJobs + tailJobs;
    const bool wantTable = (mode == kModePhysTable || mode == kModeCalPhysTable);
    if (!wantTable || activePhysIds == nullptr || physWeights == nullptr || numCores == 0U ||
        numCores > kMaxPhysCores || totalJobs == 0U || totalJobs > numCores * kMaxJobsPerCore) {
        hdr[0] = (mode == kModeCalUniform) ? kModeCalUniform : kModeUniform;
        return false;
    }

    // Validate physical IDs are in [0, kMaxPhysCores) and pairwise distinct, with positive weights.
    bool seen[kMaxPhysCores] = {false};
    for (uint32_t i = 0U; i < numCores; ++i) {
        const uint32_t p = activePhysIds[i];
        if (p >= kMaxPhysCores || seen[p] || !(physWeights[p] > 0.0)) {
            hdr[0] = kModeUniform;
            return false;
        }
        seen[p] = true;
    }

    uint32_t cnt[kMaxPhysCores] = {0U};
    double workAcc[kMaxPhysCores] = {0.0};
    const double clampedTailW = std::max(0.25, std::min(1.0, tailWeight));

    for (uint32_t j = 0U; j < totalJobs; ++j) {
        const double jw = (j < fullJobs) ? 1.0 : clampedTailW;
        uint32_t bestP = activePhysIds[0];
        double bestScore = 1e30;
        for (uint32_t i = 0U; i < numCores; ++i) {
            const uint32_t p = activePhysIds[i];
            if (cnt[p] >= kMaxJobsPerCore) {
                continue;
            }
            const double score = (workAcc[p] + 0.5 * jw) / physWeights[p];
            if (score < bestScore) {
                bestScore = score;
                bestP = p;
            }
        }
        tab[bestP * kMaxJobsPerCore + cnt[bestP]] = j;
        cnt[bestP] += 1U;
        workAcc[bestP] += jw;
    }

    hdr[0] = mode;
    for (uint32_t i = 0U; i < numCores; ++i) {
        const uint32_t p = activePhysIds[i];
        hdr[1U + p] = PackCoreHeader(i, cnt[p]);
    }
    return true;
}

#ifdef __CCE__
// Device-side physical core resolution + AIC->AIV handoff.
__aicore__ inline uint32_t ResolvePhysicalCoreId(__gm__ volatile uint32_t* cvPhysSlot, uint32_t logicalCoreIdx,
                                                 bool syncToAiv)
{
#ifdef __DAV_C220_CUBE__
    const uint32_t physId = static_cast<uint32_t>(get_coreid() & 0x7fU);
    if (syncToAiv) {
        cvPhysSlot[0] = physId;
        dcci(const_cast<__gm__ uint32_t*>(cvPhysSlot), cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
        dsb(DSB_DDR);
        ffts_cross_core_sync(PIPE_MTE2, kCvPhysSyncMode);
    }
    return physId;
#else
    uint32_t physId = logicalCoreIdx;
    if (syncToAiv) {
        wait_flag_dev(kCvPhysWaitFlag);
        dcci(const_cast<__gm__ uint32_t*>(cvPhysSlot), cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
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
