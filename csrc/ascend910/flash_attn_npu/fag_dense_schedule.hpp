#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "fag_kernel_common.hpp"

namespace FAGTiling {

inline bool PreferContiguousDenseSchedule(FAGTilingData& tiling, bool ragged)
{
    constexpr int64_t maxModeledTasks = 4096;
    constexpr uint32_t maxModeledCores = 32;
    constexpr int64_t maxModeledRaggedBatches = 32;
    const int64_t heads = static_cast<int64_t>(tiling.kvHeadNum) * tiling.g;
    const uint32_t cores = tiling.aicNum;
    if (cores < 2 || cores > maxModeledCores || heads <= 0 || tiling.batch <= 0 ||
        (ragged && tiling.batch > maxModeledRaggedBatches)) {
        return false;
    }

    // Uniform shapes reuse one geometry entry for the entire batch.
    const int64_t spans = ragged ? tiling.batch : 1;
    std::array<int64_t, maxModeledRaggedBatches> qTiles{}, kTiles{};
    int64_t total = 0;
    for (int64_t span = 0; span < spans; ++span) {
        const int64_t sq = ragged ? tiling.actualSeqQlen[span] : tiling.qSeqlen;
        const int64_t sk = ragged ? tiling.actualSeqKvlen[span] : tiling.kvSeqlen;
        if (sq <= 0 || sk <= 0) {
            return false;
        }
        qTiles[span] = (sq + tiling.s1CvInner - 1) / tiling.s1CvInner;
        kTiles[span] = (sk + tiling.s2CvInner - 1) / tiling.s2CvInner;
        const int64_t perHead = qTiles[span] * kTiles[span];
        const int64_t spanHeads = ragged ? heads : heads * tiling.batch;
        if ((!ragged && perHead <= 1) || spanHeads > (maxModeledTasks - total) / perHead) {
            return false;
        }
        total += spanHeads * perHead;
    }
    if (total < 2 * cores) {
        return false;
    }

    const auto alignedBlocks = [](int64_t length, int64_t step, int64_t tile) {
        return (std::min(step, length - tile * step) + 15) / 16;
    };
    std::array<int64_t, maxModeledCores> roundRobin{};
    std::array<int64_t, maxModeledCores> contiguous{};
    const int64_t tasksPerCore = (total + cores - 1) / cores;
    int64_t rank = 0;
    for (int64_t span = 0; span < spans; ++span) {
        const int64_t sq = ragged ? tiling.actualSeqQlen[span] : tiling.qSeqlen;
        const int64_t sk = ragged ? tiling.actualSeqKvlen[span] : tiling.kvSeqlen;
        const int64_t nq = qTiles[span];
        const int64_t nk = kTiles[span];
        const int64_t perHead = nq * nk;
        const int64_t spanTasks = (ragged ? heads : heads * tiling.batch) * perHead;
        const auto q = [&](int64_t tile) { return alignedBlocks(sq, tiling.s1CvInner, tile); };
        const auto k = [&](int64_t tile) { return alignedBlocks(sk, tiling.s2CvInner, tile); };
        for (int64_t local = 0; local < spanTasks; ++local, ++rank) {
            const int64_t tile = local % perHead;
            // The existing traversal is KV-major, while contiguous ranges are Q-major.
            roundRobin[rank % cores] += q(tile % nq) * k(tile / nq);
            contiguous[rank / tasksPerCore] += q(tile / nk) * k(tile % nk);
        }
    }
    const int64_t peakRoundRobin = *std::max_element(roundRobin.begin(), roundRobin.begin() + cores);
    const int64_t peakContiguous = *std::max_element(contiguous.begin(), contiguous.begin() + cores);
    // Ragged ranges also pay for per-sample geometry lookup on each core.
    // Require a larger modeled reduction before taking that path.
    const int64_t maxPeakPercent = ragged ? 50 : 85;
    const bool preferred = peakContiguous * 100 <= peakRoundRobin * maxPeakPercent;
    if (preferred && ragged) {
        tiling.raggedDenseTasks = static_cast<uint32_t>(total);
    }
    return preferred;
}

} // namespace FAGTiling
