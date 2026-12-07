// Copyright (c) 2026, Minghua Shen.

#include <acl/acl.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <iostream>
#include <fstream>
#include <vector>
#include <iomanip>
#include <cstring>

#include "softmax_tiling.cpp"
#include "fag_kernel_common.hpp"
#include "fag_common/uniform_kv_partition.h"

namespace FAGTiling {
struct FAGInfo {
    bool isDeterministic;
    bool writeFirstDq;
    bool writeFirstDkv;
    bool directDkv;
    bool balanceFull;
    bool planCausalCuts;
    bool planDenseCuts;
    bool directDq;
    float scaleValue;
    float softcapValue;
    int64_t alibiSlopesBatchStride;
    int64_t seqQShapeSize;
    int64_t queryShape_0;
    int64_t queryShape_1;
    int64_t queryShape_2;
    int64_t keyShape_0;
    int64_t keyShape_1;
    int64_t valueShape_0;
    int64_t valueShape_1;
    int64_t dropMaskMaxQ;
    int64_t dropMaskRowBytes;
    float dropoutScale;
};

// A causal K tile contributes one score tile for each visible Q tile.
// Find the smallest maximum load over contiguous K ranges.
static void SetCausalCuts(FAGv2TilingData& tiling, uint32_t cubes, uint32_t heads)
{
    constexpr uint64_t tileSize = 128;
    const uint64_t tiles = (tiling.qSeqlen + tileSize - 1) / tileSize;
    if (cubes == 0 || cubes > FAGV2_MAX_PARTITION_CUBES || tiles < 16) {
        return;
    }
    const uint64_t groups = tiling.batch * heads;
    if (groups > FAGV2_MAX_PARTITION_CUBES * 2) {
        return;
    }
    const uint64_t assignmentCount = groups * tiles;
    const uint64_t totalWeight = assignmentCount * (tiles + 1) / 2;
    const auto greedy = [tiles, assignmentCount, cubes](uint64_t limit, uint64_t* cuts) {
        uint64_t weight = 0;
        uint32_t segments = 1;
        for (uint64_t tile = 0; tile < assignmentCount; ++tile) {
            const uint64_t cost = tiles - tile % tiles;
            if (weight + cost > limit) {
                if (cuts != nullptr) {
                    cuts[segments] = tile;
                }
                if (++segments > cubes) {
                    return segments;
                }
                weight = 0;
            }
            weight += cost;
        }
        if (cuts != nullptr) {
            cuts[segments] = assignmentCount;
        }
        return segments;
    };
    uint64_t left = std::max(tiles, (totalWeight + cubes - 1) / cubes);
    uint64_t right = std::min(totalWeight, left + tiles);
    while (left < right) {
        const uint64_t mid = (left + right) / 2;
        if (greedy(mid, nullptr) <= cubes) {
            right = mid;
        } else {
            left = mid + 1;
        }
    }
    std::array<uint64_t, FAGV2_MAX_PARTITION_CUBES + 1> cuts{};
    if (greedy(left, cuts.data()) != cubes) {
        return;
    }
    uint64_t lastSplit = groups;
    for (uint32_t index = 1; index < cubes; ++index) {
        if (cuts[index] % tiles != 0) {
            const uint64_t head = cuts[index] / tiles;
            if (head == lastSplit) {
                return;
            }
            lastSplit = head;
        }
    }
    // An unsplit head never writes a second dQ plane. For a split head the
    // second plane starts at the first query row that can see its K partition.
    std::fill_n(tiling.dqSecondPlaneStart, groups, static_cast<uint32_t>(tiling.qSeqlen));
    for (uint32_t index = 1; index < cubes; ++index) {
        const uint64_t split = cuts[index] % tiles;
        if (split != 0) {
            tiling.dqSecondPlaneStart[cuts[index] / tiles] = split * tileSize;
        }
    }
    tiling.causalCutCount = cubes + 1;
    std::copy_n(cuts.begin(), cubes + 1, tiling.causalCuts);
}

// Every dense K partition contributes to all query rows. A split head uses the second dQ plane from row zero.
static void SetDenseCuts(FAGv2TilingData& tiling, uint32_t cubes, uint32_t heads)
{
    constexpr uint64_t tileSize = 128;
    const uint64_t packedHeadCount = tiling.batch * heads;
    if (cubes == 0 || cubes > FAGV2_MAX_PARTITION_CUBES || packedHeadCount > FAGV2_MAX_PARTITION_CUBES * 2) {
        return;
    }
    const uint64_t kTilesPerHead = (tiling.t2 / tiling.batch + tileSize - 1) / tileSize;
    const uint64_t totalKTiles = packedHeadCount * kTilesPerHead;
    if (kTilesPerHead == 0 || totalKTiles < cubes) {
        return;
    }
    const uint64_t alignment = FagV2DenseCutAlignment(totalKTiles, kTilesPerHead, cubes);
    const uint64_t panelCount = totalKTiles / alignment;
    if (panelCount < cubes) {
        return;
    }

    // Dense and causal schedules share the explicit cut table. Unsplit heads never read a second plane.
    std::fill_n(tiling.dqSecondPlaneStart, packedHeadCount, static_cast<uint32_t>(tiling.qSeqlen));
    for (uint32_t boundary = 1; boundary < cubes; ++boundary) {
        const uint64_t cut = panelCount * boundary / cubes * alignment;
        tiling.causalCuts[boundary] = cut;
        if (cut % kTilesPerHead != 0) {
            auto& secondPlaneStart = tiling.dqSecondPlaneStart[cut / kTilesPerHead];
            if (secondPlaneStart == 0) {
                // A second cut within one head would require a third dQ plane.
                return;
            }
            secondPlaneStart = 0;
        }
    }
    tiling.causalCuts[cubes] = totalKTiles;
    tiling.causalCutCount = cubes + 1;
}

int32_t GetFATilingParam(const FAGInfo fagInfo, uint32_t& blockDim, int64_t* tilingHost, uint64_t& workspaceSize)
{
    auto* fagV2TilingData = reinterpret_cast<FAGv2TilingData*>(tilingHost);
    std::memset(fagV2TilingData, 0, sizeof(FAGv2TilingData));

    uint64_t g = fagInfo.queryShape_1 / fagInfo.keyShape_1;

    int64_t qSize = fagInfo.queryShape_0 * fagInfo.keyShape_1 * g * fagInfo.queryShape_2;
    int64_t kvSize = fagInfo.keyShape_0 * fagInfo.keyShape_1 * 1 * fagInfo.queryShape_2;
    int64_t sfmgSize = fagInfo.queryShape_0 * fagInfo.queryShape_1 * 8;

    // Softmax tiling
    constexpr uint32_t tmpBufferSize = 33 * 1024;
    constexpr uint32_t s1VecSize = 64;
    constexpr uint32_t s2VecSize = 128;
    std::vector<uint32_t> softmaxShape = {s1VecSize, s2VecSize};

    SoftMaxTiling softmaxTilingData;
    SoftMaxTilingFunc(softmaxShape, sizeof(float), tmpBufferSize, softmaxTilingData);

    // softmaxGrad tiling
    constexpr uint32_t inputBufferLen = 24 * 1024;
    constexpr uint32_t castBufferLen = 48 * 1024; // castBuffer 48K*2=96K
    uint32_t outputBufferLen = (castBufferLen + fagInfo.queryShape_2 - 1) / fagInfo.queryShape_2 * 8;
    uint32_t tempBufferLen = 40 * 1024 - outputBufferLen;

    int64_t singleLoopNBurstNum = inputBufferLen / sizeof(float) / fagInfo.queryShape_2;
    std::vector<int64_t> softmaxGradShape = {singleLoopNBurstNum, fagInfo.queryShape_2};

    SoftMaxTiling softmaxGradTilingData;
    SoftMaxGradTilingFunc(softmaxGradShape, sizeof(float), tempBufferLen, softmaxGradTilingData);

    // put SoftMaxData in Tiling
    uint32_t coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t vectorCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
    fagV2TilingData->coreNum = vectorCoreNum;
    fagV2TilingData->deterministic = fagInfo.isDeterministic;
    fagV2TilingData->writeFirstDq = fagInfo.writeFirstDq;
    fagV2TilingData->writeFirstDkv = fagInfo.writeFirstDkv;
    fagV2TilingData->directDkv = fagInfo.directDkv;
    fagV2TilingData->directDq = fagInfo.directDq;
    // Split a GQA group across cubes when whole groups underfill the device.
    // Bound the extra FP32 dK/dV planes for large packed inputs.
    constexpr uint64_t maxExtraKvBytes = 96 * 1024 * 1024;
    const bool splitGroupedHeads = fagInfo.isDeterministic && g > 1 &&
                                   (fagInfo.balanceFull || fagInfo.seqQShapeSize * fagInfo.keyShape_1 < coreNum) &&
                                   2 * sizeof(float) * kvSize * (g - 1) <= maxExtraKvBytes;
    const uint32_t kvPartitions = splitGroupedHeads ? g : 1;
    fagV2TilingData->kvPartitions = kvPartitions;
    const bool balanceTiles = fagInfo.balanceFull && (g == 1 || splitGroupedHeads);
    fagV2TilingData->balanceFull = balanceTiles;
    fagV2TilingData->softcapValue = fagInfo.softcapValue;
    fagV2TilingData->scaleValue = fagInfo.scaleValue;
    fagV2TilingData->batch = fagInfo.seqQShapeSize;
    fagV2TilingData->t1 = fagInfo.queryShape_0;
    fagV2TilingData->t2 = fagInfo.keyShape_0;
    fagV2TilingData->kvHeadNum = fagInfo.keyShape_1;
    fagV2TilingData->g = g;
    fagV2TilingData->qkHeadDim = fagInfo.queryShape_2;
    fagV2TilingData->qSeqlen = fagV2TilingData->t1 / fagV2TilingData->batch;
    // Plan cuts only when the launch and the mixed kernel agree on the cube count.
    const auto mixCoreCount = FagV2MixCoreCount(vectorCoreNum);
    if (balanceTiles && blockDim == mixCoreCount) {
        if (fagInfo.planCausalCuts) {
            SetCausalCuts(*fagV2TilingData, mixCoreCount, fagInfo.queryShape_1);
        } else if (fagInfo.planDenseCuts) {
            SetDenseCuts(*fagV2TilingData, mixCoreCount, fagInfo.queryShape_1);
        }
    }
    fagV2TilingData->qSize = qSize;
    fagV2TilingData->kvSize = kvSize;
    fagV2TilingData->alibiSlopesBatchStride = fagInfo.alibiSlopesBatchStride;

    // TODO set workspace offset
    constexpr size_t WORKSPACE_RSV_BYTE = 16 * 1024 * 1024;
    constexpr size_t GM_ALIGN = 512;
    constexpr size_t DB_NUM = 2;
    constexpr size_t matmulSize = 16 * 128 * 128;

    size_t workspaceOffset = WORKSPACE_RSV_BYTE;
    // matmal3 q
    fagV2TilingData->dqWorkSpaceOffset = workspaceOffset;
    const uint64_t dqElements = fagInfo.directDq ? 0 : qSize * (balanceTiles ? 2 : 1);
    workspaceOffset = (workspaceOffset + dqElements * sizeof(float) + GM_ALIGN) / GM_ALIGN * GM_ALIGN;
    const auto kvWorkspaceElements = fagInfo.directDkv ? 0 : kvSize * kvPartitions;
    // matmal3 k
    fagV2TilingData->dkWorkSpaceOffset = workspaceOffset;
    workspaceOffset = (workspaceOffset + kvWorkspaceElements * sizeof(float) + GM_ALIGN) / GM_ALIGN * GM_ALIGN;
    // matmal3 v
    fagV2TilingData->dvWorkSpaceOffset = workspaceOffset;
    workspaceOffset = (workspaceOffset + kvWorkspaceElements * sizeof(float) + GM_ALIGN) / GM_ALIGN * GM_ALIGN;
    // sfmg workspace
    fagV2TilingData->sfmgPreBeginAddr = workspaceOffset;
    workspaceOffset = (workspaceOffset + sfmgSize * sizeof(float) + GM_ALIGN) / GM_ALIGN * GM_ALIGN;

    // matmal1/matmal2 workspace size
    fagV2TilingData->mm1WorkSpaceOffset = workspaceOffset;
    workspaceOffset =
        (workspaceOffset + coreNum * matmulSize * sizeof(float) * DB_NUM + GM_ALIGN) / GM_ALIGN * GM_ALIGN;

    fagV2TilingData->mm2WorkSpaceOffset = workspaceOffset;
    workspaceOffset =
        (workspaceOffset + coreNum * matmulSize * sizeof(float) * DB_NUM + GM_ALIGN) / GM_ALIGN * GM_ALIGN;

    // Match ops-transformer basic: P/dS half overwrite the same mm1/mm2 float workspaces
    // (Cube1 float → Vec half → Cube2/3 half). Avoids a second MTE3 GM footprint.
    // dS ← mm1 (dout@V / dp path), P ← mm2 (Q@K / softmax path).
    fagV2TilingData->dsWorkSpaceOffset = fagV2TilingData->mm1WorkSpaceOffset;
    fagV2TilingData->pWorkSpaceOffset = fagV2TilingData->mm2WorkSpaceOffset;
    workspaceSize = workspaceOffset;

    std::memcpy(&(fagV2TilingData->softmaxTilingData), &softmaxTilingData, sizeof(SoftMaxTiling));
    std::memcpy(&(fagV2TilingData->softmaxGradTilingData), &softmaxGradTilingData, sizeof(SoftMaxTiling));
    fagV2TilingData->dropMaskMaxQ = fagInfo.dropMaskMaxQ;
    fagV2TilingData->dropMaskRowBytes = fagInfo.dropMaskRowBytes;
    fagV2TilingData->dropoutScale = fagInfo.dropoutScale;
    return 0;
}

} // namespace FAGTiling
