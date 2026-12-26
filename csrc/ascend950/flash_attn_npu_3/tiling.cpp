// Copyright (c) 2026, Minghua Shen.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "tilingdata.h"
#include "fwd_resource_plan.h"
#include "fwd_tiling_policy.h"

namespace optiling {
const uint32_t SIZE_OF_16BIT = 2;
const uint32_t SIZE_OF_32BIT = 4;
const uint32_t N_SPLIT_HELPER = 2;
const uint32_t MAX_KV_STACK_LEN = 512;
const uint32_t Q_TILE_CEIL = 128;
const uint32_t WORKSPACE_BLOCK_SIZE_DB = Q_TILE_CEIL * MAX_KV_STACK_LEN;
const uint32_t BASE_KV_SIZE = 128;
const uint32_t PRELANCH_NUM = 3;
const uint64_t ASCEND950_L1_SIZE = 512ULL * 1024ULL;
const uint64_t RESCALE_OTMP_STAGE_SIZE = 32ULL * 1024ULL;

enum class MaskType : uint32_t {
    NO_MASK = 0,
    MASK_SPEC = 1,
    MASK_BAND = 2
};

enum class DataType : uint32_t {
    FP16 = 0,
    BF16 = 1,
    FP8 = 2
};

struct FAInferContext {
    int32_t numTokens = 0;
    int32_t numHeads = 0;
    int32_t embeddingSize = 0;
    int32_t embeddingSizeV = 0;
    int32_t numBlocks = 0;
    int32_t blockSize = 0;
    int32_t kvHeads = 0;
    int32_t batch = 0;
    int32_t innerPrecise = 0;
    int64_t maxQSeqlen = 0;
    int64_t maxKvSeqlen = 0;
    int64_t preToken = 0;
    int64_t nextToken = 0;
    int64_t windowSizeLeft = 0;
    int64_t windowSizeRight = 0;
    int32_t sparseMode = 0;
    uint32_t maxNumBlocksPerBatch = 0;
    const int32_t* qSeqlenList{nullptr};
    const int32_t* kvSeqlenList{nullptr};
    float scaleValue = 0.0;
    float softcapValue = 0.0;
    size_t* workspaces{nullptr};
    MaskType maskType = MaskType::MASK_SPEC;
    DataType dataType = DataType::FP16;
    bool pagedCacheFlag = true;
    bool lseFlag = false;
    bool isTilingSink = false;
    bool learnableSinkFlag = false;
    bool flashDecodeFlag = false;
    uint32_t numSplits = 1;
    bool kvcacheNzFlag = false;
    FwdLayout layout = FwdLayout::BSND;
    bool pagedShapeFlag = true;
    uint64_t l2Bytes = 0U;
};

struct BatchParams {
    uint32_t qSeqlen;
    uint32_t kvSeqlen;
    uint32_t curQNBlockTile;
    uint32_t qNBlockNumPerGroup;
    uint32_t curQNBlockNum;
    uint32_t curQSBlockTile;
    uint32_t curQSBlockNum;
    uint32_t curKSBlockTile;
    uint32_t curKSBlockNum;
};

class FAInferTiling {
  public:
    FAInferTiling() = default;
    explicit FAInferTiling(const FAInferContext& faInfo);
    void DoTiling(FAInferTilingData& tilingdata);
    void SetCoreNum(uint32_t blockNum)
    {
        this->blockNum_ = blockNum;
    }
    uint32_t GetCoreNum()
    {
        return this->blockNum_;
    }

  private:
    void FillSplitCoreTilingData(FAInferTilingData& tilingdata);
    void FillWorkSpaceTilingData(FAInferTilingData& faTilingData);
    void FillFlashDecodeTilingData(FAInferTilingData& faTilingData);
    uint32_t GetQSBlockTile(int64_t kvSeqlen);
    uint32_t GetKSBlockTile(int64_t kvSeqlen);
    uint32_t GetQNBlockTile(uint32_t qSeqlen, uint32_t groupSize);
    void FillBasicTilingData(FAInferTilingData& faTilingData);
    BatchParams getBatchParams(uint32_t bIdx, uint32_t groupSize);

  private:
    FAInferContext faInfo_;
    uint32_t blockNum_;
    uint32_t qBaseTile_ = Q_TILE_CEIL;
};

FAInferTiling::FAInferTiling(const FAInferContext& faInfo) : faInfo_(faInfo) {}

uint32_t FAInferTiling::GetQNBlockTile(uint32_t qSeqlen, uint32_t groupSize)
{
    uint32_t qRowNumCeil = Q_TILE_CEIL;
    uint32_t qNBlockTile = (qSeqlen != 0) ? (qRowNumCeil / qSeqlen) / N_SPLIT_HELPER * N_SPLIT_HELPER : Q_TILE_CEIL;
    if (GetQSBlockTile(faInfo_.maxKvSeqlen) < Q_TILE_CEIL && qSeqlen != 0) {
        constexpr uint32_t MAX_M_FOR_LARGE_D = Q_TILE_CEIL / 2U;
        uint32_t maxQNBlockTile = std::max(MAX_M_FOR_LARGE_D / qSeqlen, 1U);
        qNBlockTile = std::min(qNBlockTile, maxQNBlockTile);
    }
    qNBlockTile = std::min(qNBlockTile, groupSize);
    if (qNBlockTile > N_SPLIT_HELPER) {
        qNBlockTile = qNBlockTile / N_SPLIT_HELPER * N_SPLIT_HELPER;
    }
    qNBlockTile = std::max(qNBlockTile, static_cast<uint32_t>(1));
    return qNBlockTile;
}

uint32_t FAInferTiling::GetQSBlockTile(int64_t kvSeqlen)
{
    return qBaseTile_;
}
uint32_t FAInferTiling::GetKSBlockTile(int64_t kvSeqlen)
{
    uint32_t kSBlockTile = faInfo_.dataType == DataType::FP8 ? 256U : 128U;
    return kSBlockTile;
}

void FAInferTiling::FillBasicTilingData(FAInferTilingData& faTilingData)
{
    faTilingData.set_batch(static_cast<uint32_t>(faInfo_.batch));
    faTilingData.set_numHeads(static_cast<uint32_t>(faInfo_.numHeads));
    faTilingData.set_kvHeads(static_cast<uint32_t>(faInfo_.kvHeads));

    faTilingData.set_embeddingSize(static_cast<uint32_t>(faInfo_.embeddingSize));
    faTilingData.set_embeddingSizeV(static_cast<uint32_t>(faInfo_.embeddingSizeV));

    if (faInfo_.pagedCacheFlag) {
        faTilingData.set_blockSize(static_cast<uint32_t>(faInfo_.blockSize));
    } else {
        faTilingData.set_blockSize(BASE_KV_SIZE);
    }
    faTilingData.set_maxQSeqlen(faInfo_.maxQSeqlen);
    faTilingData.set_maxKvSeqlen(faInfo_.maxKvSeqlen);

    faTilingData.set_maskType(static_cast<uint32_t>(faInfo_.maskType));
    faTilingData.taskOrderMode =
        fa950_task::TaskOrderMode(static_cast<uint32_t>(faInfo_.maskType), static_cast<uint32_t>(faInfo_.maxQSeqlen),
                                  faInfo_.maxKvSeqlen, faInfo_.embeddingSize);

    faTilingData.set_sparseMode(faInfo_.sparseMode);
    faTilingData.set_cacheLayout(0U);
    faTilingData.set_flashDecodeFlag(faInfo_.flashDecodeFlag ? 1U : 0U);
    faTilingData.splitMode = faInfo_.numSplits == 0U ? 0U : (faInfo_.numSplits == 1U ? 1U : 2U);
    faTilingData.requestedNumSplits = faInfo_.numSplits;
    faTilingData.set_preToken(static_cast<int64_t>(faInfo_.preToken));
    faTilingData.set_nextToken(static_cast<int64_t>(faInfo_.nextToken));
    faTilingData.set_windowSizeLeft(faInfo_.windowSizeLeft);
    faTilingData.set_windowSizeRight(faInfo_.windowSizeRight);

    auto qBaseTile_ = GetQSBlockTile(faInfo_.maxKvSeqlen);
    const uint32_t quantMode = faInfo_.dataType == DataType::FP8 ? 1U : 0U;
    auto kvBaseTile_ = quantMode == 1 ? 256U : BASE_KV_SIZE;
    faTilingData.quantMode = quantMode;
    auto embeddingSizeAligned16_ = (static_cast<uint32_t>(faInfo_.embeddingSize) + 15U) / 16U * 16U;
    auto embeddingSizeVAligned16_ = (static_cast<uint32_t>(faInfo_.embeddingSizeV) + 15U) / 16U * 16U;
    auto qkL1TileM_ = qBaseTile_;
    auto qkL1TileKLeft_ = embeddingSizeAligned16_;
    auto qL1BufNum_ = 1;
    // K矩阵开启2buf，D按128分割，S2按256分割
    auto qkL1TileN_ = 256;
    auto qkL1TileKRight_ = quantMode == 1 ? 128 : 192;
    auto kL1BufNum_ = 2;
    // V矩阵开启db，D按128分割，kvBaseTile_不分割，指令同样提前于核间同步下发
    // 如果kvBaseTile_进一步增大，考虑关闭db，使得kvBaseTile_不分割
    auto pvL1TileN_ = embeddingSizeVAligned16_;
    auto pvL1TileKLeft_ = kvBaseTile_;
    auto vL1BufNum_ = 2;
    // P矩阵在950上会常驻L1，由于基块的prelaunch为2，因此最好有3 buf，以免基块间流水阻塞
    auto pvL1TileM_ = qBaseTile_;
    auto pvL1TileKRight_ = kvBaseTile_;
    auto pL1BufNum_ = 3;

    faTilingData.set_innerPrec(0);
    faTilingData.set_actSeqAval(0);
    faTilingData.set_qBaseTile(qBaseTile_);
    faTilingData.set_kvBaseTile(kvBaseTile_);
    faTilingData.set_qkL1TileM(qkL1TileM_);
    faTilingData.set_qkL1TileN(qkL1TileN_);
    faTilingData.set_qkL1TileKLeft(qkL1TileKLeft_);
    faTilingData.set_qkL1TileKRight(qkL1TileKRight_);
    faTilingData.set_pvL1TileM(pvL1TileM_);
    faTilingData.set_pvL1TileN(pvL1TileN_);
    faTilingData.set_pvL1TileKLeft(pvL1TileKLeft_);
    faTilingData.set_pvL1TileKRight(pvL1TileKRight_);
    faTilingData.set_qL1BufNum(qL1BufNum_);
    faTilingData.set_kL1BufNum(kL1BufNum_);
    faTilingData.set_vL1BufNum(vL1BufNum_);
    faTilingData.set_pL1BufNum(pL1BufNum_);

    // D512 keeps one Q/K/V L1 slot each and packs K by the full 512 dims;
    // this must match fa_metadata.aicpu and the device address plan.
    if (fa950_plan::IsD512(faInfo_.embeddingSize, faInfo_.embeddingSizeV)) {
        fa950_plan::ApplyD512ResourceFields(faTilingData);
    }
}

void FAInferTiling::FillWorkSpaceTilingData(FAInferTilingData& faTilingData)
{
    uint64_t qkOutSize = static_cast<uint64_t>(blockNum_) * WORKSPACE_BLOCK_SIZE_DB * SIZE_OF_32BIT * PRELANCH_NUM;
    uint64_t smOnlineOutSize =
        static_cast<uint64_t>(blockNum_) * WORKSPACE_BLOCK_SIZE_DB * SIZE_OF_16BIT * PRELANCH_NUM;
    uint64_t pvOutSize = static_cast<uint64_t>(blockNum_) * WORKSPACE_BLOCK_SIZE_DB * SIZE_OF_32BIT * PRELANCH_NUM;
    uint64_t UpdateSize = static_cast<uint64_t>(blockNum_) * WORKSPACE_BLOCK_SIZE_DB * SIZE_OF_32BIT * PRELANCH_NUM;

    uint64_t splitLseTotalSize = 0;
    uint64_t splitOTotalSize = 0;
    if (faInfo_.isTilingSink) {
        splitLseTotalSize = 2 * static_cast<uint64_t>(blockNum_) * Q_TILE_CEIL * SIZE_OF_32BIT * faInfo_.numHeads;
        uint32_t embeddingSizeV = static_cast<uint32_t>(faInfo_.embeddingSizeV);
        splitOTotalSize =
            2 * static_cast<uint64_t>(blockNum_) * Q_TILE_CEIL * embeddingSizeV * SIZE_OF_32BIT * faInfo_.numHeads;
        faTilingData.set_splitLseTotalSize(splitLseTotalSize);
        faTilingData.set_splitOTotalSize(splitOTotalSize);
        faTilingData.set_needCoreNum(blockNum_);
    } else {
        splitLseTotalSize = faTilingData.get_splitLseTotalSize();
        splitOTotalSize = faTilingData.get_splitOTotalSize();
    }
    uint64_t workSpaceSize = qkOutSize + smOnlineOutSize + pvOutSize + UpdateSize + splitLseTotalSize + splitOTotalSize;
    faTilingData.set_qkOutSize(qkOutSize);
    faTilingData.set_smOnlineOutSize(smOnlineOutSize);
    faTilingData.set_pvOutSize(pvOutSize);
    faTilingData.set_UpdateSize(UpdateSize);
    faTilingData.set_workSpaceSize(workSpaceSize);
}

void FAInferTiling::FillFlashDecodeTilingData(FAInferTilingData& tiling)
{
    const bool packed = faInfo_.layout == FwdLayout::TND;
    const auto queryLength = [&](uint32_t i) {
        const auto* q = faInfo_.qSeqlenList;
        return packed ? q[i + 1] - q[i] : q[i];
    };
    const auto kvLength = [&](uint32_t i) {
        const auto* kv = faInfo_.kvSeqlenList;
        return packed && !faInfo_.pagedCacheFlag ? kv[i + 1] - kv[i] : kv[i];
    };
    fa950_fd::Build(tiling, blockNum_, faInfo_.numSplits, queryLength, kvLength);
}

// TASK_ORDER_CONTIGUOUS gate; the decision is shared with the AICPU metadata path via fa950_plan::UseContiguousPrefill.
static bool ContiguousPrefillEnabled(const FAInferContext& info, const FAInferTilingData& tiling,
                                     const fa950_task::Shape& shape, uint32_t coreNum, bool uniformKv)
{
    if (info.layout != FwdLayout::BSND || info.pagedCacheFlag || info.maskType != MaskType::NO_MASK ||
        info.dataType == DataType::FP8 || info.flashDecodeFlag || info.kvSeqlenList == nullptr || !uniformKv) {
        return false;
    }
    // A split tail task would land on an arbitrary core and break equal work.
    if (shape.totalTasks != shape.fullTasks) {
        return false;
    }
    return fa950_plan::UseContiguousPrefill(tiling, shape, coreNum, info.l2Bytes);
}

void FAInferTiling::FillSplitCoreTilingData(FAInferTilingData& faTilingData)
{
    uint32_t totalTaskNum = 0;
    faTilingData.fusedCrossGroup = 0U;
    uint32_t groupSize = faInfo_.numHeads / faInfo_.kvHeads;
    bool uniformTaskCount = true;
    bool uniformKv = true;
    uint32_t firstQSeqlen = 0U;
    fa950_task::Shape firstShape{};
    for (int32_t batchIdx = 0; batchIdx < faInfo_.batch; batchIdx++) {
        uint32_t qSeqlen = *(faInfo_.qSeqlenList + batchIdx);
        uint32_t kvSeqlen = *(faInfo_.kvSeqlenList + batchIdx);
        if (faInfo_.layout == FwdLayout::TND) {
            uint64_t prevQSeqlenSum = *(faInfo_.qSeqlenList + batchIdx);
            qSeqlen = *(faInfo_.qSeqlenList + batchIdx + 1) - prevQSeqlenSum;
            if (!faInfo_.pagedCacheFlag) {
                uint64_t prevKvSeqlenSum = *(faInfo_.kvSeqlenList + batchIdx);
                kvSeqlen = *(faInfo_.kvSeqlenList + batchIdx + 1) - prevKvSeqlenSum;
            }
        }
        if (faInfo_.kvSeqlenList != nullptr) {
            uniformKv &= static_cast<int64_t>(kvSeqlen) == faInfo_.maxKvSeqlen;
        }
        const auto shape =
            fa950_task::MakeShape(qSeqlen, faInfo_.numHeads, faInfo_.kvHeads, qBaseTile_, faInfo_.batch, blockNum_,
                                  faInfo_.layout != FwdLayout::TND, faInfo_.dataType == DataType::FP8,
                                  faInfo_.maskType != MaskType::NO_MASK, faInfo_.maxKvSeqlen <= BASE_KV_SIZE);
        const uint32_t curTaskNum = shape.totalTasks;
        faTilingData.fusedCrossGroup |= shape.tailRows && shape.tailHeadTile > groupSize;
        if (batchIdx == 0) {
            faTilingData.set_firstBatchTaskNum(curTaskNum);
            firstQSeqlen = qSeqlen;
            firstShape = shape;
        } else {
            uniformTaskCount &= curTaskNum == faTilingData.firstBatchTaskNum && qSeqlen == firstQSeqlen;
        }
        totalTaskNum += curTaskNum;
    }
    if (uniformTaskCount && ContiguousPrefillEnabled(faInfo_, faTilingData, firstShape, blockNum_, uniformKv)) {
        faTilingData.taskOrderMode = fa950_task::TASK_ORDER_CONTIGUOUS;
    }
    faTilingData.set_totalTaskNum(totalTaskNum);
}
BatchParams FAInferTiling::getBatchParams(uint32_t bIdx, uint32_t groupSize)
{
    BatchParams p;
    p.qSeqlen = *(faInfo_.qSeqlenList + bIdx);
    p.kvSeqlen = *(faInfo_.kvSeqlenList + bIdx);
    if (bIdx > 0) {
        uint64_t prevQSeqlenSum = *(faInfo_.qSeqlenList + bIdx - 1);
        p.qSeqlen = p.qSeqlen - prevQSeqlenSum;
    }
    p.curQNBlockTile = GetQNBlockTile(p.qSeqlen, groupSize);
    p.qNBlockNumPerGroup = (groupSize + p.curQNBlockTile - 1) / p.curQNBlockTile;
    p.curQNBlockNum = p.qNBlockNumPerGroup * faInfo_.kvHeads;
    p.curQSBlockTile = GetQSBlockTile(p.kvSeqlen);
    p.curQSBlockNum = (p.qSeqlen + p.curQSBlockTile - 1) / p.curQSBlockTile;
    p.curKSBlockTile = GetKSBlockTile(p.kvSeqlen);
    p.curKSBlockNum = (p.kvSeqlen + p.curKSBlockTile - 1) / p.curKSBlockTile;
    return p;
}

void FAInferTiling::DoTiling(FAInferTilingData& tilingdata)
{
    qBaseTile_ = fa950_plan::QueryTile(faInfo_.embeddingSize, faInfo_.embeddingSizeV, faInfo_.maxQSeqlen);
    FillBasicTilingData(tilingdata);
    if (!faInfo_.isTilingSink) {
        FillSplitCoreTilingData(tilingdata);
    }
    FillWorkSpaceTilingData(tilingdata);
    if (faInfo_.flashDecodeFlag) {
        FillFlashDecodeTilingData(tilingdata);
    }
}
} // namespace optiling
