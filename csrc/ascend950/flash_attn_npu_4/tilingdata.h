// Copyright (c) 2026, Minghua Shen.

#ifndef TILINGDATA_H
#define TILINGDATA_H

#include <cstdint>

enum class FwdLayout : uint32_t {
    TND = 0,
    BSND = 1,
    BNSD = 2,
};

struct coreNode {
    int startBIdx;
    int startN1Idx;
    int startS1Idx;
    int startS2Idx;
    int endBIdx;
    int endN1Idx;
    int endS1Idx;
    int endS2Idx;
    int64_t firstSplitKVTaskLseOffset;
    int64_t firstSplitKVTaskOOffset;
};

struct splitNode {
    int batchIdx;
    int headStartIdx;
    int headEndIdx;
    int qStartIdx;
    int qEndIdx;
    int splitNum;
    int64_t lseTaskOffset;
    int64_t oTaskOffset;
};

constexpr uint32_t MAX_FD_ACTIVE_CORE_NUM = 32U;
constexpr uint32_t MAX_CORE_START_NUM = 32U;
constexpr uint32_t MAX_FD_COMBINE_TASK_NUM = 32U;
constexpr uint32_t CORE_START_Q_OFFSET_VALID = 1U;
constexpr uint32_t CORE_START_K_OFFSET_VALID = 2U;

constexpr uint32_t MAX_FD_PARTIAL_NUM = 128U;

struct CoreStartInfo {
    uint32_t startBatch;
    uint32_t preTotalTaskNum;
    int32_t qTokenOffset;
    int32_t kTokenOffset;
    int32_t qSeqlen;
    int32_t kvSeqlen;
};
constexpr uint32_t FD_COMBINE_ROW_TILE = 8U;
constexpr uint32_t FD_SOURCE_SUB_BLOCK_NUM = 2U;
constexpr uint32_t MAX_FD_COMBINE_AIV_NUM = MAX_FD_ACTIVE_CORE_NUM * FD_SOURCE_SUB_BLOCK_NUM;
constexpr uint32_t FD_COMBINE_O_INPUT_ELEMS = MAX_FD_ACTIVE_CORE_NUM * 256U;
constexpr uint32_t FD_COMBINE_UNIFORM_NO_LSE = 1U;
constexpr uint32_t FD_COMBINE_UNIFORM_WITH_LSE = 2U;

struct FdDecodeSchedule {
    int32_t baseTaskStart;
    int32_t baseTaskEnd;
    int32_t firstKvTileStart;
    int32_t lastKvTileEnd;
};

struct FdCombineSchedule {
    int32_t baseTask;
    int32_t firstCore;
    int32_t partialStart;
    int32_t partialCount;
};

// Output geometry follows used Q lengths. batchIdx selects the original cu-Q
// storage offset at runtime, which may differ from the used-length prefix sum.
struct FdCombineTaskInfo {
    uint32_t batchIdx;
    uint32_t qStart;
    uint32_t qRows;
    uint32_t qHeadStart;
    uint32_t rowNum;
};

// One contiguous range in one source subblock per AIV. rowCount may exceed
// FD_COMBINE_ROW_TILE; the kernel processes it in rounds of at most eight rows.
struct FdCombineCoreSchedule {
    uint32_t combineTaskIdx;
    uint32_t sourceSubBlock;
    uint32_t sourceLocalRow;
    uint32_t rowCount;
};

// Read-only scheduling data shared by calls using the same metadata.
struct FAInferStaticTilingData {
    // --- Hot zone (offset 0..~152 B): startup scalars read by every core ---
    uint32_t numHeads;
    uint32_t kvHeads;
    uint32_t embeddingSize;
    uint32_t embeddingSizeV;

    uint32_t batch;
    uint32_t maxQSeqlen;
    uint32_t maxKvSeqlen;
    uint32_t firstBatchTaskNum;

    uint32_t totalTaskNum;
    uint32_t qBaseTile;
    uint32_t kvBaseTile;
    uint32_t actSeqAval;

    uint32_t qkL1TileM;
    uint32_t qkL1TileN;
    uint32_t qkL1TileKLeft;
    uint32_t qkL1TileKRight;

    uint32_t pvL1TileM;
    uint32_t pvL1TileN;
    uint32_t pvL1TileKLeft;
    uint32_t pvL1TileKRight;

    uint32_t qL1BufNum;
    uint32_t kL1BufNum;
    uint32_t vL1BufNum;
    uint32_t pL1BufNum;

    uint32_t flashDecodeFlag;
    // 0/1 retain the former fusedCrossGroup boolean. New metadata stores 2 + group budget.
    uint32_t headGroupBudget = 0U;
    uint32_t coreStartNum = 0U;
    uint32_t quantMode = 0;

    uint32_t fdCombineTaskNum;
    uint32_t fdRowCapacity;
    uint32_t fdLseSubStride;
    uint32_t innerPrec;

    uint64_t uniformBatchTaskCount = 0; // Formerly reserved; zero selects variable task counts.
    int64_t qSeqlenAligned;
    int64_t kvSeqlenAligned;

    // --- Warm zone (adjacent to hot scalars): per-core O(1) wave-0 start state ---
    CoreStartInfo coreStarts[MAX_CORE_START_NUM];

    // --- Cold zone: host-only workspace sizes, FlashDecode schedules, legacy arrays ---
    uint64_t qkOutSize;
    uint64_t smOnlineOutSize;
    uint64_t pvOutSize;
    uint64_t UpdateSize;
    uint64_t workSpaceSize;
    uint64_t fdTailSplit;
    int64_t preToken = 0;
    int64_t nextToken = 0;
    int32_t sparseMode = 0;
    uint32_t globalWindowSize = 4;
    uint32_t localWindowSize = 0;
    uint32_t cacheLayout = 0U; // 0: ND, 1: NZ
    uint64_t splitLseTotalSize;
    uint64_t splitOTotalSize;
    uint32_t totalSplitNodeNum;
    uint32_t needCoreNum;

    uint32_t splitMode;
    uint32_t requestedNumSplits;
    uint32_t fdActiveCoreNum;
    uint32_t fdBaseTaskNum;
    uint32_t fdPartialTaskNum;
    uint32_t fdPartialCapacity;
    uint32_t fdCombineRowNum;
    // Share the original reserved word. At most 64 AIVs and two mode bits;
    // keeping the policy beside main FD fields avoids another GM cache line.
    uint16_t fdCombineAivNum;
    uint16_t fdCombineUseUniform;
    uint64_t fdPartialLseOffset;
    uint64_t fdPartialOOffset;
    uint64_t fdWorkspaceEnd;
    FdDecodeSchedule fdDecodeSchedules[MAX_FD_ACTIVE_CORE_NUM];
    FdCombineSchedule fdCombineSchedules[MAX_FD_COMBINE_TASK_NUM];
    FdCombineTaskInfo fdCombineTaskInfo[MAX_FD_COMBINE_TASK_NUM];
    FdCombineCoreSchedule fdCombineCoreSchedules[MAX_FD_COMBINE_AIV_NUM];

    coreNode coreInfo[25];
    splitNode splitInfo[25];

    // Task walk order; see fa950_task::Decode. Appended after the legacy arrays so
    // that every pre-existing offset keeps its value.
    uint32_t taskOrderMode = 0U;

    // Getter functions
    uint32_t get_numHeads() const
    {
        return numHeads;
    }
    uint32_t get_embeddingSize() const
    {
        return embeddingSize;
    }
    uint32_t get_embeddingSizeV() const
    {
        return embeddingSizeV;
    }
    uint32_t get_maxQSeqlen() const
    {
        return maxQSeqlen;
    }
    uint32_t get_maxKvSeqlen() const
    {
        return maxKvSeqlen;
    }
    uint32_t get_kvHeads() const
    {
        return kvHeads;
    }
    uint32_t get_batch() const
    {
        return batch;
    }
    uint32_t get_firstBatchTaskNum() const
    {
        return firstBatchTaskNum;
    }
    uint32_t get_totalTaskNum() const
    {
        return totalTaskNum;
    }
    uint64_t get_qkOutSize() const
    {
        return qkOutSize;
    }
    uint64_t get_smOnlineOutSize() const
    {
        return smOnlineOutSize;
    }
    uint64_t get_pvOutSize() const
    {
        return pvOutSize;
    }
    uint64_t get_UpdateSize() const
    {
        return UpdateSize;
    }
    uint64_t get_workSpaceSize() const
    {
        return workSpaceSize;
    }
    uint64_t get_uniformBatchTaskCount() const
    {
        return uniformBatchTaskCount;
    }
    uint64_t get_fdTailSplit() const
    {
        return fdTailSplit;
    }
    uint32_t get_tailSplitFlag() const
    {
        return static_cast<uint32_t>(fdTailSplit >> 32);
    }
    uint32_t get_headTaskNum() const
    {
        return static_cast<uint32_t>(fdTailSplit & 0xFFFFFFFFULL);
    }
    uint64_t get_splitLseTotalSize() const
    {
        return splitLseTotalSize;
    }
    uint64_t get_splitOTotalSize() const
    {
        return splitOTotalSize;
    }
    uint32_t get_totalSplitNodeNum() const
    {
        return totalSplitNodeNum;
    }
    uint32_t get_needCoreNum() const
    {
        return needCoreNum;
    }
    uint32_t get_flashDecodeFlag() const
    {
        return flashDecodeFlag;
    }
    uint32_t get_fdActiveCoreNum() const
    {
        return fdActiveCoreNum;
    }
    uint32_t get_fdCombineRowNum() const
    {
        return fdCombineRowNum;
    }

    // Setter functions
    void set_numHeads(uint32_t value)
    {
        numHeads = value;
    }
    void set_embeddingSize(uint32_t value)
    {
        embeddingSize = value;
    }
    void set_embeddingSizeV(uint32_t value)
    {
        embeddingSizeV = value;
    }
    void set_maxQSeqlen(uint32_t value)
    {
        maxQSeqlen = value;
    }
    void set_maxKvSeqlen(uint32_t value)
    {
        maxKvSeqlen = value;
    }
    void set_kvHeads(uint32_t value)
    {
        kvHeads = value;
    }
    void set_batch(uint32_t value)
    {
        batch = value;
    }
    void set_firstBatchTaskNum(uint32_t value)
    {
        firstBatchTaskNum = value;
    }
    void set_totalTaskNum(uint32_t value)
    {
        totalTaskNum = value;
    }
    void set_qkOutSize(uint64_t value)
    {
        qkOutSize = value;
    }
    void set_smOnlineOutSize(uint64_t value)
    {
        smOnlineOutSize = value;
    }
    void set_pvOutSize(uint64_t value)
    {
        pvOutSize = value;
    }
    void set_UpdateSize(uint64_t value)
    {
        UpdateSize = value;
    }
    void set_workSpaceSize(uint64_t value)
    {
        workSpaceSize = value;
    }
    void set_uniformBatchTaskCount(uint64_t value)
    {
        uniformBatchTaskCount = value;
    }
    void set_fdTailSplit(uint64_t value)
    {
        fdTailSplit = value;
    }
    void set_tailSplit(uint32_t headTaskNum, uint32_t tailSplitFlag)
    {
        fdTailSplit = (static_cast<uint64_t>(tailSplitFlag) << 32) | static_cast<uint64_t>(headTaskNum);
    }
    void set_sparseMode(int32_t value)
    {
        sparseMode = value;
    }
    void set_globalWindowSize(uint32_t value)
    {
        globalWindowSize = value;
    }
    void set_localWindowSize(uint32_t value)
    {
        localWindowSize = value;
    }
    void set_cacheLayout(uint32_t value)
    {
        cacheLayout = value;
    }
    void set_preToken(int64_t value)
    {
        preToken = value;
    }
    void set_nextToken(int64_t value)
    {
        nextToken = value;
    }
    void set_splitLseTotalSize(uint64_t value)
    {
        splitLseTotalSize = value;
    }
    void set_splitOTotalSize(uint64_t value)
    {
        splitOTotalSize = value;
    }
    void set_totalSplitNodeNum(uint32_t value)
    {
        totalSplitNodeNum = value;
    }
    void set_needCoreNum(uint32_t value)
    {
        needCoreNum = value;
    }

    void set_taskOrderMode(uint32_t value)
    {
        taskOrderMode = value;
    }

    uint32_t get_taskOrderMode() const
    {
        return taskOrderMode;
    }
    void set_flashDecodeFlag(uint32_t value)
    {
        flashDecodeFlag = value;
    }

    int64_t get_qSeqlenAligned() const
    {
        return qSeqlenAligned;
    }
    void set_qSeqlenAligned(int64_t value)
    {
        qSeqlenAligned = value;
    }
    int64_t get_kvSeqlenAligned() const
    {
        return kvSeqlenAligned;
    }
    void set_kvSeqlenAligned(int64_t value)
    {
        kvSeqlenAligned = value;
    }
    uint32_t get_innerPrec() const
    {
        return innerPrec;
    }
    void set_innerPrec(uint32_t value)
    {
        innerPrec = value;
    }
    uint32_t get_actSeqAval() const
    {
        return actSeqAval;
    }
    void set_actSeqAval(uint32_t value)
    {
        actSeqAval = value;
    }
    uint32_t get_qBaseTile() const
    {
        return qBaseTile;
    }
    uint32_t get_kvBaseTile() const
    {
        return kvBaseTile;
    }
    void set_qBaseTile(uint32_t value)
    {
        qBaseTile = value;
    }
    void set_kvBaseTile(uint32_t value)
    {
        kvBaseTile = value;
    }
    uint32_t get_qkL1TileM() const
    {
        return qkL1TileM;
    }
    uint32_t get_qkL1TileN() const
    {
        return qkL1TileN;
    }
    uint32_t get_qkL1TileKLeft() const
    {
        return qkL1TileKLeft;
    }
    uint32_t get_qkL1TileKRight() const
    {
        return qkL1TileKRight;
    }
    uint32_t get_pvL1TileM() const
    {
        return pvL1TileM;
    }
    uint32_t get_pvL1TileN() const
    {
        return pvL1TileN;
    }
    uint32_t get_pvL1TileKLeft() const
    {
        return pvL1TileKLeft;
    }
    uint32_t get_pvL1TileKRight() const
    {
        return pvL1TileKRight;
    }
    uint32_t get_qL1BufNum() const
    {
        return qL1BufNum;
    }
    uint32_t get_kL1BufNum() const
    {
        return kL1BufNum;
    }
    uint32_t get_vL1BufNum() const
    {
        return vL1BufNum;
    }
    uint32_t get_pL1BufNum() const
    {
        return pL1BufNum;
    }
    void set_qkL1TileM(uint32_t value)
    {
        qkL1TileM = value;
    }
    void set_qkL1TileN(uint32_t value)
    {
        qkL1TileN = value;
    }
    void set_qkL1TileKLeft(uint32_t value)
    {
        qkL1TileKLeft = value;
    }
    void set_qkL1TileKRight(uint32_t value)
    {
        qkL1TileKRight = value;
    }
    void set_pvL1TileM(uint32_t value)
    {
        pvL1TileM = value;
    }
    void set_pvL1TileN(uint32_t value)
    {
        pvL1TileN = value;
    }
    void set_pvL1TileKLeft(uint32_t value)
    {
        pvL1TileKLeft = value;
    }
    void set_pvL1TileKRight(uint32_t value)
    {
        pvL1TileKRight = value;
    }
    void set_qL1BufNum(uint32_t value)
    {
        qL1BufNum = value;
    }
    void set_kL1BufNum(uint32_t value)
    {
        kL1BufNum = value;
    }
    void set_vL1BufNum(uint32_t value)
    {
        vL1BufNum = value;
    }
    void set_pL1BufNum(uint32_t value)
    {
        pL1BufNum = value;
    }
};

// Per-forward execution values; never stored in reusable scheduler metadata.
struct FAInferRuntimeData {
    uint32_t numBlocks;
    uint32_t blockSize;
    uint32_t maxNumBlocksPerBatch;
    uint32_t maskType;
    float scaleValue;
    float softcapValue;
    int64_t windowSizeLeft = 0;
    int64_t windowSizeRight = 0;
    uint32_t allowFlashDecode;
    // Physical TND offsets in coreStarts are valid only for the launch that built them.
    uint32_t coreStartOffsetMask = 0U;

    uint32_t get_numBlocks() const
    {
        return numBlocks;
    }
    uint32_t get_blockSize() const
    {
        return blockSize;
    }
    uint32_t get_maxNumBlocksPerBatch() const
    {
        return maxNumBlocksPerBatch;
    }
    uint32_t get_maskType() const
    {
        return maskType;
    }
    float get_scaleValue() const
    {
        return scaleValue;
    }
    float get_softcapValue() const
    {
        return softcapValue;
    }
    int64_t get_windowSizeLeft() const
    {
        return windowSizeLeft;
    }
    int64_t get_windowSizeRight() const
    {
        return windowSizeRight;
    }
    void set_numBlocks(uint32_t value)
    {
        numBlocks = value;
    }
    void set_blockSize(uint32_t value)
    {
        blockSize = value;
    }
    void set_maxNumBlocksPerBatch(uint32_t value)
    {
        maxNumBlocksPerBatch = value;
    }
    void set_maskType(uint32_t value)
    {
        maskType = value;
    }
    void set_scaleValue(float value)
    {
        scaleValue = value;
    }
    void set_softcapValue(float value)
    {
        softcapValue = value;
    }
    void set_windowSizeLeft(int64_t value)
    {
        windowSizeLeft = value;
    }
    void set_windowSizeRight(int64_t value)
    {
        windowSizeRight = value;
    }
};

// CPU tiler convenience aggregate only. Serialize the two bases separately;
// this aggregate is not a device ABI and is never passed to a kernel.
struct FAInferTilingData : FAInferStaticTilingData, FAInferRuntimeData {};

#endif
