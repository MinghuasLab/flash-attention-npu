// Copyright (c) 2026, Minghua Shen.

#ifndef FLASH_ATTENTION_REGULAR_H
#define FLASH_ATTENTION_REGULAR_H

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

struct FAInferTilingData {
    uint32_t numHeads;
    uint32_t embeddingSize;
    uint32_t embeddingSizeV;
    uint32_t numBlocks;
    uint32_t blockSize;
    uint32_t maxQSeqlen;
    uint32_t maxKvSeqlen;
    uint32_t kvHeads;
    uint32_t batch;
    uint32_t maxNumBlocksPerBatch;
    uint32_t firstBatchTaskNum;
    uint32_t totalTaskNum;
    uint32_t maskType;
    uint64_t mm1OutSize;
    uint64_t smOnlineOutSize;
    uint64_t mm2OutSize;
    uint64_t UpdateSize;
    uint64_t workSpaceSize;
    float scaleValue;
    float softcapValue;
    float dropoutValue;
    int64_t alibiSlopesBatchStride;
    uint64_t padding1;
    uint64_t padding2;
    uint32_t fusedTask; // Non-paged grouped-head scheduling; occupies the former padding3 slot.
    int64_t windowSizeLeft = 0;
    int64_t windowSizeRight = 0;
    uint64_t splitLseTotalSize;
    uint64_t splitOTotalSize;
    uint32_t totalSplitNodeNum;
    uint32_t needCoreNum;
    uint32_t flashDecodeFlag;
    uint32_t numSplits;
    uint32_t kvNewSeqlen;
    uint32_t kvCacheSeqlen;
    coreNode coreInfo[25];
    splitNode splitInfo[25];
    __gm__ uint8_t* pDevice = nullptr;
    __gm__ uint8_t* dropMaskDevice = nullptr;
    __gm__ uint8_t* dropMaskMetaDevice = nullptr;
    uint32_t dropMaskCompact = 0;
    // fuseTask geometry for the fixed-layout (BSND/BNSD) path, computed once on
    // the Host (or AICPU) so the AICore only reads it instead of re-running
    // HeadTile/MakeTaskShape (gcd + divides) in every core. All zero means
    // "not precomputed" and the kernel falls back to computing it locally
    // (varlen/TND per-batch shapes still need the device-side version).
    uint32_t fusedNormQBlocks;
    uint32_t fusedNormHeadTile;
    uint32_t fusedNormHeadBlocks;
    uint32_t fusedNormTasks;
    uint32_t fusedTailRows;
    uint32_t fusedTailHeadTile;
    uint32_t fusedTailHeadBlocks;
    uint32_t fusedTotalTasks;
    // Core count used to construct fused task geometry, independent of launch size.
    uint32_t shapeCoreNum;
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
    uint32_t get_numBlocks() const
    {
        return numBlocks;
    }
    uint32_t get_blockSize() const
    {
        return blockSize;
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
    uint32_t get_maxNumBlocksPerBatch() const
    {
        return maxNumBlocksPerBatch;
    }
    uint32_t get_firstBatchTaskNum() const
    {
        return firstBatchTaskNum;
    }
    uint32_t get_totalTaskNum() const
    {
        return totalTaskNum;
    }
    uint32_t get_maskType() const
    {
        return maskType;
    }
    int64_t get_windowSizeLeft() const
    {
        return windowSizeLeft;
    }
    int64_t get_windowSizeRight() const
    {
        return windowSizeRight;
    }
    uint64_t get_mm1OutSize() const
    {
        return mm1OutSize;
    }
    uint64_t get_smOnlineOutSize() const
    {
        return smOnlineOutSize;
    }
    uint64_t get_mm2OutSize() const
    {
        return mm2OutSize;
    }
    uint64_t get_UpdateSize() const
    {
        return UpdateSize;
    }
    uint64_t get_workSpaceSize() const
    {
        return workSpaceSize;
    }
    float get_scaleValue() const
    {
        return scaleValue;
    }
    float get_softcapValue() const
    {
        return softcapValue;
    }
    float get_dropoutValue() const
    {
        return dropoutValue;
    }
    int64_t get_alibiSlopesBatchStride() const
    {
        return alibiSlopesBatchStride;
    }
    uint64_t get_padding1() const
    {
        return padding1;
    }
    uint64_t get_padding2() const
    {
        return padding2;
    }
    uint32_t get_fusedTask() const
    {
        return fusedTask;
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
    __gm__ uint8_t* get_pDevice() const
    {
        return pDevice;
    }
    __gm__ uint8_t* get_dropMaskDevice() const
    {
        return dropMaskDevice;
    }
    __gm__ uint8_t* get_dropMaskMetaDevice() const
    {
        return dropMaskMetaDevice;
    }
    uint32_t get_dropMaskCompact() const
    {
        return dropMaskCompact;
    }
    uint32_t get_flashDecodeFlag() const
    {
        return flashDecodeFlag;
    }
    uint32_t get_numSplits() const
    {
        return numSplits;
    }
    uint32_t get_kvNewSeqlen() const
    {
        return kvNewSeqlen;
    }
    uint32_t get_kvCacheSeqlen() const
    {
        return kvCacheSeqlen;
    }
    uint32_t get_fusedNormQBlocks() const
    {
        return fusedNormQBlocks;
    }
    uint32_t get_fusedNormHeadTile() const
    {
        return fusedNormHeadTile;
    }
    uint32_t get_fusedNormHeadBlocks() const
    {
        return fusedNormHeadBlocks;
    }
    uint32_t get_fusedNormTasks() const
    {
        return fusedNormTasks;
    }
    uint32_t get_fusedTailRows() const
    {
        return fusedTailRows;
    }
    uint32_t get_fusedTailHeadTile() const
    {
        return fusedTailHeadTile;
    }
    uint32_t get_fusedTailHeadBlocks() const
    {
        return fusedTailHeadBlocks;
    }
    uint32_t get_fusedTotalTasks() const
    {
        return fusedTotalTasks;
    }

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
    void set_numBlocks(uint32_t value)
    {
        numBlocks = value;
    }
    void set_blockSize(uint32_t value)
    {
        blockSize = value;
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
    void set_maxNumBlocksPerBatch(uint32_t value)
    {
        maxNumBlocksPerBatch = value;
    }
    void set_firstBatchTaskNum(uint32_t value)
    {
        firstBatchTaskNum = value;
    }
    void set_totalTaskNum(uint32_t value)
    {
        totalTaskNum = value;
    }
    void set_maskType(uint32_t value)
    {
        maskType = value;
    }
    void set_windowSizeLeft(int64_t value)
    {
        windowSizeLeft = value;
    }
    void set_windowSizeRight(int64_t value)
    {
        windowSizeRight = value;
    }
    void set_mm1OutSize(uint64_t value)
    {
        mm1OutSize = value;
    }
    void set_smOnlineOutSize(uint64_t value)
    {
        smOnlineOutSize = value;
    }
    void set_mm2OutSize(uint64_t value)
    {
        mm2OutSize = value;
    }
    void set_UpdateSize(uint64_t value)
    {
        UpdateSize = value;
    }
    void set_workSpaceSize(uint64_t value)
    {
        workSpaceSize = value;
    }
    void set_scaleValue(float value)
    {
        scaleValue = value;
    }
    void set_softcapValue(float value)
    {
        softcapValue = value;
    }
    void set_dropoutValue(float value)
    {
        dropoutValue = value;
    }
    void set_alibiSlopesBatchStride(int64_t value)
    {
        alibiSlopesBatchStride = value;
    }
    void set_padding1(uint64_t value)
    {
        padding1 = value;
    }
    void set_padding2(uint64_t value)
    {
        padding2 = value;
    }
    void set_fusedTask(uint32_t value)
    {
        fusedTask = value;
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
    void set_pDevice(__gm__ uint8_t* value)
    {
        pDevice = value;
    }
    void set_dropMaskDevice(__gm__ uint8_t* value)
    {
        dropMaskDevice = value;
    }
    void set_dropMaskMetaDevice(__gm__ uint8_t* value)
    {
        dropMaskMetaDevice = value;
    }
    void set_dropMaskCompact(uint32_t value)
    {
        dropMaskCompact = value;
    }
    void set_flashDecodeFlag(uint32_t value)
    {
        flashDecodeFlag = value;
    }
    void set_numSplits(uint32_t value)
    {
        numSplits = value;
    }
    void set_kvNewSeqlen(uint32_t value)
    {
        kvNewSeqlen = value;
    }
    void set_kvCacheSeqlen(uint32_t value)
    {
        kvCacheSeqlen = value;
    }
    void set_fusedShape(uint32_t normQBlocks, uint32_t normHeadTile, uint32_t normHeadBlocks, uint32_t normTasks,
                        uint32_t tailRows, uint32_t tailHeadTile, uint32_t tailHeadBlocks, uint32_t totalTasks)
    {
        fusedNormQBlocks = normQBlocks;
        fusedNormHeadTile = normHeadTile;
        fusedNormHeadBlocks = normHeadBlocks;
        fusedNormTasks = normTasks;
        fusedTailRows = tailRows;
        fusedTailHeadTile = tailHeadTile;
        fusedTailHeadBlocks = tailHeadBlocks;
        fusedTotalTasks = totalTasks;
    }
};

#endif
