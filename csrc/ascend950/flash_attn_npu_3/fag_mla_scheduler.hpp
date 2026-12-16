// Copyright (c) 2026, Minghua Shen.
#ifndef FLASH_ATTN_FAG_MLA_SCHEDULER_HPP
#define FLASH_ATTN_FAG_MLA_SCHEDULER_HPP

#include "fag_common.h"
#include "fag_mla_tiling_data.hpp"

// Device-only task decoding and KV-column boundaries. Shape-dependent policy
// is selected once by BuildMlaPlan on Host, not recomputed by each AIC/AIV.
template <FAGTiling950::Layout INPUT_LAYOUT, bool IS_ATTEN_MASK>
class FagMlaScheduler {
  public:
    CATLASS_DEVICE
    void Init(FAGKernelParams const& params, const __gm__ FAGTiling950::FAGTilingData* tiling,
              const __gm__ FAGTiling950::MlaPlan* plan)
    {
        tiling_ = tiling;
        plan_ = plan;
        cuSeqQGm_.SetGlobalBuffer((__gm__ int32_t*)params.cuSeqQlen);
        cuSeqKvGm_.SetGlobalBuffer((__gm__ int32_t*)params.cuSeqKvlen);
        seqUsedQGm_.SetGlobalBuffer((__gm__ int32_t*)params.seqUsedQ);
        seqUsedKvGm_.SetGlobalBuffer((__gm__ int32_t*)params.seqUsedKv);
        hasSeqUsedQ_ = params.seqUsedQ != nullptr;
        hasSeqUsedKv_ = params.seqUsedKv != nullptr;
        batchNum_ = tiling_->batch;
        qSeqlen_ = tiling_->qSeqlen;
        kvSeqlen_ = tiling_->kvSeqlen;
        qHeadNum_ = tiling_->qHeadNum;
        kvHeadNum_ = tiling_->kvHeadNum;
        groupNum_ = tiling_->groupSize;
        qkHeadDim_ = tiling_->qkHeadDim;
        vHeadDim_ = tiling_->vHeadDim;
        qBlockSize_ = tiling_->qTile;
        kvBlockSize_ = tiling_->kvTile;
        coreNum_ = tiling_->usedCoreNum;
        denseChunkSize_ = tiling_->continuousBlockNum;
        tndCausalSwizzle_ = plan->schedule == FAGTiling950::MlaSchedule::TND_CAUSAL_SWIZZLE;
        balancedCausal_ = plan->schedule == FAGTiling950::MlaSchedule::CAUSAL_SWIZZLE;
        interleavedCausal_ = IS_ATTEN_MASK && (plan->schedule == FAGTiling950::MlaSchedule::INTERLEAVED ||
                                               plan->schedule == FAGTiling950::MlaSchedule::TND_WEIGHTED_COLUMNS);
        contiguousTasks_ = plan->contiguousTasks != 0;
        localHeads_ = plan->localHeads;
        causalPairStride_ = plan->causalPairStride;
        if (batchNum_ != 0 && qBlockSize_ != 0 && kvBlockSize_ != 0) {
            LoadDecoderBatch();
        }
    }

    CATLASS_DEVICE
    // A query head has two causal KV columns, costing two Q tiles and one Q
    // tile respectively. Give the shorter lanes first choice of the light
    // columns. A lane finishes its entire column before reusing the dK/dV slot.
    bool DecodeDetColumn(uint32_t lane, uint32_t ordinal, uint32_t row, FAGBlockInfo& block)
    {
        const uint32_t heads = batchNum_ * qHeadNum_;
        const uint32_t extra = heads % coreNum_;
        const uint32_t heavy = heads / coreNum_ + (lane < extra);
        uint32_t head = lane + ordinal * coreNum_, col = 0;
        if (ordinal >= heavy) {
            col = 1;
            ordinal -= heavy;
            const uint32_t shortLanes = coreNum_ - extra;
            const uint32_t fill = extra ? Min(heads, 2 * shortLanes) : 0;
            const uint32_t fillIndex = lane >= extra ? lane - extra : heads;
            const uint32_t fillCount = fillIndex < fill ? 1 + (fill - 1 - fillIndex) / shortLanes : 0;
            head =
                ordinal < fillCount ? fillIndex + ordinal * shortLanes : fill + lane + (ordinal - fillCount) * coreNum_;
            if (head >= heads)
                return false;
        }
        const uint32_t b = head / qHeadNum_, h = head % qHeadNum_;
        const uint32_t s1 = col + row;
        FillBlockInfoFrom(b, h / 2, h % 2, s1, col, b * 256, b * 256, 256, 256, block);
        block.loadKv = block.initDkv = row == 0;
        block.flushDkv = s1 == 1;
        return true;
    }

    CATLASS_DEVICE
    bool FindFirstCoreTask(uint32_t coreIdx, FAGBlockInfo& block, uint64_t& kvGroupId)
    {
        if (plan_->schedule == FAGTiling950::MlaSchedule::TND_WEIGHTED_COLUMNS) {
            kvGroupId = plan_->weightedTaskStarts[coreIdx];
            denseTaskEnd_ = plan_->weightedTaskStarts[coreIdx + 1];
            return kvGroupId < denseTaskEnd_ && DecodeBlock(kvGroupId, block);
        }
        if (!IS_ATTEN_MASK || interleavedCausal_) {
            const uint64_t totalTasks = interleavedCausal_ ? CountCausalTasks() : CountDenseTasks();
            if (contiguousTasks_) {
                const uint64_t perCore = totalTasks / coreNum_;
                const uint32_t extra = totalTasks % coreNum_;
                const uint64_t begin = perCore * coreIdx + Min(coreIdx, extra);
                const uint64_t end = begin + perCore + (coreIdx < extra);
                kvGroupId = begin;
                denseTaskEnd_ = end;
                return kvGroupId < denseTaskEnd_ && DecodeBlock(kvGroupId, block);
            }
            denseRoundSize_ = static_cast<uint64_t>(coreNum_) * denseChunkSize_;
            const uint64_t tailTasks = totalTasks % denseRoundSize_;
            denseFullEnd_ = totalTasks - tailTasks;
            const uint64_t tailPerCore = tailTasks / coreNum_;
            const uint32_t extraCores = static_cast<uint32_t>(tailTasks % coreNum_);
            // Keep the original chunk order for complete rounds and balance the tail.
            denseTailBegin_ = denseFullEnd_ + coreIdx * tailPerCore + Min(coreIdx, extraCores);
            denseTaskEnd_ = denseTailBegin_ + tailPerCore + (coreIdx < extraCores);
            kvGroupId = denseFullEnd_ != 0 ? static_cast<uint64_t>(coreIdx) * denseChunkSize_ : denseTailBegin_;
            if (kvGroupId >= denseTaskEnd_ || !DecodeBlock(kvGroupId, block)) {
                return false;
            }
            block.loadKv = true;
            block.initDkv = true;
            block.flushDkv = false;
            return true;
        }
        kvGroupId = 0;
        if (tndCausalSwizzle_) {
            return DecodeTndCausalSwizzle(coreIdx, 0, block);
        }
        if (balancedCausal_) {
            return DecodeBalancedTask(coreIdx, 0, block);
        }
        for (uint32_t batch = 0; batch < batchNum_; ++batch) {
            uint64_t qbs = 0;
            uint64_t kbs = 0;
            uint32_t sq = 0;
            uint32_t sk = 0;
            GetBatchShape(batch, qbs, kbs, sq, sk);
            const uint32_t s2Num = static_cast<uint32_t>(CeilDiv(sk, kvBlockSize_));
            for (uint32_t n2 = 0; n2 < kvHeadNum_; ++n2) {
                for (uint32_t s2 = 0; s2 < s2Num; ++s2, ++kvGroupId) {
                    const bool causalPair =
                        tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::CAUSAL) &&
                        FAGTiling950::UseCausalColumnPair(coreNum_, batchNum_, kvHeadNum_, s2Num);
                    const uint32_t owner = causalPair ? FAGTiling950::CausalColumnOwner(coreNum_, kvHeadNum_, batch, n2,
                                                                                        s2, s2Num, causalPairStride_)
                                                      : static_cast<uint32_t>(kvGroupId % coreNum_);
                    if (owner != coreIdx) {
                        continue;
                    }
                    uint32_t first = 0;
                    uint32_t count = 0;
                    GetValidS1BlockRange(sq, sk, s2, first, count);
                    if (count != 0) {
                        FillBlockInfoFrom(batch, n2, 0, first, s2, qbs, kbs, sq, sk, block);
                        block.loadKv = true;
                        block.initDkv = true;
                        block.flushDkv = groupNum_ == 1 && count == 1;
                        return true;
                    }
                }
            }
        }
        return false;
    }

    CATLASS_DEVICE
    bool FindNextCoreTask(uint32_t coreIdx, const FAGBlockInfo& cur, uint64_t curKvGroupId, FAGBlockInfo& next,
                          uint64_t& nextKvGroupId)
    {
        if (!IS_ATTEN_MASK || interleavedCausal_) {
            nextKvGroupId = cur.blockId + 1;
            if (cur.blockId < denseFullEnd_ && nextKvGroupId % denseChunkSize_ == 0) {
                nextKvGroupId = nextKvGroupId - denseChunkSize_ + denseRoundSize_;
                if (nextKvGroupId >= denseFullEnd_) {
                    nextKvGroupId = denseTailBegin_;
                }
            }
            if (nextKvGroupId >= denseTaskEnd_ || !DecodeBlock(nextKvGroupId, next)) {
                return false;
            }
            const bool sameKv =
                cur.batchIdx == next.batchIdx && cur.n2Idx == next.n2Idx && cur.s2BlockIdx == next.s2BlockIdx;
            next.loadKv = !sameKv;
            next.initDkv = !sameKv;
            return true;
        }
        if (tndCausalSwizzle_) {
            nextKvGroupId = curKvGroupId + 1;
            if (!DecodeTndCausalSwizzle(coreIdx, nextKvGroupId, next)) {
                return false;
            }
            const bool sameKv =
                cur.batchIdx == next.batchIdx && cur.n2Idx == next.n2Idx && cur.s2BlockIdx == next.s2BlockIdx;
            next.loadKv = !sameKv;
            next.initDkv = !sameKv;
            return true;
        }
        if (balancedCausal_) {
            nextKvGroupId = curKvGroupId + 1;
            return DecodeBalancedTask(coreIdx, nextKvGroupId, next);
        }
        uint32_t firstValidS1 = 0;
        uint32_t validS1Num = 0;
        GetValidS1BlockRange(cur.curBatchS1, cur.curBatchS2, cur.s2BlockIdx, firstValidS1, validS1Num);
        if (validS1Num == 0) {
            return false;
        }
        const uint32_t s1Ord = cur.s1BlockIdx - firstValidS1;
        const uint64_t qBatchStart = cur.totalS1Start - cur.s1Start;
        const uint64_t kvBatchStart = cur.totalS2Start - cur.s2Start;

        // Same (batch, n2, s2Block) group: advance group/s1Ord.
        if (s1Ord + 1 < validS1Num) {
            FillBlockInfoFrom(cur.batchIdx, cur.n2Idx, cur.groupIdx, cur.s1BlockIdx + 1, cur.s2BlockIdx, qBatchStart,
                              kvBatchStart, cur.curBatchS1, cur.curBatchS2, next);
            const uint32_t taskInGroup = cur.groupIdx * validS1Num + (s1Ord + 1);
            const uint32_t tasksInGroup = groupNum_ * validS1Num;
            next.loadKv = (taskInGroup == 0);
            next.initDkv = (taskInGroup == 0);
            next.flushDkv = (taskInGroup + 1 == tasksInGroup);
            nextKvGroupId = curKvGroupId;
            return true;
        }
        if (cur.groupIdx + 1 < groupNum_) {
            FillBlockInfoFrom(cur.batchIdx, cur.n2Idx, cur.groupIdx + 1, firstValidS1, cur.s2BlockIdx, qBatchStart,
                              kvBatchStart, cur.curBatchS1, cur.curBatchS2, next);
            const uint32_t taskInGroup = (cur.groupIdx + 1) * validS1Num;
            const uint32_t tasksInGroup = groupNum_ * validS1Num;
            next.loadKv = (taskInGroup == 0);
            next.initDkv = (taskInGroup == 0);
            next.flushDkv = (taskInGroup + 1 == tasksInGroup);
            nextKvGroupId = curKvGroupId;
            return true;
        }

        // Cross s2Block/n2/batch to the next s2Block owned by this core.
        uint32_t batchIdx = cur.batchIdx;
        uint32_t n2Idx = cur.n2Idx;
        uint32_t s2BlockIdx = cur.s2BlockIdx + 1;
        uint64_t kvGroupId = curKvGroupId + 1;
        uint32_t s1Length = cur.curBatchS1;
        uint32_t s2Length = cur.curBatchS2;
        uint64_t qbs = qBatchStart;
        uint64_t kvbs = kvBatchStart;
        uint32_t s2BlockNum = static_cast<uint32_t>(CeilDiv(s2Length, kvBlockSize_));

        while (batchIdx < batchNum_) {
            while (n2Idx < kvHeadNum_) {
                while (s2BlockIdx < s2BlockNum) {
                    const bool causalPair =
                        tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::CAUSAL) &&
                        FAGTiling950::UseCausalColumnPair(coreNum_, batchNum_, kvHeadNum_, s2BlockNum);
                    const uint32_t owner =
                        causalPair ? FAGTiling950::CausalColumnOwner(coreNum_, kvHeadNum_, batchIdx, n2Idx, s2BlockIdx,
                                                                     s2BlockNum, causalPairStride_)
                                   : static_cast<uint32_t>(kvGroupId % coreNum_);
                    if (owner == coreIdx) {
                        GetValidS1BlockRange(s1Length, s2Length, s2BlockIdx, firstValidS1, validS1Num);
                        if (validS1Num != 0) {
                            FillBlockInfoFrom(batchIdx, n2Idx, 0, firstValidS1, s2BlockIdx, qbs, kvbs, s1Length,
                                              s2Length, next);
                            next.loadKv = true;
                            next.initDkv = true;
                            next.flushDkv = (groupNum_ == 1 && validS1Num == 1);
                            nextKvGroupId = kvGroupId;
                            return true;
                        }
                    }
                    ++s2BlockIdx;
                    ++kvGroupId;
                }
                ++n2Idx;
                s2BlockIdx = 0;
            }
            ++batchIdx;
            n2Idx = 0;
            s2BlockIdx = 0;
            if (batchIdx < batchNum_) {
                GetBatchShape(batchIdx, qbs, kvbs, s1Length, s2Length);
                s2BlockNum = static_cast<uint32_t>(CeilDiv(s2Length, kvBlockSize_));
            }
        }
        return false;
    }

    CATLASS_DEVICE
    static bool SameKvColumn(FAGBlockInfo const& lhs, FAGBlockInfo const& rhs)
    {
        return lhs.batchIdx == rhs.batchIdx && lhs.n2Idx == rhs.n2Idx && lhs.s2BlockIdx == rhs.s2BlockIdx;
    }

  private:
    CATLASS_DEVICE
    void GetBatchShape(uint32_t batchIdx, uint64_t& qBatchStart, uint64_t& kvBatchStart, uint32_t& s1Length,
                       uint32_t& s2Length)
    {
        if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND) {
            const uint64_t qEnd = static_cast<uint64_t>(cuSeqQGm_.GetValue(batchIdx));
            const uint64_t kvEnd = static_cast<uint64_t>(cuSeqKvGm_.GetValue(batchIdx));
            qBatchStart = batchIdx == 0 ? 0 : static_cast<uint64_t>(cuSeqQGm_.GetValue(batchIdx - 1));
            kvBatchStart = batchIdx == 0 ? 0 : static_cast<uint64_t>(cuSeqKvGm_.GetValue(batchIdx - 1));
            // *Used* lengths from seqused when provided; batch starts stay on cu.
            s1Length = hasSeqUsedQ_ ? static_cast<uint32_t>(seqUsedQGm_.GetValue(batchIdx))
                                    : static_cast<uint32_t>(qEnd - qBatchStart);
            s2Length = hasSeqUsedKv_ ? static_cast<uint32_t>(seqUsedKvGm_.GetValue(batchIdx))
                                     : static_cast<uint32_t>(kvEnd - kvBatchStart);
        } else {
            s1Length = qSeqlen_;
            s2Length = kvSeqlen_;
            qBatchStart = static_cast<uint64_t>(batchIdx) * s1Length;
            kvBatchStart = static_cast<uint64_t>(batchIdx) * s2Length;
        }
    }

    CATLASS_DEVICE
    void GetValidS1BlockRange(uint32_t s1Length, uint32_t s2Length, uint32_t s2BlockIdx, uint32_t& firstValidS1,
                              uint32_t& validS1Num)
    {
        validS1Num = 0;
        // No mask: every S1 block is valid.
        if constexpr (!IS_ATTEN_MASK) {
            validS1Num = static_cast<uint32_t>(CeilDiv(s1Length, qBlockSize_));
            return;
        }
        firstValidS1 = 0;
        const int64_t s2Start = static_cast<int64_t>(s2BlockIdx) * kvBlockSize_;
        const int64_t delta = static_cast<int64_t>(s2Length) - s1Length;
        // Causal: only the first S1 block is restricted; the range extends
        // to the final Q block, without a left-window or KV-tail calculation.
        if (tiling_->maskType == static_cast<uint32_t>(FAGTiling950::MaskType::CAUSAL)) {
            const int64_t s1IdxUp = Max(static_cast<int64_t>(0), s2Start - delta);
            if (s1IdxUp >= s1Length) {
                return;
            }
            firstValidS1 = static_cast<uint32_t>(s1IdxUp / qBlockSize_);
            validS1Num = static_cast<uint32_t>(CeilDiv(s1Length, qBlockSize_)) - firstValidS1;
            return;
        }

        // BAND: both S1 boundaries depend on the window and actual KV tile size.
        const int64_t s1IdxUp =
            tiling_->s2Token == INT32_MAX ? 0 : Max(static_cast<int64_t>(0), s2Start - delta - tiling_->s2Token);
        const int64_t s2RealSize = Min(static_cast<int64_t>(kvBlockSize_), static_cast<int64_t>(s2Length) - s2Start);
        const int64_t s1IdxDown = tiling_->s1Token == INT32_MAX ? s1Length
                                                                : Min(static_cast<int64_t>(s1Length),
                                                                      s2Start + s2RealSize - delta + tiling_->s1Token);
        if (s1IdxUp >= s1IdxDown) {
            return;
        }
        firstValidS1 = static_cast<uint32_t>(s1IdxUp / qBlockSize_);
        validS1Num = static_cast<uint32_t>((s1IdxDown + qBlockSize_ - 1) / qBlockSize_) - firstValidS1;
    }

    CATLASS_DEVICE
    uint64_t CountValidS1Blocks(uint32_t s1Length, uint32_t s2Length, uint32_t s2BlockNum)
    {
        uint64_t count = 0;
        for (uint32_t s2BlockIdx = 0; s2BlockIdx < s2BlockNum; ++s2BlockIdx) {
            uint32_t firstValidS1 = 0;
            uint32_t validS1Num = 0;
            GetValidS1BlockRange(s1Length, s2Length, s2BlockIdx, firstValidS1, validS1Num);
            count += validS1Num;
        }
        return count;
    }

    CATLASS_DEVICE
    void LoadDecoderBatch()
    {
        GetBatchShape(decoderBatchIdx_, decoderQBatchStart_, decoderKvBatchStart_, decoderS1Length_, decoderS2Length_);
        decoderS1BlockNum_ = static_cast<uint32_t>(CeilDiv(decoderS1Length_, qBlockSize_));
        decoderS2BlockNum_ = static_cast<uint32_t>(CeilDiv(decoderS2Length_, kvBlockSize_));
        decoderValidS1PerN2_ = CountValidS1Blocks(decoderS1Length_, decoderS2Length_, decoderS2BlockNum_);
        decoderBatchBlockNum_ = kvHeadNum_ * groupNum_ * decoderValidS1PerN2_;
        decoderN2Idx_ = 0;
        decoderGroupIdx_ = 0;
        decoderS2BlockIdx_ = 0;
        decoderS2BlockBegin_ = 0;
    }

    CATLASS_DEVICE
    void FillBlockInfo(uint64_t blockId, uint32_t n2Idx, uint32_t groupIdx, uint32_t s1BlockIdx, uint32_t s2BlockIdx,
                       FAGBlockInfo& block)
    {
        const uint32_t s1Start = s1BlockIdx * qBlockSize_;
        const uint32_t s2Start = s2BlockIdx * kvBlockSize_;
        const uint64_t totalS1Start = decoderQBatchStart_ + s1Start;
        const uint64_t totalS2Start = decoderKvBatchStart_ + s2Start;
        const uint64_t qHeadIdx = static_cast<uint64_t>(n2Idx) * groupNum_ + groupIdx;

        block.blockId = blockId;
        block.batchIdx = decoderBatchIdx_;
        block.n2Idx = n2Idx;
        block.groupIdx = groupIdx;
        block.s1BlockIdx = s1BlockIdx;
        block.s2BlockIdx = s2BlockIdx;
        block.s1Start = s1Start;
        block.s2Start = s2Start;
        block.curBatchS1 = decoderS1Length_;
        block.curBatchS2 = decoderS2Length_;
        block.s1Extend = Min(qBlockSize_, decoderS1Length_ - s1Start);
        block.s2Extend = Min(kvBlockSize_, decoderS2Length_ - s2Start);
        block.totalS1Start = totalS1Start;
        block.totalS2Start = totalS2Start;
        block.qOffset = (totalS1Start * qHeadNum_ + qHeadIdx) * qkHeadDim_;
        block.kOffset = (totalS2Start * kvHeadNum_ + n2Idx) * qkHeadDim_;
        block.vOffset = (totalS2Start * kvHeadNum_ + n2Idx) * vHeadDim_;
        block.doutOffset = (totalS1Start * qHeadNum_ + qHeadIdx) * vHeadDim_;
        // TODO: M方向划分和MM1输出一致
        block.firstHalfRealS1 = CeilDiv(block.s1Extend, 2U);
    }

    CATLASS_DEVICE
    bool DecodeBlock(uint64_t blockId, FAGBlockInfo& block)
    {
        // ------------bIdx------------
        while (decoderBatchIdx_ < batchNum_ && blockId >= decoderBatchBlockBegin_ + decoderBatchBlockNum_) {
            decoderBatchBlockBegin_ += decoderBatchBlockNum_;
            ++decoderBatchIdx_;
            if (decoderBatchIdx_ < batchNum_) {
                LoadDecoderBatch();
            }
        }
        if (decoderBatchIdx_ >= batchNum_) {
            return false;
        }
        // ------------n2Idx------------
        const uint64_t blockNumPerN2 = static_cast<uint64_t>(groupNum_) * (decoderValidS1PerN2_);
        const uint64_t blockInBatch = blockId - decoderBatchBlockBegin_;
        const uint32_t n2Idx = static_cast<uint32_t>(blockInBatch / blockNumPerN2);
        const uint64_t blockInN2 = blockInBatch % blockNumPerN2;
        if (n2Idx != decoderN2Idx_) {
            decoderN2Idx_ = n2Idx;
            decoderGroupIdx_ = 0;
            decoderS2BlockIdx_ = 0;
            decoderS2BlockBegin_ = 0;
        }
        if (localHeads_ != 0) {
            // Preserve blockId as the linear cursor. Decode (column, local head, row)
            // within each lane, retaining atomic dKV reduction between lanes.
            const uint64_t laneTiles = localHeads_ * decoderValidS1PerN2_;
            const uint32_t lane = blockInN2 / laneTiles;
            uint32_t offset = blockInN2 % laneTiles;
            for (uint32_t j = 0; j < decoderS2BlockNum_; ++j) {
                const uint32_t col = (lane + j) % decoderS2BlockNum_;
                uint32_t first = 0, rows = 0;
                GetValidS1BlockRange(decoderS1Length_, decoderS2Length_, col, first, rows);
                if (offset < localHeads_ * rows) {
                    FillBlockInfo(blockId, n2Idx, lane * localHeads_ + offset / rows, first + offset % rows, col,
                                  block);
                    return true;
                }
                offset -= localHeads_ * rows;
            }
            return false;
        }
        // ------------gIdx------------
        const uint32_t groupIdx = static_cast<uint32_t>(blockInN2 / decoderValidS1PerN2_);
        const uint64_t blockInGroup = blockInN2 % decoderValidS1PerN2_;
        if (groupIdx != decoderGroupIdx_) {
            decoderGroupIdx_ = groupIdx;
            decoderS2BlockIdx_ = 0;
            decoderS2BlockBegin_ = 0;
        }
        // ------------s2Idx------------
        uint32_t firstValidS1 = 0;
        uint32_t validS1Num = 0;
        while (decoderS2BlockIdx_ < decoderS2BlockNum_) {
            GetValidS1BlockRange(decoderS1Length_, decoderS2Length_, decoderS2BlockIdx_, firstValidS1, validS1Num);
            const uint64_t s2BlockTasks = validS1Num;
            if (blockInGroup < decoderS2BlockBegin_ + s2BlockTasks) {
                break;
            }
            decoderS2BlockBegin_ += s2BlockTasks;
            ++decoderS2BlockIdx_;
        }
        if (decoderS2BlockIdx_ >= decoderS2BlockNum_) {
            return false;
        }
        // ------------s1Idx------------
        const uint64_t blockInS2 = blockInGroup - decoderS2BlockBegin_;
        const uint32_t s1BlockIdx = firstValidS1 + static_cast<uint32_t>(blockInS2);
        FillBlockInfo(blockId, n2Idx, groupIdx, s1BlockIdx, decoderS2BlockIdx_, block);
        return true;
    }

    CATLASS_DEVICE
    bool DecodeTndCausalSwizzle(uint32_t coreIdx, uint64_t localTask, FAGBlockInfo& block)
    {
        while (decoderBatchIdx_ < batchNum_) {
            const uint64_t rows = decoderS1BlockNum_;
            const uint64_t width = rows + 1;
            const uint64_t columns = width * (qHeadNum_ / 2);
            const uint64_t owned = columns > coreIdx ? CeilDiv(columns - coreIdx, static_cast<uint64_t>(coreNum_)) : 0;
            const uint64_t offset = localTask - tndSwizzleBegin_;
            if (offset < owned * rows) {
                const uint64_t column = offset / rows * coreNum_ + coreIdx;
                const uint32_t j = column % width;
                const uint32_t row = offset % rows;
                const bool upper = j > row;
                const uint32_t head = (column / width) * 2 + upper;
                const uint32_t kv = upper ? rows - j : j;
                const uint32_t q = upper ? row + kv : row;
                FillBlockInfo(localTask, head, 0, q, kv, block);
                return true;
            }
            tndSwizzleBegin_ += owned * rows;
            if (++decoderBatchIdx_ < batchNum_) {
                LoadDecoderBatch();
            }
        }
        return false;
    }

    CATLASS_DEVICE
    bool DecodeBalancedTask(uint32_t coreIdx, uint64_t localTask, FAGBlockInfo& block)
    {
        const uint64_t m = qSeqlen_ / qBlockSize_;
        const uint64_t virtualColumn = (localTask / m) * coreNum_ + coreIdx;
        const uint64_t pairCount = static_cast<uint64_t>(batchNum_) * qHeadNum_ / 2;
        if (virtualColumn >= pairCount * (m + 1)) {
            return false;
        }
        const uint64_t pair = virtualColumn / (m + 1);
        const uint32_t j = static_cast<uint32_t>(virtualColumn % (m + 1));
        const uint32_t phase = static_cast<uint32_t>(localTask % m);
        const uint32_t r = static_cast<uint32_t>((j + phase) % m);
        const bool lower = j <= r;
        const uint64_t flatHead = 2 * pair + (lower ? 0 : 1);
        const uint32_t batch = static_cast<uint32_t>(flatHead / qHeadNum_);
        const uint32_t qHead = static_cast<uint32_t>(flatHead % qHeadNum_);
        const uint32_t s1 = lower ? r : static_cast<uint32_t>(m - 1 - r);
        const uint32_t s2 = lower ? j : static_cast<uint32_t>(m - j);
        FillBlockInfoFrom(batch, qHead / groupNum_, qHead % groupNum_, s1, s2, static_cast<uint64_t>(batch) * qSeqlen_,
                          static_cast<uint64_t>(batch) * kvSeqlen_, qSeqlen_, kvSeqlen_, block);
        const uint32_t split = static_cast<uint32_t>(m - j);
        const bool hasTwoSegments = j != 0 && j != m;
        block.loadKv = phase == 0 || (hasTwoSegments && phase == split);
        block.initDkv = block.loadKv;
        block.flushDkv = phase + 1 == m || (hasTwoSegments && phase + 1 == split);
        return true;
    }

    CATLASS_DEVICE
    uint64_t CountDenseTasks()
    {
        if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND) {
            uint64_t tiles = 0;
            for (uint32_t batch = 0; batch < batchNum_; ++batch) {
                uint64_t qStart = 0;
                uint64_t kvStart = 0;
                uint32_t qLength = 0;
                uint32_t kvLength = 0;
                GetBatchShape(batch, qStart, kvStart, qLength, kvLength);
                tiles += static_cast<uint64_t>(CeilDiv(qLength, qBlockSize_)) * CeilDiv(kvLength, kvBlockSize_);
            }
            return qHeadNum_ * tiles;
        }
        return qHeadNum_ * batchNum_ * CeilDiv(qSeqlen_, qBlockSize_) * CeilDiv(kvSeqlen_, kvBlockSize_);
    }

    CATLASS_DEVICE
    uint64_t CountCausalTasks()
    {
        if constexpr (INPUT_LAYOUT == FAGTiling950::Layout::TND) {
            uint64_t tiles = 0;
            for (uint32_t batch = 0; batch < batchNum_; ++batch) {
                uint64_t qStart = 0;
                uint64_t kvStart = 0;
                uint32_t qLength = 0;
                uint32_t kvLength = 0;
                GetBatchShape(batch, qStart, kvStart, qLength, kvLength);
                tiles += CountValidS1Blocks(qLength, kvLength, CeilDiv(kvLength, kvBlockSize_));
            }
            return tiles * qHeadNum_;
        }
        return decoderBatchBlockNum_ * batchNum_;
    }

    CATLASS_DEVICE
    void FillBlockInfoFrom(uint32_t batchIdx, uint32_t n2Idx, uint32_t groupIdx, uint32_t s1BlockIdx,
                           uint32_t s2BlockIdx, uint64_t qBatchStart, uint64_t kvBatchStart, uint32_t s1Length,
                           uint32_t s2Length, FAGBlockInfo& block)
    {
        const uint32_t s1Start = s1BlockIdx * qBlockSize_;
        const uint32_t s2Start = s2BlockIdx * kvBlockSize_;
        const uint64_t totalS1Start = qBatchStart + s1Start;
        const uint64_t totalS2Start = kvBatchStart + s2Start;
        const uint64_t qHeadIdx = static_cast<uint64_t>(n2Idx) * groupNum_ + groupIdx;

        block.batchIdx = batchIdx;
        block.n2Idx = n2Idx;
        block.groupIdx = groupIdx;
        block.s1BlockIdx = s1BlockIdx;
        block.s2BlockIdx = s2BlockIdx;
        block.s1Start = s1Start;
        block.s2Start = s2Start;
        block.curBatchS1 = s1Length;
        block.curBatchS2 = s2Length;
        block.s1Extend = Min(qBlockSize_, s1Length - s1Start);
        block.s2Extend = Min(kvBlockSize_, s2Length - s2Start);
        block.totalS1Start = totalS1Start;
        block.totalS2Start = totalS2Start;
        block.qOffset = (totalS1Start * qHeadNum_ + qHeadIdx) * qkHeadDim_;
        block.kOffset = (totalS2Start * kvHeadNum_ + n2Idx) * qkHeadDim_;
        block.vOffset = (totalS2Start * kvHeadNum_ + n2Idx) * vHeadDim_;
        block.doutOffset = (totalS1Start * qHeadNum_ + qHeadIdx) * vHeadDim_;
        block.firstHalfRealS1 = CeilDiv(block.s1Extend, 2U);
    }

    const __gm__ FAGTiling950::FAGTilingData* tiling_ = nullptr;
    const __gm__ FAGTiling950::MlaPlan* plan_ = nullptr;
    AscendC::GlobalTensor<int32_t> cuSeqQGm_, cuSeqKvGm_, seqUsedQGm_, seqUsedKvGm_;
    bool hasSeqUsedQ_ = false, hasSeqUsedKv_ = false;
    uint32_t batchNum_ = 0, qSeqlen_ = 0, kvSeqlen_ = 0;
    uint64_t qHeadNum_ = 0, kvHeadNum_ = 0, qkHeadDim_ = 0, vHeadDim_ = 0;
    uint32_t groupNum_ = 0, qBlockSize_ = 0, kvBlockSize_ = 0, coreNum_ = 0, denseChunkSize_ = 0;
    uint64_t denseRoundSize_ = 0, denseFullEnd_ = 0, denseTailBegin_ = 0, denseTaskEnd_ = 0;
    uint32_t localHeads_ = 0;
    uint32_t causalPairStride_ = 1;
    uint32_t decoderBatchIdx_ = 0;
    uint64_t decoderBatchBlockBegin_ = 0, decoderBatchBlockNum_ = 0;
    uint64_t decoderQBatchStart_ = 0, decoderKvBatchStart_ = 0;
    uint32_t decoderS1Length_ = 0, decoderS2Length_ = 0, decoderS1BlockNum_ = 0, decoderS2BlockNum_ = 0;
    uint64_t decoderValidS1PerN2_ = 0;
    uint32_t decoderN2Idx_ = 0, decoderGroupIdx_ = 0, decoderS2BlockIdx_ = 0;
    uint64_t decoderS2BlockBegin_ = 0, tndSwizzleBegin_ = 0;
    bool interleavedCausal_ = false, tndCausalSwizzle_ = false, balancedCausal_ = false, contiguousTasks_ = false;
};
#endif
