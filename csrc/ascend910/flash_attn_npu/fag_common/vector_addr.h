/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 *
 * Migrated from ops-transformer FAG basic non-det vec_addr:
 * ROW_4 / ROW_2 packing aligned with cube_addr dual-list schedule.
 */

#ifndef __VECTORAddr_H__
#define __VECTORAddr_H__

#include "common_header.h"
#include "uniform_kv_partition.h"
#include "packed_head_owner.h"

template <MaskType maskType, InputLayout inputLayout>
class VectorAddr {
  public:
    struct VecAddrInfo* globalVecAddr;

    int32_t s1BlockNum;
    int32_t s2BlockNum;
    int32_t s2TailLength;
    int32_t s1TailLength;
    int32_t roundId = 1;
    int32_t g;
    int32_t lastBatchQSum;
    int32_t lastBatchKSum;

    __aicore__ uint64_t getSeqRealLength(int32_t sIdx, int32_t len, int32_t s_block_num, int32_t s_tail)
    {
        if (s_tail > 0 && (sIdx + len == s_block_num)) {
            return (len - 1) * BASE_BLOCK_LENGTH + s_tail;
        } else {
            return len * BASE_BLOCK_LENGTH;
        }
    }

    __aicore__ int64_t getSeqLenQ(int32_t i)
    {
        if constexpr (inputLayout == InputLayout::TND) {
            if (i == 0) {
                return ((__gm__ int32_t*)cu_seq_qlen_addr)[0];
            }
            return ((__gm__ int32_t*)cu_seq_qlen_addr)[i] - ((__gm__ int32_t*)cu_seq_qlen_addr)[i - 1];
        } else {
            return qSeqlenFixed;
        }
    }

    __aicore__ int64_t getSeqLenK(int32_t i)
    {
        if constexpr (inputLayout == InputLayout::TND) {
            if (i == 0) {
                return ((__gm__ int32_t*)cu_seq_kvlen_addr)[0];
            }
            return ((__gm__ int32_t*)cu_seq_kvlen_addr)[i] - ((__gm__ int32_t*)cu_seq_kvlen_addr)[i - 1];
        } else {
            return kSeqlenFixed;
        }
    }

    __aicore__ int64_t getTotalLenQ(int32_t i)
    {
        if constexpr (inputLayout == InputLayout::TND) {
            return ((__gm__ int32_t*)cu_seq_qlen_addr)[i];
        } else {
            return (i + 1) * qSeqlenFixed;
        }
    }

    __aicore__ int64_t getTotalLenK(int32_t i)
    {
        if constexpr (inputLayout == InputLayout::TND) {
            return ((__gm__ int32_t*)cu_seq_kvlen_addr)[i];
        } else {
            return (i + 1) * kSeqlenFixed;
        }
    }

    __aicore__ void getOffset(VecBlockInfo& vecPhyAddr, int32_t s1Id, int32_t s2Id, int32_t blockId, int row, int col)
    {
        vecPhyAddr.batchIdx = batchIdx;
        vecPhyAddr.nheadsIdx = headNumIdx;
        vecPhyAddr.SeqQIdx = s1Id + row;
        vecPhyAddr.SeqKIdx = s2Id + col;
        vecPhyAddr.nheadsKIdx = headNumIdx / g;
        vecPhyAddr.gIdx = headNumIdx % g;
        vecPhyAddr.offset = blockId * BASE_BLOCK_LENGTH * BASE_BLOCK_LENGTH;
        vecPhyAddr.lengthy = BASE_BLOCK_LENGTH;
        vecPhyAddr.lengthx = BASE_BLOCK_LENGTH;

        if ((row + s1Id == s1BlockNum - 1) && s1TailLength > 0) {
            vecPhyAddr.lengthy = s1TailLength;
        }
        if ((col + s2Id == s2BlockNum - 1) && s2TailLength > 0) {
            vecPhyAddr.lengthx = s2TailLength;
        }
    }

    __aicore__ void blockAdd(int ky)
    {
        int col = (VEC_BLOCK_LIMIT - num) / ky;
        int startS1Id = s1Idx;
        int startS2Id = s2Idx;
        bool ur = true;
        int kx;
        int cnt;

        if constexpr (maskType == MaskType::NO_MASK) {
            if (startS2Id + col < s2BlockNum) {
                s2Idx += col;
            } else {
                col = s2BlockNum - startS2Id;
                s2Idx = 0;
                s1Idx += ky;
            }

            record(startS1Id, startS2Id, col, ky, col * ky, false, lastBatchQSum, lastBatchKSum);
            num += col * ky;
            return;
        }

        if (startS2Id + col == startS1Id + 1) {
            col = (VEC_BLOCK_LIMIT + 1 - num) / ky;
        }

        int reachS2Edge = s2BlockNum < startS1Id + ky;
        int kxMax = reachS2Edge ? s2BlockNum : startS1Id + ky;

        if (col + startS2Id >= kxMax) {
            kx = kxMax - startS2Id;
            s2Idx = 0;
            s1Idx += ky;

            ur = (reachS2Edge || ky == 1);
            cnt = kx * ky - !ur;
        } else {
            kx = col;
            s2Idx += kx;
            cnt = kx * ky;
            if (startS1Id + 1 < startS2Id + kx) {
                ur = false;
            }
        }

        record(startS1Id, startS2Id, kx, ky, cnt, ur, lastBatchQSum, lastBatchKSum);
        num += cnt;
    }

    __aicore__ __inline__ void record(int32_t s1Id, int32_t s2Id, int32_t kx, int32_t ky, int32_t cnt, int32_t /*ur*/,
                                      int32_t /*leftLastBatchSum*/, int32_t /*rightLastBatchSum*/)
    {
        if (coreSegmentBlockNum % coreNum != cubeIdx) {
            return;
        }
        int32_t blockId = num;
        for (int x = 0; x < kx; x++) {
            for (int y = 0; y < ky; y++) {
                if constexpr (maskType == MaskType::NO_MASK) {
                    getOffset(globalVecAddr->VecBlkInfo[blockId], s1Id, s2Id, blockId, y, x);
                    blockId++;
                } else {
                    if (s1Id + y >= s2Id + x) {
                        getOffset(globalVecAddr->VecBlkInfo[blockId], s1Id, s2Id, blockId, y, x);
                        blockId++;
                    }
                }
            }
        }
        globalVecAddr->blockLength += cnt;
    }

    __aicore__ int32_t addr_mapping(struct VecAddrInfo* vecAddrInfo)
    {
        globalVecAddr = vecAddrInfo;
        globalVecAddr->blockLength = 0;
        globalVecAddr->firstQueryPair = 0;
        if (usePartition) {
            UniformKvPartition::Rectangle task;
            if (partition.Next(task)) {
                batchIdx = task.batch;
                headNumIdx = task.head;
                num = 0;
                const int32_t rowsPerEntry = task.qCount == 4 ? 2 : task.qCount;
                for (int32_t row = 0; row < task.qCount; row += rowsPerEntry) {
                    const int32_t columns = task.Columns(row, rowsPerEntry);
                    if (columns > 0) {
                        const bool rectangular = task.IsRectangular(row, rowsPerEntry, columns);
                        const uint32_t tiles = rowsPerEntry * columns - !rectangular;
                        record(task.qTile + row, task.kTile, columns, rowsPerEntry, tiles, rectangular, 0, 0);
                        num += tiles;
                        if (row == 0 && task.qCount == 4) {
                            globalVecAddr->firstQueryPair = globalVecAddr->blockLength;
                        }
                    }
                }
            }
            return 0;
        }

        int having = 0;

        while (1) {
            if (ownerCount > 1 && batchIdx < batchNum &&
                headOwners.Get(batchIdx, headNumIdx / ownerGroupSize, headNum / ownerGroupSize, ownerCount) !=
                    ownerIndex) {
                // Advance directly to the next owned head group through the normal prefix traversal.
                headNumIdx += ownerGroupSize - 1 - headNumIdx % ownerGroupSize;
                s1Idx = s1BlockNum;
            }
            if (s1Idx < s1BlockNum && s2Idx < s2BlockNum) {
                // Leave room for both query tiles to see their entire K sequence.
                if (keepFullK && num != 0 && num + 2 * s2BlockNum > VEC_BLOCK_LIMIT) {
                    num = 0;
                    ++coreSegmentBlockNum;
                    break;
                }
                for (int lensIdx = useTallTiles ? 0 : 1; lensIdx < 3; lensIdx++) {
                    int lens = lengths[lensIdx];
                    if ((num + lens) <= VEC_BLOCK_LIMIT && (s1Idx + lens - 1) < s1BlockNum) {
                        if (s2Idx != 0 && lens > s1MaxLength - s1Idx) {
                            continue;
                        }

                        if (s2Idx == 0) {
                            s1MaxLength = s1Idx + lens;
                        }

                        if (lens == ROW_4) {
                            int32_t visibleEnd = s2BlockNum;
                            if constexpr (maskType == MaskType::MASK_CAUSAL) {
                                visibleEnd = visibleEnd < s1Idx + ROW_4 ? visibleEnd : s1Idx + ROW_4;
                            }
                            const int32_t available = (VEC_BLOCK_LIMIT - num) / ROW_4;
                            const int32_t remaining = visibleEnd - s2Idx;
                            const int32_t columns = remaining < available ? remaining : available;
                            for (int32_t row = s1Idx; row < s1Idx + ROW_4; row += ROW_2) {
                                int32_t pairColumns = columns;
                                bool rectangular = true;
                                if constexpr (maskType == MaskType::MASK_CAUSAL) {
                                    const int32_t visible = row + ROW_2 - s2Idx;
                                    pairColumns = visible < pairColumns ? visible : pairColumns;
                                    rectangular = pairColumns < visible;
                                }
                                if (pairColumns > 0) {
                                    const int32_t tiles = ROW_2 * pairColumns - !rectangular;
                                    record(row, s2Idx, pairColumns, ROW_2, tiles, rectangular, lastBatchQSum,
                                           lastBatchKSum);
                                    num += tiles;
                                }
                            }
                            s2Idx += columns;
                            if (s2Idx == visibleEnd) {
                                s2Idx = 0;
                                s1Idx += ROW_4;
                            }
                        } else {
                            blockAdd(lens);
                        }

                        break;
                    }
                }

                if (s1MaxLength - s1Idx + num >= VEC_BLOCK_LIMIT) {
                    num = 0;
                    coreSegmentBlockNum++;
                    if (coreSegmentBlockNum == roundId * coreNum) {
                        break;
                    }
                }

                if (s1Idx >= s1BlockNum && batchIdx >= batchNum - 1 && headNumIdx >= headNum - 1) {
                    return having;
                }
            } else {
                s1Idx = 0;
                s2Idx = 0;
                if (headNumIdx == headNum - 1 || s1 == 0 || s2 == 0) {
                    headNumIdx = 0;

                    if (batchIdx < batchNum) {
                        lastBatchQSum = getTotalLenQ(batchIdx);
                        lastBatchKSum = getTotalLenK(batchIdx);
                        batchIdx += 1;
                        if (batchIdx < batchNum) {
                            s1 = getSeqLenQ(batchIdx);
                            s2 = getSeqLenK(batchIdx);
                        } else {
                            s1 = 0;
                            s2 = 0;
                        }
                        s2TailLength = s2 % BASE_BLOCK_LENGTH;
                        s1TailLength = s1 % BASE_BLOCK_LENGTH;

                        s1BlockNum = (s1 + BASE_BLOCK_LENGTH - 1) / BASE_BLOCK_LENGTH;
                        s2BlockNum = (s2 + BASE_BLOCK_LENGTH - 1) / BASE_BLOCK_LENGTH;
                    } else {
                        break;
                    }
                } else {
                    headNumIdx++;
                }
            }

            if (num > VEC_BLOCK_LIMIT - VEC_COL_LIMIT) {
                num = 0;
                coreSegmentBlockNum++;
                if (coreSegmentBlockNum == roundId * coreNum) {
                    break;
                }
            }
        }
        roundId++;
        return having;
    }

    __aicore__ void init(int32_t batchSize, int32_t heads, int32_t gin, int32_t headDims, uint32_t core_index,
                         uint32_t seq_q_len, uint32_t seq_k_len, __gm__ uint8_t* actual_seq_qlen,
                         __gm__ uint8_t* actual_seq_kvlen, uint32_t cubeNum, bool deterministic = false,
                         bool splitGroupedHeads = false, bool balanceFull = false, bool unsplitDq = false,
                         bool useTallTilesIn = false, bool exclusiveColumns = false, bool partitionColumns = false,
                         __gm__ const uint64_t* causalCuts = nullptr)
    {
        batchNum = batchSize;
        // One cube owns all query heads mapped to a packed batch's KV head.
        // Preserve the tile packing within that owner's stream of work.
        ownerGroupSize = splitGroupedHeads ? 1 : gin;
        ownerCount = deterministic ? cubeNum : 1;
        keepFullK = unsplitDq;
        useTallTiles = useTallTilesIn;
        ownerIndex = deterministic ? core_index : 0;
        if constexpr (inputLayout == InputLayout::TND) {
            if (deterministic && !balanceFull && !exclusiveColumns) {
                headOwners.Init(batchSize, heads / ownerGroupSize, cubeNum, maskType == MaskType::MASK_CAUSAL,
                                reinterpret_cast<__gm__ const int32_t*>(actual_seq_qlen),
                                reinterpret_cast<__gm__ const int32_t*>(actual_seq_kvlen));
            }
        }
        coreNum = deterministic ? 1 : cubeNum;
        headNum = heads;
        headDim = headDims;
        cu_seq_qlen_addr = actual_seq_qlen;
        cu_seq_kvlen_addr = actual_seq_kvlen;
        g = gin;
        qSeqlenFixed = seq_q_len;
        kSeqlenFixed = seq_k_len;
        // AIV cores are paired with AIC; map to cube core id.
        cubeIdx = deterministic ? 0 : core_index;
        batchIdx = 0;
        headNumIdx = 0;
        s1Idx = 0;
        s2Idx = 0;
        s1MaxLength = 0;
        num = 0;
        coreSegmentBlockNum = 0;
        roundId = 1;

        if constexpr (inputLayout == InputLayout::TND) {
            s1 = getSeqLenQ(batchIdx);
            s2 = getSeqLenK(batchIdx);
        } else {
            s1 = qSeqlenFixed;
            s2 = kSeqlenFixed;
        }

        s1BlockNum = (s1 + 127) / 128;
        s2BlockNum = (s2 + 127) / 128;
        s2TailLength = s2 % 128;
        s1TailLength = s1 % 128;
        lastBatchQSum = 0;
        lastBatchKSum = 0;
        usePartition = balanceFull || exclusiveColumns;
        if (usePartition) {
            partition.Init(batchNum, headNum, s1BlockNum, s2BlockNum, core_index, cubeNum,
                           maskType == MaskType::MASK_CAUSAL,
                           (headDims == 256 && maskType == MaskType::NO_MASK) ||
                               (headDims == 128 && s1BlockNum >= 16 &&
                                (maskType == MaskType::MASK_CAUSAL ? gin > 1 : (gin > 1 || s1BlockNum >= 32))),
                           exclusiveColumns, partitionColumns, causalCuts);
        }
    }

  private:
    bool usePartition = false;
    UniformKvPartition partition;
    int32_t batchIdx = 0;
    int32_t headNumIdx = 0;
    int32_t s1Idx = 0;
    int32_t s2Idx = 0;
    int32_t s1MaxLength = 0;
    int32_t s1 = 0;
    int32_t s2 = 0;
    int32_t num = 0;
    int32_t coreSegmentBlockNum = 0;
    int32_t batchNum = 0;
    int32_t coreNum = 0;
    int32_t headNum = 0;
    int32_t headDim = 0;
    int32_t qSeqlenFixed = 0;
    int32_t kSeqlenFixed = 0;

    constexpr static int32_t VEC_BLOCK_LIMIT = 16;
    constexpr static int32_t VEC_COL_LIMIT = 4;
    constexpr static int32_t BASE_BLOCK_LENGTH = 128;
    constexpr static int32_t ROW_2 = 2;
    constexpr static int32_t ROW_4 = 4;

    __gm__ uint8_t* cu_seq_qlen_addr;
    __gm__ uint8_t* cu_seq_kvlen_addr;

    int32_t cubeIdx;
    int32_t ownerCount = 1;
    int32_t ownerIndex = 0;
    int32_t ownerGroupSize = 1;
    bool keepFullK = false;
    PackedHeadOwner headOwners;
    bool useTallTiles = false;
    const int32_t lengths[3] = {4, 2, 1};
};
#endif
