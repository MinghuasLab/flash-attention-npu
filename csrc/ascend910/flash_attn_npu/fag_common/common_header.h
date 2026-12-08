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
 */

#ifndef INCLUDE_COMMON_HEADER_H
#define INCLUDE_COMMON_HEADER_H

#include <limits>
#include <type_traits>
#include <cstdint>
// Host TUs get GM_ADDR/__aicore__ vocabulary from this extension's host_compat.hpp
// (force-included by the build); only the ASC frontend needs kernel_operator.h.
#if defined(__CCE__)
#include "kernel_operator.h"
#endif

#define SET_FLAG(trigger, waiter, e) AscendC::SetFlag<AscendC::HardEvent::trigger##_##waiter>((e))
#define WAIT_FLAG(trigger, waiter, e) AscendC::WaitFlag<AscendC::HardEvent::trigger##_##waiter>((e))

const int32_t TILING_PARA_NUM = 36;
const int32_t TILING_CORE_NUM = 3;
const int32_t TILING_SCALE_VALUE = 4;
const int32_t TILING_B = 5;
const int32_t TILING_T1 = 6;
const int32_t TILING_T2 = 7;
const int32_t TILING_N1 = 8;
const int32_t TILING_N2 = 8;
const int32_t TILING_G = 9;
const int32_t TILING_D = 10;
const int32_t TILING_Q_SIZE = 11;
const int32_t TILING_KV_SIZE = 12;

const int32_t TILING_DQ_WORKSPACE_OFFSET = 13;
const int32_t TILING_DK_WORKSPACE_OFFSET = 14;
const int32_t TILING_DV_WORKSPACE_OFFSET = 15;
const int32_t TILING_SFMG_WORKSPACE_OFFSET = 16;
const int32_t TILING_MM1_WORKSPACE_OFFSET = 17;
const int32_t TILING_MM2_WORKSPACE_OFFSET = 18;
const int32_t TILING_P_WORKSPACE_OFFSET = 0;
const int32_t TILING_DS_WORKSPACE_OFFSET = 1;

const int32_t CONST_2 = 2;
const int32_t CONST_8 = 8;
const int32_t CONST_UINT64_SIZE = 8;
const int32_t TILING_SOFTMAX_SIZE = sizeof(SoftMaxTiling);
const int32_t TILING_SOFTMAX_TILING_DATA = 19;
const int32_t TILING_SOFTMAX_GRAD_TILING_DATA = 19 + TILING_SOFTMAX_SIZE / CONST_UINT64_SIZE;

/////////////////////////////////////////////////////
// common struct
/////////////////////////////////////////////////////
constexpr int32_t BASE_BLOCK_LENGTH = 128;

struct AddrInfo {
    uint64_t left;
    uint64_t right;
    uint64_t out;
    int32_t kx = 0;
    int32_t ky = 0;
    int32_t lineStride = 0;
    bool lowerLeft;
    bool upperRight;
    // Absolute S1/S2 block indices for causal in-rectangle skips (Cube3 ROW_4 packing).
    int32_t S1Idx = 0;
    int32_t S2Idx = 0;
    int32_t firstKTile = 0;
    // 1 = MASK_CAUSAL (enable S1Idx/S2Idx skips in Cube3); 0 = NO_MASK.
    int32_t isCausal = 0;
};

struct CubeAddrInfo {
    int32_t taskId;
    int32_t blockLength;
    AddrInfo addrInfo[16];
};

struct VecBlockInfo {
    int32_t SeqQIdx;
    int32_t SeqKIdx;
    int32_t batchIdx;
    int32_t nheadsIdx;
    int32_t nheadsKIdx;
    int32_t gIdx = 0;
    int32_t offset;
    int32_t lengthx = 0;
    int32_t lengthy = 0;
    int8_t mask = 0;
};

struct VecAddrInfo {
    int32_t taskId;
    int32_t blockLength = 0;
    int32_t firstQueryPair = 0;
    VecBlockInfo VecBlkInfo[16];
};

constexpr uint32_t CUBE2VEC = 7;
constexpr uint32_t VEC2CUBE = 8;
constexpr uint32_t CUBE2POST = 9;
constexpr uint32_t VECTOR_QUERY_PAIR_READY = 11;

template <typename T>
constexpr T T_MAX = std::numeric_limits<T>::max();

template <typename T>
__aicore__ inline T Min(const T lhs, const T rhs)
{
    return lhs < rhs ? lhs : rhs;
}

#if defined(__CCE__)
// The two vector cores leave their BF16/FP16 rows in the corresponding
// halves of the FP32 score tile. Convert both halves to one L1 fractal.
template <typename T>
__aicore__ inline void LoadVectorScoreTile(AscendC::LocalTensor<T> dst, AscendC::GlobalTensor<T> src, uint32_t rows,
                                           uint32_t columns, uint32_t alignedRows)
{
    constexpr uint32_t rowStride = 128;
    constexpr uint32_t fractalWidth = 16;
    const uint32_t upperRows = (rows + 1) / 2;
    const uint32_t lowerRows = rows - upperRows;
    AscendC::Nd2NzParams params{1,
                                static_cast<uint16_t>(upperRows),
                                static_cast<uint16_t>(columns),
                                0,
                                rowStride,
                                static_cast<uint16_t>(alignedRows),
                                1,
                                0};
    if (rows == rowStride) {
        params.ndNum = 2;
        params.srcNdMatrixStride = 2 * upperRows * rowStride;
        params.dstNzMatrixStride = upperRows * fractalWidth;
        AscendC::DataCopy(dst, src, params);
        return;
    }
    AscendC::DataCopy(dst, src, params);
    if (lowerRows > 0) {
        params.nValue = lowerRows;
        AscendC::DataCopy(dst[upperRows * fractalWidth], src[2 * upperRows * rowStride], params);
    }
}
#endif

enum class MaskType : uint32_t {
    NO_MASK = 0,
    MASK_CAUSAL = 1
};

enum class InputLayout : uint32_t {
    BSND = 0,
    TND = 1
};

#endif // COMMON_HEADER_H
