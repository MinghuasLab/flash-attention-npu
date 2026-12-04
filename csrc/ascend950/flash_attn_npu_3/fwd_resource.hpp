/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 */
#ifndef FA950_FWD_RESOURCE_HPP
#define FA950_FWD_RESOURCE_HPP
#include "catlass/arch/resource.hpp"

namespace Catlass::Arch {
// Stateless buffer view at hardware pool base 0: avoids allocating the ~1.3 KB
// TPipe stack object, TBuf::InitBuffer stack descriptor writes, bufferHandle
// stack-pointer escape, and TPipe::Destroy()'s cold-stack loop + BAR.ALL.
template <AscendC::TPosition Position, uint32_t PoolBytes>
struct StatelessTensorBuffer950 {
    static constexpr AscendC::TPosition Pos = Position;

    template <class Element = half>
    __aicore__ inline AscendC::LocalTensor<Element> GetBufferByByte(const uint32_t offset) const
    {
        AscendC::TBuffAddr addr{};
        addr.dataLen = PoolBytes - offset;
        addr.bufferAddr = offset;
        addr.bufferHandle = nullptr;
        addr.logicPos = static_cast<uint8_t>(Position);
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
        addr.absAddr = AscendC::GetBaseAddrCpu(static_cast<int8_t>(Position)) + offset;
#endif
        AscendC::LocalTensor<Element> tensor;
        tensor.SetAddr(addr);
        return tensor;
    }
};

struct ForwardResource950 {
    StatelessTensorBuffer950<AscendC::TPosition::A1, Ascend950::L1_SIZE> l1Buf;
    StatelessTensorBuffer950<AscendC::TPosition::A2, Ascend950::L0A_SIZE> l0ABuf;
    StatelessTensorBuffer950<AscendC::TPosition::B2, Ascend950::L0B_SIZE> l0BBuf;
    StatelessTensorBuffer950<AscendC::TPosition::CO1, Ascend950::L0C_SIZE> l0CBuf;
    StatelessTensorBuffer950<AscendC::TPosition::VECCALC, Ascend950::UB_SIZE> ubBuf;

    __aicore__ inline ForwardResource950()
    {
        AscendC::InitSocState();
    }
};
} // namespace Catlass::Arch
#endif
