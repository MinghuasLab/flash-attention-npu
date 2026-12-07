// Copyright (c) 2026, Minghua Shen.

#ifndef FLASH_ATTN_NPU_3_910_FWD_RESOURCE_HPP
#define FLASH_ATTN_NPU_3_910_FWD_RESOURCE_HPP

#include "catlass/arch/arch.hpp"
#include "kernel_operator.h"

namespace Catlass::Arch {

// Stateless buffer view at hardware pool base 0: avoids allocating the ~1.3 KB
// TPipe stack object, TBuf::InitBuffer stack descriptor writes, bufferHandle
// stack-pointer escape, and TPipe::Destroy()'s cold-stack loop + BAR.ALL.
template <AscendC::TPosition Position, uint32_t PoolBytes>
struct StatelessTensorBuffer910 {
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

template <class ArchTag = AtlasA2>
struct ForwardResource910 {
    StatelessTensorBuffer910<AscendC::TPosition::A1, ArchTag::L1_SIZE> l1Buf;
    StatelessTensorBuffer910<AscendC::TPosition::A2, ArchTag::L0A_SIZE> l0ABuf;
    StatelessTensorBuffer910<AscendC::TPosition::B2, ArchTag::L0B_SIZE> l0BBuf;
    StatelessTensorBuffer910<AscendC::TPosition::CO1, ArchTag::L0C_SIZE> l0CBuf;
    StatelessTensorBuffer910<AscendC::TPosition::VECCALC, ArchTag::UB_SIZE> ubBuf;

    __aicore__ inline ForwardResource910()
    {
        AscendC::InitSocState();
    }
};

} // namespace Catlass::Arch

#endif // FLASH_ATTN_NPU_3_910_FWD_RESOURCE_HPP
