// Copyright (c) 2026, Minghua Shen.
#pragma once

// Compiled once per FA3 backend in its vector kernel translation unit.
namespace fa3_mask {

CATLASS_GLOBAL void CheckWidth(GM_ADDR lengths, int64_t count, int64_t width, uint32_t cumulative,
                               GM_ADDR output, int64_t outputBytes, GM_ADDR lse, int64_t lseBytes)
{
#if defined(__DAV_C220_VEC__) || defined(__DAV_VEC__)
    // Replay may update lengths independently of the mask. The valid path
    // reads only lengths and never reads or rewrites the output tensors.
    const auto* seq = reinterpret_cast<__gm__ int32_t*>(lengths);
    bool invalid = false;
    for (int64_t i = 0; i < count; ++i) {
        const int64_t used = cumulative ? static_cast<int64_t>(seq[i + 1]) - seq[i] : seq[i];
        if (used > width) {
            invalid = true;
            break;
        }
    }
    if (!invalid) {
        return;
    }

    // 0x7fff is quiet NaN for FP16 and BF16. Two copies form a quiet
    // FP32 NaN for the LSE. Exact byte counts also cover a partial last tile.
#ifdef __DAV_C220_VEC__
    Catlass::Arch::Resource<Catlass::Arch::AtlasA2> resource;
#else
    Catlass::Arch::Resource<Catlass::Arch::Ascend950> resource;
#endif
    constexpr int64_t tileBytes = 8192;
    auto nanTile = resource.ubBuf.template GetBufferByByte<int16_t>(0);
    AscendC::Duplicate(nanTile, static_cast<int16_t>(0x7fff), static_cast<int32_t>(tileBytes / 2));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    const int64_t step = AscendC::GetBlockNum() * AscendC::GetSubBlockNum() * tileBytes;
    for (uint32_t t = 0; t < 2; ++t) {
        const int64_t bytes = t == 0 ? outputBytes : lseBytes;
        if (bytes == 0) {
            continue;
        }
        AscendC::GlobalTensor<int16_t> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(t == 0 ? output : lse));
        for (int64_t off = AscendC::GetBlockIdx() * tileBytes; off < bytes; off += step) {
            const uint32_t size = static_cast<uint32_t>(bytes - off < tileBytes ? bytes - off : tileBytes);
            AscendC::DataCopyPad(dst[off / 2], nanTile, AscendC::DataCopyExtParams(1U, size, 0U, 0U, 0U));
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

void LaunchWidthCheck(aclrtStream stream, uint8_t* lengths, int64_t count, int64_t width, bool cumulative,
                      uint8_t* output, int64_t outputBytes, uint8_t* lse, int64_t lseBytes)
{
    CheckWidth<<<4, nullptr, stream>>>(lengths, count, width, cumulative, output, outputBytes, lse, lseBytes);
}

} // namespace fa3_mask
