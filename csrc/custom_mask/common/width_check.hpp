// Copyright (c) 2026, Minghua Shen.
#pragma once

#include <ATen/ATen.h>
#include <algorithm>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUGraphsUtils.h"

namespace fa3_mask {

void LaunchWidthCheck(aclrtStream stream, uint8_t* lengths, int64_t count, int64_t width, bool cumulative,
                      uint8_t* output, int64_t outputBytes, uint8_t* lse, int64_t lseBytes);

// Keep the length tensor alive until the forward callback has been submitted.
struct WidthCheck {
    at::Tensor lengths;
    int64_t width = 0;
    bool cumulative = false;
    uint8_t* output = nullptr;
    uint8_t* lse = nullptr;
    int64_t outputBytes = 0;
    int64_t lseBytes = 0;

    void Bind(const at::Tensor& out, const at::Tensor& softmaxLse)
    {
        if (lengths.defined()) {
            output = static_cast<uint8_t*>(out.data_ptr());
            outputBytes = out.nbytes();
            lse = static_cast<uint8_t*>(softmaxLse.data_ptr());
            lseBytes = softmaxLse.nbytes();
        }
    }

    void Launch(aclrtStream stream) const
    {
        if (lengths.defined()) {
            LaunchWidthCheck(stream, static_cast<uint8_t*>(lengths.data_ptr()), lengths.numel() - cumulative, width,
                             cumulative, output, outputBytes, lse, lseBytes);
        }
    }
};

// The scheduler does not know the user mask width. Page capacity can exceed
// the last live token, and padding the mask for DMA must not extend coverage.
inline WidthCheck CheckMetadataWidth(int64_t int8Width, int64_t packedBits, int64_t capacity, const at::Tensor& lengths,
                                     const at::Tensor& cuLengths)
{
    const auto width = int8Width && packedBits ? std::min(int8Width, packedBits) : std::max(int8Width, packedBits);
    if (capacity > 0 && width >= capacity) {
        return {};
    }
    // Inputs already live on the NPU. Use the exported query directly; the
    // inline wrapper references private torch_npu symbols in some releases.
    if (c10_npu::currentStreamCaptureStatusMayInitCtx() != c10_npu::CaptureStatus::None) {
        const auto& source = lengths.defined() ? lengths : cuLengths;
        TORCH_CHECK(source.defined() && source.device().type() == at::kPrivateUse1,
                    "custom mask replay requires KV lengths on NPU");
        return {source.contiguous(), width, !lengths.defined()};
    }
    // Only the ambiguous eager case needs the lengths. Never read back the mask.
    const auto used = lengths.defined() ? lengths : cuLengths.slice(0, 1) - cuLengths.slice(0, 0, -1);
    const auto cpu = used.to(at::kCPU).contiguous();
    const auto* values = cpu.data_ptr<int32_t>();
    for (int64_t i = 0; i < cpu.numel(); ++i) {
        TORCH_CHECK(width >= values[i], "custom mask width (", width, ") must cover KV length (", values[i],
                    ") at batch index ", i);
    }
    return {};
}

} // namespace fa3_mask
