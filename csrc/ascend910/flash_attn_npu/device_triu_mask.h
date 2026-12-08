// Copyright (c) 2026, Minghua Shen.

#ifndef FLASH_ATTN_DEVICE_TRIU_MASK_H
#define FLASH_ATTN_DEVICE_TRIU_MASK_H

#include <unordered_map>

#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

// Initialize and synchronize only the device used by this caller.
// Per-thread device caches avoid touching other workers' devices.
inline at::Tensor MakeDeviceTriuMask(c10::DeviceIndex idx)
{
    static thread_local std::unordered_map<c10::DeviceIndex, at::Tensor> masks;
    auto found = masks.find(idx);
    if (found != masks.end()) {
        return found->second;
    }
    c10_npu::NPUGuard guard(idx);
    constexpr int64_t dim = 2048;
    at::Tensor mask =
        at::ones({dim, dim}, at::TensorOptions().dtype(at::kByte).device(at::Device(at::kPrivateUse1, idx)));
    mask.triu_(/*diagonal=*/1);
    c10_npu::getCurrentNPUStream().synchronize();
    return masks.emplace(idx, std::move(mask)).first->second;
}

inline at::Tensor MakeDeviceTriuMask()
{
    return MakeDeviceTriuMask(c10_npu::getCurrentNPUStream().device_index());
}

#endif
