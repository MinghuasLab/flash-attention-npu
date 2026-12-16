// Copyright (c) 2026, Minghua Shen.
#pragma once

#include <torch/extension.h>
#include <optional>
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "../fa3_custom_mask.h"
#include "tree_launch.hpp"

namespace fa3_mask {

// Keep the original coverage separate from the padded DMA row stride. The
// launch callback owns this object, including any temporary padded storage.
struct PreparedMask {
    at::Tensor blocked;
    at::Tensor packed;
    TreeArgs args{};
    int64_t blockedWidth = 0;
    int64_t packedBits = 0;
    WidthCheck widthCheck;

    void CheckHostWidth(int64_t maxKv) const
    {
        TORCH_CHECK(blockedWidth == 0 || blockedWidth >= maxKv, "attn_mask width (", blockedWidth,
                    ") must cover the maximum KV sequence length (", maxKv, ")");
        TORCH_CHECK(packedBits == 0 || packedBits >= maxKv, "attn_mask_packed_keep width (", packedBits,
                    " bits) must cover the maximum KV sequence length (", maxKv, ")");
    }

    void CheckWidth(int64_t capacity, const at::Tensor& lengths, const at::Tensor& cuLengths)
    {
        widthCheck = CheckMetadataWidth(blockedWidth, packedBits, capacity, lengths, cuLengths);
    }
};

struct Call {
    int64_t layout;
    bool varlenQ;
    bool paged;
    bool varlenKv;
    bool explicitMetadata;
    bool append;
    bool causal;
    int64_t left;
    int64_t right;
};

struct RowFormat {
    int64_t blockedAlignment;
    const char* blockedDeviceError;
    const char* packedDeviceError;
};

inline at::Tensor PadRows(const at::Tensor& tensor, int64_t alignment, int64_t fill)
{
    const int64_t right = (alignment - tensor.size(1) % alignment) % alignment;
    at::Tensor result = right == 0 ? tensor : at::constant_pad_nd(tensor, {0, right}, fill);
    c10_npu::NPUCachingAllocator::recordStream(result.storage().data_ptr(), c10_npu::getCurrentNPUStream());
    return result;
}

inline PreparedMask PrepareRows(const at::Tensor& q, const std::optional<at::Tensor>& blocked,
                                const std::optional<at::Tensor>& packed, RowFormat format)
{
    PreparedMask result;
    if (blocked.has_value()) {
        const auto& mask = blocked.value();
        TORCH_CHECK(mask.dim() == 2, "attn_mask must be 2-dimensional [total_q, max_seqlen_k]; got ",
                    mask.dim(), " dimensions");
        TORCH_CHECK(mask.dtype() == torch::kInt8, "attn_mask must have dtype torch.int8; got ", mask.dtype());
        TORCH_CHECK(mask.is_contiguous(), "attn_mask must be contiguous");
        TORCH_CHECK(mask.device().type() == at::kPrivateUse1, format.blockedDeviceError);
        TORCH_CHECK(mask.device() == q.device(), "attn_mask must be on the same NPU device as q");
        TORCH_CHECK(mask.size(0) == q.size(0), "attn_mask must have total_q = ", q.size(0),
                    " rows to cover the packed query; got ", mask.size(0));
        TORCH_CHECK(mask.size(1) > 0, "attn_mask must have a positive max_seqlen_k width");
        result.blockedWidth = mask.size(1);
        result.blocked = PadRows(mask, format.blockedAlignment, 1);
        result.args.maskStride = static_cast<uint64_t>(result.blocked.size(1)) * sizeof(uint8_t);
        result.args.mask = static_cast<uint8_t*>(result.blocked.data_ptr());
    }
    if (packed.has_value()) {
        const auto& mask = packed.value();
        TORCH_CHECK(mask.dim() == 2,
                    "attn_mask_packed_keep must be 2-dimensional [total_q, ceil(max_seqlen_k/8)]; got ",
                    mask.dim(), " dimensions");
        TORCH_CHECK(mask.dtype() == torch::kUInt8, "attn_mask_packed_keep must have dtype torch.uint8; got ",
                    mask.dtype());
        TORCH_CHECK(mask.is_contiguous(), "attn_mask_packed_keep must be contiguous");
        TORCH_CHECK(mask.device().type() == at::kPrivateUse1, format.packedDeviceError);
        TORCH_CHECK(mask.device() == q.device(), "attn_mask_packed_keep must be on the same NPU device as q");
        TORCH_CHECK(mask.size(0) == q.size(0), "attn_mask_packed_keep must have total_q = ", q.size(0),
                    " rows to cover the packed query; got ", mask.size(0));
        TORCH_CHECK(mask.size(1) > 0, "attn_mask_packed_keep must have a positive packed byte width");
        result.packedBits = mask.size(1) * 8;
        result.packed = PadRows(mask, 32, 0);
        result.args.packedStride = static_cast<uint64_t>(result.packed.size(1)) * sizeof(uint8_t);
        result.args.packed = static_cast<uint8_t*>(result.packed.data_ptr());
    }
    return result;
}

} // namespace fa3_mask
