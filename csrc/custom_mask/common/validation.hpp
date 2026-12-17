// Copyright (c) 2026, Minghua Shen.
#pragma once

#include <ATen/ATen.h>

namespace fa3_mask {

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

inline void ValidateTreeCall(const Call& call)
{
    TORCH_CHECK(call.layout == 0,
                "attn_mask/attn_mask_packed_keep is only supported with the TND (varlen packed) "
                "layout; got layout code ",
                call.layout);
    TORCH_CHECK(call.varlenQ, "attn_mask/attn_mask_packed_keep requires cu_seqlens_q (TND) layout");
    // Varlen supplies its own cumulative KV offsets, even when it uses metadata.
    TORCH_CHECK(call.paged || call.varlenKv || !call.explicitMetadata,
                "custom mask does not support scheduler_metadata with a non-paged KV cache");
    TORCH_CHECK(!call.append, "attn_mask/attn_mask_packed_keep does not support append-KV (k_new/v_new)");
    TORCH_CHECK(!call.causal && call.left < 0 && call.right < 0,
                "attn_mask/attn_mask_packed_keep is the final effective mask and cannot be combined with causal "
                "or window_size");
}

inline void ValidatePagedCacheLayout(const at::Tensor& k, const at::Tensor& v, bool appendKV = false)
{
    TORCH_CHECK(k.size(0) == v.size(0) && k.size(1) == v.size(1) && k.size(2) == v.size(2),
                "paged key/value caches must have matching page, page-size, and head dimensions");
    const auto isBBND = [](const at::Tensor& t) {
        return t.stride(1) == t.size(2) * t.size(3) && t.stride(2) == t.size(3) && t.stride(3) == 1;
    };
    const auto isBNBD = [](const at::Tensor& t) {
        return t.stride(1) == t.size(3) && t.stride(2) == t.size(1) * t.size(3) && t.stride(3) == 1;
    };
    TORCH_CHECK((isBBND(k) && isBBND(v)) || (isBNBD(k) && isBNBD(v)),
                "paged key/value caches must use the same BBND or BNBD inner layout; "
                "only dimension 0 may otherwise be non-contiguous");
    TORCH_CHECK(!(appendKV && isBNBD(k) && !isBBND(k)), "paged BNBD cache does not support append-KV updates yet");
    TORCH_CHECK(k.size(0) <= 1 || k.stride(0) >= k.size(1) * k.size(2) * k.size(3),
                "paged key cache first-axis stride must not overlap physical pages");
    TORCH_CHECK(v.size(0) <= 1 || v.stride(0) >= v.size(1) * v.size(2) * v.size(3),
                "paged value cache first-axis stride must not overlap physical pages");
}

inline void ValidateMetadata(const at::Tensor& schedMd)
{
    TORCH_CHECK(schedMd.dtype() == at::kByte, "scheduler_metadata must be a byte tensor");
    TORCH_CHECK(schedMd.is_contiguous(), "scheduler_metadata must be contiguous");
    TORCH_CHECK(schedMd.device().type() == at::kPrivateUse1, "scheduler_metadata must be an NPU tensor");
}

} // namespace fa3_mask
