// Copyright (c) 2026, Minghua Shen.

#ifndef DROP_MASK_COMPACT_HOST_HPP
#define DROP_MASK_COMPACT_HOST_HPP

#include <torch/extension.h>

#include <cstring>
#include <limits>
#include <vector>

#include "drop_mask_compact.h"

struct CompactDropMaskLayout {
    std::vector<DropMaskBatchMeta> meta;
    uint64_t totalBytes = 0;
    // Logical (uncompressed) number of mask bits/entries, used to advance the
    // Philox generator exactly like the dense path advances by maxQ*maxK.
    uint64_t totalElements = 0;
};

inline CompactDropMaskLayout BuildCompactDropMaskLayout(const int32_t* cu_q, const int32_t* cu_k, int64_t batch,
                                                        int64_t nheads)
{
    CompactDropMaskLayout layout;
    layout.meta.resize(static_cast<size_t>(batch));
    for (int64_t b = 0; b < batch; ++b) {
        const int64_t q_len = static_cast<int64_t>(cu_q[b + 1]) - static_cast<int64_t>(cu_q[b]);
        const int64_t k_len = static_cast<int64_t>(cu_k[b + 1]) - static_cast<int64_t>(cu_k[b]);
        TORCH_CHECK(q_len >= 0 && k_len >= 0, "dropout compact mask: negative sequence length at batch ", b);
        TORCH_CHECK(q_len <= std::numeric_limits<uint32_t>::max(),
                    "dropout compact mask: query sequence length too large at batch ", b);
        const uint64_t row_bytes = (static_cast<uint64_t>(k_len) + 7U) / 8U;
        TORCH_CHECK(row_bytes <= std::numeric_limits<uint32_t>::max(),
                    "dropout compact mask: sequence length too large at batch ", b);
        layout.meta[b].baseBytes = layout.totalBytes;
        layout.meta[b].rowBytes = static_cast<uint32_t>(row_bytes);
        layout.meta[b].qSeqlen = static_cast<uint32_t>(q_len);
        layout.totalBytes += static_cast<uint64_t>(nheads) * static_cast<uint64_t>(q_len) * row_bytes;
        layout.totalElements +=
            static_cast<uint64_t>(nheads) * static_cast<uint64_t>(q_len) * static_cast<uint64_t>(k_len);
    }
    return layout;
}

inline at::Tensor CompactDropMaskMetaCpu(const CompactDropMaskLayout& layout)
{
    const int64_t bytes = static_cast<int64_t>(layout.meta.size() * sizeof(DropMaskBatchMeta));
    auto cpu = at::empty({bytes}, at::device(c10::kCPU).dtype(at::kByte));
    if (bytes > 0) {
        std::memcpy(cpu.data_ptr<uint8_t>(), layout.meta.data(), static_cast<size_t>(bytes));
    }
    return cpu;
}

inline at::Tensor UploadCompactDropMaskMeta(const CompactDropMaskLayout& layout, const at::Tensor& like)
{
    return CompactDropMaskMetaCpu(layout).to(like.device());
}

#endif
