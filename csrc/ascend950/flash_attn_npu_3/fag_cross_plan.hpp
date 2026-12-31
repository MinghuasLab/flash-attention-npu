// Copyright (c) 2026, Minghua Shen.
#pragma once

#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <array>
#include <optional>

// Host-only metadata for a validated, fully packed split-Q cross-attention
// upload. No input, gradient, scratch pointer or launch arguments are cached.
namespace fag_cross {
// Before reading packed offsets, use a lower bound on the number of KV tiles.
// The tiler checks the exact per-segment count against usedCoreNum.
inline bool FitsCoreBudget(int64_t batch, int64_t heads, int64_t kv, bool packed)
{
    if (batch <= 0 || heads <= 0 || kv <= 0) {
        return false;
    }
    const int64_t cores = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    const int64_t tiles = 1 + (kv - 1) / FAGTiling950::DEFAULT_KV_TILE;
    const int64_t budget = cores / 2 / heads;
    return packed ? std::max(batch, tiles) <= budget : tiles <= budget / batch;
}

struct Key {
    std::array<uint64_t, 11> shape;
    std::array<int32_t, 4> ends;
    float scale;
    bool bf16;

    bool operator==(const Key& other) const
    {
        return shape == other.shape && ends == other.ends && scale == other.scale && bf16 == other.bf16;
    }
};

inline std::optional<Key> MakeKey(const FAGTiling950::FAGInfo& i, const int32_t* cq, const int32_t* ck,
                                  const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& out,
                                  const at::Tensor& dout, const at::Tensor& lse)
{
    if (!cq || !ck || i.batch == 0 || i.batch > 2 || i.layout != FAGTiling950::Layout::TND ||
        i.maskType != FAGTiling950::MaskType::NO_MASK || i.hasUsedLengths || i.deterministic || i.softcapValue != 0 ||
        i.qkHeadDim != i.vHeadDim || (i.qkHeadDim != 128 && i.qkHeadDim != 256 && i.qkHeadDim != 512) ||
        i.qSeqlen < 1024 || i.qSeqlen < 2 * i.kvSeqlen || cq[0] != 0 || ck[0] != 0 || cq[i.batch] != q.size(0) ||
        ck[i.batch] != k.size(0) || q.sizes() != out.sizes() || q.sizes() != dout.sizes() || k.sizes() != v.sizes() ||
        lse.dim() != 2 || lse.size(0) != q.size(1) || lse.size(1) != q.size(0) || lse.scalar_type() != at::kFloat ||
        lse.device() != q.device() || !lse.is_contiguous() ||
        (q.scalar_type() != at::kHalf && q.scalar_type() != at::kBFloat16)) {
        return std::nullopt;
    }
    // Require even size-one axes to have the exact recorded packed strides.
    for (auto* t : {&q, &k, &v, &out, &dout}) {
        if (t->dim() != 3 || t->stride(2) != 1 || t->stride(1) != t->size(2) ||
            t->stride(0) != t->size(1) * t->size(2) || t->scalar_type() != q.scalar_type() ||
            t->device() != q.device()) {
            return std::nullopt;
        }
    }
    for (uint64_t b = 0; b < i.batch; ++b) {
        if (cq[b + 1] <= cq[b] || ck[b + 1] <= ck[b]) {
            return std::nullopt;
        }
    }
    return Key{{i.batch, i.qSeqlen, i.kvSeqlen, i.totalQ, i.totalKv, i.qHeadNum, i.kvHeadNum, i.qkHeadDim, i.aicNum,
                i.aivNum, i.ubSize},
               {cq[1], ck[1], cq[i.batch], ck[i.batch]},
               i.scaleValue,
               q.scalar_type() == at::kBFloat16};
}

struct Plan {
    std::optional<Key> key;
    int64_t floats = 0;
    uint32_t cores = 0;
    bool partial = false;

    static Plan ForUpload(const std::optional<Key>& key, const FAGTiling950::FAGTilingData& t)
    {
        if (!key || !t.splitQColumns || t.columnPlanKind || t.shortQ || t.shortBiDir || !t.usedCoreNum ||
            t.usedCoreNum > t.aicNum || !t.workspaceSize || t.workspaceSize > INT64_MAX ||
            t.workspaceSize % sizeof(float) != 0) {
            return {};
        }
        return {key, static_cast<int64_t>(t.workspaceSize / sizeof(float)), t.usedCoreNum, t.d512Partial != 0};
    }

    // The caller checked stream identity, capture state and fresh gradient ownership.
    void Launch(aclrtStream stream, const at::Tensor& metadata, int64_t prefixStride, const at::Tensor& dout,
                const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& out,
                const at::Tensor& lse, const at::Tensor& dq, const at::Tensor& dk, const at::Tensor& dv) const
    {
        auto workspace = at::empty({floats}, q.options().dtype(at::kFloat));
        auto* cq = metadata.data_ptr<uint8_t>() + metadata.nbytes() - 2 * prefixStride;
        const bool bf16 = key->bf16;
        auto args = fag_d512::MakeD512PartialArgs(stream, cores, dout, q, k, v, out, nullptr, lse, cq,
                                                  cq + prefixStride, nullptr, nullptr, dq, dk, dv, workspace, metadata,
                                                  bf16, static_cast<uint32_t>(FAGTiling950::Layout::TND), false, false);
        at::Tensor empty;
        const std::optional<at::Tensor> none;
        fa_profile::TensorInfo profile{FA_DFX_IN(dout, q, k, v, out, empty, lse, empty, empty, none, none),
                                       FA_DFX_OUT(dq, dk, dv)};
        fa_profile::RunAiCore("ascendc_fag_tnd", stream, cores, std::move(profile),
                              [args, workspace, metadata, bf16, d512 = partial] {
                                  if (d512) {
                                      launch_fag_d512_partial(args);
                                  } else {
                                      fag_bwd::launch_fag_backward_950(args, 0U, false, false, false, bf16);
                                  }
                              });
    }
};

// Both APIs allocate new gradients via mha_bwd. Only V3 takes extra
// arguments (AICPU reuse and softmax-d output) before its upload slot.
template <class Upload, class Backward, class... Extra>
auto Bind(Backward backward, Extra... extra)
{
    return [=](const at::Tensor& dout, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
               const at::Tensor& out, const at::Tensor& lse, const at::Tensor& cq, const at::Tensor& ck, int64_t maxQ,
               int64_t maxK, std::optional<double> scale,
               Upload& upload) -> std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> {
        if (q.device().type() != at::kPrivateUse1 || q.dim() != 3 || k.dim() != 3 || v.dim() != 3 ||
            q.size(-1) != k.size(-1) || q.size(-1) != v.size(-1) || dout.dim() != 3 || out.dim() != 3 ||
            !q.is_contiguous() || !k.is_contiguous() || !v.is_contiguous() || dout.stride(-1) != 1 ||
            out.stride(-1) != 1 || !lse.is_contiguous()) {
            return std::nullopt;
        }
        auto g = backward(dout, q, k, v, out, lse, {}, {}, {}, cq, ck, {}, {}, maxQ, maxK, scale, false, -1, -1, 0.,
                          false, 0, 0, extra..., &upload);
        return std::tuple{std::move(g[0]), std::move(g[1]), std::move(g[2])};
    };
}
} // namespace fag_cross
