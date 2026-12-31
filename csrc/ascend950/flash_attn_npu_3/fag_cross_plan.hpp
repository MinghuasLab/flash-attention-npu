// Copyright (c) 2026, Minghua Shen.
#pragma once

#include "fag_tiling_abi.h"
#include "tiling/platform/platform_ascendc.h"
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <optional>
#include <tuple>

namespace fag_cross {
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

inline bool Packed3(const at::Tensor& t, const at::Tensor& q)
{
    return t.dim() == 3 && t.stride(2) == 1 && t.stride(1) == t.size(2) && t.stride(0) == t.size(1) * t.size(2) &&
           t.scalar_type() == q.scalar_type() && t.device() == q.device();
}

inline bool ScaleEq(const at::Tensor& q, std::optional<double> scale, float expect)
{
    const double value = scale.value_or(1.0 / std::sqrt(static_cast<double>(q.size(-1))));
    return std::isfinite(value) && static_cast<float>(value) == expect;
}

inline bool LseTndOk(const at::Tensor& lse, const at::Tensor& q, bool checkDevice)
{
    return lse.dim() == 2 && lse.size(0) == q.size(1) && lse.size(1) == q.size(0) && lse.scalar_type() == at::kFloat &&
           (!checkDevice || lse.device() == q.device()) && lse.is_contiguous();
}

inline bool CaptureIdle(aclrtStream stream)
{
    aclmdlRICaptureStatus capture{};
    aclmdlRI model{};
    return aclmdlRICaptureGetInfo(stream, &capture, &model) == ACL_SUCCESS &&
           capture == ACL_MODEL_RI_CAPTURE_STATUS_NONE;
}

inline void EnsureWorkspace(at::Tensor& workspace, int64_t floats, const at::Tensor& q)
{
    if (!workspace.defined() || workspace.numel() != floats || workspace.scalar_type() != at::kFloat ||
        workspace.device() != q.device()) {
        workspace = at::empty({floats}, q.options().dtype(at::kFloat));
    }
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
        !LseTndOk(lse, q, true) || (q.scalar_type() != at::kHalf && q.scalar_type() != at::kBFloat16)) {
        return std::nullopt;
    }
    for (auto* t : {&q, &k, &v, &out, &dout}) {
        if (!Packed3(*t, q)) {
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

inline bool MatchTndPrefix(const Key& key, const at::Tensor& cq, const at::Tensor& ck, const at::Tensor& q)
{
    if (!cq.defined() || !ck.defined() || cq.dim() != 1 || ck.dim() != 1 || cq.scalar_type() != at::kInt ||
        ck.scalar_type() != at::kInt || !cq.is_contiguous() || !ck.is_contiguous() ||
        static_cast<uint64_t>(cq.numel()) != key.shape[0] + 1 || ck.numel() != cq.numel()) {
        return false;
    }
    if (!cq.device().is_cpu() || !ck.device().is_cpu()) {
        // Device prefixes are not host-readable. FA3 mha_bwd already checks
        // tensor identity and version before replay.
        return cq.device() == q.device() && ck.device() == q.device();
    }
    const auto* qEnds = cq.const_data_ptr<int32_t>();
    const auto* kEnds = ck.const_data_ptr<int32_t>();
    return qEnds[0] == 0 && kEnds[0] == 0 && qEnds[1] == key.ends[0] && kEnds[1] == key.ends[1] &&
           qEnds[cq.numel() - 1] == key.ends[2] && kEnds[ck.numel() - 1] == key.ends[3];
}

inline bool MatchTndLaunch(const Key& key, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                           const at::Tensor& out, const at::Tensor& dout, const at::Tensor& lse, int64_t maxQ,
                           int64_t maxK, std::optional<double> scale, const at::Tensor& cq, const at::Tensor& ck)
{
    if (q.dim() != 3 || k.dim() != 3 || v.dim() != 3 || out.dim() != 3 || dout.dim() != 3 ||
        static_cast<uint64_t>(q.size(0)) != key.shape[3] || static_cast<uint64_t>(k.size(0)) != key.shape[4] ||
        static_cast<uint64_t>(q.size(1)) != key.shape[5] || static_cast<uint64_t>(k.size(1)) != key.shape[6] ||
        static_cast<uint64_t>(q.size(2)) != key.shape[7] || static_cast<uint64_t>(maxQ) != key.shape[1] ||
        static_cast<uint64_t>(maxK) != key.shape[2] || q.sizes() != out.sizes() || q.sizes() != dout.sizes() ||
        k.sizes() != v.sizes() || !LseTndOk(lse, q, false) || (q.scalar_type() == at::kBFloat16) != key.bf16 ||
        !MatchTndPrefix(key, cq, ck, q)) {
        return false;
    }
    for (auto* t : {&q, &k, &v, &out, &dout}) {
        if (!Packed3(*t, q)) {
            return false;
        }
    }
    return ScaleEq(q, scale, key.scale);
}

inline void LaunchCached(aclrtStream stream, const at::Tensor& metadata, const at::Tensor& dout, const at::Tensor& q,
                         const at::Tensor& k, const at::Tensor& v, const at::Tensor& out, const at::Tensor& lse,
                         const at::Tensor& dq, const at::Tensor& dk, const at::Tensor& dv, at::Tensor& workspace,
                         int64_t floats, uint32_t cores, bool bf16, bool partial, uint8_t denseHalfDim, bool tnd,
                         uint32_t columnPlanKind, bool singleVec)
{
    EnsureWorkspace(workspace, floats, q);
    uint8_t* cq = nullptr;
    uint8_t* ck = nullptr;
    if (tnd) {
        constexpr int64_t stride = FAGTiling950::TND_PREFIX_STRIDE;
        cq = metadata.data_ptr<uint8_t>() + metadata.nbytes() - 2 * stride;
        ck = cq + stride;
    }
    auto args = fag_d512::MakeD512PartialArgs(
        stream, cores, dout, q, k, v, out, nullptr, lse, cq, ck, nullptr, nullptr, dq, dk, dv, workspace, metadata,
        bf16, static_cast<uint32_t>(tnd ? FAGTiling950::Layout::TND : FAGTiling950::Layout::BSND), false, false);
    args.denseHalfDim = denseHalfDim;
    at::Tensor empty;
    const std::optional<at::Tensor> none;
    fa_profile::TensorInfo profile{FA_DFX_IN(dout, q, k, v, out, empty, lse, empty, empty, none, none),
                                   FA_DFX_OUT(dq, dk, dv)};
    fa_profile::RunAiCore(tnd ? "ascendc_fag_tnd" : "ascendc_fag_bsnd", stream, cores, std::move(profile),
                          [args, workspace, metadata, bf16, partial, columnPlanKind, singleVec] {
                              if (partial) {
                                  launch_fag_d512_partial(args);
                              } else {
                                  fag_bwd::launch_fag_backward_950(args, columnPlanKind, false, false, singleVec, bf16);
                              }
                          });
}

struct Plan {
    std::optional<Key> key;
    int64_t floats = 0;
    uint32_t cores = 0;
    bool partial = false;
    uint8_t denseHalfDim = 0;

    static Plan ForUpload(const std::optional<Key>& key, const FAGTiling950::FAGTilingData& t)
    {
        if (!key || !t.splitQColumns || t.columnPlanKind || t.shortQ || t.shortBiDir || !t.usedCoreNum ||
            t.usedCoreNum > t.aicNum || !t.workspaceSize || t.workspaceSize > INT64_MAX ||
            t.workspaceSize % sizeof(float) != 0) {
            return {};
        }
        return {key, static_cast<int64_t>(t.workspaceSize / sizeof(float)), t.usedCoreNum, t.d512Partial != 0,
                FAGTiling950::DenseHalfDim(t)};
    }

    void Launch(aclrtStream stream, const at::Tensor& metadata, const at::Tensor& dout, const at::Tensor& q,
                const at::Tensor& k, const at::Tensor& v, const at::Tensor& out, const at::Tensor& lse,
                const at::Tensor& dq, const at::Tensor& dk, const at::Tensor& dv, at::Tensor& workspace) const
    {
        LaunchCached(stream, metadata, dout, q, k, v, out, lse, dq, dk, dv, workspace, floats, cores, key->bf16,
                     partial, denseHalfDim, true, 0U, false);
    }
};

struct DenseKey {
    std::array<uint64_t, 8> shape;
    std::array<int64_t, 3> doutStride;
    float scale;
    bool bf16;
    bool operator==(const DenseKey& other) const
    {
        return shape == other.shape && doutStride == other.doutStride && scale == other.scale && bf16 == other.bf16;
    }
};

inline std::optional<DenseKey> MakeDenseKey(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                            const at::Tensor& out, const at::Tensor& dout, const at::Tensor& lse,
                                            std::optional<double> scale)
{
    if (q.dim() != 4 || k.dim() != 4 || v.dim() != 4 || out.dim() != 4 || dout.dim() != 4 || q.sizes() != out.sizes() ||
        q.sizes() != dout.sizes() || k.sizes() != v.sizes() || q.size(0) != k.size(0) || q.size(-1) != k.size(-1) ||
        q.size(-1) != v.size(-1) || q.scalar_type() != k.scalar_type() || q.scalar_type() != v.scalar_type() ||
        q.scalar_type() != out.scalar_type() || q.scalar_type() != dout.scalar_type() ||
        (q.scalar_type() != at::kHalf && q.scalar_type() != at::kBFloat16) || lse.scalar_type() != at::kFloat ||
        lse.device() != q.device() || !lse.is_contiguous() || lse.dim() != 3 || lse.size(0) != q.size(0) ||
        lse.size(1) != q.size(2) || lse.size(2) != q.size(1) || q.device() != k.device() || q.device() != v.device() ||
        q.device() != out.device() || q.device() != dout.device() || dout.stride(-1) != 1) {
        return std::nullopt;
    }
    const double scaleValue = scale.value_or(1.0 / std::sqrt(static_cast<double>(q.size(-1))));
    if (!std::isfinite(scaleValue)) {
        return std::nullopt;
    }
    return DenseKey{{static_cast<uint64_t>(q.size(0)), static_cast<uint64_t>(q.size(1)),
                     static_cast<uint64_t>(k.size(1)), static_cast<uint64_t>(q.size(2)),
                     static_cast<uint64_t>(k.size(2)), static_cast<uint64_t>(q.size(-1)),
                     static_cast<uint64_t>(v.size(-1)), static_cast<uint64_t>(q.device().index())},
                    {dout.stride(0), dout.stride(1), dout.stride(2)},
                    static_cast<float>(scaleValue),
                    q.scalar_type() == at::kBFloat16};
}

struct DensePlan {
    std::optional<DenseKey> key;
    int64_t floats = 0;
    uint32_t cores = 0;
    uint32_t columnPlanKind = 0;
    bool partial = false;
    bool singleVec = false;
    uint8_t denseHalfDim = 0;

    static DensePlan ForTiling(const std::optional<DenseKey>& key, const FAGTiling950::FAGTilingData& t)
    {
        if (!key || t.layout != static_cast<uint32_t>(FAGTiling950::Layout::BSND) || t.deterministic ||
            t.maskType != static_cast<uint32_t>(FAGTiling950::MaskType::NO_MASK) || !t.usedCoreNum ||
            t.usedCoreNum > t.aicNum || !t.workspaceSize || t.workspaceSize > static_cast<uint64_t>(INT64_MAX) ||
            t.workspaceSize % sizeof(float) != 0) {
            return {};
        }
        return {key,
                static_cast<int64_t>(t.workspaceSize / sizeof(float)),
                t.usedCoreNum,
                t.columnPlanKind,
                t.d512Partial != 0,
                t.shortQ != 0 || t.shortBiDir != 0,
                FAGTiling950::DenseHalfDim(t)};
    }

    void Launch(aclrtStream stream, const at::Tensor& metadata, const at::Tensor& dout, const at::Tensor& q,
                const at::Tensor& k, const at::Tensor& v, const at::Tensor& out, const at::Tensor& lse,
                const at::Tensor& dq, const at::Tensor& dk, const at::Tensor& dv, at::Tensor& workspace) const
    {
        LaunchCached(stream, metadata, dout, q, k, v, out, lse, dq, dk, dv, workspace, floats, cores, key->bf16,
                     partial, denseHalfDim, false, columnPlanKind, singleVec);
    }
};

inline bool LoadDenseTiling(const at::Tensor& host, FAGTiling950::FAGTilingData& tiling)
{
    if (!host.defined() || host.nbytes() < static_cast<int64_t>(sizeof(tiling))) {
        return false;
    }
    std::memcpy(&tiling, host.const_data_ptr(), sizeof(tiling));
    return true;
}

inline bool DenseOperandsOk(const at::Tensor& dout, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                            const at::Tensor& out, const at::Tensor& lse)
{
    return q.device().type() == at::kPrivateUse1 && q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && dout.dim() == 4 &&
           out.dim() == 4 && q.is_contiguous() && k.is_contiguous() && v.is_contiguous() && out.is_contiguous() &&
           dout.stride(-1) == 1 && lse.is_contiguous();
}

template <class Upload>
inline void PublishDensePlan(Upload& upload, const std::optional<DenseKey>& key, const at::Tensor& host,
                             const at::Tensor& device)
{
    FAGTiling950::FAGTilingData tiling{};
    if (!key || !LoadDenseTiling(host, tiling)) {
        return;
    }
    upload.densePlan = DensePlan::ForTiling(key, tiling);
    if (upload.densePlan.key) {
        upload.denseStream = c10_npu::getCurrentNPUStream().unwrap();
        upload.denseHost = host;
        upload.denseDevice = device;
    }
}

inline bool MatchDenseLaunch(const DenseKey& key, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                             const at::Tensor& out, const at::Tensor& dout, const at::Tensor& lse,
                             std::optional<double> scale)
{
    return q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && out.dim() == 4 && dout.dim() == 4 &&
           static_cast<uint64_t>(q.size(0)) == key.shape[0] && static_cast<uint64_t>(q.size(1)) == key.shape[1] &&
           static_cast<uint64_t>(k.size(1)) == key.shape[2] && static_cast<uint64_t>(q.size(2)) == key.shape[3] &&
           static_cast<uint64_t>(k.size(2)) == key.shape[4] && static_cast<uint64_t>(q.size(-1)) == key.shape[5] &&
           static_cast<uint64_t>(v.size(-1)) == key.shape[6] &&
           static_cast<uint64_t>(q.device().index()) == key.shape[7] && q.sizes() == out.sizes() &&
           q.sizes() == dout.sizes() && k.sizes() == v.sizes() && dout.stride(0) == key.doutStride[0] &&
           dout.stride(1) == key.doutStride[1] && dout.stride(2) == key.doutStride[2] && dout.stride(-1) == 1 &&
           lse.dim() == 3 && lse.size(0) == q.size(0) && lse.size(1) == q.size(2) && lse.size(2) == q.size(1) &&
           lse.scalar_type() == at::kFloat && lse.device() == q.device() && lse.is_contiguous() &&
           (q.scalar_type() == at::kBFloat16) == key.bf16 && ScaleEq(q, scale, key.scale);
}

template <class PlanT>
inline std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>>
ReplayCached(const PlanT& plan, const std::optional<c10::Stream>& planStream, const at::Tensor& metadata,
             at::Tensor& workspace, const at::Tensor& dout, const at::Tensor& q, const at::Tensor& k,
             const at::Tensor& v, const at::Tensor& out, const at::Tensor& lse)
{
    if (!plan.key || !metadata.defined()) {
        return std::nullopt;
    }
    const c10::OptionalDeviceGuard device_guard(device_of(q));
    const auto current_stream = c10_npu::getCurrentNPUStream();
    if (planStream != current_stream.unwrap() || !CaptureIdle(current_stream.stream(false))) {
        return std::nullopt;
    }
    auto dq = at::empty(q.sizes(), q.options());
    auto dk = at::empty(k.sizes(), k.options());
    auto dv = at::empty(v.sizes(), v.options());
    plan.Launch(current_stream.stream(false), metadata, dout, q, k, v, out, lse, dq, dk, dv, workspace);
    c10_npu::NPUCachingAllocator::recordStream(workspace.storage().data_ptr(), current_stream);
    return std::tuple{std::move(dq), std::move(dk), std::move(dv)};
}

inline std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>>
TryReplayDense(const DensePlan& plan, const std::optional<c10::Stream>& denseStream, const at::Tensor& metadata,
               at::Tensor& workspace, const at::Tensor& dout, const at::Tensor& q, const at::Tensor& k,
               const at::Tensor& v, const at::Tensor& out, const at::Tensor& lse, std::optional<double> scale)
{
    return plan.key && MatchDenseLaunch(*plan.key, q, k, v, out, dout, lse, scale)
               ? ReplayCached(plan, denseStream, metadata, workspace, dout, q, k, v, out, lse)
               : std::nullopt;
}

inline std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>>
TryReplayTnd(const Plan& plan, const std::optional<c10::Stream>& planStream, const at::Tensor& metadata,
             at::Tensor& workspace, const at::Tensor& dout, const at::Tensor& q, const at::Tensor& k,
             const at::Tensor& v, const at::Tensor& out, const at::Tensor& lse, int64_t maxQ, int64_t maxK,
             std::optional<double> scale, const at::Tensor& cq, const at::Tensor& ck)
{
    return plan.key && MatchTndLaunch(*plan.key, q, k, v, out, dout, lse, maxQ, maxK, scale, cq, ck)
               ? ReplayCached(plan, planStream, metadata, workspace, dout, q, k, v, out, lse)
               : std::nullopt;
}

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
