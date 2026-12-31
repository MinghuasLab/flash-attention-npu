// Copyright (c) 2026, Minghua Shen.

#include "../../profiling/fa_profiled_command.hpp"
#include "../attention_window.h"
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

#include <torch/extension.h>

#include "acl/acl.h"
#include "device_triu_mask.h"
#include "fag_dkv_cast_host.hpp"
#include "fag_tiling.cpp"
#include "fag_mla_tiling.hpp"
#include "fag_bwd_dispatch.hpp"
// D>256 partial-resident bwd and the fag_bwd:: launchers (planned / general /
// MLA, explicit instantiations in the autogen ASC TUs) are pure-pointer
// boundaries: mha_bwd.cpp is compiled as part of the host TU flash_api.cpp
// (torch >= 2.14 headers need C++20, which the bisheng ASC frontend cannot
// parse) and only marshals tensor data into the launch-args struct.
#include "fag_bwd_d512_partial_host.hpp"
#include "fag_cross_plan.hpp"
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/CachingHostAllocator.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include "fag_aicpu_probe.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include <cstdlib>

// The AICPU tiling-probe kernel is launched from aicpu_launch.cpp (ASC TU);
// this file is compiled as part of the host TU flash_api.cpp and must not use
// ASC launch syntax or the aicpu kernel declarations.
#include "aicpu_launch.hpp"

namespace {
struct FagAicpuRegistration {
    aclrtContext context = nullptr;
    aclrtFuncHandle handle = nullptr;
};

thread_local FagAicpuRegistration fag_aicpu_registration;
} // namespace

// Wrap the SDK registration call emitted by the CANN compiler in this extension.
extern "C" aclError __real_aclrtRegisterCpuFunc(aclrtBinHandle, const char*, const char*, aclrtFuncHandle*);

extern "C" aclError __wrap_aclrtRegisterCpuFunc(aclrtBinHandle bin, const char* name, const char* op,
                                                aclrtFuncHandle* handle)
{
    const auto error = __real_aclrtRegisterCpuFunc(bin, name, op, handle);
    if (error == ACL_SUCCESS && handle != nullptr &&
        ((name && std::strstr(name, "ComputeFAGTilingProbe")) || (op && std::strstr(op, "ComputeFAGTilingProbe")))) {
        aclrtContext context = nullptr;
        if (aclrtGetCurrentContext(&context) == ACL_SUCCESS && context != nullptr) {
            fag_aicpu_registration = {context, *handle};
        }
    }
    return error;
}

namespace {
constexpr uint64_t MAX_CACHED_WORKSPACE_TOTAL = 256 * 1024 * 1024;
std::atomic<uint64_t> cached_workspace_bytes{0};

struct FagAicpuReuse {
    std::optional<c10::Stream> stream;
    at::Tensor device;
    at::Tensor pinned;
    at::Tensor workspace;
    uint64_t workspace_bytes = 0;
    bool safe = false;
    uint64_t calls = 0;
    uint64_t hits = 0;
    uint64_t host_args_launches = 0;

    FagAicpuReuse() = default;
    FagAicpuReuse(const FagAicpuReuse&) = delete;
    FagAicpuReuse& operator=(const FagAicpuReuse&) = delete;
    ~FagAicpuReuse()
    {
        ReleaseWorkspace();
    }
    void ReleaseWorkspace()
    {
        workspace = at::Tensor{};
        if (workspace_bytes != 0) {
            cached_workspace_bytes.fetch_sub(workspace_bytes, std::memory_order_relaxed);
            workspace_bytes = 0;
        }
    }

    bool ReserveWorkspace(uint64_t bytes)
    {
        auto total = cached_workspace_bytes.load(std::memory_order_relaxed);
        while (total <= MAX_CACHED_WORKSPACE_TOTAL - bytes) {
            if (cached_workspace_bytes.compare_exchange_weak(total, total + bytes, std::memory_order_relaxed)) {
                workspace_bytes = bytes;
                return true;
            }
        }
        return false;
    }
};

bool IsFagProbePrefix(const at::Tensor& input)
{
    return input.is_contiguous() && at_npu::native::get_npu_format(input) == ACL_FORMAT_ND;
}

at::Tensor LaunchFagTilingProbe(fag_aicpu::Args args, const at::Tensor& q, const at::Tensor& k,
                                const std::optional<at::Tensor>& usedQ = std::nullopt,
                                const std::optional<at::Tensor>& usedK = std::nullopt,
                                aclrtStream directHandle = nullptr, FagAicpuReuse* reuse = nullptr)
{
    const auto bytes = static_cast<int64_t>(args.validateOnly ? sizeof(int32_t) : sizeof(fag_aicpu::Result));
    auto output = reuse ? reuse->device : at::empty({bytes}, q.options().dtype(at::kByte));
    args.cacheEnabled = reuse != nullptr;
    args.info.actualSeqQ = nullptr;
    args.info.actualSeqKv = nullptr;
    args.output = reinterpret_cast<uint64_t>(output.data_ptr());
    args.qPrefixes = reinterpret_cast<uint64_t>(q.const_data_ptr<int32_t>());
    args.kPrefixes = reinterpret_cast<uint64_t>(k.const_data_ptr<int32_t>());
    args.usedQ = usedQ ? reinterpret_cast<uint64_t>(usedQ->const_data_ptr<int32_t>()) : 0;
    args.usedK = usedK ? reinterpret_cast<uint64_t>(usedK->const_data_ptr<int32_t>()) : 0;
    fa_profile::TensorInfo profile{
        "950/FA3/ComputeFAGTilingProbe",
        FA_DFX_IN({"cu_seqlens_q", q}, {"cu_seqlens_k", k}, {"seqused_q", usedQ}, {"seqused_k", usedK},
                  {"cached_plan", reuse != nullptr ? &output : nullptr}),
        FA_DFX_OUT(output),
        FA_DFX_ATTRS({"batch_size", args.info.batch}, {"max_seqlen_q", args.info.qSeqlen},
                     {"max_seqlen_k", args.info.kvSeqlen}, {"validate_only", args.validateOnly != 0},
                     {"exact_packed", args.exactPacked != 0}, {"cache_enabled", args.cacheEnabled != 0})};
    const auto stream = c10_npu::getCurrentNPUStream();
    if (directHandle != nullptr) {
        static const bool use_host_args = [] {
            const auto* mode = std::getenv("FAG_AICPU_BWD_LAUNCH");
            return mode == nullptr || std::strcmp(mode, "compiler") != 0;
        }();
        aclrtContext context = nullptr;
        if (use_host_args && fag_aicpu_registration.handle != nullptr &&
            aclrtGetCurrentContext(&context) == ACL_SUCCESS && context == fag_aicpu_registration.context) {
            const auto error = fa_profile::LaunchAiCpuWithHostArgs(directHandle, 1, profile, [&] {
                return fa_aicpu::fa_tiling_probe_launch_with_host_args(fag_aicpu_registration.handle, directHandle,
                                                                       &args, sizeof(args));
            });
            TORCH_CHECK(error == ACL_SUCCESS, "Ascend950 v3 bwd: AICPU launch failed, ACL error ", error);
            if (reuse != nullptr) {
                ++reuse->host_args_launches;
            }
        } else {
            fa_profile::LaunchAiCpu(profile,
                                    [&] { fa_aicpu::fa_tiling_probe_launch(&args, sizeof(args), directHandle); });
        }
    } else {
        const auto handle = stream.stream(false);
        fa_profile::RunAiCpu("ascendc_fag_tiling_probe", std::move(profile), [handle, args]() mutable {
            fa_aicpu::fa_tiling_probe_launch(&args, sizeof(args), handle);
        });
    }
    const at::Tensor* buffers[] = {&q, &k, &output, usedQ ? &*usedQ : nullptr, usedK ? &*usedK : nullptr};
    for (const auto* buffer : buffers) {
        if (buffer != nullptr) {
            c10_npu::NPUCachingAllocator::recordStream(buffer->storage().data_ptr(), stream);
        }
    }
    return output;
}

void CheckFagAicpuState(int32_t state)
{
    if ((state & fag_aicpu::PLAN_READY) != 0) {
        return;
    }
    switch (static_cast<fag_aicpu::Status>(state)) {
    case fag_aicpu::Status::InvalidBatch:
        TORCH_CHECK(false, "Ascend950 v3 bwd: batch size must be positive");
    case fag_aicpu::Status::InvalidStart:
        TORCH_CHECK(false, "Ascend950 v3 bwd: cu_seqlens must start at zero");
    case fag_aicpu::Status::NonMonotonic:
        TORCH_CHECK(false, "Ascend950 v3 bwd: cu_seqlens must be nondecreasing");
    case fag_aicpu::Status::AboveMax:
        TORCH_CHECK(false, "Ascend950 v3 bwd: an actual sequence length exceeds max_seqlen");
    case fag_aicpu::Status::AbovePacked:
        TORCH_CHECK(false, "Ascend950 v3 bwd: final cu_seqlens values must not exceed packed tensor lengths");
    case fag_aicpu::Status::InvalidUsedQ:
        TORCH_CHECK(false, "Ascend950 v3 bwd: seqused_q must lie within the allocated sequence length");
    case fag_aicpu::Status::InvalidUsedK:
        TORCH_CHECK(false, "Ascend950 v3 bwd: seqused_k must lie within the allocated sequence length");
    default:
        TORCH_CHECK(false, "Ascend950 v3 bwd: arch35 GetFAGTilingParam failed (AICPU status ", state, ")");
    }
}

int32_t FagProbePrefixStatus(const at::Tensor& q, const at::Tensor& k, int64_t maxQ, int64_t maxK, int64_t totalQ,
                             int64_t totalK, const std::optional<at::Tensor>& usedQ,
                             const std::optional<at::Tensor>& usedK, bool exactPacked)
{
    TORCH_CHECK(q.device().type() == at::kPrivateUse1 && q.device() == k.device() && q.scalar_type() == at::kInt &&
                    k.scalar_type() == at::kInt && q.dim() == 1 && q.sizes() == k.sizes() && q.numel() >= 1 &&
                    IsFagProbePrefix(q) && IsFagProbePrefix(k) && maxQ >= 0 && maxK >= 0 && totalQ >= 0 && totalK >= 0,
                "Invalid AICPU FAG prefix probe inputs");
    const auto validUsed = [&](const std::optional<at::Tensor>& used) {
        return !used || (used->device() == q.device() && used->scalar_type() == at::kInt && used->dim() == 1 &&
                         used->numel() == q.numel() - 1 && IsFagProbePrefix(*used));
    };
    TORCH_CHECK(validUsed(usedQ) && validUsed(usedK), "Invalid AICPU FAG seqused probe inputs");
    const c10::OptionalDeviceGuard guard(device_of(q));
    fag_aicpu::Args args{};
    args.info.batch = q.numel() - 1;
    args.info.qSeqlen = maxQ;
    args.info.kvSeqlen = maxK;
    args.info.totalQ = totalQ;
    args.info.totalKv = totalK;
    args.validateOnly = 1;
    args.exactPacked = exactPacked;
    auto result = LaunchFagTilingProbe(args, q, k, usedQ, usedK).to(at::kCPU);
    int32_t status;
    std::memcpy(&status, result.const_data_ptr(), sizeof(status));
    return status;
}

} // namespace

// Python owns the slot so it is released before NPU runtime shutdown.
struct FagUpload {
    // A private slot belongs to one autograd graph. Its saved tensors have
    // already passed the autograd version checks before each backward.
    bool graphOwned = false;
    // Cross-graph reuse is opt-in: all writes must bump the PyTorch version
    // (no raw storage writes, .data aliases, graph replay or external DMA).
    struct Prefix {
        c10::Stream stream;
        c10::weak_intrusive_ptr<c10::TensorImpl> q, k;
        const void *qp, *kp;
        int64_t qv, kv, batch;
        int32_t values[6]{};
    };
    static constexpr size_t prefix_capacity = 16;
    std::optional<Prefix> prefixes[prefix_capacity];
    size_t prefix_next = 0, prefix_recent = 0;
    uint64_t prefix_hits = 0, prefix_reads = 0;
    struct Entry {
        std::optional<c10::Stream> stream;
        at::Tensor host;
        at::Tensor device;
        fag_cross::Plan plan;
    };
    static constexpr size_t capacity = 8;
    Entry entries[capacity];
    size_t recent = 0;
    size_t next = 0;
    uint64_t hits = 0;
    uint64_t uploads = 0;
    std::optional<c10::Stream> denseStream;
    at::Tensor denseHost;
    at::Tensor denseDevice;
    fag_cross::DensePlan densePlan;
    at::Tensor workspace;
    std::optional<c10::Stream> crossStream;
    at::Tensor crossDevice;
    fag_cross::Plan crossPlan;
    int64_t crossQv = -1;
    int64_t crossKv = -1;
    const void* crossQp = nullptr;
    const void* crossKp = nullptr;
};

template <bool asyncGeneric = false>
static std::vector<at::Tensor>
mha_bwd(at::Tensor dout, at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor out, at::Tensor softmax_lse,
        std::optional<at::Tensor> dq_, std::optional<at::Tensor> dk_, std::optional<at::Tensor> dv_,
        std::optional<at::Tensor> cu_seqlens_q_, std::optional<at::Tensor> cu_seqlens_k_,
        std::optional<at::Tensor> seqused_q_, std::optional<at::Tensor> seqused_k_,
        std::optional<int64_t> max_seqlen_q_, std::optional<int64_t> max_seqlen_k_,
        std::optional<double> softmax_scale_, bool is_causal, int64_t window_size_left, int64_t window_size_right,
        double softcap, bool deterministic, int64_t sm_margin, int64_t layout, FagAicpuReuse* reuse,
        bool includeSoftmaxD, FagUpload* last = nullptr)
{
    const c10::OptionalDeviceGuard device_guard(device_of(q));
    const auto current_stream = c10_npu::getCurrentNPUStream();
    const auto record_pinned_host = [&](const at::Tensor& host) {
        const auto& storage = host.storage().data_ptr();
        return at_npu::native::CachingHostAllocator_recordEvent(storage.get(), storage.get_context(), current_stream);
    };
    const bool is_varlen = cu_seqlens_q_.has_value();
    TORCH_CHECK(!asyncGeneric || (is_varlen && layout == 0 && !reuse && !last && !dq_ && !dk_ && !dv_),
                "async TND requires fresh outputs and no shared state");
    TORCH_CHECK(layout >= 0 && layout <= 2, "mha_bwd: invalid layout");
    const bool is_bnsd = layout == 2;
    TORCH_CHECK(layout != 0 || is_varlen, "mha_bwd: TND requires cu_seqlens_q/k");
    TORCH_CHECK(!is_bnsd ||
                    (!is_varlen && !cu_seqlens_k_.has_value() && !seqused_q_.has_value() && !seqused_k_.has_value()),
                "mha_bwd: BNSD does not support cu_seqlens or seqused");

    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    const uint32_t aic_num = platform->GetCoreNumAic();
    const uint32_t aiv_num = platform->GetCoreNumAiv();

    TORCH_CHECK(is_varlen == cu_seqlens_k_.has_value(),
                "Ascend950 v3 bwd: cu_seqlens_q and cu_seqlens_k must be provided together");
    // seqused caps used lengths only; offsets and sizing still follow cu.
    TORCH_CHECK(!seqused_q_.has_value() || is_varlen, "Ascend950 v3 bwd: seqused_q requires cu_seqlens_q");
    TORCH_CHECK(!seqused_k_.has_value() || is_varlen, "Ascend950 v3 bwd: seqused_k requires cu_seqlens_q");
    TORCH_CHECK(std::isfinite(softcap) && softcap >= 0.0 && softcap <= std::numeric_limits<float>::max(),
                "Ascend950 v3 bwd: softcap must be finite and non-negative");
    TORCH_CHECK(sm_margin == 0, "Ascend950 v3 bwd does not support sm_margin");
    TORCH_CHECK(q.dtype() == at::kHalf || q.dtype() == at::kBFloat16, "Ascend950 v3 bwd only supports FP16 and BF16");
    TORCH_CHECK(k.dtype() == q.dtype() && v.dtype() == q.dtype() && dout.dtype() == q.dtype() &&
                    out.dtype() == q.dtype(),
                "Ascend950 v3 bwd: q/k/v/out/dout must have the same dtype");
    TORCH_CHECK(q.dim() == (is_varlen ? 3 : 4), "Ascend950 v3 bwd: q must use TND or BSND layout");
    TORCH_CHECK(k.dim() == q.dim() && v.dim() == q.dim() && dout.dim() == q.dim() && out.dim() == q.dim(),
                "Ascend950 v3 bwd: q/k/v/out/dout must use the same layout rank");
    TORCH_CHECK(!is_varlen || (max_seqlen_q_.has_value() && max_seqlen_k_.has_value()),
                "Ascend950 v3 bwd: max sequence lengths are required for TND");

    // Graph-local TND replay skips the full host plan after the first validated upload.
    if (last && last->graphOwned && is_varlen && last->crossPlan.key && last->crossDevice.defined() && !dq_ && !dk_ &&
        !dv_ && !includeSoftmaxD && cu_seqlens_q_ && cu_seqlens_k_ && !seqused_q_ && !seqused_k_ && !is_causal &&
        !deterministic && softcap == 0.0 && window_size_left == -1 && window_size_right == -1 && sm_margin == 0 &&
        last->crossStream == current_stream.unwrap() && cu_seqlens_q_->_version() == last->crossQv &&
        cu_seqlens_k_->_version() == last->crossKv && cu_seqlens_q_->const_data_ptr() == last->crossQp &&
        cu_seqlens_k_->const_data_ptr() == last->crossKp) {
        if (auto hit = fag_cross::TryReplayTnd(last->crossPlan, last->crossStream, last->crossDevice, last->workspace,
                                               dout, q, k, v, out, softmax_lse, max_seqlen_q_.value(),
                                               max_seqlen_k_.value(), softmax_scale_, *cu_seqlens_q_, *cu_seqlens_k_)) {
            ++last->hits;
            return {std::get<0>(*hit), std::get<1>(*hit), std::get<2>(*hit)};
        }
    }

    const auto q_sizes = q.sizes();
    const auto k_sizes = k.sizes();
    const auto v_sizes = v.sizes();
    const int64_t batch_size = is_varlen ? cu_seqlens_q_.value().size(0) - 1 : q_sizes[0];
    const int64_t q_seqlen = is_varlen ? max_seqlen_q_.value() : q_sizes[1];
    const int64_t kv_seqlen = is_varlen ? max_seqlen_k_.value() : k_sizes[1];
    const int64_t num_heads = is_varlen ? q_sizes[1] : q_sizes[2];
    const int64_t num_heads_kv = is_varlen ? k_sizes[1] : k_sizes[2];
    const int64_t qk_head_dim = q_sizes.back();
    const int64_t k_head_dim = k_sizes.back();
    const int64_t v_head_dim = v_sizes.back();

    const bool is_mla = (qk_head_dim == 192 && v_head_dim == 128);
    TORCH_CHECK(!is_mla || !deterministic || is_varlen,
                "Ascend950 v3 bwd: deterministic backward for Q/K=192 and V=128 requires TND");

    TORCH_CHECK(batch_size > 0, "Ascend950 v3 bwd: batch size must be positive");
    if (seqused_q_.has_value()) {
        const at::Tensor& used_q = seqused_q_.value();
        TORCH_CHECK(used_q.dtype() == at::kInt, "Ascend950 v3 bwd: seqused_q must have dtype int32");
        TORCH_CHECK(used_q.dim() == 1 && used_q.size(0) == batch_size,
                    "Ascend950 v3 bwd: seqused_q must be 1D of length B");
        TORCH_CHECK(used_q.is_contiguous(), "Ascend950 v3 bwd: seqused_q must be contiguous");
        TORCH_CHECK(used_q.device() == q.device(), "Ascend950 v3 bwd: seqused_q must be on the query NPU device");
    }
    if (seqused_k_.has_value()) {
        const at::Tensor& used_k = seqused_k_.value();
        TORCH_CHECK(used_k.dtype() == at::kInt, "Ascend950 v3 bwd: seqused_k must have dtype int32");
        TORCH_CHECK(used_k.dim() == 1 && used_k.size(0) == batch_size,
                    "Ascend950 v3 bwd: seqused_k must be 1D of length B");
        TORCH_CHECK(used_k.is_contiguous(), "Ascend950 v3 bwd: seqused_k must be contiguous");
        TORCH_CHECK(used_k.device() == q.device(), "Ascend950 v3 bwd: seqused_k must be on the query NPU device");
    }
    TORCH_CHECK(!deterministic || (!seqused_q_.has_value() && !seqused_k_.has_value()),
                "Ascend950 v3 bwd: seqused_q/seqused_k with deterministic is not supported yet");
    TORCH_CHECK(q_seqlen > 0 && kv_seqlen > 0, "Ascend950 v3 bwd: sequence lengths must be positive");
    TORCH_CHECK(num_heads > 0 && num_heads_kv > 0 && num_heads % num_heads_kv == 0,
                "Ascend950 v3 bwd: KV heads must divide query heads");
    TORCH_CHECK(qk_head_dim == k_head_dim, "mha_bwd: query and key must have the same head dimension");
    TORCH_CHECK(qk_head_dim > 0 && qk_head_dim <= 512, "Ascend950 v3 bwd: q/k head dimension must be in (0, 512]");
    TORCH_CHECK(v_head_dim > 0 && v_head_dim <= 512, "Ascend950 v3 bwd: v head dimension must be in (0, 512]");
    TORCH_CHECK(!deterministic || (qk_head_dim <= 256 && v_head_dim <= 256),
                "Ascend950 v3 bwd: deterministic with head dimension > 256 is not supported yet");
    TORCH_CHECK(dout.size(-1) == v_head_dim && out.size(-1) == v_head_dim,
                "Ascend950 v3 bwd: dout/out head dimension must match v");

    // "required" rejects TND inputs that cannot use AICPU tiling.
    static const int aicpu_mode = [] {
        const auto* value = std::getenv("FAG_AICPU_BWD_TILING");
        if (value == nullptr) {
            return 0;
        }
        return std::strcmp(value, "required") == 0 ? 2 : (std::strcmp(value, "1") == 0 ? 1 : 0);
    }();
    bool use_aicpu = false;
    at::Tensor lengths_cpu;
    const int32_t* q_lengths = nullptr;
    const int32_t* kv_lengths = nullptr;
    const int32_t* used_q = nullptr;
    const int32_t* used_kv = nullptr;
    // An explicit CPU prefix pair avoids a stream-wide wait on TND metadata.
    // Take a private snapshot so validation, tiling and the device see identical values.
    const bool longQuery =
        !is_causal && q_seqlen >= 1024 && q_seqlen >= 2 * kv_seqlen && qk_head_dim == v_head_dim &&
        fag_cross::FitsCoreBudget(batch_size, num_heads_kv, is_varlen ? k_sizes[0] : kv_seqlen, is_varlen);
    bool host_prefix = false;
    bool track_prefix = false, eligible_device = false;
    int64_t qv = 0, kv = 0;
    int32_t prefix_snapshot[6]{};
    constexpr int64_t prefix_stride = FAGTiling950::TND_PREFIX_STRIDE;
    aclError copy_status = ACL_SUCCESS;
    if (is_varlen) {
        const at::Tensor& cu_q_tensor = cu_seqlens_q_.value();
        const at::Tensor& cu_k_tensor = cu_seqlens_k_.value();
        TORCH_CHECK(cu_q_tensor.dim() == 1 && cu_k_tensor.dim() == 1 && cu_q_tensor.size(0) == batch_size + 1 &&
                        cu_k_tensor.size(0) == batch_size + 1,
                    "Ascend950 v3 bwd: cu_seqlens must be 1D tensors of length B + 1");
        TORCH_CHECK(cu_q_tensor.dtype() == at::kInt && cu_k_tensor.dtype() == at::kInt,
                    "Ascend950 v3 bwd: cu_seqlens must have dtype int32");
        host_prefix = cu_q_tensor.device().is_cpu() && cu_k_tensor.device().is_cpu();
        const bool dense128 = num_heads == 8 && qk_head_dim == 128 && v_head_dim == 128 && q_seqlen == kv_seqlen &&
                              !is_causal &&
                              ((batch_size == 2 && (num_heads_kv == 1 || num_heads_kv == 2 || num_heads_kv == 8) &&
                                q_seqlen >= 1024 && q_seqlen <= 1032) ||
                               (batch_size == 1 && num_heads_kv == 1 && q_seqlen >= 2048 && q_seqlen <= 2056));
        const bool smallMla = is_mla && is_causal && num_heads == 96 && num_heads_kv == 1 && batch_size == 1 &&
                              q_seqlen > 128 && q_seqlen <= 256 && q_seqlen <= kv_seqlen && kv_seqlen <= 384;
        TORCH_CHECK(!host_prefix ||
                        ((dense128 || smallMla || (longQuery && batch_size <= 2)) && !deterministic && !seqused_q_ &&
                         !seqused_k_ && softcap == 0 && window_size_left == -1 && window_size_right == -1),
                    "Ascend950 v3 bwd: unsupported CPU prefix shape or options");
        TORCH_CHECK(host_prefix || (cu_q_tensor.device() == q.device() && cu_k_tensor.device() == q.device()),
                    "Ascend950 v3 bwd: cu_seqlens must be on the query NPU device");
        // AICPU returns the common tiling ABI; MLA requires the Host plan extension.
        use_aicpu = !host_prefix && (asyncGeneric || aicpu_mode != 0) && !is_mla && !deterministic &&
                    batch_size <= fag_aicpu::MAX_BATCH && IsFagProbePrefix(cu_q_tensor) &&
                    IsFagProbePrefix(cu_k_tensor) && (!seqused_q_ || IsFagProbePrefix(*seqused_q_)) &&
                    (!seqused_k_ || IsFagProbePrefix(*seqused_k_));
        if (asyncGeneric) {
            TORCH_CHECK(use_aicpu && dense128 && !seqused_q_ && !seqused_k_ && softcap == 0 && window_size_left == -1 &&
                            window_size_right == -1 && q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                            out.is_contiguous() && dout.is_contiguous() && q.sizes() == out.sizes() &&
                            q.sizes() == dout.sizes() && k.sizes() == v.sizes() && q.scalar_type() == k.scalar_type() &&
                            q.scalar_type() == v.scalar_type() && q.scalar_type() == out.scalar_type() &&
                            q.scalar_type() == dout.scalar_type() &&
                            (q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16) &&
                            softmax_lse.is_contiguous() && softmax_lse.dim() == 2 && softmax_lse.size(0) == num_heads &&
                            softmax_lse.size(1) == q.size(0) && softmax_lse.scalar_type() == at::kFloat &&
                            softmax_lse.device() == q.device() && q.size(0) > 0 && k.size(0) > 0 &&
                            q.size(0) <= batch_size * q_seqlen && k.size(0) <= batch_size * kv_seqlen,
                        "async TND requires packed contiguous D128 full attention");
        }
        TORCH_CHECK(aicpu_mode != 2 || use_aicpu, "Required AICPU FAG tiling is unavailable for this TND input");
        // Always validate the snapshot against this call's shape, including on hits.
        eligible_device = !host_prefix && !use_aicpu && last &&
                          (dense128 || smallMla || (longQuery && batch_size <= 2)) && !deterministic && !seqused_q_ &&
                          !seqused_k_ && softcap == 0 && window_size_left == -1 && window_size_right == -1;
        static const bool versioned = [] {
            const char* flag = std::getenv("FAG_TND_VERSIONED_PREFIX");
            return flag && std::strcmp(flag, "1") == 0;
        }();
        aclmdlRICaptureStatus capture{};
        aclmdlRI model{};
        track_prefix = eligible_device && (versioned || (last->graphOwned && longQuery && batch_size <= 2)) &&
                       !cu_q_tensor.is_inference() && !cu_k_tensor.is_inference() && cu_q_tensor.is_contiguous() &&
                       cu_k_tensor.is_contiguous() &&
                       aclmdlRICaptureGetInfo(current_stream.stream(false), &capture, &model) == ACL_SUCCESS &&
                       capture == ACL_MODEL_RI_CAPTURE_STATUS_NONE;
        if (track_prefix) {
            qv = cu_q_tensor._version();
            kv = cu_k_tensor._version();
            for (size_t pos = 0; pos < FagUpload::prefix_capacity; ++pos) {
                const size_t idx = (last->prefix_recent + pos) % FagUpload::prefix_capacity;
                const auto& e = last->prefixes[idx];
                if (!e || e->stream != current_stream.unwrap() || e->batch != batch_size || e->qv != qv ||
                    e->kv != kv || e->qp != cu_q_tensor.const_data_ptr() || e->kp != cu_k_tensor.const_data_ptr() ||
                    e->q.lock().get() != cu_q_tensor.unsafeGetTensorImpl() ||
                    e->k.lock().get() != cu_k_tensor.unsafeGetTensorImpl()) {
                    continue;
                }
                std::memcpy(prefix_snapshot, e->values, sizeof(prefix_snapshot));
                q_lengths = prefix_snapshot;
                kv_lengths = prefix_snapshot + 3;
                host_prefix = true;
                last->prefix_recent = idx;
                ++last->prefix_hits;
                break;
            }
        }
        if (host_prefix && !track_prefix) {
            TORCH_CHECK(batch_size <= 2, "CPU prefix snapshot capacity exceeded");
            const size_t length_bytes = (batch_size + 1) * sizeof(int32_t);
            std::memcpy(prefix_snapshot, cu_q_tensor.contiguous().const_data_ptr<int32_t>(), length_bytes);
            std::memcpy(prefix_snapshot + 3, cu_k_tensor.contiguous().const_data_ptr<int32_t>(), length_bytes);
            q_lengths = prefix_snapshot;
            kv_lengths = prefix_snapshot + 3;
        } else if (!use_aicpu && !host_prefix) {
            const bool shared_prefix = cu_q_tensor.is_same(cu_k_tensor);
            const int64_t num_lengths = 1 + !shared_prefix + seqused_q_.has_value() + seqused_k_.has_value();
            lengths_cpu =
                at::empty({num_lengths, batch_size + 1}, at::device(at::kCPU).dtype(at::kInt).pinned_memory(true));
            const auto can_copy_directly = [](const at::Tensor& input) {
                return input.is_contiguous() && at_npu::native::get_npu_format(input) == ACL_FORMAT_ND;
            };
            const bool dense_lengths =
                can_copy_directly(cu_q_tensor) && (shared_prefix || can_copy_directly(cu_k_tensor)) &&
                (!seqused_q_ || can_copy_directly(*seqused_q_)) && (!seqused_k_ || can_copy_directly(*seqused_k_));
            // Keep the pinned snapshot alive if stream synchronization fails after submission.
            const bool raw_copy = dense_lengths && record_pinned_host(lengths_cpu);
            const auto snapshot_stream = raw_copy ? current_stream.stream(true) : nullptr;
            auto* host_lengths = lengths_cpu.data_ptr<int32_t>();
            int64_t next_row = 0;
            auto copy_lengths = [&](const at::Tensor& input) {
                const int64_t row = next_row++;
                auto* destination = host_lengths + row * (batch_size + 1);
                if (raw_copy) {
                    if (copy_status == ACL_SUCCESS) {
                        const size_t bytes = input.nbytes();
                        copy_status = aclrtMemcpyAsync(destination, bytes, input.const_data_ptr<int32_t>(), bytes,
                                                       ACL_MEMCPY_DEVICE_TO_HOST, snapshot_stream);
                    }
                } else {
                    lengths_cpu.select(0, row).narrow(0, 0, input.numel()).copy_(input, /*non_blocking=*/true);
                }
                return destination;
            };
            q_lengths = copy_lengths(cu_q_tensor);
            kv_lengths = shared_prefix ? q_lengths : copy_lengths(cu_k_tensor);
            used_q = seqused_q_.has_value() ? copy_lengths(*seqused_q_) : nullptr;
            used_kv = seqused_k_.has_value() ? copy_lengths(*seqused_k_) : nullptr;
        }
    }

    const bool defer_gradients = use_aicpu && !dq_ && !dk_ && !dv_;
    at::Tensor dq, dk, dv;
    const auto allocate_gradients = [&] {
        dq = dq_.has_value() ? dq_.value() : at::empty(q.sizes(), q.options());
        dk = dk_.has_value() ? dk_.value() : at::empty(k.sizes(), k.options());
        dv = dv_.has_value() ? dv_.value() : at::empty(v.sizes(), v.options());
    };
    if (!defer_gradients) {
        allocate_gradients();
    }
    if (is_bnsd) {

        TORCH_CHECK(k.sizes().slice(0, 3) == v.sizes().slice(0, 3), "mha_bwd: BNSD k/v must share logical B/S/N shape");
        TORCH_CHECK(q.size(0) == k.size(0) && q.sizes().slice(0, 3) == out.sizes().slice(0, 3) &&
                        out.sizes() == dout.sizes(),
                    "mha_bwd: invalid BNSD batch or out/dout shape");
        TORCH_CHECK(softmax_lse.dim() == 3 && softmax_lse.size(0) == batch_size && softmax_lse.size(1) == num_heads &&
                        softmax_lse.size(2) == q_seqlen && softmax_lse.scalar_type() == at::kFloat &&
                        softmax_lse.device() == q.device(),
                    "mha_bwd: BNSD LSE must be float32 [B,Nq,Sq] on q device");
        softmax_lse = softmax_lse.contiguous();
    }

    // ============================================================
    // FAG tiling (host)
    // ============================================================
    for (const auto& tensor : {q, k, v, out, dout}) {
        TORCH_CHECK(tensor.stride(-1) == 1 && tensor.device() == q.device(),
                    "mha_bwd: inputs require contiguous D and the same device");
    }
    if (!defer_gradients) {
        FAGTiling950::CheckBackwardGradientOutputs(
            q, k, v, dq, dk, dv,
            {&q, &k, &v, &dout, &out, &softmax_lse, is_varlen ? &*cu_seqlens_q_ : nullptr,
             is_varlen ? &*cu_seqlens_k_ : nullptr, seqused_q_ ? &*seqused_q_ : nullptr,
             seqused_k_ ? &*seqused_k_ : nullptr});
    }

    FAGTiling950::FAGInfo fag_info{};
    fag_info.scaleValue =
        static_cast<float>(softmax_scale_.value_or(1.0 / std::sqrt(static_cast<double>(qk_head_dim))));
    // Fixpipe uses an FP16-precision multiplier for FP16 and BF16 dK stores.
    fag_info.fixpipeDkScaleExact = fag_info.scaleValue >= static_cast<float>(std::numeric_limits<c10::Half>::min()) &&
                                   std::isfinite(fag_info.scaleValue) &&
                                   static_cast<float>(c10::Half(fag_info.scaleValue)) == fag_info.scaleValue;
    const bool has_softcap = softcap > 0.0;
    fag_info.softcapValue = static_cast<float>(softcap);
    fag_info.layout =
        is_varlen ? FAGTiling950::Layout::TND : (is_bnsd ? FAGTiling950::Layout::BNSD : FAGTiling950::Layout::BSND);
    bool is_local = false;
    fa_window::NormalizeAttentionWindow(is_causal, q_seqlen, kv_seqlen, window_size_left, window_size_right, is_causal,
                                        is_local);
    const bool has_attn_mask = is_causal || is_local;
    if (is_causal) {
        fag_info.maskType = FAGTiling950::MaskType::CAUSAL;
        fag_info.window_size_left = window_size_left;
        fag_info.window_size_right = 0;
    } else if (is_local) {
        fag_info.maskType = FAGTiling950::MaskType::BAND;
        fag_info.window_size_left = window_size_left;
        fag_info.window_size_right = window_size_right;
    } else {
        fag_info.maskType = FAGTiling950::MaskType::NO_MASK;
        fag_info.window_size_left = window_size_left;
        fag_info.window_size_right = window_size_right;
    }
    fag_info.deterministic = deterministic ? 1U : 0U;
    fag_info.hasUsedLengths = seqused_q_.has_value() || seqused_k_.has_value();
    // Deterministic accumulation strategy.  BN2S2 applies the opst arch35
    // column-private schedule when the shape is covered; otherwise fall back
    // to the per-round det-slot + streaming VecDTM reduction.
    fag_info.detSchedule = 0;
    if (deterministic && !is_varlen) {
        const int64_t bh = batch_size * num_heads_kv;
        const uint32_t seqTile = 128;
        const int64_t m = (q_seqlen + seqTile - 1) / seqTile;
        const int64_t n = (kv_seqlen + seqTile - 1) / seqTile;
        const int64_t group_num = num_heads / num_heads_kv;
        const fag_det_host::Selection sel =
            fag_det_host::SelectSchedule(is_causal, bh, m, n, group_num, static_cast<int64_t>(aic_num));
        if (sel.supported) {
            fag_info.detSchedule = static_cast<uint32_t>(FAGTiling950::DetSchedule::BN2S2);
        }
    }
    fag_info.batch = batch_size;
    fag_info.qSeqlen = q_seqlen;
    fag_info.qHeadNum = num_heads;
    fag_info.qkHeadDim = qk_head_dim;
    fag_info.kvSeqlen = kv_seqlen;
    fag_info.kvHeadNum = num_heads_kv;
    fag_info.vHeadDim = v_head_dim;
    fag_info.totalQ = is_varlen ? static_cast<uint64_t>(q_sizes[0]) : static_cast<uint64_t>(batch_size * q_seqlen);
    // K and V may have different unused packed tails. The common workspace
    // extent must fit both gradient outputs; longer tails are zeroed below.
    fag_info.totalKv = is_varlen ? static_cast<uint64_t>(std::min(k_sizes[0], v_sizes[0]))
                                 : static_cast<uint64_t>(batch_size * kv_seqlen);
    fag_info.aicNum = aic_num;
    fag_info.aivNum = aiv_num;

    uint64_t ub_size = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    fag_info.ubSize = ub_size;

    const auto make_input_strides = [&] {
        for (const auto& tensor : {q, k, v, out, dout}) {
            TORCH_CHECK(tensor.stride(is_varlen ? 0 : 1) >= tensor.size(-1), "mha_bwd: token rows must not overlap");
        }
        auto tensor_strides = [is_varlen](const at::Tensor& tensor) {
            return FagTensorStrides{is_varlen ? 0 : tensor.stride(0), tensor.stride(is_varlen ? 0 : 1),
                                    tensor.stride(is_varlen ? 1 : 2)};
        };
        return FagInputStrides{tensor_strides(q),    tensor_strides(k),   tensor_strides(v),
                               tensor_strides(dout), tensor_strides(out), 1};
    };
    std::optional<fag_cross::Key> cross_key;
    std::optional<FAGTiling950::FAGTilingData> host_tiling;
    FAGTiling950::MlaTilingData mla_tiling_data{};
    int32_t aicpu_state = 0;
    uint64_t aicpu_workspace = 0;
    at::Tensor tiling_device;
    if (use_aicpu) {
        fag_aicpu::Args args{};
        args.info = fag_info;
        args.inputStrides = make_input_strides();
        const auto& cq = *cu_seqlens_q_;
        const auto& ck = *cu_seqlens_k_;
        // Fresh outputs have the matching input metadata and cannot alias live tensors.
        args.directDkv =
            k_sizes[0] == v_sizes[0] &&
            (defer_gradients ? FAGTiling950::AllowsDirectDkvSchedule(fag_info)
                             : FAGTiling950::MayWriteDkvDirect(fag_info, k, v, dk, dv,
                                                               {&q, &out, &dout, &softmax_lse, &dq, &cq, &ck}));
        args.wideDvCompatible = defer_gradients || (dv.sizes() == v.sizes() && dv.dtype() == v.dtype());
        if (defer_gradients) {
            args.wideDvNonAliased = true;
        } else if (args.wideDvCompatible) {
            const at::Tensor* dependencies[] = {&q, &k, &v, &out, &dout, &softmax_lse, &dq, &dk, &cq, &ck};
            args.wideDvNonAliased = std::none_of(std::begin(dependencies), std::end(dependencies),
                                                 [&](const at::Tensor* x) { return dv.is_alias_of(*x); });
        }
        if (args.directDkv && is_causal && q.dtype() == at::kBFloat16 && batch_size >= 64 && qk_head_dim == 128 &&
            q.sizes() == k.sizes() && q.sizes() == v.sizes() && q.sizes() == out.sizes() && q.sizes() == dout.sizes() &&
            (defer_gradients || (dq.sizes() == q.sizes() && dq.dtype() == q.dtype())) && softmax_lse.dim() == 2 &&
            softmax_lse.size(0) == q.size(1) && softmax_lse.size(1) == q.size(0) && softmax_lse.dtype() == at::kFloat) {
            const at::Tensor* reads[] = {&q, &k, &v, &out, &dout, &softmax_lse, &cq, &ck};
            args.tinyVector = std::all_of(std::begin(reads), std::end(reads), [&](const at::Tensor* x) {
                return x->is_contiguous() && (defer_gradients || !dq.is_alias_of(*x));
            });
        }

        const __uint128_t rowsQ = static_cast<__uint128_t>(fag_info.totalQ) * fag_info.qHeadNum;
        const __uint128_t rowsKv = static_cast<__uint128_t>(fag_info.totalKv) * fag_info.kvHeadNum;
        const auto base = rowsQ * (fag_info.qkHeadDim + 2) * sizeof(float);
        const auto dk_workspace = rowsKv * fag_info.qkHeadDim * sizeof(float);
        const auto dv_workspace = rowsKv * fag_info.vHeadDim * sizeof(float);
        const auto full = base + dk_workspace + dv_workspace;
        TORCH_CHECK(full <= std::numeric_limits<int64_t>::max(),
                    "Ascend950 v3 bwd: invalid workspace size from tiling");
        args.baseWorkspace = static_cast<uint64_t>(base);
        args.dkWorkspace = static_cast<uint64_t>(dk_workspace);
        args.dvWorkspace = static_cast<uint64_t>(dv_workspace);

        if (asyncGeneric) {
            args.asyncGeneric = 1;
            aicpu_workspace = static_cast<uint64_t>(full);
            tiling_device =
                LaunchFagTilingProbe(args, cq, ck, seqused_q_, seqused_k_, current_stream.stream(true), nullptr);
            allocate_gradients();
        } else {
            constexpr auto status_bytes = sizeof(int32_t);
            constexpr auto status_offset = offsetof(fag_aicpu::Result, status);
            const auto allocate_status = [] {
                return at::empty({static_cast<int64_t>(status_bytes)},
                                 at::device(at::kCPU).dtype(at::kByte).pinned_memory(true));
            };
            if (reuse != nullptr) {
                const auto stream_key = current_stream.unwrap();
                if (!reuse->safe || reuse->stream != stream_key) {
                    reuse->safe = false;
                    reuse->ReleaseWorkspace();
                    auto pinned = allocate_status();
                    if (record_pinned_host(pinned)) {
                        reuse->device = at::zeros({static_cast<int64_t>(sizeof(fag_aicpu::CachedResult))},
                                                  q.options().dtype(at::kByte));
                        reuse->pinned = std::move(pinned);
                        reuse->stream = stream_key;
                        reuse->safe = true;
                    }
                }
                if (!reuse->safe) {
                    reuse = nullptr;
                } else {
                    // Until the same-stream wait completes, discard this entry on a retry.
                    reuse->safe = false;
                }
            }
            auto status_cpu = reuse ? reuse->pinned : allocate_status();
            const bool raw_status = reuse != nullptr || record_pinned_host(status_cpu);
            const auto handle = current_stream.stream(true);
            tiling_device = LaunchFagTilingProbe(args, cq, ck, seqused_q_, seqused_k_, handle, reuse);
            if (raw_status) {
                const auto status = aclrtMemcpyAsync(status_cpu.data_ptr(), status_bytes,
                                                     tiling_device.const_data_ptr<uint8_t>() + status_offset,
                                                     status_bytes, ACL_MEMCPY_DEVICE_TO_HOST, handle);
                if (defer_gradients) {
                    allocate_gradients();
                }
                current_stream.synchronize();
                TORCH_CHECK(status == ACL_SUCCESS, "Ascend950 v3 bwd: failed to copy AICPU status, ACL error ", status);
            } else {
                if (defer_gradients) {
                    allocate_gradients();
                }
                status_cpu = tiling_device.narrow(0, status_offset, status_bytes).to(at::kCPU);
            }
            std::memcpy(&aicpu_state, status_cpu.const_data_ptr(), sizeof(aicpu_state));
            if (reuse != nullptr) {
                reuse->safe = true;
                ++reuse->calls;
                reuse->hits += (aicpu_state & fag_aicpu::PLAN_CACHE_HIT) != 0;
            }
            CheckFagAicpuState(aicpu_state);
            aicpu_workspace = fag_aicpu::WorkspaceSize(args, aicpu_state);
        }
        // In non-deterministic TND the physical K/V tail boundary comes from shapes alone.
        if (static_cast<int64_t>(fag_info.totalKv) < k_sizes[0]) {
            dk.slice(0, fag_info.totalKv).zero_();
        }
        if (static_cast<int64_t>(fag_info.totalKv) < v_sizes[0]) {
            dv.slice(0, fag_info.totalKv).zero_();
        }
    } else {
        auto& fag_tiling_data = host_tiling.emplace();
        // Snapshot TND lengths together for host validation and tiling.
        std::vector<int64_t> actual_seq_q;
        std::vector<int64_t> actual_seq_kv;
        int64_t q_packed_end = 0;
        int64_t kv_packed_end = 0;
        if (is_varlen) {
            if (!host_prefix) {
                current_stream.synchronize();
            }
            TORCH_CHECK(copy_status == ACL_SUCCESS, "Ascend950 v3 bwd: failed to copy TND lengths, ACL error ",
                        copy_status);
            q_packed_end = q_lengths[batch_size];
            kv_packed_end = kv_lengths[batch_size];
            TORCH_CHECK(q_lengths[0] == 0 && kv_lengths[0] == 0, "Ascend950 v3 bwd: cu_seqlens must start at zero");
            actual_seq_q.resize(batch_size);
            actual_seq_kv.resize(batch_size);
            bool tndAllNonEmpty = true;
            for (int64_t batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
                const int64_t q_length = static_cast<int64_t>(q_lengths[batch_idx + 1]) - q_lengths[batch_idx];
                const int64_t kv_length = static_cast<int64_t>(kv_lengths[batch_idx + 1]) - kv_lengths[batch_idx];
                TORCH_CHECK(q_length >= 0 && kv_length >= 0, "Ascend950 v3 bwd: cu_seqlens must be nondecreasing");
                TORCH_CHECK(q_length <= q_seqlen && kv_length <= kv_seqlen,
                            "Ascend950 v3 bwd: an actual sequence length exceeds max_seqlen");
                actual_seq_q[batch_idx] = q_length;
                actual_seq_kv[batch_idx] = kv_length;
                tndAllNonEmpty &= q_length != 0 && kv_length != 0;
            }
            TORCH_CHECK(q_lengths[batch_size] <= static_cast<int64_t>(fag_info.totalQ) &&
                            kv_lengths[batch_size] <= static_cast<int64_t>(fag_info.totalKv),
                        "Ascend950 v3 bwd: final cu_seqlens values must not exceed packed tensor lengths");
            if (track_prefix && !host_prefix) {
                const auto& cq = *cu_seqlens_q_;
                const auto& ck = *cu_seqlens_k_;
                TORCH_CHECK(qv == cq._version() && kv == ck._version(), "TND prefix modified during snapshot");
                FagUpload::Prefix record{current_stream.unwrap(),
                                         c10::weak_intrusive_ptr<c10::TensorImpl>(cq.getIntrusivePtr()),
                                         c10::weak_intrusive_ptr<c10::TensorImpl>(ck.getIntrusivePtr()),
                                         cq.const_data_ptr(),
                                         ck.const_data_ptr(),
                                         qv,
                                         kv,
                                         batch_size};
                const size_t len = (batch_size + 1) * sizeof(int32_t);
                std::memcpy(record.values, q_lengths, len);
                std::memcpy(record.values + 3, kv_lengths, len);
                last->prefixes[last->prefix_next] = std::move(record);
                last->prefix_recent = last->prefix_next;
                last->prefix_next = (last->prefix_next + 1) % FagUpload::prefix_capacity;
                ++last->prefix_reads;
                host_prefix = true;
            }
            // A graph-local slot can replay its validated split-Q schedule.
            // track_prefix already excluded capture and checked prefix versions.
            if (track_prefix && last->graphOwned && !dq_ && !dk_ && !dv_ && !includeSoftmaxD) {
                cross_key = fag_cross::MakeKey(fag_info, q_lengths, kv_lengths, q, k, v, out, dout, softmax_lse);
                const auto& entry = last->entries[last->recent];
                if (cross_key && entry.plan.key == cross_key && entry.stream == current_stream.unwrap()) {
                    ++last->hits;
                    entry.plan.Launch(current_stream.stream(false), entry.device, dout, q, k, v, out, softmax_lse, dq,
                                      dk, dv, last->workspace);
                    c10_npu::NPUCachingAllocator::recordStream(last->workspace.storage().data_ptr(), current_stream);
                    return {dq, dk, dv};
                }
            }
            if (deterministic) {
                // Deterministic schedules can write gradients directly per active
                // tile, bypassing the full-buffer zeroed-workspace post pass.
                // Packed tails have no tiles and must still receive zero gradients.
                if (q_lengths[batch_size] < static_cast<int64_t>(fag_info.totalQ)) {
                    dq.slice(0, q_lengths[batch_size]).zero_();
                }
            }
            const int64_t kvGradEnd = deterministic ? kv_lengths[batch_size] : static_cast<int64_t>(fag_info.totalKv);
            if (kvGradEnd < k_sizes[0]) {
                dk.slice(0, kvGradEnd).zero_();
            }
            if (kvGradEnd < v_sizes[0]) {
                dv.slice(0, kvGradEnd).zero_();
            }
            for (int64_t batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
                if (used_q != nullptr) {
                    TORCH_CHECK(used_q[batch_idx] >= 0 && used_q[batch_idx] <= actual_seq_q[batch_idx],
                                "Ascend950 v3 bwd: seqused_q must lie within the allocated sequence length");
                }
                if (used_kv != nullptr) {
                    TORCH_CHECK(used_kv[batch_idx] >= 0 && used_kv[batch_idx] <= actual_seq_kv[batch_idx],
                                "Ascend950 v3 bwd: seqused_k must lie within the allocated sequence length");
                }
            }
            if (used_q != nullptr || used_kv != nullptr) {
                // Used-based trailing trim; totalQ/totalKv stay region totals.
                uint64_t tail_zero = 0;
                for (int64_t i = batch_size - 1; i >= 1; --i) {
                    const bool q_empty = used_q != nullptr ? used_q[i] <= 0 : actual_seq_q[i] <= 0;
                    const bool kv_empty = used_kv != nullptr ? used_kv[i] <= 0 : actual_seq_kv[i] <= 0;
                    if (q_empty && kv_empty) {
                        ++tail_zero;
                    } else {
                        break;
                    }
                }
                fag_info.batch -= tail_zero;
            }
            // Host per-batch lengths for the tiler (shortQ maxS1/S2, det BN2S2
            // prefix). Non-det shortQ needs these so gating is not blocked on a
            // nullptr actualSeqKv while max_seqlen alone already matches.
            if (tndAllNonEmpty) {
                fag_info.actualSeqQ = actual_seq_q.data();
                fag_info.actualSeqKv = actual_seq_kv.data();
            }
            if (deterministic && tndAllNonEmpty) {
                fag_info.detSchedule = static_cast<uint32_t>(FAGTiling950::DetSchedule::BN2S2);
            }
        }

        // Deterministic shapes must map to the BN2S2 schedule; reject here so the
        // error is precise and the legacy VecDTM layout is never reached.
        TORCH_CHECK(!deterministic || fag_info.detSchedule == static_cast<uint32_t>(FAGTiling950::DetSchedule::BN2S2),
                    "Ascend950 v3 bwd: deterministic backward requires the BN2S2 "
                    "schedule for this shape");

        const bool can_write_dkv_direct =
            !is_mla && is_varlen &&
            FAGTiling950::CanWriteDkvDirect(fag_info, actual_seq_q, kv_packed_end, k, v, dk, dv,
                                            {&q, &out, &dout, &softmax_lse, &dq, &*cu_seqlens_q_, &*cu_seqlens_k_});
        const int64_t tiling_status = FAGTiling950::GetBackwardTiling(fag_info, fag_tiling_data, can_write_dkv_direct,
                                                                      q.scalar_type() == at::kBFloat16);
        TORCH_CHECK(tiling_status == 0, "Ascend950 v3 bwd: arch35 GetFAGTilingParam failed");
        if (is_mla && !deterministic) {
            if (is_varlen) {
                // The common tiler requires nonempty regions; MLA coverage also needs
                // the original lengths after trailing empty batches were trimmed.
                fag_info.actualSeqQ = actual_seq_q.data();
                fag_info.actualSeqKv = actual_seq_kv.data();
            }
            const FAGTiling950::MlaSequenceInfo sequences{fag_info.batch, is_varlen ? actual_seq_q.data() : nullptr,
                                                          is_varlen ? actual_seq_kv.data() : nullptr, used_q, used_kv};
            uint64_t l2Bytes = 0;
            if (FAGTiling950::MlaNeedsL2Size(fag_info, sequences, fag_tiling_data)) {
                platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreMemSize(
                    platform_ascendc::CoreMemType::L2, l2Bytes);
            }
            mla_tiling_data.plan = FAGTiling950::BuildMlaPlan(fag_info, sequences, fag_tiling_data, l2Bytes);
        }
        fag_tiling_data.wideDvDirect =
            fag_tiling_data.wideDvDirect != 0 ||
            (can_write_dkv_direct && fag_tiling_data.columnPlanKind == 2U && fag_tiling_data.earlyDkvCast == 0 &&
             fag_tiling_data.skipDkvClear != 0 && dv.is_contiguous());
        if (is_varlen && !deterministic && fag_tiling_data.wideDvResident != 0 &&
            fag_tiling_data.legacyVarlenSchedule != 2U && dv.is_contiguous() && dv.sizes() == v.sizes() &&
            dv.dtype() == v.dtype()) {
            const std::initializer_list<const at::Tensor*> dvDependencies{
                &q, &k, &v, &out, &dout, &softmax_lse, &dq, &dk, &*cu_seqlens_q_, &*cu_seqlens_k_};
            fag_tiling_data.wideDvDirect = std::none_of(dvDependencies.begin(), dvDependencies.end(),
                                                        [&](const at::Tensor* x) { return dv.is_alias_of(*x); });
        }
        const bool tinyShape = is_varlen && can_write_dkv_direct && fag_tiling_data.shortBiDirUniform != 0 &&
                               fag_info.maskType == FAGTiling950::MaskType::CAUSAL && q.dtype() == at::kBFloat16 &&
                               batch_size >= 64 && q.size(-1) == 128 && q.sizes() == k.sizes() &&
                               q.sizes() == v.sizes() && q.sizes() == out.sizes() && q.sizes() == dout.sizes() &&
                               dq.sizes() == q.sizes() && actual_seq_q[0] == 3 && actual_seq_kv[0] == 3 &&
                               q_packed_end == q.size(0) && softmax_lse.dim() == 2 &&
                               softmax_lse.size(0) == q.size(1) && softmax_lse.size(1) == q.size(0);
        if (tinyShape) {
            const std::initializer_list<const at::Tensor*> reads{
                &q, &k, &v, &out, &dout, &softmax_lse, &*cu_seqlens_q_, &*cu_seqlens_k_};
            const bool dense = std::all_of(reads.begin(), reads.end(), [&](const at::Tensor* x) {
                return x->is_contiguous() && !dq.is_alias_of(*x);
            });
            fag_tiling_data.tinyVector = dense && dq.is_contiguous() && dk.is_contiguous() && dv.is_contiguous() &&
                                         dq.dtype() == q.dtype() && softmax_lse.dtype() == at::kFloat;
        }
        // A BAND window can skip every task of a KV column. Private-column
        // accumulation has no post pass for such columns, so preserve exact zeros.
        if (is_local && fag_tiling_data.detPrivDkv != 0) {
            bool hasEmptyKvColumns = !is_varlen && kv_seqlen - q_seqlen > fag_tiling_data.s1Token;
            for (int64_t b = 0; is_varlen && b < batch_size && !hasEmptyKvColumns; ++b) {
                hasEmptyKvColumns = actual_seq_kv[b] - actual_seq_q[b] > fag_tiling_data.s1Token;
            }
            if (hasEmptyKvColumns) {
                dk.zero_();
                dv.zero_();
            }
        }
        if (is_local && fag_tiling_data.dqPostAbsorb != 0) {
            dq.zero_();
        }
        FAGTiling950::ConfigureDetStores(fag_tiling_data, fag_info, has_softcap, q, k, v, out, dout, softmax_lse, dq,
                                         dk, dv, is_varlen ? &*cu_seqlens_q_ : nullptr,
                                         is_varlen ? &*cu_seqlens_k_ : nullptr);
        fag_tiling_data.inputStrides = make_input_strides();
        FAGTiling950::PlanDenseBackward(fag_tiling_data, fag_info, is_varlen ? actual_seq_q.data() : nullptr,
                                        is_varlen ? actual_seq_kv.data() : nullptr);
        // Deterministic backward requires the BN2S2 schedule.
        if (deterministic) {
            TORCH_CHECK(FAGTiling950::HeadOwned(fag_tiling_data) ||
                            fag_tiling_data.detSchedule == static_cast<uint32_t>(FAGTiling950::DetSchedule::BN2S2),
                        "Ascend950 v3 bwd: deterministic backward requires the BN2S2 "
                        "schedule for this shape");
        }
    }

    // Bounded per-thread immutable uploads. Never reuse across streams or during graph capture.
    // Compare the complete validated plan, including strides, scale and CPU prefix data.
    bool remember = false;
    bool dense_queued = false;
    at::Tensor tiling_cpu;
    bool raw_tiling_copy = false;
    if (host_tiling) {
        const auto& fag_tiling_data = *host_tiling;
        if (is_mla) {
            mla_tiling_data.common = fag_tiling_data;
        }
        const void* data =
            is_mla ? static_cast<const void*>(&mla_tiling_data) : static_cast<const void*>(&fag_tiling_data);
        const int64_t bytes = is_mla ? sizeof(mla_tiling_data) : sizeof(fag_tiling_data);
        // Pack aligned, leading-zero-free device prefixes into the same H2D copy.
        const int64_t prefix_offset = (bytes + prefix_stride - 1) / prefix_stride * prefix_stride;
        const int64_t upload_bytes = host_prefix ? prefix_offset + 2 * prefix_stride : bytes;
        aclmdlRICaptureStatus capture{};
        aclmdlRI model{};
        // Native dense BSND reuses the validated tiling upload on every call,
        // including square D512 shapes that are outside the long-query gate.
        const bool dense_native = last != nullptr && !is_varlen && !is_bnsd && !is_mla && !deterministic &&
                                  !seqused_q_ && !seqused_k_ && !has_softcap && !dq_ && !dk_ && !dv_;
        const bool eligible =
            dense_native ||
            ((eligible_device || host_prefix || (!is_varlen && !is_bnsd)) && !deterministic && !seqused_q_ &&
             !seqused_k_ && !has_softcap &&
             (longQuery || (qk_head_dim == 128 && v_head_dim == 128 && num_heads == 8 && q_seqlen <= 2056) ||
              (is_mla && num_heads == 96 && num_heads_kv == 1 && batch_size == 1 && kv_seqlen <= 384)));
        const bool reusable = last != nullptr && eligible &&
                              aclmdlRICaptureGetInfo(current_stream.stream(false), &capture, &model) == ACL_SUCCESS &&
                              capture == ACL_MODEL_RI_CAPTURE_STATUS_NONE;
        if (reusable) {
            const size_t prefix_bytes = batch_size * sizeof(int32_t);
            for (size_t pos = 0; pos < FagUpload::capacity; ++pos) {
                const size_t idx = (last->recent + pos) % FagUpload::capacity;
                const auto& entry = last->entries[idx];
                if (!entry.stream || *entry.stream != current_stream.unwrap() ||
                    entry.host.nbytes() != static_cast<size_t>(upload_bytes)) {
                    continue;
                }
                const auto* previous = entry.host.const_data_ptr<uint8_t>();
                if (std::memcmp(previous, data, bytes) != 0 ||
                    (host_prefix &&
                     (std::memcmp(previous + prefix_offset, q_lengths + 1, prefix_bytes) != 0 ||
                      std::memcmp(previous + prefix_offset + prefix_stride, kv_lengths + 1, prefix_bytes) != 0))) {
                    continue;
                }
                tiling_device = entry.device;
                last->recent = idx;
                ++last->hits;
                dense_queued = dense_native;
                break;
            }
        }
        if (!tiling_device.defined()) {
            tiling_cpu = at::empty({upload_bytes}, at::device(at::kCPU).dtype(at::kByte).pinned_memory(true));
            std::memcpy(tiling_cpu.data_ptr<uint8_t>(), data, bytes);
            if (host_prefix) {
                auto* buf = tiling_cpu.data_ptr<uint8_t>();
                std::memset(buf + bytes, 0, upload_bytes - bytes);
                std::memcpy(buf + prefix_offset, q_lengths + 1, batch_size * sizeof(int32_t));
                std::memcpy(buf + prefix_offset + prefix_stride, kv_lengths + 1, batch_size * sizeof(int32_t));
            }
            raw_tiling_copy = (is_varlen || reusable) && record_pinned_host(tiling_cpu);
            tiling_device = raw_tiling_copy ? at::empty(tiling_cpu.sizes(), q.options().dtype(at::kByte))
                                            : tiling_cpu.to(q.device(), at::kByte, /*non_blocking=*/true);
            remember = reusable && raw_tiling_copy;
        }
    }

    // ============================================================
    // FAG workspace (device)
    // ============================================================
    const uint64_t workspace_size = use_aicpu ? aicpu_workspace : host_tiling->workspaceSize;
    TORCH_CHECK(workspace_size > 0 && workspace_size <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "Ascend950 v3 bwd: invalid workspace size from tiling");
    TORCH_CHECK(workspace_size % sizeof(float) == 0 && (use_aicpu || host_tiling->deltaOffset % sizeof(float) == 0),
                "Ascend950 v3 bwd: FP32 workspace offsets must be aligned");
    if (deterministic && !FAGTiling950::HeadOwned(*host_tiling)) {
        const auto& fag_tiling_data = *host_tiling;
        if (fag_tiling_data.detSchedule == static_cast<uint32_t>(FAGTiling950::DetSchedule::BN2S2)) {
            if (fag_tiling_data.detPrivDkv != 0) {
                TORCH_CHECK(fag_tiling_data.dqOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                                fag_tiling_data.dkPrivOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                                fag_tiling_data.dvPrivOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                                fag_tiling_data.dvPrivOffset < workspace_size,
                            "Ascend950 v3 bwd: deterministic BN2S2 private workspace "
                            "offsets must be 512B-aligned and inside the workspace");
            } else {
                TORCH_CHECK(fag_tiling_data.dqOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                                fag_tiling_data.dkOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                                fag_tiling_data.dvOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                                fag_tiling_data.deltaOffset < workspace_size,
                            "Ascend950 v3 bwd: deterministic BN2S2 shared workspace "
                            "offsets must be 512B-aligned and inside the workspace");
            }
        } else {
            TORCH_CHECK(fag_tiling_data.dqDetOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                            fag_tiling_data.dkDetOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                            fag_tiling_data.dvDetOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                            fag_tiling_data.dvDetOffset < workspace_size,
                        "Ascend950 v3 bwd: deterministic det workspace offsets must be "
                        "512B-aligned and inside the workspace");
        }
    }
    const auto workspace_elements = static_cast<int64_t>(workspace_size / sizeof(float));
    const auto allocate_workspace = [&] { return at::empty({workspace_elements}, q.options().dtype(at::kFloat)); };
    at::Tensor workspace;
    if (use_aicpu && reuse != nullptr) {
        constexpr uint64_t MAX_CACHED_WORKSPACE = 64 * 1024 * 1024;
        const bool cacheable_workspace = qk_head_dim <= 256 && v_head_dim <= 256 && fag_info.totalQ <= 8192 &&
                                         fag_info.totalKv <= 8192 && workspace_size <= MAX_CACHED_WORKSPACE;
        if (cacheable_workspace && (aicpu_state & fag_aicpu::PLAN_CACHE_HIT) != 0) {
            if (!reuse->workspace.defined() || reuse->workspace_bytes != workspace_size) {
                reuse->ReleaseWorkspace();
                if (reuse->ReserveWorkspace(workspace_size)) {
                    try {
                        reuse->workspace = allocate_workspace();
                        c10_npu::NPUCachingAllocator::recordStream(reuse->workspace.storage().data_ptr(),
                                                                   current_stream);
                    } catch (...) {
                        reuse->ReleaseWorkspace();
                        throw;
                    }
                }
            }
            workspace = reuse->workspace;
        } else {
            reuse->ReleaseWorkspace();
        }
    }
    if (!workspace.defined()) {
        workspace = allocate_workspace();
    }

    auto ptr = [](const at::Tensor& tensor) { return static_cast<uint8_t*>(tensor.data_ptr()); };
    // Arch35 FAG device ABI: cumulative lengths have B entries and do not
    // include the leading zero.
    at::Tensor cu_q_device;
    at::Tensor cu_k_device;
    uint8_t* cu_q = nullptr;
    uint8_t* cu_k = nullptr;
    if (host_prefix) {
        cu_q = ptr(tiling_device) + tiling_device.nbytes() - 2 * prefix_stride;
        cu_k = cu_q + prefix_stride;
    } else if (is_varlen) {
        cu_q_device = cu_seqlens_q_->contiguous();
        cu_k_device = cu_seqlens_q_->is_same(*cu_seqlens_k_) ? cu_q_device : cu_seqlens_k_->contiguous();
        cu_q = reinterpret_cast<uint8_t*>(cu_q_device.data_ptr<int32_t>() + 1);
        cu_k = reinterpret_cast<uint8_t*>(cu_k_device.data_ptr<int32_t>() + 1);
    }
    uint8_t* seq_used_q = nullptr;
    uint8_t* seq_used_k = nullptr;
    if (seqused_q_.has_value()) {
        seq_used_q = ptr(seqused_q_.value());
    }
    if (seqused_k_.has_value()) {
        seq_used_k = ptr(seqused_k_.value());
    }

    // Causal/band: cached on-device 256x256 compressed triu (epilogue RowMajor).
    at::Tensor mask_npu_tensor;
    uint8_t* mask = nullptr;
    if (has_attn_mask) {
        mask_npu_tensor = MakeDeviceTriuMask(/*dim=*/256);
        mask = ptr(mask_npu_tensor);
        c10_npu::NPUCachingAllocator::recordStream(mask_npu_tensor.storage().data_ptr(), current_stream);
    }

    // Queue the packed TND kernel behind earlier PyTorch work. Direct ACL
    // copies and the generic launch still require flushing that queue first.
    const bool queued =
        (host_prefix && longQuery && last && (!track_prefix || last->graphOwned) && !raw_tiling_copy) || dense_queued;
    const auto stream = current_stream.stream(!queued);
    if (raw_tiling_copy) {
        const size_t bytes = tiling_cpu.nbytes();
        const aclError status = aclrtMemcpyAsync(tiling_device.data_ptr(), bytes, tiling_cpu.const_data_ptr(), bytes,
                                                 ACL_MEMCPY_HOST_TO_DEVICE, stream);
        TORCH_CHECK(status == ACL_SUCCESS, "Ascend950 v3 bwd: failed to copy TND tiling, ACL error ", status);
    }

    if (remember) {
        // record_pinned_host already covers the H2D source. Register the device
        // storage before publishing it. Hits are restricted to this same stream,
        // including when a ring overwrite or thread exit drops the last reference.
        c10_npu::NPUCachingAllocator::recordStream(tiling_device.storage().data_ptr(), current_stream);
        last->entries[last->next] = {current_stream.unwrap(), tiling_cpu, tiling_device,
                                     fag_cross::Plan::ForUpload(cross_key, *host_tiling)};
        last->recent = last->next;
        last->next = (last->next + 1) % FagUpload::capacity;
        ++last->uploads;
        if (last->graphOwned && last->entries[last->recent].plan.key && cu_seqlens_q_ && cu_seqlens_k_) {
            last->crossStream = current_stream.unwrap();
            last->crossDevice = tiling_device;
            last->crossPlan = last->entries[last->recent].plan;
            last->crossQv = cu_seqlens_q_->_version();
            last->crossKv = cu_seqlens_k_->_version();
            last->crossQp = cu_seqlens_q_->const_data_ptr();
            last->crossKp = cu_seqlens_k_->const_data_ptr();
        }
    }

    // The deterministic BN2S2 tiling trims idle cores for small shapes
    // (fag_tiling.cpp): every launched core pays the deterministic prologue
    // and the per-round grid barrier, so launch exactly what the tiling asks
    // for.  Non-deterministic paths keep usedCoreNum == aic_num.
    const uint32_t host_cores = host_tiling ? host_tiling->usedCoreNum : 0;
    const uint32_t launch_cores = host_cores > 0 && host_cores <= aic_num ? host_cores : aic_num;
    // shortQ/shortBiDir use the single-vector handshake.
    const bool launch_single_vec = use_aicpu ? (aicpu_state & fag_aicpu::PLAN_SINGLE_VEC) != 0
                                             : (host_tiling->shortQ != 0 || host_tiling->shortBiDir != 0);
    const uint32_t column_plan_kind =
        is_mla ? 0U : (use_aicpu ? aicpu_state & fag_aicpu::PLAN_KIND_MASK : host_tiling->columnPlanKind);
    const bool d512_partial = use_aicpu ? (aicpu_state & fag_aicpu::PLAN_D512) != 0 : host_tiling->d512Partial != 0;

    auto launch_args = fag_d512::MakeD512PartialArgs(stream, launch_cores, dout, q, k, v, out, mask, softmax_lse, cu_q,
                                                     cu_k, seq_used_q, seq_used_k, dq, dk, dv, workspace, tiling_device,
                                                     q.dtype() == at::kBFloat16, static_cast<uint32_t>(fag_info.layout),
                                                     has_attn_mask, has_softcap);
    if (is_mla) {
        launch_args.mlaEnableDenseOpt = mla_tiling_data.plan.enableDenseOpt != 0;
        launch_args.mlaEnableTilePost = mla_tiling_data.plan.enableTilePost != 0;
    }
    if (host_tiling && !deterministic) {
        launch_args.denseHalfDim = FAGTiling950::DenseHalfDim(*host_tiling);
    }
    if (deterministic && host_tiling) {
        FAGTiling950::ConfigureDetColumns(launch_args, *host_tiling, launch_single_vec, q);
    }
    // All backward families (planned / general / MLA) dispatch through the
    // dtype-agnostic ASC entry in fag_bwd_dispatch_entry.cpp (the autogen
    // ASC TUs provide the per-dtype instantiations it references); the d512
    // kernel keeps its own boundary. Host TUs never name the ASC dtype
    // types (unavailable to the host frontend for torch >= 2.14 builds).
    const bool is_bf16 = q.dtype() == at::kBFloat16;
    fa_profile::TensorInfo profile{
        FA_DFX_IN(dout, q, k, v, out, mask_npu_tensor, softmax_lse, cu_q_device, cu_k_device, seqused_q_, seqused_k_),
        FA_DFX_OUT(dq, dk, dv)};
    // The submission may outlive this frame. Capture launch arguments by
    // value, including ownership of the private metadata and scratch storage.
    auto launch = [=] {
        if (d512_partial) {
            TORCH_CHECK(!deterministic, "Ascend950 v3 bwd: d512Partial requires non-deterministic path");
            launch_fag_d512_partial(launch_args);
        } else {
            fag_bwd::launch_fag_backward_950(launch_args, column_plan_kind, is_mla, deterministic, launch_single_vec,
                                             is_bf16);
        }
    };
    if (queued) {
        fa_profile::RunAiCore("ascendc_fag_tnd", stream, launch_cores, std::move(profile),
                              [launch, workspace, tiling_device] { launch(); });
    } else {
        fa_profile::LaunchAiCore(stream, launch_cores, profile, launch);
    }

    if (asyncGeneric) {
        constexpr auto offset = offsetof(fag_aicpu::Result, status);
        static_assert(offset % sizeof(int32_t) == 0);
        return {dq, dk, dv, tiling_device.narrow(0, offset, sizeof(int32_t)).view(at::kInt)};
    }
    if (!includeSoftmaxD) {
        return {dq, dk, dv};
    }
    at::Tensor softmax_d = is_varlen ? at::empty({num_heads, q.size(0)}, q.options().dtype(at::kFloat))
                                     : at::empty({batch_size, num_heads, q_seqlen}, q.options().dtype(at::kFloat));

    return {dq, dk, dv, softmax_d};
}

// Explicit, forward-compatible asynchronous error contract. Check the fourth
// result at the consumer boundary; outputs are undefined for non-ready plans.
static std::vector<at::Tensor> fag_async_tnd(at::Tensor dout, at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor out,
                                             at::Tensor lse, at::Tensor cq, at::Tensor ck, int64_t maxQ, int64_t maxK,
                                             double scale)
{
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && q.device().type() == c10::DeviceType::PrivateUse1 &&
                    cq.dim() == 1 && ck.dim() == 1 && cq.numel() >= 2 && cq.numel() <= 3 && maxQ >= 1024 &&
                    maxQ <= 2056 && maxK == maxQ && std::isfinite(scale),
                "invalid async TND inputs");
    return mha_bwd<true>(dout, q, k, v, out, lse, std::nullopt, std::nullopt, std::nullopt, cq, ck, std::nullopt,
                         std::nullopt, maxQ, maxK, scale, false, -1, -1, 0., false, 0, 0, nullptr, false, nullptr);
}
