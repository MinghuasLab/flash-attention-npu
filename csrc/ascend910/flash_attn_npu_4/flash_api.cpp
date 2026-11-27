// Copyright (c) 2026, Minghua Shen.

#include "../../profiling/fa_aicpu_profile.hpp"
#include "../../profiling/fa_dispatch_profile.hpp"
#include <torch/extension.h>
#include "../attention_window.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <unordered_map>

// mha_fwd_kvcache.cpp (SplitFuse::FAInfer) and fag_kernel.cpp (FAGGeneral) are
// compiled separately in the autogen dispatch TUs; flash_api.cpp only needs
// FAInferTilingData (tilingdata.h), the FaiKenel enum (kernel_common.hpp),
// the fa_split host helper, and FAG tiling (fag_tiling.cpp) for mha_bwd.
#include "tilingdata.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "acl/acl.h"
#include "runtime/rt_ffts.h"
// kernel_operator.h (AscendC) defines GM_ADDR; catlass/catlass.hpp defines the
// Catlass namespace / CATLASS_DEVICE. Both were formerly pulled in transitively
// by mha_fwd_kvcache.cpp, now compiled separately, so include
// them explicitly here, before kernel_common.hpp.
// Host build: kernel_operator.h is ASC-frontend-only; this extension's host_compat.hpp
// (force-included) provides GM_ADDR and friends instead.
#if defined(__CCE__)
#include "kernel_operator.h"
#endif
#include "catlass/catlass.hpp"
#include "kernel_common.hpp"
#include "tiling/platform/platform_ascendc.h"

// mha_fwd_kvcache.cpp used to carry these using-directives
// into this TU; restore them so unqualified KernelCommon constants resolve.
using namespace Catlass;
using namespace KernelCommon;
using fa_window::NormalizeAttentionWindow;

#include "fa_metadata_args.h"
#include "device_triu_mask.h"
#include "fa_split.h"
#include "fwd_dispatch.hpp"
#include "fag_tiling.cpp"
#include "bwd_dispatch.hpp"
#include "combine_dispatch.hpp"
#include <cmath>

#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

// The AICPU metadata / write-runtime kernels are launched from
// aicpu_launch.cpp (ASC TU); flash_api.cpp is a host TU and must not use ASC
// launch syntax.
#include "aicpu_launch.hpp"

// Host-side implementation of the torch-free OpCommand bridge declared in
// the kernel-side dispatch headers; the v4 backward dispatch TUs (ASC) call
// it.
namespace fa_bridge {
// Host-side mirror of the ASC-side pin: both toolchains compile against the
// same libstdc++, so the std::function the ASC TUs build must have the same
// size on the host side; a divergence fails the build instead of the callback.
static_assert(sizeof(std::function<int()>) == 32, "cross-frontend std::function ABI");
void run_op_api_v2(const char* op_name, const std::function<int()>& func)
{
    fa_profile::DispatchProfile::RunOpApiV2(op_name, func);
}
} // namespace fa_bridge

#define ACL_CHECK(expr) TORCH_CHECK((expr) == ACL_SUCCESS, #expr " failed")

template <typename Writer>
static at::Tensor GetSchedulerMetadataImpl(FAMetadataArgs args, const at::Tensor& seqlensK,
                                           const std::optional<at::Tensor>& seqlensQ, Writer&& write)
{
    const int64_t bytes = static_cast<int64_t>(fa_metadata::MetadataBytes(false));
    at::Tensor meta = at::empty({bytes}, at::device(at::kPrivateUse1).dtype(at::kByte));
    args.metaOutAddr = reinterpret_cast<uint64_t>(meta.data_ptr());

    c10_npu::NPUStream currentStream = c10_npu::getCurrentNPUStream();
    aclrtStream curHandle = currentStream.stream(false);

    // Submit on the caller's stream so metadata is ordered relative to inputs and
    // same-stream consumers. Cross-stream consumers require an explicit dependency.
    FAMetadataArgs metaArgs = args;
    fa_profile::TensorInfo profile("910/FA4/ComputeFAMetadataV4",
                                   {{"seqused_k", &seqlensK}, {"seqlens_q", fa_profile::Tensor(seqlensQ)}}, {&meta},
                                   write);
    auto metadata_task = [curHandle, metaArgs, profile = std::move(profile)]() mutable -> int {
        fa_profile::LaunchAicpuWithProfile(
            profile, [&] { fa_aicpu::fa_metadata_v4_launch(&metaArgs, sizeof(metaArgs), curHandle); });
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_metadata", metadata_task);

    c10_npu::NPUCachingAllocator::recordStream(meta.storage().data_ptr(), currentStream);
    c10_npu::NPUCachingAllocator::recordStream(seqlensK.storage().data_ptr(), currentStream);
    if (seqlensQ.has_value()) {
        c10_npu::NPUCachingAllocator::recordStream(seqlensQ->storage().data_ptr(), currentStream);
    }
    return meta;
}

// MLA absorbed decode: 1 q token/seq, 1 KV head, latent v=512, rope=64;
// paged KV, windows and causal masks keep the generic FAInfer path.
inline bool IsMlaDecodeGemvShape(bool has_q_v, int64_t num_heads, int64_t num_heads_k, int64_t head_size_og,
                                 int64_t head_size_v, bool paged_KV, bool is_local, bool is_causal, int64_t seqlen_q)
{
    return has_q_v && num_heads <= 32 && num_heads_k == 1 && head_size_v == 512 && head_size_og + head_size_v == 576 &&
           !paged_KV && !is_local && !is_causal && seqlen_q == 1;
}

std::vector<at::Tensor> mha_fwd(
    at::Tensor q, // (b, s_q, h, d) or (total_q, h, d) if there is cu_seqlens_q
    at::Tensor
        k, // (b_k, s_k, h_k, d) or (total_k, h_k, d) if there is cu_seqlens_k or (num_pages, page_size, h_k, d) if there is page_table.
    at::Tensor
        v, // (b_k, s_k, h_k, dv) or (total_k, h_k, dv) if there is cu_seqlens_k or (num_pages, page_size, h_k, dv) if there is page_table.
    std::optional<at::Tensor> q_v_,          // (b, s_q, h, dv) or (total_q_new, h, dv) if there is cu_seqlens_q
    std::optional<at::Tensor> out_,          // (b, s_q, h, dv) or (total_q, h, dv) if there is cu_seqlens_q
    std::optional<at::Tensor> cu_seqlens_q_, // b+1
    std::optional<at::Tensor> cu_seqlens_k_, // b+1
    std::optional<at::Tensor>
        seqused_q_, // b. If given, only this many elements of each batch element's queries and outputs are used.
    std::optional<at::Tensor> seqused_k_, // b. If given, only this many elements of each batch element's keys are used.
    std::optional<int64_t> max_seqlen_q_,
    // TODO: check if we need max_seqlen_k
    std::optional<int64_t> max_seqlen_k_, std::optional<int64_t> min_seqlen_k_,
    std::optional<at::Tensor> page_table_, // (b_k, max_num_pages_per_seq)
    std::optional<at::Tensor> gather_kv_indices_, std::optional<float> softmax_scale_, bool is_causal,
    int64_t window_size_left, int64_t window_size_right, float softcap, int64_t num_splits,
    std::optional<bool> pack_gqa_, std::optional<at::Tensor> learnable_sink_,
    std::optional<at::Tensor> scheduler_metadata_, int64_t sm_margin, int64_t layout)
{
    const c10::OptionalDeviceGuard device_guard(device_of(q));
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);
    auto hostStart = std::chrono::steady_clock::now();

    auto q_dtype = q.dtype();
    bool is_bf16 = q_dtype == torch::kBFloat16;
    bool is_fp16 = q_dtype == torch::kFloat16;
    TORCH_CHECK(is_bf16 || is_fp16, "FlashAttention only supports FP16 and BF16 data types");
    TORCH_CHECK(k.dtype() == q_dtype, "query and key must have the same dtype");
    TORCH_CHECK(v.dtype() == q_dtype, "query and value must have the same dtype");

    TORCH_CHECK(q.stride(-1) == 1, "Input tensor q must have contiguous last dimension");
    TORCH_CHECK(k.stride(-1) == 1, "Input tensor k must have contiguous last dimension");
    TORCH_CHECK(v.stride(-1) == 1, "Input tensor v must have contiguous last dimension");
    uint32_t blockDim = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t launchBlockDim = blockDim;
    at::Tensor seqlens_k, block_table, out;

    at::Tensor cu_seqlens_q, cu_seqlens_k;

    const bool paged_KV = page_table_.has_value();
    const bool is_varlen_q = cu_seqlens_q_.has_value();
    const bool is_varlen_kv = cu_seqlens_k_.has_value();

    // FA4 uses fixed packed strides for Q and for dense K/V. The Python
    // interface follows FIA and materializes unsupported views, while these
    // checks protect direct callers from silent misaddressing.
    TORCH_CHECK(q.is_contiguous(), "Input tensor q must be contiguous because FA4 uses packed Q strides");
    if (!paged_KV) {
        TORCH_CHECK(k.is_contiguous(), "Dense key tensor must be contiguous because FA4 uses packed KV strides");
        TORCH_CHECK(v.is_contiguous(), "Dense value tensor must be contiguous because FA4 uses packed KV strides");
    }

    if (paged_KV) {
        auto page_table = page_table_.value();
        TORCH_CHECK(page_table.dtype() == torch::kInt32, "page_table must have dtype int32");
        TORCH_CHECK(page_table.stride(-1) == 1, "page_table must have contiguous last dimension");
    }

    if (is_varlen_q) {
        cu_seqlens_q = cu_seqlens_q_.value();
        CHECK_CONTIGUOUS(cu_seqlens_q);
        TORCH_CHECK(cu_seqlens_q.dtype() == torch::kInt32, "cu_seqlens_q must have dtype int32");
        TORCH_CHECK(max_seqlen_q_.has_value(), "max_seqlen_q must be provided if cu_seqlens_q is provided");
        TORCH_CHECK(q.dim() == 3, "q must be 3-dimensional; got ", q.dim(), " dimensions");
        TORCH_CHECK(cu_seqlens_q.numel() > 1, "batch size must be positive");
        // total_q == 0 with max_seqlen_q == 0 is the paged TND fast path below.
        // A nonzero declared max length with an empty packed query is inconsistent.
        TORCH_CHECK(!(q.size(0) == 0 && max_seqlen_q_.value() > 0),
                    "total_q must be positive (q must contain at least one query token)");
    }

    if (is_varlen_kv) {
        cu_seqlens_k = cu_seqlens_k_.value();
        CHECK_CONTIGUOUS(cu_seqlens_k);
        TORCH_CHECK(cu_seqlens_k.dtype() == torch::kInt32, "cu_seqlens_k must have dtype int32");
        TORCH_CHECK(!paged_KV, "If cu_seqlens_k is passed in, then paged table is not supported");
    }

    if (seqused_k_.has_value()) {
        seqlens_k = seqused_k_.value();
        TORCH_CHECK(seqlens_k.dtype() == torch::kInt32, "seqused_k must have dtype int32");
    }

    TORCH_CHECK(num_splits >= 0 && num_splits <= static_cast<int64_t>(blockDim),
                "NPU FlashAttention supports num_splits in [0, ", blockDim,
                "] (0 = auto; upper bound = number of AI cores). ");
    TORCH_CHECK(!pack_gqa_.has_value() || !pack_gqa_.value(), "NPU FlashAttention does not support pack_gqa");
    TORCH_CHECK(!min_seqlen_k_.has_value(), "NPU FlashAttention does not support min_seqlen_k");
    TORCH_CHECK(!gather_kv_indices_.has_value(), "NPU FlashAttention does not support gather_kv_indices");

    // Input layout (Q/K/V share one layout): 0 = TND (varlen packed),
    // 1 = BSND, 2 = BNSD. TND is exactly the cu_seqlens_q (varlen-q) form, and
    // varlen-q is only supported with TND.
    TORCH_CHECK(layout >= 0 && layout <= 2, "layout must be 0 (TND), 1 (BSND) or 2 (BNSD)");
    const bool is_tnd_layout = (layout == 0);
    const bool is_bnsd_layout = (layout == 2);
    if (is_bnsd_layout) {
        TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                    "layout 2 (BNSD) requires rank-4 q, k, v of shape (batch, heads, seqlen, dim)");
        TORCH_CHECK(!paged_KV, "layout 2 (BNSD) does not support paged KV cache");
        TORCH_CHECK(!is_varlen_kv, "layout 2 (BNSD) does not support cu_seqlens_k");
    }

    if (is_varlen_kv) {
        cu_seqlens_k = cu_seqlens_k_.value();
        TORCH_CHECK(!paged_KV, "If cu_seqlens_k is passed in, then paged table is not supported");
    }
    if (paged_KV) {
        block_table = page_table_.value();
    }
    // MLA: v head dim differs from q/k; prefill q/k=(..,192) v=(..,128);
    // absorbed decode q=(..,64) q_v=(..,512) k=(..,64) v=(..,512); else equal.
    const bool has_q_v = q_v_.has_value();
    int head_size_v = static_cast<int>(v.size(-1));
    if (has_q_v) {
        const at::Tensor& q_v = q_v_.value();
        TORCH_CHECK(q_v.dtype() == q_dtype, "q_v must have the same dtype as q");
        TORCH_CHECK(q_v.is_contiguous(), "Input tensor q_v must be contiguous because FA4 uses packed Qv strides");
        TORCH_CHECK(q_v.size(-1) == v.size(-1),
                    "q_v and v must share the same last (latent) dimension; got q_v=", q_v.size(-1),
                    " and v=", v.size(-1));
        head_size_v = static_cast<int>(q_v.size(-1));
    }
    // MLA is selected from the shape signature: an explicit q_v tensor, or a
    // value head dim that differs from the query/key head dim.
    const bool is_mla = has_q_v || (q.size(-1) != v.size(-1));
    if (is_mla) {
        TORCH_CHECK(!has_q_v || q.size(-1) <= 256, "MLA absorbed decode requires a query head dim <= 256");
        TORCH_CHECK(head_size_v >= 1 && head_size_v <= 512, "MLA value head dimension must be in [1, 512]; got ",
                    head_size_v);
    }
    if (out_.has_value()) {
        out = out_.value();
        TORCH_CHECK(out.dtype() == q_dtype, "output must have the same dtype as inputs");
        TORCH_CHECK(out.is_contiguous(), "Output tensor must be contiguous because FA4 uses packed output strides");
    } else if (is_bnsd_layout) {
        // BNSD (B,H,S,D) input: the kernel reads BNSD but writes contiguous BSND, so
        // allocate the output as (B, S, H, dv) instead of empty_like(q) == (B,H,S,D).
        // Precede the MLA branch: an MLA BNSD q is (B,H,S,dq), so q.sizes()
        // would give wrong dv; MLA's dv is head_size_v (equal for non-MLA).
        out = torch::empty({q.size(0), q.size(2), q.size(1), static_cast<int64_t>(head_size_v)}, q.options());
    } else if (is_mla) {
        // MLA output uses the value (latent) head dim, which differs from q's.
        // Keep q's rank/layout: BSND (B,S,H,dv) and packed TND (total,H,dv).
        auto out_sizes = q.sizes().vec();
        out_sizes.back() = head_size_v;
        out = torch::empty(out_sizes, q.options());
    } else {
        out = torch::empty_like(q);
    }
    const auto sizes = q.sizes();

    int batch_size = 0;
    int seqlen_q = 0;
    int num_heads = 0;
    int head_size_og = 0;
    if (is_varlen_q) {
        batch_size = cu_seqlens_q.size(0) - 1;
        seqlen_q = static_cast<int>(max_seqlen_q_.value());
        num_heads = sizes[1];
        head_size_og = sizes[2];
    } else if (is_bnsd_layout) {
        // BNSD: (batch, heads, seqlen, dim)
        batch_size = sizes[0];
        num_heads = sizes[1];
        seqlen_q = sizes[2];
        head_size_og = sizes[3];
    } else {
        batch_size = sizes[0];
        seqlen_q = sizes[1];
        num_heads = sizes[2];
        head_size_og = sizes[3];
    }
    const float softmax_scale = softmax_scale_.has_value() ? static_cast<float>(softmax_scale_.value())
                                                           : 1.0f / std::sqrt(static_cast<float>(head_size_og));
    if (paged_KV) {
        TORCH_CHECK(k.dim() == 4 && v.dim() == 4,
                    "paged KV cache must have shape (num_pages, page_size, num_heads, head_dim)");
        TORCH_CHECK(k.size(0) == v.size(0) && k.size(1) == v.size(1) && k.size(2) == v.size(2),
                    "paged key/value caches must have matching page, page-size, and head dimensions");
        const int64_t keyPageElements = k.size(1) * k.size(2) * k.size(3);
        const int64_t valuePageElements = v.size(1) * v.size(2) * v.size(3);
        const bool keyBBND = k.stride(1) == k.size(2) * k.size(3) && k.stride(2) == k.size(3) && k.stride(3) == 1;
        const bool valueBBND = v.stride(1) == v.size(2) * v.size(3) && v.stride(2) == v.size(3) && v.stride(3) == 1;
        const bool keyBNBD = k.stride(1) == k.size(3) && k.stride(2) == k.size(1) * k.size(3) && k.stride(3) == 1;
        const bool valueBNBD = v.stride(1) == v.size(3) && v.stride(2) == v.size(1) * v.size(3) && v.stride(3) == 1;
        TORCH_CHECK((keyBBND && valueBBND) || (keyBNBD && valueBNBD),
                    "paged key/value caches must use the same BBND or BNBD inner layout; only dimension 0 may "
                    "otherwise be non-contiguous");
        TORCH_CHECK(k.size(0) <= 1 || k.stride(0) >= keyPageElements,
                    "paged key cache first-axis stride must not overlap physical pages");
        TORCH_CHECK(v.size(0) <= 1 || v.stride(0) >= valuePageElements,
                    "paged value cache first-axis stride must not overlap physical pages");
    }
    const int max_num_blocks_per_seq = !paged_KV ? 0 : block_table.size(1);
    const int num_blocks = !paged_KV ? 0 : k.size(0);
    const int page_block_size = !paged_KV ? 128 : k.size(1);
    // BNSD k is (batch, heads, seqlen, dim) -> heads at dim 1; varlen k is
    // (total, heads, dim) -> heads at dim 1; BSND k is (batch, seqlen, heads, dim)
    // -> heads at dim 2.
    const int num_heads_k = (is_bnsd_layout || k.dim() == 3) ? k.size(1) : k.size(2);
    TORCH_CHECK(batch_size > 0, "batch size must be positive");
    // head dim 512 routes to the head-dim-split layout; Q rank and page_table
    // select TND/BSND and paged/dense, so neither is restricted.
    if (head_size_og > 256) {
        TORCH_CHECK(head_size_og == 512, "FlashAttention only supports head dimension at most 256, or exactly 512");
    } else {
        TORCH_CHECK(head_size_og >= 1, "head dimension must be positive");
    }
    TORCH_CHECK(num_heads % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");

    at::Tensor learnable_sink_hold;
    uint8_t* sinkDevice = nullptr;
    if (learnable_sink_.has_value()) {
        learnable_sink_hold = learnable_sink_.value();
        TORCH_CHECK(learnable_sink_hold.device() == q.device(), "learnable_sink must be on the same device as query");
        TORCH_CHECK(learnable_sink_hold.dtype() == torch::kBFloat16, "learnable_sink must be bfloat16");
        TORCH_CHECK(learnable_sink_hold.dim() == 1 && learnable_sink_hold.size(0) == num_heads,
                    "learnable_sink must have shape (num_heads,), got ", learnable_sink_hold.sizes());
        TORCH_CHECK(learnable_sink_hold.stride(0) == 1, "learnable_sink must be contiguous");
        sinkDevice = static_cast<uint8_t*>(learnable_sink_hold.data_ptr());
    }

    // If seqused_k_ was not provided, derive seqlens_k from tensor shapes or cu_seqlens_k
    if (!seqused_k_.has_value()) {
        if (is_varlen_kv) {
            seqlens_k =
                cu_seqlens_k.slice(0, 1, cu_seqlens_k.size(0)) - cu_seqlens_k.slice(0, 0, cu_seqlens_k.size(0) - 1);
            seqlens_k = seqlens_k.to(torch::kInt32);
        } else {
            // BNSD k is (batch, heads, seqlen, dim) -> seqlen at dim 2.
            int64_t seqlen_k_val = is_bnsd_layout ? k.size(2) : k.size(1);
            seqlens_k = at::full({batch_size}, seqlen_k_val, at::dtype(torch::kInt32).device(k.device()));
        }
    }

    at::Tensor workspace_tensor;
    at::Tensor mask_gpu_tensor;
    at::Tensor tiling_gpu_tensor;
    at::Tensor runtime_gpu_tensor;
    uint8_t* tilingDevice = nullptr;
    uint8_t* runtimeDevice = nullptr;
    uint8_t* maskDevice = nullptr;
    bool flashDecodeFlag = false;
    bool is_local = false;
    bool has_softcap = (softcap > 0.0f);

    at::Tensor softmaxlse =
        at::empty({batch_size, num_heads, seqlen_q}, at::device(at::kPrivateUse1).dtype(at::kFloat));
    if (is_varlen_q) {
        softmaxlse = at::empty({num_heads, sizes[0]}, at::device(at::kPrivateUse1).dtype(at::kFloat));
    }

    // TND permits every sequence in the batch to have qlen=0. There is no
    // device work in that case; avoid allocating scheduler/workspace state or
    // launching a zero-task FA kernel.
    if (is_varlen_q && sizes[0] == 0) {
        return {out, softmaxlse};
    }

    const bool mlaDecodeGemvShape = IsMlaDecodeGemvShape(has_q_v, num_heads, num_heads_k, head_size_og, head_size_v,
                                                         paged_KV, is_local, is_causal, seqlen_q);
    const bool use_explicit_metadata = scheduler_metadata_.has_value() && !mlaDecodeGemvShape;
    int32_t* seqlens_q_cpu = nullptr;
    at::Tensor seqlens_q_cpu_tensor;
    at::Tensor seqlens_k_cpu_tensor;
    const int32_t* seqlens_k_cpu = nullptr;
    int64_t max_kv_seqlen = 0;

    if (!use_explicit_metadata) {
        seqlens_k_cpu_tensor = seqlens_k.to(at::Device(at::kCPU));
        seqlens_k_cpu = static_cast<const int32_t*>(seqlens_k_cpu_tensor.data_ptr());
        for (int32_t i = 0; i < batch_size; i++) {
            max_kv_seqlen = std::max<int64_t>(max_kv_seqlen, seqlens_k_cpu[i]);
        }

        // Per-batch Q lengths (used lengths or cu_seqlens_q diffs) for tiling.
        if (seqused_q_.has_value()) {
            // Host tiling follows the used lengths matching the AICPU path
            seqlens_q_cpu_tensor = seqused_q_->to(at::Device(at::kCPU)).contiguous();
            seqlens_q_cpu = static_cast<int32_t*>(seqlens_q_cpu_tensor.data_ptr());
        } else if (is_varlen_q) {
            at::Tensor cu_q_cpu = cu_seqlens_q.to(at::Device(at::kCPU));
            seqlens_q_cpu_tensor = at::empty({batch_size}, cu_q_cpu.options());
            const int32_t* cu = static_cast<const int32_t*>(cu_q_cpu.data_ptr());
            int32_t* dst = static_cast<int32_t*>(seqlens_q_cpu_tensor.data_ptr());
            for (int64_t i = 0; i < batch_size; ++i) {
                dst[i] = cu[i + 1] - cu[i];
            }
            seqlens_q_cpu = dst;
        }
    }

    // BNSD allocates a fixed per-head KV plane of length k.size(2); the used KV
    // length may not exceed it. Other layouts pack KV densely (no over-allocation).
    const int64_t kv_seqlen_allocated = is_bnsd_layout ? static_cast<int64_t>(k.size(2)) : 0;
    if (is_bnsd_layout) {
        TORCH_CHECK(max_kv_seqlen <= kv_seqlen_allocated,
                    "BNSD layout requires the used KV length (max cache_seqlens) <= k.size(2) (allocated KV length)");
    }

    const int64_t declared_k = max_seqlen_k_.value_or(
        paged_KV ? static_cast<int64_t>(max_num_blocks_per_seq) * page_block_size
                 : (k.dim() == 4 ? (is_bnsd_layout ? k.size(2) : k.size(1))
                                 : (use_explicit_metadata ? k.size(0) : static_cast<int64_t>(max_kv_seqlen))));
    NormalizeAttentionWindow(is_causal, seqlen_q, declared_k, window_size_left, window_size_right, is_causal, is_local);

    // Per-call runtime values (block/scale/mask) never live in the reusable
    // metadata; serialize them into a small FAInferRuntimeData and transfer H2D.
    FAInferRuntimeData runtimeData{};
    runtimeData.set_numBlocks(static_cast<uint32_t>(num_blocks));
    runtimeData.set_blockSize(static_cast<uint32_t>(page_block_size));
    runtimeData.set_maxNumBlocksPerBatch(static_cast<uint32_t>(max_num_blocks_per_seq));
    if (is_local) {
        runtimeData.set_maskType(static_cast<uint32_t>(FaiKenel::MaskType::MASK_BAND));
        runtimeData.set_windowSizeLeft(window_size_left);
        runtimeData.set_windowSizeRight(window_size_right);
    } else if (is_causal) {
        runtimeData.set_maskType(static_cast<uint32_t>(FaiKenel::MaskType::MASK_CAUSAL));
    }
    if (has_softcap) {
        runtimeData.set_scaleValue(2.0f * softmax_scale / softcap);
    } else {
        runtimeData.set_scaleValue(softmax_scale);
    }
    runtimeData.set_softcapValue(softcap);
    runtimeData.set_keyPageStride(paged_KV ? static_cast<uint64_t>(k.stride(0)) : 0U);
    runtimeData.set_valuePageStride(paged_KV ? static_cast<uint64_t>(v.stride(0)) : 0U);
    runtimeData.set_keyTokenStride(paged_KV ? static_cast<uint64_t>(k.stride(1)) : 0U);
    runtimeData.set_valueTokenStride(paged_KV ? static_cast<uint64_t>(v.stride(1)) : 0U);
    runtimeData.set_keyHeadStride(paged_KV ? static_cast<uint64_t>(k.stride(2)) : 0U);
    runtimeData.set_valueHeadStride(paged_KV ? static_cast<uint64_t>(v.stride(2)) : 0U);
    runtimeData.set_totalQTokens(is_varlen_q ? static_cast<uint64_t>(q.size(0)) : 0U);
    if (use_explicit_metadata) {
        // Allocate a per-call device runtime buffer; it is written asynchronously
        // by the AICPU WriteFARuntime kernel below (a synchronous H2D copy is
        // forbidden during NPU graph capture).
        runtime_gpu_tensor = at::empty({static_cast<int64_t>(sizeof(FAInferRuntimeData))},
                                       at::device(at::kPrivateUse1).dtype(at::kByte));
    } else {
        at::Tensor runtime_cpu_tensor =
            at::empty({static_cast<int64_t>(sizeof(FAInferRuntimeData))}, at::device(c10::kCPU).dtype(at::kByte));
        std::memcpy(runtime_cpu_tensor.data_ptr<uint8_t>(), &runtimeData, sizeof(FAInferRuntimeData));
        runtime_gpu_tensor = runtime_cpu_tensor.to(at::Device(at::kPrivateUse1));
    }
    runtimeDevice = static_cast<uint8_t*>(runtime_gpu_tensor.data_ptr());

    if (use_explicit_metadata) {
        auto schedMd = scheduler_metadata_.value();
        TORCH_CHECK(schedMd.dtype() == at::kByte, "scheduler_metadata must be a byte tensor");
        TORCH_CHECK(schedMd.is_contiguous(), "scheduler_metadata must be contiguous");
        TORCH_CHECK(schedMd.device().type() == at::kPrivateUse1, "scheduler_metadata must be an NPU tensor");
        TORCH_CHECK(static_cast<uint64_t>(schedMd.nbytes()) == fa_metadata::MetadataBytes(false),
                    "scheduler_metadata buffer size must match the static tiling size");
        auto metaBase = static_cast<uint8_t*>(schedMd.data_ptr());
        tilingDevice = metaBase + fa_metadata::TilingOffset(false);
        int64_t wsBase = static_cast<int64_t>(fa_metadata::WorkSpaceSize(blockDim));
        // The reusable metadata does not encode storage/layout. The scheduler
        // geometry bound applies equally to paged and dense KV and to all Q
        // layouts now that flash decode supports those combinations.
        // Each batch/KV-head group contributes at most Q_TILE_CEIL partial rows,
        // and each interior core boundary adds at most another tile. A core has
        // at most two partial tiles. Bound rows rather than records to cover odd GQA tiles.
        const int64_t coreNum = blockDim;
        const int64_t kvGroups = static_cast<int64_t>(batch_size) * num_heads_k;
        const int64_t rowBlocksUpper =
            (coreNum == 0 || kvGroups == 0) ? 0 : std::min(2 * coreNum, kvGroups + coreNum - 1);
        const int64_t partialRowsUpper = fa_split::Q_TILE_CEIL * rowBlocksUpper;
        const int64_t wsSplit = partialRowsUpper * (static_cast<int64_t>(head_size_v) + 1) * sizeof(float);
        workspace_tensor = at::empty({wsBase + wsSplit}, at::device(at::kPrivateUse1).dtype(at::kByte));
        launchBlockDim = blockDim;

        // Write the per-call runtime data asynchronously via AICPU so the
        // explicit-metadata forward stays capture-safe (a synchronous H2D memcpy
        // is forbidden while an NPU graph is being captured).
        FARuntimeArgs fwdRuntimeArgs{};
        fwdRuntimeArgs.runtimeAddr = reinterpret_cast<uint64_t>(runtimeDevice);
        fwdRuntimeArgs.runtime = runtimeData;

        c10_npu::NPUStream curStream = c10_npu::getCurrentNPUStream();
        c10_npu::NPUStream rtStream = c10_npu::getNPUStreamFromPool();
        aclrtStream rtHandle = rtStream.stream(false);

        struct RuntimeEvents {
            aclrtEvent inputReady = nullptr;
            aclrtEvent runtimeDone = nullptr;
        };
        static thread_local std::unordered_map<c10::DeviceIndex, RuntimeEvents> rtEventsByDevice;
        RuntimeEvents& rtEvents = rtEventsByDevice[curStream.device_index()];
        if (rtEvents.inputReady == nullptr) {
            constexpr uint32_t event_flags = ACL_EVENT_SYNC | ACL_EVENT_CAPTURE_STREAM_PROGRESS;
            ACL_CHECK(aclrtCreateEventExWithFlag(&rtEvents.inputReady, event_flags));
            ACL_CHECK(aclrtCreateEventExWithFlag(&rtEvents.runtimeDone, event_flags));
        }

        fa_profile::TensorInfo runtimeProfile(
            "910/FA4/WriteFARuntime", {}, {&runtime_gpu_tensor}, [&](std::ostream& fields) {
                fa_profile::Window(fields, is_causal, window_size_left, window_size_right);
                fields << " softmax_scale=" << softmax_scale << " softcap=" << softcap;
            });
        auto write_runtime_task = [curHandle = aclStream, rtHandle, inputReady = rtEvents.inputReady,
                                   runtimeDone = rtEvents.runtimeDone, fwdRuntimeArgs,
                                   profile = std::move(runtimeProfile)]() mutable -> int {
            ACL_CHECK(aclrtRecordEvent(inputReady, curHandle));
            ACL_CHECK(aclrtStreamWaitEvent(rtHandle, inputReady));
            fa_profile::LaunchAicpuWithProfile(
                profile, [&] { fa_aicpu::fa_write_runtime_launch(&fwdRuntimeArgs, sizeof(fwdRuntimeArgs), rtHandle); });
            ACL_CHECK(aclrtRecordEvent(runtimeDone, rtHandle));
            ACL_CHECK(aclrtStreamWaitEvent(curHandle, runtimeDone));
            return 0;
        };
        at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_write_runtime", write_runtime_task);
        c10_npu::NPUCachingAllocator::recordStream(runtime_gpu_tensor.storage().data_ptr(), rtStream);
    } else {
        at::Tensor tiling_cpu_tensor =
            at::empty({static_cast<int64_t>(sizeof(FAInferStaticTilingData))}, at::device(c10::kCPU).dtype(at::kByte));
        FAInferStaticTilingData* tiling_cpu_ptr =
            reinterpret_cast<FAInferStaticTilingData*>(tiling_cpu_tensor.data_ptr<uint8_t>());
        std::memset(tiling_cpu_ptr, 0, sizeof(FAInferStaticTilingData));

        tiling_cpu_ptr->set_batch(static_cast<uint32_t>(batch_size));
        tiling_cpu_ptr->set_numHeads(static_cast<uint32_t>(num_heads));
        tiling_cpu_ptr->set_kvHeads(static_cast<uint32_t>(num_heads_k));
        tiling_cpu_ptr->set_embeddingSize(static_cast<uint32_t>(head_size_og));
        // MLA: q/k head dim and value head dim differ; the kernel already keeps
        // them as independent runtime dims (embed / embedV).
        tiling_cpu_ptr->set_embeddingSizeV(static_cast<uint32_t>(head_size_v));
        tiling_cpu_ptr->set_maxQSeqlen(seqlen_q);
        tiling_cpu_ptr->set_maxKvSeqlen(static_cast<uint32_t>(max_kv_seqlen));

        uint32_t totalTaskNum = 0;
        uint32_t groupSize = num_heads / num_heads_k;
        const bool fusedTask = !paged_KV;
        fa_fused::TaskShape fusedShape{};
        if (fusedTask && seqlens_q_cpu == nullptr) {
            fusedShape = fa_fused::MakeTaskShape(seqlen_q, num_heads, num_heads_k, batch_size, blockDim, true);
            tiling_cpu_ptr->set_fusedShape(fusedShape.normQBlocks, fusedShape.normHeadTile, fusedShape.normHeadBlocks,
                                           fusedShape.normTasks, fusedShape.tailRows, fusedShape.tailHeadTile,
                                           fusedShape.tailHeadBlocks, fusedShape.totalTasks);
        }
        tiling_cpu_ptr->set_fusedTask(fusedTask ? 1U : 0U);
        for (int32_t batchIdx = 0; batchIdx < batch_size; batchIdx++) {
            uint64_t qSeqlen = seqlen_q;
            if (seqlens_q_cpu != nullptr) {
                qSeqlen = *(seqlens_q_cpu + batchIdx);
            }
            uint64_t curTaskNum;
            if (fusedTask) {
                curTaskNum = seqlens_q_cpu != nullptr
                                 ? fa_fused::MakeTaskShape(qSeqlen, num_heads, num_heads_k, batch_size, blockDim, false)
                                       .totalTasks
                                 : fusedShape.totalTasks;
            } else {
                uint64_t kvSeqlen = *(seqlens_k_cpu + batchIdx);
                uint64_t curQNBlockTile = fa_split::GetQNBlockTile(qSeqlen, groupSize);
                uint64_t qNBlockNumPerGroup = (groupSize + curQNBlockTile - 1) / curQNBlockTile;
                uint64_t curQNBlockNum = qNBlockNumPerGroup * num_heads_k;
                uint64_t curQSBlockTile = fa_split::GetQSBlockTile(kvSeqlen);
                uint64_t curQSBlockNum = (qSeqlen + curQSBlockTile - 1) / curQSBlockTile;
                curTaskNum = curQNBlockNum * curQSBlockNum;
            }
            if (batchIdx == 0) {
                tiling_cpu_ptr->set_firstBatchTaskNum(curTaskNum);
            }
            totalTaskNum += curTaskNum;
        }
        tiling_cpu_ptr->set_totalTaskNum(totalTaskNum);

        int64_t maxQSeqlenCalc = 0;
        int64_t minQSeqlenCalc = std::numeric_limits<int64_t>::max();
        int64_t maxKVSeqlenCalc = 0;
        for (int32_t batchIdx = 0; batchIdx < batch_size; batchIdx++) {
            int64_t qSeqlenVal = seqlen_q;
            int64_t kvSeqlenVal = *(seqlens_k_cpu + batchIdx);
            if (seqlens_q_cpu != nullptr) {
                qSeqlenVal = *(seqlens_q_cpu + batchIdx);
            }
            maxQSeqlenCalc = std::max(maxQSeqlenCalc, qSeqlenVal);
            minQSeqlenCalc = std::min(minQSeqlenCalc, qSeqlenVal);
            maxKVSeqlenCalc = std::max(maxKVSeqlenCalc, kvSeqlenVal);
        }
        uint32_t numTasks = static_cast<uint32_t>(batch_size * num_heads_k);
        bool isLongSeq = (static_cast<double>(numTasks) <= 0.8 * blockDim) &&
                         (maxKVSeqlenCalc >= static_cast<int64_t>(blockDim) * 512);
        bool isShortSeq = (static_cast<double>(numTasks) <= 0.4 * blockDim) && (maxKVSeqlenCalc >= 1024);
        flashDecodeFlag = (num_splits != 1) && !is_local && (maxQSeqlenCalc * groupSize <= 128) &&
                          (maxQSeqlenCalc <= 16) && (maxKVSeqlenCalc >= 1024) && (minQSeqlenCalc > 0) &&
                          (isLongSeq || isShortSeq);
        tiling_cpu_ptr->set_flashDecodeFlag(flashDecodeFlag ? 1U : 0U);
        tiling_cpu_ptr->set_numSplits(num_splits > 0 ? static_cast<uint32_t>(num_splits) : 1U);

        fa_split::SplitContext splitCtx;
        splitCtx.batch_size = batch_size;
        splitCtx.num_heads = num_heads;
        splitCtx.num_heads_k = num_heads_k;
        splitCtx.seqlen_q = seqlen_q;
        splitCtx.head_size_v = head_size_v;
        splitCtx.seqlens_q_cpu = seqlens_q_cpu;
        splitCtx.seqlens_k_cpu = seqlens_k_cpu;
        splitCtx.blockDim = blockDim;
        splitCtx.num_splits = static_cast<int32_t>(num_splits);
        if (mlaDecodeGemvShape) {
            // The gemv kernel splits the KV cache into 128-token tiles itself;
            // generic flash-decode tiling does not apply and would fight it.
            flashDecodeFlag = false;
            tiling_cpu_ptr->set_flashDecodeFlag(0U);
            fa_split::splitKvForGemvDecode(tiling_cpu_ptr, splitCtx);
            auto needCoreNum = tiling_cpu_ptr->get_needCoreNum();
            if (needCoreNum != 0) {
                launchBlockDim = needCoreNum;
            }
        } else if (flashDecodeFlag) {
            fa_split::splitBN2S1GS2(tiling_cpu_ptr, splitCtx);
            auto needCoreNum = tiling_cpu_ptr->get_needCoreNum();
            if (needCoreNum != 0) {
                launchBlockDim = needCoreNum;
            }
        }

        uint64_t WORKSPACE_BLOCK_SIZE_DB = 128 * 512;
        uint64_t PRELANCH_NUM = 3;
        uint64_t mm1OutSize = static_cast<uint64_t>(blockDim) * WORKSPACE_BLOCK_SIZE_DB * 4 * PRELANCH_NUM;
        uint64_t smOnlineOutSize = static_cast<uint64_t>(blockDim) * WORKSPACE_BLOCK_SIZE_DB * 2 * PRELANCH_NUM;
        uint64_t mm2OutSize = static_cast<uint64_t>(blockDim) * WORKSPACE_BLOCK_SIZE_DB * 4 * PRELANCH_NUM;
        uint64_t UpdateSize = static_cast<uint64_t>(blockDim) * WORKSPACE_BLOCK_SIZE_DB * 4 * PRELANCH_NUM;
        uint64_t splitLseTotalSize = tiling_cpu_ptr->get_splitLseTotalSize();
        uint64_t splitOTotalSize = tiling_cpu_ptr->get_splitOTotalSize();
        // The gemv kernel keeps scratch tables at the workspace front; its FD
        // partials live past them; generic path keeps partials at offset 0.
        uint64_t partialBase = mlaDecodeGemvShape ? (mm1OutSize + smOnlineOutSize + mm2OutSize + UpdateSize) : 0U;
        int64_t workSpaceSize = static_cast<int64_t>(mm1OutSize + smOnlineOutSize + mm2OutSize + UpdateSize +
                                                     splitLseTotalSize + splitOTotalSize);

        workspace_tensor = at::empty({workSpaceSize}, at::device(at::kPrivateUse1).dtype(at::kByte));
        // Empty FD splits never write partials; init like FA GPU (O=0, LSE=-inf).
        // The gemv path shares this contract for its split batches (its gate
        // is cleared for it, so test the gemv gate separately).
        if ((flashDecodeFlag || mlaDecodeGemvShape) && (splitLseTotalSize > 0 || splitOTotalSize > 0)) {
            auto float_opts = workspace_tensor.options().dtype(at::kFloat);
            if (splitLseTotalSize > 0) {
                TORCH_CHECK(splitLseTotalSize % sizeof(float) == 0,
                            "splitLseTotalSize must be a multiple of sizeof(float)");
                at::Tensor lse_init = at::full({static_cast<int64_t>(splitLseTotalSize / sizeof(float))},
                                               -std::numeric_limits<float>::infinity(), float_opts);
                workspace_tensor
                    .narrow(/*dim=*/0, static_cast<int64_t>(partialBase), static_cast<int64_t>(splitLseTotalSize))
                    .copy_(lse_init.view(at::kByte));
            }
            if (splitOTotalSize > 0) {
                TORCH_CHECK(splitOTotalSize % sizeof(float) == 0,
                            "splitOTotalSize must be a multiple of sizeof(float)");
                at::Tensor o_init = at::zeros({static_cast<int64_t>(splitOTotalSize / sizeof(float))}, float_opts);
                workspace_tensor
                    .narrow(/*dim=*/0, static_cast<int64_t>(partialBase + splitLseTotalSize),
                            static_cast<int64_t>(splitOTotalSize))
                    .copy_(o_init.view(at::kByte));
            }
        }
        tiling_cpu_ptr->set_mm1OutSize(mm1OutSize);
        tiling_cpu_ptr->set_smOnlineOutSize(smOnlineOutSize);
        tiling_cpu_ptr->set_mm2OutSize(mm2OutSize);
        tiling_cpu_ptr->set_UpdateSize(UpdateSize);
        tiling_cpu_ptr->set_workSpaceSize(workSpaceSize);
        tiling_gpu_tensor = tiling_cpu_tensor.to(at::Device(at::kPrivateUse1));
        tilingDevice = static_cast<uint8_t*>(tiling_gpu_tensor.data_ptr());
    }

    if (is_causal || is_local) {
        mask_gpu_tensor = MakeDeviceTriuMask();
        maskDevice = static_cast<uint8_t*>(mask_gpu_tensor.data_ptr());
    }

    at::Tensor seqlenk_gpu_tensor;
    at::Tensor seqlenq_gpu_tensor;
    if (is_varlen_q) {
        seqlenq_gpu_tensor = cu_seqlens_q;
    } else {
        seqlenq_gpu_tensor = at::empty({0}, at::device(at::kPrivateUse1).dtype(at::kInt));
    }
    if (is_varlen_kv) {
        seqlenk_gpu_tensor = cu_seqlens_k;
    } else if (!paged_KV && is_varlen_q) {
        at::Tensor sk_cpu = seqlens_k.to(at::Device(at::kCPU));
        const int32_t* sk = static_cast<const int32_t*>(sk_cpu.data_ptr());
        at::Tensor cu_cpu = at::zeros({batch_size + 1}, at::device(c10::kCPU).dtype(at::kInt));
        int32_t* cu = static_cast<int32_t*>(cu_cpu.data_ptr());
        int32_t acc = 0;
        for (int32_t i = 0; i < batch_size; i++) {
            acc += sk[i];
            cu[i + 1] = acc;
        }
        seqlenk_gpu_tensor = cu_cpu.to(at::Device(at::kPrivateUse1));
    } else {
        seqlenk_gpu_tensor = seqlens_k;
    }
    uint64_t fftsAddr{0};
    uint32_t fftsLen{0};
    rtError_t error = rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
    auto qDevice = static_cast<uint8_t*>(q.data_ptr());
    auto kDevice = static_cast<uint8_t*>(k.data_ptr());
    auto vDevice = static_cast<uint8_t*>(v.data_ptr());
    uint8_t* blockTableDevice = nullptr;
    if (paged_KV) {
        blockTableDevice = static_cast<uint8_t*>(block_table.data_ptr());
    }
    auto oDevice = static_cast<uint8_t*>(out.data_ptr());
    auto qSeqDevice = static_cast<uint8_t*>(seqlenq_gpu_tensor.data_ptr());
    auto kvSeqDevice = static_cast<uint8_t*>(seqlenk_gpu_tensor.data_ptr());
    auto workspaceDevice = static_cast<uint8_t*>(workspace_tensor.data_ptr());
    auto softmaxLseDevice = static_cast<uint8_t*>(softmaxlse.data_ptr());
    // Forward kernel launches live in fwd_dispatch_<dtype>_<layout>.cpp. The
    // Q/K/V input layout is selected at runtime by `layout` (0=TND, 1=BSND,
    // 2=BNSD); dtype and paged/causal are resolved inside the dispatch.
    // flashDecodeFlag only affects tiling (fa_split), not a FAInfer template arg.
    FwdLaunchArgs fwd_args;
    fwd_args.launchBlockDim = launchBlockDim;
    fwd_args.aclStream = aclStream;
    fwd_args.fftsAddr = fftsAddr;
    fwd_args.is_bf16 = is_bf16;
    fwd_args.paged_KV = paged_KV;
    fwd_args.is_causal = is_causal;
    fwd_args.is_local = is_local;
    fwd_args.flashDecodeFlag = flashDecodeFlag;
    fwd_args.has_softcap = has_softcap;
    fwd_args.mlaDecodeGemv = mlaDecodeGemvShape;
    fwd_args.layout = is_bnsd_layout ? FaiKenel::inputLayout::BNSD
                                     : (is_tnd_layout ? FaiKenel::inputLayout::TND : FaiKenel::inputLayout::BSND);
    fwd_args.kv_seqlen_allocated = kv_seqlen_allocated;
    fwd_args.sequsedQDevice = seqused_q_.has_value() ? static_cast<uint8_t*>(seqused_q_.value().data_ptr()) : nullptr;
    fwd_args.sequsedKVDevice = seqused_k_.has_value() ? static_cast<uint8_t*>(seqused_k_.value().data_ptr()) : nullptr;
    fwd_args.sinkDevice = sinkDevice;
    // MLA absorbed decode: latent (nope) q half; nullptr = non-MLA QK dim.
    fwd_args.qvDevice = has_q_v ? static_cast<uint8_t*>(q_v_.value().data_ptr()) : nullptr;
    fwd_args.qDevice = qDevice;
    fwd_args.kDevice = kDevice;
    fwd_args.vDevice = vDevice;
    fwd_args.maskDevice = maskDevice;
    fwd_args.blockTableDevice = blockTableDevice;
    fwd_args.blockTableStride = paged_KV ? static_cast<uint64_t>(block_table.stride(0)) : 0;
    fwd_args.oDevice = oDevice;
    fwd_args.softmaxLseDevice = softmaxLseDevice;
    fwd_args.qSeqDevice = qSeqDevice;
    fwd_args.kvSeqDevice = kvSeqDevice;
    fwd_args.workspaceDevice = workspaceDevice;
    fwd_args.tilingDevice = tilingDevice;
    fwd_args.runtimeDevice = runtimeDevice;
    // Launch the forward kernel through RunOpApiV2, matching the v3 path. The
    // scheduler-metadata task (GetSchedulerMetadataImpl) is also enqueued via
    // RunOpApiV2, so both run through the same ordered task queue: the metadata
    // task establishes the event ordering (current stream waits on the AICPU
    // stream) before this forward launch runs, preventing the forward kernel
    // from reading uninitialized tiling on the first call in a fresh process.
    // seqlenk_gpu_tensor is captured by value to keep it alive for the deferred
    // task (the lambda outlives the local tensor scope).
    fa_profile::TensorInfo profile(
        "910/FA4/FAInfer",
        {{"q", &q},
         {"k", &k},
         {"v", &v},
         {nullptr, &mask_gpu_tensor},
         {"page_table", &block_table},
         {"cu_seqlens_q", is_varlen_q ? &seqlenq_gpu_tensor : nullptr, "q_seq"},
         {is_varlen_kv ? "cu_seqlens_k" : (seqused_k_ ? "seqused_k" : nullptr), &seqlenk_gpu_tensor, "kv_seq"},
         {"seqused_q", fa_profile::Tensor(seqused_q_)},
         {"seqused_k", is_varlen_kv ? fa_profile::Tensor(seqused_k_) : nullptr},
         {"qv", has_q_v ? fa_profile::Tensor(q_v_) : nullptr},
         {"learnable_sink", &learnable_sink_hold},
         {"scheduler_metadata", use_explicit_metadata ? fa_profile::Tensor(scheduler_metadata_) : nullptr}},
        {&out, &softmaxlse}, [&](std::ostream& fields) {
            fa_profile::Window(fields, is_causal, window_size_left, window_size_right);
            fields << " softmax_scale=" << softmax_scale << " softcap=" << softcap;
            if (is_varlen_q && max_seqlen_q_) {
                fields << " max_seqlen_q=" << *max_seqlen_q_;
            }
            if (max_seqlen_k_) {
                fields << " max_seqlen_k=" << *max_seqlen_k_;
            }
            if (paged_KV && is_varlen_q && !mlaDecodeGemvShape) {
                fields << " num_splits=" << num_splits;
            }
        });
    auto launch_fa_infer = [fwd_args, seqlenk_gpu_tensor, learnable_sink_hold, profile = std::move(profile)]() -> int {
        profile(fwd_args.aclStream, fwd_args.launchBlockDim, [&] {
            (void)learnable_sink_hold;
            if (fwd_args.layout == FaiKenel::inputLayout::TND) {
                launch_fwd<FaiKenel::inputLayout::TND>(fwd_args);
            } else if (fwd_args.layout == FaiKenel::inputLayout::BNSD) {
                launch_fwd<FaiKenel::inputLayout::BNSD>(fwd_args);
            } else {
                launch_fwd<FaiKenel::inputLayout::BSND>(fwd_args);
            }
        });
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_infer", launch_fa_infer);
    return {out, softmaxlse};
}

at::Tensor get_scheduler_metadata(int64_t batch_size, int64_t max_seqlen_q, int64_t max_seqlen_k, int64_t num_heads_q,
                                  int64_t num_heads_kv, int64_t headdim, int64_t headdim_v, at::Tensor cache_seqlens,
                                  std::optional<at::Tensor> cu_seqlens_q = std::nullopt, bool causal = false,
                                  int64_t window_left = -1, int64_t window_right = -1, int64_t num_splits = 0,
                                  std::optional<bool> pack_gqa = std::nullopt, int64_t = 0,
                                  std::optional<at::Tensor> seqused_q = std::nullopt)
{
    const c10::OptionalDeviceGuard device_guard(device_of(cache_seqlens));
    TORCH_CHECK(cache_seqlens.device().type() == at::kPrivateUse1, "cache_seqlens must be on NPU");
    TORCH_CHECK(cache_seqlens.dtype() == at::kInt && cache_seqlens.dim() == 1 && cache_seqlens.numel() == batch_size,
                "cache_seqlens must be int32 [batch]");
    TORCH_CHECK(batch_size > 0 && num_heads_q > 0 && num_heads_kv > 0 && num_heads_q % num_heads_kv == 0,
                "invalid batch or head dimensions");
    TORCH_CHECK(!pack_gqa.has_value() || !pack_gqa.value(), "pack_gqa is not supported on Ascend 910 FA4");
    const uint32_t block_dim = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    TORCH_CHECK(num_splits >= 0 && num_splits <= static_cast<int64_t>(block_dim), "num_splits must be in [0, ",
                block_dim, "]");

    const bool is_varlen_q = cu_seqlens_q.has_value() || seqused_q.has_value();
    // Per-batch Q lengths fed to the AICPU tile derivation: use the caller's
    // seqused_q directly, or derive it by differencing cu_seqlens_q.
    at::Tensor seqlens_q;
    if (seqused_q.has_value()) {
        auto sq = seqused_q.value();
        TORCH_CHECK(sq.device() == cache_seqlens.device() && sq.dtype() == at::kInt && sq.is_contiguous() &&
                        sq.dim() == 1 && sq.numel() == batch_size,
                    "seqused_q must be a contiguous int32 tensor of shape [batch] on NPU");
        seqlens_q = sq;
    } else if (cu_seqlens_q.has_value()) {
        auto cq = cu_seqlens_q.value();
        TORCH_CHECK(cq.device() == cache_seqlens.device() && cq.dtype() == at::kInt && cq.is_contiguous() &&
                        cq.numel() == batch_size + 1,
                    "invalid cu_seqlens_q");
        seqlens_q = (cq.slice(0, 1, cq.size(0)) - cq.slice(0, 0, cq.size(0) - 1)).contiguous();
    }

    // Window rewrite matches mha_fwd: FD is illegal for local/SWA (valid keys
    // live in the last KV stacks; empty prefix splits corrupt combine).
    int64_t wl = window_left;
    int64_t wr = window_right;
    bool is_causal_meta = false;
    bool is_local_meta = false;
    NormalizeAttentionWindow(causal, max_seqlen_q, max_seqlen_k, wl, wr, is_causal_meta, is_local_meta);

    FAMetadataArgs args{};
    args.seqlensQAddr = seqlens_q.defined() ? reinterpret_cast<uint64_t>(seqlens_q.data_ptr()) : 0ULL;
    args.cacheSeqlensAddr = reinterpret_cast<uint64_t>(cache_seqlens.data_ptr());
    args.metaOutAddr = 0; // set by GetSchedulerMetadataImpl
    args.batch = static_cast<uint32_t>(batch_size);
    args.numHeads = static_cast<uint32_t>(num_heads_q);
    args.numHeadsK = static_cast<uint32_t>(num_heads_kv);
    args.embeddingSize = static_cast<uint32_t>(headdim);
    args.embeddingSizeV = static_cast<uint32_t>(headdim_v);
    args.maxQSeqlen = static_cast<uint32_t>(max_seqlen_q);
    args.blockDim = block_dim;
    args.isVarlen = is_varlen_q ? 1U : 0U;
    args.isVarlenKv = 0U; // cache_seqlens is always per-batch (python-normalized)
    args.numSplits = static_cast<uint32_t>(num_splits);
    args.isLocal = is_local_meta ? 1U : 0U;
    const auto write = [&](std::ostream& fields) {
        fields << " max_seqlen_q=" << max_seqlen_q << " max_seqlen_k=" << max_seqlen_k << " nheads=" << num_heads_q
               << " nheads_kv=" << num_heads_kv << " headdim=" << headdim << " headdim_v=" << headdim_v
               << " causal=" << causal << " window_size_left=" << window_left << " window_size_right=" << window_right
               << " num_splits=" << num_splits;
    };
    return GetSchedulerMetadataImpl(args, cache_seqlens,
                                    seqlens_q.defined() ? std::optional<at::Tensor>(seqlens_q) : std::nullopt, write);
}

std::vector<at::Tensor> mha_bwd(
    at::Tensor dout,                         // (b, s_q, h, dv) or (total_q, h, dv) if there is cu_seqlens_q
    at::Tensor q,                            // (b, s_q, h, d) or (total_q, h, d) if there is cu_seqlens_q
    at::Tensor k,                            // (b, s_k, h_k, d) or (total_k, h_k, d) if there is cu_seqlens_k
    at::Tensor v,                            // (b, s_k, h_k, dv) or (total_k, h_k, dv) if there is cu_seqlens_k
    at::Tensor out,                          // (b, s_q, h, dv) or (total_q, h, dv) if there is cu_seqlens_q
    at::Tensor softmax_lse,                  // (b, h, s_q) or (h, total_q) if there is cu_seqlens_q
    std::optional<at::Tensor> dq_,           // (b, s_q, h, d) or (total_q, h, d) if there is cu_seqlens_q
    std::optional<at::Tensor> dk_,           // (b, s_k, h_k, d) or (total_k, h_k, d) if there is cu_seqlens_k
    std::optional<at::Tensor> dv_,           // (b, s_k, h_k, dv) or (total_k, h_k, dv) if there is cu_seqlens_k
    std::optional<at::Tensor> cu_seqlens_q_, // b+1
    std::optional<at::Tensor> cu_seqlens_k_, // b+1
    std::optional<at::Tensor>
        seqused_q_, // b. If given, only this many elements of each batch element's queries and outputs are used.
    std::optional<at::Tensor> seqused_k_, // b. If given, only this many elements of each batch element's keys are used.
    std::optional<int64_t> max_seqlen_q_, std::optional<int64_t> max_seqlen_k_, std::optional<double> softmax_scale_,
    bool is_causal, int64_t window_size_left, int64_t window_size_right, double softcap, bool deterministic,
    int64_t sm_margin, int64_t layout, bool original_qk_gt_v)
{
    const c10::OptionalDeviceGuard device_guard(device_of(q));
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);
    uint32_t blockDim = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();

    const auto q_dtype = q.dtype();
    const bool is_bf16 = q_dtype == torch::kBFloat16;
    const bool is_fp16 = q_dtype == torch::kFloat16;
    TORCH_CHECK(is_bf16 || is_fp16, "mha_bwd only supports FP16 and BF16 data types");
    TORCH_CHECK(k.dtype() == q_dtype && v.dtype() == q_dtype && dout.dtype() == q_dtype && out.dtype() == q_dtype,
                "mha_bwd: q/k/v/out/dout must have the same dtype");

    at::Tensor dq, dk, dv;
    if (dq_.has_value()) {
        dq = dq_.value();
    } else {
        dq = torch::empty(q.sizes(), q.options());
    }
    if (dk_.has_value()) {
        dk = dk_.value();
    } else {
        dk = torch::empty(k.sizes(), k.options());
    }
    if (dv_.has_value()) {
        dv = dv_.value();
    } else {
        dv = torch::empty(v.sizes(), v.options());
    }
    TORCH_CHECK(dq.dtype() == q_dtype && dk.dtype() == q_dtype && dv.dtype() == q_dtype,
                "mha_bwd: dq/dk/dv must have the same dtype as q/k/v");

    const bool is_varlen_q = cu_seqlens_q_.has_value();
    TORCH_CHECK(layout >= 0 && layout <= 2, "mha_bwd: layout must be 0 (TND), 1 (BSND), or 2 (BNSD)");
    const bool is_bnsd = layout == 2;
    TORCH_CHECK(layout != 0 || is_varlen_q, "mha_bwd: TND requires cu_seqlens_q/k");
    TORCH_CHECK(!is_bnsd ||
                    (!is_varlen_q && !cu_seqlens_k_.has_value() && !seqused_q_.has_value() && !seqused_k_.has_value()),
                "mha_bwd: BNSD does not support cu_seqlens or seqused");
    const bool is_varlen_kv = cu_seqlens_k_.has_value();
    TORCH_CHECK(softcap >= 0.0f, "softcap must be non-negative (0.0 disables softcap)");
    TORCH_CHECK(!is_varlen_q || is_varlen_kv, "If cu_seqlens_q is provided in bwd, cu_seqlens_k must also be provided");
    // seqused caps used lengths only; offsets and sizing still follow cu.
    TORCH_CHECK(!seqused_q_.has_value() || is_varlen_q, "seqused_q requires cu_seqlens_q in bwd");
    TORCH_CHECK(!seqused_k_.has_value() || is_varlen_q, "seqused_k requires cu_seqlens_q in bwd");
    TORCH_CHECK(sm_margin == 0, "mha_bwd does not support sm_margin yet.");

    const bool use_mla_host_path = q.dim() > 0 && v.dim() > 0 && q.size(-1) > v.size(-1);
    at::Tensor cu_seqlens_q;
    at::Tensor cu_seqlens_k;
    at::Tensor cu_seqlens_q_cpu_for_tiling;
    at::Tensor cu_seqlens_k_cpu_for_tiling;
    if (is_varlen_q) {
        cu_seqlens_q = cu_seqlens_q_.value();
        if (use_mla_host_path) {
            cu_seqlens_q_cpu_for_tiling = cu_seqlens_q.to(at::Device(at::kCPU)).to(at::kInt).contiguous();
        }
    }
    if (is_varlen_kv) {
        cu_seqlens_k = cu_seqlens_k_.value();
        if (use_mla_host_path) {
            // MLA only: reuse this call's snapshot, never cache mutable lengths across calls.
            cu_seqlens_k_cpu_for_tiling = cu_seqlens_q.defined() && cu_seqlens_q.is_same(cu_seqlens_k)
                                              ? cu_seqlens_q_cpu_for_tiling
                                              : cu_seqlens_k.to(at::Device(at::kCPU)).to(at::kInt).contiguous();
        }
    }

    auto qsizes = q.sizes();
    auto ksizes = k.sizes();
    auto vsizes = v.sizes();
    auto dout_sizes = dout.sizes();
    auto out_sizes = out.sizes();
    const int64_t expected_dim = is_varlen_q ? 3 : 4;
    TORCH_CHECK(q.dim() == expected_dim && k.dim() == expected_dim && v.dim() == expected_dim &&
                    dout.dim() == expected_dim && out.dim() == expected_dim,
                "mha_bwd: q/k/v/dout/out must be ", expected_dim, "-D (", (is_varlen_q ? "TND" : "BSND"), ")");
    TORCH_CHECK(dout_sizes == out_sizes, "mha_bwd: out and dout must have the same shape");
    TORCH_CHECK(dq.sizes() == qsizes && dk.sizes() == ksizes && dv.sizes() == vsizes,
                "mha_bwd: dq/dk/dv must match q/k/v shapes");

    for (const auto& tensor : {q, k, v, out, dout}) {
        TORCH_CHECK(tensor.stride(-1) == 1, "mha_bwd: input last dimension must be contiguous");
        TORCH_CHECK(tensor.device() == q.device(), "mha_bwd: inputs must share q device");
    }
    for (const auto& tensor : {dq, dk, dv}) {
        TORCH_CHECK(tensor.is_contiguous() && tensor.device() == q.device(),
                    "mha_bwd: gradients must be contiguous BSND/TND on q device");
    }
    uint32_t nheads = is_varlen_q ? qsizes[1] : qsizes[2];
    uint32_t nheads_k = is_varlen_q ? ksizes[1] : ksizes[2];
    uint32_t q_headdim = is_varlen_q ? qsizes[2] : qsizes[3];
    uint32_t v_headdim = is_varlen_q ? vsizes[2] : vsizes[3];
    uint32_t k_headdim = is_varlen_q ? ksizes[2] : ksizes[3];
    uint32_t dout_headdim = static_cast<uint32_t>(dout_sizes[expected_dim - 1]);
    TORCH_CHECK(nheads > 0 && nheads_k > 0, "mha_bwd: number of Q/KV heads must be positive");
    TORCH_CHECK(nheads % nheads_k == 0, "mha_bwd: number of heads in key/value must divide number of heads in query");
    // Equal headdim keeps the caller's width. qk > v is padded by
    // _flash_attn_backward before this call.
    TORCH_CHECK(q_headdim == k_headdim, "mha_bwd: query and key must have the same head dimension");
    TORCH_CHECK(v_headdim == dout_headdim, "mha_bwd: value and dout must have the same head dimension");
    const bool is_mla_headdim = (q_headdim > v_headdim);
    TORCH_CHECK(q_headdim > 0 && q_headdim <= 512, "mha_bwd: headdim must be in (0, 512].");
    TORCH_CHECK(q_headdim >= v_headdim,
                "mha_bwd: unequal headdim is only supported for MLA (qk > v), got qk=", q_headdim, ", v=", v_headdim);
    // MLA 下 dout/out 的最后一维与 v 相同（128），其余维度与 q 相同。
    for (int64_t i = 0; i + 1 < expected_dim; i++) {
        TORCH_CHECK(qsizes[i] == dout_sizes[i] && qsizes[i] == out_sizes[i],
                    "mha_bwd: q and dout/out must match except the head dimension");
    }
    TORCH_CHECK(static_cast<uint32_t>(out_sizes[expected_dim - 1]) == v_headdim, "mha_bwd: out head dim must match v");
    for (int64_t i = 0; i + 1 < expected_dim; i++) {
        TORCH_CHECK(ksizes[i] == vsizes[i], "mha_bwd: k and v must match except the head dimension");
    }
    if (is_varlen_q) {
        TORCH_CHECK(static_cast<uint32_t>(vsizes[1]) == nheads_k, "mha_bwd: v nheads_k must match k");
    } else {
        TORCH_CHECK(qsizes[0] == ksizes[0], "mha_bwd: q and k must share the same batch size");
        TORCH_CHECK(static_cast<uint32_t>(vsizes[2]) == nheads_k, "mha_bwd: v nheads_k must match k");
    }
    // Equal widths in (0, 512] select Aligned{64,128,192,256,512}; tiling keeps
    // the real width. qk > v that is still unequal after padding uses Mla192Dv128.
    auto headdim_template = [](uint32_t d) { return d == 64 || d == 128 || d == 192 || d == 256; };
    auto headdim_bucket = [](uint32_t d) {
        return d <= 64 ? 64u : (d <= 128 ? 128u : (d <= 192 ? 192u : (d <= 256 ? 256u : 512u)));
    };
    uint32_t qk_headdim_kernel = 0;
    uint32_t v_headdim_kernel = 0;
    if (is_mla_headdim) {
        TORCH_CHECK(headdim_template(q_headdim),
                    "mha_bwd: qk > v must already be padded to a kernel template (64/128/192/256), got ", q_headdim);
        TORCH_CHECK(headdim_template(v_headdim),
                    "mha_bwd: qk > v must already be padded to a kernel template (64/128/192/256), got v=", v_headdim);
        TORCH_CHECK(q_headdim <= 192 && v_headdim <= 128,
                    "mha_bwd: unequal headdim must fit Mla192Dv128 (qk > v, qk <= 192, v <= 128), got qk=", q_headdim,
                    ", v=", v_headdim);
        qk_headdim_kernel = q_headdim;
        v_headdim_kernel = v_headdim;
    } else {
        qk_headdim_kernel = headdim_bucket(q_headdim);
        v_headdim_kernel = qk_headdim_kernel;
    }
    int64_t batch_size = is_varlen_q ? (cu_seqlens_q.size(0) - 1) : qsizes[0];
    TORCH_CHECK(batch_size > 0, "mha_bwd: batch size must be positive");
    if (seqused_q_.has_value()) {
        auto used_q = seqused_q_.value();
        TORCH_CHECK(used_q.dtype() == torch::kInt32, "mha_bwd: seqused_q must have dtype int32");
        TORCH_CHECK(used_q.numel() == batch_size, "mha_bwd: seqused_q must have one length per batch element");
        TORCH_CHECK(used_q.is_contiguous(), "mha_bwd: seqused_q must be contiguous");
        TORCH_CHECK(used_q.device() == q.device(), "mha_bwd: seqused_q must be on the same device as q");
    }
    if (seqused_k_.has_value()) {
        auto used_k = seqused_k_.value();
        TORCH_CHECK(used_k.dtype() == torch::kInt32, "mha_bwd: seqused_k must have dtype int32");
        TORCH_CHECK(used_k.numel() == batch_size, "mha_bwd: seqused_k must have one length per batch element");
        TORCH_CHECK(used_k.is_contiguous(), "mha_bwd: seqused_k must be contiguous");
        TORCH_CHECK(used_k.device() == q.device(), "mha_bwd: seqused_k must be on the same device as q");
    }
    TORCH_CHECK(!deterministic || (!seqused_q_.has_value() && !seqused_k_.has_value()),
                "mha_bwd: seqused_q/seqused_k with deterministic is not supported yet");
    // Deterministic workspace accumulation does not cover D=512 K-tiling; disallow headdim > 256 when enabled.
    TORCH_CHECK(!(deterministic && q_headdim > 256), "mha_bwd: deterministic backward does not support headdim > 256");
    TORCH_CHECK(!is_varlen_q || max_seqlen_q_.has_value(), "max_seqlen_q must be provided in varlen bwd.");
    TORCH_CHECK(!is_varlen_q || max_seqlen_k_.has_value(), "max_seqlen_k must be provided in varlen bwd.");
    int64_t max_seqlen_q = is_varlen_q ? max_seqlen_q_.value() : qsizes[1];
    int64_t max_seqlen_k = is_varlen_q ? max_seqlen_k_.value() : ksizes[1];
    // No Q/K pairs means zero gradients; do not enter zero-work FAG tiling.
    if (q.numel() == 0 || k.numel() == 0) {
        dq.zero_();
        dk.zero_();
        dv.zero_();
        auto softmax_d = torch::zeros({batch_size, nheads, max_seqlen_q}, q.options().dtype(at::kFloat));
        return {dq, dk, dv, softmax_d};
    }
    TORCH_CHECK(max_seqlen_q > 0 && max_seqlen_k > 0, "mha_bwd: sequence lengths must be positive");

    uint32_t tilingSize = sizeof(FAGTilingData);
    at::Tensor tiling_cpu_tensor = at::empty({tilingSize}, at::device(c10::kCPU).dtype(at::kByte));
    FAGTiling::FAGInfo fagInfo;
    fagInfo.scaleValue = softmax_scale_.has_value() ? static_cast<float>(softmax_scale_.value())
                                                    : 1.0f / sqrt(static_cast<float>(q_headdim));
    bool has_softcap = (softcap > 0.0f);
    if (has_softcap) {
        fagInfo.scaleValue = fagInfo.scaleValue / softcap;
    }
    fagInfo.softcapValue = softcap;
    fagInfo.keepProb = 1.0f;
    bool is_local = false;
    NormalizeAttentionWindow(is_causal, max_seqlen_q, max_seqlen_k, window_size_left, window_size_right, is_causal,
                             is_local);
    // 不等维（qk > v）MLA 走 BAND mask，支持 sliding window，不支持确定性计算。
    TORCH_CHECK(!is_mla_headdim || !deterministic, "mha_bwd: unequal headdim (qk > v) does not support deterministic");
    const bool has_attn_mask = is_causal || is_local;
    if (is_causal) {
        fagInfo.maskType = static_cast<int32_t>(FAGTiling::MaskType::MASK_CAUSUAL);
        fagInfo.window_size_left = window_size_left;
        fagInfo.window_size_right = 0;
    } else if (is_local) {
        fagInfo.maskType = static_cast<int32_t>(FAGTiling::MaskType::MASK_BAND);
        fagInfo.window_size_left = window_size_left;
        fagInfo.window_size_right = window_size_right;
    } else {
        fagInfo.maskType = static_cast<int32_t>(FAGTiling::MaskType::NO_MASK);
        fagInfo.window_size_left = window_size_left;
        fagInfo.window_size_right = window_size_right;
    }
    fagInfo.batch = batch_size;
    fagInfo.qSeqlen = max_seqlen_q;
    fagInfo.qHeadNum = nheads;
    fagInfo.qkHeadDim = q_headdim;
    fagInfo.kvSeqlen = max_seqlen_k;
    fagInfo.kvHeadNum = nheads_k;
    fagInfo.vHeadDim = v_headdim;
    fagInfo.isDeterministic = deterministic;
    fagInfo.layout = static_cast<int32_t>(is_varlen_q ? TND : (is_bnsd ? BNSD : BSND));
    at::Tensor seqused_q_cpu_for_tiling;
    at::Tensor seqused_k_cpu_for_tiling;
    if (is_varlen_q) {
        if (!use_mla_host_path) {
            cu_seqlens_q_cpu_for_tiling = cu_seqlens_q.to(at::Device(at::kCPU)).to(at::kInt).contiguous();
            cu_seqlens_k_cpu_for_tiling = cu_seqlens_k.to(at::Device(at::kCPU)).to(at::kInt).contiguous();
        }
        // Region lists only: sizes must cover the full packed tensors; seqused never shrinks them.
        // Tiling expects cumulative seqlens with length B and no leading zero.
        fagInfo.qSeqlenList = static_cast<int32_t*>(cu_seqlens_q_cpu_for_tiling.data_ptr()) + 1;
        fagInfo.kvSeqlenList = static_cast<int32_t*>(cu_seqlens_k_cpu_for_tiling.data_ptr()) + 1;
        if (seqused_q_.has_value()) {
            seqused_q_cpu_for_tiling = seqused_q_->to(at::Device(at::kCPU)).to(at::kInt).contiguous();
            fagInfo.qUsedLenList = static_cast<int32_t*>(seqused_q_cpu_for_tiling.data_ptr());
        }
        if (seqused_k_.has_value()) {
            seqused_k_cpu_for_tiling = seqused_k_->to(at::Device(at::kCPU)).to(at::kInt).contiguous();
            fagInfo.kvUsedLenList = static_cast<int32_t*>(seqused_k_cpu_for_tiling.data_ptr());
        }
    }

    uint32_t aivNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    FAGTilingData fagTilingData;
    FAGTiling::GetFAGTilingParam(fagInfo, blockDim, aivNum, ubSize, fagTilingData);
    fagTilingData.l1CustomMm12 = is_mla_headdim && !deterministic && !has_softcap && has_attn_mask &&
                                 fagTilingData.qSeqlen >= 512 && fagTilingData.kvSeqlen >= 512 &&
                                 fagTilingData.s1CvInner == 512 && fagTilingData.s2CvInner == 512;

    // MM12 and P/dS NZ formatting is independent of L1Custom dispatch.
    fagTilingData.mm1IsNZOut =
        fagTilingData.l1CustomMm12 ||
        (is_mla_headdim && fagTilingData.vHeadDim == 128 && !deterministic && !has_softcap &&
         fagTilingData.keepProb == 1.0f && !is_varlen_q && !is_bnsd && fagTilingData.qSeqlen < 1024 &&
         fagTilingData.kvSeqlen < 1024 && fagTilingData.kvSeqlen % 128 != 0);

    if (is_mla_headdim) {
        blockDim = static_cast<uint32_t>(fagTilingData.aicNum);
    }
    for (const auto& tensor : {q, k, v, out, dout}) {
        TORCH_CHECK(tensor.stride(is_varlen_q ? 0 : 1) >= tensor.size(-1), "mha_bwd: token rows must not overlap");
    }
    auto tensor_strides = [is_varlen_q](const at::Tensor& tensor) {
        return FagTensorStrides{is_varlen_q ? 0 : tensor.stride(0), tensor.stride(is_varlen_q ? 0 : 1),
                                tensor.stride(is_varlen_q ? 1 : 2)};
    };
    fagTilingData.inputStrides = {tensor_strides(q),    tensor_strides(k),   tensor_strides(v),
                                  tensor_strides(dout), tensor_strides(out), 1};
    // The short head-owned path can initialize every output with its first write.
    fagTilingData.fullPackedTensors = is_mla_headdim && is_varlen_q && q.size(0) == fagTilingData.t1 &&
                                      k.size(0) == fagTilingData.t2 && v.size(0) == fagTilingData.t2;
    fagTilingData.actualSeqQlen.clear();
    fagTilingData.actualSeqKvlen.clear();
    std::memcpy(tiling_cpu_tensor.data_ptr<uint8_t>(), &fagTilingData, sizeof(FAGTilingData));
    at::Tensor tiling_gpu_tensor = tiling_cpu_tensor.to(at::Device(at::kPrivateUse1));

    uint64_t workspaceSize = static_cast<uint64_t>(fagTilingData.workspaceSize);
    TORCH_CHECK(workspaceSize > 0, "mha_bwd: invalid workspace size from tiling.");
    at::Tensor workspace_tensor =
        at::empty({static_cast<long>(workspaceSize)}, at::device(at::kPrivateUse1).dtype(at::kByte));

    // MLA 按 device 缓存 2048x2048 常量三角 mask，避免重复构造与 H2D 拷贝。
    // 普通分支继续按原有路径构造 mask。
    at::Tensor mask_gpu_tensor;
    if (has_attn_mask) {
        if (is_mla_headdim) {
            mask_gpu_tensor = MakeDeviceTriuMask();
        } else {
            const int64_t mask_dim = FAGTiling::ATTEN_MASK_COMPRESS_DIM;
            mask_gpu_tensor = at::triu(at::ones({mask_dim, mask_dim}, at::device(c10::kCPU).dtype(at::kByte)), 1)
                                  .to(at::Device(at::kPrivateUse1));
        }
    }

    uint64_t fftsAddr{0};
    uint32_t fftsLen{0};
    rtError_t error = rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
    (void)error;
    auto qDevice = static_cast<uint8_t*>(q.data_ptr());
    auto kDevice = static_cast<uint8_t*>(k.data_ptr());
    auto vDevice = static_cast<uint8_t*>(v.data_ptr());
    auto outDevice = static_cast<uint8_t*>(out.data_ptr());
    auto dOutDevice = static_cast<uint8_t*>(dout.data_ptr());
    uint8_t* attenMaskDevice = nullptr;
    if (mask_gpu_tensor.defined()) {
        attenMaskDevice = static_cast<uint8_t*>(const_cast<void*>(mask_gpu_tensor.storage().data()));
    }
    if (is_bnsd) {
        TORCH_CHECK(softmax_lse.scalar_type() == at::kFloat && softmax_lse.device() == q.device(),
                    "mha_bwd: BNSD LSE must be float32 on q device");
    }
    at::Tensor softmax_lse_kernel = softmax_lse;
    if (!is_varlen_q) {
        TORCH_CHECK(softmax_lse.dim() == 3, "mha_bwd: softmax_lse for BSND must be a 3D tensor.");
        TORCH_CHECK(softmax_lse.size(0) == batch_size && softmax_lse.size(1) == nheads &&
                        softmax_lse.size(2) == max_seqlen_q,
                    "mha_bwd: softmax_lse must be BNS in BSND mode.");
        if (!softmax_lse.is_contiguous()) {
            softmax_lse_kernel = softmax_lse.contiguous();
        }
    } else {
        TORCH_CHECK(softmax_lse.dim() == 2, "mha_bwd: softmax_lse for TND must be a 2D tensor.");
        const int64_t total_q = qsizes[0];
        TORCH_CHECK(softmax_lse.size(0) == nheads && softmax_lse.size(1) == total_q,
                    "mha_bwd: softmax_lse must be NT in TND mode.");
        if (!softmax_lse.is_contiguous()) {
            softmax_lse_kernel = softmax_lse.contiguous();
        }
    }
    auto softMaxLseDevice = static_cast<uint8_t*>(softmax_lse_kernel.data_ptr());

    auto workspaceDevice = static_cast<uint8_t*>(const_cast<void*>(workspace_tensor.storage().data()));
    auto tilingDevice = static_cast<uint8_t*>(const_cast<void*>(tiling_gpu_tensor.storage().data()));
    auto dqDevice = static_cast<uint8_t*>(dq.data_ptr());
    auto dkDevice = static_cast<uint8_t*>(dk.data_ptr());
    auto dvDevice = static_cast<uint8_t*>(dv.data_ptr());
    uint8_t* cuSeqQlenDevice = nullptr;
    uint8_t* cuSeqKvlenDevice = nullptr;
    uint8_t* seqUsedQDevice = nullptr;
    uint8_t* seqUsedKvDevice = nullptr;
    if (seqused_q_.has_value()) {
        seqUsedQDevice = static_cast<uint8_t*>(seqused_q_->data_ptr());
    }
    if (seqused_k_.has_value()) {
        seqUsedKvDevice = static_cast<uint8_t*>(seqused_k_->data_ptr());
    }
    at::Tensor seqlenq_gpu_tensor;
    at::Tensor seqlenk_gpu_tensor;
    if (is_varlen_q) {
        seqlenq_gpu_tensor = cu_seqlens_q.slice(0, 1, cu_seqlens_q.size(0)).contiguous();
        seqlenk_gpu_tensor = cu_seqlens_k.slice(0, 1, cu_seqlens_k.size(0)).contiguous();
        cuSeqQlenDevice = static_cast<uint8_t*>(const_cast<void*>(seqlenq_gpu_tensor.data_ptr()));
        cuSeqKvlenDevice = static_cast<uint8_t*>(const_cast<void*>(seqlenk_gpu_tensor.data_ptr()));
    }

    BwdLaunchArgs bwd_args;
    bwd_args.blockDim = blockDim;
    bwd_args.aclStream = aclStream;
    bwd_args.fftsAddr = fftsAddr;
    bwd_args.is_bf16 = is_bf16;
    bwd_args.is_softcap = has_softcap;
    bwd_args.has_attn_mask = has_attn_mask;
    bwd_args.deterministic = deterministic;
    bwd_args.original_qk_gt_v = original_qk_gt_v || q_headdim > v_headdim;
    bwd_args.qk_headdim_kernel = qk_headdim_kernel;
    bwd_args.v_headdim_kernel = v_headdim_kernel;
    bwd_args.dOutDevice = dOutDevice;
    bwd_args.qDevice = qDevice;
    bwd_args.kDevice = kDevice;
    bwd_args.vDevice = vDevice;
    bwd_args.outDevice = outDevice;
    bwd_args.attenMaskDevice = attenMaskDevice;
    bwd_args.softMaxLseDevice = softMaxLseDevice;
    bwd_args.cuSeqQlenDevice = cuSeqQlenDevice;
    bwd_args.cuSeqKvlenDevice = cuSeqKvlenDevice;
    bwd_args.seqUsedQDevice = seqUsedQDevice;
    bwd_args.seqUsedKvDevice = seqUsedKvDevice;
    bwd_args.dqDevice = dqDevice;
    bwd_args.dkDevice = dkDevice;
    bwd_args.dvDevice = dvDevice;
    bwd_args.workspaceDevice = workspaceDevice;
    bwd_args.tilingDevice = tilingDevice;
    const fa_profile::DispatchProfile profile(aclStream, blockDim,
                                              {&dout, &q, &k, &v, &out, &mask_gpu_tensor, &softmax_lse,
                                               &seqlenq_gpu_tensor, &seqlenk_gpu_tensor, fa_profile::Tensor(seqused_q_),
                                               fa_profile::Tensor(seqused_k_)},
                                              {&dq, &dk, &dv});
    // Keep v3/v4 on the same CATLASS backward route.
    if (is_varlen_q) {
        launch_bwd<TND>(bwd_args);
    } else if (is_bnsd) {
        launch_bwd<BNSD>(bwd_args);
    } else {
        launch_bwd<BSND>(bwd_args);
    }

    auto opts = q.options();
    auto softmax_d = torch::empty({batch_size, nheads, max_seqlen_q}, opts.dtype(at::kFloat));
    return {dq, dk, dv, softmax_d};
}

// ---------------------------------------------------------------------------
// Split-attention combine (flash_attn_combine / fwd_combine).
//
// The FA2/FA3/FA4 forward kernels already merge FlashDecode partials inside
// their own workspace; that path is gated to paged-KV/TND decode shapes and its
// buffers are not caller-visible. This operator is the standalone, public
// counterpart: it consumes caller-owned dense fp16/bf16/fp32 partials
// (num_splits, B, S, H, D) or (num_splits, T, H, D) and mirrors the NV
// flash_attn_3::fwd_combine contract.
// ---------------------------------------------------------------------------
std::vector<at::Tensor> mha_combine(at::Tensor out_partial, at::Tensor lse_partial,
                                    std::optional<at::Tensor> out_ = std::nullopt,
                                    std::optional<at::ScalarType> out_dtype_ = std::nullopt,
                                    std::optional<at::Tensor> cu_seqlens = std::nullopt,
                                    std::optional<at::Tensor> seqused = std::nullopt,
                                    std::optional<at::Tensor> virtual_batch_idx = std::nullopt, bool return_lse = true)
{
    TORCH_CHECK(out_partial.device().type() == at::kPrivateUse1, "out_partial must be on NPU");
    TORCH_CHECK(lse_partial.device().type() == at::kPrivateUse1, "lse_partial must be on NPU");
    const auto partial_dtype = out_partial.scalar_type();
    TORCH_CHECK(partial_dtype == at::kFloat || partial_dtype == at::kHalf || partial_dtype == at::kBFloat16,
                "out_partial must be fp16, bf16, or fp32");
    if (partial_dtype != at::kFloat) {
        out_partial = out_partial.to(at::kFloat);
    }
    TORCH_CHECK(lse_partial.scalar_type() == at::kFloat, "Attention combine function only support fp32 data type");
    TORCH_CHECK(out_partial.dim() == 4 || out_partial.dim() == 5, "out_partial must have 4 or 5 dimensions");
    TORCH_CHECK(out_partial.stride(-1) == 1, "Input tensor must have contiguous last dimension");

    const bool is_dense = out_partial.dim() == 5;
    TORCH_CHECK(lse_partial.dim() == out_partial.dim() - 1,
                "lse_partial must have one dimension less than out_partial");

    const int64_t num_splits = out_partial.size(0);
    TORCH_CHECK(num_splits >= 1, "num_splits must be positive");
    TORCH_CHECK(num_splits <= 256, "FlashAttention combine only supports num_splits at most 256");

    int64_t batch_size = 1;
    int64_t seqlen = 0;
    int64_t num_heads = 0;
    int64_t head_dim = 0;
    if (is_dense) {
        batch_size = out_partial.size(1);
        seqlen = out_partial.size(2);
        num_heads = out_partial.size(3);
        head_dim = out_partial.size(4);
        TORCH_CHECK(lse_partial.size(0) == num_splits && lse_partial.size(1) == batch_size &&
                        lse_partial.size(2) == seqlen && lse_partial.size(3) == num_heads,
                    "lse_partial shape must match out_partial, got lse_partial=", lse_partial.sizes(),
                    " out_partial=", out_partial.sizes());
    } else {
        seqlen = out_partial.size(1);
        num_heads = out_partial.size(2);
        head_dim = out_partial.size(3);
        TORCH_CHECK(lse_partial.size(0) == num_splits && lse_partial.size(1) == seqlen &&
                        lse_partial.size(2) == num_heads,
                    "lse_partial shape must match out_partial, got lse_partial=", lse_partial.sizes(),
                    " out_partial=", out_partial.sizes());
    }

    const auto out_type = out_.has_value() ? out_->scalar_type() : out_dtype_.value_or(partial_dtype);
    TORCH_CHECK(out_type == at::kFloat || out_type == at::kHalf || out_type == at::kBFloat16,
                "Output type must be FP32, FP16 or BF16");

    at::Tensor out;
    if (out_.has_value()) {
        out = out_.value();
        TORCH_CHECK(out.device().type() == at::kPrivateUse1, "out must be on NPU");
        TORCH_CHECK(out.stride(-1) == 1, "Output tensor must have contiguous last dimension");
        if (is_dense) {
            TORCH_CHECK(out.dim() == 4 && out.size(0) == batch_size && out.size(1) == seqlen &&
                            out.size(2) == num_heads && out.size(3) == head_dim,
                        "out shape must be (batch, seqlen, num_heads, head_dim)");
        } else {
            TORCH_CHECK(out.dim() == 3 && out.size(0) == seqlen && out.size(1) == num_heads && out.size(2) == head_dim,
                        "out shape must be (total_q, num_heads, head_dim)");
        }
    } else if (is_dense) {
        out = at::empty({batch_size, seqlen, num_heads, head_dim}, out_partial.options().dtype(out_type));
    } else {
        out = at::empty({seqlen, num_heads, head_dim}, out_partial.options().dtype(out_type));
    }

    // NV returns the combined LSE as (B, S, H) / (T, H) with the seqlen dim
    // contiguous; allocate (B, H, S) / (H, T) and return the transposed view.
    at::Tensor lse_out;
    if (return_lse) {
        if (is_dense) {
            lse_out =
                at::empty({batch_size, num_heads, seqlen}, out_partial.options().dtype(at::kFloat)).transpose(1, 2);
        } else {
            lse_out = at::empty({num_heads, seqlen}, out_partial.options().dtype(at::kFloat)).transpose(0, 1);
        }
    }

    // Accepted for API parity; combine still processes every row independently.
    if (cu_seqlens.has_value()) {
        TORCH_CHECK(cu_seqlens->scalar_type() == at::kInt && cu_seqlens->dim() == 1 && cu_seqlens->numel() >= 2,
                    "cu_seqlens must be a 1-D int32 tensor with at least 2 elements");
    }
    if (seqused.has_value()) {
        TORCH_CHECK(seqused->scalar_type() == at::kInt && seqused->dim() == 1 && seqused->numel() >= 1,
                    "seqused must be a 1-D int32 tensor");
    }
    if (virtual_batch_idx.has_value()) {
        TORCH_CHECK(virtual_batch_idx->device().type() == at::kPrivateUse1 &&
                        virtual_batch_idx->scalar_type() == at::kInt && virtual_batch_idx->dim() == 1 &&
                        virtual_batch_idx->is_contiguous(),
                    "virtual_batch_idx must be a contiguous 1-D int32 NPU tensor");
        if (is_dense) {
            TORCH_CHECK(virtual_batch_idx->numel() == batch_size, "virtual_batch_idx must have batch_size elements");
        }
    }

    if (seqlen == 0 || num_heads == 0) {
        return {out, lse_out};
    }

    const uint32_t ns = static_cast<uint32_t>(num_splits);
    const uint32_t ns_align = (ns + 7U) / 8U * 8U;
    const uint32_t out_bytes = (out_type == at::kFloat) ? 4U : 2U;
    const uint32_t elem_align = (out_bytes == 4U) ? 8U : 16U;
    const uint32_t d_align = (static_cast<uint32_t>(head_dim) + elem_align - 1U) / elem_align * elem_align;
    // Choose tileRows up to 32 while per-tile UB usage stays below 150 KiB.
    const uint64_t per_row =
        static_cast<uint64_t>(ns_align) * 16U + static_cast<uint64_t>(16U + out_bytes + 4U) * d_align;
    uint32_t tile_rows = 8U;
    for (uint32_t candidate : {32U, 24U, 16U, 8U}) {
        if (static_cast<uint64_t>(candidate) * per_row <= 150U * 1024U) {
            tile_rows = candidate;
            break;
        }
    }
    TORCH_CHECK(static_cast<uint64_t>(tile_rows) * per_row <= 150U * 1024U,
                "combine tile exceeds 150 KiB UB budget for head_dim=", head_dim);

    const uint64_t head_batch =
        is_dense ? static_cast<uint64_t>(batch_size) * num_heads : static_cast<uint64_t>(num_heads);
    const uint64_t row_blocks = (static_cast<uint64_t>(seqlen) + tile_rows - 1U) / tile_rows;
    const uint64_t total_tasks = head_batch * row_blocks;
    const uint32_t aiv = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    const uint32_t launch_block_dim =
        static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(aiv, 1U), std::max<uint64_t>(total_tasks, 1U)));

    CombineLaunchArgs args{};
    args.aclStream = c10_npu::getCurrentNPUStream().stream(false);
    uint64_t ffts_addr{0};
    uint32_t ffts_len{0};
    (void)rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
    args.fftsAddr = ffts_addr;
    args.launchBlockDim = launch_block_dim;
    args.isDense = is_dense ? 1U : 0U;
    args.writeLse = return_lse ? 1U : 0U;
    args.numSplits = ns;
    args.batch = static_cast<uint32_t>(batch_size);
    args.seqlen = static_cast<uint32_t>(seqlen);
    args.numHeads = static_cast<uint32_t>(num_heads);
    args.headDim = static_cast<uint32_t>(head_dim);
    args.tileRows = tile_rows;
    args.outPartial = static_cast<uint8_t*>(out_partial.data_ptr());
    args.lsePartial = static_cast<uint8_t*>(lse_partial.data_ptr());
    args.out = static_cast<uint8_t*>(out.data_ptr());
    args.lseOut = return_lse ? static_cast<uint8_t*>(lse_out.data_ptr()) : nullptr;
    args.virtualBatchIdx =
        virtual_batch_idx.has_value() ? static_cast<uint8_t*>(virtual_batch_idx->data_ptr()) : nullptr;
    if (is_dense) {
        args.oSplit = out_partial.stride(0);
        args.oBatch = out_partial.stride(1);
        args.oSeq = out_partial.stride(2);
        args.oHead = out_partial.stride(3);
        args.lSplit = lse_partial.stride(0);
        args.lBatch = lse_partial.stride(1);
        args.lSeq = lse_partial.stride(2);
        args.lHead = lse_partial.stride(3);
        args.outBatch = out.stride(0);
        args.outSeq = out.stride(1);
        args.outHead = out.stride(2);
        args.lseOutBatch = num_heads * seqlen;
        args.lseOutHead = seqlen;
    } else {
        args.oSplit = out_partial.stride(0);
        args.oBatch = 0;
        args.oSeq = out_partial.stride(1);
        args.oHead = out_partial.stride(2);
        args.lSplit = lse_partial.stride(0);
        args.lBatch = 0;
        args.lSeq = lse_partial.stride(1);
        args.lHead = lse_partial.stride(2);
        args.outBatch = 0;
        args.outSeq = out.stride(0);
        args.outHead = out.stride(1);
        args.lseOutBatch = 0;
        args.lseOutHead = seqlen;
    }

    const bool is_fp16 = (out_type == at::kHalf);
    const bool is_bf16 = (out_type == at::kBFloat16);
    fa_profile::TensorInfo profile({&out_partial, &lse_partial, fa_profile::Tensor(virtual_batch_idx)},
                                   {&out, return_lse ? &lse_out : nullptr});
    auto launch_combine = [args, is_fp16, is_bf16, profile = std::move(profile)]() -> int {
        profile(args.aclStream, args.launchBlockDim, [&] {
            if (is_fp16) {
                launch_combine_fp16(args);
            } else if (is_bf16) {
                launch_combine_bf16(args);
            } else {
                launch_combine_fp32(args);
            }
        });
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_combine", launch_combine);
    return {out, lse_out};
}

PYBIND11_MODULE(flash_attn_npu_4, m)
{
    fa_profile::RegisterProfilingCallback();
    m.doc() = "FlashAttention";
    m.def("_clear_device_mask_cache", &ClearDeviceTriuMaskCache);
    py::module_::import("atexit").attr("register")(m.attr("_clear_device_mask_cache"));
    m.def("fwd", &mha_fwd, "Forward pass, with KV-cache");
    m.def("bwd", &mha_bwd, "Backward pass", py::arg("dout"), py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"),
          py::arg("softmax_lse"), py::arg("dq"), py::arg("dk"), py::arg("dv"), py::arg("cu_seqlens_q"),
          py::arg("cu_seqlens_k"), py::arg("seqused_q"), py::arg("seqused_k"), py::arg("max_seqlen_q"),
          py::arg("max_seqlen_k"), py::arg("softmax_scale"), py::arg("is_causal"), py::arg("window_size_left"),
          py::arg("window_size_right"), py::arg("softcap"), py::arg("deterministic"), py::arg("sm_margin"),
          py::arg("layout"), py::arg("original_qk_gt_v") = false);
    m.def("get_scheduler_metadata", &get_scheduler_metadata, "Precompute scheduler metadata (tiling) on AICPU",
          py::arg("batch_size"), py::arg("max_seqlen_q"), py::arg("max_seqlen_k"), py::arg("num_heads_q"),
          py::arg("num_heads_kv"), py::arg("headdim"), py::arg("headdim_v"), py::arg("cache_seqlens"),
          py::arg("cu_seqlens_q"), py::arg("causal"), py::arg("window_left"), py::arg("window_right"),
          py::arg("num_splits"), py::arg("pack_gqa"), py::arg("sm_margin"), py::arg("seqused_q"));
    m.def("fwd_combine", &mha_combine, "Combine split attention partial outputs", py::arg("out_partial"),
          py::arg("lse_partial"), py::arg("out") = py::none(), py::arg("out_dtype") = py::none(),
          py::arg("cu_seqlens") = py::none(), py::arg("seqused") = py::none(),
          py::arg("virtual_batch_idx") = py::none(), py::arg("return_lse") = true);
}
