// Copyright (c) 2026, Minghua Shen.

// ✅ FP16 / BF16
// ✅ Causal mask
// ✅ Paged KV (page_table)
// ✅ MQA / GQA
// ✅ Varlen Q (cu_seqlens_q + max_seqlen_q)
// ✅ return_softmax_lse
// ✅ SWA / window_size (host normalize + MASK_SWA dispatch)
// ✅ num_splits (FlashDecode for paged KV + TND)
// ❌ pack_gqa, min_seqlen_k, gather_kv_indices, learnable_sink
// ✅ softcap (tanh, folded into the online-softmax epilogue)

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>
#include <c10/core/Device.h>
#include <torch/extension.h>

#include "../../profiling/fa_profiled_command.hpp"
#include "acl/acl.h"
#include "fwd_dispatch.hpp"
#include "tiling.cpp"
#include "tilingdata.h"
#include "../attention_window.h"
#include "torch_npu/csrc/core/npu/CachingHostAllocator.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_from_tensors.hpp"
#include "host_h2d.hpp"
#include "fa_metadata_args.h"

// The write-runtime AICPU kernel is launched from aicpu_launch.cpp (ASC TU);
// this file is compiled as part of the host TU flash_api.cpp and must not use
// ASC launch syntax.
#include "aicpu_launch.hpp"

template <typename Writer>
static at::Tensor GetSchedulerMetadataImpl(FAMetadataArgs args, const at::Tensor& cache_seqlens,
                                           const std::optional<at::Tensor>& cu_seqlens_q,
                                           const std::optional<at::Tensor>& seqused_q, const at::Tensor& runtime,
                                           const at::Tensor& launch_cu_seqlens_k, const char* kv_name, Writer&& write);

#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

using flash_attn_npu_950_v4::fill_inference_context;
using flash_attn_npu_950_v4::SeqlenScratch;

std::vector<at::Tensor> mha_fwd(at::Tensor q, at::Tensor k, at::Tensor v, std::optional<at::Tensor> q_v_,
                                std::optional<at::Tensor> out_, std::optional<at::Tensor> cu_seqlens_q_,
                                std::optional<at::Tensor> cu_seqlens_k_, std::optional<at::Tensor> seqused_q_,
                                std::optional<at::Tensor> seqused_k_, std::optional<int64_t> max_seqlen_q_,
                                std::optional<int64_t> max_seqlen_k_, std::optional<int64_t> min_seqlen_k_,
                                std::optional<at::Tensor> page_table_, std::optional<at::Tensor> gather_kv_indices_,
                                std::optional<float> softmax_scale_, bool is_causal, int64_t window_size_left,
                                int64_t window_size_right, float softcap, int64_t num_splits,
                                std::optional<bool> pack_gqa_, std::optional<at::Tensor> learnable_sink_,
                                bool return_lse, std::optional<at::Tensor> scheduler_metadata_, int64_t layout,
                                std::optional<at::Tensor> q_descale_, std::optional<at::Tensor> k_descale_,
                                std::optional<at::Tensor> v_descale_, bool build_scheduler_metadata)
{
    // ============================================================
    // 0. Device guard + stream + AIC core count
    // ============================================================
    const c10::OptionalDeviceGuard device_guard(device_of(q));
    const auto current_stream = c10_npu::getCurrentNPUStream();
    auto aclStream = current_stream.stream(false);
    const bool async_h2d = fa950_host::AsyncH2DEnabled();
    const auto record_pinned_host = [&](const at::Tensor& host) {
        if (!async_h2d) {
            return false;
        }
        const auto& storage = host.storage().data_ptr();
        return at_npu::native::CachingHostAllocator_recordEvent(storage.get(), storage.get_context(), current_stream);
    };
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    const uint32_t blockDim = platform->GetCoreNumAic();
    // L2 capacity drives the contiguous-prefill working-set gate; 0 if unknown.
    uint64_t l2Bytes = 0U;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2Bytes);
    const bool use_scheduler_metadata = build_scheduler_metadata || scheduler_metadata_.has_value();
    TORCH_CHECK(!build_scheduler_metadata || !scheduler_metadata_.has_value(),
                "cannot request both automatic and supplied scheduler metadata");

    // ============================================================
    // 1. dtype + stride sanity
    // ============================================================
    auto q_dtype = q.dtype();
    const bool is_bf16 = (q_dtype == torch::kBFloat16);
    const bool is_fp16 = (q_dtype == torch::kFloat16);
    const uint32_t quantMode = q.scalar_type() == at::ScalarType::Float8_e4m3fn ? 1U : 0U;
    TORCH_CHECK(is_bf16 || is_fp16 || quantMode == 1, "FlashAttention only supports FP16, BF16 and FP8_E4M3FN inputs");
    TORCH_CHECK(quantMode == 1 || (!q_descale_ && !k_descale_ && !v_descale_),
                "descales are only supported for FP8_E4M3FN inputs");
    TORCH_CHECK(q.device().type() == at::kPrivateUse1, "query must be on NPU");
    TORCH_CHECK(k.device() == q.device() && v.device() == q.device(),
                "query, key and value must be on the same NPU device");
    TORCH_CHECK(k.dtype() == q_dtype, "query and key must have the same dtype");
    TORCH_CHECK(v.dtype() == q_dtype, "query and value must have the same dtype");
    CHECK_CONTIGUOUS(q);
    if (!page_table_.has_value() || quantMode != 0) {
        CHECK_CONTIGUOUS(k);
        CHECK_CONTIGUOUS(v);
    }

    // ============================================================
    // 2. reject list
    // ============================================================
    TORCH_CHECK(!min_seqlen_k_.has_value(), "950 backend (v4) does not support min_seqlen_k");
    TORCH_CHECK(!gather_kv_indices_.has_value(), "950 backend (v4) does not support gather_kv_indices");
    TORCH_CHECK(!learnable_sink_.has_value(), "950 backend (v4) does not support learnable_sink");
    TORCH_CHECK(num_splits >= 0 && num_splits <= static_cast<int64_t>(blockDim),
                "950 backend (v4) requires num_splits in [0, ", blockDim, "]");
    TORCH_CHECK(!pack_gqa_.has_value() || !pack_gqa_.value(), "950 backend (v4) does not support pack_gqa");

    // ============================================================
    // 3. paged / varlen mode + per-tensor checks
    // ============================================================
    const bool paged_KV = page_table_.has_value();
    const bool is_varlen_q = cu_seqlens_q_.has_value();
    const bool is_varlen_kv = cu_seqlens_k_.has_value();
    const bool is_softcap = softcap > 0.0f;

    at::Tensor cu_seqlens_q, cu_seqlens_k, page_table, seqlens_k;

    if (paged_KV) {
        page_table = page_table_.value();
        TORCH_CHECK(page_table.device() == q.device(), "page_table must be on the same NPU device as query");
        TORCH_CHECK(page_table.dtype() == torch::kInt32, "page_table must have dtype int32");
        CHECK_CONTIGUOUS(page_table);
    }
    if (is_varlen_q) {
        cu_seqlens_q = cu_seqlens_q_.value();
        CHECK_CONTIGUOUS(cu_seqlens_q);
        TORCH_CHECK(cu_seqlens_q.device() == q.device(), "cu_seqlens_q must be on the query NPU device");
        TORCH_CHECK(cu_seqlens_q.dtype() == torch::kInt32, "cu_seqlens_q must have dtype int32");
        TORCH_CHECK(cu_seqlens_q.dim() == 1, "cu_seqlens_q must be rank 1");
        TORCH_CHECK(max_seqlen_q_.has_value(), "max_seqlen_q must be provided if cu_seqlens_q is provided");
    }
    if (is_varlen_kv) {
        cu_seqlens_k = cu_seqlens_k_.value();
        CHECK_CONTIGUOUS(cu_seqlens_k);
        TORCH_CHECK(cu_seqlens_k.device() == q.device(), "cu_seqlens_k must be on the query NPU device");
        TORCH_CHECK(cu_seqlens_k.dtype() == torch::kInt32, "cu_seqlens_k must have dtype int32");
        TORCH_CHECK(cu_seqlens_k.dim() == 1, "cu_seqlens_k must be rank 1");
        TORCH_CHECK(!paged_KV, "If cu_seqlens_k is passed in, paged table is not supported");
    }
    TORCH_CHECK(seqused_k_.has_value() || is_varlen_kv,
                "950 backend (v4) requires seqused_k when cu_seqlens_k is absent");
    seqlens_k = seqused_k_.has_value() ? seqused_k_.value() : cu_seqlens_k;
    CHECK_CONTIGUOUS(seqlens_k);
    TORCH_CHECK(seqlens_k.device() == q.device(), "KV lengths must be on the query NPU device");
    TORCH_CHECK(seqlens_k.dtype() == torch::kInt32, "seqused_k must have dtype int32");
    TORCH_CHECK(seqlens_k.dim() == 1, "seqused_k must be rank 1");
    // seqused_q caps the *used* Q lengths; the packed region layout stays on cu.
    if (seqused_q_.has_value()) {
        TORCH_CHECK(is_varlen_q, "seqused_q requires cu_seqlens_q");
        const at::Tensor& used_q = seqused_q_.value();
        TORCH_CHECK(used_q.dtype() == torch::kInt32, "seqused_q must have dtype int32");
        TORCH_CHECK(used_q.dim() == 1, "seqused_q must be rank 1");
        CHECK_CONTIGUOUS(used_q);
        TORCH_CHECK(used_q.device() == q.device(), "seqused_q must be on the query NPU device");
    }
    TORCH_CHECK(softcap >= 0.0f, "softcap must be non-negative (0.0 disables softcap)");

    // ============================================================
    // 4. Shape extraction
    // ============================================================
    const int64_t expected_q_dim = is_varlen_q ? 3 : 4;
    const int64_t expected_kv_dim = (is_varlen_q && !paged_KV) ? 3 : 4;
    TORCH_CHECK(q.dim() == expected_q_dim, "query must be rank ", expected_q_dim,
                is_varlen_q ? " in TND layout" : " in BSND layout");
    TORCH_CHECK(k.dim() == expected_kv_dim && v.dim() == expected_kv_dim, "key and value must both be rank ",
                expected_kv_dim);
    TORCH_CHECK(k.dim() == v.dim(), "key and value must have the same rank");
    if (is_varlen_q) {
        TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_q.numel() >= 2,
                    "cu_seqlens_q must be a rank-1 tensor with at least two elements");
    }

    // ============================================================
    // 5. Extract logical dimensions
    // ============================================================
    const auto sizes = q.sizes();
    int batch_size, seqlen_q, num_heads, head_size_q;
    if (is_varlen_q) {
        batch_size = static_cast<int>(cu_seqlens_q.size(0)) - 1;
        seqlen_q = static_cast<int>(max_seqlen_q_.value());
        num_heads = static_cast<int>(sizes[1]);
        head_size_q = static_cast<int>(sizes[2]);
    } else {
        batch_size = static_cast<int>(sizes[0]);
        seqlen_q = static_cast<int>(sizes[1]);
        num_heads = static_cast<int>(sizes[2]);
        head_size_q = static_cast<int>(sizes[3]);
    }

    // 5b. Layout (FwdLayout, resolved by the Python caller; Q/K/V share one layout)
    TORCH_CHECK(layout >= static_cast<int64_t>(FwdLayout::TND) && layout <= static_cast<int64_t>(FwdLayout::BNSD),
                "950 backend (v4) received an unsupported layout code (", layout, ")");
    const FwdLayout layout_enum = static_cast<FwdLayout>(layout);
    TORCH_CHECK((layout_enum == FwdLayout::TND) == is_varlen_q,
                "950 backend (v4) layout code conflicts with cu_seqlens_q: TND requires it, "
                "BSND and BNSD forbid it");
    if (layout_enum == FwdLayout::BNSD) {
        // BNSD stores heads on dim1 and the sequence on dim2, i.e. the transpose
        // of the BSND reading assigned above.
        num_heads = static_cast<int>(sizes[1]);
        seqlen_q = static_cast<int>(sizes[2]);
    }

    int64_t kv_seqlen_allocated = !paged_KV && k.dim() == 4 ? k.size(1) : 0;
    if (layout_enum == FwdLayout::BNSD) {
        // BNSD requires Q, K and V to share the same rank-4 (B, H, S, D) layout.
        TORCH_CHECK(!paged_KV && !is_varlen_kv && k.dim() == 4 && v.dim() == 4,
                    "950 backend (v4) BNSD layout requires rank-4, non-paged key/value tensors with "
                    "the same (B, H, S, D) layout as the query");
        kv_seqlen_allocated = static_cast<int64_t>(k.size(2));
        TORCH_CHECK(k.size(0) == v.size(0) && k.size(1) == v.size(1) && k.size(2) == v.size(2),
                    "950 backend (v4) BNSD key and value must share batch, head and sequence dimensions "
                    "(the head dimension may differ)");
    }

    if (layout_enum == FwdLayout::BSND && !paged_KV && k.dim() == 4) {
        kv_seqlen_allocated = static_cast<int64_t>(k.size(1));
    }

    const int max_num_blocks_per_seq = !paged_KV ? 0 : static_cast<int>(page_table.size(1));
    const int num_blocks = !paged_KV ? 0 : static_cast<int>(k.size(0));
    const int page_block_size = !paged_KV ? 128 : static_cast<int>(k.size(1));
    const int num_heads_k = layout_enum == FwdLayout::BNSD
                                ? static_cast<int>(k.size(1))
                                : (k.dim() == 3 ? static_cast<int>(k.size(1)) : static_cast<int>(k.size(2)));
    const int head_size_v = static_cast<int>(v.size(-1));

    TORCH_CHECK(batch_size > 0, "batch size must be positive");
    TORCH_CHECK(layout_enum != FwdLayout::TND || paged_KV || k.size(0) == v.size(0),
                "key and value must have the same TND token count");
    const bool empty_query = is_varlen_q && q.size(0) == 0 && seqlen_q == 0;
    TORCH_CHECK((seqlen_q > 0 || empty_query) && num_heads > 0,
                "query sequence length and head count must be positive");
    TORCH_CHECK(layout_enum != FwdLayout::TND || paged_KV || q.size(0) > 0 || empty_query,
                "total_q must be positive when max_seqlen_q is positive");
    TORCH_CHECK(!is_varlen_kv || cu_seqlens_k.numel() == batch_size + 1,
                "cu_seqlens_k must contain batch_size + 1 cumulative offsets");
    TORCH_CHECK(!seqused_q_.has_value() || seqused_q_->numel() == batch_size,
                "seqused_q must contain one Q length per batch");
    TORCH_CHECK(!seqused_k_.has_value() || seqused_k_->numel() == batch_size,
                "seqused_k must contain one KV length per batch");
    const bool kv_is_cumulative = !seqused_k_.has_value();
    TORCH_CHECK(k.size(-1) == head_size_q, "query and key must have the same head dimension");
    const bool d512_heads = head_size_q == 512 && head_size_v == 512;
    TORCH_CHECK((head_size_q >= 1 && head_size_q <= 256) || d512_heads,
                "FlashAttention supports q/k head dimensions in [1, 256] plus exact D512");
    TORCH_CHECK((head_size_v >= 1 && head_size_v <= 256) || d512_heads,
                "FlashAttention supports value head dimensions in [1, 256] plus exact D512");
    TORCH_CHECK(
        !(page_block_size != 128 && page_block_size != 256 && page_block_size != 512 && page_block_size != 1024),
        "FlashAttention only supports page_block_size dimension 128 or 256 or 512 or 1024");
    TORCH_CHECK(num_heads_k > 0, "key/value head count must be positive");
    TORCH_CHECK(num_heads % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");
    if (!is_varlen_q && !paged_KV) {
        TORCH_CHECK(q.size(0) == k.size(0), "query and key/value batch sizes must match in BSND layout");
    }
    if (paged_KV) {
        TORCH_CHECK(num_blocks > 0 && max_num_blocks_per_seq > 0,
                    "paged KV cache and page_table must contain at least one block");
        TORCH_CHECK(page_table.size(0) == batch_size, "page_table batch dimension must match query batch size");
    }

    TORCH_CHECK(quantMode == 0 || (head_size_q == 128 && head_size_v == 128),
                "950 V4 FP8 requires Q/K/V head dimensions of 128");
    uint8_t* qDescale = nullptr;
    uint8_t* kDescale = nullptr;
    uint8_t* vDescale = nullptr;
    auto set_descale = [&](const std::optional<at::Tensor>& scale, uint8_t*& ptr) {
        if (!scale)
            return;
        TORCH_CHECK(scale->device() == q.device() && scale->scalar_type() == at::kFloat,
                    "descale must be FP32 on the query device");
        TORCH_CHECK(scale->dim() == 2 && scale->size(0) == batch_size && scale->size(1) == num_heads_k,
                    "descale must have shape [batch, num_kv_heads]");
        TORCH_CHECK(scale->is_contiguous(), "descale must be contiguous");
        ptr = static_cast<uint8_t*>(scale->data_ptr());
    };
    set_descale(q_descale_, qDescale);
    set_descale(k_descale_, kDescale);
    set_descale(v_descale_, vDescale);
    const auto output_dtype = quantMode == 1 ? at::kBFloat16 : q.scalar_type();
    std::vector<int64_t> output_sizes(q.sizes().begin(), q.sizes().end());
    output_sizes.back() = head_size_v;
    if (layout_enum == FwdLayout::BNSD) {
        // The BNSD zero-copy path reads Q/K/V as (B, H, S, D) but the kernel
        // writes O with BSND addressing, so the returned tensor is a contiguous
        // (B, S, H, D) block equal to the caller's BSND query shape.
        output_sizes = {batch_size, seqlen_q, num_heads, head_size_v};
    }
    at::Tensor out;
    if (out_.has_value()) {
        out = out_.value();
        TORCH_CHECK(out.scalar_type() == output_dtype, "output dtype must be BF16 for FP8, otherwise match inputs");
        TORCH_CHECK(out.device() == q.device(), "output must be on the same device as query");
        TORCH_CHECK(out.sizes().vec() == output_sizes,
                    "output shape must match query except for the last dimension, which must match value");
        CHECK_CONTIGUOUS(out);
    } else {
        out = at::empty(output_sizes, q.options().dtype(output_dtype));
    }

    if (empty_query) {
        auto empty_lse = at::empty(return_lse ? std::vector<int64_t>{num_heads, 0} : std::vector<int64_t>{0},
                                   q.options().dtype(at::kFloat));
        return {out, empty_lse};
    }

    // Host tiling needs sequence lengths on CPU. Precomputed metadata keeps
    // this whole path off graph capture and avoids the D2H synchronization.
    at::Tensor cu_seqlen_q_cpu;
    at::Tensor seqlens_k_cpu;
    bool is_local = false;
    FAInferTilingData tilingData{};
    static_assert(std::is_trivially_copyable<FAInferTilingData>::value,
                  "CPU tiling aggregate must remain trivially copyable");
    // BNSD stores the sequence on dim2 (heads live on dim1), so the KV bound
    // must not be read from dim1 in that case.
    const int64_t declared_k = max_seqlen_k_.value_or(
        paged_KV ? static_cast<int64_t>(max_num_blocks_per_seq) * page_block_size
                 : (layout_enum == FwdLayout::BNSD ? k.size(2) : (k.dim() == 4 ? k.size(1) : k.size(0))));
    fa_window::NormalizeAttentionWindow(is_causal, seqlen_q, declared_k, window_size_left, window_size_right, is_causal,
                                        is_local);
    const uint32_t fdGroupSize = static_cast<uint32_t>(num_heads / num_heads_k);
    const int64_t declared_q_bound = max_seqlen_q_.value_or(seqlen_q);
    uint32_t launchBlockDim = blockDim;
    if (declared_q_bound > 0 && declared_q_bound <= 16 && declared_k < 1024) {
        const uint32_t decodeTaskUpperBound = static_cast<uint32_t>(batch_size) * static_cast<uint32_t>(num_heads);
        if (decodeTaskUpperBound > 0U && decodeTaskUpperBound < launchBlockDim) {
            launchBlockDim = decodeTaskUpperBound;
        }
    }
    if (!use_scheduler_metadata) {
        // seqused_q caps the *used* Q lengths; the packed region layout stays on cu.
        at::Tensor seqused_q_cpu;
        if (is_varlen_q) {
            cu_seqlen_q_cpu = cu_seqlens_q.to(at::Device(at::kCPU));
        }
        if (is_varlen_q && seqused_q_.has_value()) {
            seqused_q_cpu = seqused_q_->to(at::Device(at::kCPU)).to(at::kInt).contiguous();
        }
        seqlens_k_cpu = seqlens_k.to(at::Device(at::kCPU));
        int64_t min_q_seqlen = std::numeric_limits<int64_t>::max();
        int64_t max_q_seqlen = 0;
        int64_t max_kv_seqlen = 0;
        const int32_t* q_cu_ptr = is_varlen_q ? cu_seqlen_q_cpu.data_ptr<int32_t>() : nullptr;
        const int32_t* q_used_ptr = seqused_q_cpu.defined() ? seqused_q_cpu.data_ptr<int32_t>() : nullptr;
        const int32_t* kv_len_ptr = seqlens_k_cpu.data_ptr<int32_t>();
        for (int batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
            const int64_t q_len =
                q_used_ptr != nullptr
                    ? static_cast<int64_t>(q_used_ptr[batch_idx])
                    : (is_varlen_q ? static_cast<int64_t>(q_cu_ptr[batch_idx + 1]) - q_cu_ptr[batch_idx] : seqlen_q);
            const int64_t kv_len = kv_is_cumulative
                                       ? static_cast<int64_t>(kv_len_ptr[batch_idx + 1]) - kv_len_ptr[batch_idx]
                                       : kv_len_ptr[batch_idx];
            TORCH_CHECK(q_len > 0 && kv_len > 0, "950 backend (v4) requires positive Q and KV lengths");
            if (q_used_ptr != nullptr) {
                TORCH_CHECK(q_len <= static_cast<int64_t>(q_cu_ptr[batch_idx + 1]) - q_cu_ptr[batch_idx],
                            "seqused_q must lie within the allocated sequence length");
            }
            min_q_seqlen = std::min(min_q_seqlen, q_len);
            max_q_seqlen = std::max(max_q_seqlen, q_len);
            max_kv_seqlen = std::max(max_kv_seqlen, kv_len);
        }
        const bool fd_shape_supported = !is_local && min_q_seqlen > 0 && max_q_seqlen <= 16 && max_kv_seqlen >= 1024 &&
                                        static_cast<uint64_t>(max_q_seqlen) * fdGroupSize <= 128;
        SeqlenScratch scratch;
        optiling::FAInferContext ctx;
        fill_inference_context(ctx, scratch, q, k, v, is_varlen_q ? &cu_seqlen_q_cpu : nullptr,
                               seqused_q_cpu.defined() ? &seqused_q_cpu : nullptr, &seqlens_k_cpu, paged_KV,
                               page_block_size, num_blocks, max_num_blocks_per_seq, is_causal, is_local,
                               is_local ? window_size_left : 0, is_local ? window_size_right : 0, is_varlen_q, is_bf16,
                               batch_size, seqlen_q, num_heads, num_heads_k, head_size_q, head_size_v,
                               softmax_scale_.value_or(1.0f / std::sqrt(static_cast<float>(head_size_q))), softcap,
                               return_lse, layout_enum, quantMode);
        ctx.qTokenOffsets = q_cu_ptr;
        // With both KV inputs, the host has copied only the used lengths. The kernel can read cu_seqlens_k.
        ctx.kTokenOffsets = is_varlen_q && kv_is_cumulative ? kv_len_ptr : nullptr;
        ctx.flashDecodeFlag = num_splits != 1 && fd_shape_supported;
        ctx.numSplits = static_cast<uint32_t>(num_splits);
        ctx.l2Bytes = l2Bytes;
        optiling::FAInferTiling tiler(ctx);
        tiler.SetCoreNum(launchBlockDim);
        tiler.DoTiling(tilingData);
    }

    const uint32_t metadataFdCoreCapacity =
        launchBlockDim < MAX_FD_ACTIVE_CORE_NUM ? launchBlockDim : MAX_FD_ACTIVE_CORE_NUM;
    const uint32_t metadataFdCombineCapacity = blockDim == 0U ? 0U : MAX_FD_COMBINE_TASK_NUM;
    const int64_t declared_q_seqlen = max_seqlen_q_.has_value() ? max_seqlen_q_.value() : seqlen_q;
    const bool metadataDecodeCandidate = use_scheduler_metadata && num_splits != 1 && !is_local &&
                                         declared_q_seqlen > 0 && declared_q_seqlen <= 16 &&
                                         static_cast<uint64_t>(declared_q_seqlen) * fdGroupSize <= 128;
    constexpr uint64_t maxFdRows = 128;
    uint64_t metadataFdWorkspaceSize = 0;
    if (metadataDecodeCandidate && metadataFdCoreCapacity >= 2U && metadataFdCombineCapacity > 0U) {
        const uint64_t partialCapacity = MAX_FD_PARTIAL_NUM;
        const uint64_t partialLseSize = partialCapacity * maxFdRows * sizeof(float);
        const uint64_t partialOOffset = optiling::AlignUpU64(partialLseSize, optiling::FD_WORKSPACE_ALIGNMENT);
        metadataFdWorkspaceSize = partialOOffset + partialCapacity * maxFdRows * head_size_v * sizeof(float);
    }
    const bool flashDecodeEnabled =
        use_scheduler_metadata ? (metadataFdWorkspaceSize != 0U) : tilingData.flashDecodeFlag != 0U;

    // ============================================================
    // 8. Allocate output-side buffers on NPU
    // ============================================================
    uint64_t workspaceSize = 0;
    if (use_scheduler_metadata) {
        workspaceSize = metadataFdWorkspaceSize;
    } else if (flashDecodeEnabled) {
        workspaceSize = tilingData.workSpaceSize;
    }
    at::Tensor workspace;
    if (workspaceSize != 0) {
        workspace = at::empty({static_cast<int64_t>(workspaceSize)}, at::device(at::kPrivateUse1).dtype(at::kByte));
    }

    at::Tensor softmaxlse;
    if (return_lse && is_varlen_q) {
        softmaxlse = at::empty({num_heads, sizes[0]}, at::device(at::kPrivateUse1).dtype(at::kFloat));
    } else if (return_lse) {
        softmaxlse = at::empty({batch_size, num_heads, seqlen_q}, at::device(at::kPrivateUse1).dtype(at::kFloat));
    } else {
        softmaxlse = at::empty({0}, at::device(at::kPrivateUse1).dtype(at::kFloat));
    }

    // ============================================================
    // 9. Static scheduling and per-call execution data have separate device ABIs.
    // ============================================================
    at::Tensor tiling_dev;
    at::Tensor runtime_dev;
    FAInferRuntimeData launchRuntime{};
    launchRuntime.numBlocks = num_blocks;
    launchRuntime.blockSize = page_block_size;
    launchRuntime.maxNumBlocksPerBatch = max_num_blocks_per_seq;
    launchRuntime.maskType = is_local ? 2U : (is_causal ? 1U : 0U);
    const float scale = softmax_scale_.value_or(1.0f / std::sqrt(static_cast<float>(head_size_q)));
    launchRuntime.scaleValue = softcap > 0.0f ? 2.0f * scale / softcap : scale;
    launchRuntime.softcapValue = softcap;
    launchRuntime.windowSizeLeft = window_size_left;
    launchRuntime.windowSizeRight = window_size_right;
    launchRuntime.allowFlashDecode = flashDecodeEnabled;
    const auto forward_attrs = FA_DFX_ATTRS(
        {"causal", is_causal}, {"window_size", fa_profile::WindowSize{window_size_left, window_size_right}},
        {"softmax_scale", scale}, {"softcap", softcap}, {"num_splits", num_splits}, {"max_seqlen_q", max_seqlen_q_},
        {"max_seqlen_k", max_seqlen_k_});
    if (use_scheduler_metadata && quantMode == 0) {
        runtime_dev = at::empty({static_cast<int64_t>(sizeof(FAInferRuntimeData))}, q.options().dtype(at::kByte));
    }
    if (build_scheduler_metadata) {
        FAMetadataArgs args{};
        args.cuSeqlensQAddr = is_varlen_q ? reinterpret_cast<uint64_t>(cu_seqlens_q.data_ptr()) : 0;
        args.seqlensQAddr = seqused_q_.has_value() ? reinterpret_cast<uint64_t>(seqused_q_->data_ptr()) : 0;
        args.seqlensKAddr = reinterpret_cast<uint64_t>(seqlens_k.data_ptr());
        args.batch = batch_size;
        args.numHeads = num_heads;
        args.numHeadsK = num_heads_k;
        args.embeddingSize = head_size_q;
        args.embeddingSizeV = head_size_v;
        args.maxQSeqlen = seqlen_q;
        args.maskType = launchRuntime.maskType;
        args.blockDim = launchBlockDim;
        args.isVarlen = is_varlen_q;
        args.isVarlenKv = kv_is_cumulative;
        args.numSplits = num_splits;
        args.hasSequsedQ = seqused_q_.has_value();
        args.quantMode = quantMode;
        args.layout = static_cast<uint32_t>(layout_enum);
        args.pagedCacheFlag = paged_KV ? 1U : 0U;
        args.l2Bytes = l2Bytes;
        args.windowSizeLeft = window_size_left;
        args.windowSizeRight = window_size_right;
        if (runtime_dev.defined()) {
            args.runtimeAddr = reinterpret_cast<uint64_t>(runtime_dev.data_ptr());
            if (is_varlen_q) {
                launchRuntime.coreStartOffsetMask =
                    CORE_START_Q_OFFSET_VALID | (is_varlen_kv ? CORE_START_K_OFFSET_VALID : 0U);
            }
            args.runtime = launchRuntime;
        }
        tiling_dev = GetSchedulerMetadataImpl(args, seqlens_k, cu_seqlens_q_, seqused_q_, runtime_dev, cu_seqlens_k,
                                              kv_is_cumulative ? "cu_seqlens_k" : "seqused_k", forward_attrs);
    } else if (scheduler_metadata_.has_value()) {
        const auto& metadata = scheduler_metadata_.value();
        TORCH_CHECK(metadata.device() == q.device() && metadata.dtype() == at::kByte && metadata.is_contiguous(),
                    "scheduler_metadata must be a contiguous NPU byte tensor");
        TORCH_CHECK(metadata.nbytes() == fa_metadata::MetadataBytes(false),
                    "scheduler_metadata has incompatible mask/layout size");
        // Alias only the read-only scheduling buffer. Each forward owns a small
        // runtime buffer, so different streams never overwrite shared metadata.
        tiling_dev = metadata;
        if (quantMode == 0) {
            FARuntimeArgs runtimeArgs{reinterpret_cast<uint64_t>(runtime_dev.data_ptr()), launchRuntime};
            fa_profile::RunAiCpu("ascendc_fa_write_runtime",
                                 {"950/FA4/WriteFARuntime", FA_DFX_IN(), FA_DFX_OUT(runtime_dev), forward_attrs},
                                 [runtimeArgs, aclStream]() mutable {
                                     fa_aicpu::fa_write_runtime_launch(&runtimeArgs, sizeof(runtimeArgs), aclStream);
                                 });
            c10_npu::NPUCachingAllocator::recordStream(runtime_dev.storage().data_ptr(),
                                                       c10_npu::getCurrentNPUStream());
        }
        c10_npu::NPUCachingAllocator::recordStream(tiling_dev.storage().data_ptr(), c10_npu::getCurrentNPUStream());
    } else {
        tilingData.allowFlashDecode = flashDecodeEnabled;
        const auto& schedule = static_cast<const FAInferStaticTilingData&>(tilingData);
        const auto& runtime = static_cast<const FAInferRuntimeData&>(tilingData);
        at::Tensor tiling_cpu = at::empty({static_cast<int64_t>(sizeof(schedule))},
                                          at::device(c10::kCPU).dtype(at::kByte).pinned_memory(async_h2d));
        std::memcpy(tiling_cpu.data_ptr<uint8_t>(), &schedule, sizeof(schedule));
        const bool tiling_async = record_pinned_host(tiling_cpu);
        tiling_dev = tiling_cpu.to(q.device(), at::kByte, /*non_blocking=*/tiling_async);
        if (quantMode == 0) {
            at::Tensor runtime_cpu = at::empty({static_cast<int64_t>(sizeof(runtime))},
                                               at::device(c10::kCPU).dtype(at::kByte).pinned_memory(async_h2d));
            std::memcpy(runtime_cpu.data_ptr<uint8_t>(), &runtime, sizeof(runtime));
            const bool runtime_async = record_pinned_host(runtime_cpu);
            runtime_dev = runtime_cpu.to(q.device(), at::kByte, /*non_blocking=*/runtime_async);
        }
    }

    // ============================================================
    // 10. Launch via launch_fwd
    // ============================================================
    const Format fmt = static_cast<Format>(layout_enum);
    const MaskCategory mask_category =
        is_local ? MaskCategory::MASK_SWA : (is_causal ? MaskCategory::MASK_CAUSAL : MaskCategory::NO_MASK);

    // device pointers
    auto qDev = static_cast<uint8_t*>(q.data_ptr());
    auto kDev = static_cast<uint8_t*>(k.data_ptr());
    auto vDev = static_cast<uint8_t*>(v.data_ptr());
    auto oDev = static_cast<uint8_t*>(out.data_ptr());
    auto lseDev = return_lse ? static_cast<uint8_t*>(softmaxlse.data_ptr()) : oDev;
    auto wsDev = workspace.defined() ? workspace.data_ptr<uint8_t>() : nullptr;
    auto tilDev = static_cast<uint8_t*>(tiling_dev.data_ptr());
    auto runtimeDev = quantMode == 0 ? static_cast<uint8_t*>(runtime_dev.data_ptr()) : nullptr;

    const auto i64_npu = at::device(at::kPrivateUse1).dtype(at::kLong);
    at::Tensor q_seq_i64 = is_varlen_q ? cu_seqlens_q : at::empty({batch_size}, i64_npu);

    at::Tensor kv_seq_i64;
    if (is_varlen_kv) {
        kv_seq_i64 = cu_seqlens_k;
    } else if (is_varlen_q && !paged_KV) {
        at::Tensor cu_kv_cpu = at::empty({batch_size + 1}, at::device(c10::kCPU).dtype(at::kInt));
        auto seqlens_k_cpu = seqlens_k.to(at::Device(at::kCPU));
        const int32_t* p = seqlens_k_cpu.data_ptr<int32_t>();
        int32_t* cu_kv_ptr = cu_kv_cpu.data_ptr<int32_t>();
        cu_kv_ptr[0] = 0;
        for (int i = 0; i < batch_size; ++i) {
            cu_kv_ptr[i + 1] = cu_kv_ptr[i] + p[i];
        }
        kv_seq_i64 = cu_kv_cpu.to(at::Device(at::kPrivateUse1));
    } else {
        kv_seq_i64 = seqlens_k;
    }
    auto qSeqDev = static_cast<uint8_t*>(q_seq_i64.data_ptr());
    auto kvSeqDev = static_cast<uint8_t*>(kv_seq_i64.data_ptr());
    auto seqUsedQDev = seqused_q_.has_value() ? static_cast<uint8_t*>(seqused_q_.value().data_ptr()) : nullptr;
    auto seqUsedKvDev = seqused_k_.has_value() ? static_cast<uint8_t*>(seqused_k_.value().data_ptr()) : nullptr;
    auto blockTableDev = paged_KV ? static_cast<uint8_t*>(page_table.data_ptr()) : nullptr;
    uint8_t* maskDev = nullptr;

    // Causal TND DN only pays off at D=64 (measured: D64 MHA +13%, GQA +8%).
    // At D=72 it regresses ~25%, at D=128 ~26%, and D=256 is neutral; keep
    // those on the generic FAInfer causal path. Non-causal TND keeps DN
    // (e.g. D72 non-causal DN is ~16% faster than the generic path).
    const bool tnd_causal_bypass =
        is_causal && (fmt == Format::TND) && !(head_size_q == 64 && head_size_v == 64);
    const bool enableDN = (!is_local) && (head_size_q <= 256) && (head_size_v <= 256) &&
                          !tnd_causal_bypass;

    FwdLaunchArgs fwdArgs{
        is_bf16,   fmt,      mask_category, paged_KV,     enableDN,     return_lse,    is_softcap, launchBlockDim,
        aclStream, qDev,     kDev,          vDev,         maskDev,      blockTableDev, oDev,       lseDev,
        qSeqDev,   kvSeqDev, seqUsedQDev,   seqUsedKvDev, wsDev,        tilDev,        runtimeDev, kv_seqlen_allocated,
        quantMode, qDescale, kDescale,      vDescale,     launchRuntime};
    fwdArgs.storage =
        FwdStorageParams{static_cast<uint64_t>(paged_KV ? k.stride(0) : 0),
                         static_cast<uint64_t>(paged_KV ? v.stride(0) : 0),
                         static_cast<uint64_t>(paged_KV ? k.stride(1) : 0),
                         static_cast<uint64_t>(paged_KV ? v.stride(1) : 0),
                         static_cast<uint64_t>(paged_KV ? k.stride(2) : 0),
                         static_cast<uint64_t>(paged_KV ? v.stride(2) : 0),
                         static_cast<uint64_t>(layout_enum == FwdLayout::TND ? q.size(0) : batch_size * seqlen_q)};
    fwdArgs.kv_bnbd = paged_KV && quantMode == 0 && k.stride(1) == head_size_q &&
                      k.stride(2) == static_cast<int64_t>(page_block_size) * head_size_q;
    fa_profile::RunAiCore(
        "ascendc_fa_infer", fwdArgs.stream, fwdArgs.block_dim,
        {quantMode == 1 ? "950/FA4/FAInferDnQuant" : "950/FA4/FAInfer",
         FA_DFX_IN({"q", q}, {"k", k}, {"v", v}, {"page_table", page_table}, {"cu_seqlens_q", cu_seqlens_q},
                   {"cu_seqlens_k", cu_seqlens_k}, {"seqused_q", seqused_q_}, {"seqused_k", seqused_k_},
                   {"scheduler_metadata", scheduler_metadata_}, {"scales.q", q_descale_, "q_descale"},
                   {"scales.k", k_descale_, "k_descale"}, {"scales.v", v_descale_, "v_descale"}),
         FA_DFX_OUT(out, return_lse ? &softmaxlse : nullptr),
         fa_profile::ConcatAttrs(forward_attrs, FA_DFX_ATTRS({"return_lse", return_lse}))},
        [fwdArgs] { launch_fwd(fwdArgs); });

    return {out, softmaxlse};
}
