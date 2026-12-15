// Copyright (c) 2026, Minghua Shen.

// ✅ FP16 / BF16
// ✅ Causal mask
// ✅ SWA / window_size (host normalize + MASK_SWA dispatch; kernel Phase 2/3)
// ✅ Paged KV (page_table)
// ✅ MQA / GQA
// ✅ Varlen Q (cu_seqlens_q + max_seqlen_q)
// ✅ return_softmax_lse
// ✅ num_splits (FlashDecode for paged KV + TND)
// ✅ scheduler_metadata for non-FD execution
// ❌ pack_gqa, leftpad_k

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <c10/core/Device.h>
#include <torch/extension.h>

#include "../../profiling/fa_profiled_command.hpp"
#include "acl/acl.h"
#include "fwd_dispatch.hpp"
#include "tiling.cpp"
#include "tilingdata.h"
#include "fa_metadata_args.h"
#include "device_triu_mask.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "../../fa3_custom_mask.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_from_tensors.hpp"

#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

using flash_attn_npu_950_v3::fill_inference_context;
using flash_attn_npu_950_v3::SeqlenScratch;

std::vector<at::Tensor>
mha_fwd(at::Tensor q, at::Tensor k, at::Tensor v, std::optional<at::Tensor> k_new_, std::optional<at::Tensor> v_new_,
        std::optional<at::Tensor> q_v_, std::optional<at::Tensor> out_, std::optional<at::Tensor> cu_seqlens_q_,
        std::optional<at::Tensor> cu_seqlens_k_, std::optional<at::Tensor> cu_seqlens_k_new_,
        std::optional<at::Tensor> seqused_q_, std::optional<at::Tensor> seqused_k_,
        std::optional<int64_t> max_seqlen_q_, std::optional<int64_t> max_seqlen_k_,
        std::optional<at::Tensor> page_table_, std::optional<at::Tensor> kv_batch_idx_,
        std::optional<at::Tensor> leftpad_k_, std::optional<at::Tensor> rotary_cos_,
        std::optional<at::Tensor> rotary_sin_, std::optional<at::Tensor> seqlens_rotary_,
        std::optional<at::Tensor> q_descale_, std::optional<at::Tensor> k_descale_,
        std::optional<at::Tensor> v_descale_, std::optional<float> softmax_scale_, bool is_causal,
        int64_t window_size_left, int64_t window_size_right, int64_t attention_chunk, float softcap,
        bool is_rotary_interleaved, std::optional<at::Tensor> scheduler_metadata_, int64_t num_splits,
        std::optional<bool> pack_gqa_, int64_t sm_margin, bool return_softmax_lse, int64_t layout,
        std::optional<at::Tensor> attn_mask_, std::optional<at::Tensor> attn_mask_packed_keep_, bool auto_kv_metadata)
{
    // ============================================================
    // 0. Device guard + stream + AIC core count
    // ============================================================
    const c10::OptionalDeviceGuard device_guard(device_of(q));
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);
    const uint32_t blockDim = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();

    // ============================================================
    // 1. dtype + stride sanity
    // ============================================================
    auto q_dtype = q.dtype();
    const bool is_bf16 = (q_dtype == torch::kBFloat16);
    const bool is_fp16 = (q_dtype == torch::kFloat16);
    const uint32_t quantMode = q_dtype == at::ScalarType::Float8_e4m3fn ? 1U : 0U;
    TORCH_CHECK(is_bf16 || is_fp16 || quantMode == 1, "FlashAttention only supports FP16, BF16 and FP8_E4M3FN inputs");
    TORCH_CHECK(q.device().type() == at::kPrivateUse1, "query must be on NPU");
    TORCH_CHECK(k.device() == q.device() && v.device() == q.device(),
                "query, key and value must be on the same NPU device");
    TORCH_CHECK(k.dtype() == q_dtype, "query and key must have the same dtype");
    TORCH_CHECK(v.dtype() == q_dtype, "query and value must have the same dtype");
    CHECK_CONTIGUOUS(q);
    if (!page_table_.has_value() || quantMode == 1) {
        CHECK_CONTIGUOUS(k);
        CHECK_CONTIGUOUS(v);
    }

    // ============================================================
    // 2. reject list
    // ============================================================
    TORCH_CHECK(!leftpad_k_.has_value(), "950 backend (v3) does not support leftpad_k");
    TORCH_CHECK(!rotary_cos_.has_value() && !rotary_sin_.has_value() && !seqlens_rotary_.has_value(),
                "950 backend (v3) does not support rotary embedding");
    TORCH_CHECK(quantMode == 1 || (!q_descale_ && !k_descale_ && !v_descale_),
                "descales are only supported for FP8_E4M3FN inputs");
    TORCH_CHECK(attention_chunk == 0, "950 backend (v3) does not support attention_chunk");
    TORCH_CHECK(num_splits >= 0 && num_splits <= static_cast<int64_t>(blockDim),
                "950 backend (v3) requires num_splits in [0, ", blockDim, "]");
    if (scheduler_metadata_.has_value()) {
        TORCH_CHECK(num_splits <= 1, "950 backend (v3) scheduler_metadata does not support "
                                     "explicit FlashDecode splits");
    }
    TORCH_CHECK(!pack_gqa_.has_value() || !pack_gqa_.value(), "950 backend (v3) does not support pack_gqa");

    // ============================================================
    // 3. paged / varlen mode + per-tensor + softcap checks
    // ============================================================
    const bool paged_KV = page_table_.has_value();
    const bool is_varlen_q = cu_seqlens_q_.has_value();
    const bool is_varlen_kv = cu_seqlens_k_.has_value();
    const bool is_softcap = softcap > 0.0f;

    TORCH_CHECK(!k_new_.has_value() && !v_new_.has_value() && !q_v_.has_value() && !cu_seqlens_k_new_.has_value() &&
                    !kv_batch_idx_.has_value(),
                "950 backend (v3) does not support KV-cache update inputs");
    if (num_splits > 1) {
        TORCH_CHECK(paged_KV && is_varlen_q, "950 backend (v3) num_splits>1 requires paged KV cache and "
                                             "TND varlen query");
    }

    at::Tensor cu_seqlens_q, cu_seqlens_k, page_table, seqlens_k;

    if (paged_KV) {
        page_table = page_table_.value();
        TORCH_CHECK(page_table.dim() == 2, "page_table must be rank 2");
        TORCH_CHECK(page_table.device() == q.device(), "page_table must be on the same NPU device as query");
        TORCH_CHECK(page_table.dtype() == torch::kInt32, "page_table must have dtype int32");
        CHECK_CONTIGUOUS(page_table);
    }
    if (is_varlen_q) {
        cu_seqlens_q = cu_seqlens_q_.value();
        CHECK_CONTIGUOUS(cu_seqlens_q);
        TORCH_CHECK(cu_seqlens_q.device().type() == at::kPrivateUse1, "cu_seqlens_q must be on NPU");
        TORCH_CHECK(cu_seqlens_q.dtype() == torch::kInt32, "cu_seqlens_q must have dtype int32");
        TORCH_CHECK(max_seqlen_q_.has_value(), "max_seqlen_q must be provided if cu_seqlens_q is provided");
    }
    if (is_varlen_kv) {
        cu_seqlens_k = cu_seqlens_k_.value();
        CHECK_CONTIGUOUS(cu_seqlens_k);
        TORCH_CHECK(cu_seqlens_k.device().type() == at::kPrivateUse1, "cu_seqlens_k must be on NPU");
        TORCH_CHECK(cu_seqlens_k.dtype() == torch::kInt32, "cu_seqlens_k must have dtype int32");
        TORCH_CHECK(!paged_KV, "If cu_seqlens_k is passed in, paged table is not supported");
    }
    TORCH_CHECK(seqused_k_.has_value() || is_varlen_kv, "950 backend (v3) requires seqused_k or cu_seqlens_k");
    if (seqused_k_.has_value()) {
        seqlens_k = *seqused_k_;
        CHECK_CONTIGUOUS(seqlens_k);
        TORCH_CHECK(seqlens_k.device().type() == at::kPrivateUse1, "seqused_k must be on NPU");
        TORCH_CHECK(seqlens_k.dtype() == torch::kInt32, "seqused_k must have dtype int32");
        TORCH_CHECK(seqlens_k.dim() == 1, "seqused_k must be rank 1");
    }
    TORCH_CHECK(softcap >= 0.0f, "softcap must be non-negative (0.0 disables softcap)");
    // seqused_q caps the *used* Q lengths; the packed region layout stays on cu.
    if (seqused_q_.has_value()) {
        TORCH_CHECK(is_varlen_q, "seqused_q requires cu_seqlens_q");
        const at::Tensor& used_q = seqused_q_.value();
        TORCH_CHECK(used_q.dtype() == torch::kInt32, "seqused_q must have dtype int32");
        TORCH_CHECK(used_q.dim() == 1, "seqused_q must be rank 1");
        CHECK_CONTIGUOUS(used_q);
        TORCH_CHECK(used_q.device().type() == at::kPrivateUse1, "seqused_q must be on NPU");
    }

    // ============================================================
    // 4. Shape extraction and output tensor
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
    if (is_varlen_kv) {
        TORCH_CHECK(cu_seqlens_k.dim() == 1 && cu_seqlens_k.numel() == cu_seqlens_q.numel(),
                    "cu_seqlens_k must be a rank-1 tensor of length batch_size + 1");
    }
    const auto sizes = q.sizes();
    int batch_size, seqlen_q, num_heads, head_size_q;
    // 4b. Layout (FwdLayout, resolved by the Python caller; Q/K/V share one layout)
    TORCH_CHECK(layout >= static_cast<int64_t>(FwdLayout::TND) && layout <= static_cast<int64_t>(FwdLayout::BNSD),
                "950 backend (v3) received an unsupported layout code (", layout, ")");
    const FwdLayout layout_enum = static_cast<FwdLayout>(layout);
    TORCH_CHECK((layout_enum == FwdLayout::TND) == is_varlen_q,
                "950 backend (v3) layout code conflicts with cu_seqlens_q: TND requires it, "
                "BSND and BNSD forbid it");

    if (layout_enum == FwdLayout::TND) {
        batch_size = static_cast<int>(cu_seqlens_q.size(0)) - 1;
        seqlen_q = static_cast<int>(max_seqlen_q_.value());
        num_heads = static_cast<int>(sizes[1]);
        head_size_q = static_cast<int>(sizes[2]);
    } else {
        batch_size = static_cast<int>(sizes[0]);
        head_size_q = static_cast<int>(sizes[3]);
        if (layout_enum == FwdLayout::BNSD) {
            num_heads = static_cast<int>(sizes[1]);
            seqlen_q = static_cast<int>(sizes[2]);
        } else {
            num_heads = static_cast<int>(sizes[2]);
            seqlen_q = static_cast<int>(sizes[1]);
        }
    }

    int64_t kv_seqlen_allocated = 0;
    if (layout_enum == FwdLayout::BNSD) {
        // BNSD requires Q, K and V to share the same rank-4 (B, H, S, D) layout.
        TORCH_CHECK(!paged_KV && !is_varlen_kv && k.dim() == 4 && v.dim() == 4,
                    "950 backend (v3) BNSD layout requires rank-4, non-paged key/value tensors with "
                    "the same (B, H, S, D) layout as the query");
        kv_seqlen_allocated = static_cast<int64_t>(k.size(2));
        TORCH_CHECK(k.size(0) == v.size(0) && k.size(1) == v.size(1) && k.size(2) == v.size(2),
                    "950 backend (v3) BNSD key and value must share batch, head and sequence dimensions "
                    "(the head dimension may differ)");
    } else if (layout_enum == FwdLayout::BSND && !paged_KV && k.dim() == 4) {
        // Dense BSND cache is [B, S_alloc, H, D]. S_alloc is the physical batch
        // stride; seqused_k / cache_seqlens is only the used prefix.
        TORCH_CHECK(v.dim() == 4 && k.size(0) == v.size(0) && k.size(1) == v.size(1) && k.size(2) == v.size(2),
                    "950 backend (v3) dense BSND key and value must share batch, sequence and head dimensions");
        kv_seqlen_allocated = static_cast<int64_t>(k.size(1));
    }

    const int max_num_blocks_per_seq = !paged_KV ? 0 : static_cast<int>(page_table.size(1));
    const int num_blocks = !paged_KV ? 0 : static_cast<int>(k.size(0));
    const int page_block_size = !paged_KV ? 128 : static_cast<int>(k.size(1));
    // k is 3D TND for flash_attn_varlen_func, but 4D
    // (batch/num_blocks, seqlen/block, kv_heads, head) for flash_attn_with_kvcache.
    const int num_heads_k = layout_enum == FwdLayout::BNSD ? static_cast<int>(k.size(1))
                                                           : static_cast<int>(k.dim() == 3 ? k.size(1) : k.size(2));
    const int head_size_v = static_cast<int>(v.size(-1));

    TORCH_CHECK(batch_size > 0, "batch size must be positive");
    TORCH_CHECK(layout_enum != FwdLayout::TND || paged_KV || k.size(0) == v.size(0),
                "key and value must have the same TND token count");
    const bool empty_query = is_varlen_q && q.size(0) == 0 && seqlen_q == 0;
    TORCH_CHECK((seqlen_q > 0 || empty_query) && num_heads > 0,
                "query sequence length and head count must be positive unless TND total_q=max_seqlen_q=0");
    TORCH_CHECK(!is_varlen_q || q.size(0) > 0 || empty_query, "total_q must be positive when max_seqlen_q is positive");
    TORCH_CHECK(!seqlens_k.defined() || seqlens_k.numel() == batch_size,
                "seqused_k must contain one KV length per batch");
    TORCH_CHECK(k.size(-1) == head_size_q, "query and key must have the same head dimension");
    // D512 opens only the exact Dq=Dk=Dv=512 profile; 257..511 and asymmetric
    // combinations remain rejected by the [1, 256] check.
    const bool d512_heads = (head_size_q == 512 && head_size_v == 512);
    TORCH_CHECK((head_size_q >= 1 && head_size_q <= 256) || d512_heads,
                "FlashAttention supports q/k head dimensions in [1, 256] plus the exact D512 profile (Dq=Dk=Dv=512)");
    TORCH_CHECK((head_size_v >= 1 && head_size_v <= 256) || d512_heads,
                "FlashAttention supports value head dimensions in [1, 256] plus the exact D512 profile (Dq=Dk=Dv=512)");
    TORCH_CHECK(
        !(page_block_size != 128 && page_block_size != 256 && page_block_size != 512 && page_block_size != 1024),
        "FlashAttention only supports page_block_size dimension 128 or 256 or 512 or 1024");
    TORCH_CHECK(num_heads_k > 0, "key/value head count must be positive");
    TORCH_CHECK(num_heads % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");
    if (!is_varlen_q && !paged_KV) {
        TORCH_CHECK(q.size(0) == k.size(0), "query and key/value batch sizes must match in BSND layout");
    }
    if (paged_KV) {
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
        TORCH_CHECK(k.size(0) <= 1 || k.stride(0) >= k.size(1) * k.size(2) * k.size(3),
                    "paged key cache first-axis stride must not overlap physical pages");
        TORCH_CHECK(v.size(0) <= 1 || v.stride(0) >= v.size(1) * v.size(2) * v.size(3),
                    "paged value cache first-axis stride must not overlap physical pages");
        TORCH_CHECK(num_blocks > 0 && max_num_blocks_per_seq > 0,
                    "paged KV cache and page_table must contain at least one block");
        TORCH_CHECK(page_table.size(0) == batch_size, "page_table batch dimension must match query batch size");
    }

    TORCH_CHECK(quantMode == 0 || (head_size_q == 128 && head_size_v == 128),
                "950 V3 FP8 requires Q/K/V head dimensions of 128");
    GM_ADDR qDescale = nullptr;
    GM_ADDR kDescale = nullptr;
    GM_ADDR vDescale = nullptr;
    auto set_descale = [&](const std::optional<at::Tensor>& scale, GM_ADDR& ptr) {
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

    const bool has_custom_mask = attn_mask_.has_value() || attn_mask_packed_keep_.has_value();
    at::Tensor tree_mask_tensor;
    at::Tensor packed_mask_tensor;
    uint8_t* treeMaskDevice = nullptr;
    uint8_t* packedMaskDevice = nullptr;
    uint64_t treeMaskRowStride = 0;
    uint64_t packedMaskRowStride = 0;
    int64_t treeMaskUserWidth = 0;
    int64_t packedMaskUserWidthBits = 0;
    if (has_custom_mask) {
        TORCH_CHECK(layout == 0, "attn_mask/attn_mask_packed_keep is only supported with the TND layout; got layout ",
                    layout);
        TORCH_CHECK(is_varlen_q, "attn_mask/attn_mask_packed_keep requires cu_seqlens_q (TND layout)");
        TORCH_CHECK(paged_KV || is_varlen_kv || !scheduler_metadata_.has_value() || auto_kv_metadata,
                    "custom mask does not support scheduler_metadata with a non-paged KV cache");
        TORCH_CHECK(!k_new_.has_value() && !v_new_.has_value(),
                    "attn_mask/attn_mask_packed_keep does not support append-KV (k_new/v_new)");
        TORCH_CHECK(!is_causal && window_size_left < 0 && window_size_right < 0,
                    "attn_mask/attn_mask_packed_keep is the final effective mask and cannot be combined with causal "
                    "or window_size");
        TORCH_CHECK(quantMode == 0, "950 backend custom mask does not support FP8 inputs yet");
        TORCH_CHECK(!d512_heads, "950 backend custom mask does not support head_dim=512 yet");
        if (attn_mask_.has_value()) {
            const at::Tensor& attn_mask = attn_mask_.value();
            TORCH_CHECK(attn_mask.dim() == 2, "attn_mask must be 2-dimensional [total_q, max_seqlen_k]; got ",
                        attn_mask.dim(), " dimensions");
            TORCH_CHECK(attn_mask.dtype() == torch::kInt8, "attn_mask must have dtype torch.int8; got ",
                        attn_mask.dtype());
            TORCH_CHECK(attn_mask.is_contiguous(), "attn_mask must be contiguous");
            TORCH_CHECK(attn_mask.device().type() == at::kPrivateUse1, "attn_mask must be an NPU tensor");
            TORCH_CHECK(attn_mask.device() == q.device(), "attn_mask must be on the same NPU device as q");
            TORCH_CHECK(attn_mask.size(0) == sizes[0], "attn_mask must have total_q = ", sizes[0],
                        " rows to cover the packed query; got ", attn_mask.size(0));
            TORCH_CHECK(attn_mask.size(1) > 0, "attn_mask must have a positive max_seqlen_k width");
            treeMaskUserWidth = attn_mask.size(1);
            const int64_t padRight = (128 - (treeMaskUserWidth % 128)) % 128;
            tree_mask_tensor =
                (padRight == 0) ? attn_mask : at::constant_pad_nd(attn_mask, {0, padRight}, 1);
            treeMaskRowStride = static_cast<uint64_t>(tree_mask_tensor.size(1)) * sizeof(uint8_t);
            treeMaskDevice = static_cast<uint8_t*>(tree_mask_tensor.data_ptr());
            c10_npu::NPUCachingAllocator::recordStream(tree_mask_tensor.storage().data_ptr(),
                                                       c10_npu::getCurrentNPUStream());
        }
        if (attn_mask_packed_keep_.has_value()) {
            const at::Tensor& packed_mask = attn_mask_packed_keep_.value();
            TORCH_CHECK(packed_mask.dim() == 2,
                        "attn_mask_packed_keep must be 2-dimensional [total_q, ceil(max_seqlen_k/8)]; got ",
                        packed_mask.dim(), " dimensions");
            TORCH_CHECK(packed_mask.dtype() == torch::kUInt8, "attn_mask_packed_keep must have dtype torch.uint8; got ",
                        packed_mask.dtype());
            TORCH_CHECK(packed_mask.is_contiguous(), "attn_mask_packed_keep must be contiguous");
            TORCH_CHECK(packed_mask.device().type() == at::kPrivateUse1, "attn_mask_packed_keep must be an NPU tensor");
            TORCH_CHECK(packed_mask.device() == q.device(),
                        "attn_mask_packed_keep must be on the same NPU device as q");
            TORCH_CHECK(packed_mask.size(0) == sizes[0], "attn_mask_packed_keep must have total_q = ", sizes[0],
                        " rows to cover the packed query; got ", packed_mask.size(0));
            TORCH_CHECK(packed_mask.size(1) > 0, "attn_mask_packed_keep must have a positive packed byte width");
            packedMaskUserWidthBits = packed_mask.size(1) * 8;
            const int64_t padRightPacked = (32 - (packed_mask.size(1) % 32)) % 32;
            packed_mask_tensor = (padRightPacked == 0)
                                     ? packed_mask
                                     : at::constant_pad_nd(packed_mask, {0, padRightPacked}, 0);
            packedMaskRowStride = static_cast<uint64_t>(packed_mask_tensor.size(1)) * sizeof(uint8_t);
            packedMaskDevice = static_cast<uint8_t*>(packed_mask_tensor.data_ptr());
            c10_npu::NPUCachingAllocator::recordStream(packed_mask_tensor.storage().data_ptr(),
                                                       c10_npu::getCurrentNPUStream());
        }
    }

    const auto out_dtype = quantMode == 1 ? at::kBFloat16 : q.scalar_type();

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
        TORCH_CHECK(out.dtype() == out_dtype, "output dtype must be BF16 for FP8, otherwise match inputs");
        TORCH_CHECK(out.device() == q.device(), "output must be on the same device as query");
        TORCH_CHECK(out.sizes().vec() == output_sizes,
                    "output shape must match query except for the last dimension, which must match value");
        CHECK_CONTIGUOUS(out);
    } else {
        out = at::empty(output_sizes, q.options().dtype(out_dtype));
    }

    if (empty_query) {
        auto lse = at::empty(return_softmax_lse ? std::vector<int64_t>{num_heads, 0} : std::vector<int64_t>{0},
                             q.options().dtype(at::kFloat));
        return {out, lse};
    }

    // ============================================================
    // 6/7. Tiling source: precomputed AICPU metadata or host tiling
    // ============================================================
    uint8_t* tilingDevice = nullptr;
    uint8_t* maskDevice = nullptr;
    uint8_t* metaBase = nullptr;
    SeqlenScratch scratch;
    optiling::FAInferContext ctx;
    FAInferTilingData tilingData{};
    static_assert(std::is_trivially_copyable<FAInferTilingData>::value,
                  "FAInferTilingData must remain a trivially-copyable Device ABI");
    at::Tensor tiling_dev;
    at::Tensor mask_npu_tensor;
    bool is_local = false;
    bool flashDecodeEnabled = false;
    fa3_mask::WidthCheck widthCheck;
    uint32_t launchBlockDim = blockDim;

    if (scheduler_metadata_.has_value()) {
        auto schedMd = scheduler_metadata_.value();
        TORCH_CHECK(schedMd.dtype() == at::kByte, "scheduler_metadata must be a byte tensor");
        TORCH_CHECK(schedMd.is_contiguous(), "scheduler_metadata must be contiguous");
        TORCH_CHECK(schedMd.device().type() == at::kPrivateUse1, "scheduler_metadata must be an NPU tensor");
        // Derive the mask axes from this call's arguments the same way
        // get_scheduler_metadata did when producing the buffer, so the
        // template selection matches the AICPU-written tiling. The compressed
        // triu mask is generated locally on the device and is not packed into
        // metadata.
        int64_t kvSeqlenBound = 0;
        if (is_varlen_kv) {
            kvSeqlenBound = max_seqlen_k_.has_value() ? max_seqlen_k_.value() : 0;
        } else if (paged_KV) {
            kvSeqlenBound = static_cast<int64_t>(max_num_blocks_per_seq) * page_block_size;
        } else if (is_varlen_q) {
            kvSeqlenBound = k.size(0); // 3D TND non-paged: total_kv is an upper bound
        } else if (layout_enum == FwdLayout::BNSD) {
            // BNSD stores the sequence on dim2 (heads live on dim1), so the KV
            // bound must not be read from dim1 here.
            kvSeqlenBound = k.size(2);
        } else {
            kvSeqlenBound = k.size(1);
        }
        if (has_custom_mask) {
            widthCheck = fa3_mask::CheckMetadataWidth(treeMaskUserWidth, packedMaskUserWidthBits,
                                                     is_varlen_kv ? k.size(0) : kvSeqlenBound, seqlens_k, cu_seqlens_k);
        }
        const auto maskDer = DeriveFwdMask(is_causal, window_size_left, window_size_right, seqlen_q, kvSeqlenBound);
        is_causal = maskDer.is_causal;
        is_local = maskDer.is_local;
        const bool hasMask = !has_custom_mask && (maskDer.maskType != 0u);
        TORCH_CHECK(static_cast<uint64_t>(schedMd.nbytes()) == fa_metadata::MetadataBytesWithKv(hasMask, batch_size),
                    "scheduler_metadata buffer size must exactly match this call's "
                    "causal/window-derived layout");

        metaBase = static_cast<uint8_t*>(schedMd.data_ptr());
        tilingDevice = metaBase + fa_metadata::TilingOffset(hasMask);
        // D512 masks are positional: neither metadata nor the host path needs
        // the cached 2048x2048 triu matrix. Legacy dimensions keep it.
        if (hasMask && quantMode == 0 && !d512_heads) {
            mask_npu_tensor = MakeDeviceTriuMask();
            maskDevice = static_cast<uint8_t*>(mask_npu_tensor.data_ptr());
        }
    } else {
        at::Tensor cu_seqlen_q_cpu;
        if (is_varlen_q) {
            cu_seqlen_q_cpu = cu_seqlens_q.to(at::Device(at::kCPU));
        }
        at::Tensor seqused_q_cpu;
        if (is_varlen_q && seqused_q_.has_value()) {
            seqused_q_cpu = seqused_q_->to(at::Device(at::kCPU)).to(at::kInt).contiguous();
            TORCH_CHECK(seqused_q_cpu.numel() == batch_size, "seqused_q must contain one Q length per batch");
        }
        at::Tensor seqlens_k_cpu;
        if (seqlens_k.defined()) {
            seqlens_k_cpu = seqlens_k.to(at::kCPU);
        } else {
            // The host tiler consumes lengths. The metadata path passes prefixes straight to the kernel.
            const auto cu_k_cpu = cu_seqlens_k.to(at::kCPU);
            seqlens_k_cpu = cu_k_cpu.slice(0, 1) - cu_k_cpu.slice(0, 0, batch_size);
        }

        // 6b. SWA / causal host normalize
        int32_t max_kv_seqlen = 0;
        {
            const int32_t* seqlens_k_ptr = seqlens_k_cpu.data_ptr<int32_t>();
            for (int i = 0; i < batch_size; ++i) {
                max_kv_seqlen = std::max(max_kv_seqlen, seqlens_k_ptr[i]);
            }
        }
        if (kv_seqlen_allocated > 0) {
            TORCH_CHECK(static_cast<int64_t>(max_kv_seqlen) <= kv_seqlen_allocated,
                        "950 backend (v3) allocated KV sequence dimension (", kv_seqlen_allocated,
                        ") is too small to cover the actual KV length (", max_kv_seqlen, ")");
        }
        const int64_t declared_k = max_seqlen_k_.value_or(
            paged_KV ? static_cast<int64_t>(max_num_blocks_per_seq) * page_block_size
                     : (layout_enum == FwdLayout::BNSD ? k.size(2) : (k.dim() == 4 ? k.size(1) : k.size(0))));
        const auto maskDer = DeriveFwdMask(is_causal, window_size_left, window_size_right, seqlen_q, declared_k);
        window_size_left = maskDer.window_left;
        window_size_right = maskDer.window_right;
        is_causal = maskDer.is_causal;
        is_local = maskDer.is_local;
        if (has_custom_mask) {
            TORCH_CHECK(treeMaskUserWidth == 0 || treeMaskUserWidth >= static_cast<int64_t>(max_kv_seqlen),
                        "attn_mask width (", treeMaskUserWidth,
                        ") must cover the maximum KV sequence length (", max_kv_seqlen, ")");
            TORCH_CHECK(packedMaskUserWidthBits == 0 || packedMaskUserWidthBits >= static_cast<int64_t>(max_kv_seqlen),
                        "attn_mask_packed_keep width (", packedMaskUserWidthBits,
                        " bits) must cover the maximum KV sequence length (", max_kv_seqlen, ")");
            window_size_left = -1;
            window_size_right = -1;
        }

        int64_t min_q_seqlen = std::numeric_limits<int64_t>::max();
        int64_t max_q_seqlen = 0;
        const int32_t* q_cu_ptr = is_varlen_q ? cu_seqlen_q_cpu.data_ptr<int32_t>() : nullptr;
        const int32_t* q_used_ptr = seqused_q_cpu.defined() ? seqused_q_cpu.data_ptr<int32_t>() : nullptr;
        const int32_t* kv_len_ptr = seqlens_k_cpu.data_ptr<int32_t>();
        for (int batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
            // *Used* Q length from seqused_q when provided; offsets stay on cu.
            const int64_t q_len =
                q_used_ptr != nullptr
                    ? static_cast<int64_t>(q_used_ptr[batch_idx])
                    : (is_varlen_q ? static_cast<int64_t>(q_cu_ptr[batch_idx + 1]) - q_cu_ptr[batch_idx] : seqlen_q);
            const int64_t kv_len = kv_len_ptr[batch_idx];
            TORCH_CHECK(q_len >= 0 && kv_len >= 0, "950 backend (v3) requires non-negative Q and KV lengths");
            if (q_used_ptr != nullptr) {
                TORCH_CHECK(q_len <= static_cast<int64_t>(q_cu_ptr[batch_idx + 1]) - q_cu_ptr[batch_idx],
                            "seqused_q must lie within the allocated sequence length");
            }
            min_q_seqlen = std::min(min_q_seqlen, q_len);
            max_q_seqlen = std::max(max_q_seqlen, q_len);
        }
        const bool fd_shape_supported =
            !is_local && paged_KV && is_varlen_q && min_q_seqlen > 0 && max_q_seqlen <= 16 && max_kv_seqlen >= 1024;
        // The tiler applies the small-task gate after building the same merged
        // Q-head tasks as the normal FA path.  Do not pre-gate with num_heads,
        // which would over-count GQA/MQA tasks and incorrectly disable FD.
        const bool flash_decode = num_splits != 1 && fd_shape_supported;

        fill_inference_context(ctx, scratch, q, k, v, is_varlen_q ? &cu_seqlen_q_cpu : nullptr,
                               seqused_q_cpu.defined() ? &seqused_q_cpu : nullptr, &seqlens_k_cpu, paged_KV,
                               page_block_size, num_blocks, max_num_blocks_per_seq, is_causal, is_local,
                               /* window_size_left= */ is_local ? window_size_left : 0,
                               /* window_size_right= */ is_local ? window_size_right : 0, is_varlen_q, is_bf16,
                               quantMode, batch_size, seqlen_q, num_heads, num_heads_k, head_size_q, head_size_v,
                               softmax_scale_.value_or(1.0f / std::sqrt(static_cast<float>(head_size_q))), softcap,
                               return_softmax_lse, layout_enum);
        ctx.flashDecodeFlag = flash_decode;
        ctx.hasCustomMask = has_custom_mask;
        ctx.numSplits = static_cast<uint32_t>(num_splits);

        {
            optiling::FAInferTiling tiler(ctx);
            tiler.SetCoreNum(blockDim);
            tiler.DoTiling(tilingData);
        }
        flashDecodeEnabled = tilingData.flashDecodeFlag != 0U;
        if (flashDecodeEnabled) {
            launchBlockDim = tilingData.fdActiveCoreNum;
        }

        at::Tensor tiling_cpu =
            at::empty({static_cast<int64_t>(sizeof(FAInferTilingData))}, at::device(c10::kCPU).dtype(at::kByte));
        std::memcpy(tiling_cpu.data_ptr<uint8_t>(), &tilingData, sizeof(FAInferTilingData));
        tiling_dev = tiling_cpu.to(at::Device(at::kPrivateUse1));
        tilingDevice = static_cast<uint8_t*>(tiling_dev.data_ptr());

        if ((is_causal || is_local) && quantMode == 0 && !d512_heads) {
            mask_npu_tensor = MakeDeviceTriuMask();
            maskDevice = static_cast<uint8_t*>(mask_npu_tensor.data_ptr());
        }
    }

    // ============================================================
    // 8. Allocate output-side buffers on NPU
    // ============================================================
    at::Tensor softmaxlse = at::empty({0}, at::device(at::kPrivateUse1).dtype(at::kFloat));
    if (return_softmax_lse && is_varlen_q) {
        softmaxlse = at::empty({num_heads, sizes[0]}, at::device(at::kPrivateUse1).dtype(at::kFloat));
    } else if (return_softmax_lse) {
        softmaxlse = at::empty({batch_size, num_heads, seqlen_q}, at::device(at::kPrivateUse1).dtype(at::kFloat));
    }
    at::Tensor workspace;
    if (flashDecodeEnabled) {
        workspace =
            at::empty({static_cast<int64_t>(tilingData.workSpaceSize)}, at::device(at::kPrivateUse1).dtype(at::kByte));
    }

    // ============================================================
    // 10. Launch via launch_fwd (inside a torch_npu op context so the launch
    //     can be captured by NPUGraph)
    // ============================================================
    const Format fmt = static_cast<Format>(layout_enum);
    const MaskCategory mask_category =
        has_custom_mask
            ? MaskCategory::MASK_TREE
            : (is_local ? MaskCategory::MASK_SWA : (is_causal ? MaskCategory::MASK_CAUSAL : MaskCategory::NO_MASK));

    // device pointers
    auto qDev = static_cast<uint8_t*>(q.data_ptr());
    auto kDev = static_cast<uint8_t*>(k.data_ptr());
    auto vDev = static_cast<uint8_t*>(v.data_ptr());
    auto oDev = static_cast<uint8_t*>(out.data_ptr());
    // FD uses workspace partial LSE for the stable merge. The final LSE
    // pointer is used only by specializations that return softmax LSE.
    auto lseDev = return_softmax_lse ? static_cast<uint8_t*>(softmaxlse.data_ptr()) : oDev;
    uint8_t* wsDev = nullptr;
    if (flashDecodeEnabled) {
        wsDev = static_cast<uint8_t*>(workspace.data_ptr());
    }
    auto tilDev = tilingDevice;

    const auto i64_npu = at::device(at::kPrivateUse1).dtype(at::kLong);
    at::Tensor q_seq_i64 = is_varlen_q ? cu_seqlens_q : at::empty({batch_size}, i64_npu);
    at::Tensor kv_seq_i64;
    uint8_t* kvSeqDev = nullptr;
    if (is_varlen_kv) {
        kv_seq_i64 = cu_seqlens_k;
        kvSeqDev = static_cast<uint8_t*>(kv_seq_i64.data_ptr());
    } else if (is_varlen_q && !paged_KV) {
        if (scheduler_metadata_.has_value()) {
            // AICPU precomputed the cumulative KV seqlen list in the metadata
            // buffer, so the metadata path needs no host D2H or device cumsum.
            kvSeqDev = metaBase + fa_metadata::KvSeqlenOffset(is_causal || is_local);
        } else {
            kv_seq_i64 = at::from_blob(const_cast<int32_t*>(ctx.kvSeqlenList), {batch_size + 1},
                                       at::dtype(torch::kInt32).device(torch::kCPU))
                             .to(at::Device(at::kPrivateUse1));
            kvSeqDev = static_cast<uint8_t*>(kv_seq_i64.data_ptr());
        }
    } else {
        kv_seq_i64 = seqlens_k;
        kvSeqDev = static_cast<uint8_t*>(kv_seq_i64.data_ptr());
    }
    auto qSeqDev = static_cast<uint8_t*>(q_seq_i64.data_ptr());
    auto seqUsedQDev = seqused_q_.has_value() ? static_cast<uint8_t*>(seqused_q_.value().data_ptr()) : nullptr;
    auto seqUsedKvDev = seqused_k_.has_value() ? static_cast<uint8_t*>(seqused_k_.value().data_ptr()) : nullptr;
    auto blockTableDev = paged_KV ? static_cast<uint8_t*>(page_table.data_ptr()) : nullptr;
    const bool enableDN =
        !has_custom_mask && !flashDecodeEnabled && (!is_causal) && (!is_local) &&
        (head_size_q <= 256) && (head_size_v <= 256);

    const float softmax_scale = softmax_scale_.value_or(1.0f / std::sqrt(static_cast<float>(head_size_q)));
    const float scale_value = is_softcap ? 2.0f * softmax_scale / softcap : softmax_scale;
    const FwdLaunchArgs fwdArgs{
        is_bf16,
        fmt,
        mask_category,
        paged_KV,
        enableDN,
        return_softmax_lse,
        is_softcap,
        launchBlockDim,
        aclStream,
        qDev,
        kDev,
        vDev,
        maskDevice,
        blockTableDev,
        oDev,
        lseDev,
        qSeqDev,
        kvSeqDev,
        seqUsedQDev,
        seqUsedKvDev,
        wsDev,
        tilDev,
        scale_value,
        softcap,
        static_cast<uint32_t>(num_blocks),
        static_cast<uint32_t>(max_num_blocks_per_seq),
        kv_seqlen_allocated,
        quantMode,
        qDescale,
        kDescale,
        vDescale,
        {paged_KV ? static_cast<uint64_t>(k.stride(0)) : 0U, paged_KV ? static_cast<uint64_t>(v.stride(0)) : 0U,
         paged_KV ? static_cast<uint64_t>(k.stride(1)) : 0U, paged_KV ? static_cast<uint64_t>(v.stride(1)) : 0U,
         paged_KV ? static_cast<uint64_t>(k.stride(2)) : 0U, paged_KV ? static_cast<uint64_t>(v.stride(2)) : 0U,
         is_varlen_q ? static_cast<uint64_t>(q.size(0)) : 0U},
        treeMaskDevice,
        packedMaskDevice,
        treeMaskRowStride,
        packedMaskRowStride};
    // RunOpApiV2 keeps the kernel launch inside a torch_npu op context so it can
    // be captured by NPUGraph; an explicit aclrtSynchronizeStream here would
    // fail graph capture with a device error.
    widthCheck.Bind(out, softmaxlse);
    fa_profile::RunAiCore(
        "ascendc_fa_infer", fwdArgs.stream, fwdArgs.block_dim,
        {quantMode == 1 ? "950/FA3/FAInferDnQuant" : "950/FA3/FAInfer",
         FA_DFX_IN({"q", q}, {"k", k}, {"v", v}, mask_npu_tensor, {"page_table", page_table},
                   {"cu_seqlens_q", cu_seqlens_q}, {"cu_seqlens_k", cu_seqlens_k}, {"seqused_q", seqused_q_},
                   {"seqused_k", seqlens_k}, {"scheduler_metadata", scheduler_metadata_}, {"q_descale", q_descale_},
                   {"k_descale", k_descale_}, {"v_descale", v_descale_}),
         FA_DFX_OUT(out, return_softmax_lse ? &softmaxlse : nullptr),
         FA_DFX_ATTRS({"causal", is_causal},
                      {"window_size", fa_profile::WindowSize{window_size_left, window_size_right}},
                      {"softmax_scale", softmax_scale}, {"softcap", softcap}, {"num_splits", num_splits},
                      {"max_seqlen_q", max_seqlen_q_}, {"max_seqlen_k", max_seqlen_k_},
                      {"return_softmax_lse", return_softmax_lse})},
        [fwdArgs, seqused_q_, seqused_k_, q_descale_, k_descale_, v_descale_, tree_mask_tensor,
         packed_mask_tensor, widthCheck] {
            launch_fwd(fwdArgs);
            widthCheck.Launch(fwdArgs.stream);
        });
    return {out, softmaxlse};
}
