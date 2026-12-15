// Copyright (c) 2026, Minghua Shen.

#include "../../profiling/fa_profiled_command.hpp"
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
// FAInferTilingData (tilingdata.h), the FaiKenel enum (kernel_common.hpp), and
// the fa_split / fa_metadata host helpers.
#include "tilingdata.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "../../fa3_custom_mask.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "acl/acl.h"
#include "runtime/rt_ffts.h"
// kernel_operator.h (AscendC) defines GM_ADDR; catlass/catlass.hpp defines the
// Catlass namespace / CATLASS_DEVICE. Both were formerly pulled in transitively
// by mha_fwd_kvcache.cpp / fag_kernel.cpp, now compiled separately, so include
// them explicitly here, before kernel_common.hpp / fag_tiling.cpp.
// Host build: kernel_operator.h is ASC-frontend-only; this extension's host_compat.hpp
// (force-included) provides GM_ADDR and friends instead.
#if defined(__CCE__)
#include "kernel_operator.h"
#endif
#include "catlass/catlass.hpp"
#include "kernel_common.hpp"
#include "tiling/platform/platform_ascendc.h"

// mha_fwd_kvcache.cpp / fag_kernel.cpp used to carry these using-directives
// into this TU; restore them so unqualified KernelCommon constants resolve.
using namespace Catlass;
using namespace KernelCommon;
using fa_window::NormalizeAttentionWindow;

#include "fag_tiling.cpp"
#include "fa_metadata_args.h"
#include "device_triu_mask.h"
#include "fa_split.h"
#include "fwd_dispatch.hpp"
#include "bwd_dispatch.hpp"
#include "combine_dispatch.hpp"
#include <cmath>

#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

// The AICPU metadata kernel is launched from aicpu_launch.cpp (ASC TU);
// flash_api.cpp is a host TU and must not use ASC launch syntax.
#include "aicpu_launch.hpp"

// Host-side implementation of the torch-free OpCommand bridge declared in
// the kernel-side dispatch headers; the v3 backward dispatch TUs (ASC) call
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

// Tensor sizes and scalar sequence bounds are int64_t. Validate them before
// narrowing to the signed 32-bit dimensions used by the forward scheduler.
static int32_t CheckedFwdDimension(int64_t value, const char* name)
{
    constexpr int64_t maxDimension = std::numeric_limits<int32_t>::max();
    TORCH_CHECK(value >= 0 && value <= maxDimension, name, " must be in [0, ", maxDimension,
                "] for the 32-bit forward scheduler; got ", value);
    return static_cast<int32_t>(value);
}

struct FwdMaskDerivation {
    bool is_causal;
    bool is_local;
    int64_t window_left;
    int64_t window_right;
    uint32_t maskType;
};

static FwdMaskDerivation DeriveFwdMask(bool causal, int64_t window_left, int64_t window_right,
                                       int64_t max_seqlen_q_bound, int64_t max_seqlen_k_bound,
                                       bool has_tree_mask = false)
{
    FwdMaskDerivation derived;
    NormalizeAttentionWindow(causal, max_seqlen_q_bound, max_seqlen_k_bound, window_left, window_right,
                             derived.is_causal, derived.is_local);
    derived.window_left = window_left;
    derived.window_right = window_right;
    if (has_tree_mask) {
        derived.is_causal = false;
        derived.is_local = false;
        derived.maskType = static_cast<uint32_t>(FaiKenel::MaskType::MASK_TREE);
        return derived;
    }
    derived.maskType = derived.is_local ? static_cast<uint32_t>(FaiKenel::MaskType::MASK_BAND)
                                        : (derived.is_causal ? static_cast<uint32_t>(FaiKenel::MaskType::MASK_CAUSAL)
                                                             : static_cast<uint32_t>(FaiKenel::MaskType::NO_MASK));
    return derived;
}

template <typename Writer>
static at::Tensor GetSchedulerMetadataImpl(FAMetadataArgs args, const at::Tensor& seqlensK,
                                           const std::optional<at::Tensor>& seqlensQ, Writer&& write)
{
    const int64_t bytes = static_cast<int64_t>(fa_metadata::MetadataBytes(args.maskType != 0));
    at::Tensor meta = at::empty({bytes}, at::device(at::kPrivateUse1).dtype(at::kByte));
    args.metaOutAddr = reinterpret_cast<uint64_t>(meta.data_ptr());

    c10_npu::NPUStream currentStream = c10_npu::getCurrentNPUStream();
    aclrtStream curHandle = currentStream.stream(false);

    // Submit on the caller's stream so metadata is ordered relative to inputs and
    // same-stream consumers. Cross-stream consumers require an explicit dependency.
    FAMetadataArgs metaArgs = args;
    fa_profile::RunAiCpu(
        "ascendc_fa_metadata",
        {"910/FA3/ComputeFAMetadataV3", FA_DFX_IN({"cache_seqlens", seqlensK}, {"cu_seqlens_q", seqlensQ, "seqlens_q"}),
         FA_DFX_OUT(meta), write},
        [curHandle, metaArgs]() mutable { fa_aicpu::fa_metadata_v3_launch(&metaArgs, sizeof(metaArgs), curHandle); });

    c10_npu::NPUCachingAllocator::recordStream(meta.storage().data_ptr(), currentStream);
    c10_npu::NPUCachingAllocator::recordStream(seqlensK.storage().data_ptr(), currentStream);
    if (seqlensQ.has_value()) {
        c10_npu::NPUCachingAllocator::recordStream(seqlensQ->storage().data_ptr(), currentStream);
    }
    return meta;
}

std::vector<at::Tensor> mha_fwd(
    at::Tensor q, // (b, s_q, h, d) or (total_q, h, d) if there is cu_seqlens_q
    at::Tensor
        k, // (b_k, s_k, h_k, d) or (total_k, h_k, d) if there is cu_seqlens_k or (num_pages, page_size, h_k, d) if there is page_table.
    at::Tensor
        v, // (b_k, s_k, h_k, dv) or (total_k, h_k, dv) if there is cu_seqlens_k or (num_pages, page_size, h_k, dv) if there is page_table.
    std::optional<at::Tensor> k_new_, // (b, s_k_new, h_k, d) or (total_k_new, h_k, d) if there is cu_seqlens_k_new
    std::optional<at::Tensor> v_new_, // (b, s_k_new, h_k, dv) or (total_k_new, h_k, dv) if there is cu_seqlens_k_new
    std::optional<at::Tensor> q_v_,   // (b, s_q, h, dv) or (total_q_new, h, dv) if there is cu_seqlens_q
    std::optional<at::Tensor> out_,   // (b, s_q, h, dv) or (total_q, h, dv) if there is cu_seqlens_q
    std::optional<at::Tensor> cu_seqlens_q_,     // b+1
    std::optional<at::Tensor> cu_seqlens_k_,     // b+1
    std::optional<at::Tensor> cu_seqlens_k_new_, // b+1
    std::optional<at::Tensor>
        seqused_q_, // b. If given, only this many elements of each batch element's queries and outputs are used.
    std::optional<at::Tensor> seqused_k_, // b. If given, only this many elements of each batch element's keys are used.
    std::optional<int64_t> max_seqlen_q_,
    // TODO: check if we need max_seqlen_k
    std::optional<int64_t> max_seqlen_k_,
    std::optional<at::Tensor> page_table_,     // (b_k, max_num_pages_per_seq)
    std::optional<at::Tensor> kv_batch_idx_,   // b. indices to index into the KV cache
    std::optional<at::Tensor> leftpad_k_,      // b
    std::optional<at::Tensor> rotary_cos_,     // seqlen_ro x (rotary_dim / 2)
    std::optional<at::Tensor> rotary_sin_,     // seqlen_ro x (rotary_dim / 2)
    std::optional<at::Tensor> seqlens_rotary_, // b
    std::optional<at::Tensor> q_descale_,      // (b, h_k), not (b, h)
    std::optional<at::Tensor> k_descale_,      // (b, h_k)
    std::optional<at::Tensor> v_descale_,      // (b, h_k)
    std::optional<float> softmax_scale_, bool is_causal, int64_t window_size_left, int64_t window_size_right,
    int64_t attention_chunk, float softcap,
    bool is_rotary_interleaved, // if true, rotary combines indices 0 & 1, else indices 0 & rotary_dim / 2
    std::optional<at::Tensor> scheduler_metadata_, // (b + 1)
    int64_t num_splits, std::optional<bool> pack_gqa_, int64_t sm_margin, int64_t layout,
    std::optional<at::Tensor> attn_mask_,
    std::optional<at::Tensor> attn_mask_packed_keep_)
{
    const c10::OptionalDeviceGuard device_guard(device_of(q));
    auto hostStart = std::chrono::steady_clock::now();

    TORCH_CHECK(layout >= 0 && layout <= 2, "layout must be 0 (TND), 1 (BSND) or 2 (BNSD); got ", layout);
    const bool is_bnsd = (layout == 2);

    if (is_bnsd) {
        TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "BNSD layout requires 4-dimensional q/k/v");
        TORCH_CHECK(!page_table_.has_value(), "BNSD layout does not support paged KV cache");
        TORCH_CHECK(!k_new_.has_value() && !v_new_.has_value(), "BNSD layout does not support append-KV");
    }

    if (cu_seqlens_q_.has_value()) {
        TORCH_CHECK(q.dim() == 3, "q must be 3-dimensional; got ", q.dim(), " dimensions");
        TORCH_CHECK(cu_seqlens_q_->numel() > 1, "batch size must be positive");
        // total_q == 0 with max_seqlen_q == 0 is the paged TND fast path below.
        // A nonzero declared max length with an empty packed query is inconsistent.
        TORCH_CHECK(!(q.size(0) == 0 && max_seqlen_q_.value_or(0) > 0),
                    "total_q must be positive (q must contain at least one query token)");
    }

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
    at::Tensor rotary_cos, rotary_sin, cache_batch_idx;

    at::Tensor cu_seqlens_q, cu_seqlens_k;
    const float softmax_scale = softmax_scale_.value_or(1.0f / std::sqrt(static_cast<float>(q.size(-1))));

    const bool paged_KV = page_table_.has_value();
    const bool is_varlen_q = cu_seqlens_q_.has_value();
    const bool is_varlen_kv = cu_seqlens_k_.has_value();
    const bool appendKV = k_new_.has_value();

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
    }

    if (is_varlen_kv) {
        cu_seqlens_k = cu_seqlens_k_.value();
        CHECK_CONTIGUOUS(cu_seqlens_k);
        TORCH_CHECK(cu_seqlens_k.dtype() == torch::kInt32, "cu_seqlens_k must have dtype int32");
        TORCH_CHECK(!paged_KV, "If cu_seqlens_k is passed in, then paged table is not supported");
    }

    TORCH_CHECK(!seqused_q_.has_value() || is_varlen_q, "seqused_q forward requires TND (varlen-q) layout");
    if (seqused_q_.has_value()) {
        TORCH_CHECK(seqused_q_.value().dtype() == torch::kInt32, "seqused_q must have dtype int32");
    }
    if (seqused_k_.has_value()) {
        seqlens_k = seqused_k_.value();
        TORCH_CHECK(seqlens_k.dtype() == torch::kInt32, "seqused_k must have dtype int32");
    }

    TORCH_CHECK(!leftpad_k_.has_value(), "NPU FlashAttention does not support leftpad_k");
    TORCH_CHECK(!rotary_cos_.has_value(), "NPU FlashAttention does not support rotary embedding");
    TORCH_CHECK(!rotary_sin_.has_value(), "NPU FlashAttention does not support rotary embedding");
    TORCH_CHECK(!seqlens_rotary_.has_value(), "NPU FlashAttention does not support seqlens_rotary");
    TORCH_CHECK(!q_descale_.has_value(), "NPU FlashAttention does not support q_descale");
    TORCH_CHECK(!k_descale_.has_value(), "NPU FlashAttention does not support k_descale");
    TORCH_CHECK(!v_descale_.has_value(), "NPU FlashAttention does not support v_descale");
    TORCH_CHECK(softcap >= 0.0f, "softcap must be non-negative (0.0 disables softcap)");
    TORCH_CHECK(attention_chunk == 0, "NPU FlashAttention does not support attention_chunk");
    TORCH_CHECK(num_splits >= 0 && num_splits <= static_cast<int64_t>(blockDim),
                "NPU FlashAttention supports num_splits in [0, ", blockDim,
                "] (0 = auto; upper bound = number of AI cores). ");
    TORCH_CHECK(!pack_gqa_.has_value() || !pack_gqa_.value(), "NPU FlashAttention does not support pack_gqa");

    if (is_varlen_kv) {
        cu_seqlens_k = cu_seqlens_k_.value();
        TORCH_CHECK(!paged_KV, "If cu_seqlens_k is passed in, then paged table is not supported");
    }
    if (rotary_cos_.has_value()) {
        rotary_cos = rotary_cos_.value();
    }
    if (rotary_sin_.has_value()) {
        rotary_sin = rotary_sin_.value();
    }
    if (kv_batch_idx_.has_value()) {
        cache_batch_idx = kv_batch_idx_.value();
    }
    if (paged_KV) {
        block_table = page_table_.value();
    }
    const auto sizes = q.sizes();

    int batch_size = 0;
    int seqlen_q = 0;
    int num_heads = 0;
    int head_size_og = 0;
    if (is_varlen_q) {
        batch_size = CheckedFwdDimension(cu_seqlens_q.size(0) - 1, "batch_size");
        seqlen_q = CheckedFwdDimension(max_seqlen_q_.value(), "max_seqlen_q");
        num_heads = sizes[1];
        head_size_og = sizes[2];
    } else if (is_bnsd) {
        batch_size = CheckedFwdDimension(sizes[0], "batch_size");
        num_heads = sizes[1];
        seqlen_q = CheckedFwdDimension(sizes[2], "seqlen_q");
        head_size_og = sizes[3];
    } else {
        batch_size = CheckedFwdDimension(sizes[0], "batch_size");
        seqlen_q = CheckedFwdDimension(sizes[1], "seqlen_q");
        num_heads = sizes[2];
        head_size_og = sizes[3];
    }

    // FA3 uses fixed packed strides for Q and for dense K/V. The Python
    // interface follows FA4/FIA and materializes unsupported non-append
    // views; these checks protect direct callers from silent misaddressing.
    // Keep them after CheckedFwdDimension so oversized broadcast views retain
    // the dimension-bound error instead of failing first on their strides.
    TORCH_CHECK(q.is_contiguous(), "Input tensor q must be contiguous because FA3 uses packed Q strides");
    if (!paged_KV) {
        TORCH_CHECK(k.is_contiguous(), "Dense key tensor must be contiguous because FA3 uses packed KV strides");
        TORCH_CHECK(v.is_contiguous(), "Dense value tensor must be contiguous because FA3 uses packed KV strides");
    }

    const int max_num_blocks_per_seq = !paged_KV ? 0 : block_table.size(1);
    const int num_blocks = !paged_KV ? 0 : k.size(0);
    const int page_block_size = !paged_KV ? 128 : k.size(1);
    const int num_heads_k = k.dim() == 3 ? k.size(1) : (is_bnsd ? k.size(1) : k.size(2));
    // Allocated KV sequence length is the batch stride in BSND/TND and the
    // head-plane pitch in BNSD. Used cache lengths are not storage strides.
    const int64_t kv_seqlen_allocated =
        is_bnsd ? static_cast<int64_t>(k.size(2)) : (k.dim() == 4 ? static_cast<int64_t>(k.size(1)) : 0);
    TORCH_CHECK(batch_size > 0, "batch size must be positive");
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
        TORCH_CHECK(!(appendKV && keyBNBD && !keyBBND), "paged BNBD cache does not support append-KV updates yet");
        TORCH_CHECK(k.size(0) <= 1 || k.stride(0) >= keyPageElements,
                    "paged key cache first-axis stride must not overlap physical pages");
        TORCH_CHECK(v.size(0) <= 1 || v.stride(0) >= valuePageElements,
                    "paged value cache first-axis stride must not overlap physical pages");
    }
    // Keep the original 1..256 support tier and add 512 as a separate tier.
    // D=512 follows the same layout/KV routing matrix as the original path:
    // varlen-Q selects TND and BSND otherwise; paged K/V and dense/varlen K/V
    // are selected independently by page_table/cu_seqlens_k.
    // MLA: v head dim differs from q/k; prefill q/k=(..,192) v=(..,128);
    // absorbed decode q=(..,64) q_v=(..,512) k=(..,64) v=(..,512); else equal.
    const bool has_q_v = q_v_.has_value();
    int head_size_v = head_size_og;
    if (has_q_v) {
        const at::Tensor& q_v = q_v_.value();
        TORCH_CHECK(q_v.dtype() == q_dtype, "q_v must have the same dtype as q");
        TORCH_CHECK(q_v.is_contiguous(), "Input tensor q_v must be contiguous because FA3 uses packed Qv strides");
        TORCH_CHECK(q_v.size(-1) == v.size(-1),
                    "q_v and v must share the same last (latent) dimension; got q_v=", q_v.size(-1),
                    " and v=", v.size(-1));
        head_size_v = static_cast<int>(q_v.size(-1));
    } else {
        head_size_v = static_cast<int>(v.size(-1));
    }
    // MLA is selected from the shape signature: an explicit q_v tensor, or a
    // value head dim that differs from the query/key head dim.
    const bool is_mla = has_q_v || (head_size_og != head_size_v);
    if (is_mla) {
        TORCH_CHECK(!appendKV, "MLA forward does not support append-KV (k_new/v_new)");
        TORCH_CHECK(!has_q_v || head_size_og <= 256, "MLA absorbed decode requires a query head dim <= 256");
    }
    if (head_size_og > 256) {
        TORCH_CHECK(head_size_og == 512, "FlashAttention only supports head dimension at most 256, or exactly 512");
    } else {
        TORCH_CHECK(head_size_og >= 1 && head_size_og <= 256,
                    "FlashAttention only supports head dimension in [1, 256]");
    }
    if (is_mla) {
        TORCH_CHECK(head_size_v >= 1 && head_size_v <= 512, "MLA value head dimension must be in [1, 512]; got ",
                    head_size_v);
    }
    TORCH_CHECK(k.size(-1) == head_size_og, "query and key must have the same head dimension");
    TORCH_CHECK(is_mla || v.size(-1) == head_size_og, "query and value must have the same head dimension");
    TORCH_CHECK(num_heads % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");

    const bool has_packed_mask = attn_mask_packed_keep_.has_value();
    const bool has_tree_mask = attn_mask_.has_value() || has_packed_mask;
    at::Tensor tree_mask_tensor;
    uint8_t* treeMaskDevice = nullptr;
    uint64_t treeMaskRowStride = 0;
    int64_t treeMaskUserWidth = 0;
    at::Tensor packed_mask_tensor;
    uint8_t* packedMaskDevice = nullptr;
    uint64_t packedMaskRowStride = 0;
    int64_t packedMaskUserWidthBits = 0;
    if (has_tree_mask) {
        TORCH_CHECK(layout == 0,
                    "attn_mask/attn_mask_packed_keep is only supported with the TND (varlen packed) "
                    "layout; got layout code ",
                    layout);
        TORCH_CHECK(is_varlen_q, "attn_mask/attn_mask_packed_keep requires cu_seqlens_q (TND) layout");
        // Varlen supplies its own cumulative KV offsets, even when it uses metadata.
        TORCH_CHECK(paged_KV || is_varlen_kv || !scheduler_metadata_.has_value(),
                    "custom mask does not support scheduler_metadata with a non-paged KV cache");
        TORCH_CHECK(!appendKV,
                    "attn_mask/attn_mask_packed_keep does not support append-KV (k_new/v_new) in this phase");
        TORCH_CHECK(!is_causal && window_size_left < 0 && window_size_right < 0,
                    "attn_mask/attn_mask_packed_keep is the final effective mask and cannot be combined with causal "
                    "or window_size");
        if (attn_mask_.has_value()) {
            const at::Tensor& attn_mask = attn_mask_.value();
            TORCH_CHECK(attn_mask.dim() == 2, "attn_mask must be 2-dimensional [total_q, max_seqlen_k]; got ",
                        attn_mask.dim(), " dimensions");
            TORCH_CHECK(attn_mask.dtype() == torch::kInt8, "attn_mask must have dtype torch.int8; got ",
                        attn_mask.dtype());
            TORCH_CHECK(attn_mask.is_contiguous(), "attn_mask must be contiguous");
            TORCH_CHECK(attn_mask.device().type() == at::kPrivateUse1,
                        "attn_mask must be an NPU tensor; no CPU tensors, "
                        "NumPy arrays, host scalars or mask_mod callbacks");
            TORCH_CHECK(attn_mask.device() == q.device(), "attn_mask must be on the same NPU device as q");
            TORCH_CHECK(attn_mask.size(0) == sizes[0], "attn_mask must have total_q = ", sizes[0],
                        " rows to cover the packed query; got ", attn_mask.size(0));
            TORCH_CHECK(attn_mask.size(1) > 0, "attn_mask must have a positive max_seqlen_k width");
            treeMaskUserWidth = attn_mask.size(1);
            const int64_t padRight = (32 - (treeMaskUserWidth % 32)) % 32;
            tree_mask_tensor =
                (padRight == 0) ? attn_mask : at::constant_pad_nd(attn_mask, {0, padRight}, 1);
            treeMaskRowStride = static_cast<uint64_t>(tree_mask_tensor.size(1)) * sizeof(uint8_t);
            treeMaskDevice = static_cast<uint8_t*>(tree_mask_tensor.data_ptr());
            c10_npu::NPUCachingAllocator::recordStream(tree_mask_tensor.storage().data_ptr(),
                                                       c10_npu::getCurrentNPUStream());
        }
        if (has_packed_mask) {
            const at::Tensor& packed_mask = attn_mask_packed_keep_.value();
            TORCH_CHECK(packed_mask.dim() == 2,
                        "attn_mask_packed_keep must be 2-dimensional [total_q, ceil(max_seqlen_k/8)]; got ",
                        packed_mask.dim(), " dimensions");
            TORCH_CHECK(packed_mask.dtype() == torch::kUInt8, "attn_mask_packed_keep must have dtype torch.uint8; got ",
                        packed_mask.dtype());
            TORCH_CHECK(packed_mask.is_contiguous(), "attn_mask_packed_keep must be contiguous");
            TORCH_CHECK(packed_mask.device().type() == at::kPrivateUse1,
                        "attn_mask_packed_keep must be an NPU tensor; no CPU tensors or NumPy arrays");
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

    if (out_.has_value()) {
        out = out_.value();
        TORCH_CHECK(out.dtype() == q_dtype, "output must have the same dtype as inputs");
        TORCH_CHECK(out.is_contiguous(), "Output tensor must be contiguous because FA3 uses packed output strides");
    } else if (is_bnsd) {
        // BNSD (B,H,S,D) input: the kernel reads BNSD but writes contiguous BSND, so
        // allocate the output as (B, S, H, dv) instead of empty_like(q) == (B,H,S,D).
        out = torch::empty({batch_size, seqlen_q, num_heads, static_cast<int64_t>(head_size_v)}, q.options());
    } else if (is_mla) {
        auto out_sizes = q.sizes().vec();
        out_sizes.back() = head_size_v;
        out = torch::empty(out_sizes, q.options());
    } else {
        out = torch::empty_like(q);
    }

    // If seqused_k_ was not provided, derive seqlens_k from tensor shapes or cu_seqlens_k
    if (!seqused_k_.has_value()) {
        if (is_varlen_kv) {
            seqlens_k =
                cu_seqlens_k.slice(0, 1, cu_seqlens_k.size(0)) - cu_seqlens_k.slice(0, 0, cu_seqlens_k.size(0) - 1);
            seqlens_k = seqlens_k.to(torch::kInt32);
        } else {
            int64_t seqlen_k_val = is_bnsd ? k.size(2) : k.size(1);
            seqlens_k = at::full({batch_size}, seqlen_k_val, at::dtype(torch::kInt32).device(k.device()));
        }
    }

    int64_t kvCacheSeqlen = 0; // per-batch cache capacity in append mode
    int64_t kvNewSeqlen = 0;   // per-batch new length in append mode
    if (appendKV) {
        auto k_new = k_new_.value();
        auto v_new = v_new_.value();
        TORCH_CHECK(!is_varlen_kv, "NPU FlashAttention append-KV does not support varlen-KV (cu_seqlens_k) yet");
        if (paged_KV) {
            TORCH_CHECK(max_num_blocks_per_seq > 0, "append-KV with paged KV cache requires a non-empty page table");
            TORCH_CHECK(batch_size == static_cast<int32_t>(page_table_.value().size(0)),
                        "append-KV with paged KV cache requires batch_size to equal the page table batch size");
        }
        TORCH_CHECK(v_new_.has_value(), "NPU FlashAttention append-KV: v_new must be provided together with k_new");
        TORCH_CHECK(seqused_k_.has_value(),
                    "NPU FlashAttention append-KV requires seqused_k (cache_seqlens) with the per-batch "
                    "cached lengths");
        TORCH_CHECK(k_new.dtype() == q_dtype && v_new.dtype() == q_dtype, "k_new/v_new must have the same dtype as q");
        TORCH_CHECK(k_new.dim() == 4 && v_new.dim() == 4, "append-KV k_new/v_new must be (b, s_new, h_k, d)");
        TORCH_CHECK(k_new.size(0) == batch_size && v_new.size(0) == batch_size, "k_new/v_new batch dim mismatch");
        TORCH_CHECK(k_new.size(1) == v_new.size(1) && k_new.size(1) > 0,
                    "append-KV requires a uniform new length s_new > 0");
        TORCH_CHECK(k_new.size(2) == num_heads_k && v_new.size(2) == num_heads_k, "k_new/v_new head dim mismatch");
        TORCH_CHECK(k_new.size(3) == head_size_og && v_new.size(3) == head_size_og, "k_new/v_new head size mismatch");
        // TODO: check if headdim padding enough?
        TORCH_CHECK(head_size_og % 16 == 0, "append-KV requires head dim to be a multiple of 16");
        // Per-batch cache capacity: paged = page-table row length, else the padded cache S dim.
        kvCacheSeqlen = paged_KV ? static_cast<int64_t>(max_num_blocks_per_seq) * page_block_size : k.size(1);
        kvNewSeqlen = k_new.size(1);
        at::Tensor seqlens_k_cpu_check = seqlens_k.to(at::Device(at::kCPU));
        const int32_t* sl_check = static_cast<const int32_t*>(seqlens_k_cpu_check.data_ptr());
        for (int32_t i = 0; i < batch_size; i++) {
            TORCH_CHECK(sl_check[i] >= 0 && sl_check[i] + kvNewSeqlen <= kvCacheSeqlen, "append-KV: batch ", i,
                        " cached length ", sl_check[i], " + new length ", kvNewSeqlen, " exceeds cache capacity ",
                        kvCacheSeqlen);
        }
    }

    at::Tensor workspace_tensor;
    at::Tensor mask_gpu_tensor;
    at::Tensor tiling_gpu_tensor;
    uint8_t* tilingDevice = nullptr;
    uint8_t* maskDevice = nullptr;
    bool flashDecodeFlag = false;
    fa3_mask::WidthCheck widthCheck;
    bool is_local = false;
    bool has_softcap = (softcap > 0.0f);

    at::Tensor softmaxlse =
        at::empty({batch_size, num_heads, seqlen_q}, at::device(at::kPrivateUse1).dtype(at::kFloat));
    if (is_varlen_q) {
        softmaxlse = at::empty({num_heads, sizes[0]}, at::device(at::kPrivateUse1).dtype(at::kFloat));
    }

    // TND permits every sequence in the batch to have qlen=0. There is no
    // device work in that case, and avoiding a zero-task launch also keeps the
    // scheduler independent of empty-tensor data pointers.
    if (is_varlen_q && sizes[0] == 0) {
        TORCH_CHECK(!appendKV, "TND total_q=0 does not support append-KV cache updates");
        return {out, softmaxlse};
    }

    const bool isMlaDecodePerfShape =
        MlaDecodePerf::MatchesShape(seqlen_q, num_heads, num_heads_k, head_size_og, k.size(-1), head_size_v);
    const bool mlaDecodePerfShape = isMlaDecodePerfShape && !has_tree_mask;
    TORCH_CHECK(!(has_tree_mask && isMlaDecodePerfShape && scheduler_metadata_.has_value()),
                "custom mask does not support scheduler_metadata for the MLA decode performance shape");
    TORCH_CHECK(has_q_v || !mlaDecodePerfShape, "MLA decode performance shape requires q_v");

    if (scheduler_metadata_.has_value()) {
        auto schedMd = scheduler_metadata_.value();
        TORCH_CHECK(schedMd.dtype() == at::kByte, "scheduler_metadata must be a byte tensor");
        TORCH_CHECK(schedMd.is_contiguous(), "scheduler_metadata must be contiguous");
        TORCH_CHECK(schedMd.device().type() == at::kPrivateUse1, "scheduler_metadata must be an NPU tensor");
        // Derive the mask axes (causal/SWA) from this call's arguments the same
        // way get_scheduler_metadata did when producing the buffer, so that the
        // template selection and the tiling offset match the AICPU-written
        // tiling. The metadata must have been created with matching causal /
        // window_size / has_softcap / seqlen-bound arguments. Numerical
        // scale and softcap are supplied by this forward through tiling.
        int64_t kvSeqlenBound = 0;
        if (is_varlen_kv) {
            kvSeqlenBound = max_seqlen_k_.has_value() ? max_seqlen_k_.value() : 0;
        } else if (paged_KV) {
            kvSeqlenBound = static_cast<int64_t>(max_num_blocks_per_seq) * page_block_size;
        } else {
            kvSeqlenBound = is_bnsd ? k.size(2) : k.size(1);
        }
        if (has_tree_mask) {
            widthCheck = fa3_mask::CheckMetadataWidth(treeMaskUserWidth, packedMaskUserWidthBits,
                                                     k.dim() == 3 ? k.size(0) : kvSeqlenBound, seqlens_k, cu_seqlens_k);
        }
        FwdMaskDerivation maskDer =
            DeriveFwdMask(is_causal, window_size_left, window_size_right, seqlen_q, kvSeqlenBound, has_tree_mask);
        is_causal = maskDer.is_causal;
        is_local = maskDer.is_local;
        const bool hasMask = maskDer.maskType != static_cast<uint32_t>(FaiKenel::MaskType::NO_MASK);
        TORCH_CHECK(static_cast<uint64_t>(schedMd.nbytes()) == fa_metadata::MetadataBytes(hasMask),
                    "scheduler_metadata buffer size must exactly match this call's "
                    "causal/window-derived layout");
        auto metaBase = static_cast<uint8_t*>(schedMd.data_ptr());
        tilingDevice = metaBase + fa_metadata::TilingOffset(hasMask);
        if (hasMask) {
            if (has_tree_mask) {
                maskDevice = treeMaskDevice;
            } else {
                mask_gpu_tensor = MakeDeviceTriuMask();
                maskDevice = static_cast<uint8_t*>(mask_gpu_tensor.data_ptr());
            }
        }
        int64_t wsBase = static_cast<int64_t>(fa_metadata::WorkSpaceSize(blockDim));
        int64_t wsSplit = 0;
        if (((paged_KV && is_varlen_q) || mlaDecodePerfShape) && !is_local) {
            // FD has at most 128 rows per (batch, KV head), and each internal
            // core boundary adds at most 128 partial rows. Independently, each
            // core has at most two partial Q/head tiles. Bound both without
            // copying device lengths or scaling the reservation with KV capacity.
            const int64_t coreNum = blockDim;
            const int64_t kvGroups = static_cast<int64_t>(batch_size) * num_heads_k;
            const int64_t rowBlocksUpper =
                (coreNum == 0 || kvGroups == 0) ? 0 : std::min(2 * coreNum, kvGroups + coreNum - 1);
            const int64_t partialRowsUpper = fa_split::Q_TILE_CEIL * rowBlocksUpper;
            wsSplit = partialRowsUpper * (static_cast<int64_t>(head_size_v) + 1) * sizeof(float);
        }
        workspace_tensor = at::empty({wsBase + wsSplit}, at::device(at::kPrivateUse1).dtype(at::kByte));
        launchBlockDim = blockDim;
        if (mlaDecodePerfShape && !is_local) {
            const uint32_t groupSize = static_cast<uint32_t>(num_heads / num_heads_k);
            const uint32_t qNBlockTile = fa_split::GetQNBlockTile(1U, groupSize, true);
            const uint32_t qNBlocks = (groupSize + qNBlockTile - 1U) / qNBlockTile;
            const int64_t kvLen = paged_KV ? static_cast<int64_t>(max_num_blocks_per_seq) * page_block_size
                                           : (is_varlen_q ? k.size(0) : (is_bnsd ? k.size(2) : k.size(1)));
            const uint32_t kvBlocks =
                (static_cast<uint32_t>(kvLen) + fa_split::DECODE_KV_STACK_LEN - 1U) / fa_split::DECODE_KV_STACK_LEN;
            uint32_t kvSegments = 1U;
            if (num_splits != 1) {
                kvSegments = num_splits > 1 ? std::min<uint32_t>(num_splits, kvBlocks) : kvBlocks;
            }
            const uint32_t tasks =
                static_cast<uint32_t>(batch_size) * static_cast<uint32_t>(num_heads_k) * qNBlocks * kvSegments;
            launchBlockDim = std::max(1U, std::min(blockDim, tasks));
        }
    } else {
        at::Tensor tiling_cpu_tensor =
            at::empty({static_cast<int64_t>(sizeof(FAInferTilingData))}, at::device(c10::kCPU).dtype(at::kByte));
        FAInferTilingData* tiling_cpu_ptr = reinterpret_cast<FAInferTilingData*>(tiling_cpu_tensor.data_ptr<uint8_t>());
        std::memset(tiling_cpu_ptr, 0, sizeof(FAInferTilingData));
        tiling_cpu_ptr->set_mlaDecodePerf(mlaDecodePerfShape ? 1U : 0U);

        at::Tensor seqlenk_cpu_tensor = seqlens_k.to(at::Device(at::kCPU));
        int32_t* seqlens_k_cpu = static_cast<int32_t*>(seqlenk_cpu_tensor.data_ptr());
        int32_t* seqlens_q_cpu = nullptr;
        at::Tensor seqlens_q_cpu_tensor;
        if (seqused_q_.has_value()) {
            // Host tiling follows the *used* lengths, matching the AICPU path.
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
        tiling_cpu_ptr->set_batch(static_cast<uint32_t>(batch_size));
        tiling_cpu_ptr->set_numHeads(static_cast<uint32_t>(num_heads));
        tiling_cpu_ptr->set_kvHeads(static_cast<uint32_t>(num_heads_k));
        tiling_cpu_ptr->set_embeddingSize(static_cast<uint32_t>(head_size_og));
        tiling_cpu_ptr->set_embeddingSizeV(static_cast<uint32_t>(head_size_v));
        tiling_cpu_ptr->set_numBlocks(static_cast<uint32_t>(num_blocks));
        tiling_cpu_ptr->set_blockSize(static_cast<uint32_t>(page_block_size));
        tiling_cpu_ptr->set_maxNumBlocksPerBatch(static_cast<uint32_t>(max_num_blocks_per_seq));
        tiling_cpu_ptr->set_maxQSeqlen(seqlen_q);
        // Append-KV: total S per batch = old (cached) + new.
        int32_t max_kv_seqlen = 0;
        for (int32_t i = 0; i < batch_size; i++) {
            int32_t kvSeqlenOld = seqlens_k_cpu[i];
            max_kv_seqlen = std::max(max_kv_seqlen, kvSeqlenOld + static_cast<int32_t>(kvNewSeqlen));
        }
        tiling_cpu_ptr->set_maxKvSeqlen(static_cast<uint32_t>(max_kv_seqlen));
        tiling_cpu_ptr->set_kvNewSeqlen(appendKV ? static_cast<uint32_t>(kvNewSeqlen) : 0U);
        tiling_cpu_ptr->set_kvCacheSeqlen(appendKV ? static_cast<uint32_t>(kvCacheSeqlen) : 0U);
        const int64_t declared_k =
            max_seqlen_k_.value_or(paged_KV ? static_cast<int64_t>(max_num_blocks_per_seq) * page_block_size
                                            : (k.dim() == 4 ? k.size(1) : static_cast<int64_t>(max_kv_seqlen)));
        NormalizeAttentionWindow(is_causal, seqlen_q, declared_k, window_size_left, window_size_right, is_causal,
                                 is_local);
        TORCH_CHECK(!(appendKV && is_local),
                    "NPU FlashAttention append-KV does not support sliding-window attention (window_size) yet");
        if (has_tree_mask) {
            if (attn_mask_.has_value()) {
                TORCH_CHECK(treeMaskUserWidth >= static_cast<int64_t>(max_kv_seqlen), "attn_mask width (",
                            treeMaskUserWidth, ") must cover the maximum KV sequence length (", max_kv_seqlen, ")");
            }
            if (has_packed_mask) {
                TORCH_CHECK(packedMaskUserWidthBits >= static_cast<int64_t>(max_kv_seqlen),
                            "attn_mask_packed_keep width (", packedMaskUserWidthBits,
                            " bits) must cover the maximum "
                            "KV sequence length (",
                            max_kv_seqlen, ")");
            }
            tiling_cpu_ptr->set_maskType(static_cast<uint32_t>(FaiKenel::MaskType::MASK_TREE));
        } else if (is_local) {
            tiling_cpu_ptr->set_windowSizeLeft(window_size_left);
            tiling_cpu_ptr->set_windowSizeRight(window_size_right);
            tiling_cpu_ptr->set_maskType(static_cast<uint32_t>(FaiKenel::MaskType::MASK_BAND));
        } else if (is_causal) {
            tiling_cpu_ptr->set_maskType(static_cast<uint32_t>(FaiKenel::MaskType::MASK_CAUSAL));
        }

        uint32_t totalTaskNum = 0;
        uint32_t groupSize = num_heads / num_heads_k;
        // fuseTask: grouped head tiles (a task may span KV groups, and an MHA tail
        // can pack several heads) need one geometry per batch. The fixed-layout
        // path has a single Q length, so it is computed once here and handed to the
        // kernel through the tiling. TND (cu_seqlens_q / seqused_q) has per-batch Q
        // lengths: nothing is published and the kernel derives the shape of each
        // batch with the varlen variant of MakeTaskShape (same rule V2 uses).
        const bool fusedTask = !paged_KV && !appendKV && !mlaDecodePerfShape;
        const bool perBatchShape = fusedTask && is_varlen_q;
        fa_fused::TaskShape fusedShape{};
        if (fusedTask && !perBatchShape) {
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
            uint64_t kvSeqlen = *(seqlens_k_cpu + batchIdx);
            uint64_t curQNBlockTile = fa_split::GetQNBlockTile(qSeqlen, groupSize, mlaDecodePerfShape);
            uint64_t qNBlockNumPerGroup = (groupSize + curQNBlockTile - 1) / curQNBlockTile;
            uint64_t curQNBlockNum = qNBlockNumPerGroup * num_heads_k;
            uint64_t curQSBlockTile = fa_split::GetQSBlockTile(kvSeqlen);
            uint64_t curQSBlockNum = (qSeqlen + curQSBlockTile - 1) / curQSBlockTile;
            uint64_t curTaskNum = curQNBlockNum * curQSBlockNum;
            if (fusedTask) {
                curTaskNum = perBatchShape
                                 ? fa_fused::MakeTaskShape(qSeqlen, num_heads, num_heads_k, batch_size, blockDim, false)
                                       .totalTasks
                                 : fusedShape.totalTasks;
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
            int64_t kvSeqlenVal = *(seqlens_k_cpu + batchIdx) + (appendKV ? kvNewSeqlen : 0);
            if (seqlens_q_cpu != nullptr) {
                qSeqlenVal = *(seqlens_q_cpu + batchIdx);
            }
            maxQSeqlenCalc = std::max(maxQSeqlenCalc, qSeqlenVal);
            minQSeqlenCalc = std::min(minQSeqlenCalc, qSeqlenVal);
            maxKVSeqlenCalc = std::max(maxKVSeqlenCalc, kvSeqlenVal);
        }
        const uint32_t numTasks = static_cast<uint32_t>(batch_size * num_heads_k);
        const bool isLongSeq = (static_cast<double>(numTasks) <= 0.8 * blockDim) &&
                               (maxKVSeqlenCalc >= static_cast<int64_t>(blockDim) * 512);
        const bool isShortSeq = (static_cast<double>(numTasks) <= 0.4 * blockDim) && (maxKVSeqlenCalc >= 1024);
        const bool genericFdLayout = paged_KV && is_varlen_q;
        const bool mlaFdLayout = mlaDecodePerfShape && (num_splits != 1);
        const bool fdLayout = genericFdLayout || mlaFdLayout;
        flashDecodeFlag = fdLayout && !is_local && (maxQSeqlenCalc * groupSize <= 128) && (maxQSeqlenCalc <= 16) &&
                          (maxKVSeqlenCalc >= 1024) && (minQSeqlenCalc > 0) && (isLongSeq || isShortSeq);
        tiling_cpu_ptr->set_flashDecodeFlag(flashDecodeFlag ? 1U : 0U);
        tiling_cpu_ptr->set_numSplits(num_splits > 0 ? static_cast<uint32_t>(num_splits) : 1U);

        fa_split::SplitContext splitCtx{};
        splitCtx.batch_size = batch_size;
        splitCtx.num_heads = num_heads;
        splitCtx.num_heads_k = num_heads_k;
        splitCtx.seqlen_q = seqlen_q;
        splitCtx.head_size_v = head_size_v;
        splitCtx.seqlens_q_cpu = seqlens_q_cpu;
        splitCtx.seqlens_k_cpu = seqlens_k_cpu;
        splitCtx.blockDim = blockDim;
        splitCtx.num_splits = static_cast<int32_t>(num_splits);
        splitCtx.kvNewSeqlen = appendKV ? static_cast<int32_t>(kvNewSeqlen) : 0;
        splitCtx.mlaDecodePerf = mlaDecodePerfShape;
        if (flashDecodeFlag) {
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
        int64_t workSpaceSize = static_cast<int64_t>(mm1OutSize + smOnlineOutSize + mm2OutSize + UpdateSize +
                                                     splitLseTotalSize + splitOTotalSize);

        workspace_tensor = at::empty({workSpaceSize}, at::device(at::kPrivateUse1).dtype(at::kByte));
        // Empty FD splits (split \cap window == ∅) never write partials; init like FA GPU
        // (Oaccum=0, LSEaccum=-inf) so CombineScale ignores them.
        if (flashDecodeFlag && (splitLseTotalSize > 0 || splitOTotalSize > 0)) {
            auto float_opts = workspace_tensor.options().dtype(at::kFloat);
            if (splitLseTotalSize > 0) {
                TORCH_CHECK(splitLseTotalSize % sizeof(float) == 0,
                            "splitLseTotalSize must be a multiple of sizeof(float)");
                at::Tensor lse_init = at::full({static_cast<int64_t>(splitLseTotalSize / sizeof(float))},
                                               -std::numeric_limits<float>::infinity(), float_opts);
                workspace_tensor.narrow(/*dim=*/0, /*start=*/0, static_cast<int64_t>(splitLseTotalSize))
                    .copy_(lse_init.view(at::kByte));
            }
            if (splitOTotalSize > 0) {
                TORCH_CHECK(splitOTotalSize % sizeof(float) == 0,
                            "splitOTotalSize must be a multiple of sizeof(float)");
                at::Tensor o_init = at::zeros({static_cast<int64_t>(splitOTotalSize / sizeof(float))}, float_opts);
                workspace_tensor
                    .narrow(/*dim=*/0, static_cast<int64_t>(splitLseTotalSize), static_cast<int64_t>(splitOTotalSize))
                    .copy_(o_init.view(at::kByte));
            }
        }
        tiling_cpu_ptr->set_mm1OutSize(mm1OutSize);
        tiling_cpu_ptr->set_smOnlineOutSize(smOnlineOutSize);
        tiling_cpu_ptr->set_mm2OutSize(mm2OutSize);
        tiling_cpu_ptr->set_UpdateSize(UpdateSize);
        tiling_cpu_ptr->set_workSpaceSize(workSpaceSize);
        if (is_causal || is_local) {
            mask_gpu_tensor = MakeDeviceTriuMask();
        }
        tiling_gpu_tensor = tiling_cpu_tensor.to(at::Device(at::kPrivateUse1));
        tilingDevice = static_cast<uint8_t*>(tiling_gpu_tensor.data_ptr());
        maskDevice = (is_causal || is_local) ? static_cast<uint8_t*>(mask_gpu_tensor.data_ptr()) : nullptr;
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
    auto qSeqDevice = is_varlen_q ? static_cast<uint8_t*>(seqlenq_gpu_tensor.data_ptr()) : nullptr;
    auto kvSeqDevice = static_cast<uint8_t*>(seqlenk_gpu_tensor.data_ptr());
    auto workspaceDevice = static_cast<uint8_t*>(workspace_tensor.data_ptr());
    auto softmaxLseDevice = static_cast<uint8_t*>(softmaxlse.data_ptr());
    // Forward kernel launches live in fwd_dispatch_<dtype>_<layout>.cpp. The layout
    // template argument is selected from the host `layout` code; dtype and
    // paged/causal are resolved in dispatch; FD is selected on device.
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);

    FwdLaunchArgs fwd_args;
    fwd_args.launchBlockDim = launchBlockDim;
    fwd_args.aclStream = aclStream;
    fwd_args.fftsAddr = fftsAddr;
    fwd_args.is_bf16 = is_bf16;
    fwd_args.paged_KV = paged_KV;
    fwd_args.is_causal = is_causal;
    fwd_args.is_local = is_local;
    fwd_args.has_softcap = has_softcap;
    // Host layout codes (0 = TND, 1 = BSND, 2 = BNSD) map onto the kernel enum.
    fwd_args.layout = (layout == 0) ? FaiKenel::inputLayout::TND
                                    : (is_bnsd ? FaiKenel::inputLayout::BNSD : FaiKenel::inputLayout::BSND);
    fwd_args.kv_seqlen_allocated = kv_seqlen_allocated;
    fwd_args.sequsedQDevice = seqused_q_.has_value() ? static_cast<uint8_t*>(seqused_q_.value().data_ptr()) : nullptr;
    fwd_args.sequsedKVDevice = seqused_k_.has_value() ? static_cast<uint8_t*>(seqused_k_.value().data_ptr()) : nullptr;
    fwd_args.qvDevice = has_q_v ? static_cast<uint8_t*>(q_v_.value().data_ptr()) : nullptr;
    fwd_args.qDevice = qDevice;
    fwd_args.kDevice = kDevice;
    fwd_args.vDevice = vDevice;
    fwd_args.kNewDevice = appendKV ? static_cast<uint8_t*>(k_new_.value().data_ptr()) : nullptr;
    fwd_args.vNewDevice = appendKV ? static_cast<uint8_t*>(v_new_.value().data_ptr()) : nullptr;
    fwd_args.maskDevice = has_tree_mask ? treeMaskDevice : maskDevice;
    fwd_args.hasTreeMask = has_tree_mask;
    fwd_args.treeMaskRowStride = treeMaskRowStride;
    fwd_args.maskPackedDevice = has_packed_mask ? packedMaskDevice : nullptr;
    fwd_args.packedMaskRowStride = packedMaskRowStride;
    fwd_args.blockTableDevice = blockTableDevice;
    fwd_args.oDevice = oDevice;
    fwd_args.softmaxLseDevice = softmaxLseDevice;
    fwd_args.qSeqDevice = qSeqDevice;
    fwd_args.kvSeqDevice = kvSeqDevice;
    fwd_args.workspaceDevice = workspaceDevice;
    fwd_args.tiling = {
        reinterpret_cast<uint64_t>(tilingDevice),
        has_softcap ? 2.0f * softmax_scale / softcap : softmax_scale,
        softcap,
        paged_KV ? static_cast<uint64_t>(k.stride(0)) : 0U,
        paged_KV ? static_cast<uint64_t>(v.stride(0)) : 0U,
        paged_KV ? static_cast<uint64_t>(k.stride(1)) : 0U,
        paged_KV ? static_cast<uint64_t>(v.stride(1)) : 0U,
        paged_KV ? static_cast<uint64_t>(k.stride(2)) : 0U,
        paged_KV ? static_cast<uint64_t>(v.stride(2)) : 0U,
        is_varlen_q ? static_cast<uint64_t>(q.size(0)) : 0U,
        has_tree_mask ? treeMaskRowStride : 0U,
        has_packed_mask ? packedMaskRowStride : 0U,
    };
    widthCheck.Bind(out, softmaxlse);
    fa_profile::RunAiCore(
        "ascendc_fa_infer", fwd_args.aclStream, fwd_args.launchBlockDim,
        {"910/FA3/FAInfer",
         FA_DFX_IN({"q", q}, {"k", k}, {"v", v}, mask_gpu_tensor, {"page_table", block_table},
                   {"cu_seqlens_q", is_varlen_q ? &seqlenq_gpu_tensor : nullptr, "q_seq"},
                   {is_varlen_kv ? "cu_seqlens_k" : (seqused_k_ ? "seqused_k" : nullptr), seqlenk_gpu_tensor, "kv_seq"},
                   {"seqused_q", seqused_q_}, {"seqused_k", is_varlen_kv ? fa_profile::Tensor(seqused_k_) : nullptr},
                   {"qv", has_q_v ? fa_profile::Tensor(q_v_) : nullptr},
                   {"k_new", appendKV ? fa_profile::Tensor(k_new_) : nullptr},
                   {"v_new", appendKV ? fa_profile::Tensor(v_new_) : nullptr},
                   {"scheduler_metadata", fa_profile::Tensor(scheduler_metadata_)}),
         FA_DFX_OUT(out, softmaxlse),
         FA_DFX_ATTRS({"causal", is_causal},
                      {"window_size", fa_profile::WindowSize{window_size_left, window_size_right}},
                      {"softmax_scale", softmax_scale}, {"softcap", softcap},
                      {"max_seqlen_q", is_varlen_q ? max_seqlen_q_ : std::nullopt}, {"max_seqlen_k", max_seqlen_k_},
                      {"num_splits", fa_profile::When((paged_KV && is_varlen_q) || mlaDecodePerfShape, num_splits)})},
        [fwd_args, layout, tree_mask_tensor, packed_mask_tensor, widthCheck,
         mask_seqlens = has_tree_mask ? seqlenk_gpu_tensor : at::Tensor{}] {
            switch (layout) {
            case 0:
                launch_fwd<FaiKenel::inputLayout::TND>(fwd_args);
                break;
            case 2:
                launch_fwd<FaiKenel::inputLayout::BNSD>(fwd_args);
                break;
            default:
                launch_fwd<FaiKenel::inputLayout::BSND>(fwd_args);
                break;
            }
            widthCheck.Launch(fwd_args.aclStream);
        });
    return {out, softmaxlse};
}

at::Tensor get_scheduler_metadata(int64_t batch_size, int64_t max_seqlen_q, int64_t max_seqlen_k, int64_t num_heads_q,
                                  int64_t num_heads_kv, int64_t headdim, int64_t headdim_v, pybind11::object qkv_dtype,
                                  at::Tensor cache_seqlens, std::optional<at::Tensor> seqlens_q,
                                  std::optional<at::Tensor> cu_seqlens_k, std::optional<at::Tensor> cu_seqlens_k_new,
                                  std::optional<at::Tensor> cache_leftpad, std::optional<int64_t> page_size,
                                  int64_t max_seqlen_k_new, bool causal, int64_t window_size_left,
                                  int64_t window_size_right, int64_t attention_chunk, bool has_softcap,
                                  int64_t num_splits, std::optional<bool> pack_gqa, int64_t sm_margin)
{
    const c10::OptionalDeviceGuard device_guard(device_of(cache_seqlens));
    const bool is_varlen_q = seqlens_q.has_value();
    void* seqlensQDev = nullptr;
    if (is_varlen_q) {
        auto seqlens_q_t = seqlens_q.value();
        TORCH_CHECK(seqlens_q_t.dtype() == torch::kInt32, "seqlens_q must have dtype int32");
        seqlensQDev = seqlens_q_t.data_ptr();
    }
    TORCH_CHECK(cache_seqlens.dtype() == torch::kInt32, "cache_seqlens must have dtype int32");
    TORCH_CHECK(batch_size > 0 && num_heads_q > 0 && num_heads_kv > 0 && num_heads_q % num_heads_kv == 0,
                "invalid batch or head dimensions");
    const bool is_varlen_kv = cu_seqlens_k.has_value();
    const uint32_t ps = page_size.has_value() ? static_cast<uint32_t>(page_size.value()) : 128;
    const uint32_t blockDim = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    TORCH_CHECK(num_splits >= 0 && num_splits <= static_cast<int64_t>(blockDim),
                "NPU FlashAttention supports num_splits in [0, ", blockDim,
                "] (0 = auto; upper bound = number of AI cores). ");
    const bool mlaDecodePerfShape =
        MlaDecodePerf::MatchesShape(max_seqlen_q, num_heads_q, num_heads_kv, headdim, headdim, headdim_v);
    TORCH_CHECK(num_splits <= 1 || (page_size.has_value() && is_varlen_q) || mlaDecodePerfShape,
                "NPU FlashAttention num_splits>1 currently requires paged KV cache and varlen-q (TND) layout, "
                "except for the MLA decode performance shape");
    FwdMaskDerivation maskDer = DeriveFwdMask(causal, window_size_left, window_size_right, max_seqlen_q, max_seqlen_k);
    FAMetadataArgs args{};
    args.seqlensQAddr = is_varlen_q ? reinterpret_cast<uint64_t>(seqlensQDev) : 0ULL;
    args.cacheSeqlensAddr = reinterpret_cast<uint64_t>(cache_seqlens.data_ptr());
    args.metaOutAddr = 0; // set by GetSchedulerMetadataImpl
    args.batch = static_cast<uint32_t>(batch_size);
    args.numHeads = static_cast<uint32_t>(num_heads_q);
    args.numHeadsK = static_cast<uint32_t>(num_heads_kv);
    args.embeddingSize = static_cast<uint32_t>(headdim);
    args.embeddingSizeV = static_cast<uint32_t>(headdim_v);
    args.mlaDecodePerf = mlaDecodePerfShape ? 1U : 0U;
    args.numBlocks = 0;
    args.blockSize = ps;
    args.maxNumBlocksPerBatch = page_size.has_value() ? ((static_cast<uint32_t>(max_seqlen_k) + ps - 1) / ps) : 0;
    args.maxQSeqlen = static_cast<uint32_t>(max_seqlen_q);
    args.maskType = maskDer.maskType;
    args.windowSizeLeft = maskDer.window_left;
    args.windowSizeRight = maskDer.window_right;
    args.blockDim = blockDim;
    args.isVarlen = is_varlen_q ? 1U : 0U;
    args.isVarlenKv = is_varlen_kv ? 1U : 0U;
    args.pagedKV = page_size.has_value() ? 1U : 0U;
    args.numSplits = static_cast<uint32_t>(num_splits);
    // The 910 schedule is independent of has_softcap; the forward selects its kernel specialization.
    // Append-KV tiling fields: kvNewSeqlen = new length (uniform), kvCacheSeqlen = cache capacity.
    args.kvNewSeqlen = (max_seqlen_k_new > 0) ? static_cast<uint32_t>(max_seqlen_k_new) : 0U;
    args.kvCacheSeqlen = static_cast<uint32_t>(max_seqlen_k);
    return GetSchedulerMetadataImpl(
        args, cache_seqlens, seqlens_q,
        FA_DFX_ATTRS({"batch_size", batch_size}, {"max_seqlen_q", max_seqlen_q}, {"max_seqlen_k", max_seqlen_k},
                     {"num_heads_q", num_heads_q}, {"num_heads_kv", num_heads_kv}, {"headdim", headdim},
                     {"headdim_v", headdim_v}, {"num_splits", num_splits}, {"causal", causal},
                     {"window_size", fa_profile::WindowSize{window_size_left, window_size_right}},
                     {"page_size", page_size},
                     {"max_seqlen_k_new", fa_profile::When(max_seqlen_k_new > 0, max_seqlen_k_new)}));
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

    // input/output tensor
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

    // parse shape args (BSND vs TND)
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
    TORCH_CHECK(dout_sizes.size() == qsizes.size() && out_sizes.size() == qsizes.size(),
                "mha_bwd: q/dout/out must have the same rank");
    for (int64_t i = 0; i + 1 < static_cast<int64_t>(qsizes.size()); i++) {
        TORCH_CHECK(qsizes[i] == dout_sizes[i] && qsizes[i] == out_sizes[i],
                    "mha_bwd: q and dout/out must match except the head dimension");
    }
    TORCH_CHECK(static_cast<uint32_t>(out_sizes[expected_dim - 1]) == v_headdim, "mha_bwd: out head dim must match v");
    TORCH_CHECK(ksizes.size() == vsizes.size(), "mha_bwd: k and v must have the same rank");
    for (int64_t i = 0; i + 1 < static_cast<int64_t>(ksizes.size()); i++) {
        TORCH_CHECK(ksizes[i] == vsizes[i], "mha_bwd: k and v must match except the head dimension");
    }
    if (is_varlen_q) {
        // TND: q/dout=(total_q,nheads,d), k/v=(total_k,nheads_k,d)
        TORCH_CHECK(static_cast<uint32_t>(vsizes[1]) == nheads_k, "mha_bwd: v nheads_k must match k");
    } else {
        // BSND: q/dout=(b,s_q,nheads,d), k/v=(b,s_k,nheads_k,d)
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

    // tiling args set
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
    fagInfo.allowDsLo = !original_qk_gt_v && q_headdim == v_headdim;
    fagInfo.allowPairedKv = fagInfo.allowDsLo;
    // Use FAG constants, independently of the public layout codes.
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
        fagInfo.allowPairedKv = fagInfo.allowPairedKv && (batch_size == 1 || batch_size == 8) &&
                                q.size(0) == fagInfo.qSeqlenList[batch_size - 1] &&
                                k.size(0) == fagInfo.kvSeqlenList[batch_size - 1];
        for (int i = 0; i < batch_size && fagInfo.allowPairedKv && batch_size > 1; ++i) {
            const int start = i == 0 ? 0 : fagInfo.qSeqlenList[i - 1];
            const int length = fagInfo.qSeqlenList[i] - start;
            fagInfo.allowPairedKv =
                fagInfo.qSeqlenList[i] == fagInfo.kvSeqlenList[i] && (length == 4096 || length == 8192);
        }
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
    const bool usePairedKv = FAGTiling::CanUsePairedKv(fagInfo, fagTilingData);
    const bool densePipe = !is_bnsd && !deterministic && !has_attn_mask && !has_softcap && fagInfo.allowDsLo &&
                           fagTilingData.keepProb == 1.0f && !fagInfo.qUsedLenList && !fagInfo.kvUsedLenList &&
                           max_seqlen_q == 2048 && max_seqlen_k == 2048 && nheads == 128 &&
                           ((q_headdim == 256 && nheads_k == 8) || (is_varlen_q && q_headdim == 192 && nheads_k == 64));
    bool fullDense = densePipe && ((batch_size == 4 && q_headdim == 256) || (batch_size == 2 && q_headdim == 192));
    if (is_varlen_q && fullDense) {
        fullDense =
            q.size(0) == fagInfo.qSeqlenList[batch_size - 1] && k.size(0) == fagInfo.kvSeqlenList[batch_size - 1];
        for (int i = 0; i < batch_size && fullDense; ++i) {
            const int length = fagInfo.qSeqlenList[i] - (i == 0 ? 0 : fagInfo.qSeqlenList[i - 1]);
            fullDense = fagInfo.qSeqlenList[i] == fagInfo.kvSeqlenList[i] && (length == 1024 || length == 2048);
        }
    }
    const bool packedDense = fullDense && q_headdim == 256;
    // Each KV tile rereads Q and dO. Keep the sequence rows of each head contiguous.
    auto pack = [usePairedKv, packedDense](const at::Tensor& tensor) {
        return (usePairedKv || packedDense) ? tensor.transpose(-3, -2).contiguous().transpose(-3, -2) : tensor;
    };
    auto qRead = pack(q);
    auto doRead = pack(dout);
    fagTilingData.inputStrides = {tensor_strides(qRead),  tensor_strides(k),   tensor_strides(v),
                                  tensor_strides(doRead), tensor_strides(out), 1};
    // The short head-owned path can initialize every output with its first write.
    fagTilingData.fullPackedTensors = is_mla_headdim && is_varlen_q && q.size(0) == fagTilingData.t1 &&
                                      k.size(0) == fagTilingData.t2 && v.size(0) == fagTilingData.t2;
    // Host-only std::vector members must not be shallow-copied into the GM tiling buffer.
    fagTilingData.actualSeqQlen.clear();
    fagTilingData.actualSeqKvlen.clear();
    std::memcpy(tiling_cpu_tensor.data_ptr<uint8_t>(), &fagTilingData, sizeof(FAGTilingData));
    // TODO: varlen-specific tiling fields can be extended here once bwd TND kernel is finalized.
    at::Tensor tiling_gpu_tensor = tiling_cpu_tensor.to(at::Device(at::kPrivateUse1));

    // alloc workspace: use tiling-computed size to avoid OOB in shape-dependent paths.
    uint64_t workspaceSize = static_cast<uint64_t>(fagTilingData.workspaceSize);
    TORCH_CHECK(workspaceSize > 0, "mha_bwd: invalid workspace size from tiling.");
    at::Tensor workspace_tensor =
        at::empty({static_cast<long>(workspaceSize)}, at::device(at::kPrivateUse1).dtype(at::kByte));

    // alloc custom attn_mask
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
    auto qDevice = static_cast<uint8_t*>(qRead.data_ptr());
    auto kDevice = static_cast<uint8_t*>(k.data_ptr());
    auto vDevice = static_cast<uint8_t*>(v.data_ptr());
    auto outDevice = static_cast<uint8_t*>(out.data_ptr());
    auto dOutDevice = static_cast<uint8_t*>(doRead.data_ptr());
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
        // TND kernel expects cumulative seqlens with length B (no leading zero).
        seqlenq_gpu_tensor = cu_seqlens_q.slice(0, 1, cu_seqlens_q.size(0)).contiguous();
        seqlenk_gpu_tensor = cu_seqlens_k.slice(0, 1, cu_seqlens_k.size(0)).contiguous();
        cuSeqQlenDevice = static_cast<uint8_t*>(const_cast<void*>(seqlenq_gpu_tensor.data_ptr()));
        cuSeqKvlenDevice = static_cast<uint8_t*>(const_cast<void*>(seqlenk_gpu_tensor.data_ptr()));
    }

    // Backward FAGGeneral kernel launches live in
    // bwd_dispatch_<dtype>_<layout>.cpp. Layout is selected at runtime by
    // is_varlen_q (varlen => TND, else BSND); dtype, mask, deterministic, and
    // headdim are resolved inside the dispatch. The OpCommand
    // ("ascendc_fag_general") wrapper is applied inside the dispatch.
    BwdLaunchArgs bwd_args;
    bwd_args.blockDim = blockDim;
    bwd_args.aclStream = aclStream;
    bwd_args.fftsAddr = fftsAddr;
    bwd_args.is_bf16 = is_bf16;
    bwd_args.is_softcap = has_softcap;
    bwd_args.has_attn_mask = has_attn_mask;
    // 单 tile 且 g==1 时 AdjustCvInner 会关闭确定性并跳过 DTM 预留，启动标志与 tiling 结果保持一致。
    if (deterministic && !fagTilingData.isDeterministic) {
        TORCH_WARN_ONCE(
            "mha_bwd: deterministic=true is ignored for a single tile with g==1; DTM workspace is not reserved.");
    }
    bwd_args.deterministic = fagTilingData.isDeterministic;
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
    at::Tensor scoreWorkspace;
    if (usePairedKv) {
        const int64_t scoreBytes =
            static_cast<int64_t>(blockDim) * 3 * 2 * fagTilingData.s1CvInner * fagTilingData.s2CvInner * sizeof(float);
        scoreWorkspace = at::empty({scoreBytes}, q.options().dtype(at::kByte));
        c10_npu::NPUCachingAllocator::recordStream(scoreWorkspace.storage().data_ptr(), c10_npu::getCurrentNPUStream());
    }
    fa_profile::RunDispatch(aclStream, blockDim,
                            FA_DFX_IN(dout, q, k, v, out, mask_gpu_tensor, softmax_lse, seqlenq_gpu_tensor,
                                      seqlenk_gpu_tensor, seqused_q_, seqused_k_),
                            FA_DFX_OUT(dq, dk, dv), [&] {
                                if (fullDense) {
                                    launch_bwd_dense(bwd_args, nullptr, is_varlen_q);
                                } else if (usePairedKv) {
                                    launch_bwd_paired_kv(bwd_args, static_cast<uint8_t*>(scoreWorkspace.data_ptr()),
                                                         is_varlen_q);
                                } else if (is_varlen_q) {
                                    launch_bwd<TND>(bwd_args);
                                } else if (is_bnsd) {
                                    launch_bwd<BNSD>(bwd_args);
                                } else {
                                    launch_bwd<BSND>(bwd_args);
                                }
                            });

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
// counterpart: it consumes caller-owned dense fp32 partials
// (num_splits, B, S, H, D) or (num_splits, T, H, D) and mirrors the NV
// flash_attn_3::fwd_combine contract.
// ---------------------------------------------------------------------------
std::vector<at::Tensor> mha_combine(at::Tensor out_partial, at::Tensor lse_partial,
                                    std::optional<at::Tensor> out_ = std::nullopt,
                                    std::optional<at::ScalarType> out_dtype_ = std::nullopt,
                                    std::optional<at::Tensor> cu_seqlens = std::nullopt,
                                    std::optional<at::Tensor> seqused = std::nullopt, bool return_lse = true)
{
    TORCH_CHECK(out_partial.device().type() == at::kPrivateUse1, "out_partial must be on NPU");
    TORCH_CHECK(lse_partial.device().type() == at::kPrivateUse1, "lse_partial must be on NPU");
    TORCH_CHECK(out_partial.scalar_type() == at::kFloat, "Attention combine function only support fp32 data type");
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

    const auto out_type = out_.has_value() ? out_->scalar_type() : out_dtype_.value_or(out_partial.scalar_type());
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

    // cu_seqlens/seqused are validated only; combine processes every row independently.
    if (cu_seqlens.has_value()) {
        TORCH_CHECK(cu_seqlens->scalar_type() == at::kInt && cu_seqlens->dim() == 1 && cu_seqlens->numel() >= 2,
                    "cu_seqlens must be a 1-D int32 tensor with at least 2 elements");
    }
    if (seqused.has_value()) {
        TORCH_CHECK(seqused->scalar_type() == at::kInt && seqused->dim() == 1 && seqused->numel() >= 1,
                    "seqused must be a 1-D int32 tensor");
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
    fa_profile::RunAiCore("ascendc_fa_combine", args.aclStream, args.launchBlockDim,
                          {FA_DFX_IN(out_partial, lse_partial), FA_DFX_OUT(out, return_lse ? &lse_out : nullptr)},
                          [args, is_fp16, is_bf16] {
                              if (is_fp16) {
                                  launch_combine_fp16(args);
                              } else if (is_bf16) {
                                  launch_combine_bf16(args);
                              } else {
                                  launch_combine_fp32(args);
                              }
                          });
    return {out, lse_out};
}

PYBIND11_MODULE(flash_attn_npu_3, m)
{
    fa_profile::RegisterProfilingCallback();
    m.doc() = "FlashAttention";
    m.def("_clear_device_mask_cache", &ClearDeviceTriuMaskCache);
    py::module_::import("atexit").attr("register")(m.attr("_clear_device_mask_cache"));
    m.def("fwd", &mha_fwd, "Forward pass, with KV-cache", py::arg("q"), py::arg("k"), py::arg("v"), py::arg("k_new"),
          py::arg("v_new"), py::arg("qv"), py::arg("out"), py::arg("cu_seqlens_q"), py::arg("cu_seqlens_k"),
          py::arg("cu_seqlens_k_new"), py::arg("seqused_q"), py::arg("seqused_k"), py::arg("max_seqlen_q"),
          py::arg("max_seqlen_k"), py::arg("page_table"), py::arg("kv_batch_idx"), py::arg("leftpad_k"),
          py::arg("rotary_cos"), py::arg("rotary_sin"), py::arg("seqlens_rotary"), py::arg("q_descale"),
          py::arg("k_descale"), py::arg("v_descale"), py::arg("softmax_scale"), py::arg("causal"),
          py::arg("window_size_left"), py::arg("window_size_right"), py::arg("attention_chunk"), py::arg("softcap"),
          py::arg("rotary_interleaved"), py::arg("scheduler_metadata"), py::arg("num_splits"), py::arg("pack_gqa"),
          py::arg("sm_margin"), py::arg("layout"), py::arg("attn_mask") = py::none(),
          py::arg("attn_mask_packed_keep") = py::none());
    m.def("bwd", &mha_bwd, "Backward pass", py::arg("dout"), py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"),
          py::arg("softmax_lse"), py::arg("dq"), py::arg("dk"), py::arg("dv"), py::arg("cu_seqlens_q"),
          py::arg("cu_seqlens_k"), py::arg("seqused_q"), py::arg("seqused_k"), py::arg("max_seqlen_q"),
          py::arg("max_seqlen_k"), py::arg("softmax_scale"), py::arg("is_causal"), py::arg("window_size_left"),
          py::arg("window_size_right"), py::arg("softcap"), py::arg("deterministic"), py::arg("sm_margin"),
          py::arg("layout"), py::arg("original_qk_gt_v") = false);
    m.def("get_scheduler_metadata", &get_scheduler_metadata, "Precompute scheduler metadata (tiling) on AICPU");
    m.def("fwd_combine", &mha_combine, "Combine split attention partial outputs", py::arg("out_partial"),
          py::arg("lse_partial"), py::arg("out") = py::none(), py::arg("out_dtype") = py::none(),
          py::arg("cu_seqlens") = py::none(), py::arg("seqused") = py::none(), py::arg("return_lse") = true);
}
