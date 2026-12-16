// Copyright (c) 2026, Minghua Shen.
#pragma once

#include <utility>
#include "../prepare.hpp"

namespace fa3_mask {

inline PreparedMask Prepare910(const at::Tensor& q, const std::optional<at::Tensor>& blocked,
                               const std::optional<at::Tensor>& packed, Call call)
{
    TORCH_CHECK(call.layout == 0,
                "attn_mask/attn_mask_packed_keep is only supported with the TND (varlen packed) "
                "layout; got layout code ", call.layout);
    TORCH_CHECK(call.varlenQ, "attn_mask/attn_mask_packed_keep requires cu_seqlens_q (TND) layout");
    // Varlen supplies its own cumulative KV offsets, even when it uses metadata.
    TORCH_CHECK(call.paged || call.varlenKv || !call.explicitMetadata,
                "custom mask does not support scheduler_metadata with a non-paged KV cache");
    TORCH_CHECK(!call.append,
                "attn_mask/attn_mask_packed_keep does not support append-KV (k_new/v_new) in this phase");
    TORCH_CHECK(!call.causal && call.left < 0 && call.right < 0,
                "attn_mask/attn_mask_packed_keep is the final effective mask and cannot be combined with causal "
                "or window_size");
    return PrepareRows(q, blocked, packed,
                       {32, "attn_mask must be an NPU tensor; no CPU tensors, NumPy arrays, host scalars "
                            "or mask_mod callbacks",
                        "attn_mask_packed_keep must be an NPU tensor; no CPU tensors or NumPy arrays"});
}

// Keep the native fwd signature, including its optional tail, on the original module.
inline std::vector<at::Tensor> Forward910(
    at::Tensor q, at::Tensor k, at::Tensor v, std::optional<at::Tensor> k_new_, std::optional<at::Tensor> v_new_,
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
    std::optional<bool> pack_gqa_, int64_t sm_margin, int64_t layout, std::optional<at::Tensor> attn_mask_,
    std::optional<at::Tensor> attn_mask_packed_keep_)
{
    if (!attn_mask_.has_value() && !attn_mask_packed_keep_.has_value()) {
        return ::mha_fwd(
            std::move(q), std::move(k), std::move(v), std::move(k_new_), std::move(v_new_), std::move(q_v_),
            std::move(out_), std::move(cu_seqlens_q_), std::move(cu_seqlens_k_), std::move(cu_seqlens_k_new_),
            std::move(seqused_q_), std::move(seqused_k_), max_seqlen_q_, max_seqlen_k_, std::move(page_table_),
            std::move(kv_batch_idx_), std::move(leftpad_k_), std::move(rotary_cos_), std::move(rotary_sin_),
            std::move(seqlens_rotary_), std::move(q_descale_), std::move(k_descale_), std::move(v_descale_),
            softmax_scale_, is_causal, window_size_left, window_size_right, attention_chunk, softcap,
            is_rotary_interleaved, std::move(scheduler_metadata_), num_splits, pack_gqa_, sm_margin, layout);
    }

    const c10::OptionalDeviceGuard device_guard(device_of(q));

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

    PreparedMask tree = Prepare910(q, attn_mask_, attn_mask_packed_keep_,
                                   {layout, is_varlen_q, paged_KV, is_varlen_kv, scheduler_metadata_.has_value(),
                                    appendKV, is_causal, window_size_left, window_size_right});

    if (out_.has_value()) {
        out = out_.value();
        TORCH_CHECK(out.dtype() == q_dtype, "output must have the same dtype as inputs");
        TORCH_CHECK(out.is_contiguous(), "Output tensor must be contiguous because FA3 uses packed output strides");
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

    at::Tensor workspace_tensor;
    at::Tensor mask_gpu_tensor;
    at::Tensor tiling_gpu_tensor;
    uint8_t* tilingDevice = nullptr;
    bool flashDecodeFlag = false;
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
        return {out, softmaxlse};
    }

    const bool isMlaDecodePerfShape =
        MlaDecodePerf::MatchesShape(seqlen_q, num_heads, num_heads_k, head_size_og, k.size(-1), head_size_v);
    TORCH_CHECK(!(isMlaDecodePerfShape && scheduler_metadata_.has_value()),
                "custom mask does not support scheduler_metadata for the MLA decode performance shape");

    if (scheduler_metadata_.has_value()) {
        auto schedMd = scheduler_metadata_.value();
        TORCH_CHECK(schedMd.dtype() == at::kByte, "scheduler_metadata must be a byte tensor");
        TORCH_CHECK(schedMd.is_contiguous(), "scheduler_metadata must be contiguous");
        TORCH_CHECK(schedMd.device().type() == at::kPrivateUse1, "scheduler_metadata must be an NPU tensor");
        // The 910 tree path uses the masked metadata layout without a triangular mask.
        int64_t kvSeqlenBound = 0;
        if (is_varlen_kv) {
            kvSeqlenBound = max_seqlen_k_.has_value() ? max_seqlen_k_.value() : 0;
        } else if (paged_KV) {
            kvSeqlenBound = static_cast<int64_t>(max_num_blocks_per_seq) * page_block_size;
        } else {
            kvSeqlenBound = is_bnsd ? k.size(2) : k.size(1);
        }
        tree.CheckWidth(k.dim() == 3 ? k.size(0) : kvSeqlenBound, seqlens_k, cu_seqlens_k);
        constexpr bool hasMask = true;
        TORCH_CHECK(static_cast<uint64_t>(schedMd.nbytes()) == fa_metadata::MetadataBytes(hasMask),
                    "scheduler_metadata buffer size must exactly match this call's "
                    "causal/window-derived layout");
        auto metaBase = static_cast<uint8_t*>(schedMd.data_ptr());
        tilingDevice = metaBase + fa_metadata::TilingOffset(hasMask);
        int64_t wsBase = static_cast<int64_t>(fa_metadata::WorkSpaceSize(blockDim));
        int64_t wsSplit = 0;
        if (paged_KV) {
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
    } else {
        at::Tensor tiling_cpu_tensor =
            at::empty({static_cast<int64_t>(sizeof(FAInferTilingData))}, at::device(c10::kCPU).dtype(at::kByte));
        FAInferTilingData* tiling_cpu_ptr = reinterpret_cast<FAInferTilingData*>(tiling_cpu_tensor.data_ptr<uint8_t>());
        std::memset(tiling_cpu_ptr, 0, sizeof(FAInferTilingData));
        tiling_cpu_ptr->set_mlaDecodePerf(0U);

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
        int32_t max_kv_seqlen = 0;
        for (int32_t i = 0; i < batch_size; i++) {
            max_kv_seqlen = std::max(max_kv_seqlen, seqlens_k_cpu[i]);
        }
        tiling_cpu_ptr->set_maxKvSeqlen(static_cast<uint32_t>(max_kv_seqlen));
        tiling_cpu_ptr->set_kvNewSeqlen(0U);
        tiling_cpu_ptr->set_kvCacheSeqlen(0U);
        const int64_t declared_k =
            max_seqlen_k_.value_or(paged_KV ? static_cast<int64_t>(max_num_blocks_per_seq) * page_block_size
                                            : (k.dim() == 4 ? k.size(1) : static_cast<int64_t>(max_kv_seqlen)));
        NormalizeAttentionWindow(is_causal, seqlen_q, declared_k, window_size_left, window_size_right, is_causal,
                                 is_local);
        tree.CheckHostWidth(max_kv_seqlen);
        constexpr uint32_t treeMaskType = 3U;
        tiling_cpu_ptr->set_maskType(treeMaskType);

        uint32_t totalTaskNum = 0;
        uint32_t groupSize = num_heads / num_heads_k;
        // Non-paged TND derives the fused shape from the live length of each batch.
        const bool fusedTask = !paged_KV;
        tiling_cpu_ptr->set_fusedTask(fusedTask ? 1U : 0U);
        for (int32_t batchIdx = 0; batchIdx < batch_size; batchIdx++) {
            uint64_t qSeqlen = seqlen_q;
            if (seqlens_q_cpu != nullptr) {
                qSeqlen = *(seqlens_q_cpu + batchIdx);
            }
            uint64_t kvSeqlen = *(seqlens_k_cpu + batchIdx);
            uint64_t curQNBlockTile = fa_split::GetQNBlockTile(qSeqlen, groupSize, false);
            uint64_t qNBlockNumPerGroup = (groupSize + curQNBlockTile - 1) / curQNBlockTile;
            uint64_t curQNBlockNum = qNBlockNumPerGroup * num_heads_k;
            uint64_t curQSBlockTile = fa_split::GetQSBlockTile(kvSeqlen);
            uint64_t curQSBlockNum = (qSeqlen + curQSBlockTile - 1) / curQSBlockTile;
            uint64_t curTaskNum = curQNBlockNum * curQSBlockNum;
            if (fusedTask) {
                curTaskNum =
                    fa_fused::MakeTaskShape(qSeqlen, num_heads, num_heads_k, batch_size, blockDim, false).totalTasks;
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
            int64_t kvSeqlenVal = seqlens_k_cpu[batchIdx];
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
        flashDecodeFlag = paged_KV && !is_local && (maxQSeqlenCalc * groupSize <= 128) && (maxQSeqlenCalc <= 16) &&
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
        splitCtx.kvNewSeqlen = 0;
        splitCtx.mlaDecodePerf = false;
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
        tiling_gpu_tensor = tiling_cpu_tensor.to(at::Device(at::kPrivateUse1));
        tilingDevice = static_cast<uint8_t*>(tiling_gpu_tensor.data_ptr());
    }

    at::Tensor seqlenk_gpu_tensor;
    at::Tensor seqlenq_gpu_tensor = cu_seqlens_q;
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
    // Device dispatch is isolated from the generated unmasked/causal/window dispatch.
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
    fwd_args.layout = FaiKenel::inputLayout::TND;
    fwd_args.kv_seqlen_allocated = kv_seqlen_allocated;
    fwd_args.sequsedQDevice = seqused_q_.has_value() ? static_cast<uint8_t*>(seqused_q_.value().data_ptr()) : nullptr;
    fwd_args.sequsedKVDevice = seqused_k_.has_value() ? static_cast<uint8_t*>(seqused_k_.value().data_ptr()) : nullptr;
    fwd_args.qvDevice = has_q_v ? static_cast<uint8_t*>(q_v_.value().data_ptr()) : nullptr;
    fwd_args.qDevice = qDevice;
    fwd_args.kDevice = kDevice;
    fwd_args.vDevice = vDevice;
    fwd_args.kNewDevice = nullptr;
    fwd_args.vNewDevice = nullptr;
    fwd_args.maskDevice = tree.args.mask;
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
    };
    tree.widthCheck.Bind(out, softmaxlse);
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
                      {"num_splits", fa_profile::When(paged_KV && is_varlen_q, num_splits)})},
        [fwd_args, tree, seqlenk_gpu_tensor] {
            launch_tree_fwd(fwd_args, tree.args);
            tree.widthCheck.Launch(fwd_args.aclStream);
        });
    return {out, softmaxlse};
}

inline void BindForward910(py::module_& m)
{
    m.def("fwd", &Forward910, "Forward pass, with KV-cache",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("k_new"),
          py::arg("v_new"), py::arg("qv"), py::arg("out"), py::arg("cu_seqlens_q"), py::arg("cu_seqlens_k"),
          py::arg("cu_seqlens_k_new"), py::arg("seqused_q"), py::arg("seqused_k"), py::arg("max_seqlen_q"),
          py::arg("max_seqlen_k"), py::arg("page_table"), py::arg("kv_batch_idx"), py::arg("leftpad_k"),
          py::arg("rotary_cos"), py::arg("rotary_sin"), py::arg("seqlens_rotary"), py::arg("q_descale"),
          py::arg("k_descale"), py::arg("v_descale"), py::arg("softmax_scale"), py::arg("causal"),
          py::arg("window_size_left"), py::arg("window_size_right"), py::arg("attention_chunk"), py::arg("softcap"),
          py::arg("rotary_interleaved"), py::arg("scheduler_metadata"), py::arg("num_splits"), py::arg("pack_gqa"),
          py::arg("sm_margin"), py::arg("layout"), py::arg("attn_mask") = py::none(),
          py::arg("attn_mask_packed_keep") = py::none());
}

} // namespace fa3_mask
