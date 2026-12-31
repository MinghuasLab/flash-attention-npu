/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0.
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 */

#include "../../profiling/fa_profiled_command.hpp"
#include "../attention_window.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

#include <torch/extension.h>

#include "acl/acl.h"
#include "device_triu_mask.h"
// Reuse Ascend950 v3 FAG kernels in place (same pattern as 910 v2 → v3).
#include "../flash_attn_npu_3/fag_bwd_dispatch.hpp"
#include "fag_bwd_sink.hpp"
#include "../flash_attn_npu_3/fag_dkv_cast_host.hpp"
#include "../flash_attn_npu_3/fag_tiling.cpp"
#include "../flash_attn_npu_3/fag_mla_tiling.hpp"
#include "../flash_attn_npu_3/fag_bwd_d512_partial_host.hpp"
// The fag_bwd:: backward launchers (explicit instantiations in the autogen
// ASC TUs of flash_attn_npu_3) are a pure-pointer boundary: mha_bwd.cpp is
// compiled as part of the host TU flash_api.cpp (torch >= 2.14 headers need
// C++20, which the bisheng ASC frontend cannot parse) and only marshals
// tensor data into the launch-args struct.
#include "../flash_attn_npu_3/fag_cross_plan.hpp"
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

// One immutable upload per Python thread. Never cache an input tensor or
// workspace. Replacing a slot cannot overwrite bytes still in use by the NPU.
struct FagTndUpload {
    std::optional<c10::Stream> stream;
    at::Tensor host;
    at::Tensor device;
    fag_cross::Plan plan;
    std::optional<c10::Stream> denseStream;
    at::Tensor denseHost;
    at::Tensor denseDevice;
    fag_cross::DensePlan densePlan;
    at::Tensor workspace;
};

std::vector<at::Tensor> mha_bwd(at::Tensor dout, at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor out,
                                at::Tensor softmax_lse, std::optional<at::Tensor> dq_, std::optional<at::Tensor> dk_,
                                std::optional<at::Tensor> dv_, std::optional<at::Tensor> cu_seqlens_q_,
                                std::optional<at::Tensor> cu_seqlens_k_, std::optional<at::Tensor> seqused_q_,
                                std::optional<at::Tensor> seqused_k_, std::optional<int64_t> max_seqlen_q_,
                                std::optional<int64_t> max_seqlen_k_, std::optional<double> softmax_scale_,
                                bool is_causal, int64_t window_size_left, int64_t window_size_right, double softcap,
                                bool deterministic, int64_t sm_margin, int64_t layout, FagTndUpload* upload = nullptr,
                                std::optional<at::Tensor> sink_ = std::nullopt,
                                std::optional<at::Tensor> dsink_ = std::nullopt)
{
    const c10::OptionalDeviceGuard device_guard(device_of(q));
    const auto current_stream = c10_npu::getCurrentNPUStream();
    const bool is_varlen = cu_seqlens_q_.has_value();
    if (upload && upload->plan.key && upload->device.defined() && is_varlen && !dq_ && !dk_ && !dv_ && !sink_ &&
        !dsink_ && cu_seqlens_q_ && cu_seqlens_k_ && !seqused_q_ && !seqused_k_ && !is_causal && !deterministic &&
        softcap == 0.0 && window_size_left == -1 && window_size_right == -1 &&
        upload->stream == current_stream.unwrap() && cu_seqlens_q_->device().is_cpu() &&
        cu_seqlens_k_->device().is_cpu() && max_seqlen_q_ && max_seqlen_k_) {
        const auto* cq = cu_seqlens_q_->const_data_ptr<int32_t>();
        const auto* ck = cu_seqlens_k_->const_data_ptr<int32_t>();
        const auto& ends = upload->plan.key->ends;
        if (cq[1] == ends[0] && ck[1] == ends[1] && cq[cu_seqlens_q_->numel() - 1] == ends[2] &&
            ck[cu_seqlens_k_->numel() - 1] == ends[3]) {
            if (auto hit = fag_cross::TryReplayTnd(upload->plan, upload->stream, upload->device, upload->workspace,
                                                   dout, q, k, v, out, softmax_lse, *max_seqlen_q_, *max_seqlen_k_,
                                                   softmax_scale_, *cu_seqlens_q_, *cu_seqlens_k_)) {
                return {std::get<0>(*hit), std::get<1>(*hit), std::get<2>(*hit)};
            }
        }
    }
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
                "Ascend950 v4 bwd: cu_seqlens_q and cu_seqlens_k must be provided together");
    // seqused caps used lengths only; offsets and sizing still follow cu.
    TORCH_CHECK(!seqused_q_.has_value() || is_varlen, "Ascend950 v4 bwd: seqused_q requires cu_seqlens_q");
    TORCH_CHECK(!seqused_k_.has_value() || is_varlen, "Ascend950 v4 bwd: seqused_k requires cu_seqlens_q");
    TORCH_CHECK(std::isfinite(softcap) && softcap >= 0.0 && softcap <= std::numeric_limits<float>::max(),
                "Ascend950 v4 bwd: softcap must be finite and non-negative");
    TORCH_CHECK(sm_margin == 0, "Ascend950 v4 bwd does not support sm_margin");
    TORCH_CHECK(q.dtype() == at::kHalf || q.dtype() == at::kBFloat16, "Ascend950 v4 bwd only supports FP16 and BF16");
    TORCH_CHECK(k.dtype() == q.dtype() && v.dtype() == q.dtype() && dout.dtype() == q.dtype() &&
                    out.dtype() == q.dtype(),
                "Ascend950 v4 bwd: q/k/v/out/dout must have the same dtype");
    TORCH_CHECK(q.dim() == (is_varlen ? 3 : 4), "Ascend950 v4 bwd: q must use TND or BSND layout");
    TORCH_CHECK(k.dim() == q.dim() && v.dim() == q.dim() && dout.dim() == q.dim() && out.dim() == q.dim(),
                "Ascend950 v4 bwd: q/k/v/out/dout must use the same layout rank");
    TORCH_CHECK(!is_varlen || (max_seqlen_q_.has_value() && max_seqlen_k_.has_value()),
                "Ascend950 v4 bwd: max sequence lengths are required for TND");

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
                "Ascend950 v4 bwd: deterministic backward for Q/K=192 and V=128 requires TND");

    TORCH_CHECK(batch_size > 0, "Ascend950 v4 bwd: batch size must be positive");
    if (seqused_q_.has_value()) {
        const at::Tensor& used_q = seqused_q_.value();
        TORCH_CHECK(used_q.dtype() == at::kInt, "Ascend950 v4 bwd: seqused_q must have dtype int32");
        TORCH_CHECK(used_q.dim() == 1 && used_q.size(0) == batch_size,
                    "Ascend950 v4 bwd: seqused_q must be 1D of length B");
        TORCH_CHECK(used_q.is_contiguous(), "Ascend950 v4 bwd: seqused_q must be contiguous");
        TORCH_CHECK(used_q.device() == q.device(), "Ascend950 v4 bwd: seqused_q must be on the query NPU device");
    }
    if (seqused_k_.has_value()) {
        const at::Tensor& used_k = seqused_k_.value();
        TORCH_CHECK(used_k.dtype() == at::kInt, "Ascend950 v4 bwd: seqused_k must have dtype int32");
        TORCH_CHECK(used_k.dim() == 1 && used_k.size(0) == batch_size,
                    "Ascend950 v4 bwd: seqused_k must be 1D of length B");
        TORCH_CHECK(used_k.is_contiguous(), "Ascend950 v4 bwd: seqused_k must be contiguous");
        TORCH_CHECK(used_k.device() == q.device(), "Ascend950 v4 bwd: seqused_k must be on the query NPU device");
    }
    TORCH_CHECK(!deterministic || (!seqused_q_.has_value() && !seqused_k_.has_value()),
                "Ascend950 v4 bwd: seqused_q/seqused_k with deterministic is not supported yet");
    TORCH_CHECK(q_seqlen > 0 && kv_seqlen > 0, "Ascend950 v4 bwd: sequence lengths must be positive");
    TORCH_CHECK(num_heads > 0 && num_heads_kv > 0 && num_heads % num_heads_kv == 0,
                "Ascend950 v4 bwd: KV heads must divide query heads");
    TORCH_CHECK(qk_head_dim == k_head_dim, "mha_bwd: query and key must have the same head dimension");
    TORCH_CHECK(qk_head_dim > 0 && qk_head_dim <= 512, "Ascend950 v4 bwd: q/k head dimension must be in (0, 512]");
    TORCH_CHECK(v_head_dim > 0 && v_head_dim <= 512, "Ascend950 v4 bwd: v head dimension must be in (0, 512]");
    TORCH_CHECK(!deterministic || (qk_head_dim <= 256 && v_head_dim <= 256),
                "Ascend950 v4 bwd: deterministic with head dimension > 256 is not supported yet");
    TORCH_CHECK(dout.size(-1) == v_head_dim && out.size(-1) == v_head_dim,
                "Ascend950 v4 bwd: dout/out head dimension must match v");
    TORCH_CHECK(!dsink_.has_value() || sink_.has_value(), "mha_bwd: dsink requires sink");
    if (sink_.has_value()) {
        const auto validSink = [&](const at::Tensor& tensor) {
            return tensor.dim() == 1 && tensor.size(0) == num_heads && tensor.device() == q.device() &&
                   (tensor.scalar_type() == at::kFloat || tensor.scalar_type() == at::kBFloat16 ||
                    tensor.scalar_type() == at::kHalf);
        };
        TORCH_CHECK(
            validSink(*sink_),
            "mha_bwd: sink must be a 1D float32/bfloat16/float16 tensor of length num_heads on the query device");
        TORCH_CHECK(!dsink_.has_value() || (validSink(*dsink_) && dsink_->is_contiguous() &&
                                            dsink_->scalar_type() == sink_->scalar_type()),
                    "mha_bwd: dsink must be contiguous, match sink dtype/shape, and lie on the query device");
    }

    at::Tensor dq = dq_.has_value() ? dq_.value() : at::empty(q.sizes(), q.options());
    at::Tensor dk = dk_.has_value() ? dk_.value() : at::empty(k.sizes(), k.options());
    at::Tensor dv = dv_.has_value() ? dv_.value() : at::empty(v.sizes(), v.options());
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
    FAGTiling950::CheckBackwardGradientOutputs(
        q, k, v, dq, dk, dv,
        {&q, &k, &v, &dout, &out, &softmax_lse, is_varlen ? &*cu_seqlens_q_ : nullptr,
         is_varlen ? &*cu_seqlens_k_ : nullptr, seqused_q_ ? &*seqused_q_ : nullptr,
         seqused_k_ ? &*seqused_k_ : nullptr});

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
    // Deterministic accumulation strategy.  BN2S2 applies the arch35
    // column-private schedule when the shape is covered; the tiler rejects
    // any deterministic shape it cannot map, so there is no silent
    // non-deterministic fallback.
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
    fag_info.totalKv = is_varlen ? static_cast<uint64_t>(k_sizes[0]) : static_cast<uint64_t>(batch_size * kv_seqlen);
    fag_info.aicNum = aic_num;
    fag_info.aivNum = aiv_num;

    uint64_t ub_size = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    fag_info.ubSize = ub_size;

    // Snapshot TND lengths together for host validation and deterministic tiling.
    std::vector<int64_t> actual_seq_q;
    std::vector<int64_t> actual_seq_kv;
    int64_t kv_packed_end = 0;
    at::Tensor lengths_cpu;
    bool hostPrefix = false;
    std::optional<fag_cross::Key> cross_key;
    bool reusable = false;
    int32_t prefixSnapshot[2][3]; // Q and KV, each with the leading zero and at most two ends.
    constexpr int64_t prefixStride = FAGTiling950::TND_PREFIX_STRIDE;
    const int32_t* used_q = nullptr;
    const int32_t* used_kv = nullptr;
    if (is_varlen) {
        const at::Tensor& cu_q_tensor = cu_seqlens_q_.value();
        const at::Tensor& cu_k_tensor = cu_seqlens_k_.value();
        TORCH_CHECK(cu_q_tensor.dim() == 1 && cu_k_tensor.dim() == 1 && cu_q_tensor.size(0) == batch_size + 1 &&
                        cu_k_tensor.size(0) == batch_size + 1,
                    "Ascend950 v4 bwd: cu_seqlens must be 1D tensors of length B + 1");
        TORCH_CHECK(cu_q_tensor.dtype() == at::kInt && cu_k_tensor.dtype() == at::kInt,
                    "Ascend950 v4 bwd: cu_seqlens must have dtype int32");
        hostPrefix = cu_q_tensor.device().is_cpu() && cu_k_tensor.device().is_cpu();
        TORCH_CHECK(!hostPrefix || (batch_size <= 2 && !is_causal && !deterministic && !seqused_q_ && !seqused_k_ &&
                                    softcap == 0 && window_size_left == -1 && window_size_right == -1 &&
                                    q_seqlen >= 1024 && q_seqlen >= 2 * kv_seqlen && qk_head_dim == v_head_dim &&
                                    fag_cross::FitsCoreBudget(batch_size, num_heads_kv, k_sizes[0], true)),
                    "Ascend950 v4 bwd: unsupported CPU prefix shape or options");
        TORCH_CHECK(hostPrefix || (cu_q_tensor.device() == q.device() && cu_k_tensor.device() == q.device()),
                    "Ascend950 v4 bwd: cu_seqlens must be on the query NPU device");
        const int32_t* q_lengths;
        const int32_t* kv_lengths;
        if (hostPrefix) {
            // Snapshot once for both validation and upload without another pinned allocation.
            const size_t lengthBytes = (batch_size + 1) * sizeof(int32_t);
            std::memcpy(prefixSnapshot[0], cu_q_tensor.contiguous().const_data_ptr<int32_t>(), lengthBytes);
            std::memcpy(prefixSnapshot[1], cu_k_tensor.contiguous().const_data_ptr<int32_t>(), lengthBytes);
            q_lengths = prefixSnapshot[0];
            kv_lengths = prefixSnapshot[1];
        } else {
            const bool shared_prefix = cu_q_tensor.is_same(cu_k_tensor);
            const int64_t num_lengths = 1 + !shared_prefix + seqused_q_.has_value() + seqused_k_.has_value();
            lengths_cpu =
                at::empty({num_lengths, batch_size + 1}, at::device(at::kCPU).dtype(at::kInt).pinned_memory(true));
            int64_t next_row = 0;
            auto copy_lengths = [&](const at::Tensor& input) {
                auto row = lengths_cpu.select(0, next_row++).narrow(0, 0, input.numel());
                row.copy_(input, /*non_blocking=*/true);
                return row.data_ptr<int32_t>();
            };
            q_lengths = copy_lengths(cu_q_tensor);
            kv_lengths = shared_prefix ? q_lengths : copy_lengths(cu_k_tensor);
            used_q = seqused_q_.has_value() ? copy_lengths(seqused_q_.value()) : nullptr;
            used_kv = seqused_k_.has_value() ? copy_lengths(seqused_k_.value()) : nullptr;
            current_stream.synchronize();
        }
        kv_packed_end = kv_lengths[batch_size];
        TORCH_CHECK(q_lengths[0] == 0 && kv_lengths[0] == 0, "Ascend950 v4 bwd: cu_seqlens must start at zero");
        actual_seq_q.resize(batch_size);
        actual_seq_kv.resize(batch_size);
        bool tndAllNonEmpty = batch_size > 0;
        for (int64_t batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
            TORCH_CHECK(q_lengths[batch_idx + 1] >= q_lengths[batch_idx] &&
                            kv_lengths[batch_idx + 1] >= kv_lengths[batch_idx],
                        "Ascend950 v4 bwd: cu_seqlens must be nondecreasing");
            TORCH_CHECK(q_lengths[batch_idx + 1] - q_lengths[batch_idx] <= q_seqlen &&
                            kv_lengths[batch_idx + 1] - kv_lengths[batch_idx] <= kv_seqlen,
                        "Ascend950 v4 bwd: an actual sequence length exceeds max_seqlen");
            actual_seq_q[batch_idx] = q_lengths[batch_idx + 1] - q_lengths[batch_idx];
            actual_seq_kv[batch_idx] = kv_lengths[batch_idx + 1] - kv_lengths[batch_idx];
            if (actual_seq_q[batch_idx] <= 0 || actual_seq_kv[batch_idx] <= 0) {
                tndAllNonEmpty = false;
            }
        }
        TORCH_CHECK(q_lengths[batch_size] == static_cast<int64_t>(fag_info.totalQ) &&
                        kv_lengths[batch_size] == static_cast<int64_t>(fag_info.totalKv),
                    "Ascend950 v4 bwd: final cu_seqlens values must match packed tensor lengths");
        if (upload && hostPrefix) {
            reusable = fag_cross::CaptureIdle(current_stream.stream(false));
            if (reusable && !dq_ && !dk_ && !dv_) {
                cross_key = fag_cross::MakeKey(fag_info, q_lengths, kv_lengths, q, k, v, out, dout, softmax_lse);
                if (cross_key && upload->plan.key == cross_key && upload->stream == current_stream.unwrap()) {
                    upload->plan.Launch(current_stream.stream(false), upload->device, dout, q, k, v, out, softmax_lse,
                                        dq, dk, dv, upload->workspace);
                    c10_npu::NPUCachingAllocator::recordStream(upload->workspace.storage().data_ptr(), current_stream);
                    return {dq, dk, dv};
                }
            }
        }
        for (int64_t batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
            if (used_q != nullptr) {
                TORCH_CHECK(used_q[batch_idx] >= 0 && used_q[batch_idx] <= actual_seq_q[batch_idx],
                            "Ascend950 v4 bwd: seqused_q must lie within the allocated sequence length");
            }
            if (used_kv != nullptr) {
                TORCH_CHECK(used_kv[batch_idx] >= 0 && used_kv[batch_idx] <= actual_seq_kv[batch_idx],
                            "Ascend950 v4 bwd: seqused_k must lie within the allocated sequence length");
            }
        }
        // Trim trailing empty batches while keeping the physical token totals.
        for (int64_t i = batch_size - 1; i >= 1; --i) {
            const bool q_empty = (used_q != nullptr ? used_q[i] : actual_seq_q[i]) == 0;
            const bool kv_empty = (used_kv != nullptr ? used_kv[i] : actual_seq_kv[i]) == 0;
            if (!q_empty || !kv_empty) {
                break;
            }
            --fag_info.batch;
        }
        if (deterministic && tndAllNonEmpty) {
            fag_info.actualSeqQ = actual_seq_q.data();
            fag_info.actualSeqKv = actual_seq_kv.data();
            fag_info.detSchedule = static_cast<uint32_t>(FAGTiling950::DetSchedule::BN2S2);
        } else if (!deterministic && tndAllNonEmpty && !fag_info.hasUsedLengths && batch_size <= 2 &&
                   q_seqlen >= 1024 && q_seqlen >= 2 * kv_seqlen && !has_attn_mask && !has_softcap &&
                   qk_head_dim == v_head_dim && (qk_head_dim == 128 || qk_head_dim == 256 || qk_head_dim == 512)) {
            // Count actual KV tiles when distributing Q stripes. Only pass
            // KV lengths: Q lengths also opt into unrelated column schedules.
            fag_info.actualSeqKv = actual_seq_kv.data();
        }
    }

    const bool denseUpload = upload && !is_varlen && !is_bnsd && !is_mla && !deterministic && !has_attn_mask &&
                             !has_softcap && !dq_ && !dk_ && !dv_;
    if (denseUpload) {
        aclmdlRICaptureStatus capture{};
        aclmdlRI model{};
        reusable = aclmdlRICaptureGetInfo(current_stream.stream(false), &capture, &model) == ACL_SUCCESS &&
                   capture == ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    }

    // Deterministic shapes must map to the BN2S2 schedule; reject here so the
    // error is precise and the legacy VecDTM layout is never reached.
    TORCH_CHECK(!deterministic || fag_info.detSchedule == static_cast<uint32_t>(FAGTiling950::DetSchedule::BN2S2),
                "Ascend950 v4 bwd: deterministic backward requires the BN2S2 "
                "schedule for this shape");

    FAGTiling950::MlaTilingData mla_tiling_data{};
    auto& fag_tiling_data = mla_tiling_data.common;
    const bool can_write_dkv_direct =
        !is_mla && is_varlen &&
        FAGTiling950::CanWriteDkvDirect(fag_info, actual_seq_q, kv_packed_end, k, v, dk, dv,
                                        {&q, &out, &dout, &softmax_lse, &dq, &*cu_seqlens_q_, &*cu_seqlens_k_});
    const int64_t tiling_status = FAGTiling950::GetBackwardTiling(fag_info, fag_tiling_data, can_write_dkv_direct,
                                                                  q.scalar_type() == at::kBFloat16);
    TORCH_CHECK(tiling_status == 0, "Ascend950 v4 bwd: arch35 GetFAGTilingParam failed");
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
            platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreMemSize(platform_ascendc::CoreMemType::L2,
                                                                                    l2Bytes);
        }
        mla_tiling_data.plan = FAGTiling950::BuildMlaPlan(fag_info, sequences, fag_tiling_data, l2Bytes);
    }
    // Entire BAND-masked KV columns never reach the private-column cast.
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
    for (const auto& tensor : {q, k, v, out, dout}) {
        TORCH_CHECK(tensor.stride(is_varlen ? 0 : 1) >= tensor.size(-1), "mha_bwd: token rows must not overlap");
    }
    auto tensor_strides = [is_varlen](const at::Tensor& tensor) {
        return FagTensorStrides{is_varlen ? 0 : tensor.stride(0), tensor.stride(is_varlen ? 0 : 1),
                                tensor.stride(is_varlen ? 1 : 2)};
    };
    FAGTiling950::ConfigureDetStores(fag_tiling_data, fag_info, has_softcap, q, k, v, out, dout, softmax_lse, dq, dk,
                                     dv, is_varlen ? &*cu_seqlens_q_ : nullptr, is_varlen ? &*cu_seqlens_k_ : nullptr);
    fag_tiling_data.inputStrides = {tensor_strides(q),    tensor_strides(k),   tensor_strides(v),
                                    tensor_strides(dout), tensor_strides(out), 1};
    FAGTiling950::PlanDenseBackward(fag_tiling_data, fag_info, is_varlen ? actual_seq_q.data() : nullptr,
                                    is_varlen ? actual_seq_kv.data() : nullptr);
    // The old in-loop VecDTM deterministic fallback was replaced by the cube
    // BN2S2 schedule.  Any deterministic shape the tiler cannot map to BN2S2
    // must fail loudly instead of silently running a non-deterministic loop.
    if (deterministic) {
        TORCH_CHECK(FAGTiling950::HeadOwned(fag_tiling_data) ||
                        fag_tiling_data.detSchedule == static_cast<uint32_t>(FAGTiling950::DetSchedule::BN2S2),
                    "Ascend950 v4 bwd: deterministic backward requires the BN2S2 "
                    "schedule for this shape");
    }
    const void* data = is_mla ? static_cast<const void*>(&mla_tiling_data) : static_cast<const void*>(&fag_tiling_data);
    const int64_t bytes = is_mla ? sizeof(mla_tiling_data) : sizeof(fag_tiling_data);
    // Upload exactly the validated snapshot with the tiling. The device prefix
    // excludes the leading zero and each row starts on a 32-byte boundary.
    const int64_t prefixOffset = (bytes + prefixStride - 1) / prefixStride * prefixStride;
    const int64_t uploadBytes = hostPrefix ? prefixOffset + 2 * prefixStride : bytes;
    at::Tensor tiling_device;
    const size_t prefixBytes = batch_size * sizeof(int32_t);
    if (reusable && upload->stream && *upload->stream == current_stream.unwrap() &&
        upload->host.nbytes() == static_cast<size_t>(uploadBytes)) {
        const auto* prev = upload->host.const_data_ptr<uint8_t>();
        if (std::memcmp(prev, data, bytes) == 0 &&
            (!hostPrefix ||
             (std::memcmp(prev + prefixOffset, prefixSnapshot[0] + 1, prefixBytes) == 0 &&
              std::memcmp(prev + prefixOffset + prefixStride, prefixSnapshot[1] + 1, prefixBytes) == 0))) {
            tiling_device = upload->device;
        }
    }
    if (!tiling_device.defined()) {
        auto host = at::empty({uploadBytes}, at::device(at::kCPU).dtype(at::kByte).pinned_memory(true));
        auto* buffer = host.data_ptr<uint8_t>();
        std::memcpy(buffer, data, bytes);
        if (hostPrefix) {
            std::memset(buffer + bytes, 0, uploadBytes - bytes);
            std::memcpy(buffer + prefixOffset, prefixSnapshot[0] + 1, prefixBytes);
            std::memcpy(buffer + prefixOffset + prefixStride, prefixSnapshot[1] + 1, prefixBytes);
        }
        tiling_device = host.to(q.device(), at::kByte, /*non_blocking=*/true);
        if (reusable) {
            c10_npu::NPUCachingAllocator::recordStream(tiling_device.storage().data_ptr(), current_stream);
            upload->stream = current_stream.unwrap();
            upload->host = host;
            upload->device = tiling_device;
            upload->plan = fag_cross::Plan::ForUpload(cross_key, fag_tiling_data);
        }
    }

    // ============================================================
    // FAG workspace (device)
    // ============================================================
    const uint64_t workspace_size = static_cast<uint64_t>(fag_tiling_data.workspaceSize);
    TORCH_CHECK(workspace_size > 0 && workspace_size <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "Ascend950 v4 bwd: invalid workspace size from tiling");
    TORCH_CHECK(workspace_size % sizeof(float) == 0 && fag_tiling_data.deltaOffset % sizeof(float) == 0,
                "Ascend950 v4 bwd: FP32 workspace offsets must be aligned");
    if (deterministic && !FAGTiling950::HeadOwned(fag_tiling_data)) {
        if (fag_tiling_data.detPrivDkv != 0) {
            TORCH_CHECK(fag_tiling_data.dqOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                            fag_tiling_data.dkPrivOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                            fag_tiling_data.dvPrivOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                            fag_tiling_data.dvPrivOffset < workspace_size,
                        "Ascend950 v4 bwd: deterministic BN2S2 private workspace "
                        "offsets must be 512B-aligned and inside the workspace");
        } else {
            TORCH_CHECK(fag_tiling_data.dqOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                            fag_tiling_data.dkOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                            fag_tiling_data.dvOffset % FAGTiling950::GM_ALIGNMENT == 0 &&
                            fag_tiling_data.deltaOffset < workspace_size,
                        "Ascend950 v4 bwd: deterministic BN2S2 shared workspace "
                        "offsets must be 512B-aligned and inside the workspace");
        }
    }
    at::Tensor workspace = at::empty({static_cast<int64_t>(workspace_size / sizeof(float))},
                                     at::device(at::kPrivateUse1).dtype(at::kFloat));

    auto ptr = [](const at::Tensor& tensor) { return static_cast<uint8_t*>(tensor.data_ptr()); };
    // Arch35 FAG device ABI: cumulative lengths have B entries and do not
    // include the leading zero.
    at::Tensor cu_q_device;
    at::Tensor cu_k_device;
    uint8_t* cu_q = nullptr;
    uint8_t* cu_k = nullptr;
    if (hostPrefix) {
        cu_q = ptr(tiling_device) + prefixOffset;
        cu_k = cu_q + prefixStride;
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

    at::Tensor mask_npu_tensor;
    uint8_t* mask = nullptr;
    if (has_attn_mask) {
        mask_npu_tensor = MakeDeviceTriuMask<256>();
        c10_npu::NPUCachingAllocator::recordStream(mask_npu_tensor.storage().data_ptr(), current_stream);
        mask = ptr(mask_npu_tensor);
    }

    // Queue the packed TND kernel behind earlier PyTorch work. Direct ACL
    // copies and the generic launch still require flushing that queue first.
    const bool queued = reusable;
    const auto stream = current_stream.stream(!queued);

    // The deterministic BN2S2 tiling trims idle cores for small shapes
    // (fag_tiling.cpp): every launched core pays the deterministic prologue
    // and the per-round grid barrier, so launch exactly what the tiling asks
    // for.  Non-deterministic paths keep usedCoreNum == aic_num.
    const uint32_t launch_cores = (fag_tiling_data.usedCoreNum > 0 && fag_tiling_data.usedCoreNum <= aic_num)
                                      ? fag_tiling_data.usedCoreNum
                                      : aic_num;

    // shortQ/shortBiDir: SINGLE_VEC=true → NO_SPLIT Fixpipe + AIV0-only handshake.
    // All other shapes (neither flag) stay on SPLIT_M dual-AIV.
    // Must match flash_attn_npu_3/mha_bwd.cpp: tiling sets shortQ but the
    // kernel only uses the matching CV sync protocol when SINGLE_VEC=true.
    const bool launch_single_vec = (fag_tiling_data.shortQ != 0) || (fag_tiling_data.shortBiDir != 0);

    auto launch_args = fag_d512::MakeD512PartialArgs(stream, launch_cores, dout, q, k, v, out, mask, softmax_lse, cu_q,
                                                     cu_k, seq_used_q, seq_used_k, dq, dk, dv, workspace, tiling_device,
                                                     q.dtype() == at::kBFloat16, static_cast<uint32_t>(fag_info.layout),
                                                     has_attn_mask, has_softcap);
    if (is_mla) {
        launch_args.mlaEnableDenseOpt = mla_tiling_data.plan.enableDenseOpt != 0;
        launch_args.mlaEnableTilePost = mla_tiling_data.plan.enableTilePost != 0;
    }
    if (!deterministic) {
        launch_args.denseHalfDim = FAGTiling950::DenseHalfDim(fag_tiling_data);
    }
    if (deterministic) {
        FAGTiling950::ConfigureDetColumns(launch_args, fag_tiling_data, launch_single_vec, q);
    }
    // General / MLA dispatch through the dtype-agnostic ASC entry in
    // fag_bwd_dispatch_entry.cpp (the autogen ASC TUs provide the per-dtype
    // instantiations it references); d512 keeps its own boundary. Host TUs
    // never name the ASC dtype types (unavailable to the host frontend for
    // torch >= 2.14 builds).
    const bool is_bf16 = q.dtype() == at::kBFloat16;
    const bool d512_partial = fag_tiling_data.d512Partial != 0;
    fa_profile::TensorInfo profile{
        FA_DFX_IN(dout, q, k, v, out, mask_npu_tensor, softmax_lse, cu_q_device, cu_k_device, seqused_q_, seqused_k_),
        FA_DFX_OUT(dq, dk, dv)};
    // The submission may outlive this frame. Capture launch arguments by
    // value, including ownership of the private metadata and scratch storage.
    auto launch = [=] {
        if (d512_partial) {
            TORCH_CHECK(!deterministic, "Ascend950 v4 bwd: d512Partial requires non-deterministic path");
            launch_fag_d512_partial(launch_args);
        } else {
            // The v4 backward never selects the planned schedule (its autogen TUs
            // do not instantiate LaunchPlanned), hence columnPlanKind = 0.
            fag_bwd::launch_fag_backward_950(launch_args, 0U, is_mla, deterministic, launch_single_vec, is_bf16);
        }
    };
    if (queued) {
        fa_profile::RunAiCore(denseUpload ? "ascendc_fag_bsnd" : "ascendc_fag_tnd", stream, launch_cores,
                              std::move(profile), [launch, workspace, tiling_device] { launch(); });
    } else {
        fa_profile::LaunchAiCore(stream, launch_cores, profile, launch);
    }

    if (dsink_.has_value()) {
        at::Tensor lse_contig = softmax_lse.contiguous();
        if (is_varlen) {
            TORCH_CHECK(lse_contig.dim() == 2 && lse_contig.size(0) == num_heads && lse_contig.size(1) == q.size(0) &&
                            lse_contig.scalar_type() == at::kFloat && lse_contig.device() == q.device(),
                        "mha_bwd: TND LSE must be float32 [Hq, total_q] on q device");
        } else {
            TORCH_CHECK(lse_contig.dim() == 3 && lse_contig.size(0) == batch_size && lse_contig.size(1) == num_heads &&
                            lse_contig.size(2) == q_seqlen && lse_contig.scalar_type() == at::kFloat &&
                            lse_contig.device() == q.device(),
                        "mha_bwd: LSE must be float32 [B, Hq, Sq] on q device");
        }
        at::Tensor sink_f32 =
            sink_->scalar_type() == at::kFloat ? sink_->contiguous() : sink_->to(at::kFloat).contiguous();
        at::Tensor dsink_f32 =
            dsink_->scalar_type() == at::kFloat ? *dsink_ : at::empty({num_heads}, q.options().dtype(at::kFloat));
        at::Tensor sink_partial = at::empty({num_heads, static_cast<int64_t>(aiv_num)}, q.options().dtype(at::kFloat));
        const auto sink_stream = current_stream.stream(true);
        fag_bwd::FagSinkLaunchArgs sink_args{};
        sink_args.stream = sink_stream;
        sink_args.blockDim = aic_num;
        sink_args.aivNum = aiv_num;
        sink_args.dout = ptr(dout);
        sink_args.out = ptr(out);
        sink_args.softmaxLse = ptr(lse_contig);
        sink_args.sink = ptr(sink_f32);
        sink_args.dsink = ptr(dsink_f32);
        sink_args.partial = ptr(sink_partial);
        sink_args.cuSeqlensQ = is_varlen ? ptr(cu_q_device) : nullptr;
        sink_args.sequsedQ = seq_used_q;
        sink_args.batch = static_cast<uint64_t>(batch_size);
        sink_args.qSeqlen = static_cast<uint64_t>(q_seqlen);
        sink_args.totalQ = static_cast<uint64_t>(is_varlen ? q.size(0) : batch_size * q_seqlen);
        sink_args.qHeadNum = static_cast<uint64_t>(num_heads);
        sink_args.vHeadDim = static_cast<uint64_t>(v_head_dim);
        sink_args.doutBatchStride = is_varlen ? 0U : static_cast<uint64_t>(dout.stride(0));
        sink_args.doutSeqStride = static_cast<uint64_t>(dout.stride(is_varlen ? 0 : 1));
        sink_args.doutHeadStride = static_cast<uint64_t>(dout.stride(is_varlen ? 1 : 2));
        sink_args.outBatchStride = is_varlen ? 0U : static_cast<uint64_t>(out.stride(0));
        sink_args.outSeqStride = static_cast<uint64_t>(out.stride(is_varlen ? 0 : 1));
        sink_args.outHeadStride = static_cast<uint64_t>(out.stride(is_varlen ? 1 : 2));
        sink_args.isTnd = is_varlen ? 1U : 0U;
        sink_args.isBf16 = is_bf16 ? 1U : 0U;
        fa_profile::LaunchAiCore(
            sink_stream, aic_num,
            {FA_DFX_IN(dout, out, lse_contig, sink_f32, cu_q_device, seqused_q_), FA_DFX_OUT(dsink_f32)},
            [&] { fag_bwd::launch_fag_sink_grad_950(sink_args); });
        c10_npu::NPUCachingAllocator::recordStream(lse_contig.storage().data_ptr(), current_stream);
        c10_npu::NPUCachingAllocator::recordStream(sink_f32.storage().data_ptr(), current_stream);
        c10_npu::NPUCachingAllocator::recordStream(dsink_f32.storage().data_ptr(), current_stream);
        c10_npu::NPUCachingAllocator::recordStream(sink_partial.storage().data_ptr(), current_stream);
        if (dsink_->scalar_type() != at::kFloat) {
            dsink_->copy_(dsink_f32);
        }
    }

    if (upload) {
        // Native allocating/dense/cross bindings consume only these three gradients.
        return {dq, dk, dv};
    }
    at::Tensor softmax_d = is_varlen ? at::empty({num_heads, q.size(0)}, q.options().dtype(at::kFloat))
                                     : at::empty({batch_size, num_heads, q_seqlen}, q.options().dtype(at::kFloat));

    return {dq, dk, dv, softmax_d};
}

// Fresh dense gradients for the eager autograd path. Unsupported operands fall back.
std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>>
mha_bwd_dense(const at::Tensor& dout, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
              const at::Tensor& out, const at::Tensor& lse, std::optional<double> scale, FagTndUpload& upload)
{
    if (!fag_cross::DenseOperandsOk(dout, q, k, v, out, lse)) {
        return std::nullopt;
    }
    if (auto hit = fag_cross::TryReplayDense(upload.densePlan, upload.denseStream, upload.denseDevice, upload.workspace,
                                             dout, q, k, v, out, lse, scale)) {
        return hit;
    }
    const auto dense_key = fag_cross::MakeDenseKey(q, k, v, out, dout, lse, scale);
    auto g = mha_bwd(dout, q, k, v, out, lse, {}, {}, {}, {}, {}, {}, {}, {}, {}, scale, false, -1, -1, 0., false, 0, 1,
                     &upload);
    if (dense_key && upload.stream == c10_npu::getCurrentNPUStream().unwrap()) {
        fag_cross::PublishDensePlan(upload, dense_key, upload.host, upload.device);
    }
    return std::tuple{std::move(g[0]), std::move(g[1]), std::move(g[2])};
}

// Fresh gradients for the eager full-option path. Unsupported operands fall back.
std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>>
mha_bwd_allocating(const at::Tensor& dout, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                   const at::Tensor& out, const at::Tensor& lse, const std::optional<at::Tensor>& cu_q,
                   const std::optional<at::Tensor>& cu_k, const std::optional<at::Tensor>& seqused_q,
                   const std::optional<at::Tensor>& seqused_k, std::optional<int64_t> max_q,
                   std::optional<int64_t> max_k, std::optional<double> scale, bool causal, int64_t window_left,
                   int64_t window_right, double softcap, bool deterministic, int64_t layout, FagTndUpload* upload)
{
    const bool varlen = cu_q.has_value();
    const int64_t rank = varlen ? 3 : 4;
    if (q.device().type() != at::kPrivateUse1 || q.dim() != rank || k.dim() != rank || v.dim() != rank ||
        dout.dim() != rank || out.dim() != rank || q.stride(-1) != 1 || k.stride(-1) != 1 || v.stride(-1) != 1 ||
        out.stride(-1) != 1 || dout.stride(-1) != 1 || !lse.is_contiguous() || (varlen && !cu_k.has_value()) ||
        (varlen && (!max_q.has_value() || !max_k.has_value()))) {
        return std::nullopt;
    }
    auto g = mha_bwd(dout, q, k, v, out, lse, {}, {}, {}, cu_q, cu_k, seqused_q, seqused_k, max_q, max_k, scale, causal,
                     window_left, window_right, softcap, deterministic, 0, layout, upload);
    return std::tuple{std::move(g[0]), std::move(g[1]), std::move(g[2])};
}
