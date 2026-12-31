// Copyright (c) 2026, Minghua Shen.

#include "../../profiling/fa_profiled_command.hpp"
#include "../../profiling/fa_dispatch_profile.hpp"
#include <torch/extension.h>
#include "../attention_window.h"

#include <algorithm>
#include <cstring>
#include <limits>

#include "tilingdata.h"
#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"
// kernel_operator.h (AscendC) defines GM_ADDR, which kernel_common.hpp uses;
// catlass/catlass.hpp defines the Catlass namespace / CATLASS_DEVICE. Both were
// formerly pulled in transitively by mha_fwd_kvcache.cpp / mha_varlen_bwd.cpp,
// which are now compiled as separate dispatch TUs, so include them explicitly
// here, in this order.
// Host build: kernel_operator.h is ASC-frontend-only; this extension's host_compat.hpp
// (force-included) provides GM_ADDR and friends instead.
#if defined(__CCE__)
#include "kernel_operator.h"
#endif
#include "catlass/catlass.hpp"
#include "kernel_common.hpp"
// common_header.h defines TILING_PARA_NUM and the varlen-bwd tiling constants
// used below; formerly pulled in transitively by mha_varlen_bwd.cpp.
#include "fag_common/common_header.h"
#include "fag_tiling.cpp"
#include "fag_general_host.hpp"
#include "drop_mask_compact_host.hpp"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/aten/NPUGeneratorImpl.h"
#include "third_party/op-plugin/op_plugin/include/ops.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "runtime/rt_ffts.h"
#include "fa_metadata_args.h"
#include "device_triu_mask.h"
#include "fa_split.h"
#include "fwd_dispatch.hpp"
#include "varlen_bwd_dispatch.hpp"
#include <ATen/PythonTorchFunctionTLS.h>
#include <c10/core/impl/TorchDispatchModeTLS.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <cmath>
#include <unordered_map>
#include <deque>
#include <mutex>
#include <tuple>

// mha_fwd_kvcache.cpp / mha_varlen_bwd.cpp used to carry these using-directives
// into this TU; restore them so the unqualified KernelCommon constants
// (Q_TILE_CEIL, ...) used by the host helpers below resolve.
using namespace Catlass;
using namespace KernelCommon;
using fa_window::NormalizeAttentionWindow;

#define CHECK_SHAPE(x, ...)                                                                                            \
    TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), #x " must have shape (" #__VA_ARGS__ ")")

static void CheckHeadCounts(int64_t num_heads, int64_t num_heads_k)
{
    TORCH_CHECK(num_heads > 0 && num_heads_k > 0, "Number of heads in query and key/value must be positive");
    TORCH_CHECK(num_heads % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");
}

struct AlibiSlopes {
    uint8_t* ptr;
    int64_t batchStride;
};
AlibiSlopes set_params_alibi(const std::optional<at::Tensor>& alibi_slopes_, int64_t batch_size, int64_t num_heads)
{
    if (alibi_slopes_.has_value()) {
        auto slopes = alibi_slopes_.value();
        TORCH_CHECK(slopes.dtype() == at::kFloat, "ALiBi slopes must have dtype fp32");
        TORCH_CHECK(torch_npu::utils::is_npu(slopes), "ALiBi slopes must be on NPU");
        TORCH_CHECK(slopes.stride(-1) == 1, "ALiBi slopes tensor must have contiguous last dimension");
        TORCH_CHECK(slopes.sizes() == torch::IntArrayRef({num_heads}) ||
                        slopes.sizes() == torch::IntArrayRef({batch_size, num_heads}),
                    "ALiBi slopes must have shape [num_heads] or [batch, num_heads]");
        int64_t batchStride = slopes.dim() == 2 ? slopes.stride(0) : 0;
        return {static_cast<uint8_t*>(slopes.data_ptr()), batchStride};
    } else {
        return {nullptr, 0};
    }
}

#define ACL_CHECK(expr) TORCH_CHECK((expr) == ACL_SUCCESS, #expr " failed")

// The AICPU metadata kernel is launched from aicpu_launch.cpp (ASC TU);
// flash_api.cpp is a host TU and must not use ASC launch syntax.
#include "aicpu_launch.hpp"

// Host-side implementation of the torch-free OpCommand bridge declared in
// the kernel-side dispatch headers; the v2 backward / varlen dispatch TUs
// (ASC) call it.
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

struct FwdMaskDerivation {
    bool is_causal;
    bool is_local;
    int64_t window_left;
    int64_t window_right;
    uint32_t maskType;
};

// Window normalization + mask-type derivation for the metadata *layout*.
// The KV bound is the declared logical length / cache capacity (no D2H).
// AICPU preserves this mask layout; the kernel clips windows per sequence.
static FwdMaskDerivation DeriveFwdMask(bool causal, int64_t window_left, int64_t window_right, int64_t max_seqlen_q,
                                       int64_t max_seqlen_k_bound)
{
    FwdMaskDerivation derived;
    NormalizeAttentionWindow(causal, max_seqlen_q, max_seqlen_k_bound, window_left, window_right, derived.is_causal,
                             derived.is_local);
    derived.window_left = window_left;
    derived.window_right = window_right;
    derived.maskType = derived.is_local ? static_cast<uint32_t>(FaiKenel::MaskType::MASK_BAND)
                                        : (derived.is_causal ? static_cast<uint32_t>(FaiKenel::MaskType::MASK_CAUSAL)
                                                             : static_cast<uint32_t>(FaiKenel::MaskType::NO_MASK));
    return derived;
}

// Tracks the runtime-field state of scheduler metadata buffers. AICPU-created
// metadata starts clean; a forward patches dropout/paging fields into it and
// marks it dirty. Cloned/copied metadata is intentionally treated as dirty
// (unknown) and gets one cleanup patch so stale pointers cannot leak across
// copies.
struct SchedulerMetadataState {
    bool dirty;
    c10::weak_intrusive_ptr<c10::StorageImpl> storage;
};

static std::mutex g_schedulerMetadataMutex;
static std::unordered_map<const c10::StorageImpl*, SchedulerMetadataState> g_schedulerMetadataStates;

static void RememberSchedulerMetadataState(const at::Tensor& schedMd, bool dirty)
{
    const c10::StorageImpl* storagePtr = schedMd.storage().unsafeGetStorageImpl();
    std::lock_guard<std::mutex> lock(g_schedulerMetadataMutex);
    auto existing = g_schedulerMetadataStates.find(storagePtr);
    if (existing != g_schedulerMetadataStates.end() && !existing->second.storage.expired() &&
        existing->second.dirty == dirty) {
        return;
    }
    if (g_schedulerMetadataStates.size() >= 64) {
        for (auto it = g_schedulerMetadataStates.begin(); it != g_schedulerMetadataStates.end();) {
            if (it->second.storage.expired()) {
                it = g_schedulerMetadataStates.erase(it);
            } else {
                ++it;
            }
        }
    }
    g_schedulerMetadataStates.insert_or_assign(storagePtr,
                                               SchedulerMetadataState{dirty, schedMd.storage().getWeakStorageImpl()});
}

// Submit on the caller's stream so metadata is ordered relative to inputs and
// same-stream consumers. Cross-stream consumers require an explicit dependency.
template <typename Writer>
static at::Tensor GetSchedulerMetadataImpl(FAMetadataArgs args, const at::Tensor& seqlensK,
                                           const std::optional<at::Tensor>& cuSeqlensQ, Writer&& write)
{
    const int64_t bytes = static_cast<int64_t>(fa_metadata::MetadataBytes(args.maskType != 0));
    at::Tensor meta = at::empty({bytes}, at::device(at::kPrivateUse1).dtype(at::kByte));
    RememberSchedulerMetadataState(meta, false);
    args.metaOutAddr = reinterpret_cast<uint64_t>(meta.data_ptr());

    c10_npu::NPUStream currentStream = c10_npu::getCurrentNPUStream();
    aclrtStream curHandle = currentStream.stream(false);

    FAMetadataArgs metaArgs = args;
    fa_profile::RunAiCpu(
        "ascendc_fa_metadata_v2",
        {"910/FA2/ComputeFAMetadataV2", FA_DFX_IN({"cache_seqlens", seqlensK}, {"cu_seqlens_q", cuSeqlensQ}),
         FA_DFX_OUT(meta), write},
        [curHandle, metaArgs]() mutable { fa_aicpu::fa_metadata_v2_launch(&metaArgs, sizeof(metaArgs), curHandle); });

    c10_npu::NPUCachingAllocator::recordStream(meta.storage().data_ptr(), currentStream);
    c10_npu::NPUCachingAllocator::recordStream(seqlensK.storage().data_ptr(), currentStream);
    if (cuSeqlensQ.has_value()) {
        c10_npu::NPUCachingAllocator::recordStream(cuSeqlensQ->storage().data_ptr(), currentStream);
    }
    return meta;
}

// Reuse identical, fully prepared tiling for nonpaged, dropout-free TND. Task
// counts are prepared on Host before this lookup and are part of the key.
// Separate device/stream keys keep uploads and launches ordered.
static at::Tensor GetCachedVarlenTiling(const at::Tensor& tilingCpu)
{
    static thread_local std::unordered_map<std::string, at::Tensor> cache;
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto device = stream.device_index();
    const auto streamId = stream.id();
    // The caller zeros the entire existing FAInferTilingData, including padding.
    std::string key(reinterpret_cast<const char*>(&device), sizeof(device));
    key.append(reinterpret_cast<const char*>(&streamId), sizeof(streamId));
    key.append(static_cast<const char*>(tilingCpu.data_ptr()), tilingCpu.nbytes());
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
    at::Tensor tilingDevice = tilingCpu.to(at::Device(at::kPrivateUse1));
    // Bound retained device buffers and keys even for highly variable workloads.
    // Each entry is allocated and consumed on its keyed stream, so the caching
    // allocator can safely retire an evicted buffer after queued work.
    if (cache.size() >= 32) {
        cache.erase(cache.begin());
    }
    cache.emplace(std::move(key), tilingDevice);
    return tilingDevice;
}

// Patch fields that are only known by the forward consuming the metadata.
// The copies run on the current stream after the AICPU metadataDone event.
static void PatchTilingRuntimeFields(const at::Tensor& schedMd, uint64_t tilingOffset, float dropoutValue,
                                     uint8_t* pDevice, uint8_t* dropMaskDevice,
                                     std::optional<uint32_t> maxNumBlocksPerBatch = std::nullopt,
                                     uint8_t* dropMaskMetaDevice = nullptr, uint32_t dropMaskCompact = 0)
{
    const bool hasRuntimeState = dropoutValue != 1.0f || pDevice != nullptr || dropMaskDevice != nullptr ||
                                 dropMaskMetaDevice != nullptr || dropMaskCompact != 0 ||
                                 maxNumBlocksPerBatch.has_value();
    const c10::StorageImpl* metaStorage = schedMd.storage().unsafeGetStorageImpl();
    // AICPU zeroes runtime fields when metadata is created; only a previous
    // patch can leave them dirty. Remember which metadata buffers may be dirty
    // so the common dropout-free path can avoid uploads while a reused buffer
    // after a dropout call still gets cleared.
    {
        std::lock_guard<std::mutex> lock(g_schedulerMetadataMutex);
        auto it = g_schedulerMetadataStates.find(metaStorage);
        if (it != g_schedulerMetadataStates.end() && !it->second.storage.expired() && !it->second.dirty &&
            !hasRuntimeState) {
            return;
        }
    }
    struct RuntimeFields {
        float dropoutValue;
        uint32_t maxNumBlocksPerBatch;
        uint64_t pDevice;
        uint64_t dropMaskDevice;
        uint64_t dropMaskMetaDevice;
        uint32_t dropMaskCompact;
    };
    // The Host2Device staging copy is async and reads the source after this function
    // returns; static + same-stream serialization keeps it alive and safe.
    static at::Tensor patchDev;
    static RuntimeFields fields;
    if (!patchDev.defined()) {
        patchDev =
            torch::empty({static_cast<int64_t>(sizeof(RuntimeFields))}, at::device(at::kPrivateUse1).dtype(at::kByte));
    }
    fields.dropoutValue = dropoutValue;
    fields.maxNumBlocksPerBatch = maxNumBlocksPerBatch.value_or(0);
    fields.pDevice = reinterpret_cast<uint64_t>(pDevice);
    fields.dropMaskDevice = reinterpret_cast<uint64_t>(dropMaskDevice);
    fields.dropMaskMetaDevice = reinterpret_cast<uint64_t>(dropMaskMetaDevice);
    fields.dropMaskCompact = dropMaskCompact;

    at::Tensor patchCpu = torch::from_blob(&fields, {static_cast<int64_t>(sizeof(RuntimeFields))},
                                           at::TensorOptions().dtype(torch::kUInt8));
    patchDev.copy_(patchCpu); // H2D staging, current stream

    auto tilingView =
        schedMd.narrow(0, static_cast<int64_t>(tilingOffset), static_cast<int64_t>(sizeof(FAInferTilingData)));
    // Always write dropout state (including clearing it) so a cached scheduler
    // metadata buffer cannot retain a compact-mask pointer from an earlier call.
    // Copy raw bytes so byte-order/dtype casts cannot alter pointer values.
    constexpr int64_t kDropoutStateBytes = offsetof(RuntimeFields, dropMaskCompact) +
                                           sizeof(RuntimeFields::dropMaskCompact) - offsetof(RuntimeFields, pDevice);
    static_assert(kDropoutStateBytes == offsetof(FAInferTilingData, dropMaskCompact) +
                                            sizeof(FAInferTilingData::dropMaskCompact) -
                                            offsetof(FAInferTilingData, pDevice));
    tilingView.narrow(0, offsetof(FAInferTilingData, dropoutValue), sizeof(RuntimeFields::dropoutValue))
        .copy_(patchDev.narrow(0, offsetof(RuntimeFields, dropoutValue), sizeof(RuntimeFields::dropoutValue)));
    tilingView.narrow(0, offsetof(FAInferTilingData, pDevice), kDropoutStateBytes)
        .copy_(patchDev.narrow(0, offsetof(RuntimeFields, pDevice), kDropoutStateBytes));
    if (maxNumBlocksPerBatch.has_value()) {
        tilingView
            .narrow(0, offsetof(FAInferTilingData, maxNumBlocksPerBatch), sizeof(RuntimeFields::maxNumBlocksPerBatch))
            .copy_(patchDev.narrow(0, offsetof(RuntimeFields, maxNumBlocksPerBatch),
                                   sizeof(RuntimeFields::maxNumBlocksPerBatch)));
    }
    RememberSchedulerMetadataState(schedMd, hasRuntimeState);
}

std::vector<at::Tensor> mha_fwd_kvcache(
    at::Tensor& q, // batch_size x seqlen_q x num_heads x head_size
    const at::Tensor&
        kcache, // batch_size_c x seqlen_k x num_heads_k x head_size or num_blocks x page_block_size x num_heads_k x head_size if there's a block_table.
    const at::Tensor&
        vcache, // batch_size_c x seqlen_k x num_heads_k x head_size or num_blocks x page_block_size x num_heads_k x head_size if there's a block_table.
    std::optional<const at::Tensor>& k_,               // batch_size x seqlen_knew x num_heads_k x head_size
    std::optional<const at::Tensor>& v_,               // batch_size x seqlen_knew x num_heads_k x head_size
    std::optional<const at::Tensor>& seqlens_k_,       // batch_size
    std::optional<const at::Tensor>& rotary_cos_,      // seqlen_ro x (rotary_dim / 2)
    std::optional<const at::Tensor>& rotary_sin_,      // seqlen_ro x (rotary_dim / 2)
    std::optional<const at::Tensor>& cache_batch_idx_, // indices to index into the KV cache
    std::optional<const at::Tensor>& leftpad_k_,       // batch_size
    std::optional<at::Tensor>& block_table_,           // batch_size x max_num_blocks_per_seq
    std::optional<at::Tensor>& alibi_slopes_,          // num_heads or batch_size x num_heads
    std::optional<at::Tensor>& out_,                   // batch_size x seqlen_q x num_heads x head_size
    const float softmax_scale, bool is_causal, int window_size_left, int window_size_right, const float softcap,
    bool is_rotary_interleaved, // if true, rotary combines indices 0 & 1, else indices 0 & rotary_dim / 2
    int num_splits, std::optional<at::Tensor> scheduler_metadata_, int64_t layout)
{
    const c10::OptionalDeviceGuard device_guard(device_of(q));
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);

    auto q_dtype = q.dtype();
    bool is_bf16 = q_dtype == torch::kBFloat16;
    bool is_fp16 = q_dtype == torch::kFloat16;

    TORCH_CHECK(is_bf16 || is_fp16, "FlashAttention only supports FP16 and BF16 data types");
    TORCH_CHECK(kcache.dtype() == q_dtype, "query and key_cache must have the same dtype");
    TORCH_CHECK(vcache.dtype() == q_dtype, "query and value_cache must have the same dtype");

    TORCH_CHECK(q.stride(-1) == 1, "Input tensor q must have contiguous last dimension");
    TORCH_CHECK(kcache.stride(-1) == 1, "Input tensor kcache must have contiguous last dimension");
    TORCH_CHECK(vcache.stride(-1) == 1, "Input tensor vcache must have contiguous last dimension");

    uint32_t blockDim = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t launchBlockDim = blockDim;
    at::Tensor seqlens_k, block_table, out;
    at::Tensor k, v, rotary_cos, rotary_sin, cache_batch_idx, alibi_slopes;
    at::Tensor workspace_tensor;
    at::Tensor mask_gpu_tensor;
    at::Tensor tiling_gpu_tensor;
    uint8_t* tilingDevice = nullptr;
    uint8_t* maskDevice = nullptr;
    bool is_local = false;
    bool flashDecodeFlag = false;
    const bool paged_KV = block_table_.has_value();
    if (paged_KV) {
        block_table = block_table_.value();
        TORCH_CHECK(block_table.dtype() == torch::kInt32, "block_table must have dtype int32");
        TORCH_CHECK(block_table.stride(-1) == 1, "block_table must have contiguous last dimension");
    }

    if (seqlens_k_.has_value()) {
        seqlens_k = seqlens_k_.value();
        TORCH_CHECK(seqlens_k.dtype() == torch::kInt32, "seqlens_k must have dtype int32");
    }

    TORCH_CHECK(!leftpad_k_.has_value(), "NPU FlashAttention does not support leftpad_k");
    TORCH_CHECK(!rotary_cos_.has_value(), "NPU FlashAttention does not support rotary embedding");
    TORCH_CHECK(!rotary_sin_.has_value(), "NPU FlashAttention does not support rotary embedding");
    TORCH_CHECK(softcap >= 0.0f, "softcap must be non-negative (0.0 disables softcap)");
    TORCH_CHECK(num_splits >= 0 && num_splits <= static_cast<int>(blockDim),
                "NPU FlashAttention supports num_splits in [0, ", blockDim,
                "] (0 = auto; upper bound = number of AI cores). ");
    TORCH_CHECK(num_splits <= 1 || paged_KV,
                "NPU FlashAttention num_splits>1 currently requires paged KV cache and BSND kvcache layout");

    if (k_.has_value()) {
        k = k_.value();
    }
    if (v_.has_value()) {
        v = v_.value();
    }
    if (rotary_cos_.has_value()) {
        rotary_cos = rotary_cos_.value();
    }
    if (rotary_sin_.has_value()) {
        rotary_sin = rotary_sin_.value();
    }
    if (cache_batch_idx_.has_value()) {
        cache_batch_idx = cache_batch_idx_.value();
    }
    if (alibi_slopes_.has_value()) {
        alibi_slopes = alibi_slopes_.value();
    }
    if (out_.has_value()) {
        out = out_.value();
    } else if (layout == 2) {
        // BNSD (B,H,S,D) input: the kernel reads BNSD but writes contiguous BSND, so
        // allocate the output as (B, S, H, dv) instead of empty_like(q) == (B,H,S,D).
        out = torch::empty({q.size(0), q.size(2), q.size(1), vcache.size(-1)}, q.options());
    } else {
        out = torch::empty_like(q);
    }
    // Layout code shared with Python: 0 = TND, 1 = BSND, 2 = BNSD. Distinct from the
    // kernel inputLayout enum values, so map explicitly instead of static_cast.
    TORCH_CHECK(layout >= 0 && layout <= 2, "fwd_kvcache: layout must be 0 (TND), 1 (BSND) or 2 (BNSD), got ", layout);
    TORCH_CHECK(layout != 0, "fwd_kvcache: only BSND (1) and BNSD (2) layouts are supported; TND is not");
    const bool is_bnsd = (layout == 2);

    TORCH_CHECK(q.dim() == 4, "fwd_kvcache: q must be 4-dimensional (BSND or BNSD)");
    const auto sizes = q.sizes();
    const int batch_size = static_cast<int>(sizes[0]);
    int seqlen_q = is_bnsd ? static_cast<int>(sizes[2]) : static_cast<int>(sizes[1]);
    int num_heads = is_bnsd ? static_cast<int>(sizes[1]) : static_cast<int>(sizes[2]);
    const int head_size_og = static_cast<int>(sizes[3]);
    const int max_num_blocks_per_seq = !paged_KV ? 0 : block_table.size(1);
    const int num_blocks = !paged_KV ? 0 : kcache.size(0);
    const int page_block_size = !paged_KV ? 128 : kcache.size(1);
    const int num_heads_k = is_bnsd ? static_cast<int>(kcache.size(1)) : static_cast<int>(kcache.size(2));
    // Dense cache storage advances by its capacity, independently of each batch's
    // effective length. Also supplies the KV head-plane width for BNSD.
    const int64_t kv_seqlen_allocated = paged_KV ? 0 : static_cast<int64_t>(kcache.size(is_bnsd ? 2 : 1));

    TORCH_CHECK(batch_size > 0, "batch size must be positive");
    TORCH_CHECK(head_size_og >= 1 && head_size_og <= 256, "FlashAttention only supports head dimension in [1, 256]");
    CheckHeadCounts(num_heads, num_heads_k);

    if (is_bnsd) {
        TORCH_CHECK(!paged_KV, "fwd_kvcache: BNSD layout does not support a block table (paged KV cache)");
        TORCH_CHECK(kcache.dim() == 4 && vcache.dim() == 4, "fwd_kvcache: BNSD layout requires rank-4 kcache/vcache");
        TORCH_CHECK(kcache.size(0) == batch_size && vcache.size(0) == batch_size,
                    "fwd_kvcache: BNSD kcache/vcache batch dim must match q");
        TORCH_CHECK(kcache.size(1) == num_heads_k && vcache.size(1) == num_heads_k,
                    "fwd_kvcache: BNSD kcache/vcache head dim must match");
        TORCH_CHECK(kcache.size(2) == kv_seqlen_allocated && vcache.size(2) == kv_seqlen_allocated,
                    "fwd_kvcache: BNSD kcache/vcache seqlen dim must match");
        TORCH_CHECK(kcache.size(3) == head_size_og && vcache.size(3) == head_size_og,
                    "fwd_kvcache: BNSD kcache/vcache head size must match q");
    }

    const bool appendKV = k_.has_value();
    TORCH_CHECK(!(appendKV && is_bnsd), "fwd_kvcache: BNSD layout does not support append-KV (k/v)");
    if (!seqlens_k_.has_value()) {
        int64_t seqlen_k_val = is_bnsd ? static_cast<int64_t>(kcache.size(2)) : static_cast<int64_t>(kcache.size(1));
        seqlens_k = at::full({batch_size}, seqlen_k_val, at::dtype(torch::kInt32).device(kcache.device()));
    }
    int64_t kvCacheSeqlen = 0;
    int64_t kvNewSeqlen = 0;
    if (appendKV) {
        auto k_new = k_.value();
        auto v_new = v_.value();
        TORCH_CHECK(v_.has_value(), "append-KV: v must be provided together with k");
        TORCH_CHECK(seqlens_k_.has_value(),
                    "append-KV requires seqlens_k (cache_seqlens) with the per-batch cached lengths");
        if (paged_KV) {
            TORCH_CHECK(max_num_blocks_per_seq > 0, "append-KV with paged KV cache requires a non-empty page table");
            // v2 do not support TND layout, so skip checking TND layout
            TORCH_CHECK(batch_size == static_cast<int32_t>(block_table.size(0)),
                        "append-KV with paged KV cache requires batch_size to equal the block table batch size");
        }
        TORCH_CHECK(k_new.dtype() == q_dtype && v_new.dtype() == q_dtype, "k/v must have the same dtype as q");
        TORCH_CHECK(k_new.dim() == 4 && v_new.dim() == 4, "append-KV k/v must be (b, s_new, h_k, d)");
        TORCH_CHECK(k_new.size(0) == batch_size && v_new.size(0) == batch_size, "k/v batch dim mismatch");
        TORCH_CHECK(k_new.size(1) == v_new.size(1) && k_new.size(1) > 0,
                    "append-KV requires a uniform new length s_new > 0");
        TORCH_CHECK(k_new.size(2) == num_heads_k && v_new.size(2) == num_heads_k, "k/v head dim mismatch");
        TORCH_CHECK(k_new.size(3) == head_size_og && v_new.size(3) == head_size_og, "k/v head size mismatch");
        // TODO: check if headdim padding enough?
        TORCH_CHECK(head_size_og % 16 == 0, "append-KV requires head dim to be a multiple of 16");
        // Per-batch cache capacity: paged = page-table row length, else the padded cache S dim.
        kvCacheSeqlen = paged_KV ? static_cast<int64_t>(max_num_blocks_per_seq) * page_block_size : kcache.size(1);
        kvNewSeqlen = k_new.size(1);
        at::Tensor seqlens_k_cpu_check = seqlens_k.to(at::Device(at::kCPU));
        const int32_t* sl_check = static_cast<const int32_t*>(seqlens_k_cpu_check.data_ptr());
        for (int32_t i = 0; i < batch_size; i++) {
            TORCH_CHECK(sl_check[i] >= 0 && sl_check[i] + kvNewSeqlen <= kvCacheSeqlen, "append-KV: batch ", i,
                        " cached length ", sl_check[i], " + new length ", kvNewSeqlen, " exceeds cache capacity ",
                        kvCacheSeqlen);
        }
    }

    bool has_softcap = (softcap > 0.0f);
    at::Tensor softmaxlse =
        at::empty({batch_size, num_heads, seqlen_q}, at::device(at::kPrivateUse1).dtype(at::kFloat));
    AlibiSlopes alibi = set_params_alibi(alibi_slopes_, batch_size, num_heads);

    if (scheduler_metadata_.has_value()) {
        auto schedMd = scheduler_metadata_.value();
        TORCH_CHECK(schedMd.dtype() == at::kByte, "scheduler_metadata must be a byte tensor");
        TORCH_CHECK(schedMd.is_contiguous(), "scheduler_metadata must be contiguous");
        TORCH_CHECK(schedMd.device().type() == at::kPrivateUse1, "scheduler_metadata must be an NPU tensor");
        // Derive the mask axes (causal/SWA) from this call's arguments the same
        // way get_scheduler_metadata did when producing the buffer, so that the
        // template selection and the tiling offset match the AICPU-written
        // tiling. The metadata must have been created with matching causal /
        // window_size / softcap / softmax_scale / seqlen-bound arguments.
        const int64_t kvSeqlenBound = paged_KV ? static_cast<int64_t>(max_num_blocks_per_seq) * page_block_size
                                               : static_cast<int64_t>(kcache.size(1));
        FwdMaskDerivation maskDer =
            DeriveFwdMask(is_causal, window_size_left, window_size_right, seqlen_q, kvSeqlenBound);
        is_causal = maskDer.is_causal;
        is_local = maskDer.is_local;
        const bool hasMask = maskDer.maskType != static_cast<uint32_t>(FaiKenel::MaskType::NO_MASK);
        TORCH_CHECK(static_cast<uint64_t>(schedMd.nbytes()) == fa_metadata::MetadataBytes(hasMask),
                    "scheduler_metadata buffer size must exactly match this call's "
                    "causal/window-derived layout");
        auto metaBase = static_cast<uint8_t*>(schedMd.data_ptr());
        tilingDevice = metaBase + fa_metadata::TilingOffset(hasMask);
        if (hasMask) {
            mask_gpu_tensor = MakeDeviceTriuMask();
            maskDevice = static_cast<uint8_t*>(mask_gpu_tensor.data_ptr());
        }
        int64_t wsBase = static_cast<int64_t>(fa_metadata::WorkSpaceSize(blockDim));
        int64_t wsSplit = 0;
        // The AICPU may trigger flash-decode split-KV on device; reserve the
        // split workspace upper bound since the host no longer knows it.
        if (paged_KV && !is_local && seqlen_q * (num_heads / num_heads_k) <= 128 && seqlen_q <= 16) {
            // Each batch/KV-head group contributes at most Q_TILE_CEIL
            // partial rows, and each interior core boundary adds at most
            // another tile. Independently, a core has at most two partial
            // tiles. Bound rows rather than records to cover odd GQA tiles.
            const int64_t coreNum = blockDim;
            const int64_t kvGroups = static_cast<int64_t>(batch_size) * num_heads_k;
            const int64_t rowBlocksUpper =
                (coreNum == 0 || kvGroups == 0) ? 0 : std::min(2 * coreNum, kvGroups + coreNum - 1);
            const int64_t partialRowsUpper = fa_split::Q_TILE_CEIL * rowBlocksUpper;
            wsSplit = partialRowsUpper * (static_cast<int64_t>(head_size_og) + 1) * sizeof(float);
        }
        workspace_tensor = at::empty({wsBase + wsSplit}, at::device(at::kPrivateUse1).dtype(at::kByte));
        launchBlockDim = blockDim;
    } else {
        at::Tensor tiling_cpu_tensor =
            at::empty({static_cast<int64_t>(sizeof(FAInferTilingData))}, at::device(c10::kCPU).dtype(at::kByte));

        FAInferTilingData* tiling_cpu_ptr = reinterpret_cast<FAInferTilingData*>(tiling_cpu_tensor.data_ptr<uint8_t>());
        std::memset(tiling_cpu_ptr, 0, sizeof(FAInferTilingData));

        at::Tensor seqlenk_cpu_tensor = seqlens_k.to(at::Device(at::kCPU));
        int32_t* seqlens_k_cpu = static_cast<int32_t*>(seqlenk_cpu_tensor.data_ptr());
        tiling_cpu_ptr->set_batch(static_cast<uint32_t>(batch_size));
        tiling_cpu_ptr->set_numHeads(static_cast<uint32_t>(num_heads));
        tiling_cpu_ptr->set_kvHeads(static_cast<uint32_t>(num_heads_k));
        tiling_cpu_ptr->set_embeddingSize(static_cast<uint32_t>(head_size_og));
        tiling_cpu_ptr->set_embeddingSizeV(static_cast<uint32_t>(head_size_og));
        tiling_cpu_ptr->set_numBlocks(static_cast<uint32_t>(num_blocks));
        tiling_cpu_ptr->set_blockSize(static_cast<uint32_t>(page_block_size));
        tiling_cpu_ptr->set_maxNumBlocksPerBatch(static_cast<uint32_t>(max_num_blocks_per_seq));
        if (has_softcap) {
            tiling_cpu_ptr->set_scaleValue(2.0f * softmax_scale / softcap);
        } else {
            tiling_cpu_ptr->set_scaleValue(softmax_scale);
        }
        tiling_cpu_ptr->set_softcapValue(softcap);
        AlibiSlopes alibi = set_params_alibi(alibi_slopes_, batch_size, num_heads);
        tiling_cpu_ptr->set_alibiSlopesBatchStride(alibi.batchStride);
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

        NormalizeAttentionWindow(is_causal, seqlen_q, max_kv_seqlen, window_size_left, window_size_right, is_causal,
                                 is_local);
        TORCH_CHECK(!(appendKV && is_local),
                    "NPU FlashAttention append-KV does not support sliding-window attention (window_size) yet");

        const bool fusedTask = !paged_KV && !appendKV;
        tiling_cpu_ptr->set_fusedTask(fusedTask ? 1U : 0U);
        uint32_t totalTaskNum = 0;
        uint32_t groupSize = num_heads / num_heads_k;
        // Fixed layout: every batch sees the same Q length, so the grouped task
        // geometry is computed once on Host and handed to the kernel.
        fa_fused::TaskShape fusedShape{};
        if (fusedTask) {
            fusedShape = fa_fused::MakeTaskShape(seqlen_q, num_heads, num_heads_k, batch_size, blockDim, true);
            tiling_cpu_ptr->set_fusedShape(fusedShape.normQBlocks, fusedShape.normHeadTile, fusedShape.normHeadBlocks,
                                           fusedShape.normTasks, fusedShape.tailRows, fusedShape.tailHeadTile,
                                           fusedShape.tailHeadBlocks, fusedShape.totalTasks);
        }
        for (int32_t batchIdx = 0; batchIdx < batch_size; batchIdx++) {
            uint64_t qSeqlen = seqlen_q;
            uint64_t kvSeqlen = *(seqlens_k_cpu + batchIdx);
            uint64_t curQNBlockTile = fa_split::GetQNBlockTile(qSeqlen, groupSize);
            uint64_t qNBlockNumPerGroup = (groupSize + curQNBlockTile - 1) / curQNBlockTile;
            uint64_t curQNBlockNum = qNBlockNumPerGroup * num_heads_k;
            uint64_t curQSBlockTile = fa_split::GetQSBlockTile(kvSeqlen);
            uint64_t curQSBlockNum = (qSeqlen + curQSBlockTile - 1) / curQSBlockTile;
            uint64_t curTaskNum = curQNBlockNum * curQSBlockNum;
            if (fusedTask) {
                curTaskNum = fusedShape.totalTasks;
            }
            if (batchIdx == 0) {
                tiling_cpu_ptr->set_firstBatchTaskNum(curTaskNum);
            }
            totalTaskNum += curTaskNum;
        }
        tiling_cpu_ptr->set_totalTaskNum(totalTaskNum);

        uint32_t numTasks = static_cast<uint32_t>(batch_size * num_heads_k);
        bool isLongSeq = (static_cast<double>(numTasks) <= 0.8 * blockDim) &&
                         (max_kv_seqlen >= static_cast<int32_t>(blockDim) * 512);
        bool isShortSeq = (static_cast<double>(numTasks) <= 0.4 * blockDim) && (max_kv_seqlen >= 1024);
        flashDecodeFlag = paged_KV && !is_local && (seqlen_q * groupSize <= 128) && (seqlen_q <= 16) &&
                          (max_kv_seqlen >= 1024) && (seqlen_q > 0) && (isLongSeq || isShortSeq);
        tiling_cpu_ptr->set_flashDecodeFlag(flashDecodeFlag ? 1U : 0U);
        tiling_cpu_ptr->set_numSplits(num_splits > 0 ? static_cast<uint32_t>(num_splits) : 1U);

        fa_split::SplitContext splitCtx;
        splitCtx.batch_size = batch_size;
        splitCtx.num_heads = num_heads;
        splitCtx.num_heads_k = num_heads_k;
        splitCtx.seqlen_q = seqlen_q;
        splitCtx.head_size_v = head_size_og;
        splitCtx.cu_seqlen_q_cpu = nullptr;
        splitCtx.seqlens_k_cpu = seqlens_k_cpu;
        splitCtx.is_varlen_q = false;
        splitCtx.blockDim = blockDim;
        splitCtx.num_splits = static_cast<int32_t>(num_splits);
        splitCtx.kvNewSeqlen = appendKV ? static_cast<int32_t>(kvNewSeqlen) : 0;
        if (flashDecodeFlag) {
            fa_split::splitBN2S1GS2(tiling_cpu_ptr, splitCtx);
            auto needCoreNum = tiling_cpu_ptr->get_needCoreNum();
            if (needCoreNum != 0) {
                launchBlockDim = needCoreNum;
            }
        } else if (totalTaskNum > 0U) {
            launchBlockDim = std::min(blockDim, totalTaskNum);
        }
        tiling_cpu_ptr->shapeCoreNum = blockDim;

        uint64_t WORKSPACE_BLOCK_SIZE_DB = static_cast<uint64_t>(fa_split::Q_TILE_CEIL) * 512;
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
        // Empty FD splits never write partials; init like FA GPU (O=0, LSE=-inf).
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

        if (is_local) {
            tiling_cpu_ptr->set_windowSizeLeft(window_size_left);
            tiling_cpu_ptr->set_windowSizeRight(window_size_right);
            tiling_cpu_ptr->set_maskType(static_cast<uint32_t>(FaiKenel::MaskType::MASK_BAND));
        } else if (is_causal) {
            tiling_cpu_ptr->set_maskType(static_cast<uint32_t>(FaiKenel::MaskType::MASK_CAUSAL));
        }
        if (is_causal || is_local) {
            mask_gpu_tensor = MakeDeviceTriuMask();
            maskDevice = static_cast<uint8_t*>(mask_gpu_tensor.data_ptr());
        }
        tiling_gpu_tensor = tiling_cpu_tensor.to(at::Device(at::kPrivateUse1));
        tilingDevice = static_cast<uint8_t*>(tiling_gpu_tensor.data_ptr());
    }

    uint64_t fftsAddr{0};
    uint32_t fftsLen{0};
    rtError_t error = rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
    auto qDevice = static_cast<uint8_t*>(q.data_ptr());
    auto kDevice = static_cast<uint8_t*>(kcache.data_ptr());
    auto vDevice = static_cast<uint8_t*>(vcache.data_ptr());
    uint8_t* blockTableDevice = nullptr;
    if (paged_KV) {
        blockTableDevice = static_cast<uint8_t*>(block_table.data_ptr());
    }
    auto oDevice = static_cast<uint8_t*>(out.data_ptr());
    auto qSeqDevice = nullptr;
    auto kvSeqDevice = static_cast<uint8_t*>(seqlens_k.data_ptr());
    auto workspaceDevice = static_cast<uint8_t*>(workspace_tensor.data_ptr());
    auto softmaxLseDevice = static_cast<uint8_t*>(softmaxlse.data_ptr());
    // Forward kernel launches live in autogen/fwd_dispatch_<dtype>_<layout>.cpp; the
    // runtime entry picks the layout from fwd_args.layout. Flash-decode is a runtime
    // tiling flag read by the kernel.
    FwdLaunchArgs fwd_args;
    fwd_args.blockDim = launchBlockDim;
    fwd_args.aclStream = aclStream;
    fwd_args.fftsAddr = fftsAddr;
    fwd_args.is_bf16 = is_bf16;
    fwd_args.paged_KV = paged_KV;
    fwd_args.is_causal = is_causal;
    fwd_args.is_local = is_local;
    fwd_args.flashDecodeFlag = flashDecodeFlag;
    fwd_args.has_softcap = has_softcap;
    fwd_args.layout = is_bnsd ? FaiKenel::inputLayout::BNSD : FaiKenel::inputLayout::BSND;
    fwd_args.kv_seqlen_allocated = kv_seqlen_allocated;
    fwd_args.qDevice = qDevice;
    fwd_args.kDevice = kDevice;
    fwd_args.vDevice = vDevice;
    fwd_args.kNewDevice = appendKV ? static_cast<uint8_t*>(k_.value().data_ptr()) : nullptr;
    fwd_args.vNewDevice = appendKV ? static_cast<uint8_t*>(v_.value().data_ptr()) : nullptr;
    fwd_args.maskDevice = maskDevice;
    fwd_args.blockTableDevice = blockTableDevice;
    fwd_args.oDevice = oDevice;
    fwd_args.softmaxLseDevice = softmaxLseDevice;
    fwd_args.qSeqDevice = qSeqDevice;
    fwd_args.kvSeqDevice = kvSeqDevice;
    fwd_args.workspaceDevice = workspaceDevice;
    fwd_args.tilingDevice = tilingDevice;
    fwd_args.alibiSlopesDevice = alibi.ptr;
    fa_profile::RunAiCore("ascendc_fa_infer", fwd_args.aclStream, fwd_args.blockDim,
                          {"910/FA2/fwd_kvcache",
                           FA_DFX_IN({"q", q}, {"k_cache", kcache}, {"v_cache", vcache}, mask_gpu_tensor,
                                     {"block_table", block_table}, {seqlens_k_ ? "cache_seqlens" : nullptr, seqlens_k},
                                     {"k", appendKV ? fa_profile::Tensor(k_) : nullptr},
                                     {"v", appendKV ? fa_profile::Tensor(v_) : nullptr},
                                     {"alibi_slopes", alibi_slopes_}, {"scheduler_metadata", scheduler_metadata_}),
                           FA_DFX_OUT(out, softmaxlse),
                           FA_DFX_ATTRS({"causal", is_causal},
                                        {"window_size", fa_profile::WindowSize{window_size_left, window_size_right}},
                                        {"softmax_scale", softmax_scale}, {"softcap", softcap},
                                        {"num_splits", fa_profile::When(paged_KV, num_splits)})},
                          [fwd_args] { launch_fwd(fwd_args); });
    return {out, softmaxlse};
}

std::vector<at::Tensor> mha_fwd(at::Tensor& q,                   // batch_size x seqlen_q x num_heads x head_size
                                const at::Tensor& k,             // batch_size x seqlen_k x num_heads_k x head_size
                                const at::Tensor& v,             // batch_size x seqlen_k x num_heads_k x head_size
                                std::optional<at::Tensor>& out_, // batch_size x seqlen_q x num_heads x head_size
                                std::optional<at::Tensor>& alibi_slopes_, // num_heads or batch_size x num_heads
                                const float p_dropout, const float softmax_scale, bool is_causal, int window_size_left,
                                int window_size_right, const float softcap, const bool return_softmax,
                                std::optional<at::Generator> gen_, std::optional<at::Tensor> scheduler_metadata_,
                                int64_t layout)
{
    const c10::OptionalDeviceGuard device_guard(device_of(q));
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);
    auto q_dtype = q.dtype();
    bool is_bf16 = q.dtype() == torch::kBFloat16;
    // parameters checking
    TORCH_CHECK(q_dtype == torch::kFloat16 || q_dtype == torch::kBFloat16,
                "FlashAttention only support fp16 and bf16 data type");
    TORCH_CHECK(k.dtype() == q_dtype, "query and key must have the same dtype");
    TORCH_CHECK(v.dtype() == q_dtype, "query and value must have the same dtype");
    TORCH_CHECK(softcap >= 0.0f, "softcap must be non-negative (0.0 disables softcap)");
    TORCH_CHECK(p_dropout >= 0.0f && p_dropout < 1.0f, "p_dropout must be in [0.0, 1.0)");

    // block unsupported params
    TORCH_CHECK(q.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(k.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(v.stride(-1) == 1, "Input tensor must have contiguous last dimension");

    // Layout code shared with Python: 0 = TND, 1 = BSND, 2 = BNSD. Distinct from the
    // kernel inputLayout enum values, so map explicitly instead of static_cast.
    TORCH_CHECK(layout >= 0 && layout <= 2, "fwd: layout must be 0 (TND), 1 (BSND) or 2 (BNSD), got ", layout);
    TORCH_CHECK(layout != 0, "fwd: only BSND (1) and BNSD (2) layouts are supported; use varlen_fwd for TND");
    const bool is_bnsd = (layout == 2);

    TORCH_CHECK(q.dim() == 4, "fwd: q must be 4-dimensional (BSND or BNSD)");
    if (is_bnsd) {
        TORCH_CHECK(k.dim() == 4 && v.dim() == 4, "fwd: BNSD layout requires rank-4 k/v");
    }
    const auto sizes = q.sizes();
    const int batch_size = static_cast<int>(sizes[0]);
    int seqlen_q = is_bnsd ? static_cast<int>(sizes[2]) : static_cast<int>(sizes[1]);
    int num_heads = is_bnsd ? static_cast<int>(sizes[1]) : static_cast<int>(sizes[2]);
    const int head_size = static_cast<int>(sizes[3]);
    const int seqlen_k = is_bnsd ? static_cast<int>(k.size(2)) : static_cast<int>(k.size(1));
    const int num_heads_k = is_bnsd ? static_cast<int>(k.size(1)) : static_cast<int>(k.size(2));
    const int64_t kv_seqlen_allocated = is_bnsd ? static_cast<int64_t>(k.size(2)) : 0;
    if (is_bnsd) {
        TORCH_CHECK(k.size(0) == batch_size && v.size(0) == batch_size, "fwd: BNSD k/v batch dim must match q");
        TORCH_CHECK(k.size(1) == num_heads_k && v.size(1) == num_heads_k, "fwd: BNSD k/v head dim must match");
        TORCH_CHECK(k.size(2) == seqlen_k && v.size(2) == seqlen_k, "fwd: BNSD k/v seqlen dim must match");
        TORCH_CHECK(k.size(3) == head_size && v.size(3) == head_size, "fwd: BNSD k/v head size must match q");
    }
    TORCH_CHECK(batch_size > 0, "batch size must be positive");
    TORCH_CHECK(head_size >= 1 && head_size <= 256, "FlashAttention only supports head dimension in [1, 256]");
    CheckHeadCounts(num_heads, num_heads_k);

    bool is_local = false;
    NormalizeAttentionWindow(is_causal, seqlen_q, seqlen_k, window_size_left, window_size_right, is_causal, is_local);

    // init output tensors
    // BNSD (B,H,S,D) input: the kernel writes contiguous BSND, so allocate (B, S, H, dv).
    at::Tensor out = (out_.has_value())
                         ? out_.value()
                         : (is_bnsd ? torch::empty({batch_size, seqlen_q, num_heads, head_size}, q.options())
                                    : torch::empty_like(q));
    auto opts = q.options().device(at::kPrivateUse1);
    auto p = torch::empty({0}, opts);
    if (return_softmax) {
        TORCH_CHECK(p_dropout > 0.0f, "return_softmax is only supported when p_dropout > 0.0");
        p = torch::zeros({batch_size, num_heads, seqlen_q, seqlen_k}, opts);
    }
    auto rng_state = torch::empty({2}, at::device(c10::kCPU).dtype(torch::kInt64));

    // init mask / tiling: host computes them unless the AICPU already did
    // (scheduler-metadata path).
    at::Tensor mask_gpu_tensor;
    uint8_t* maskDevice = nullptr;
    at::Tensor tiling_gpu_tensor;
    uint8_t* tilingDevice = nullptr;
    at::Tensor workspace_tensor;
    uint32_t blockDim = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    bool has_softcap = (softcap > 0.0f);

    // init dropout
    bool has_dropout = p_dropout > 0.0f;
    at::Tensor drop_mask_npu_tensor;
    if (has_dropout) {
        uint64_t num_elems = static_cast<uint64_t>(batch_size) * num_heads * seqlen_q * seqlen_k;
        at::Generator gen = gen_.has_value() ? gen_.value() : at_npu::detail::getDefaultNPUGenerator();
        std::lock_guard<std::mutex> lock(gen.mutex());
        auto [seed, offset] = gen.get<at_npu::NPUGeneratorImpl>()->philox_engine_inputs(num_elems);
        int64_t drop_mask_bit_num = static_cast<int64_t>(batch_size) * num_heads * seqlen_q * ((seqlen_k + 7) / 8 * 8);
        drop_mask_npu_tensor =
            at_npu::native::npu_dropout_gen_mask(torch::empty({0}, at::device(at::kPrivateUse1).dtype(at::kFloat)),
                                                 {drop_mask_bit_num}, p_dropout, seed, offset, false, false);
        uint64_t* rng_state_ptr = reinterpret_cast<uint64_t*>(const_cast<void*>(rng_state.data_ptr()));
        rng_state_ptr[0] = seed;
        rng_state_ptr[1] = offset;
    }

    // init softmax lse — head-major BNS: {batch, num_heads, seqlen_q} (matches v3).
    at::Tensor softmaxlse =
        at::empty({batch_size, num_heads, seqlen_q}, at::device(at::kPrivateUse1).dtype(at::kFloat));
    auto softmaxLseDevice = static_cast<uint8_t*>(const_cast<void*>(softmaxlse.data_ptr()));

    AlibiSlopes alibi = set_params_alibi(alibi_slopes_, batch_size, num_heads);

    // ffts related
    uint64_t fftsAddr{0};
    uint32_t fftsLen{0};
    rtError_t error = rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);

    if (scheduler_metadata_.has_value()) {
        auto schedMd = scheduler_metadata_.value();
        TORCH_CHECK(schedMd.dtype() == at::kByte, "scheduler_metadata must be a byte tensor");
        TORCH_CHECK(schedMd.is_contiguous(), "scheduler_metadata must be contiguous");
        TORCH_CHECK(schedMd.device().type() == at::kPrivateUse1, "scheduler_metadata must be an NPU tensor");
        // is_causal/is_local above were normalized with the exact shape-derived
        // seqlens, identical to what get_scheduler_metadata derived; the
        // metadata must have been created with matching causal / window_size /
        // softcap / softmax_scale arguments.
        const bool hasMask = is_causal || is_local;
        TORCH_CHECK(static_cast<uint64_t>(schedMd.nbytes()) == fa_metadata::MetadataBytes(hasMask),
                    "scheduler_metadata buffer size must exactly match this call's "
                    "causal/window-derived layout");
        auto metaBase = static_cast<uint8_t*>(schedMd.data_ptr());
        tilingDevice = metaBase + fa_metadata::TilingOffset(hasMask);
        if (hasMask) {
            mask_gpu_tensor = MakeDeviceTriuMask();
            maskDevice = static_cast<uint8_t*>(mask_gpu_tensor.data_ptr());
        }
        workspace_tensor = at::empty({static_cast<int64_t>(fa_metadata::WorkSpaceSize(blockDim))},
                                     at::device(at::kPrivateUse1).dtype(at::kByte));
        // The AICPU tiling does not carry the dropout fields; patch them in
        // with stream-ordered copies (after the AICPU metadataDone event).
        PatchTilingRuntimeFields(schedMd, fa_metadata::TilingOffset(hasMask), 1.0f / (1.0f - p_dropout),
                                 return_softmax ? static_cast<uint8_t*>(const_cast<void*>(p.data_ptr())) : nullptr,
                                 has_dropout ? static_cast<uint8_t*>(const_cast<void*>(drop_mask_npu_tensor.data_ptr()))
                                             : nullptr);
    } else {
        if (is_causal || is_local) {
            mask_gpu_tensor = MakeDeviceTriuMask();
            maskDevice = static_cast<uint8_t*>(const_cast<void*>(mask_gpu_tensor.data_ptr()));
        }

        // set worksapce
        uint64_t WORKSPACE_BLOCK_SIZE_DB = static_cast<uint64_t>(fa_split::Q_TILE_CEIL) * 512;
        uint64_t PRELANCH_NUM = 3;
        uint64_t mm1OutSize = static_cast<uint64_t>(blockDim) * WORKSPACE_BLOCK_SIZE_DB * 4 * PRELANCH_NUM;
        uint64_t smOnlineOutSize = static_cast<uint64_t>(blockDim) * WORKSPACE_BLOCK_SIZE_DB * 2 * PRELANCH_NUM;
        uint64_t mm2OutSize = static_cast<uint64_t>(blockDim) * WORKSPACE_BLOCK_SIZE_DB * 4 * PRELANCH_NUM;
        uint64_t UpdateSize = static_cast<uint64_t>(blockDim) * WORKSPACE_BLOCK_SIZE_DB * 4 * PRELANCH_NUM;
        int64_t workSpaceSize = mm1OutSize + smOnlineOutSize + mm2OutSize + UpdateSize;
        workspace_tensor = at::empty({workSpaceSize}, at::device(at::kPrivateUse1).dtype(at::kByte));

        // tiling
        at::Tensor tiling_cpu_tensor =
            at::empty({static_cast<int64_t>(sizeof(FAInferTilingData))}, at::device(c10::kCPU).dtype(at::kByte));
        FAInferTilingData* tiling_cpu_ptr = reinterpret_cast<FAInferTilingData*>(tiling_cpu_tensor.data_ptr<uint8_t>());
        std::memset(tiling_cpu_ptr, 0, sizeof(FAInferTilingData));
        tiling_cpu_ptr->set_batch(static_cast<uint32_t>(batch_size));
        tiling_cpu_ptr->set_numHeads(static_cast<uint32_t>(num_heads));
        tiling_cpu_ptr->set_kvHeads(static_cast<uint32_t>(num_heads_k));
        tiling_cpu_ptr->set_embeddingSize(static_cast<uint32_t>(head_size));
        tiling_cpu_ptr->set_embeddingSizeV(static_cast<uint32_t>(head_size));
        tiling_cpu_ptr->set_numBlocks(static_cast<uint32_t>(0));
        tiling_cpu_ptr->set_blockSize(static_cast<uint32_t>(128));
        tiling_cpu_ptr->set_maxNumBlocksPerBatch(static_cast<uint32_t>(0));
        if (is_local) {
            tiling_cpu_ptr->set_windowSizeLeft(window_size_left);
            tiling_cpu_ptr->set_windowSizeRight(window_size_right);
            tiling_cpu_ptr->set_maskType(static_cast<uint32_t>(FaiKenel::MaskType::MASK_BAND));
        } else if (is_causal) {
            tiling_cpu_ptr->set_maskType(static_cast<uint32_t>(FaiKenel::MaskType::MASK_CAUSAL));
        }
        if (has_softcap) {
            tiling_cpu_ptr->set_scaleValue(2.0f * softmax_scale / softcap);
        } else {
            tiling_cpu_ptr->set_scaleValue(softmax_scale);
        }
        tiling_cpu_ptr->set_softcapValue(softcap);
        tiling_cpu_ptr->set_dropoutValue(1.0f / (1.0f - p_dropout));
        tiling_cpu_ptr->set_alibiSlopesBatchStride(alibi.batchStride);
        tiling_cpu_ptr->set_maxQSeqlen(seqlen_q);
        tiling_cpu_ptr->set_maxKvSeqlen(seqlen_k);
        tiling_cpu_ptr->set_mm1OutSize(mm1OutSize);
        tiling_cpu_ptr->set_smOnlineOutSize(smOnlineOutSize);
        tiling_cpu_ptr->set_mm2OutSize(mm2OutSize);
        tiling_cpu_ptr->set_UpdateSize(UpdateSize);
        tiling_cpu_ptr->set_workSpaceSize(workSpaceSize);
        tiling_cpu_ptr->set_pDevice(return_softmax ? static_cast<uint8_t*>(const_cast<void*>(p.data_ptr())) : nullptr);
        tiling_cpu_ptr->set_dropMaskDevice(
            has_dropout ? static_cast<uint8_t*>(const_cast<void*>(drop_mask_npu_tensor.data_ptr())) : nullptr);

        const bool fusedTask = true;
        tiling_cpu_ptr->set_fusedTask(1U);
        uint32_t totalTaskNum = 0;
        uint32_t groupSize = num_heads / num_heads_k;
        uint32_t firstBatchTaskNum = 0;
        // Fixed layout: one geometry for every batch, precomputed on Host.
        const fa_fused::TaskShape fusedShape =
            fa_fused::MakeTaskShape(seqlen_q, num_heads, num_heads_k, batch_size, blockDim, true);
        tiling_cpu_ptr->set_fusedShape(fusedShape.normQBlocks, fusedShape.normHeadTile, fusedShape.normHeadBlocks,
                                       fusedShape.normTasks, fusedShape.tailRows, fusedShape.tailHeadTile,
                                       fusedShape.tailHeadBlocks, fusedShape.totalTasks);
        for (int32_t batchIdx = 0; batchIdx < batch_size; batchIdx++) {
            uint64_t qSeqlen = seqlen_q;
            uint64_t kvSeqlen = seqlen_k;
            uint64_t curQNBlockTile = fa_split::GetQNBlockTile(qSeqlen, groupSize);
            uint64_t qNBlockNumPerGroup = (groupSize + curQNBlockTile - 1) / curQNBlockTile;
            uint64_t curQNBlockNum = qNBlockNumPerGroup * num_heads_k;
            uint64_t curQSBlockTile = fa_split::GetQSBlockTile(kvSeqlen);
            uint64_t curQSBlockNum = (qSeqlen + curQSBlockTile - 1) / curQSBlockTile;
            uint64_t curTaskNum = curQNBlockNum * curQSBlockNum;
            if (fusedTask) {
                curTaskNum = fusedShape.totalTasks;
            }
            if (batchIdx == 0) {
                tiling_cpu_ptr->set_firstBatchTaskNum(curTaskNum);
                firstBatchTaskNum = curTaskNum;
            }
            totalTaskNum += curTaskNum;
        }
        tiling_cpu_ptr->set_totalTaskNum(totalTaskNum);
        tiling_gpu_tensor = tiling_cpu_tensor.to(at::Device(at::kPrivateUse1));
        tilingDevice = static_cast<uint8_t*>(const_cast<void*>(tiling_gpu_tensor.data_ptr()));
    }

    // device ptrs
    auto qDevice = static_cast<uint8_t*>(const_cast<void*>(q.data_ptr()));
    auto kDevice = static_cast<uint8_t*>(const_cast<void*>(k.data_ptr()));
    auto vDevice = static_cast<uint8_t*>(const_cast<void*>(v.data_ptr()));
    uint8_t* qSeqDevice = nullptr;
    uint8_t* kvSeqDevice = nullptr;
    auto workspaceDevice = static_cast<uint8_t*>(const_cast<void*>(workspace_tensor.data_ptr()));
    auto oDevice = static_cast<uint8_t*>(const_cast<void*>(out.data_ptr()));
    uint8_t* blockTableDevice = nullptr; // will not be used in non-kvcahce fwd api

    // run kernel
    // Non-paged forward; the layout is carried by fwd_args.layout (BSND or BNSD).
    FwdLaunchArgs fwd_args;
    fwd_args.blockDim = blockDim;
    fwd_args.aclStream = aclStream;
    fwd_args.fftsAddr = fftsAddr;
    fwd_args.is_bf16 = is_bf16;
    fwd_args.paged_KV = false;
    fwd_args.is_causal = is_causal;
    fwd_args.is_local = is_local;
    fwd_args.flashDecodeFlag = false;
    fwd_args.has_softcap = has_softcap;
    fwd_args.return_softmax = return_softmax;
    fwd_args.has_dropout = has_dropout;
    fwd_args.layout = is_bnsd ? FaiKenel::inputLayout::BNSD : FaiKenel::inputLayout::BSND;
    fwd_args.kv_seqlen_allocated = kv_seqlen_allocated;
    fwd_args.qDevice = qDevice;
    fwd_args.kDevice = kDevice;
    fwd_args.vDevice = vDevice;
    fwd_args.kNewDevice = nullptr;
    fwd_args.vNewDevice = nullptr;
    fwd_args.maskDevice = maskDevice;
    fwd_args.blockTableDevice = blockTableDevice;
    fwd_args.oDevice = oDevice;
    fwd_args.softmaxLseDevice = softmaxLseDevice;
    fwd_args.qSeqDevice = qSeqDevice;
    fwd_args.kvSeqDevice = kvSeqDevice;
    fwd_args.workspaceDevice = workspaceDevice;
    fwd_args.tilingDevice = tilingDevice;
    fwd_args.alibiSlopesDevice = alibi.ptr;
    fa_profile::RunAiCore("ascendc_fa_infer", fwd_args.aclStream, fwd_args.blockDim,
                          {"910/FA2/fwd",
                           FA_DFX_IN({"q", q}, {"k", k}, {"v", v}, mask_gpu_tensor, {"alibi_slopes", alibi_slopes_},
                                     drop_mask_npu_tensor, {"scheduler_metadata", scheduler_metadata_}),
                           FA_DFX_OUT(out, softmaxlse),
                           FA_DFX_ATTRS({"causal", is_causal},
                                        {"window_size", fa_profile::WindowSize{window_size_left, window_size_right}},
                                        {"softmax_scale", softmax_scale}, {"softcap", softcap},
                                        {"dropout_p", p_dropout}, {"return_attn_probs", return_softmax})},
                          [fwd_args] { launch_fwd(fwd_args); });

    return {out, softmaxlse, p, rng_state};
}

template <bool SaveDropoutMask = false>
std::vector<at::Tensor> mha_varlen_fwd(
    at::Tensor& q, // total_q x num_heads x head_size, total_q := \sum_{i=0}^{b} s_i
    const at::Tensor&
        k, // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i or num_blocks x page_block_size x num_heads_k x head_size if there's a block_table.
    const at::Tensor&
        v, // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i or num_blocks x page_block_size x num_heads_k x head_size if there's a block_table.
    std::optional<at::Tensor>& out_, // total_q x num_heads x head_size, total_q := \sum_{i=0}^{b} s_i
    const at::Tensor& cu_seqlens_q,  // b+1
    const at::Tensor& cu_seqlens_k,  // b+1
    std::optional<at::Tensor>&
        seqused_k_, // b. If given, only this many elements of each batch element's keys are used.
    std::optional<const at::Tensor>& leftpad_k_, // batch_size
    std::optional<at::Tensor>& block_table_,     // batch_size x max_num_blocks_per_seq
    std::optional<at::Tensor>& alibi_slopes_,    // num_heads or b x num_heads
    int max_seqlen_q, const int max_seqlen_k, const float p_dropout, const float softmax_scale, const bool zero_tensors,
    bool is_causal, int window_size_left, int window_size_right, const float softcap, const bool return_softmax,
    std::optional<at::Generator> gen_, std::optional<at::Tensor> scheduler_metadata_)
{
    const c10::OptionalDeviceGuard device_guard(device_of(q));
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);
    uint32_t blockDim = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    at::Tensor workspace_tensor;
    at::Tensor mask_gpu_tensor;
    at::Tensor tiling_gpu_tensor;
    uint8_t* tilingDevice = nullptr;
    uint8_t* maskDevice = nullptr;

    bool is_bf16 = q.dtype() == torch::kBFloat16;
    bool is_fp16 = q.dtype() == torch::kFloat16;
    const bool paged_KV = block_table_.has_value();

    TORCH_CHECK(q.dim() == 3, "q must be 3-dimensional; got ", q.dim(), " dimensions");
    TORCH_CHECK(cu_seqlens_q.numel() > 1, "batch size must be positive");
    TORCH_CHECK(q.size(0) > 0, "total_q must be positive (q must contain at least one query token)");

    // 校验拦截不支持的模式
    TORCH_CHECK(is_bf16 || is_fp16, "NPU FlashAttention only supports Float16 or BFloat16.");
    TORCH_CHECK(!seqused_k_.has_value(), "NPU FlashAttention does not support seqused_k.");
    TORCH_CHECK(!leftpad_k_.has_value(), "NPU FlashAttention does not support leftpad_k.");
    TORCH_CHECK(p_dropout >= 0.0f && p_dropout < 1.0f, "p_dropout must be in [0.0, 1.0)");
    TORCH_CHECK(!zero_tensors, "NPU FlashAttention does not support zero_tensors.");
    TORCH_CHECK(softcap >= 0.0f, "softcap must be non-negative (0.0 disables softcap)");
    TORCH_CHECK(k.dtype() == q.dtype(), "query and key must have the same dtype");
    TORCH_CHECK(v.dtype() == q.dtype(), "query and value must have the same dtype");
    TORCH_CHECK(q.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(k.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(v.stride(-1) == 1, "Input tensor must have contiguous last dimension");

    // 可选输入，当前均不支持
    at::Tensor seqlens_k, leftpad_k, alibi_slopes, block_table;
    if (seqused_k_.has_value()) {
        seqlens_k = seqused_k_.value();
    }
    if (leftpad_k_.has_value()) {
        leftpad_k = leftpad_k_.value();
    }

    if (alibi_slopes_.has_value()) {
        alibi_slopes = alibi_slopes_.value();
    }
    if (paged_KV) {
        block_table = block_table_.value();
        TORCH_CHECK(block_table.dtype() == torch::kInt32, "block_table must have dtype int32");
        TORCH_CHECK(block_table.stride(-1) == 1, "block_table must have contiguous last dimension");
    }

    const auto sizes = q.sizes();
    int T = sizes[0];
    int num_heads = sizes[1];
    const int head_size_og = sizes[2];
    const int batch_size = cu_seqlens_q.numel() - 1;

    const int max_num_blocks_per_seq = !paged_KV ? 0 : block_table.size(1);
    const int num_blocks = !paged_KV ? 0 : k.size(0);
    const int page_block_size = !paged_KV ? 128 : k.size(1);
    const int num_heads_k = paged_KV ? k.size(2) : k.size(1);

    TORCH_CHECK(head_size_og >= 1 && head_size_og <= 256, "FlashAttention only supports head dimension in [1, 256]");
    CheckHeadCounts(num_heads, num_heads_k);

    if (!paged_KV) {
        const int total_k = k.size(0);
        CHECK_SHAPE(k, total_k, num_heads_k, head_size_og);
        CHECK_SHAPE(v, total_k, num_heads_k, head_size_og);
    } else {
        CHECK_SHAPE(k, num_blocks, page_block_size, num_heads_k, head_size_og);
        CHECK_SHAPE(v, num_blocks, page_block_size, num_heads_k, head_size_og);
        CHECK_SHAPE(block_table, batch_size, max_num_blocks_per_seq);
    }

    if (paged_KV) {
        seqlens_k =
            (cu_seqlens_k.slice(0, 1, cu_seqlens_k.size(0)) - cu_seqlens_k.slice(0, 0, cu_seqlens_k.size(0) - 1))
                .to(torch::kInt)
                .contiguous();
    }

    bool is_local = false;
    NormalizeAttentionWindow(is_causal, max_seqlen_q, max_seqlen_k, window_size_left, window_size_right, is_causal,
                             is_local);

    at::Tensor out = (out_.has_value()) ? out_.value() : torch::empty_like(q);
    auto opts = q.options().device(at::kPrivateUse1);
    auto p = torch::empty({0}, opts);
    if (return_softmax) {
        TORCH_CHECK(p_dropout > 0.0f, "return_softmax is only supported when p_dropout > 0.0");
        p = torch::zeros({batch_size, num_heads, max_seqlen_q, max_seqlen_k}, opts);
    }
    auto rng_state = torch::empty({2}, at::device(c10::kCPU).dtype(torch::kInt64));

    bool has_dropout = p_dropout > 0.0f;
    const bool fusedTask = !paged_KV;
    // Valid packed prefixes sum to batch*max only when every segment reaches
    // max. Equal Q/K lengths keep the original dense mask layout; ragged TND
    // packs each sample's Hq*Q_b rows at ceil(K_b/8) bytes per row.
    const bool uniformQ = fusedTask && static_cast<int64_t>(T) == static_cast<int64_t>(batch_size) * max_seqlen_q;
    const bool uniformK = fusedTask &&
                          static_cast<int64_t>(k.size(0)) == static_cast<int64_t>(batch_size) * max_seqlen_k &&
                          cu_seqlens_k.numel() == cu_seqlens_q.numel();
    const bool compactDropMask =
        has_dropout && fusedTask && max_seqlen_q > 0 && max_seqlen_k > 0 && !(uniformQ && uniformK);

    at::Tensor cu_seqlens_q_cpu_cache, cu_seqlens_k_cpu_cache;
    const int32_t* cu_seqlens_q_cpu_ptr = nullptr;
    const int32_t* cu_seqlens_k_cpu_ptr = nullptr;
    at::Tensor drop_mask_meta_npu_tensor;
    uint8_t* drop_mask_meta_device_ptr = nullptr;
    at::Tensor drop_mask_npu_tensor;
    if (has_dropout) {
        uint64_t num_elems;
        int64_t drop_mask_bit_num;
        if (compactDropMask) {
            TORCH_CHECK(cu_seqlens_k.numel() == cu_seqlens_q.numel(),
                        "cu_seqlens_k must have batch_size + 1 entries for compact dropout mask");
            cu_seqlens_q_cpu_cache = cu_seqlens_q.to(at::Device(at::kCPU)).to(at::kInt).contiguous();
            cu_seqlens_k_cpu_cache = cu_seqlens_k.to(at::Device(at::kCPU)).to(at::kInt).contiguous();
            cu_seqlens_q_cpu_ptr = cu_seqlens_q_cpu_cache.data_ptr<int32_t>();
            cu_seqlens_k_cpu_ptr = cu_seqlens_k_cpu_cache.data_ptr<int32_t>();
            const CompactDropMaskLayout layout =
                BuildCompactDropMaskLayout(cu_seqlens_q_cpu_ptr, cu_seqlens_k_cpu_ptr, batch_size, num_heads);
            drop_mask_meta_npu_tensor = UploadCompactDropMaskMeta(layout, q);
            drop_mask_meta_device_ptr = static_cast<uint8_t*>(const_cast<void*>(drop_mask_meta_npu_tensor.data_ptr()));
            num_elems = layout.totalElements;
            drop_mask_bit_num = static_cast<int64_t>(layout.totalBytes * 8ULL);
        } else {
            num_elems = static_cast<uint64_t>(batch_size) * num_heads * max_seqlen_q * max_seqlen_k;
            drop_mask_bit_num =
                static_cast<int64_t>(batch_size) * num_heads * max_seqlen_q * ((max_seqlen_k + 7) / 8 * 8);
        }
        at::Generator gen = gen_.has_value() ? gen_.value() : at_npu::detail::getDefaultNPUGenerator();
        std::lock_guard<std::mutex> lock(gen.mutex());
        auto [seed, offset] = gen.get<at_npu::NPUGeneratorImpl>()->philox_engine_inputs(num_elems);
        drop_mask_npu_tensor =
            at_npu::native::npu_dropout_gen_mask(torch::empty({0}, at::device(at::kPrivateUse1).dtype(at::kFloat)),
                                                 {drop_mask_bit_num}, p_dropout, seed, offset, false, false);
        uint64_t* rng_state_ptr = reinterpret_cast<uint64_t*>(const_cast<void*>(rng_state.data_ptr()));
        rng_state_ptr[0] = seed;
        rng_state_ptr[1] = offset;
    }

    bool has_softcap = (softcap > 0.0f);
    // LSE output is head-major NT: {num_heads, T} (matches v3).
    at::Tensor softmaxlse = at::empty({num_heads, T}, at::device(at::kPrivateUse1).dtype(at::kFloat)); // lse

    AlibiSlopes alibi = set_params_alibi(alibi_slopes_, batch_size, num_heads);

    if (scheduler_metadata_.has_value()) {
        auto schedMd = scheduler_metadata_.value();
        TORCH_CHECK(schedMd.dtype() == at::kByte, "scheduler_metadata must be a byte tensor");
        TORCH_CHECK(schedMd.is_contiguous(), "scheduler_metadata must be contiguous");
        TORCH_CHECK(schedMd.device().type() == at::kPrivateUse1, "scheduler_metadata must be an NPU tensor");
        // is_causal/is_local above were normalized with the declared max
        // seqlens, identical to what get_scheduler_metadata derived; the
        // metadata must have been created with matching causal / window_size /
        // softcap / softmax_scale arguments.
        const bool hasMask = is_causal || is_local;
        TORCH_CHECK(static_cast<uint64_t>(schedMd.nbytes()) == fa_metadata::MetadataBytes(hasMask),
                    "scheduler_metadata buffer size must exactly match this call's "
                    "causal/window-derived layout");
        auto metaBase = static_cast<uint8_t*>(schedMd.data_ptr());
        tilingDevice = metaBase + fa_metadata::TilingOffset(hasMask);
        if (hasMask) {
            mask_gpu_tensor = MakeDeviceTriuMask();
            maskDevice = static_cast<uint8_t*>(mask_gpu_tensor.data_ptr());
        }
        workspace_tensor = at::empty({static_cast<int64_t>(fa_metadata::WorkSpaceSize(blockDim))},
                                     at::device(at::kPrivateUse1).dtype(at::kByte));
        // Dropout pointers and the physical page-table row width are only
        // available at forward time; patch them after AICPU metadata creation.
        PatchTilingRuntimeFields(
            schedMd, fa_metadata::TilingOffset(hasMask), 1.0f / (1.0f - p_dropout),
            return_softmax ? static_cast<uint8_t*>(const_cast<void*>(p.data_ptr())) : nullptr,
            has_dropout ? static_cast<uint8_t*>(const_cast<void*>(drop_mask_npu_tensor.data_ptr())) : nullptr,
            paged_KV ? std::optional<uint32_t>(static_cast<uint32_t>(max_num_blocks_per_seq)) : std::nullopt,
            drop_mask_meta_device_ptr, compactDropMask ? 1U : 0U);
    } else {
        at::Tensor tiling_cpu_tensor =
            at::empty({static_cast<int64_t>(sizeof(FAInferTilingData))}, at::device(c10::kCPU).dtype(at::kByte));
        FAInferTilingData* tiling_cpu_ptr = reinterpret_cast<FAInferTilingData*>(tiling_cpu_tensor.data_ptr<uint8_t>());
        std::memset(tiling_cpu_ptr, 0, sizeof(FAInferTilingData));
        tiling_cpu_ptr->set_batch(static_cast<uint32_t>(batch_size));
        tiling_cpu_ptr->set_numHeads(static_cast<uint32_t>(num_heads));
        tiling_cpu_ptr->set_kvHeads(static_cast<uint32_t>(num_heads_k));
        tiling_cpu_ptr->set_embeddingSize(static_cast<uint32_t>(head_size_og));
        tiling_cpu_ptr->set_embeddingSizeV(static_cast<uint32_t>(head_size_og));
        tiling_cpu_ptr->set_numBlocks(static_cast<uint32_t>(num_blocks));
        tiling_cpu_ptr->set_blockSize(static_cast<uint32_t>(page_block_size));
        tiling_cpu_ptr->set_maxNumBlocksPerBatch(static_cast<uint32_t>(max_num_blocks_per_seq));
        if (is_local) {
            tiling_cpu_ptr->set_windowSizeLeft(window_size_left);
            tiling_cpu_ptr->set_windowSizeRight(window_size_right);
            tiling_cpu_ptr->set_maskType(static_cast<uint32_t>(FaiKenel::MaskType::MASK_BAND));
        } else if (is_causal) {
            tiling_cpu_ptr->set_maskType(static_cast<uint32_t>(FaiKenel::MaskType::MASK_CAUSAL));
        }
        if (has_softcap) {
            tiling_cpu_ptr->set_scaleValue(2.0f * softmax_scale / softcap);
        } else {
            tiling_cpu_ptr->set_scaleValue(softmax_scale);
        }
        tiling_cpu_ptr->set_softcapValue(softcap);
        tiling_cpu_ptr->set_dropoutValue(1.0f / (1.0f - p_dropout));
        tiling_cpu_ptr->set_alibiSlopesBatchStride(alibi.batchStride);
        tiling_cpu_ptr->set_maxQSeqlen(max_seqlen_q);
        tiling_cpu_ptr->set_maxKvSeqlen(max_seqlen_k);
        tiling_cpu_ptr->set_pDevice(return_softmax ? static_cast<uint8_t*>(const_cast<void*>(p.data_ptr())) : nullptr);
        tiling_cpu_ptr->set_dropMaskDevice(
            has_dropout ? static_cast<uint8_t*>(const_cast<void*>(drop_mask_npu_tensor.data_ptr())) : nullptr);
        tiling_cpu_ptr->set_dropMaskMetaDevice(drop_mask_meta_device_ptr);
        tiling_cpu_ptr->set_dropMaskCompact(compactDropMask ? 1U : 0U);

        uint64_t WORKSPACE_BLOCK_SIZE_DB =
            static_cast<uint64_t>(fa_split::Q_TILE_CEIL) * 512; // 工作空间块大小 ，每次计算128 * 512
        uint64_t PRELANCH_NUM = 3;

        uint64_t mm1OutSize = static_cast<uint64_t>(blockDim) * WORKSPACE_BLOCK_SIZE_DB * 4 * PRELANCH_NUM;
        uint64_t smOnlineOutSize = static_cast<uint64_t>(blockDim) * WORKSPACE_BLOCK_SIZE_DB * 2 * PRELANCH_NUM;
        uint64_t mm2OutSize = static_cast<uint64_t>(blockDim) * WORKSPACE_BLOCK_SIZE_DB * 4 * PRELANCH_NUM;
        uint64_t UpdateSize = static_cast<uint64_t>(blockDim) * WORKSPACE_BLOCK_SIZE_DB * 4 * PRELANCH_NUM;
        int64_t workSpaceSize = mm1OutSize + smOnlineOutSize + mm2OutSize + UpdateSize;

        workspace_tensor = at::empty({workSpaceSize}, at::device(at::kPrivateUse1).dtype(at::kByte));
        tiling_cpu_ptr->set_mm1OutSize(mm1OutSize);
        tiling_cpu_ptr->set_smOnlineOutSize(smOnlineOutSize);
        tiling_cpu_ptr->set_mm2OutSize(mm2OutSize);
        tiling_cpu_ptr->set_UpdateSize(UpdateSize);
        tiling_cpu_ptr->set_workSpaceSize(workSpaceSize);

        tiling_cpu_ptr->set_fusedTask(fusedTask ? 1U : 0U);
        if (uniformQ) {
            const uint32_t tasksPerBatch =
                fa_fused::MakeTaskShape(max_seqlen_q, num_heads, num_heads_k, batch_size, blockDim, false).totalTasks;
            tiling_cpu_ptr->set_firstBatchTaskNum(tasksPerBatch);
            tiling_cpu_ptr->set_totalTaskNum(tasksPerBatch * batch_size);
        } else {
            // Always read current Q lengths: pointer identity or unchanged tensor
            // shape does not guarantee that the sequence lengths are unchanged.
            if (cu_seqlens_q_cpu_ptr == nullptr) {
                cu_seqlens_q_cpu_cache = cu_seqlens_q.to(at::Device(at::kCPU));
                cu_seqlens_q_cpu_ptr = cu_seqlens_q_cpu_cache.data_ptr<int32_t>();
            }
            const int32_t* cu_seqlens_q_cpu = cu_seqlens_q_cpu_ptr;
            const int32_t* cu_seqlens_k_cpu = nullptr;
            if (!fusedTask) {
                if (cu_seqlens_k_cpu_ptr == nullptr) {
                    cu_seqlens_k_cpu_cache = cu_seqlens_k.to(at::Device(at::kCPU));
                    cu_seqlens_k_cpu_ptr = cu_seqlens_k_cpu_cache.data_ptr<int32_t>();
                }
                cu_seqlens_k_cpu = cu_seqlens_k_cpu_ptr;
            }
            uint32_t totalTaskNum = 0;
            const uint32_t groupSize = num_heads / num_heads_k;
            for (int32_t batchIdx = 0; batchIdx < batch_size; batchIdx++) {
                const uint32_t qSeqlen =
                    static_cast<uint32_t>(cu_seqlens_q_cpu[batchIdx + 1] - cu_seqlens_q_cpu[batchIdx]);
                uint32_t curTaskNum;
                if (fusedTask) {
                    // Grouped task geometry depends only on Q, not on KV lengths.
                    curTaskNum = fa_fused::MakeTaskShape(qSeqlen, num_heads, num_heads_k, batch_size, blockDim, false)
                                     .totalTasks;
                } else {
                    const uint32_t kvSeqlen =
                        static_cast<uint32_t>(cu_seqlens_k_cpu[batchIdx + 1] - cu_seqlens_k_cpu[batchIdx]);
                    const uint32_t curQNBlockTile = fa_split::GetQNBlockTile(qSeqlen, groupSize);
                    const uint32_t qNBlockNumPerGroup = (groupSize + curQNBlockTile - 1) / curQNBlockTile;
                    const uint32_t curQSBlockTile = fa_split::GetQSBlockTile(kvSeqlen);
                    const uint32_t curQSBlockNum = (qSeqlen + curQSBlockTile - 1) / curQSBlockTile;
                    curTaskNum = qNBlockNumPerGroup * num_heads_k * curQSBlockNum;
                }
                if (batchIdx == 0) {
                    tiling_cpu_ptr->set_firstBatchTaskNum(curTaskNum);
                }
                totalTaskNum += curTaskNum;
            }
            tiling_cpu_ptr->set_totalTaskNum(totalTaskNum);
        }
        if (fusedTask && !has_dropout && !return_softmax) {
            tiling_gpu_tensor = GetCachedVarlenTiling(tiling_cpu_tensor);
        } else {
            tiling_gpu_tensor = tiling_cpu_tensor.to(at::Device(at::kPrivateUse1));
        }
        tilingDevice = static_cast<uint8_t*>(const_cast<void*>(tiling_gpu_tensor.data_ptr()));

        // attention mask
        if (is_causal || is_local) {
            mask_gpu_tensor = MakeDeviceTriuMask();
            maskDevice = static_cast<uint8_t*>(const_cast<void*>(mask_gpu_tensor.data_ptr()));
        }
    }

    uint64_t fftsAddr{0};
    uint32_t fftsLen{0};
    rtError_t error = rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
    auto qDevice = static_cast<uint8_t*>(const_cast<void*>(q.data_ptr()));
    auto kDevice = static_cast<uint8_t*>(const_cast<void*>(k.data_ptr()));
    auto vDevice = static_cast<uint8_t*>(const_cast<void*>(v.data_ptr()));

    uint8_t* blockTableDevice = nullptr;
    if (paged_KV) {
        blockTableDevice = static_cast<uint8_t*>(const_cast<void*>(block_table.data_ptr()));
    }

    auto oDevice = static_cast<uint8_t*>(const_cast<void*>(out.data_ptr()));
    auto qSeqDevice = static_cast<uint8_t*>(const_cast<void*>(cu_seqlens_q.data_ptr()));
    auto kvSeqDevice =
        static_cast<uint8_t*>(const_cast<void*>(paged_KV ? seqlens_k.data_ptr() : cu_seqlens_k.data_ptr()));
    auto workspaceDevice = static_cast<uint8_t*>(const_cast<void*>(workspace_tensor.data_ptr()));
    auto softmaxLseDevice = static_cast<uint8_t*>(const_cast<void*>(softmaxlse.data_ptr()));

    // TND forward (varlen-packed Q/K/V); no flash-decode in the varlen path.
    FwdLaunchArgs fwd_args;
    fwd_args.blockDim = blockDim;
    fwd_args.aclStream = aclStream;
    fwd_args.fftsAddr = fftsAddr;
    fwd_args.is_bf16 = is_bf16;
    fwd_args.paged_KV = paged_KV;
    fwd_args.is_causal = is_causal;
    fwd_args.is_local = is_local;
    fwd_args.flashDecodeFlag = false;
    fwd_args.has_softcap = has_softcap;
    fwd_args.return_softmax = return_softmax;
    fwd_args.has_dropout = has_dropout;
    fwd_args.layout = FaiKenel::inputLayout::TND;
    fwd_args.qDevice = qDevice;
    fwd_args.kDevice = kDevice;
    fwd_args.vDevice = vDevice;
    fwd_args.kNewDevice = nullptr;
    fwd_args.vNewDevice = nullptr;
    fwd_args.maskDevice = maskDevice;
    fwd_args.blockTableDevice = blockTableDevice;
    fwd_args.oDevice = oDevice;
    fwd_args.softmaxLseDevice = softmaxLseDevice;
    fwd_args.qSeqDevice = qSeqDevice;
    fwd_args.kvSeqDevice = kvSeqDevice;
    fwd_args.workspaceDevice = workspaceDevice;
    fwd_args.tilingDevice = tilingDevice;
    fwd_args.alibiSlopesDevice = alibi.ptr;
    fa_profile::RunAiCore(
        "ascendc_fa_infer", fwd_args.aclStream, fwd_args.blockDim,
        {"910/FA2/varlen_fwd",
         FA_DFX_IN({"q", q}, {"k", k}, {"v", v}, mask_gpu_tensor, {"block_table", block_table},
                   {"cu_seqlens_q", cu_seqlens_q},
                   {paged_KV && seqused_k_ ? "seqused_k" : "cu_seqlens_k", paged_KV ? &seqlens_k : &cu_seqlens_k,
                    paged_KV && !seqused_k_ ? "seqlens_k" : nullptr},
                   {"alibi_slopes", alibi_slopes_}, drop_mask_npu_tensor, {"scheduler_metadata", scheduler_metadata_}),
         FA_DFX_OUT(out, softmaxlse),
         FA_DFX_ATTRS(
             {"causal", is_causal}, {"window_size", fa_profile::WindowSize{window_size_left, window_size_right}},
             {"softmax_scale", softmax_scale}, {"softcap", softcap}, {"dropout_p", p_dropout},
             {"return_attn_probs", return_softmax}, {"max_seqlen_q", max_seqlen_q}, {"max_seqlen_k", max_seqlen_k})},
        [fwd_args] { launch_fwd(fwd_args); });

    if constexpr (SaveDropoutMask) {
        return {out, softmaxlse, p, rng_state, drop_mask_npu_tensor};
    }
    return {out, softmaxlse, p, rng_state};
}

std::vector<at::Tensor>
mha_varlen_bwd(const at::Tensor& dout,         // total_q x num_heads x head_size
               const at::Tensor& q,            // total_q x num_heads x head_size, total_q := \sum_{i=0}^{b} s_i
               const at::Tensor& k,            // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i
               const at::Tensor& v,            // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i
               const at::Tensor& out,          // total_q x num_heads x head_size
               const at::Tensor& softmax_lse,  // h x total_q   softmax logsumexp
               std::optional<at::Tensor>& dq_, // total_q x num_heads x head_size, total_q := \sum_{i=0}^{b} s_i
               std::optional<at::Tensor>& dk_, // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i
               std::optional<at::Tensor>& dv_, // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i
               const at::Tensor& cu_seqlens_q, // b+1
               const at::Tensor& cu_seqlens_k, // b+1
               std::optional<at::Tensor>& alibi_slopes_, // num_heads or b x num_heads
               const int max_seqlen_q,
               const int max_seqlen_k, // max sequence length to choose the kernel
               const float p_dropout,  // probability to drop
               const float softmax_scale, const bool zero_tensors, const bool is_causal, int window_size_left,
               int window_size_right, const float softcap, const bool deterministic, std::optional<at::Generator> gen_,
               std::optional<at::Tensor>& rng_state, bool return_softmax_d,
               const std::optional<at::Tensor>& savedDropMask = std::nullopt)
{
    const c10::OptionalDeviceGuard device_guard(device_of(q));
    const auto bwdStream = c10_npu::getCurrentNPUStream();
    const auto aclStream = bwdStream.stream(false);
    uint32_t blockDim = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();

    // input/output tensor
    const auto& seqlens_q = cu_seqlens_q;
    const auto& seqlens_k = cu_seqlens_k;
    at::Tensor dq, dk, dv;

    // Allocate directly in packed ND for ordinary eager gradients.
    const bool nativeAllocation =
        !return_softmax_d && deterministic && !at::GradMode::is_enabled() && !c10::impl::dispatch_mode_enabled();
    const auto newGradient = [nativeAllocation](const at::Tensor& input) {
        if (nativeAllocation && input.device().type() == at::kPrivateUse1 && input.is_contiguous() &&
            !input.unsafeGetTensorImpl()->is_python_dispatch() &&
            at_npu::native::get_npu_format(input) == ACL_FORMAT_ND) {
            return at::empty(input.sizes(), input.options());
        }
        return torch::empty_like(input);
    };

    if (dq_.has_value()) {
        dq = dq_.value();
    } else {
        dq = newGradient(q);
    }
    if (dk_.has_value()) {
        dk = dk_.value();
    } else {
        dk = newGradient(k);
    }
    if (dv_.has_value()) {
        dv = dv_.value();
    } else {
        dv = newGradient(v);
    }

    // parse shape args
    auto qsizes = q.sizes();
    auto ksizes = k.sizes();
    auto vsizes = v.sizes();
    auto dout_sizes = dout.sizes();
    auto out_sizes = out.sizes();
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && dout.dim() == 3 && out.dim() == 3,
                "mha_varlen_bwd: q/k/v/dout/out must be 3-D (TND)");
    TORCH_CHECK(dout_sizes == out_sizes, "mha_varlen_bwd: out and dout must have the same shape");
    TORCH_CHECK(dq.sizes() == qsizes && dk.sizes() == ksizes && dv.sizes() == vsizes,
                "mha_varlen_bwd: dq/dk/dv must match q/k/v shapes");
    const auto dtype = q.scalar_type();
    TORCH_CHECK((dtype == at::kHalf || dtype == at::kBFloat16) && k.scalar_type() == dtype &&
                    v.scalar_type() == dtype && dout.scalar_type() == dtype && out.scalar_type() == dtype &&
                    dq.scalar_type() == dtype && dk.scalar_type() == dtype && dv.scalar_type() == dtype,
                "mha_varlen_bwd: q, k, v, out, dout, dq, dk and dv must share an FP16 or BF16 dtype");
    const bool is_bf16 = dtype == at::kBFloat16;

    uint32_t nheads = qsizes[1];
    uint32_t nheads_k = ksizes[1];
    uint32_t headdim = qsizes[2];
    uint32_t v_headdim = vsizes[2];
    uint32_t dout_headdim = static_cast<uint32_t>(dout_sizes[2]);
    // FAG kernel specializations top out at Aligned512.
    TORCH_CHECK(nheads > 0 && nheads_k > 0, "mha_varlen_bwd: number of Q/KV heads must be positive");
    TORCH_CHECK(nheads % nheads_k == 0,
                "mha_varlen_bwd: number of heads in key/value must divide number of heads in query");
    TORCH_CHECK(headdim == static_cast<uint32_t>(ksizes[2]) && headdim == v_headdim && headdim == dout_headdim,
                "mha_varlen_bwd: q/k/v/dout must share the same headdim (unequal headdim is not supported)");
    TORCH_CHECK(headdim > 0 && headdim <= 512, "mha_varlen_bwd: headdim must be in (0, 512].");
    // Deterministic workspace accumulation does not cover D=512 K-tiling; disallow headdim > 256 when enabled.
    TORCH_CHECK(!(deterministic && headdim > 256),
                "mha_varlen_bwd: deterministic backward does not support headdim > 256");
    TORCH_CHECK(qsizes == dout_sizes, "mha_varlen_bwd: q and dout must have the same shape");
    TORCH_CHECK(ksizes == vsizes, "mha_varlen_bwd: k and v must have the same shape");
    TORCH_CHECK(static_cast<uint32_t>(vsizes[1]) == nheads_k, "mha_varlen_bwd: v nheads_k must match k");

    int local_window_size_left = window_size_left;
    int local_window_size_right = window_size_right;
    bool local_is_causal = false;
    bool is_local = false;
    NormalizeAttentionWindow(is_causal, max_seqlen_q, max_seqlen_k, local_window_size_left, local_window_size_right,
                             local_is_causal, is_local);

    AlibiSlopes alibi = set_params_alibi(alibi_slopes_, seqlens_q.numel() - 1, qsizes[1]);
    bool has_alibi = alibi.ptr != nullptr;
    const bool has_softcap = softcap > 0.0f;
    const bool has_dropout = p_dropout > 0.0f;
    const bool requires_general_dropout =
        has_dropout && (has_softcap || has_alibi || max_seqlen_q <= 0 || max_seqlen_k <= 0);

    // Valid packed prefixes start at zero, end at tensor total, and each
    // segment is <= max_seqlen. If total == batch*max, every segment must
    // equal max. This proves equality without reading or caching device data.
    const int64_t bwdBatch = seqlens_q.numel() - 1;
    const bool uniformQ = bwdBatch > 0 && max_seqlen_q > 0 && qsizes[0] == bwdBatch * max_seqlen_q;
    const bool uniformK = bwdBatch > 0 && max_seqlen_k > 0 && ksizes[0] == bwdBatch * max_seqlen_k &&
                          seqlens_k.numel() == seqlens_q.numel();
    const bool uniformEqualPrefixes = uniformQ && uniformK && max_seqlen_q == max_seqlen_k;
    const bool compactDropMask =
        has_dropout && bwdBatch > 0 && max_seqlen_q > 0 && max_seqlen_k > 0 && !(uniformQ && uniformK);
    CompactDropMaskLayout compactLayout;
    if (compactDropMask) {
        TORCH_CHECK(seqlens_k.numel() == seqlens_q.numel(),
                    "cu_seqlens_k must have batch_size + 1 entries for compact dropout mask");
        auto cu_q_cpu = seqlens_q.to(at::Device(at::kCPU)).to(at::kInt).contiguous();
        auto cu_k_cpu = seqlens_k.to(at::Device(at::kCPU)).to(at::kInt).contiguous();
        compactLayout = BuildCompactDropMaskLayout(static_cast<const int32_t*>(cu_q_cpu.data_ptr()),
                                                   static_cast<const int32_t*>(cu_k_cpu.data_ptr()), bwdBatch, nheads);
    }
    // The causal kernel requires matching Q and K prefixes. Check tensor identity
    // and uniform lengths before comparing prefix values.
    const bool unequalCausalPrefixes =
        local_is_causal && (qsizes[0] != ksizes[0] ||
                            (!uniformEqualPrefixes && !seqlens_q.is_same(seqlens_k) && !seqlens_q.equal(seqlens_k)));
    const bool supportedOptDim =
        headdim == 128 || ((deterministic || has_dropout) && headdim <= 256 && headdim % 64 == 0);
    const auto makeSoftmaxD = [&] {
        const auto options = q.options().dtype(at::kFloat);
        if (qsizes[0] == 0 || ksizes[0] == 0) {
            return at::zeros({bwdBatch, nheads, max_seqlen_q}, options);
        }
        const auto packed = (out.to(at::kFloat) * dout.to(at::kFloat)).sum(-1);
        if (uniformQ) {
            return packed.view({bwdBatch, max_seqlen_q, nheads}).transpose(1, 2).contiguous();
        }
        const auto offsets = seqlens_q.to(q.device(), at::kLong);
        const auto positions =
            offsets.narrow(0, 0, bwdBatch).unsqueeze(1) + at::arange(max_seqlen_q, options.dtype(at::kLong));
        const auto valid = positions.lt(offsets.narrow(0, 1, bwdBatch).unsqueeze(1));
        return packed.index_select(0, positions.clamp(0, qsizes[0] - 1).flatten())
            .view({bwdBatch, max_seqlen_q, nheads})
            .masked_fill(valid.logical_not().unsqueeze(-1), 0)
            .transpose(1, 2)
            .contiguous();
    };
    if (is_local || requires_general_dropout || !supportedOptDim || unequalCausalPrefixes) {
        auto result = launch_fag_general(
            dout, q, k, v, out, softmax_lse, dq, dk, dv, seqlens_q, seqlens_k, max_seqlen_q, max_seqlen_k,
            softmax_scale, softcap, local_is_causal, local_window_size_left, local_window_size_right, deterministic,
            p_dropout, rng_state, alibi.ptr, alibi.batchStride, fa_profile::Tensor(alibi_slopes_), savedDropMask);
        if (return_softmax_d) {
            result[3] = makeSoftmaxD();
        } else {
            result.resize(3);
        }
        return result;
    }

    auto makeResult = [&] {
        if (!return_softmax_d) {
            return std::vector<at::Tensor>{dq, dk, dv};
        }
        return std::vector<at::Tensor>{dq, dk, dv, makeSoftmaxD()};
    };
    if (qsizes[0] == 0 || ksizes[0] == 0) {
        dq.zero_();
        dk.zero_();
        dv.zero_();
        return makeResult();
    }

    const bool useTinyDet = deterministic && !has_dropout && is_bf16 && headdim == 128 && uniformEqualPrefixes &&
                            max_seqlen_q <= 4 && nheads == nheads_k && nheads % 8 == 0 && softcap <= 0.0f &&
                            !has_alibi && q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                            dout.is_contiguous() && out.is_contiguous() && dq.is_contiguous() && dk.is_contiguous() &&
                            dv.is_contiguous() && out.device() == q.device() && softmax_lse.device() == q.device() &&
                            softmax_lse.scalar_type() == at::kFloat && softmax_lse.is_contiguous() &&
                            softmax_lse.dim() == 2 && softmax_lse.size(0) == nheads && softmax_lse.size(1) == qsizes[0];
    if (useTinyDet) {
        const auto blocks = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
        const auto batch = static_cast<uint32_t>(bwdBatch);
        const auto rows = static_cast<uint32_t>(max_seqlen_q);
        auto launch = [=] {
            auto qPtr = static_cast<uint8_t*>(q.data_ptr());
            auto kPtr = static_cast<uint8_t*>(k.data_ptr());
            auto vPtr = static_cast<uint8_t*>(v.data_ptr());
            auto doutPtr = static_cast<uint8_t*>(dout.data_ptr());
            auto outPtr = static_cast<uint8_t*>(out.data_ptr());
            auto lsePtr = static_cast<uint8_t*>(softmax_lse.data_ptr());
            auto dqPtr = static_cast<uint8_t*>(dq.data_ptr());
            auto dkPtr = static_cast<uint8_t*>(dk.data_ptr());
            auto dvPtr = static_cast<uint8_t*>(dv.data_ptr());
            launch_varlen_bwd_tiny_det(blocks, aclStream, local_is_causal, qPtr, kPtr, vPtr, doutPtr, outPtr, lsePtr,
                                       dqPtr, dkPtr, dvPtr, rows, nheads, batch, softmax_scale);
        };
        fa_profile::RunAiCore(
            "ascendc_fag_varlen_tiny_det", aclStream, blocks,
            {"910/FA2/FAGVarlenTinyDet",
             FA_DFX_IN({"q", q}, {"k", k}, {"v", v}, {"dout", dout}, {"out", out}, {"softmax_lse", softmax_lse}),
             FA_DFX_OUT(dq, dk, dv),
             FA_DFX_ATTRS({"batch_size", batch}, {"seqlen", rows}, {"num_heads", nheads},
                          {"softmax_scale", softmax_scale}, {"causal", local_is_causal})},
            launch);
        return makeResult();
    }

    // tiling args set
    FAGTiling::FAGInfo fagInfo;
    int64_t sum_of_list = qsizes[0];
    fagInfo.seqQShapeSize = cu_seqlens_q.sizes()[0] - 1;
    fagInfo.isDeterministic = deterministic;
    // Positive K sequences guarantee a first dQ write for every packed query.
    // Positive Q sequences independently guarantee the dK/dV writes.
    fagInfo.writeFirstDq = deterministic && (local_is_causal || uniformK);
    fagInfo.writeFirstDkv = deterministic && (local_is_causal || uniformQ);
    // Each KV tile has one Q tile from one head. At unit scale the cube
    // can write the final output type without an FP32 staging buffer.
    fagInfo.directDkv = deterministic && uniformQ && nheads == nheads_k && max_seqlen_q <= 128 &&
                        softmax_scale == 1.0f && softcap <= 0.0f;
    // Fuse the gradient scale into dS before its BF16 cast so the cube can write dQ directly.
    fagInfo.directDq = deterministic && is_bf16 && fagInfo.writeFirstDq && max_seqlen_q <= 512 && max_seqlen_k <= 512 &&
                       softcap <= 0.0f && softmax_scale >= 0.015625f && softmax_scale <= 4.0f;
    const auto headGroups = bwdBatch * nheads;
    const uint64_t dqBytes = q.numel() * sizeof(float);
    const bool balanceWide = !local_is_causal && headdim == 256 && max_seqlen_q >= 4096;
    fagInfo.balanceFull = deterministic && !fagInfo.directDq &&
                          (local_is_causal ? uniformEqualPrefixes : uniformQ && uniformK) && max_seqlen_q >= 512 &&
                          max_seqlen_k >= 512 && headGroups >= blockDim && headGroups < 2 * blockDim &&
                          dqBytes <= 128 * 1024 * 1024 && (headdim <= 128 || max_seqlen_q < 1024 || balanceWide);
    fagInfo.planCausalCuts =
        local_is_causal && uniformEqualPrefixes && headdim == 128 && nheads > nheads_k && max_seqlen_q >= 4096;
    // Use headwise dQ reduction for balanced dense BF16 GQA with uniform prefixes.
    fagInfo.planDenseCuts = !has_dropout && !local_is_causal && is_bf16 && uniformQ && uniformK && headdim == 128 &&
                            nheads > nheads_k && max_seqlen_q >= 2048 && max_seqlen_q < 4096;
    fagInfo.queryShape_0 = sum_of_list;
    fagInfo.keyShape_0 = ksizes[0];
    fagInfo.queryShape_1 = nheads;
    fagInfo.keyShape_1 = nheads_k;
    fagInfo.queryShape_2 = headdim;
    if (has_softcap) {
        fagInfo.scaleValue = softmax_scale / softcap;
    } else {
        fagInfo.scaleValue = softmax_scale;
    }
    fagInfo.softcapValue = softcap;
    fagInfo.alibiSlopesBatchStride = alibi.batchStride;
    fagInfo.dropMaskMaxQ = has_dropout ? max_seqlen_q : 0;
    fagInfo.dropMaskRowBytes = has_dropout ? (static_cast<int64_t>(max_seqlen_k) + 7) / 8 : 0;
    fagInfo.dropoutScale = has_dropout ? 1.0f / (1.0f - p_dropout) : 1.0f;
    auto tilingKey = std::make_tuple(
        q.get_device(), bwdStream.id(), fagInfo.seqQShapeSize, sum_of_list, ksizes[0], nheads, nheads_k, headdim,
        softmax_scale, softcap, alibi.batchStride, blockDim, deterministic, fagInfo.writeFirstDq, fagInfo.writeFirstDkv,
        fagInfo.directDkv, fagInfo.balanceFull, fagInfo.planCausalCuts, fagInfo.planDenseCuts, fagInfo.directDq,
        fagInfo.dropMaskMaxQ, fagInfo.dropMaskRowBytes, fagInfo.dropoutScale, compactDropMask);
    struct BwdTilingEntry {
        decltype(tilingKey) key;
        at::Tensor tensor;
        uint64_t workspace;
    };
    static thread_local std::deque<BwdTilingEntry> bwdTilingCache;
    at::Tensor tiling_gpu_tensor;
    uint64_t workspaceSize = 0;
    for (auto entry = bwdTilingCache.rbegin(); entry != bwdTilingCache.rend(); ++entry) {
        if (entry->key == tilingKey) {
            tiling_gpu_tensor = entry->tensor;
            workspaceSize = entry->workspace;
            break;
        }
    }
    if (!tiling_gpu_tensor.defined()) {
        constexpr auto tilingSize = sizeof(FAGv2TilingData);
        auto tiling_cpu_tensor = at::empty({tilingSize}, at::device(c10::kCPU).dtype(at::kByte));
        FAGTiling::GetFATilingParam(fagInfo, blockDim,
                                    reinterpret_cast<int64_t*>(tiling_cpu_tensor.data_ptr<uint8_t>()), workspaceSize);
        auto* tilingHost = reinterpret_cast<FAGv2TilingData*>(tiling_cpu_tensor.data_ptr<uint8_t>());
        tilingHost->dropMaskCompact = compactDropMask ? 1U : 0U;
        tilingHost->dropMaskMetaOffset = workspaceSize;
        tiling_gpu_tensor = tiling_cpu_tensor.to(q.device());
        // Each immutable entry is initialized and consumed on its keyed stream.
        // Dynamic prefixes are still read by every kernel invocation.
        if (bwdTilingCache.size() == 32)
            bwdTilingCache.pop_front();
        bwdTilingCache.push_back({tilingKey, tiling_gpu_tensor, workspaceSize});
    }

    // alloc workspace
    const auto workspaceOptions = at::device(at::kPrivateUse1).dtype(at::kByte);
    const uint64_t metaBytes =
        compactDropMask ? static_cast<uint64_t>(compactLayout.meta.size() * sizeof(DropMaskBatchMeta)) : 0ULL;
    at::Tensor workspace_tensor = at::empty({static_cast<int64_t>(workspaceSize + metaBytes)}, workspaceOptions);
    if (compactDropMask && metaBytes > 0) {
        auto metaCpu = CompactDropMaskMetaCpu(compactLayout);
        workspace_tensor.narrow(0, static_cast<int64_t>(workspaceSize), static_cast<int64_t>(metaBytes)).copy_(metaCpu);
    }

    // alloc custom attn_mask
    at::Tensor mask_gpu_tensor;
    if (local_is_causal) {
        mask_gpu_tensor = MakeDeviceTriuMask(bwdStream.device_index());
    }
    const auto device = q.device();
    const at::Tensor seqlenq_gpu_tensor = seqlens_q.device() == device ? seqlens_q : seqlens_q.to(device);
    const at::Tensor seqlenk_gpu_tensor = seqlens_k.device() == device ? seqlens_k : seqlens_k.to(device);

    at::Tensor softmax_lse_kernel = softmax_lse;
    TORCH_CHECK(softmax_lse.dim() == 2, "mha_varlen_bwd: softmax_lse for TND must be a 2D tensor.");
    const int64_t total_q = qsizes[0];
    TORCH_CHECK(softmax_lse.size(0) == nheads && softmax_lse.size(1) == total_q,
                "mha_varlen_bwd: softmax_lse must be NT (nheads, total_q) in TND mode.");
    if (!softmax_lse.is_contiguous()) {
        softmax_lse_kernel = softmax_lse.contiguous();
    }

    uint64_t fftsAddr{0};
    uint32_t fftsLen{0};
    rtError_t error = rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
    // The optimized kernel uses packed token/head strides. QKV-packed calls
    // can supply strided input and gradient views even when D is aligned.
    const auto qPacked = q.is_contiguous() ? q : q.contiguous();
    const auto kPacked = k.is_contiguous() ? k : k.contiguous();
    const auto vPacked = v.is_contiguous() ? v : v.contiguous();
    const auto outPacked = out.is_contiguous() ? out : out.contiguous();
    const auto doutPacked = dout.is_contiguous() ? dout : dout.contiguous();
    auto dqPacked = dq.is_contiguous() ? dq : at::empty(dq.sizes(), dq.options());
    auto dkPacked = dk.is_contiguous() ? dk : at::empty(dk.sizes(), dk.options());
    auto dvPacked = dv.is_contiguous() ? dv : at::empty(dv.sizes(), dv.options());
    auto devicePtr = [](const at::Tensor& tensor) { return static_cast<uint8_t*>(tensor.data_ptr()); };
    auto qDevice = devicePtr(qPacked);
    auto kDevice = devicePtr(kPacked);
    auto vDevice = devicePtr(vPacked);
    auto outDevice = devicePtr(outPacked);
    auto dOutDevice = devicePtr(doutPacked);
    auto attenMaskDevice = local_is_causal ? devicePtr(mask_gpu_tensor) : nullptr;
    auto cuSeqQlenDevice = devicePtr(seqlenq_gpu_tensor);
    auto cuSeqKvlenDevice = devicePtr(seqlenk_gpu_tensor);
    auto softMaxLseDevice = devicePtr(softmax_lse_kernel);
    auto workspaceDevice = devicePtr(workspace_tensor);
    auto tilingDevice = devicePtr(tiling_gpu_tensor);
    auto dqDevice = devicePtr(dqPacked);
    auto dkDevice = devicePtr(dkPacked);
    auto dvDevice = devicePtr(dvPacked);

    at::Tensor drop_mask_npu_tensor;
    if (has_dropout) {
        const int64_t expectedMaskBytes = compactDropMask
                                              ? static_cast<int64_t>(compactLayout.totalBytes)
                                              : bwdBatch * nheads * fagInfo.dropMaskMaxQ * fagInfo.dropMaskRowBytes;
        if (savedDropMask.has_value()) {
            const auto& mask = *savedDropMask;
            TORCH_CHECK(mask.device() == q.device() && mask.scalar_type() == at::kByte && mask.is_contiguous() &&
                            mask.numel() >= expectedMaskBytes,
                        "mha_varlen_bwd: invalid saved dropout mask");
            drop_mask_npu_tensor = mask;
        } else if (compactDropMask) {
            drop_mask_npu_tensor =
                ReplayDropoutMaskBits(rng_state, static_cast<int64_t>(compactLayout.totalBytes * 8ULL), p_dropout);
        } else {
            drop_mask_npu_tensor = ReplayFagDropoutMask(rng_state, bwdBatch, nheads, fagInfo.dropMaskMaxQ,
                                                        fagInfo.dropMaskRowBytes, p_dropout);
        }
    }

    // Varlen backward kernel launches live in varlen_bwd_dispatch_{bf16,fp16}.cpp
    // (the ENABLE_ASCENDC_DUMP path and the OpCommand wrapper are handled inside
    // the dispatch).
    VarlenBwdLaunchArgs vb_args;
    vb_args.blockDim = blockDim;
    const bool staticGqa = headdim == 128 && nheads == 8 && nheads_k == 2 && uniformQ && uniformK &&
                           (local_is_causal ? max_seqlen_q >= 4096 : max_seqlen_q < 4096);
    vb_args.fixed_head_dim =
        deterministic && is_bf16 && max_seqlen_q >= 2048 && (headdim == 256 || staticGqa) ? headdim : 0;
    vb_args.aclStream = aclStream;
    vb_args.fftsAddr = fftsAddr;
    vb_args.is_bf16 = is_bf16;
    vb_args.is_causal = local_is_causal;
    vb_args.is_softcap = has_softcap;
    vb_args.has_alibi = has_alibi;
    vb_args.has_dropout = has_dropout;
    vb_args.dropMaskDevice = has_dropout ? static_cast<uint8_t*>(drop_mask_npu_tensor.data_ptr()) : nullptr;
    vb_args.alibiSlopesDevice = alibi.ptr;
    vb_args.qDevice = qDevice;
    vb_args.kDevice = kDevice;
    vb_args.vDevice = vDevice;
    vb_args.dOutDevice = dOutDevice;
    vb_args.attenMaskDevice = attenMaskDevice;
    vb_args.softMaxLseDevice = softMaxLseDevice;
    vb_args.outDevice = outDevice;
    vb_args.cuSeqQlenDevice = cuSeqQlenDevice;
    vb_args.cuSeqKvlenDevice = cuSeqKvlenDevice;
    vb_args.dqDevice = dqDevice;
    vb_args.dkDevice = dkDevice;
    vb_args.dvDevice = dvDevice;
    vb_args.workspaceDevice = workspaceDevice;
    vb_args.tilingDevice = tilingDevice;
    fa_profile::RunDispatch(aclStream, blockDim,
                            FA_DFX_IN(doutPacked, qPacked, kPacked, vPacked, outPacked, mask_gpu_tensor,
                                      softmax_lse_kernel, seqlenq_gpu_tensor, seqlenk_gpu_tensor, alibi_slopes_,
                                      drop_mask_npu_tensor),
                            FA_DFX_OUT(dqPacked, dkPacked, dvPacked), [&] { launch_varlen_bwd_dispatch(vb_args); });

    if (!dq.is_same(dqPacked)) {
        dq.copy_(dqPacked);
    }
    if (!dk.is_same(dkPacked)) {
        dk.copy_(dkPacked);
    }
    if (!dv.is_same(dvPacked)) {
        dv.copy_(dvPacked);
    }
    return makeResult();
}

// A rank-4, non-contiguous tensor whose strides match a contiguous BNSD tensor viewed as
// BSND (stride(3)==1, stride(1)==D, stride(2)==H*D) is a BNSD transposed view. The
// backward path only implements BSND, so these must be rejected explicitly.
static bool IsBnsdTransposedView(const at::Tensor& t)
{
    if (t.dim() != 4 || t.is_contiguous()) {
        return false;
    }
    const auto s = t.sizes();
    return t.stride(3) == 1 && t.stride(1) == s[3] && t.stride(2) == s[1] * s[3];
}

std::vector<at::Tensor>
mha_bwd(const at::Tensor& dout,                   // batch_size x seqlen_q x num_heads, x multiple_of(head_size_og, 8)
        const at::Tensor& q,                      // batch_size x seqlen_q x num_heads x head_size
        const at::Tensor& k,                      // batch_size x seqlen_k x num_heads_k x head_size
        const at::Tensor& v,                      // batch_size x seqlen_k x num_heads_k x head_size
        const at::Tensor& out,                    // batch_size x seqlen_q x num_heads x head_size
        const at::Tensor& softmax_lse,            // b x h x seqlen_q
        std::optional<at::Tensor>& dq_,           // batch_size x seqlen_q x num_heads x head_size
        std::optional<at::Tensor>& dk_,           // batch_size x seqlen_k x num_heads_k x head_size
        std::optional<at::Tensor>& dv_,           // batch_size x seqlen_k x num_heads_k x head_size
        std::optional<at::Tensor>& alibi_slopes_, // num_heads or batch_size x num_heads
        const float p_dropout,                    // probability to drop
        const float softmax_scale, const bool is_causal, int window_size_left, int window_size_right,
        const float softcap, const bool deterministic, std::optional<at::Generator> gen_,
        std::optional<at::Tensor>& rng_state)
{
    // The kernel reinterprets q/k/v/out/dout with q's dtype, so an fp32 or mixed-dtype
    // call would silently read the wrong element width instead of being rejected.
    // Validate before any allocation or tiling work.
    const auto dtype = q.scalar_type();
    TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16,
                "mha_bwd: dtype not supported, only FP16 and BF16 are supported");
    TORCH_CHECK(k.scalar_type() == dtype && v.scalar_type() == dtype && dout.scalar_type() == dtype &&
                    out.scalar_type() == dtype,
                "mha_bwd: q/k/v/out/dout must have the same dtype");
    TORCH_CHECK(softmax_lse.scalar_type() == at::kFloat, "mha_bwd: softmax_lse must be float32");
    if (dq_.has_value()) {
        TORCH_CHECK(dq_.value().scalar_type() == dtype, "mha_bwd: dq must have the same dtype as q");
    }
    if (dk_.has_value()) {
        TORCH_CHECK(dk_.value().scalar_type() == dtype, "mha_bwd: dk must have the same dtype as k");
    }
    if (dv_.has_value()) {
        TORCH_CHECK(dv_.value().scalar_type() == dtype, "mha_bwd: dv must have the same dtype as v");
    }

    at::Tensor dq, dk, dv;
    if (dq_.has_value()) {
        dq = dq_.value();
    } else {
        dq = torch::empty_like(q);
    }
    if (dk_.has_value()) {
        dk = dk_.value();
    } else {
        dk = torch::empty_like(k);
    }
    if (dv_.has_value()) {
        dv = dv_.value();
    } else {
        dv = torch::empty_like(v);
    }

    auto qsizes = q.sizes();
    auto ksizes = k.sizes();
    auto vsizes = v.sizes();
    auto dout_sizes = dout.sizes();
    auto out_sizes = out.sizes();
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && dout.dim() == 4 && out.dim() == 4,
                "mha_bwd: q/k/v/dout/out must be 4-D (BSND)");
    TORCH_CHECK(!IsBnsdTransposedView(q) && !IsBnsdTransposedView(k) && !IsBnsdTransposedView(v) &&
                    !IsBnsdTransposedView(out),
                "mha_bwd: BNSD layout is not supported for backward (forward-only); pass BSND operands");
    TORCH_CHECK(dout_sizes == out_sizes, "mha_bwd: out and dout must have the same shape");
    TORCH_CHECK(dq.sizes() == qsizes && dk.sizes() == ksizes && dv.sizes() == vsizes,
                "mha_bwd: dq/dk/dv must match q/k/v shapes");

    const uint32_t nheads = qsizes[2];
    const uint32_t nheads_k = ksizes[2];
    const uint32_t headdim = qsizes[3];
    const uint32_t v_headdim = vsizes[3];
    const uint32_t dout_headdim = static_cast<uint32_t>(dout_sizes[3]);
    TORCH_CHECK(nheads > 0 && nheads_k > 0, "mha_bwd: number of Q/KV heads must be positive");
    TORCH_CHECK(nheads % nheads_k == 0, "mha_bwd: number of heads in key/value must divide number of heads in query");
    TORCH_CHECK(headdim == static_cast<uint32_t>(ksizes[3]) && headdim == v_headdim && headdim == dout_headdim,
                "mha_bwd: q/k/v/dout must share the same headdim (unequal headdim is not supported)");
    TORCH_CHECK(headdim > 0 && headdim <= 512, "mha_bwd: headdim must be in (0, 512].");
    // Deterministic workspace accumulation does not cover D=512 K-tiling; disallow headdim > 256 when enabled.
    TORCH_CHECK(!(deterministic && headdim > 256), "mha_bwd: deterministic backward does not support headdim > 256");
    TORCH_CHECK(qsizes == dout_sizes, "mha_bwd: q and dout must have the same shape");
    TORCH_CHECK(ksizes == vsizes, "mha_bwd: k and v must have the same shape");
    TORCH_CHECK(qsizes[0] == ksizes[0], "mha_bwd: q and k must share the same batch size");
    TORCH_CHECK(static_cast<uint32_t>(vsizes[2]) == nheads_k, "mha_bwd: v nheads_k must match k");
    float scale = softmax_scale > 0.f ? softmax_scale : (1.0f / sqrt(static_cast<float>(headdim)));
    AlibiSlopes alibi = set_params_alibi(alibi_slopes_, qsizes[0], qsizes[2]);
    return launch_fag_general(dout, q, k, v, out, softmax_lse, dq, dk, dv, std::nullopt, std::nullopt, qsizes[1],
                              ksizes[1], scale, softcap, is_causal, window_size_left, window_size_right, deterministic,
                              p_dropout, rng_state, alibi.ptr, alibi.batchStride, fa_profile::Tensor(alibi_slopes_));
}

at::Tensor get_scheduler_metadata(int64_t batch_size, int64_t max_seqlen_q, int64_t max_seqlen_k, int64_t num_heads_q,
                                  int64_t num_heads_kv, int64_t headdim, int64_t headdim_v, pybind11::object qkv_dtype,
                                  at::Tensor cache_seqlens, std::optional<at::Tensor> cu_seqlens_q,
                                  std::optional<int64_t> page_size, bool causal, int64_t window_size_left,
                                  int64_t window_size_right, double softcap, std::optional<double> softmax_scale,
                                  int64_t alibi_slopes_batch_stride, int64_t num_splits)
{
    const c10::OptionalDeviceGuard device_guard(device_of(cache_seqlens));
    CheckHeadCounts(num_heads_q, num_heads_kv);
    const bool is_varlen_q = cu_seqlens_q.has_value();
    void* cuSeqlensQDev = nullptr;
    if (is_varlen_q) {
        auto cu_q = cu_seqlens_q.value();
        TORCH_CHECK(cu_q.dtype() == torch::kInt32, "cu_seqlens_q must have dtype int32");
        cuSeqlensQDev = cu_q.data_ptr();
    }
    TORCH_CHECK(cache_seqlens.dtype() == torch::kInt32, "cache_seqlens must have dtype int32");
    TORCH_CHECK(!page_size.has_value() || page_size.value() > 0, "page_size must be positive");
    const uint32_t ps = page_size.has_value() ? static_cast<uint32_t>(page_size.value()) : 128;
    const uint32_t blockDim = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    TORCH_CHECK(num_splits >= 0 && num_splits <= static_cast<int64_t>(blockDim),
                "NPU FlashAttention supports num_splits in [0, ", blockDim,
                "] (0 = auto; upper bound = number of AI cores). ");
    TORCH_CHECK(num_splits <= 1 || (page_size.has_value() && !is_varlen_q),
                "NPU FlashAttention num_splits>1 currently requires paged KV cache and BSND kvcache layout");
    TORCH_CHECK(softcap >= 0.0, "softcap must be non-negative (0.0 disables softcap)");
    // Mask *layout* (buffer size / kernel template) is derived on host from
    // the declared seqlen bounds / cache capacity (no D2H). AICPU re-derives
    // tiling maskType / windows against the actual max KV length.
    FwdMaskDerivation maskDer = DeriveFwdMask(causal, window_size_left, window_size_right, max_seqlen_q, max_seqlen_k);
    float scaleValue = softmax_scale.has_value() ? static_cast<float>(softmax_scale.value())
                                                 : 1.0f / std::sqrt(static_cast<float>(headdim));
    if (softcap > 0.0) {
        scaleValue = 2.0f * scaleValue / static_cast<float>(softcap);
    }
    FAMetadataArgs args;
    args.cuSeqlensQAddr = is_varlen_q ? reinterpret_cast<uint64_t>(cuSeqlensQDev) : 0ULL;
    args.seqlensKAddr = reinterpret_cast<uint64_t>(cache_seqlens.data_ptr());
    args.metaOutAddr = 0; // set by GetSchedulerMetadataImpl
    args.batch = static_cast<uint32_t>(batch_size);
    args.numHeads = static_cast<uint32_t>(num_heads_q);
    args.numHeadsK = static_cast<uint32_t>(num_heads_kv);
    args.embeddingSize = static_cast<uint32_t>(headdim);
    args.embeddingSizeV = static_cast<uint32_t>(headdim_v);
    args.numBlocks = 0;
    args.blockSize = ps;
    args.maxNumBlocksPerBatch = page_size.has_value() ? ((static_cast<uint32_t>(max_seqlen_k) + ps - 1) / ps) : 0;
    args.maxQSeqlen = static_cast<uint32_t>(max_seqlen_q);
    args.maskType = maskDer.maskType;
    args.windowSizeLeft = maskDer.window_left;
    args.windowSizeRight = maskDer.window_right;
    args.blockDim = blockDim;
    args.isVarlen = is_varlen_q ? 1U : 0U;
    args.isVarlenKv = 0U; // cache_seqlens always carries per-batch KV lengths
    args.pagedKV = page_size.has_value() ? 1U : 0U;
    args.numSplits = static_cast<uint32_t>(num_splits);
    args.scaleValue = scaleValue;
    args.softcapValue = static_cast<float>(softcap);
    args.alibiSlopesBatchStride = alibi_slopes_batch_stride;
    return GetSchedulerMetadataImpl(
        args, cache_seqlens, cu_seqlens_q,
        FA_DFX_ATTRS({"batch_size", batch_size}, {"max_seqlen_q", max_seqlen_q}, {"max_seqlen_k", max_seqlen_k},
                     {"num_heads_q", num_heads_q}, {"num_heads_kv", num_heads_kv}, {"headdim", headdim},
                     {"headdim_v", headdim_v}, {"num_splits", num_splits}, {"causal", causal},
                     {"window_size", fa_profile::WindowSize{window_size_left, window_size_right}},
                     {"page_size", page_size},
                     {"softmax_scale", softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(headdim)))},
                     {"softcap", softcap}));
}

namespace {

struct EagerPackedAttention : torch::autograd::Function<EagerPackedAttention> {
    static at::Tensor forward(torch::autograd::AutogradContext* ctx, at::Tensor q, const at::Tensor& k,
                              const at::Tensor& v, const at::Tensor& cuQ, const at::Tensor& cuK, int64_t maxQ,
                              int64_t maxK, double scale, bool causal, double dropoutP)
    {
        std::optional<at::Tensor> out, usedK, blockTable, alibi;
        std::optional<const at::Tensor> leftpad;
        auto values =
            mha_varlen_fwd<true>(q, k, v, out, cuQ, cuK, usedK, leftpad, blockTable, alibi, static_cast<int>(maxQ),
                                 static_cast<int>(maxK), static_cast<float>(dropoutP), static_cast<float>(scale), false,
                                 causal, -1, -1, 0.0f, false, std::nullopt, std::nullopt);
        if (dropoutP > 0.0) {
            ctx->save_for_backward({q, k, v, values[0], values[1], cuQ, cuK, values[3], values[4]});
            ctx->saved_data["dropout_p"] = dropoutP;
        } else {
            ctx->save_for_backward({q, k, v, values[0], values[1], cuQ, cuK});
        }
        ctx->saved_data["max_q"] = maxQ;
        ctx->saved_data["max_k"] = maxK;
        ctx->saved_data["scale"] = scale;
        ctx->saved_data["causal"] = causal;
        return values[0];
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad)
    {
        auto saved = ctx->get_saved_variables();
        const int64_t maxQ = ctx->saved_data.at("max_q").toInt();
        const int64_t maxK = ctx->saved_data.at("max_k").toInt();
        const double scale = ctx->saved_data.at("scale").toDouble();
        const bool causal = ctx->saved_data.at("causal").toBool();
        const bool hasDropout = saved.size() > 7;
        const double dropoutP = hasDropout ? ctx->saved_data.at("dropout_p").toDouble() : 0.0;
        if (at::GradMode::is_enabled() || c10::impl::dispatch_mode_enabled() ||
            at::impl::torch_function_mode_enabled() || torch::jit::tracer::isTracing() ||
            grad.front().unsafeGetTensorImpl()->is_python_dispatch()) {
            pybind11::gil_scoped_acquire gil;
            auto slowBackward = pybind11::module_::import("flash_attn_npu.flash_attn_npu_interface")
                                    .attr("_eager_packed_backward_fallback");
            auto result =
                slowBackward(grad.front(), saved[0], saved[1], saved[2], saved[3], saved[4], saved[5], saved[6], maxQ,
                             maxK, scale, causal, dropoutP, hasDropout ? pybind11::cast(saved[7]) : pybind11::none());
            auto gradients = result.cast<std::vector<at::Tensor>>();
            return {gradients[0], gradients[1], gradients[2], {}, {}, {}, {}, {}, {}, {}};
        }
        const auto& dout = grad.front();
        std::optional<at::Tensor> dq, dk, dv, alibi, rng, dropoutMask;
        if (hasDropout) {
            rng = saved[7];
            dropoutMask = saved[8];
        }
        auto gradients = mha_varlen_bwd(dout, saved[0], saved[1], saved[2], saved[3], saved[4], dq, dk, dv, saved[5],
                                        saved[6], alibi, static_cast<int>(maxQ), static_cast<int>(maxK),
                                        static_cast<float>(dropoutP), static_cast<float>(scale), false, causal, -1, -1,
                                        0.0f, true, std::nullopt, rng, false, dropoutMask);
        return {gradients[0], gradients[1], gradients[2], {}, {}, {}, {}, {}, {}, {}};
    }
};

at::Tensor eager_packed_attention(at::Tensor q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& cuQ,
                                  const at::Tensor& cuK, int64_t maxQ, int64_t maxK, double scale, bool causal,
                                  double dropoutP)
{
    return EagerPackedAttention::apply(q, k, v, cuQ, cuK, maxQ, maxK, scale, causal, dropoutP);
}

} // namespace

PYBIND11_MODULE(flash_attn_npu, m)
{
    fa_profile::RegisterProfilingCallback();
    m.doc() = "FlashAttention";
    m.def("fwd", &mha_fwd, "Forward pass");
    m.def("bwd", &mha_bwd, "Backward pass");
    m.def("fwd_kvcache", &mha_fwd_kvcache, "Forward pass, with KV-cache");
    m.def("varlen_fwd", &mha_varlen_fwd<false>, "Forward pass (variable length)");
    using pybind11::arg;
    m.def("_eager_packed_attention", &eager_packed_attention, "Deterministic packed eager autograd", arg("q"), arg("k"),
          arg("v"), arg("cu_q"), arg("cu_k"), arg("max_q"), arg("max_k"), arg("scale"), arg("causal"),
          arg("dropout_p") = 0.0);
    m.def("varlen_bwd", &mha_varlen_bwd, "Backward pass (variable length)", arg("dout"), arg("q"), arg("k"), arg("v"),
          arg("out"), arg("softmax_lse"), arg("dq"), arg("dk"), arg("dv"), arg("cu_seqlens_q"), arg("cu_seqlens_k"),
          arg("alibi_slopes"), arg("max_seqlen_q"), arg("max_seqlen_k"), arg("dropout_p"), arg("softmax_scale"),
          arg("zero_tensors"), arg("is_causal"), arg("window_size_left"), arg("window_size_right"), arg("softcap"),
          arg("deterministic"), arg("generator"), arg("rng_state"), arg("return_softmax_d") = true,
          arg("_saved_dropout_mask") = std::nullopt);
    m.def("get_scheduler_metadata", &get_scheduler_metadata, "Precompute scheduler metadata (tiling) on AICPU");
}
