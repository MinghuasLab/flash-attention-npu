// Copyright (c) 2026, Minghua Shen.
// Included after the native FA2 entry points in flash_api.cpp.
#ifndef FLASH_ATTN_FA2_AUTOGRAD_HPP
#define FLASH_ATTN_FA2_AUTOGRAD_HPP

#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/ops/constant_pad_nd.h>
#include <ATen/ops/slice.h>
#include <c10/util/SmallVector.h>

namespace fa2_autograd {
using at::Tensor;
using c10::SymInt;
using OptionalTensor = std::optional<Tensor>;
using Outputs = std::tuple<Tensor, Tensor, Tensor>;
using ForwardResult = std::tuple<Tensor, Tensor, Tensor, Tensor>;

// Right-pad the head dimension with zeros and return a contiguous tensor for the native kernel.
Tensor PadHead(const Tensor& t, const SymInt& width)
{
    const auto input = t.is_neg() ? t.resolve_neg() : t;
    const auto pad = width - input.sym_size(-1);
    return (pad == 0 ? input : at::constant_pad_nd_symint(input, {0, pad}, 0)).contiguous();
}

// Restore the original head dimension of an output or gradient while preserving its symbolic size.
Tensor SliceHead(const Tensor& t, const SymInt& width)
{
    return at::slice_symint(t, -1, 0, width);
}

// Require a concrete value and check that it fits the native kernel's int parameter.
int KernelInt(const SymInt& size)
{
    const auto value = size.expect_int();
    TORCH_CHECK(value >= std::numeric_limits<int>::min() && value <= std::numeric_limits<int>::max(),
                "flash_attn_npu: sequence length or window size is outside the kernel int range");
    return static_cast<int>(value);
}

// Use the caller's softmax scale or compute 1/sqrt(D) from the original head dimension.
float Scale(const std::optional<double>& scale, const SymInt& originalWidth)
{
    return static_cast<float>(scale ? *scale : std::pow(originalWidth.expect_int(), -0.5));
}

// Run fixed-length or varlen attention on the NPU and return the output, LSE,
// optional attention buffer, and RNG state for dropout replay.
ForwardResult NativeForward(const Tensor& q, const Tensor& k, const Tensor& v, const OptionalTensor& cuQ,
                            const OptionalTensor& cuK, const OptionalTensor& alibi, const OptionalTensor& blockTable,
                            SymInt maxQ, SymInt maxK, SymInt width, double dropout, std::optional<double> scale,
                            bool causal, SymInt left, SymInt right, double softcap, bool returnSoftmax, int64_t layout)
{
    auto query = q;
    OptionalTensor out, slopes = alibi;
    const auto softmaxScale = Scale(scale, width);
    if (cuQ) {
        OptionalTensor seqused, blocks = blockTable;
        std::optional<const Tensor> leftpad;
        auto r = mha_varlen_fwd(query, k, v, out, *cuQ, cuK.value(), seqused, leftpad, blocks, slopes, KernelInt(maxQ),
                                KernelInt(maxK), dropout, softmaxScale, false, causal, KernelInt(left),
                                KernelInt(right), softcap, returnSoftmax, std::nullopt, std::nullopt);
        return {r[0], r[1], r[2], r[3]};
    }
    auto r = mha_fwd(query, k, v, out, slopes, dropout, softmaxScale, causal, KernelInt(left), KernelInt(right),
                     softcap, returnSoftmax, std::nullopt, std::nullopt, layout);
    return {r[0], r[1], r[2], r[3]};
}

// Pad the head dimension to a multiple of 64 and run the NPU backward. Packed
// inputs use a shared gradient allocation that the kernels fill through its slices.
torch::autograd::variable_list NativeBackward(const Tensor& dout, const Tensor& q, const Tensor& k, const Tensor& v,
                                              const Tensor& out, const Tensor& lse, const Tensor& rng,
                                              const OptionalTensor& cuQ, const OptionalTensor& cuK,
                                              const OptionalTensor& alibi, SymInt maxQ, SymInt maxK,
                                              SymInt originalWidth, double dropout, std::optional<double> scale,
                                              bool causal, SymInt left, SymInt right, double softcap,
                                              bool deterministic, int64_t inputCount)
{
    const c10::OptionalDeviceGuard guard(device_of(q));
    const auto width = (q.sym_size(-1) + 63) / 64 * 64;
    const auto prepare = [&width](const Tensor& input) {
        auto t = PadHead(input, width);
        // The legacy backward reads input addresses from the storage base.
        return t.storage_offset() == 0 ? t : t.clone();
    };
    auto qq = prepare(q), kk = prepare(k), vv = prepare(v);
    auto grad = prepare(dout), paddedOut = prepare(out);
    OptionalTensor dq, dk, dv, slopes = alibi, rngState = rng;
    Tensor packed;
    const bool qkvPacked = inputCount == 1;
    if (qkvPacked || inputCount == 2) {
        c10::SmallVector<int64_t, 5> shape{qkvPacked ? 3 : 2};
        shape.append(kk.sizes().begin(), kk.sizes().end());
        packed = at::empty(shape, kk.options());
        if (qkvPacked) {
            dq = packed.select(0, 0);
        }
        dk = packed.select(0, qkvPacked ? 1 : 0);
        dv = packed.select(0, qkvPacked ? 2 : 1);
    }
    const auto softmaxScale = Scale(scale, originalWidth);
    auto grads = cuQ ? MhaVarlenBwd(grad, qq, kk, vv, paddedOut, lse, dq, dk, dv, *cuQ, cuK.value(), slopes,
                                    KernelInt(maxQ), KernelInt(maxK), dropout, softmaxScale, false, causal,
                                    KernelInt(left), KernelInt(right), softcap, deterministic, std::nullopt, rngState,
                                    /*returnSoftmaxD=*/false)
                     : MhaBwd(grad, qq, kk, vv, paddedOut, lse, dq, dk, dv, slopes, dropout, softmaxScale, causal,
                              KernelInt(left), KernelInt(right), softcap, deterministic, std::nullopt, rngState,
                              /*returnSoftmaxD=*/false);
    if (qkvPacked) {
        return {packed.movedim(0, -3)};
    }
    if (inputCount == 2) {
        return {grads[0], packed.movedim(0, -3)};
    }
    grads.resize(3); // The legacy fourth result is unused by autograd.
    return grads;
}

struct Options {
    OptionalTensor cuQ, cuK, alibi, blockTable;
    SymInt maxQ, maxK;
    double dropout;
    std::optional<double> scale;
    bool causal;
    SymInt left, right;
    double softcap;
    bool deterministic, returnAux;
    bool varlen;
};

// Unpack and validate Q/K/V, pad the head dimension to a multiple of 8, and
// dispatch the forward. Save the state for backward when a context is supplied.
Outputs Forward(torch::autograd::AutogradContext* ctx, at::TensorList inputs, const Options& p)
{
    const auto inputCount = static_cast<int64_t>(inputs.size());
    Tensor q = inputs[0], k, v;
    if (inputCount == 1) {
        const auto& qkv = inputs[0];
        TORCH_CHECK(qkv.dim() >= 3 && qkv.sym_size(-3) == 3, "flash_attn_npu: QKV packed dimension must be 3");
        q = qkv.select(-3, 0);
        k = qkv.select(-3, 1);
        v = qkv.select(-3, 2);
    } else if (inputCount == 2) {
        const auto& kv = inputs[1];
        TORCH_CHECK(kv.dim() >= 3 && kv.sym_size(-3) == 2, "flash_attn_npu: KV packed dimension must be 2");
        k = kv.select(-3, 0);
        v = kv.select(-3, 1);
    } else {
        k = inputs[1];
        v = inputs[2];
    }
    OptionalTensor prefixQ, prefixK;
    if (p.varlen) {
        TORCH_CHECK(q.dim() == 3, "q must be 3-dimensional; got ", q.dim(), " dimensions");
        TORCH_CHECK(p.cuQ && p.cuK, "flash_attn_npu: Q/K sequence prefixes are required for varlen attention");
        TORCH_CHECK(p.cuQ->sym_numel() == p.cuK->sym_numel(), "flash_attn_npu: Q/K prefixes must have the same length");
        for (const auto* prefix : {&*p.cuQ, &*p.cuK}) {
            TORCH_CHECK(prefix->dim() == 1 && prefix->scalar_type() == at::kInt && prefix->device() == q.device(),
                        "flash_attn_npu: sequence prefixes must be 1-D int32 on the query device");
        }
        const auto contiguousPrefix = [](const Tensor& t) { return (t.is_neg() ? t.resolve_neg() : t).contiguous(); };
        prefixQ = contiguousPrefix(*p.cuQ);
        prefixK = p.cuQ->is_same(*p.cuK) ? prefixQ : OptionalTensor(contiguousPrefix(*p.cuK));
    } else {
        TORCH_CHECK(q.dim() == 4, "fwd: q must be 4-dimensional (BSND or BNSD)");
    }
    const int kvRank = p.varlen && !p.blockTable ? 3 : 4;
    TORCH_CHECK(k.dim() == kvRank && v.dim() == kvRank, "flash_attn_npu: invalid key/value rank for this layout");
    const auto originalWidth = q.sym_size(-1);
    TORCH_CHECK(originalWidth > 0 && originalWidth <= 256, "FlashAttention only supports head dimension in [1, 256]");
    TORCH_CHECK(k.sym_size(-1) == originalWidth && v.sym_size(-1) == originalWidth,
                "flash_attn_npu: query, key and value must share the same headdim");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
                "flash_attn_npu: query, key and value must be on the same device");
    TORCH_CHECK(q.sym_size(-2) > 0 && k.sym_size(-2) > 0, "flash_attn_npu: number of Q/KV heads must be positive");

    const bool bnsd =
        !p.varlen && inputCount == 3 && IsBnsdTransposedView(q) && IsBnsdTransposedView(k) && IsBnsdTransposedView(v);
    const auto width = (originalWidth + 7) / 8 * 8;
    const auto prepare = [&](const Tensor& input) { return PadHead(bnsd ? input.transpose(1, 2) : input, width); };
    q = prepare(q);
    k = prepare(k);
    v = prepare(v);

    static const auto op = c10::Dispatcher::singleton()
                               .findSchemaOrThrow("flash_attn_npu::_fa2_forward", "")
                               .typed<decltype(NativeForward)>();
    auto [out, lse, probs, rng] =
        op.call(q, k, v, prefixQ, prefixK, p.alibi, p.blockTable, p.maxQ, p.maxK, originalWidth, p.dropout, p.scale,
                p.causal, p.left, p.right, p.softcap, p.returnAux && p.dropout > 0, bnsd ? 2 : 1);
    if (ctx) {
        // An empty K-prefix slot lets backward reuse Q's prefix, including after saved tensor hooks.
        const auto separatePrefixK = prefixK && !prefixK->is_same(*prefixQ) ? *prefixK : Tensor{};
        ctx->save_for_backward({q, k, v, out, lse, rng, prefixQ.value_or(Tensor{}), separatePrefixK});
        ctx->set_materialize_grads(false);
        auto& saved = ctx->saved_data;
        saved["alibi"] = p.alibi ? c10::IValue(*p.alibi) : c10::IValue();
        saved["max_q"] = p.maxQ;
        saved["max_k"] = p.maxK;
        saved["width"] = originalWidth;
        saved["dropout"] = p.dropout;
        saved["scale"] = p.scale ? c10::IValue(*p.scale) : c10::IValue();
        saved["causal"] = p.causal;
        saved["left"] = p.left;
        saved["right"] = p.right;
        saved["softcap"] = p.softcap;
        saved["deterministic"] = p.deterministic;
        saved["input_count"] = inputCount;
        saved["bnsd"] = bnsd;
        saved["paged"] = p.blockTable.has_value();
    }
    return {SliceHead(out, originalWidth), lse, probs};
}

class Fa2Attention : public torch::autograd::Function<Fa2Attention> {
  public:
    static constexpr bool is_traceable = true;

    // Adapt the shared forward results to the output list expected by C++ autograd.
    static torch::autograd::variable_list forward(torch::autograd::AutogradContext* ctx, at::TensorList inputs,
                                                  const Options& p)
    {
        auto [out, lse, probs] = Forward(ctx, inputs, p);
        return {out, lse, probs};
    }

    // Use the saved state and the attention output gradient to compute the
    // input gradients, then restore their original head dimension.
    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list gradients)
    {
        const auto& p = ctx->saved_data;
        TORCH_CHECK(!p.at("paged").toBool(), "flash_attn_npu: paged varlen attention supports forward only");
        const auto saved = ctx->get_saved_variables();
        const auto width = p.at("width").toSymInt();
        const auto asBsnd = [bnsd = p.at("bnsd").toBool()](const Tensor& t) { return bnsd ? t.transpose(1, 2) : t; };
        const auto& scale = p.at("scale");
        const auto& alibi = p.at("alibi");
        const auto cuQ = saved[6].defined() ? OptionalTensor(saved[6]) : std::nullopt;
        const auto cuK = saved[7].defined() ? OptionalTensor(saved[7]) : cuQ;
        auto dout = gradients[0].defined() ? gradients[0] : at::zeros_like(SliceHead(saved[3], width));
        static const auto op = c10::Dispatcher::singleton()
                                   .findSchemaOrThrow("flash_attn_npu::_fa2_backward", "")
                                   .typed<decltype(NativeBackward)>();
        auto inputGrads =
            op.call(dout, asBsnd(saved[0]), asBsnd(saved[1]), asBsnd(saved[2]), saved[3], saved[4], saved[5], cuQ, cuK,
                    alibi.isNone() ? std::nullopt : OptionalTensor(alibi.toTensor()), p.at("max_q").toSymInt(),
                    p.at("max_k").toSymInt(), width, p.at("dropout").toDouble(),
                    scale.isNone() ? std::nullopt : std::optional<double>(scale.toDouble()), p.at("causal").toBool(),
                    p.at("left").toSymInt(), p.at("right").toSymInt(), p.at("softcap").toDouble(),
                    p.at("deterministic").toBool(), p.at("input_count").toInt());
        for (auto& grad : inputGrads) {
            grad = SliceHead(grad, width);
        }
        inputGrads.emplace_back(); // Options has no gradient.
        return inputGrads;
    }
};

// Reject forward-mode AD and attach a reverse-mode node when grad mode is
// enabled and an input requires gradients. Otherwise call the shared forward.
Outputs ApplyAttention(at::TensorList inputs, const Options& p)
{
    const auto hasTangent = [](const Tensor& t) { return t._fw_grad(/*level=*/0).defined(); };
    TORCH_CHECK_NOT_IMPLEMENTED(!std::any_of(inputs.begin(), inputs.end(), hasTangent) &&
                                    (!p.alibi || !hasTangent(*p.alibi)),
                                "flash_attn_npu: FA2 does not support forward-mode automatic differentiation");
    if (at::GradMode::is_enabled() &&
        std::any_of(inputs.begin(), inputs.end(), [](const Tensor& t) { return t.requires_grad(); })) {
        auto out = Fa2Attention::apply(inputs, p);
        return {out[0], out[1], out[2]};
    }
    return Forward(nullptr, inputs, p);
}

// Dispatcher entry for attention with separate Q, K and V tensors.
Outputs Attention(const Tensor& q, const Tensor& k, const Tensor& v, const OptionalTensor& cuQ,
                  const OptionalTensor& cuK, const OptionalTensor& alibi, const OptionalTensor& blockTable, SymInt maxQ,
                  SymInt maxK, double dropout, std::optional<double> scale, bool causal, SymInt left, SymInt right,
                  double softcap, bool deterministic, bool returnAux, bool varlen)
{
    return ApplyAttention({q, k, v}, {cuQ, cuK, alibi, blockTable, maxQ, maxK, dropout, scale, causal, left, right,
                                      softcap, deterministic, returnAux, varlen});
}

// Dispatcher entry for packed QKV. Varlen Q and K share one prefix tensor and maximum length.
Outputs QKVPackedAttention(const Tensor& qkv, const OptionalTensor& cu, const OptionalTensor& alibi, SymInt maxSeq,
                           double dropout, std::optional<double> scale, bool causal, SymInt left, SymInt right,
                           double softcap, bool deterministic, bool returnAux, bool varlen)
{
    return ApplyAttention({qkv}, {cu, cu, alibi, std::nullopt, maxSeq, maxSeq, dropout, scale, causal, left, right,
                                  softcap, deterministic, returnAux, varlen});
}

// Dispatcher entry for separate Q and packed KV, with a prefix argument for each in varlen mode.
Outputs KVPackedAttention(const Tensor& q, const Tensor& kv, const OptionalTensor& cuQ, const OptionalTensor& cuK,
                          const OptionalTensor& alibi, SymInt maxQ, SymInt maxK, double dropout,
                          std::optional<double> scale, bool causal, SymInt left, SymInt right, double softcap,
                          bool deterministic, bool returnAux, bool varlen)
{
    return ApplyAttention({q, kv}, {cuQ, cuK, alibi, std::nullopt, maxQ, maxK, dropout, scale, causal, left, right,
                                    softcap, deterministic, returnAux, varlen});
}
} // namespace fa2_autograd

TORCH_LIBRARY_FRAGMENT(flash_attn_npu, m)
{
    m.def("_fa2_attention(Tensor q, Tensor k, Tensor v, Tensor? cu_q, Tensor? cu_k, Tensor? alibi, "
          "Tensor? block_table, SymInt max_q, SymInt max_k, float dropout, float? scale, "
          "bool causal, SymInt left, SymInt right, float softcap, bool deterministic, bool return_aux, "
          "bool varlen) -> (Tensor, Tensor, Tensor)");
    m.def("_fa2_qkvpacked_attention(Tensor qkv, Tensor? cu, Tensor? alibi, SymInt max_seq, float dropout, "
          "float? scale, bool causal, SymInt left, SymInt right, float softcap, bool deterministic, "
          "bool return_aux, bool varlen) -> (Tensor, Tensor, Tensor)");
    m.def("_fa2_kvpacked_attention(Tensor q, Tensor kv, Tensor? cu_q, Tensor? cu_k, Tensor? alibi, "
          "SymInt max_q, SymInt max_k, float dropout, float? scale, bool causal, SymInt left, SymInt right, "
          "float softcap, bool deterministic, bool return_aux, bool varlen) -> (Tensor, Tensor, Tensor)");
    m.def("_fa2_forward(Tensor q, Tensor k, Tensor v, Tensor? cu_q, Tensor? cu_k, Tensor? alibi, "
          "Tensor? block_table, SymInt max_q, SymInt max_k, SymInt width, float dropout, "
          "float? scale, bool causal, SymInt left, SymInt right, float softcap, bool return_softmax, "
          "int layout) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("_fa2_backward(Tensor dout, Tensor q, Tensor k, Tensor v, Tensor out, Tensor lse, Tensor rng, "
          "Tensor? cu_q, Tensor? cu_k, Tensor? alibi, SymInt max_q, SymInt max_k, SymInt width, float dropout, "
          "float? scale, bool causal, SymInt left, SymInt right, float softcap, bool deterministic, "
          "int input_count) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(flash_attn_npu, CompositeImplicitAutograd, m)
{
    m.impl("_fa2_attention", TORCH_FN(fa2_autograd::Attention));
    m.impl("_fa2_qkvpacked_attention", TORCH_FN(fa2_autograd::QKVPackedAttention));
    m.impl("_fa2_kvpacked_attention", TORCH_FN(fa2_autograd::KVPackedAttention));
}

TORCH_LIBRARY_IMPL(flash_attn_npu, Autograd, m)
{
    m.impl("_fa2_forward", torch::CppFunction::makeFallthrough());
    m.impl("_fa2_backward", torch::CppFunction::makeFallthrough());
}

TORCH_LIBRARY_IMPL(flash_attn_npu, PrivateUse1, m)
{
    m.impl("_fa2_forward", TORCH_FN(fa2_autograd::NativeForward));
    m.impl("_fa2_backward", TORCH_FN(fa2_autograd::NativeBackward));
}

#endif
