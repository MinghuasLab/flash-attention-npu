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

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <initializer_list>
#include <locale>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <limits>
#include <sys/syscall.h>
#include <type_traits>
#include <unistd.h>
#include <variant>
#include <vector>

#include <ATen/ATen.h>

#include "acl/acl.h"
#include "acl/acl_prof.h"
#include "profiling/aprof_pub.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"

// setup.py sets this from the toolkit version. CANN 8.5 exports
// aclprofRangeStart/Stop only; aclprofStr2Id, aclprofRangePushEx and
// aclprofRangePop are present from CANN 9.0.
#ifndef FA_PROFILE_RANGE_API
#define FA_PROFILE_RANGE_API 0
#endif

// Some torch_npu releases include their bundled ACL header first, hiding the
// CANN header's tensor definitions and, in older releases, the range declarations.
// Use the CANN header's documented guard and frozen version-1 ABI.
#ifndef ACL_PROF_TENSOR_INFO_DEFINED
#define ACL_PROF_TENSOR_INFO_DEFINED
#define ACL_PROF_EVENT_ATTR_VERSION 1
struct aclprofTensor {
    uint32_t type;
    uint32_t format;
    uint32_t dataType;
    uint32_t shapeDim;
    uint32_t shape[8];
};
struct aclprofTensorInfo {
    uint64_t opNameId;
    uint64_t opTypeId;
    uint32_t resv;
    uint32_t tensorNum;
    uint32_t kernelType;
    uint32_t blockNums;
    void* stream;
    aclprofTensor* tensors;
};
struct aclprofEventAttributes {
    uint16_t version;
    uint16_t size;
    uint32_t messageType;
    union Message {
        aclprofTensorInfo* tensorInfo;
    } message;
};

#if FA_PROFILE_RANGE_API
extern "C" {
MSVP_PROF_API uint64_t aclprofStr2Id(const char* message);
MSVP_PROF_API aclError aclprofRangePushEx(aclprofEventAttributes* attr);
MSVP_PROF_API aclError aclprofRangePop();
}
#endif
#endif

namespace fa_profile __attribute__((visibility("hidden"))) {

    constexpr uint32_t kTensorInfoMessage = 0;
    constexpr unsigned kShapes = 1;
    constexpr unsigned kAttributes = 2;
    constexpr unsigned kTaskL0TensorEvents = 4;
#ifdef PROF_MSPROFTX_MASK
    constexpr uint64_t kMsprofTxMask = PROF_MSPROFTX_MASK;
#else
    // The torch_npu-bundled profiling header can omit this CANN command flag.
    constexpr uint64_t kMsprofTxMask = 0x00000080ULL;
#endif
    inline std::atomic<unsigned> mode{0};
    inline std::atomic<uint64_t> sequence{0};

    inline bool SampleOptionEquals(std::string_view options, std::string_view key, std::string_view expected)
    {
        constexpr std::string_view whitespace = " \t\r\n";
        const auto field = options.find(key);
        if (field == std::string_view::npos) {
            return false;
        }
        const auto colon = options.find_first_not_of(whitespace, field + key.size());
        if (colon == std::string_view::npos || options[colon] != ':') {
            return false;
        }
        const auto value = options.find_first_not_of(whitespace, colon + 1);
        return value != std::string_view::npos && options.substr(value, expected.size()) == expected;
    }

    inline int32_t UpdateProfilingState(uint32_t control, void* data, uint32_t length)
    {
        if (control != PROF_CTRL_SWITCH || data == nullptr || length != sizeof(MsprofCommandHandle)) {
            return 0;
        }

        const auto& command = *static_cast<const MsprofCommandHandle*>(data);
        switch (command.type) {
        case PROF_COMMANDHANDLE_TYPE_START: {
            const bool shapes =
                (command.profSwitch & PROF_TASK_TIME_MASK) != 0 && (command.profSwitch & PROF_TASK_TIME_L1_MASK) != 0;
            unsigned flags = shapes ? kShapes : 0U;
            if (shapes) {
                const char* config = std::getenv("PROFILER_SAMPLECONFIG");
                const std::string_view options(config ? config : "");
                if ((command.profSwitch & kMsprofTxMask) != 0 ||
                    SampleOptionEquals(options, "\"msproftx\"", "\"on\"")) {
                    flags |= kAttributes;
                }
                // Keep software node correlation for in-process ACL sessions and for
                // the msprof task-time=l0 exporter configured to collect shapes.
                if (SampleOptionEquals(options, "\"taskTime\"", "\"l0\"") &&
                    SampleOptionEquals(options, "\"aicoreShape\"", "\"on\"")) {
                    flags |= kTaskL0TensorEvents;
                }
            }
            mode.store(flags, std::memory_order_relaxed);
            break;
        }
        case PROF_COMMANDHANDLE_TYPE_STOP:
        case PROF_COMMANDHANDLE_TYPE_FINALIZE:
            mode.store(0, std::memory_order_relaxed);
            break;
        default:
            break;
        }
        return 0;
    }

    inline void RegisterProfilingCallback()
    {
        // Match the ACLNN reporting module. CANN maps l0 + aicore-shape to the
        // L1 tensor-info bit for this module and accepts multiple callbacks.
        constexpr uint32_t nnopbase_module_id = 61;
        static const int32_t status = MsprofRegisterCallback(nnopbase_module_id, UpdateProfilingState);
        (void)status;
    }

    inline bool IsEnabled()
    {
        return (mode.load(std::memory_order_relaxed) & kShapes) != 0;
    }

    template <typename T>
    const at::Tensor* Tensor(const std::optional<T>& value)
    {
        return value ? &*value : nullptr;
    }

    struct TensorArg {
        TensorArg(const at::Tensor* tensor) : tensor(tensor) {}
        TensorArg(const at::Tensor& tensor) : TensorArg(&tensor) {}
        TensorArg(const std::optional<at::Tensor>& tensor) : TensorArg(Tensor(tensor)) {}
        TensorArg(const char* name, TensorArg arg, const char* loweredName = nullptr)
            : tensor(arg.tensor), name(name), loweredName(loweredName)
        {}

        const at::Tensor* tensor;
        const char* name = nullptr;
        const char* loweredName = nullptr;
    };

    using Inputs = std::initializer_list<TensorArg>;
    using Outputs = std::initializer_list<TensorArg>;

    struct WindowSize {
        int64_t left;
        int64_t right;
    };

    inline std::ostream& operator<<(std::ostream& out, WindowSize window)
    {
        return out << '[' << window.left << ',' << window.right << ']';
    }

    class Attribute {
      public:
        template <typename T>
        Attribute(const char* name, T value) : name_(name), value_(Encode(value))
        {}

        template <typename T>
        Attribute(const char* name, const std::optional<T>& value)
            : name_(name), value_(value ? Encode(*value) : Value{})
        {}

        void Write(std::ostream& out) const
        {
            std::visit(
                [&](const auto& value) {
                    if constexpr (!std::is_same_v<std::decay_t<decltype(value)>, std::monostate>) {
                        out << ' ' << name_ << '=' << value;
                    }
                },
                value_);
        }

      private:
        using Value = std::variant<std::monostate, bool, int64_t, uint64_t, double, WindowSize>;

        template <typename T>
        static Value Encode(T value)
        {
            if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
                return static_cast<std::conditional_t<std::is_signed_v<T>, int64_t, uint64_t>>(value);
            } else {
                return value;
            }
        }

        const char* name_;
        Value value_;
    };

    inline void WriteAttrs(std::ostream & out, std::initializer_list<Attribute> attrs)
    {
        for (const auto& attr : attrs) {
            attr.Write(out);
        }
    }

    template <typename T>
    std::optional<T> When(bool enabled, T value)
    {
        return enabled ? std::optional<T>(value) : std::nullopt;
    }

    template <typename... Writers>
    auto ConcatAttrs(Writers... writers)
    {
        return [=](std::ostream& out) { (writers(out), ...); };
    }

    inline void ReportAttributes(const char* kernel, uint64_t begin, const std::string& attributes)
    {
        if (attributes.empty() || (mode.load(std::memory_order_relaxed) & kAttributes) == 0) {
            return;
        }
        // The runtime accepts up to 126 message bytes per stamp.
        constexpr size_t maxMessageLength = 126;
        std::string message =
            std::string(kernel) + " launch=" + std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)) + ' ';
        message.reserve(maxMessageLength);
        const size_t prefix = message.size();
        const size_t capacity = maxMessageLength - prefix;
        const auto fields = "begin=" + std::to_string(begin) + attributes;
        std::string_view pending(fields);
        auto* stamp = aclprofCreateStamp();
        if (!stamp) {
            return;
        }
        while (!pending.empty()) {
            size_t count = pending.size();
            if (count > capacity) {
                count = pending.rfind(' ', capacity);
                if (count == std::string_view::npos) {
                    break;
                }
            }
            message.resize(prefix);
            message.append(pending.substr(0, count));
            if (aclprofSetStampTraceMessage(stamp, message.c_str(), static_cast<uint32_t>(message.size())) ==
                ACL_SUCCESS) {
                (void)aclprofMark(stamp);
            }
            pending.remove_prefix(count == pending.size() ? count : count + 1);
        }
        aclprofDestroyStamp(stamp);
    }

    inline aclDataType ProfileDataType(at::ScalarType type)
    {
        switch (type) {
        case at::kHalf:
            return ACL_FLOAT16;
        case at::kBFloat16:
            return ACL_BF16;
        case at::ScalarType::Float8_e4m3fn:
            return ACL_FLOAT8_E4M3FN;
        case at::kFloat:
            return ACL_FLOAT;
        case at::kInt:
            return ACL_INT32;
        case at::kByte:
            return ACL_UINT8;
        case at::kLong:
            return ACL_INT64;
        case at::kChar:
            return ACL_INT8;
        case at::kBool:
            return ACL_BOOL;
        default:
            return ACL_DT_UNDEFINED;
        }
    }

    class TensorInfo {
      public:
        TensorInfo(Inputs inputs, Outputs outputs)
        {
            if (IsEnabled()) {
                tensors_.reserve(inputs.size() + outputs.size());
                Append(inputs, MSPROF_GE_TENSOR_TYPE_INPUT);
                Append(outputs, MSPROF_GE_TENSOR_TYPE_OUTPUT);
            }
        }

        template <typename Writer>
        TensorInfo(const char* kernel, Inputs inputs, Outputs outputs, Writer&& write)
        {
            const unsigned active = mode.load(std::memory_order_relaxed);
            if ((active & kShapes) == 0) {
                return;
            }
            kernel_ = kernel;
            tensors_.reserve(inputs.size() + outputs.size());
            if ((active & kAttributes) != 0) {
                std::ostringstream attributes;
                attributes.imbue(std::locale::classic());
                attributes << std::boolalpha << std::setprecision(std::numeric_limits<float>::max_digits10);
                for (const auto& input : inputs) {
                    const size_t slot = tensors_.size();
                    if (AppendTensor(input.tensor, MSPROF_GE_TENSOR_TYPE_INPUT) && input.name) {
                        attributes << ' ' << input.name << "=Input[" << slot << ']';
                        if (input.loweredName) {
                            attributes << '(' << input.loweredName << ')';
                        }
                    }
                }
                write(attributes);
                attributes_ = attributes.str();
            } else {
                Append(inputs, MSPROF_GE_TENSOR_TYPE_INPUT);
            }
            Append(outputs, MSPROF_GE_TENSOR_TYPE_OUTPUT);
        }

        class LaunchRange {
          public:
            LaunchRange(const TensorInfo* profile, aclrtStream stream, uint32_t block_dim, bool software_node)
            {
                if (!profile || profile->tensors_.empty()) {
                    return;
                }
                const unsigned active = mode.load(std::memory_order_relaxed);
                if ((active & kShapes) == 0) {
                    return;
                }
                // CANN before 9.0 has no range-push API. Report the same descriptors
                // through the software node, which libmsprofiler already exports.
                if (!FA_PROFILE_RANGE_API || software_node || (active & kTaskL0TensorEvents) != 0) {
                    task_l0_profile_ = profile;
                    task_l0_begin_ = MsprofSysCycleTime();
                    return;
                }

#if FA_PROFILE_RANGE_API
                // Let CANN attach the descriptors to the node created by the
                // actual runtime launch on this stream and host thread.
                const uint64_t name = aclprofStr2Id("Refer_to_kernelName");
                if (name == std::numeric_limits<uint64_t>::max()) {
                    return;
                }
                info_ = {};
                info_.opNameId = name;
                info_.opTypeId = name;
                info_.tensorNum = static_cast<uint32_t>(profile->tensors_.size());
                info_.blockNums = block_dim;
                info_.stream = stream;
                // The API takes a mutable pointer but consumes this field as input.
                info_.tensors = const_cast<aclprofTensor*>(profile->tensors_.data());
                attributes_ = {};
                attributes_.version = ACL_PROF_EVENT_ATTR_VERSION;
                attributes_.size = sizeof(attributes_.message);
                attributes_.messageType = kTensorInfoMessage;
                attributes_.message.tensorInfo = &info_;
                pushed_ = aclprofRangePushEx(&attributes_) == ACL_SUCCESS;
#endif
            }

            LaunchRange(const LaunchRange&) = delete;
            LaunchRange& operator=(const LaunchRange&) = delete;

            ~LaunchRange()
            {
                Finish();
            }

            void Finish()
            {
                if (task_l0_begin_ != 0) {
                    task_l0_profile_->ReportTaskL0(task_l0_begin_);
                    task_l0_begin_ = 0;
                }
#if FA_PROFILE_RANGE_API
                if (pushed_) {
                    (void)aclprofRangePop();
                    pushed_ = false;
                }
#endif
            }

          private:
#if FA_PROFILE_RANGE_API
            aclprofTensorInfo info_{};
            aclprofEventAttributes attributes_{};
            bool pushed_ = false;
#endif
            const TensorInfo* task_l0_profile_ = nullptr;
            uint64_t task_l0_begin_ = 0;
        };

        template <typename Launch>
        void operator()(aclrtStream stream, uint32_t block_dim, Launch&& launch, bool software_node = false) const
        {
            const uint64_t begin = !attributes_.empty() && (mode.load(std::memory_order_relaxed) & kAttributes) != 0
                                       ? MsprofSysCycleTime()
                                       : 0;
            {
                LaunchRange range(this, stream, block_dim, software_node);
                launch();
            }
            if (begin != 0) {
                ReportAttributes(kernel_, begin, attributes_);
            }
        }

      private:
        void ReportTaskL0(uint64_t begin) const
        {
            const uint64_t end = MsprofSysCycleTime();
            constexpr char kernel_name_ref[] = "Refer_to_kernelName";
            const uint64_t item_id = MsprofGetHashId(kernel_name_ref, sizeof(kernel_name_ref) - 1);
            const auto tid = static_cast<uint32_t>(syscall(SYS_gettid));
            MsprofApi launch{};
            launch.level = MSPROF_REPORT_NODE_LEVEL;
            launch.type = MSPROF_REPORT_NODE_LAUNCH_TYPE;
            launch.threadId = tid;
            launch.beginTime = begin;
            launch.endTime = end;
            launch.itemId = item_id;
            if (MsprofReportApi(1, &launch) != 0) {
                return;
            }

            MsprofAdditionalInfo event{};
            event.level = launch.level;
            event.type = MSPROF_REPORT_NODE_TENSOR_INFO_TYPE;
            event.threadId = tid;
            event.timeStamp = begin + 1; // CANN's convention for additional software node records.
            static_assert(sizeof(MsprofTensorInfo) <= sizeof(event.data));
            event.dataLen = sizeof(MsprofTensorInfo);
            for (size_t offset = 0; offset < tensors_.size(); offset += MSPROF_GE_TENSOR_DATA_NUM) {
                MsprofTensorInfo batch{};
                batch.opName = item_id;
                batch.tensorNum = std::min<size_t>(tensors_.size() - offset, MSPROF_GE_TENSOR_DATA_NUM);
                for (uint32_t i = 0; i < batch.tensorNum; ++i) {
                    const auto& src = tensors_[offset + i];
                    auto& dst = batch.tensorData[i];
                    dst.tensorType = src.type;
                    dst.format = src.format;
                    dst.dataType = src.dataType;
                    std::copy_n(src.shape, src.shapeDim, dst.shape);
                }
                std::memcpy(event.data, &batch, sizeof(batch));
                (void)MsprofReportAdditionalInfo(1, &event, sizeof(event));
            }
        }

        bool AppendTensor(const at::Tensor* tensor, uint32_t direction)
        {
            if (!tensor || !tensor->defined() || tensor->device().type() != at::kPrivateUse1 ||
                tensor->dim() > MSPROF_GE_TENSOR_DATA_SHAPE_LEN) {
                return false;
            }
            const auto sizes = tensor->sizes();
            if (std::any_of(sizes.begin(), sizes.end(),
                            [](int64_t size) { return size > std::numeric_limits<uint32_t>::max(); })) {
                return false;
            }
            auto& desc = tensors_.emplace_back();
            desc.type = direction;
            desc.format = static_cast<uint32_t>(at_npu::native::get_npu_format(*tensor));
            desc.dataType = static_cast<uint32_t>(ProfileDataType(tensor->scalar_type()));
            desc.shapeDim = static_cast<uint32_t>(tensor->dim());
            std::copy(sizes.begin(), sizes.end(), desc.shape);
            return true;
        }

        void Append(std::initializer_list<TensorArg> tensors, uint32_t direction)
        {
            for (const auto& tensor : tensors) {
                AppendTensor(tensor.tensor, direction);
            }
        }

        const char* kernel_ = nullptr;
        std::string attributes_;
        // OpCommand can launch on a different Host thread. Keep descriptors by value.
        std::vector<aclprofTensor> tensors_;
    };

    inline std::shared_ptr<const TensorInfo> ShareTensors(Inputs inputs, Outputs outputs)
    {
        return IsEnabled() ? std::make_shared<const TensorInfo>(inputs, outputs) : nullptr;
    }

    template <typename Launch>
    void LaunchWithProfile(const std::shared_ptr<const TensorInfo>& profile, aclrtStream stream, uint32_t block_dim,
                           Launch&& launch)
    {
        if (profile) {
            (*profile)(stream, block_dim, launch);
        } else {
            launch();
        }
    }

} // namespace fa_profile

// The launch helper copies tensor metadata before queuing the work. Attribute
// expressions are evaluated there only when the profiling trace is enabled.
#define FA_DFX_IN(...) (::fa_profile::Inputs{__VA_ARGS__})
#define FA_DFX_OUT(...) (::fa_profile::Outputs{__VA_ARGS__})
#define FA_DFX_ATTRS(...) [&](std::ostream& fa_dfx_fields) { ::fa_profile::WriteAttrs(fa_dfx_fields, {__VA_ARGS__}); }
