// Copyright (c) 2026, Minghua Shen.

#pragma once

#include <functional>
#include <utility>

#include "fa_profile.hpp"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace fa_profile __attribute__((visibility("hidden"))) {

    // The ASC dispatch calls the host OpCommand bridge synchronously. Capture
    // the descriptors there so the queued launch owns them even on another thread.
    class DispatchProfile {
      public:
        DispatchProfile(aclrtStream stream, uint32_t block_dim, Inputs inputs, Outputs outputs)
            : profile_(ShareTensors(inputs, outputs)), stream_(stream), block_dim_(block_dim),
              previous_(std::exchange(current_, this))
        {}
        DispatchProfile(const DispatchProfile&) = delete;
        DispatchProfile& operator=(const DispatchProfile&) = delete;

        ~DispatchProfile()
        {
            current_ = previous_;
        }

        static void RunOpApiV2(const char* op_name, const std::function<int()>& fn)
        {
            if (current_ == nullptr || !current_->profile_) {
                at_npu::native::OpCommand::RunOpApiV2(op_name, fn);
                return;
            }
            auto launch = [profile = current_->profile_, stream = current_->stream_, block_dim = current_->block_dim_,
                           fn]() {
                int status = 0;
                LaunchWithProfile(profile, stream, block_dim, [&] { status = fn(); });
                return status;
            };
            at_npu::native::OpCommand::RunOpApiV2(op_name, launch);
        }

      private:
        const std::shared_ptr<const TensorInfo> profile_;
        const aclrtStream stream_;
        const uint32_t block_dim_;
        const DispatchProfile* const previous_;
        static inline thread_local const DispatchProfile* current_ = nullptr;
    };

    template <typename Launch>
    void RunDispatch(aclrtStream stream, uint32_t block_dim, Inputs inputs, Outputs outputs, Launch&& launch)
    {
        const DispatchProfile profile(stream, block_dim, inputs, outputs);
        std::forward<Launch>(launch)();
    }

} // namespace fa_profile
