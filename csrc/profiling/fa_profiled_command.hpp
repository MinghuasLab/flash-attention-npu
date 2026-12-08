// Copyright (c) 2026, Minghua Shen.

#pragma once

#include <cstddef>
#include <type_traits>
#include <utility>

#include "fa_aicpu_profile.hpp"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace fa_profile __attribute__((visibility("hidden"))) {

    template <typename Launch>
    void LaunchAiCore(aclrtStream stream, uint32_t blocks, const TensorInfo& profile, Launch&& launch)
    {
        profile(stream, blocks, std::forward<Launch>(launch));
    }

    template <typename Launch>
    void RunAiCore(const char* op, aclrtStream stream, uint32_t blocks, TensorInfo profile, Launch launch)
    {
        static_assert(std::is_void_v<std::invoke_result_t<Launch&>>);
        auto task = [stream, blocks, profile = std::move(profile), launch = std::move(launch)]() mutable {
            LaunchAiCore(stream, blocks, profile, launch);
            return 0;
        };
        at_npu::native::OpCommand::RunOpApiV2(op, task);
    }

    // CANN does not attach tensor ranges to HostArgs launches. Report a software node for the same submission.
    inline aclError LaunchAiCpuWithHostArgs(aclrtFuncHandle function, aclrtStream stream, uint32_t blocks, void* args,
                                            std::size_t size, const TensorInfo& profile)
    {
        aclError status = ACL_SUCCESS;
        profile(
            stream, blocks,
            [&] { status = aclrtLaunchKernelWithHostArgs(function, blocks, stream, nullptr, args, size, nullptr, 0); },
            /*software_node=*/true);
        return status;
    }

    template <typename Launch>
    void RunAiCpu(const char* op, TensorInfo profile, Launch launch)
    {
        static_assert(std::is_void_v<std::invoke_result_t<Launch&>>);
        auto task = [profile = std::move(profile), launch = std::move(launch)]() mutable {
            LaunchAiCpu(profile, launch);
            return 0;
        };
        at_npu::native::OpCommand::RunOpApiV2(op, task);
    }

} // namespace fa_profile
