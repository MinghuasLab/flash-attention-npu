// Copyright (c) 2026, Minghua Shen.
//
// Host-side declaration of this extension's AICPU kernel launcher, defined in
// aicpu_launch.cpp. flash_api.cpp is a host TU - torch >= 2.14 headers need
// C++20, which the bisheng ASC frontend cannot parse - so it calls this
// instead of using ASC launch syntax or the aicpu kernel declarations
// directly.
#pragma once

#include <cstddef>

#include "acl/acl_rt.h"

namespace fa_aicpu {
// ComputeFAMetadata<<<1, nullptr, aicpu_stream>>>(args, size)
void fa_metadata_950_v3_launch(void* args, unsigned long size, void* aicpu_stream);
// ComputeFAGTilingProbe<<<1, nullptr, stream>>>(args, size) — backward tiling probe
void fa_tiling_probe_launch(void* args, unsigned long size, void* stream);
aclError fa_tiling_probe_launch_with_host_args(aclrtFuncHandle function, aclrtStream stream, void* args,
                                               std::size_t size);
} // namespace fa_aicpu
