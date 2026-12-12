// Copyright (c) 2026, Minghua Shen.

#ifndef FA4_KV_STACK_CONFIG_H
#define FA4_KV_STACK_CONFIG_H

#include <cstdint>

// Single source of truth for FA4 KV stack length shared across host
// (flash_api.cpp), AICPU metadata/split helpers (fa_metadata_args.h /
// fa_split.h), and AscendC kernels (kernel_common.hpp / online_softmax.hpp).
// Override uniformly across all TUs via compiler flags (e.g.
// -DFA4_MAX_KV_STACK_LEN=1024).
#ifndef FA4_MAX_KV_STACK_LEN
#define FA4_MAX_KV_STACK_LEN 512
#endif
static_assert(FA4_MAX_KV_STACK_LEN == 512 || FA4_MAX_KV_STACK_LEN == 1024,
              "FA4_MAX_KV_STACK_LEN must be 512 or 1024");

namespace fa4_config {
constexpr uint32_t Q_TILE_CEIL = 128;
constexpr uint32_t MAX_KV_STACK_LEN = FA4_MAX_KV_STACK_LEN;
} // namespace fa4_config

#endif // FA4_KV_STACK_CONFIG_H
