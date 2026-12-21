// Copyright (c) 2026, Minghua Shen.
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

struct FwdLaunchArgs;

namespace fa3_mask {

// Shared by the host compiler and the ASC frontend. Only the tree kernel
// receives this extension. Strides describe padded rows in bytes.
struct TreeArgs {
    uint8_t* mask;
    uint8_t* packed;
    uint64_t maskStride;
    uint64_t packedStride;
};

static_assert(std::is_trivially_copyable<TreeArgs>::value && std::is_standard_layout<TreeArgs>::value,
              "TreeArgs must be safe to pass across frontends");
static_assert(sizeof(TreeArgs) == 32 && offsetof(TreeArgs, packed) == 8 && offsetof(TreeArgs, maskStride) == 16 &&
                  offsetof(TreeArgs, packedStride) == 24,
              "cross-frontend tree launch ABI");

void launch_tree_fwd(const FwdLaunchArgs& args, const TreeArgs& tree);

} // namespace fa3_mask
