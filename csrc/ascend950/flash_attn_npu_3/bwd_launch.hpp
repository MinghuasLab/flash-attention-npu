// Copyright (c) 2026, Minghua Shen.
//
// Host/device boundary of the 950 backward launch of the v3 API extension.
// mha_bwd.cpp is compiled as part of the host TU flash_api.cpp
// (torch >= 2.14 headers need C++20, which the bisheng ASC frontend cannot
// parse), so it fills Bwd950LaunchArgs with plain pointers and calls
// bwd_dispatch_950(), defined in bwd_launch.cpp (ASC TU), which owns the
// FlashAttentionV3Bwd950 and FlashAttentionV3BwdMla950 template instantiations.
// The D>256 partial-resident kernel keeps its own boundary in
// fag_bwd_d512_partial_host.hpp and does not use this struct.
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include "acl/acl.h"

namespace fa950 {
enum class Bwd950Layout : int32_t {
    BSND = 0,
    TND = 1,
    BNSD = 2,
};

struct Bwd950LaunchArgs {
    uint32_t launch_cores;
    aclrtStream stream;
    bool is_bf16;
    Bwd950Layout layout;
    bool has_attn_mask;
    bool deterministic;
    bool has_softcap;
    // General kernel only: true selects SINGLE_VEC (NO_SPLIT Fixpipe + AIV0-only
    // handshake), from the tiling's shortQ / shortBiDir flags.
    bool single_vec;
    // Selects the MLA-absorbed kernel family; single_vec is unused there.
    bool is_mla;
    // Non-zero selects the planned column schedule (AICPU plan kind / host
    // tiling columnPlanKind); plan kind 4 is causal. The layout is fixed to
    // TND on that path.
    uint32_t column_plan_kind;
    uint8_t* dout;
    uint8_t* q;
    uint8_t* k;
    uint8_t* v;
    uint8_t* out;
    uint8_t* mask; // nullptr when !has_attn_mask
    uint8_t* softmax_lse;
    uint8_t* cu_q;       // nullptr when not varlen
    uint8_t* cu_k;       // nullptr when not varlen
    uint8_t* seq_used_q; // may be nullptr
    uint8_t* seq_used_k; // may be nullptr
    uint8_t* dq;
    uint8_t* dk;
    uint8_t* dv;
    uint8_t* workspace;
    uint8_t* tiling;
};

// The field offsets written by mha_bwd.cpp (host frontend) must match the ones
// read by bwd_launch.cpp (ASC frontend). Both toolchains compile this header —
// the ASC frontend with -std=c++17, the host frontend with -std=c++17 or C++20
// (torch >= 2.14) — so the pinned offsets below turn any layout divergence on
// either side into a compile error instead of a silent cross-frontend mismatch.
static_assert(std::is_trivially_copyable<Bwd950LaunchArgs>::value,
              "Bwd950LaunchArgs must stay trivially copyable (cross-frontend launch ABI)");
static_assert(std::is_standard_layout<Bwd950LaunchArgs>::value,
              "Bwd950LaunchArgs must stay standard-layout (field offsets are part of the ABI)");
static_assert(offsetof(Bwd950LaunchArgs, launch_cores) == 0, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, stream) == 8, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, is_bf16) == 16, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, layout) == 20, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, has_attn_mask) == 24, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, deterministic) == 25, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, has_softcap) == 26, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, single_vec) == 27, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, is_mla) == 28, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, column_plan_kind) == 32, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, dout) == 40, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, q) == 48, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, k) == 56, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, v) == 64, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, out) == 72, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, mask) == 80, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, softmax_lse) == 88, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, cu_q) == 96, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, cu_k) == 104, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, seq_used_q) == 112, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, seq_used_k) == 120, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, dq) == 128, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, dk) == 136, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, dv) == 144, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, workspace) == 152, "cross-frontend launch ABI");
static_assert(offsetof(Bwd950LaunchArgs, tiling) == 160, "cross-frontend launch ABI");
static_assert(sizeof(Bwd950LaunchArgs) == 168, "cross-frontend launch ABI");

void bwd_dispatch_950(const Bwd950LaunchArgs& a);
} // namespace fa950
