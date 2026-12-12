// Copyright (c) 2026, Minghua Shen.

// Keep kernel definitions in the generated dtype/layout/softcap
// translation units. The Python binding only needs this launch interface.

#pragma once

#include <cstdint>
#include "acl/acl.h"

struct BwdLaunchArgs {
    uint32_t blockDim;
    aclrtStream aclStream;
    uint64_t fftsAddr;
    bool is_bf16;
    bool is_softcap;
    bool has_attn_mask;
    bool deterministic;
    bool original_qk_gt_v;      // Semantic head dimensions before API padding.
    uint32_t qk_headdim_kernel; // 64 / 128 / 192 / 256 / 512
    uint32_t v_headdim_kernel;  // v/dout headdim 桶值；qk > v 时走 MLA 专用配置（host 保证 qk<=192、v<=128）
    uint8_t* dOutDevice;
    uint8_t* qDevice;
    uint8_t* kDevice;
    uint8_t* vDevice;
    uint8_t* outDevice;
    uint8_t* attenMaskDevice; // may be nullptr when has_attn_mask is false
    uint8_t* softMaxLseDevice;
    uint8_t* cuSeqQlenDevice;  // may be nullptr in BSND mode
    uint8_t* cuSeqKvlenDevice; // may be nullptr in BSND mode
    uint8_t* seqUsedQDevice;   // per-batch used Q lengths (seqused_q); nullptr when absent
    uint8_t* seqUsedKvDevice;  // per-batch used KV lengths (seqused_k); nullptr when absent
    uint8_t* dqDevice;
    uint8_t* dkDevice;
    uint8_t* dvDevice;
    uint8_t* workspaceDevice;
    uint8_t* tilingDevice;
};

void launch_bwd_paired_kv(const BwdLaunchArgs& args, uint8_t* scoreWorkspace, bool isTnd);

template <typename DType, uint32_t kInputLayout, bool HasSoftcap>
void bwd_dispatch_run(const BwdLaunchArgs& a);

template <uint32_t kInputLayout>
inline void launch_bwd(const BwdLaunchArgs& a)
{
    if (a.is_bf16) {
        if (a.is_softcap) {
            bwd_dispatch_run<bfloat16_t, kInputLayout, true>(a);
        } else {
            bwd_dispatch_run<bfloat16_t, kInputLayout, false>(a);
        }
    } else if (a.is_softcap) {
        bwd_dispatch_run<half, kInputLayout, true>(a);
    } else {
        bwd_dispatch_run<half, kInputLayout, false>(a);
    }
}
