# Copyright (c) 2026, Minghua Shen.

from contextlib import nullcontext
from types import SimpleNamespace

from torch._subclasses.fake_tensor import FakeTensorMode

import os
import numpy as np
import torch
import torch_npu
import pytest

if "Ascend950" in (torch_npu.npu.get_device_name() if torch_npu.npu.device_count() > 0 else ""):
    pytest.skip("flash_attn_npu (v2) not supported on Ascend950", allow_module_level=True)

from flash_attn_npu import (
    flash_attn_func,
    flash_attn_kvpacked_func,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
    flash_attn_varlen_kvpacked_func,
    flash_attn_varlen_qkvpacked_func,
    flash_attn_with_kvcache,
)
from tests.common.attention_ref import (
    cached_autograd_grads,
    ref_flash_attention_pair,
)
from flash_attn_npu.flash_attn_npu_interface import (
    _flash_attn_backward,
    _flash_attn_varlen_backward,
)
from tests.common.compare import assert_fa_close
from tests.common.test_utils import (
    gather_paged_kv,
    gather_paged_kv_batch,
    make_alibi_slopes,
    make_attention_inputs,
    make_block_table,
    make_cu_seqlens,
    make_golden_attention_mask,
    make_paged_kv_cache,
    make_packed_random_tensor,
    make_padded_varlen_mask,
    make_random_tensor,
    pad_packed_tensor,
    make_varlen_seqlens,
    check_kvcache_inplace,
)

# flash_attn_with_kvcache test parameters
# Single-option parameters: fixed values
# batch_size: [2]
# block_size: [128]

# Two-option parameters
# data_type: [torch.float16, torch.bfloat16]
# is_causal: [False, True]
# cache_mode: [0, 1]

# Multi-option parameters: grouped values
# softcap,num_heads,kv_heads: A=[(0.0,6,6), (0.0,6,1), (0.0,6,3), (2.0,6,6), (2.0,6,1), (2.0,6,3)]
# head_size: A=[32, 64, 128], B=[59, 80, 256]
# q_seqlen,kv_seqlen: A=[(1,128), (64,256), (3,799), (3,1024), (16,20000), (16,131072)], B=[(128,128), (1,339), (64,800), (64,2048), (1,131072)]
# window_size_left,window_size_right: A=[(-1,-1), (512,0)], B=[(0,256), (542,647)]

# Additional coverage: tiny head sizes 1/2/4, large-GQA decode, and special SWA windows

# kv 131072 is kept only in a few rows per mode, other rows demoted to 16383 for CI time
test_cases = [
    # data_type=torch.float16, is_causal=False, cache_mode=0
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=A
    (torch.float16, 2, 6, 6, 16, 16383, 64, 0, 128, False, 512, 0, 2.0, False, False),
    (torch.float16, 2, 6, 3, 1, 128, 128, 0, 128, False, -1, -1, 0.0, False, False),
    (torch.float16, 2, 6, 6, 3, 799, 64, 0, 128, False, -1, -1, 0.0, False, False),
    (torch.float16, 2, 6, 3, 64, 256, 128, 0, 128, False, 512, 0, 2.0, False, False),
    (torch.float16, 2, 6, 1, 16, 20000, 32, 0, 128, False, -1, -1, 2.0, False, False),
    (torch.float16, 2, 6, 1, 3, 1024, 32, 0, 128, False, 512, 0, 0.0, False, False),
    # data_type=torch.bfloat16, is_causal=False, cache_mode=0
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=B
    (torch.bfloat16, 2, 6, 3, 1, 128, 128, 0, 128, False, 0, 256, 0.0, False, False),
    (torch.bfloat16, 2, 6, 3, 64, 256, 128, 0, 128, False, 542, 647, 2.0, False, False),
    (torch.bfloat16, 2, 6, 6, 3, 799, 64, 0, 128, False, 542, 647, 2.0, False, False),
    (torch.bfloat16, 2, 6, 6, 16, 20000, 64, 0, 128, False, 0, 256, 0.0, False, False),
    (torch.bfloat16, 2, 6, 1, 3, 1024, 32, 0, 128, False, 542, 647, 0.0, False, False),
    (torch.bfloat16, 2, 6, 1, 16, 16383, 32, 0, 128, False, 0, 256, 2.0, False, False),
    # data_type=torch.float16, is_causal=True, cache_mode=0
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=A
    (torch.float16, 2, 6, 3, 64, 800, 64, 0, 128, True, 512, 0, 2.0, False, False),
    (torch.float16, 2, 6, 6, 1, 131072, 32, 0, 128, True, 512, 0, 2.0, False, False),
    (torch.float16, 2, 6, 1, 1, 339, 128, 0, 128, True, 512, 0, 0.0, False, False),
    (torch.float16, 2, 6, 3, 64, 2048, 64, 0, 128, True, -1, -1, 0.0, False, False),
    (torch.float16, 2, 6, 6, 64, 800, 32, 0, 128, True, -1, -1, 0.0, False, False),
    (torch.float16, 2, 6, 1, 128, 128, 128, 0, 128, True, -1, -1, 2.0, False, False),
    # data_type=torch.bfloat16, is_causal=True, cache_mode=0
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=B
    (torch.bfloat16, 2, 6, 1, 128, 128, 64, 0, 128, True, 0, 256, 0.0, False, False),
    (torch.bfloat16, 2, 6, 6, 64, 800, 32, 0, 128, True, 0, 256, 2.0, False, False),
    (torch.bfloat16, 2, 6, 1, 1, 339, 64, 0, 128, True, 542, 647, 2.0, False, False),
    (torch.bfloat16, 2, 6, 6, 64, 2048, 32, 0, 128, True, 542, 647, 0.0, False, False),
    (torch.bfloat16, 2, 6, 3, 1, 16383, 128, 0, 128, True, 542, 647, 0.0, False, False),
    (torch.bfloat16, 2, 6, 3, 64, 2048, 128, 0, 128, True, 0, 256, 2.0, False, False),
    # data_type=torch.float16, is_causal=False, cache_mode=1
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=A
    (torch.float16, 2, 6, 1, 3, 799, 59, 1, 128, False, 512, 0, 0.0, False, False),
    (torch.float16, 2, 6, 6, 16, 16383, 80, 1, 128, False, 512, 0, 2.0, False, False),
    (torch.float16, 2, 6, 1, 16, 20000, 59, 1, 128, False, -1, -1, 2.0, False, False),
    (torch.float16, 2, 6, 3, 3, 1024, 256, 1, 128, False, 512, 0, 2.0, False, False),
    (torch.float16, 2, 6, 6, 1, 128, 80, 1, 128, False, -1, -1, 0.0, False, False),
    (torch.float16, 2, 6, 3, 64, 256, 256, 1, 128, False, -1, -1, 0.0, False, False),
    # data_type=torch.bfloat16, is_causal=False, cache_mode=1
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=B
    (torch.bfloat16, 2, 6, 1, 1, 128, 80, 1, 128, False, 0, 256, 2.0, False, False),
    (torch.bfloat16, 2, 6, 3, 64, 256, 256, 1, 128, False, 0, 256, 0.0, False, False),
    (torch.bfloat16, 2, 6, 6, 3, 799, 59, 1, 128, False, 0, 256, 0.0, False, False),
    (torch.bfloat16, 2, 6, 1, 16, 20000, 80, 1, 128, False, 542, 647, 0.0, False, False),
    (torch.bfloat16, 2, 6, 3, 3, 1024, 256, 1, 128, False, 542, 647, 2.0, False, False),
    (torch.bfloat16, 2, 6, 6, 16, 16383, 59, 1, 128, False, 542, 647, 2.0, False, False),
    # data_type=torch.float16, is_causal=True, cache_mode=1
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=A
    (torch.float16, 2, 6, 1, 128, 128, 80, 1, 128, True, 512, 0, 2.0, False, False),
    (torch.float16, 2, 6, 6, 1, 16383, 59, 1, 128, True, 512, 0, 0.0, False, False),
    (torch.float16, 2, 6, 3, 1, 131072, 256, 1, 128, True, -1, -1, 2.0, False, False),
    (torch.float16, 2, 6, 6, 64, 2048, 59, 1, 128, True, -1, -1, 2.0, False, False),
    (torch.float16, 2, 6, 3, 64, 800, 256, 1, 128, True, 512, 0, 0.0, False, False),
    (torch.float16, 2, 6, 1, 1, 339, 80, 1, 128, True, -1, -1, 0.0, False, False),
    # data_type=torch.bfloat16, is_causal=True, cache_mode=1
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=B
    (torch.bfloat16, 2, 6, 3, 1, 339, 256, 1, 128, True, 542, 647, 0.0, False, False),
    (torch.bfloat16, 2, 6, 1, 64, 2048, 59, 1, 128, True, 0, 256, 0.0, False, False),
    (torch.bfloat16, 2, 6, 1, 1, 131072, 59, 1, 128, True, 542, 647, 2.0, False, False),
    (torch.bfloat16, 2, 6, 6, 128, 128, 80, 1, 128, True, 542, 647, 0.0, False, False),
    (torch.bfloat16, 2, 6, 6, 64, 800, 80, 1, 128, True, 0, 256, 2.0, False, False),
    (torch.bfloat16, 2, 6, 3, 128, 128, 256, 1, 128, True, 0, 256, 2.0, False, False),
    # Tiny head sizes: 1, 2, and 4
    (torch.bfloat16, 2, 6, 6, 256, 512, 1, 0, 128, True, -1, -1, 0.0, False, False),
    (torch.bfloat16, 2, 6, 6, 256, 512, 2, 0, 128, True, -1, -1, 0.0, False, False),
    (torch.bfloat16, 2, 6, 6, 256, 512, 4, 0, 128, True, -1, -1, 0.0, False, False),
    # Large num_heads/GQA decode: (64,8), (128,16), and (512,1)
    (torch.bfloat16, 2, 64, 8, 1, 2048, 128, 1, 128, True, -1, -1, 0.0, False, False),
    (torch.bfloat16, 2, 128, 16, 1, 2048, 128, 1, 128, True, -1, -1, 0.0, False, False),
    (torch.float16, 2, 512, 1, 1, 1024, 128, 1, 128, True, -1, -1, 0.0, False, False),
    # Special SWA windows: (826,973), (127,0), (65,412), (59,571), (746,16), and (512,0)
    (torch.float16, 2, 6, 6, 512, 1024, 128, 0, 128, True, 826, 973, 0.0, False, False),
    (torch.bfloat16, 2, 6, 6, 512, 512, 128, 0, 128, True, 127, 0, 0.0, False, False),
    (torch.float16, 2, 6, 6, 512, 512, 128, 0, 128, False, 65, 412, 0.0, False, False),
    (torch.bfloat16, 2, 6, 6, 256, 512, 128, 0, 128, False, 59, 571, 0.0, False, False),
    (torch.float16, 2, 6, 6, 512, 1024, 128, 1, 128, True, 746, 16, 0.0, False, False),
    (torch.bfloat16, 2, 6, 6, 1024, 1024, 128, 1, 128, True, 512, 0, 0.0, False, False),
    # Additional negative-side windows with KV-cache: (508,-256) and (-128,864)
    (torch.bfloat16, 2, 6, 6, 512, 512, 128, 1, 128, False, 508, -256, 0.0, False, False),
    (torch.bfloat16, 1, 13, 1, 17, 1, 1, 1, 128, False, 0, 0, 0.0, False, False),
    (torch.float16, 2, 6, 6, 512, 512, 128, 1, 128, True, -128, 864, 0.0, False, False),
    # ALiBi
    (torch.float16, 1, 4, 4, 512, 512, 128, 0, 128, False, -1, -1, 0.0, True, False),
    (torch.bfloat16, 2, 8, 8, 1024, 2077, 128, 0, 128, True, -1, -1, 0.0, True, False),
    (torch.float16, 4, 8, 2, 257, 257, 128, 0, 128, False, -1, -1, 0.0, True, False),
    (torch.bfloat16, 2, 10, 2, 256, 256, 128, 0, 128, True, -1, -1, 0.0, True, False),
    (torch.bfloat16, 1, 4, 4, 512, 1024, 128, 0, 128, False, -1, -1, 0.0, True, False),
    (torch.float16, 2, 8, 2, 513, 513, 128, 0, 128, False, -1, -1, 30.0, True, False),
    (torch.bfloat16, 4, 16, 4, 512, 512, 128, 0, 128, True, -1, -1, 50.0, True, False),
    (torch.bfloat16, 1, 4, 2, 257, 257, 256, 0, 128, True, -1, -1, 30.0, True, False),
    # ALiBi crossed with unaligned D and 127/129 or 511/513 split boundaries.
    (torch.float16, 3, 10, 2, 129, 513, 59, 0, 128, False, -1, -1, 0.0, True, False),
    # Flash Decode odd-Sq dispatch: 3/5/7/11/13/15 and GQA groups 4/8.
    (torch.bfloat16, 1, 32, 4, 3, 2048, 128, 1, 128, False, -1, -1, 0.0, False, False),
    (torch.bfloat16, 2, 16, 2, 5, 4096, 128, 1, 128, True, -1, -1, 0.0, False, False),
    (torch.bfloat16, 1, 64, 4, 7, 2048, 128, 1, 128, False, -1, -1, 0.0, False, False),
    (torch.bfloat16, 1, 32, 4, 11, 4096, 128, 1, 128, False, -1, -1, 0.0, False, False),
    (torch.bfloat16, 1, 32, 8, 13, 2048, 256, 1, 128, False, -1, -1, 0.0, False, False),
    (torch.bfloat16, 2, 16, 2, 15, 2048, 128, 1, 128, True, -1, -1, 0.0, False, False),
    # Non-default batch/head scheduling and GQA group transitions.
    (torch.bfloat16, 4, 32, 8, 1, 2048, 128, 0, 128, False, -1, -1, 0.0, False, False),
    (torch.bfloat16, 8, 64, 8, 1, 4096, 128, 0, 128, False, -1, -1, 0.0, False, False),
    (torch.bfloat16, 4, 64, 16, 16, 1024, 128, 0, 128, True, -1, -1, 0.0, False, False),
    (torch.bfloat16, 8, 128, 16, 32, 2048, 128, 0, 128, False, -1, -1, 0.0, False, False),
    (torch.bfloat16, 4, 64, 8, 64, 4096, 128, 0, 128, False, -1, -1, 0.0, False, False),
    (torch.bfloat16, 4, 64, 4, 32, 512, 128, 0, 128, False, -1, -1, 0.0, False, False),
    # Historical shape/window regressions: large heads, tiny D, and Sq/Sk asymmetry.
    (torch.float16, 1, 64, 1, 1, 1024, 128, 0, 128, True, 542, 647, 0.0, False, False),
    (torch.float16, 1, 128, 1, 1, 1024, 128, 0, 128, True, 542, 647, 0.0, False, False),
    (torch.float16, 1, 512, 1, 1, 1024, 4, 0, 128, True, 542, 647, 0.0, False, False),
    (torch.float16, 16, 2, 2, 4096, 2, 128, 0, 128, False, 65, 412, 0.0, False, False),
    (torch.float16, 4, 4, 2, 4, 4096, 1, 0, 128, False, 826, 973, 0.0, False, False),
    (torch.float16, 4, 4, 2, 4, 4096, 1, 0, 128, True, 826, 973, 0.0, False, False),
    # softcap=30 across dense/paged, decode/multi-token, and aligned/unaligned D.
    (torch.bfloat16, 4, 64, 4, 32, 512, 128, 0, 128, False, -1, -1, 30.0, False, False),
    (torch.bfloat16, 2, 64, 8, 1, 4096, 256, 0, 128, False, -1, -1, 30.0, False, False),
    (torch.bfloat16, 1, 32, 4, 1, 2048, 128, 1, 128, False, -1, -1, 30.0, False, False),
    (torch.bfloat16, 1, 32, 4, 4, 2048, 128, 1, 128, False, -1, -1, 30.0, False, False),
    (torch.bfloat16, 1, 64, 4, 8, 2048, 128, 1, 128, True, -1, -1, 30.0, False, False),
    (torch.bfloat16, 1, 32, 8, 13, 2048, 256, 1, 128, False, -1, -1, 30.0, False, False),
    # ATK supplement: large/asymmetric shapes and non-standard GQA heads.
    (torch.float16, 4, 16, 2, 136, 129, 151, 0, 128, False, -1, -1, 0.0, False, False),
    (torch.float16, 1, 16, 2, 256, 192, 192, 1, 128, True, -1, -1, 0.0, False, False),
    (torch.float16, 1, 16, 2, 1024, 128, 201, 0, 128, False, -1, -1, 0.0, False, False),
    (torch.bfloat16, 2, 24, 2, 6, 2048, 128, 0, 128, False, -1, -1, 0.0, False, False),
    (torch.bfloat16, 2, 40, 2, 10, 2048, 128, 1, 128, False, -1, -1, 0.0, False, False),
    (torch.bfloat16, 4, 48, 4, 9, 4096, 128, 1, 128, True, -1, -1, 0.0, False, False),
    # Split boundaries 127/129 and 511/513 crossed with odd batch and non-aligned D.
    (torch.float16, 3, 10, 2, 127, 129, 35, 0, 128, False, -1, -1, 0.0, False, False),
    (torch.bfloat16, 5, 24, 4, 129, 127, 59, 1, 128, True, -1, -1, 0.0, False, False),
    (torch.float16, 7, 40, 8, 511, 513, 101, 0, 128, True, -1, -1, 0.0, False, False),
    (torch.bfloat16, 8, 48, 4, 513, 511, 111, 1, 128, False, -1, -1, 0.0, False, False),
    # 8K KV MQA/GQA dtype symmetry.
    (torch.float16, 3, 5, 1, 15, 8192, 151, 0, 128, False, -1, -1, 0.0, False, False),
    (torch.bfloat16, 4, 10, 1, 65, 8192, 201, 1, 128, True, -1, -1, 0.0, False, False),
    # Boundary SWA windows with MHA/GQA and non-default batch.
    (torch.float16, 16, 8, 8, 128, 129, 224, 0, 128, False, 127, 0, 0.0, False, False),
    (torch.bfloat16, 5, 6, 3, 129, 512, 256, 1, 128, False, 511, 0, 0.0, False, False),
    # Maximum practical batch tier with a minimal tensor footprint.
    (torch.float16, 64, 1, 1, 1, 1, 1, 0, 128, False, -1, -1, 0.0, False, False),
    # Cache-update path: new_kv=True appends k_new/v_new to the existing KV cache.
    (torch.bfloat16, 1, 32, 4, 1, 2048, 128, 1, 128, False, -1, -1, 0.0, False, True),
    (torch.bfloat16, 2, 16, 2, 1, 4096, 128, 1, 128, True, -1, -1, 0.0, False, True),
    (torch.bfloat16, 1, 16, 2, 1024, 2048, 128, 1, 128, True, -1, -1, 0.0, False, True),
    (torch.bfloat16, 2, 4, 2, 513, 2048, 128, 1, 128, False, -1, -1, 0.0, False, True),
    (torch.bfloat16, 1, 16, 2, 128, 2048, 128, 0, 128, False, -1, -1, 0.0, True, True),
    (torch.bfloat16, 1, 8, 2, 512, 1024, 128, 0, 128, True, -1, -1, 0.0, True, True),
    (torch.bfloat16, 1, 16, 2, 128, 2048, 128, 0, 128, False, -1, -1, 0.0, False, True),
    (torch.bfloat16, 1, 8, 2, 512, 1024, 128, 0, 128, True, -1, -1, 0.0, False, True),
    # new_kv=True dtype symmetry at 127/129 and 511/513 cache-update boundaries.
    (torch.float16, 3, 10, 2, 127, 513, 64, 1, 128, False, -1, -1, 0.0, False, True),
    (torch.bfloat16, 5, 24, 4, 129, 511, 256, 0, 128, True, -1, -1, 0.0, False, True),
]


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, cache_mode, block_size, is_causal, window_size_left, window_size_right, softcap, use_alibi, new_kv",
    test_cases,
)
def test_fa_kvcache_ops(
    data_type,
    batch_size,
    num_heads,
    kv_heads,
    q_seqlen,
    kv_seqlen,
    head_size,
    cache_mode,
    block_size,
    is_causal,
    window_size_left,
    window_size_right,
    softcap,
    use_alibi,
    new_kv,
):
    block_size = 128
    query = make_random_tensor(
        (batch_size, q_seqlen, num_heads, head_size), data_type, device="npu", requires_grad=True
    )
    key_cache = None
    value_cache = None
    block_tables = None
    if cache_mode == 1:
        # make_paged_kv_cache allocates physical blocks from kv_seqlen so long
        # KV cases cannot make block_table reference nonexistent blocks and
        # trigger an AICore DDR overrun.
        key_cache, value_cache = make_paged_kv_cache(
            batch_size, kv_seqlen, block_size, kv_heads, head_size, data_type, device="npu"
        )
        block_tables = make_block_table(batch_size, kv_seqlen, block_size).npu()
    else:
        key_cache = make_random_tensor(
            (batch_size, kv_seqlen, kv_heads, head_size), data_type, device="npu"
        )
        value_cache = make_random_tensor(
            (batch_size, kv_seqlen, kv_heads, head_size), data_type, device="npu"
        )
        block_tables = None
    kv_seqlen_list = [kv_seqlen] * batch_size
    scale = 1.0 / (head_size**0.5)
    is_rotary_interleaved = False
    num_splits = 0
    if new_kv:
        # Append-KV: per-batch old length (causal: old % 512 == 0).
        new_seqlen = min(q_seqlen, max(1, kv_seqlen // 2))
        capacity = (
            ((kv_seqlen + block_size - 1) // block_size) * block_size
            if cache_mode == 1
            else kv_seqlen
        )
        gen = torch.Generator().manual_seed(2026)
        # causal: the kernel mask assumes kv_total = old + new >= q; keep old aligned to 512.
        old_min = ((max(0, q_seqlen - new_seqlen) + 511) // 512) * 512 if is_causal else 0
        if old_min > capacity - new_seqlen:
            pytest.skip("causal append-KV needs capacity for old >= q - new")
        old_lens = (
            (
                torch.randint(
                    0, (capacity - new_seqlen - old_min) // 512 + 1, (batch_size,), generator=gen
                )
                * 512
                + old_min
            )
            if is_causal
            else torch.randint(0, capacity - new_seqlen + 1, (batch_size,), generator=gen)
        )
        cache_seqlens = old_lens.to(torch.int32).npu()
        k_new = torch.randn(
            batch_size, new_seqlen, kv_heads, head_size, dtype=data_type, generator=gen
        ).npu()
        v_new = torch.randn(
            batch_size, new_seqlen, kv_heads, head_size, dtype=data_type, generator=gen
        ).npu()
        key_cache_orig = key_cache.detach().clone()
        value_cache_orig = value_cache.detach().clone()
    else:
        cache_seqlens = torch.tensor(kv_seqlen_list, dtype=torch.int32).npu()
        k_new = None
        v_new = None
    rotary_cos = None
    rotary_sin = None
    if use_alibi:
        alibi_slopes_cpu = make_alibi_slopes(batch_size, num_heads)
        alibi_slopes = alibi_slopes_cpu.npu()
    else:
        alibi_slopes = None
        alibi_slopes_cpu = None
    out_out, softmax_lse = flash_attn_with_kvcache(
        query,
        key_cache,
        value_cache,
        k_new,
        v_new,
        rotary_cos=rotary_cos,
        rotary_sin=rotary_sin,
        cache_seqlens=cache_seqlens,
        block_table=block_tables,
        causal=is_causal,
        window_size=[window_size_left, window_size_right],
        softcap=softcap,
        rotary_interleaved=is_rotary_interleaved,
        alibi_slopes=alibi_slopes,
        num_splits=num_splits,
        return_softmax_lse=True,
    )
    golden_out_ref = torch.empty((batch_size, q_seqlen, num_heads, head_size), dtype=data_type)
    golden_out_pt = torch.empty((batch_size, q_seqlen, num_heads, head_size), dtype=data_type)
    golden_lseL_ref = torch.empty((batch_size, num_heads, q_seqlen), dtype=torch.float32)
    golden_lseL_pt = torch.empty((batch_size, num_heads, q_seqlen), dtype=torch.float32)
    atten_mask, _, _ = make_golden_attention_mask(
        q_seqlen,
        kv_seqlen,
        is_causal,
        window_size_left,
        window_size_right,
    )

    key_cache_cpu = key_cache.detach().cpu()
    value_cache_cpu = value_cache.detach().cpu()
    block_tables_cpu = block_tables.cpu() if cache_mode == 1 else None
    query_cpu = query.detach().cpu()
    if cache_mode == 1:
        key_batched, value_batched = gather_paged_kv_batch(
            key_cache_cpu, value_cache_cpu, block_tables_cpu, kv_seqlen, block_size
        )
    else:
        key_batched, value_batched = key_cache_cpu, value_cache_cpu
    if new_kv:
        # Append-KV golden: per-batch kv = old + new. Reconstruct the linear KV
        # (cache [0, old) + k_new/v_new) and derive the mask against kv_len_i,
        # since each batch may append from a different old length.
        k_new_cpu = k_new.detach().cpu()
        v_new_cpu = v_new.detach().cpu()
        cache_seqlens_cpu = cache_seqlens.detach().cpu()
        golden_out_ref = torch.empty((batch_size, q_seqlen, num_heads, head_size), dtype=data_type)
        golden_out_pt = torch.empty_like(golden_out_ref)
        golden_lseL_ref = torch.empty((batch_size, num_heads, q_seqlen), dtype=torch.float32)
        golden_lseL_pt = torch.empty_like(golden_lseL_ref)
        for i in range(batch_size):
            old_i = int(cache_seqlens_cpu[i])
            kv_len_i = old_i + new_seqlen
            if cache_mode == 1:
                key_batched_i, value_batched_i = gather_paged_kv(
                    key_cache_cpu, value_cache_cpu, block_tables_cpu[i], old_i, block_size
                )
            else:
                key_batched_i, value_batched_i = (
                    key_cache_cpu[i][:old_i],
                    value_cache_cpu[i][:old_i],
                )
            key_batched_i = torch.cat([key_batched_i, k_new_cpu[i]], dim=0)
            value_batched_i = torch.cat([value_batched_i, v_new_cpu[i]], dim=0)
            atten_mask_i, is_causal_i, is_local_i = make_golden_attention_mask(
                q_seqlen, kv_len_i, is_causal, window_size_left, window_size_right
            )
            # ref_flash_attention_pair expects BSND (4D); build batch=1 slices.
            out_ref, lse_ref, out_pt, lse_pt = ref_flash_attention_pair(
                query_cpu[i : i + 1],
                key_batched_i.unsqueeze(0),
                value_batched_i.unsqueeze(0),
                scale,
                atten_mask_i if (is_causal_i or is_local_i) else None,
                data_type,
                softcap,
                alibi_slopes=alibi_slopes_cpu[i] if use_alibi else None,
            )
            out_ref, out_pt = out_ref[0], out_pt[0]
            lse_ref, lse_pt = lse_ref[0], lse_pt[0]
            if atten_mask_i is not None:
                fully_masked_i = atten_mask_i.all(dim=-1)
                out_ref[fully_masked_i] = 0
                out_pt[fully_masked_i] = 0
                lse_ref[:, fully_masked_i] = torch.inf
                lse_pt[:, fully_masked_i] = torch.inf
            golden_out_ref[i] = out_ref
            golden_out_pt[i] = out_pt
            golden_lseL_ref[i] = lse_ref
            golden_lseL_pt[i] = lse_pt
    else:
        # The shared helper decides whether a mask is needed from the API
        # inequalities; do not discard it after another window normalization.
        golden_out_ref, golden_lseL_ref, golden_out_pt, golden_lseL_pt = ref_flash_attention_pair(
            query_cpu,
            key_batched,
            value_batched,
            scale,
            atten_mask,
            data_type,
            softcap,
            alibi_slopes=alibi_slopes_cpu,
        )
        if atten_mask is not None:
            fully_masked = atten_mask.all(dim=-1)
            golden_out_ref[:, fully_masked] = 0
            golden_out_pt[:, fully_masked] = 0
            golden_lseL_ref[:, :, fully_masked] = torch.inf
            golden_lseL_pt[:, :, fully_masked] = torch.inf
    assert_fa_close(out_out, golden_out_ref, golden_out_pt, softcap=softcap, name="out")
    assert_fa_close(
        softmax_lse, golden_lseL_ref, golden_lseL_pt, softcap=softcap, name="softmax_lse"
    )
    if new_kv:
        check_kvcache_inplace(
            key_cache_orig,
            value_cache_orig,
            key_cache,
            value_cache,
            k_new,
            v_new,
            cache_seqlens,
            block_tables,
            block_size,
        )
    return


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize("num_splits", [0, 1, 2, 4])
def test_fa_kvcache_fd_num_splits(num_splits):
    """The BSND paged-KV FD path supports auto, no-split and fixed-split schedules."""
    data_type = torch.bfloat16
    batch_size, num_heads, kv_heads = 1, 4, 1
    q_seqlen, kv_seqlen, head_size, block_size = 1, 4096, 128, 128
    scale = 1.0 / (head_size**0.5)

    query = make_random_tensor(
        (batch_size, q_seqlen, num_heads, head_size), data_type, device="npu"
    )
    key_cache, value_cache = make_paged_kv_cache(
        batch_size, kv_seqlen, block_size, kv_heads, head_size, data_type, device="npu"
    )
    block_table = make_block_table(batch_size, kv_seqlen, block_size).npu()
    cache_seqlens = torch.full((batch_size,), kv_seqlen, dtype=torch.int32, device="npu")

    output_npu, softmax_lse_npu = flash_attn_with_kvcache(
        query,
        key_cache,
        value_cache,
        cache_seqlens=cache_seqlens,
        block_table=block_table,
        softmax_scale=scale,
        num_splits=num_splits,
        return_softmax_lse=True,
    )

    key_batched, value_batched = gather_paged_kv_batch(
        key_cache.cpu(), value_cache.cpu(), block_table.cpu(), kv_seqlen, block_size
    )
    output_ref, lse_ref, output_pt, lse_pt = ref_flash_attention_pair(
        query.cpu(), key_batched, value_batched, scale, None, data_type, 0.0
    )
    assert_fa_close(output_npu, output_ref, output_pt, name=f"out num_splits={num_splits}")
    assert_fa_close(softmax_lse_npu, lse_ref, lse_pt, name=f"softmax_lse num_splits={num_splits}")


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize("num_splits", [0, 1])
def test_fa_kvcache_fd_append_tail_regression(num_splits):
    """The final core must compute and write back the separate new-KV block."""
    data_type = torch.bfloat16
    head_size, block_size = 128, 128
    cores = torch.npu.get_device_properties(torch.npu.current_device()).cube_core_num
    # On 20 cores: 10239 old tokens + 1 new token require 21 KV blocks.
    old_length = cores * 512 - 1
    capacity = old_length + 1
    scale = head_size**-0.5
    query = torch.ones((1, 1, 1, head_size), dtype=data_type, device="npu")
    block_table = make_block_table(1, capacity, block_size).npu()
    cache_shape = (capacity // block_size, block_size, 1, head_size)
    key_cache = torch.zeros(cache_shape, dtype=data_type, device="npu")
    value_cache = torch.zeros_like(key_cache)
    key_orig, value_orig = key_cache.clone(), value_cache.clone()
    cache_seqlens = torch.tensor([old_length], dtype=torch.int32, device="npu")
    # Make the appended token dominate attention so dropping it cannot be
    # hidden by the error tolerance on a long sequence.
    k_new = torch.full_like(query, 2)
    v_new = torch.ones_like(query)
    key_ref = torch.cat(
        (torch.zeros((1, old_length, 1, head_size), dtype=data_type), k_new.cpu()), dim=1
    )
    value_ref = torch.cat(
        (torch.zeros((1, old_length, 1, head_size), dtype=data_type), v_new.cpu()), dim=1
    )
    output_ref, lse_ref, output_pt, lse_pt = ref_flash_attention_pair(
        query.cpu(), key_ref, value_ref, scale, None, data_type, 0.0
    )

    output, lse = flash_attn_with_kvcache(
        query,
        key_cache,
        value_cache,
        k_new,
        v_new,
        cache_seqlens=cache_seqlens,
        block_table=block_table,
        softmax_scale=scale,
        num_splits=num_splits,
        return_softmax_lse=True,
    )
    check_kvcache_inplace(
        key_orig,
        value_orig,
        key_cache,
        value_cache,
        k_new,
        v_new,
        cache_seqlens,
        block_table,
        block_size,
    )
    assert_fa_close(output, output_ref, output_pt, name="append-tail out")
    assert_fa_close(lse, lse_ref, lse_pt, name="append-tail softmax_lse")


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize("num_splits", [0, 1, 20])
def test_fa_kvcache_fd_gqa_tail_regression(num_splits):
    """Uneven batches and a partial head group must not lose the final KV tasks."""
    cores = torch.npu.get_device_properties(torch.npu.current_device()).cube_core_num
    if cores != 20:
        pytest.skip("This GQA tail reproducer requires 20 cube cores; host tests cover it too")
    data_type = torch.bfloat16
    batch_size, q_length, heads, head_size, block_size = 2, 6, 21, 128, 128
    lengths = [4607, 1537]
    capacity = max(lengths)
    scale = head_size**-0.5
    query = torch.zeros((batch_size, q_length, heads, head_size), dtype=data_type, device="npu")
    block_table_cpu = make_block_table(batch_size, capacity, block_size)
    blocks_per_batch = block_table_cpu.shape[1]
    key_cpu = torch.zeros(
        (batch_size * blocks_per_batch, block_size, 1, head_size), dtype=data_type
    )
    value_cpu = torch.zeros_like(key_cpu)
    # Uniform attention over values 0,1,2,... per 512-token block exposes
    # truncated KV ranges. Batch 1 starts at 1, so an unwritten zero also fails.
    for batch, length in enumerate(lengths):
        values = (torch.arange(length) // 512 + batch).to(data_type)
        value_cpu[batch * blocks_per_batch : (batch + 1) * blocks_per_batch].view(-1, 1, head_size)[
            :length
        ] = values[:, None, None]
    output, lse = flash_attn_with_kvcache(
        query,
        key_cpu.npu(),
        value_cpu.npu(),
        cache_seqlens=torch.tensor(lengths, dtype=torch.int32, device="npu"),
        block_table=block_table_cpu.npu(),
        softmax_scale=scale,
        num_splits=num_splits,
        return_softmax_lse=True,
    )
    query_cpu = query.cpu()
    for batch, length in enumerate(lengths):
        key, value = gather_paged_kv(key_cpu, value_cpu, block_table_cpu[batch], length, block_size)
        output_ref, lse_ref, output_pt, lse_pt = ref_flash_attention_pair(
            query_cpu[batch : batch + 1],
            key.unsqueeze(0),
            value.unsqueeze(0),
            scale,
            None,
            data_type,
            0.0,
        )
        assert_fa_close(
            output[batch : batch + 1], output_ref, output_pt, name=f"gqa-tail out batch={batch}"
        )
        assert_fa_close(
            lse[batch : batch + 1], lse_ref, lse_pt, name=f"gqa-tail softmax_lse batch={batch}"
        )


# flash_attn_func test parameters
# Single-option parameters: fixed values
# batch_size: [4]

# Two-option parameters
# data_type: [torch.float16, torch.bfloat16]
# return_attn_probs: [False, True]
# is_causal: [False, True]

# Multi-option parameters: grouped values
# softcap,num_heads,kv_heads: A=[(0.0,6,6), (0.0,6,1), (0.0,6,2), (2.0,4,4), (2.0,4,1), (2.0,4,2)]
# head_size: A=[32,40,59,64,96,111], B=[128,160,192,224,256]
# q_seqlen,kv_seqlen: A=[(113,203),(128,217),(113,211),(108,256),(256,512)], B=[(512,256),(1024,1024),(1023,1024),(1024,1023),(2048,2048)]
# window_size_left,window_size_right: A=[(-1,-1),(0,256),(64,128)], B=[(512,0),(542,647),(826,973)]
func_cases = [
    # data_type=torch.float16, False, False
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 256, 512, 40, False, False, -1, -1, 0.0, 0.0, False),
    (torch.float16, 4, 6, 1, 108, 256, 96, False, False, 0, 256, 0.0, 0.0, False),
    (torch.float16, 4, 6, 2, 113, 211, 59, False, False, 64, 128, 0.0, 0.0, False),
    (torch.float16, 4, 4, 4, 113, 203, 111, False, False, -1, -1, 2.0, 0.0, False),
    (torch.float16, 4, 4, 1, 128, 217, 64, False, False, 0, 256, 2.0, 0.0, False),
    (torch.float16, 4, 4, 2, 256, 512, 32, False, False, 64, 128, 2.0, 0.0, False),
    # data_type=torch.bfloat16, False, False
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 113, 203, 40, False, False, 512, 0, 0.0, 0.0, False),
    (torch.bfloat16, 4, 6, 1, 128, 217, 64, False, False, 542, 647, 0.0, 0.0, False),
    (torch.bfloat16, 4, 6, 2, 113, 211, 96, False, False, 826, 973, 0.0, 0.0, False),
    (torch.bfloat16, 4, 4, 4, 256, 512, 32, False, False, 512, 0, 2.0, 0.0, False),
    (torch.bfloat16, 4, 4, 1, 108, 256, 59, False, False, 542, 647, 2.0, 0.0, False),
    (torch.bfloat16, 4, 4, 2, 113, 203, 111, False, False, 826, 973, 2.0, 0.0, False),
    # data_type=torch.float16, False, True
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 1024, 1024, 111, False, True, 0, 256, 0.0, 0.0, False),
    (torch.float16, 4, 6, 1, 1024, 1023, 59, False, True, -1, -1, 0.0, 0.0, False),
    (torch.float16, 4, 6, 2, 512, 256, 32, False, True, 64, 128, 0.0, 0.0, False),
    (torch.float16, 4, 4, 4, 2048, 2048, 96, False, True, 0, 256, 2.0, 0.0, False),
    (torch.float16, 4, 4, 1, 1023, 1024, 40, False, True, -1, -1, 2.0, 0.0, False),
    (torch.float16, 4, 4, 2, 1024, 1024, 64, False, True, 64, 128, 2.0, 0.0, False),
    # data_type=torch.bfloat16, False, True
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 1024, 1023, 64, False, True, 512, 0, 0.0, 0.0, False),
    (torch.bfloat16, 4, 6, 1, 1023, 1024, 59, False, True, 826, 973, 0.0, 0.0, False),
    (torch.bfloat16, 4, 6, 2, 1024, 1024, 40, False, True, 542, 647, 0.0, 0.0, False),
    (torch.bfloat16, 4, 4, 4, 2048, 2048, 32, False, True, 512, 0, 2.0, 0.0, False),
    (torch.bfloat16, 4, 4, 1, 512, 256, 96, False, True, 826, 973, 2.0, 0.0, False),
    (torch.bfloat16, 4, 4, 2, 1024, 1023, 111, False, True, 542, 647, 2.0, 0.0, False),
    # data_type=torch.float16, True, False
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 256, 512, 256, True, False, -1, -1, 0.0, 0.0, False),
    (torch.float16, 4, 6, 1, 113, 203, 128, True, False, 64, 128, 0.0, 0.0, False),
    (torch.float16, 4, 6, 2, 108, 256, 224, True, False, 0, 256, 0.0, 0.0, False),
    (torch.float16, 4, 4, 4, 113, 211, 192, True, False, -1, -1, 2.0, 0.0, False),
    (torch.float16, 4, 4, 1, 128, 217, 160, True, False, 64, 128, 2.0, 0.0, False),
    (torch.float16, 4, 4, 2, 256, 512, 256, True, False, 0, 256, 2.0, 0.0, False),
    # data_type=torch.bfloat16, True, False
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 256, 512, 256, True, False, 512, 0, 0.0, 0.0, False),
    (torch.bfloat16, 4, 6, 1, 128, 217, 160, True, False, 542, 647, 0.0, 0.0, False),
    (torch.bfloat16, 4, 6, 2, 113, 211, 192, True, False, 826, 973, 0.0, 0.0, False),
    (torch.bfloat16, 4, 4, 4, 108, 256, 224, True, False, 512, 0, 2.0, 0.0, False),
    (torch.bfloat16, 4, 4, 1, 113, 203, 128, True, False, 542, 647, 2.0, 0.0, False),
    (torch.bfloat16, 4, 4, 2, 256, 512, 256, True, False, 826, 973, 2.0, 0.0, False),
    # data_type=torch.float16, True, True
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 1024, 1024, 160, True, True, -1, -1, 0.0, 0.0, False),
    (torch.float16, 4, 6, 1, 1023, 1024, 192, True, True, 64, 128, 0.0, 0.0, False),
    (torch.float16, 4, 6, 2, 512, 256, 128, True, True, 0, 256, 0.0, 0.0, False),
    (torch.float16, 4, 4, 4, 2048, 2048, 256, True, True, -1, -1, 2.0, 0.0, False),
    (torch.float16, 4, 4, 1, 1024, 1023, 224, True, True, 64, 128, 2.0, 0.0, False),
    (torch.float16, 4, 4, 2, 1024, 1024, 160, True, True, 0, 256, 2.0, 0.0, False),
    # data_type=torch.bfloat16, True, True
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 1023, 1024, 192, True, True, 512, 0, 0.0, 0.0, False),
    (torch.bfloat16, 4, 6, 1, 2048, 2048, 256, True, True, 826, 973, 0.0, 0.0, False),
    (torch.bfloat16, 4, 6, 2, 512, 256, 128, True, True, 542, 647, 0.0, 0.0, False),
    (torch.bfloat16, 4, 4, 4, 1024, 1023, 224, True, True, 512, 0, 2.0, 0.0, False),
    (torch.bfloat16, 4, 4, 1, 1024, 1024, 160, True, True, 826, 973, 2.0, 0.0, False),
    (torch.bfloat16, 4, 4, 2, 1023, 1024, 192, True, True, 542, 647, 2.0, 0.0, False),
    # Dropout forward cases; return_attn_probs must be True to recover the mask.
    (torch.bfloat16, 1, 1, 1, 1024, 1024, 128, True, False, -1, -1, 0.0, 0.5, False),
    (torch.bfloat16, 5, 4, 4, 1024, 1024, 128, True, True, -1, -1, 0.0, 0.1, False),
    (torch.float16, 7, 1, 1, 512, 512, 128, True, False, -1, -1, 0.0, 0.3, False),
    (torch.float16, 2, 2, 1, 777, 888, 128, True, False, -1, -1, 0.0, 0.2, False),
    (torch.bfloat16, 1, 1, 1, 1024, 1024, 128, True, True, -1, -1, 30.0, 0.1, False),
    (torch.float16, 2, 4, 4, 128, 128, 128, True, True, -1, -1, 0.0, 0.5, False),
    # Dropout backward regression cases from the former standalone v2_bwd test.
    (torch.float16, 1, 1, 1, 1024, 1024, 128, True, False, -1, -1, 0.0, 0.3, False),
    (torch.bfloat16, 5, 4, 4, 1024, 1024, 128, True, True, -1, -1, 0.0, 0.5, False),
    (torch.bfloat16, 4, 2, 1, 513, 513, 128, True, False, -1, -1, 0.0, 0.1, False),
    (torch.float16, 1, 1, 1, 1024, 1024, 128, True, True, -1, -1, 30.0, 0.3, False),
    (torch.bfloat16, 1, 1, 1, 1024, 1024, 128, True, True, 512, 0, 0.0, 0.3, False),
    # ALiBi
    (torch.float16, 1, 4, 4, 512, 512, 128, True, False, -1, -1, 0.0, 0.0, True),
    (torch.bfloat16, 5, 4, 4, 1024, 1024, 128, True, True, -1, -1, 0.0, 0.0, True),
    (torch.float16, 4, 4, 1, 513, 513, 128, False, False, -1, -1, 0.0, 0.0, True),
    (torch.bfloat16, 2, 10, 2, 256, 256, 128, False, True, -1, -1, 0.0, 0.0, True),
    (torch.float16, 1, 2, 2, 512, 1024, 128, False, False, -1, -1, 0.0, 0.0, True),
    (torch.bfloat16, 4, 8, 2, 257, 257, 128, False, False, -1, -1, 30.0, 0.0, True),
    (torch.float16, 2, 4, 2, 513, 513, 128, True, True, -1, -1, 50.0, 0.0, True),
    (torch.bfloat16, 1, 4, 4, 512, 512, 256, True, False, -1, -1, 30.0, 0.0, True),
    # ALiBi with unaligned D and a 127/129 sequence boundary.
    (torch.bfloat16, 5, 24, 4, 127, 129, 101, False, True, -1, -1, 0.0, 0.0, True),
    # Cross-entry migration from KV-cache coverage: odd batch/Sq and softcap=30.
    (torch.float16, 7, 1, 1, 512, 512, 128, False, False, -1, -1, 30.0, 0.0, False),
    (torch.float16, 4, 2, 1, 513, 513, 128, False, False, -1, -1, 30.0, 0.0, False),
    (torch.bfloat16, 1, 1, 1, 1024, 1024, 128, True, False, -1, -1, 30.0, 0.0, False),
    (torch.bfloat16, 5, 4, 4, 1024, 1024, 128, True, True, -1, -1, 30.0, 0.0, False),
    (torch.bfloat16, 1, 1, 1, 1024, 1024, 128, False, False, -1, -1, 30.0, 0.0, False),
    (torch.bfloat16, 5, 4, 4, 1024, 1024, 128, False, True, -1, -1, 30.0, 0.0, False),
    # 127/129 and 511/513 boundary migration for the ordinary FlashAttention API.
    (torch.float16, 3, 10, 2, 127, 129, 35, False, False, -1, -1, 0.0, 0.0, False),
    (torch.bfloat16, 5, 24, 4, 129, 127, 59, True, True, -1, -1, 0.0, 0.0, False),
    (torch.float16, 7, 40, 8, 511, 513, 101, True, False, -1, -1, 0.0, 0.0, False),
    (torch.bfloat16, 8, 48, 4, 513, 511, 111, False, True, -1, -1, 0.0, 0.0, False),
    # 8K KV migration for ordinary MQA/GQA forward/backward.
    (torch.float16, 3, 5, 1, 15, 8192, 151, False, False, -1, -1, 0.0, 0.0, False),
    (torch.bfloat16, 4, 10, 1, 65, 8192, 201, True, True, -1, -1, 0.0, 0.0, False),
]


@pytest.mark.golden_api("flash_attn_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, return_attn_probs, is_causal, window_size_left, window_size_right, softcap, dropout_p, use_alibi",
    func_cases,
)
def test_fa_func_ops(
    data_type,
    batch_size,
    num_heads,
    kv_heads,
    q_seqlen,
    kv_seqlen,
    head_size,
    return_attn_probs,
    is_causal,
    window_size_left,
    window_size_right,
    softcap,
    dropout_p,
    use_alibi,
):
    query, key_cache, value_cache, dout = make_attention_inputs(
        (batch_size, q_seqlen, num_heads, head_size),
        (batch_size, kv_seqlen, kv_heads, head_size),
        (batch_size, kv_seqlen, kv_heads, head_size),
        (batch_size, q_seqlen, num_heads, head_size),
        data_type,
        device="npu",
    )

    scale = 1.0 / (head_size**0.5)
    if use_alibi:
        alibi_slopes_cpu = make_alibi_slopes(batch_size, num_heads)
        alibi_slopes = alibi_slopes_cpu.npu()
    else:
        alibi_slopes = None
        alibi_slopes_cpu = None

    ret = flash_attn_func(
        query,
        key_cache,
        value_cache,
        dropout_p,
        causal=is_causal,
        window_size=[window_size_left, window_size_right],
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        return_attn_probs=return_attn_probs,
    )
    if not return_attn_probs:
        out_out = ret
        drop_mask = None
    else:
        out_out, softmax_lse, S_dmask = ret
        drop_mask = (S_dmask > 0).to(torch.float32).cpu() if dropout_p > 0.0 else None

    query_ref = query.detach().cpu().requires_grad_(True)
    key_ref = key_cache.detach().cpu().requires_grad_(True)
    value_ref = value_cache.detach().cpu().requires_grad_(True)
    atten_mask, _, _ = make_golden_attention_mask(
        q_seqlen,
        kv_seqlen,
        is_causal,
        window_size_left,
        window_size_right,
    )

    def reference_pair(query_ref, key_ref, value_ref, differentiable=False):
        """Reference values for this case, ``out_ref``/``out_pt`` first.

        Shared by the forward check and the ``rebuild=`` fallback of
        ``cached_autograd_grads``, so the post-processing stays in the graph.
        """
        golden_out_ref, golden_lseL_ref, golden_out_pt, golden_lseL_pt = ref_flash_attention_pair(
            query_ref,
            key_ref,
            value_ref,
            scale,
            atten_mask,
            data_type,
            softcap,
            drop_mask=drop_mask,
            dropout_p=dropout_p,
            alibi_slopes=alibi_slopes_cpu,
            differentiable=differentiable,
        )
        if atten_mask is not None:
            fully_masked = atten_mask.all(dim=-1)
            golden_out_ref[:, fully_masked] = 0
            golden_out_pt[:, fully_masked] = 0
            golden_lseL_ref[:, :, fully_masked] = torch.inf
            golden_lseL_pt[:, :, fully_masked] = torch.inf
        return golden_out_ref, golden_out_pt, golden_lseL_ref, golden_lseL_pt

    golden_out_ref, golden_out_pt, golden_lseL_ref, golden_lseL_pt = reference_pair(
        query_ref, key_ref, value_ref
    )

    assert_fa_close(out_out, golden_out_ref, golden_out_pt, softcap=softcap, name="out")
    if return_attn_probs:
        assert_fa_close(
            softmax_lse, golden_lseL_ref, golden_lseL_pt, softcap=softcap, name="softmax_lse"
        )
    dq_ag, dk_ag, dv_ag = torch.autograd.grad(out_out, (query, key_cache, value_cache), dout)
    dq_ref, dk_ref, dv_ref, dq_pt, dk_pt, dv_pt = cached_autograd_grads(
        os.environ.get("GOLDEN_CACHE_NODEID", "v2"),
        (golden_out_ref, golden_out_pt),
        (query_ref, key_ref, value_ref),
        dout,
        metadata={"version": 2, "kind": "bsnd", "dropout_p": dropout_p},
        inputs={
            "query": query_ref,
            "key": key_ref,
            "value": value_ref,
            "dout": dout,
            "drop_mask": drop_mask,
        },
        rebuild=reference_pair,
    )
    assert_fa_close(dq_ag, dq_ref, dq_pt, softcap=softcap, name="dQ")
    assert_fa_close(dk_ag, dk_ref, dk_pt, softcap=softcap, name="dK")
    assert_fa_close(dv_ag, dv_ref, dv_pt, softcap=softcap, name="dV")


# head_size > 256 backward test parameters
# Single-option parameters: fixed values
# batch_size: [1]
# dropout_p: [0.0], window_size: [(-1, -1)], deterministic: [False]

# Two-option parameters
# data_type: [torch.float16, torch.bfloat16]
# is_causal: [False, True]

# Multi-option parameters: grouped values
# head_size: [256, 272, 304, 320, 384, 464, 512]; 256 is the bucket-boundary control,
# 272/304/464 cover the 16-aligned (non-64-multiple) path above 256
# num_heads,kv_heads: [(2,2), (4,2), (1,1)]
# q_seqlen,kv_seqlen: [(128,128), (64,96), (127,129)]
# softcap: [0.0, 30.0]
# use_alibi: [False, True]
# The forward path still caps head_size at 256, so out/lse come from the CPU
# reference; only the public bwd entry point is exercised.
bwd_headdim_cases = [
    # data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal, softcap, use_alibi, case_name
    (torch.float16, 1, 2, 2, 128, 128, 512, True, 0.0, False, "fp16-mha-causal"),
    (torch.bfloat16, 1, 4, 2, 64, 96, 512, False, 30.0, False, "bf16-gqa-softcap"),
    (torch.float16, 1, 1, 1, 127, 129, 512, True, 0.0, False, "fp16-tail"),
    (torch.bfloat16, 1, 2, 2, 128, 128, 384, True, 0.0, False, "bf16-d384"),
    (torch.float16, 1, 2, 2, 128, 128, 320, False, 0.0, False, "fp16-d320"),
    (torch.float16, 1, 2, 2, 128, 128, 272, True, 0.0, False, "fp16-d272-align16"),
    (torch.bfloat16, 1, 2, 2, 128, 128, 304, False, 0.0, False, "bf16-d304-align16"),
    (torch.float16, 1, 2, 2, 128, 128, 464, True, 0.0, False, "fp16-d464-align16"),
    (torch.float16, 1, 2, 2, 128, 128, 256, True, 0.0, False, "fp16-d256-control"),
    (torch.bfloat16, 1, 2, 2, 128, 128, 512, True, 0.0, False, "bf16-d512-causal"),
    (torch.float16, 1, 4, 2, 128, 128, 512, True, 0.0, False, "fp16-gqa-causal"),
    (torch.float16, 1, 2, 2, 128, 128, 512, True, 0.0, True, "fp16-alibi"),
]


def _bwd_headdim_bsnd(
    dout,
    query,
    key,
    value,
    out,
    softmax_lse,
    *,
    is_causal,
    softcap,
    alibi_slopes=None,
    deterministic=False,
):
    """Run the BSND backward through the public entry; dq/dk/dv are written in place."""
    dq, dk, dv = torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)
    _flash_attn_backward(
        dout,
        query,
        key,
        value,
        out,
        softmax_lse,
        dq,
        dk,
        dv,
        0.0,
        1.0 / (query.shape[-1] ** 0.5),
        is_causal,
        -1,
        -1,
        softcap,
        alibi_slopes,
        deterministic,
    )
    return dq, dk, dv


@pytest.mark.golden_api("flash_attn_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal, softcap, use_alibi, case_name",
    bwd_headdim_cases,
    ids=[c[-1] for c in bwd_headdim_cases],
)
def test_bwd_headdim_bsnd(
    data_type,
    batch_size,
    num_heads,
    kv_heads,
    q_seqlen,
    kv_seqlen,
    head_size,
    is_causal,
    softcap,
    use_alibi,
    case_name,
):
    query, key, value, dout = make_attention_inputs(
        (batch_size, q_seqlen, num_heads, head_size),
        (batch_size, kv_seqlen, kv_heads, head_size),
        (batch_size, kv_seqlen, kv_heads, head_size),
        (batch_size, q_seqlen, num_heads, head_size),
        data_type,
        device="npu",
    )
    scale = 1.0 / (head_size**0.5)
    if use_alibi:
        alibi_slopes_cpu = make_alibi_slopes(batch_size, num_heads)
        alibi_slopes = alibi_slopes_cpu.npu()
    else:
        alibi_slopes = None
        alibi_slopes_cpu = None

    query_ref = query.detach().cpu().requires_grad_(True)
    key_ref = key.detach().cpu().requires_grad_(True)
    value_ref = value.detach().cpu().requires_grad_(True)
    atten_mask, _, _ = make_golden_attention_mask(q_seqlen, kv_seqlen, is_causal, -1, -1)

    def reference_pair(query_ref, key_ref, value_ref, differentiable=False):
        """Same post-processing as test_fa_func_ops; lets cached_autograd_grads rebuild the graph."""
        out_ref, lse_ref, out_pt, lse_pt = ref_flash_attention_pair(
            query_ref,
            key_ref,
            value_ref,
            scale,
            atten_mask,
            data_type,
            softcap,
            alibi_slopes=alibi_slopes_cpu,
            differentiable=differentiable,
        )
        if atten_mask is not None:
            fully_masked = atten_mask.all(dim=-1)
            out_ref[:, fully_masked] = 0
            out_pt[:, fully_masked] = 0
            lse_ref[:, :, fully_masked] = torch.inf
            lse_pt[:, :, fully_masked] = torch.inf
        return out_ref, out_pt, lse_ref, lse_pt

    golden_out_ref, golden_out_pt, golden_lse_ref, _ = reference_pair(query_ref, key_ref, value_ref)
    # The reference out comes from permute(0, 2, 1, 3) and keeps last-dim stride 1,
    # which the wrapper's maybe_contiguous does not fix; make it contiguous BSND explicitly.
    dq, dk, dv = _bwd_headdim_bsnd(
        dout,
        query,
        key,
        value,
        golden_out_ref.npu().contiguous(),
        golden_lse_ref.npu().contiguous(),
        is_causal=is_causal,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
    )
    dq_ref, dk_ref, dv_ref, dq_pt, dk_pt, dv_pt = cached_autograd_grads(
        os.environ.get("GOLDEN_CACHE_NODEID", "v2"),
        (golden_out_ref, golden_out_pt),
        (query_ref, key_ref, value_ref),
        dout,
        metadata={"version": 2, "kind": "bsnd-bwd-headdim", "dropout_p": 0.0},
        inputs={"query": query_ref, "key": key_ref, "value": value_ref, "dout": dout},
        rebuild=reference_pair,
    )
    assert_fa_close(dq, dq_ref, dq_pt, softcap=softcap, name="dQ")
    assert_fa_close(dk, dk_ref, dk_pt, softcap=softcap, name="dK")
    assert_fa_close(dv, dv_ref, dv_pt, softcap=softcap, name="dV")


def _bwd_headdim_invalid_inputs(head_size=512):
    """Zero inputs for host-side validation only; no real computation is triggered."""
    shape = (1, 16, 1, head_size)
    query = torch.zeros(shape, dtype=torch.float16, device="npu")
    key, value = torch.zeros_like(query), torch.zeros_like(query)
    out, dout = torch.zeros_like(query), torch.zeros_like(query)
    softmax_lse = torch.zeros((1, 1, 16), dtype=torch.float32, device="npu")
    return dout, query, key, value, out, softmax_lse


def test_bwd_headdim_rejects_deterministic():
    with pytest.raises(RuntimeError, match="deterministic backward does not support headdim > 256"):
        _bwd_headdim_bsnd(
            *_bwd_headdim_invalid_inputs(), is_causal=False, softcap=0.0, deterministic=True
        )


def test_bwd_headdim_rejects_above_512():
    with pytest.raises(RuntimeError, match=r"headdim must be in \(0, 512\]"):
        _bwd_headdim_bsnd(*_bwd_headdim_invalid_inputs(513), is_causal=False, softcap=0.0)


def test_bwd_headdim_rejects_unequal():
    dout, query, _, _, out, softmax_lse = _bwd_headdim_invalid_inputs()
    key = torch.zeros((1, 16, 1, 256), dtype=torch.float16, device="npu")
    value = torch.zeros_like(key)
    with pytest.raises(RuntimeError, match="must share the same headdim"):
        _bwd_headdim_bsnd(dout, query, key, value, out, softmax_lse, is_causal=False, softcap=0.0)


# flash_attn_varlen_func test parameters
# Single-option parameters: fixed values
# batch_size: [4]
# block_size: [128]

# Two-option parameters
# data_type: [torch.float16, torch.bfloat16]
# is_causal: [False, True]
# cache_mode: [0, 1]

# Multi-option parameters: grouped values
# softcap,num_heads,kv_heads: A=[(0.0,6,6), (0.0,6,1), (0.0,6,2), (2.0,4,4), (2.0,4,1), (2.0,4,2)]
# head_size: A=[32,59,64,80,96,111], B=[128,160,192,224,256]
# q_seqlen,kv_seqlen: A=[(1,147),(113,203),(128,217),(113,211),(108,256),(256,512)], B=[(512,256),(1024,1024),(1023,1024),(1024,1023),(2048,2048)]
# window_size_left,window_size_right: A=[(-1,-1),(0,256),(64,128)], B=[(512,0),(542,647),(826,973)]
varlen_cases = [
    # data_type=torch.float16, is_causal=False, cache_mode=0
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 113, 203, 59, False, -1, -1, 0.0, 0, 128, 0.0, False),
    (torch.float16, 4, 6, 1, 108, 256, 96, False, 0, 256, 0.0, 0, 128, 0.0, False),
    (torch.float16, 4, 6, 2, 128, 217, 64, False, 64, 128, 0.0, 0, 128, 0.0, False),
    (torch.float16, 4, 4, 4, 256, 512, 111, False, -1, -1, 2.0, 0, 128, 0.0, False),
    (torch.float16, 4, 4, 1, 113, 211, 80, False, 0, 256, 2.0, 0, 128, 0.0, False),
    (torch.float16, 4, 4, 2, 1, 147, 32, False, 64, 128, 2.0, 0, 128, 0.0, False),
    # data_type=torch.bfloat16, is_causal=False, cache_mode=0
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 113, 203, 59, False, 512, 0, 0.0, 0, 128, 0.0, False),
    (torch.bfloat16, 4, 6, 1, 113, 211, 80, False, 542, 647, 0.0, 0, 128, 0.0, False),
    (torch.bfloat16, 4, 6, 2, 108, 256, 96, False, 826, 973, 0.0, 0, 128, 0.0, False),
    (torch.bfloat16, 4, 4, 4, 1, 147, 32, False, 512, 0, 2.0, 0, 128, 0.0, False),
    (torch.bfloat16, 4, 4, 1, 128, 217, 64, False, 542, 647, 2.0, 0, 128, 0.0, False),
    (torch.bfloat16, 4, 4, 2, 256, 512, 111, False, 826, 973, 2.0, 0, 128, 0.0, False),
    # data_type=torch.float16, is_causal=True, cache_mode=0
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 1024, 1024, 111, True, 0, 256, 0.0, 0, 128, 0.0, False),
    (torch.float16, 4, 6, 1, 1024, 1023, 64, True, -1, -1, 0.0, 0, 128, 0.0, False),
    (torch.float16, 4, 6, 2, 512, 256, 32, True, 64, 128, 0.0, 0, 128, 0.0, False),
    (torch.float16, 4, 4, 4, 2048, 2048, 96, True, 0, 256, 2.0, 0, 128, 0.0, False),
    (torch.float16, 4, 4, 1, 1023, 1024, 59, True, -1, -1, 2.0, 0, 128, 0.0, False),
    (torch.float16, 4, 4, 2, 1024, 1024, 80, True, 64, 128, 2.0, 0, 128, 0.0, False),
    # data_type=torch.bfloat16, is_causal=True, cache_mode=0
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 1024, 1023, 80, True, 512, 0, 0.0, 0, 128, 0.0, False),
    (torch.bfloat16, 4, 6, 1, 1023, 1024, 64, True, 826, 973, 0.0, 0, 128, 0.0, False),
    (torch.bfloat16, 4, 6, 2, 1024, 1024, 59, True, 542, 647, 0.0, 0, 128, 0.0, False),
    (torch.bfloat16, 4, 4, 4, 2048, 2048, 32, True, 512, 0, 2.0, 0, 128, 0.0, False),
    (torch.bfloat16, 4, 4, 1, 512, 256, 96, True, 826, 973, 2.0, 0, 128, 0.0, False),
    (torch.bfloat16, 4, 4, 2, 1024, 1023, 111, True, 542, 647, 2.0, 0, 128, 0.0, False),
    # data_type=torch.float16, is_causal=False, cache_mode=1
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 113, 203, 256, False, -1, -1, 0.0, 1, 128, 0.0, False),
    (torch.float16, 4, 6, 1, 108, 256, 128, False, 64, 128, 0.0, 1, 128, 0.0, False),
    (torch.float16, 4, 6, 2, 113, 211, 224, False, 0, 256, 0.0, 1, 128, 0.0, False),
    (torch.float16, 4, 4, 4, 1, 147, 192, False, -1, -1, 2.0, 1, 128, 0.0, False),
    (torch.float16, 4, 4, 1, 128, 217, 160, False, 64, 128, 2.0, 1, 128, 0.0, False),
    (torch.float16, 4, 4, 2, 256, 512, 256, False, 0, 256, 2.0, 1, 128, 0.0, False),
    # data_type=torch.bfloat16, is_causal=False, cache_mode=1
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 1, 147, 256, False, 512, 0, 0.0, 1, 128, 0.0, False),
    (torch.bfloat16, 4, 6, 1, 256, 512, 160, False, 542, 647, 0.0, 1, 128, 0.0, False),
    (torch.bfloat16, 4, 6, 2, 108, 256, 192, False, 826, 973, 0.0, 1, 128, 0.0, False),
    (torch.bfloat16, 4, 4, 4, 113, 211, 224, False, 512, 0, 2.0, 1, 128, 0.0, False),
    (torch.bfloat16, 4, 4, 1, 113, 203, 128, False, 542, 647, 2.0, 1, 128, 0.0, False),
    (torch.bfloat16, 4, 4, 2, 128, 217, 256, False, 826, 973, 2.0, 1, 128, 0.0, False),
    # data_type=torch.float16, is_causal=True, cache_mode=1
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 1024, 1024, 160, True, -1, -1, 0.0, 1, 128, 0.0, False),
    (torch.float16, 4, 6, 1, 1023, 1024, 192, True, 64, 128, 0.0, 1, 128, 0.0, False),
    (torch.float16, 4, 6, 2, 512, 256, 128, True, 0, 256, 0.0, 1, 128, 0.0, False),
    (torch.float16, 4, 4, 4, 2048, 2048, 256, True, -1, -1, 2.0, 1, 128, 0.0, False),
    (torch.float16, 4, 4, 1, 1024, 1023, 224, True, 64, 128, 2.0, 1, 128, 0.0, False),
    (torch.float16, 4, 4, 2, 1024, 1024, 160, True, 0, 256, 2.0, 1, 128, 0.0, False),
    # data_type=torch.bfloat16, is_causal=True, cache_mode=1
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 1023, 1024, 192, True, 512, 0, 0.0, 1, 128, 0.0, False),
    (torch.bfloat16, 4, 6, 1, 2048, 2048, 256, True, 826, 973, 0.0, 1, 128, 0.0, False),
    (torch.bfloat16, 4, 6, 2, 512, 256, 128, True, 542, 647, 0.0, 1, 128, 0.0, False),
    (torch.bfloat16, 4, 4, 4, 1024, 1023, 224, True, 512, 0, 2.0, 1, 128, 0.0, False),
    (torch.bfloat16, 4, 4, 1, 1024, 1024, 160, True, 826, 973, 2.0, 1, 128, 0.0, False),
    (torch.bfloat16, 4, 4, 2, 1023, 1024, 192, True, 542, 647, 2.0, 1, 128, 0.0, False),
    # Dropout forward cases.
    (torch.bfloat16, 3, 1, 1, 512, 512, 128, False, -1, -1, 0.0, 0, 128, 0.3, False),
    (torch.float16, 5, 5, 1, 777, 888, 128, True, -1, -1, 0.0, 0, 128, 0.2, False),
    (torch.bfloat16, 1, 1, 1, 1024, 1024, 128, True, -1, -1, 30.0, 0, 128, 0.1, False),
    (torch.float16, 2, 4, 2, 512, 512, 128, False, -1, -1, 0.0, 1, 128, 0.3, False),
    # Issue #196 (Ascend 910): paged-varlen metadata must normalize SWA with
    # the logical max KV length rather than the page-aligned cache capacity.
    (torch.bfloat16, 2, 4, 2, 256, 512, 128, False, 511, 0, 0.0, 1, 128, 0.0, False),
    (torch.bfloat16, 8, 48, 4, 513, 511, 111, False, 511, 0, 0.0, 1, 128, 0.0, False),
    # Dropout backward regression cases from the former standalone v2_bwd test.
    (torch.bfloat16, 3, 1, 1, 512, 1024, 128, True, -1, -1, 0.0, 0, 128, 0.3, False),
    (torch.float16, 5, 5, 1, 777, 888, 128, False, -1, -1, 0.0, 0, 128, 0.2, False),
    (torch.float16, 5, 5, 1, 512, 512, 128, True, -1, -1, 30.0, 0, 128, 0.5, False),
    (torch.bfloat16, 3, 1, 1, 512, 1024, 128, True, 512, 0, 0.0, 0, 128, 0.3, False),
    # A full left window and zero right window normalize to causal even with causal=False.
    *[
        pytest.param(
            torch.float16,
            1,
            4,
            2,
            (129,),
            (129,),
            128,
            False,
            -1,
            0,
            0.0,
            0,
            128,
            p,
            False,
            id=f"normalized-causal-dropout-{p}",
        )
        for p in (0.0, 0.25)
    ],
    # Exact prefixes exercise both AIV row halves and the 128-column mask boundary.
    pytest.param(
        torch.bfloat16,
        5,
        8,
        2,
        (1, 3, 127, 128, 129),
        (1, 3, 127, 128, 129),
        128,
        True,
        -1,
        -1,
        0.0,
        0,
        128,
        0.1,
        False,
        id="dropout-opt-causal-gqa-tails",
    ),
    pytest.param(
        torch.float16,
        4,
        8,
        2,
        (1, 3, 9, 129),
        (127, 129, 257, 128),
        128,
        False,
        -1,
        -1,
        0.0,
        0,
        128,
        0.5,
        False,
        id="dropout-opt-cross-gqa-tails",
    ),
    # ALiBi cases
    (torch.bfloat16, 3, 1, 1, 512, 1024, 128, True, -1, -1, 0.0, 0, 128, 0.0, True),
    (torch.float16, 3, 5, 1, 512, 512, 128, True, -1, -1, 0.0, 0, 128, 0.0, True),
    (torch.float16, 2, 5, 1, 777, 888, 192, False, -1, -1, 0.0, 0, 128, 0.0, True),
    (torch.float16, 4, 5, 1, 1777, 1888, 256, False, -1, -1, 0.0, 0, 128, 0.0, True),
    (torch.bfloat16, 1, 1, 1, 512, 1024, 128, True, -1, -1, 30.0, 0, 128, 0.0, True),
    (torch.float16, 1, 5, 1, 777, 888, 192, False, -1, -1, 30.0, 0, 128, 0.0, True),
    (torch.bfloat16, 1, 5, 1, 512, 512, 128, True, -1, -1, 30.0, 0, 128, 0.0, True),
    (torch.float16, 3, 2, 2, 512, 512, 128, False, 64, 128, 0.0, 0, 128, 0.0, True),
    (torch.bfloat16, 3, 1, 1, 512, 1024, 128, False, 0, 256, 0.0, 0, 128, 0.0, True),
    (torch.bfloat16, 3, 1, 1, 512, 1024, 128, True, 512, 0, 0.0, 0, 128, 0.0, True),
    (torch.float16, 3, 4, 2, 512, 512, 128, False, 64, 128, 0.0, 0, 128, 0.0, True),
    (torch.bfloat16, 3, 1, 1, 512, 1024, 128, False, 0, 256, 30.0, 0, 128, 0.0, True),
    # Packed ALiBi with unaligned D and a 511/513 sequence boundary.
    (torch.float16, 3, 10, 2, 511, 513, 59, False, -1, -1, 0.0, 0, 128, 0.0, True),
    # Long/odd varlen and non-default batch migration.
    (torch.float16, 7, 5, 1, 777, 888, 192, False, -1, -1, 30.0, 0, 128, 0.0, False),
    (torch.float16, 7, 5, 1, 1777, 1888, 256, True, -1, -1, 30.0, 0, 128, 0.0, False),
    (torch.bfloat16, 1, 1, 1, 7777, 8192, 64, True, -1, -1, 30.0, 0, 128, 0.0, False),
    (torch.bfloat16, 7, 5, 1, 711, 8192, 111, True, -1, -1, 30.0, 0, 128, 0.0, False),
    (torch.float16, 1, 2, 2, 64, 192, 128, False, 32, 64, 30.0, 0, 128, 0.0, False),
    (torch.bfloat16, 2, 4, 2, 4, 512, 128, True, -1, -1, 30.0, 1, 128, 0.0, False),
    # Signed/near-boundary SWA windows from the ATK supplement.
    (torch.bfloat16, 2, 4, 2, 512, 512, 128, False, 508, -256, 0.0, 1, 128, 0.0, False),
    (torch.float16, 2, 4, 2, 512, 512, 128, True, -128, 864, 0.0, 0, 128, 0.0, False),
    # TODO: Re-enable after the paged-varlen metadata/forward max_seqlen_k
    # (torch.bfloat16, 2, 4, 2, 256, 512, 128, False, 511, 0, 0.0, 1, 128, 0.0, False),
    # 127/129 and 511/513 boundary migration for packed varlen.
    (torch.float16, 3, 10, 2, 127, 129, 35, False, -1, -1, 0.0, 0, 128, 0.0, False),
    (torch.bfloat16, 5, 24, 4, 129, 127, 59, True, -1, -1, 0.0, 1, 128, 0.0, False),
    (torch.float16, 7, 40, 8, 511, 513, 101, True, 127, 0, 0.0, 0, 128, 0.0, False),
    # TODO: Re-enable with the paged-varlen SWA boundary case above after the
    # metadata/forward max_seqlen_k bound mismatch is fixed.
    # (torch.bfloat16, 8, 48, 4, 513, 511, 111, False, 511, 0, 0.0, 1, 128, 0.0, False),
    # 8K KV migration for packed MQA/GQA.
    (torch.float16, 3, 5, 1, 15, 8192, 151, False, -1, -1, 0.0, 0, 128, 0.0, False),
    (torch.bfloat16, 4, 10, 1, 65, 8192, 201, True, -1, -1, 0.0, 1, 128, 0.0, False),
]


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal, window_size_left, window_size_right, softcap, cache_mode, block_size, dropout_p, use_alibi",
    varlen_cases,
)
def test_fa_varlen_ops(
    data_type,
    batch_size,
    num_heads,
    kv_heads,
    q_seqlen,
    kv_seqlen,
    head_size,
    is_causal,
    window_size_left,
    window_size_right,
    softcap,
    cache_mode,
    block_size,
    dropout_p,
    use_alibi,
    *,
    softmax_scale=None,
    deterministic=False,
):
    if isinstance(q_seqlen, tuple):
        seqlens_q, seqlens_k = q_seqlen, kv_seqlen
    else:
        seqlens_q, seqlens_k = make_varlen_seqlens(batch_size, q_seqlen, kv_seqlen)
    cu_q = make_cu_seqlens(seqlens_q)
    cu_k = make_cu_seqlens(seqlens_k)
    max_seqlen_q = max(seqlens_q)
    max_seqlen_k = max(seqlens_k)
    query = make_packed_random_tensor(
        seqlens_q, max_seqlen_q, num_heads, head_size, data_type, device="npu", requires_grad=True
    )
    block_table = None
    if cache_mode == 1:
        max_num_blocks_per_seq = (kv_seqlen + block_size - 1) // block_size
        num_blocks = max(batch_size * max_num_blocks_per_seq, 8)
        key = make_random_tensor(
            (num_blocks, block_size, kv_heads, head_size),
            data_type,
            device="npu",
            requires_grad=True,
        )
        value = make_random_tensor(
            (num_blocks, block_size, kv_heads, head_size),
            data_type,
            device="npu",
            requires_grad=True,
        )
        block_table = make_block_table(batch_size, kv_seqlen, block_size).npu()
    else:
        key = make_packed_random_tensor(
            seqlens_k,
            max_seqlen_k,
            kv_heads,
            head_size,
            data_type,
            device="npu",
            requires_grad=True,
        )
        value = make_packed_random_tensor(
            seqlens_k,
            max_seqlen_k,
            kv_heads,
            head_size,
            data_type,
            device="npu",
            requires_grad=True,
        )
    actual_seq_len = cu_q.npu()
    actual_kv_len = cu_k.npu()

    scale = head_size**-0.5 if softmax_scale is None else softmax_scale
    if use_alibi:
        alibi_slopes_cpu = make_alibi_slopes(batch_size, num_heads)
        alibi_slopes = alibi_slopes_cpu.npu()
    else:
        alibi_slopes = None
        alibi_slopes_cpu = None
    return_attn_probs = True

    output_npu, softmax_lse, S_dmask = flash_attn_varlen_func(
        query,
        key,
        value,
        actual_seq_len,
        actual_kv_len,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=dropout_p,
        softmax_scale=scale,
        causal=is_causal,
        window_size=(window_size_left, window_size_right),  # -1 means infinite context window
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
        block_table=block_table,
    )
    drop_mask = (S_dmask > 0).to(torch.float32).cpu() if dropout_p > 0.0 else None
    query_ref = query.detach().cpu()
    key_ref = key.detach().cpu()
    value_ref = value.detach().cpu()
    if cache_mode == 0:
        # Only the backward block below differentiates these leaves; grad-free
        # inputs let the reference come from the persistent cache instead.
        query_ref.requires_grad_(True)
        key_ref.requires_grad_(True)
        value_ref.requires_grad_(True)
    block_tables_cpu = block_table.cpu() if cache_mode == 1 else None
    # For paged KV (cache_mode=1), align the mask's KV dimension with
    # key_padded (the full kv_seqlen) to avoid a shape mismatch. Per-sequence
    # valid lengths still come from varlen seqlens_k because the kernel uses
    # cu_k to attend only to each sequence's actual length.
    mask_max_kv = kv_seqlen if cache_mode == 1 else max_seqlen_k
    q_valid, k_valid, atten_mask = make_padded_varlen_mask(
        seqlens_q,
        seqlens_k,
        max_seqlen_q,
        mask_max_kv,
        is_causal,
        window_size_left,
        window_size_right,
    )
    if drop_mask is not None and drop_mask.shape[-1] != mask_max_kv:
        padded_drop_mask = torch.zeros((*drop_mask.shape[:-1], mask_max_kv), dtype=drop_mask.dtype)
        padded_drop_mask[..., : drop_mask.shape[-1]] = drop_mask
        drop_mask = padded_drop_mask

    def reference_pair(query_ref, key_ref, value_ref, differentiable=False):
        """Reference values for this case, ``out_ref``/``out_pt`` first.

        Shared by the forward check and the ``rebuild=`` fallback of
        ``cached_autograd_grads``, so the post-processing stays in the graph.
        """
        query_padded = pad_packed_tensor(query_ref, seqlens_q, max_seqlen_q)
        if cache_mode == 1:
            key_padded, value_padded = gather_paged_kv_batch(
                key_ref, value_ref, block_tables_cpu, kv_seqlen, block_size
            )
        else:
            key_padded = pad_packed_tensor(key_ref, seqlens_k, max_seqlen_k)
            value_padded = pad_packed_tensor(value_ref, seqlens_k, max_seqlen_k)
        golden_out_ref, golden_lse_ref, golden_out_pt, golden_lse_pt = ref_flash_attention_pair(
            query_padded,
            key_padded,
            value_padded,
            scale,
            atten_mask,
            data_type,
            softcap,
            drop_mask=drop_mask,
            dropout_p=dropout_p,
            alibi_slopes=alibi_slopes_cpu,
            q_seqlens=seqlens_q,
            kv_seqlens=seqlens_k,
            differentiable=differentiable,
        )
        fully_masked = atten_mask.all(dim=-1)
        golden_out_ref[fully_masked] = 0
        golden_out_pt[fully_masked] = 0
        golden_lse_ref = golden_lse_ref.masked_fill(fully_masked[:, None, :], torch.inf)
        golden_lse_pt = golden_lse_pt.masked_fill(fully_masked[:, None, :], torch.inf)
        return (
            golden_out_ref[q_valid],
            golden_out_pt[q_valid],
            golden_lse_ref.permute(0, 2, 1)[q_valid].transpose(0, 1),
            golden_lse_pt.permute(0, 2, 1)[q_valid].transpose(0, 1),
        )

    golden_out_ref, golden_out_pt, golden_lseL_ref, golden_lseL_pt = reference_pair(
        query_ref, key_ref, value_ref
    )
    assert_fa_close(output_npu, golden_out_ref, golden_out_pt, softcap=softcap, name="out")
    assert_fa_close(
        softmax_lse, golden_lseL_ref, golden_lseL_pt, softcap=softcap, name="softmax_lse"
    )
    # The current varlen backward kernel does not support paged KV cases.
    # Keep backward validation for the contiguous cases covered by the
    # original varlen backward tests.
    if cache_mode == 0:
        dout = make_random_tensor(
            output_npu.shape, output_npu.dtype, low=-0.5, high=0.5, device="npu"
        )
        repeat_backward = deterministic and dropout_p > 0.0
        dq_ag, dk_ag, dv_ag = torch.autograd.grad(
            output_npu, (query, key, value), dout, retain_graph=repeat_backward
        )
        if repeat_backward:
            repeated = torch.autograd.grad(output_npu, (query, key, value), dout)
            for grad, again in zip((dq_ag, dk_ag, dv_ag), repeated):
                assert torch.equal(
                    grad.contiguous().view(torch.int16), again.contiguous().view(torch.int16)
                )
        dq_ref, dk_ref, dv_ref, dq_pt, dk_pt, dv_pt = cached_autograd_grads(
            os.environ.get("GOLDEN_CACHE_NODEID", "v2-varlen"),
            (golden_out_ref, golden_out_pt),
            (query_ref, key_ref, value_ref),
            dout,
            metadata={"version": 2, "kind": "varlen", "dropout_p": dropout_p, "scale": scale},
            inputs={
                "query": query_ref,
                "key": key_ref,
                "value": value_ref,
                "dout": dout,
                "drop_mask": drop_mask,
            },
            rebuild=reference_pair,
        )
        assert_fa_close(dq_ag, dq_ref, dq_pt, softcap=softcap, name="dQ")
        assert_fa_close(dk_ag, dk_ref, dk_pt, softcap=softcap, name="dK")
        assert_fa_close(dv_ag, dv_ref, dv_pt, softcap=softcap, name="dV")


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize(
    "dtype,lengths_q,lengths_k,heads,kv_heads,dim,causal,scale",
    [
        (torch.bfloat16, (3,) * 2, (3,) * 2, 8, 8, 128, True, None),
        (torch.bfloat16, (1, 3, 127, 128, 129), (1, 3, 127, 128, 129), 8, 2, 128, True, None),
        (torch.float16, (1, 3, 9, 129), (127, 129, 257, 128), 8, 2, 128, False, None),
        (torch.bfloat16, (513,) * 4, (513,) * 4, 8, 2, 128, True, None),
        (torch.float16, (129,) * 2, (129,) * 2, 4, 2, 64, True, None),
        (torch.bfloat16, (129,) * 2, (257,) * 2, 4, 2, 192, False, None),
        (torch.bfloat16, (257,) * 2, (129,) * 2, 8, 2, 256, False, None),
    ],
    ids=[
        "tiny-mha",
        "ragged-causal",
        "ragged-cross",
        "balanced-causal",
        "d64-causal",
        "d192-cross",
        "wide-cross",
    ],
)
def test_varlen_opt_dropout(
    dtype, lengths_q, lengths_k, heads, kv_heads, dim, causal, scale, deterministic
):
    test_fa_varlen_ops(
        dtype,
        len(lengths_q),
        heads,
        kv_heads,
        lengths_q,
        lengths_k,
        dim,
        causal,
        -1,
        -1,
        0.0,
        0,
        128,
        0.2,
        False,
        softmax_scale=scale,
        deterministic=deterministic,
    )


@pytest.mark.parametrize("deterministic", [False, True])
def test_varlen_opt_dropout_saturated_short_rows(deterministic):
    rows, heads, dim = 3, 8, 128
    q, k, v = [
        torch.zeros((rows, heads, dim), dtype=torch.bfloat16, device="npu") for _ in range(3)
    ]
    q[..., 0] = 128
    k[0, :, 0] = 1
    v.fill_(0.32421875)
    q.requires_grad_()
    k.requires_grad_()
    cu = make_cu_seqlens((rows,)).npu()
    with torch.random.fork_rng(devices=[torch.npu.current_device()], device_type="npu"):
        torch.npu.manual_seed(173)
        out = flash_attn_varlen_func(
            q,
            k,
            v,
            cu,
            cu,
            rows,
            rows,
            dropout_p=0.2,
            softmax_scale=1.0,
            causal=True,
            deterministic=deterministic,
        )
    assert torch.count_nonzero(out[1:]).item() > 0
    dq, dk = torch.autograd.grad(out, (q, k), torch.full_like(out, 0.125))
    assert torch.count_nonzero(dq).item() == 0
    assert torch.count_nonzero(dk).item() == 0


@pytest.mark.parametrize("create_graph", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
def test_eager_varlen_dropout_reuses_forward_mask(create_graph, deterministic):
    q, k, v, dout = make_attention_inputs(
        (258, 8, 128),
        (258, 2, 128),
        (258, 2, 128),
        (258, 8, 128),
        torch.bfloat16,
        generator=torch.Generator().manual_seed(173),
        device="npu",
    )
    cu = make_cu_seqlens((129, 129)).npu()
    options = dict(dropout_p=0.2, causal=True, deterministic=deterministic)
    with torch.random.fork_rng(devices=[torch.npu.current_device()], device_type="npu"):
        torch.npu.manual_seed(174)
        eager = flash_attn_varlen_func(q, k, v, cu, cu, 129, 129, **options)
        torch.npu.manual_seed(174)
        replay, _, _ = flash_attn_varlen_func(
            q, k, v, cu, cu, 129, 129, return_attn_probs=True, **dict(options, deterministic=True)
        )
    assert torch.equal(eager, replay)
    actual = torch.autograd.grad(eager, (q, k, v), dout, create_graph=create_graph)
    expected = torch.autograd.grad(replay, (q, k, v), dout)
    for grad, ref in zip(actual, expected):
        assert torch.equal(grad.contiguous().view(torch.int16), ref.contiguous().view(torch.int16))


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.parametrize("scale", [0.0, -0.125])
@pytest.mark.parametrize("dropout", [0.0, 0.25])
@pytest.mark.parametrize("deterministic", [False, True])
def test_varlen_bwd_explicit_scale(scale, dropout, deterministic):
    test_fa_varlen_ops(
        torch.float16,
        1,
        4,
        2,
        (129,),
        (129,),
        128,
        True,
        -1,
        -1,
        0.0,
        0,
        128,
        dropout,
        False,
        softmax_scale=scale,
        deterministic=deterministic,
    )


# packed (TND) backward test parameters
# The forward path does not support head_size > 256 either, so out/lse come from the
# CPU reference; softmax_lse uses the varlen (num_heads, total_q) layout with valid tokens only.
# head_size: [512, 464]; 464 covers the 16-aligned tail path in packed layout.
varlen_bwd_headdim_cases = [
    # data_type, num_heads, kv_heads, seqlens_q, seqlens_k, head_size, is_causal, softcap, case_name
    (torch.float16, 2, 2, [33, 32, 63], [48, 31, 49], 512, True, 0.0, "fp16-d512-causal"),
    (torch.bfloat16, 4, 2, [17, 47, 65], [31, 33, 65], 512, False, 30.0, "bf16-d512-gqa-softcap"),
    (torch.float16, 2, 2, [33, 32, 63], [48, 31, 49], 464, True, 0.0, "fp16-d464-align16"),
]


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.parametrize(
    "data_type, num_heads, kv_heads, seqlens_q, seqlens_k, head_size, is_causal, softcap, case_name",
    varlen_bwd_headdim_cases,
    ids=[c[-1] for c in varlen_bwd_headdim_cases],
)
def test_varlen_bwd_headdim_tnd(
    data_type, num_heads, kv_heads, seqlens_q, seqlens_k, head_size, is_causal, softcap, case_name
):
    max_seqlen_q, max_seqlen_k = max(seqlens_q), max(seqlens_k)
    cu_q = make_cu_seqlens(seqlens_q).npu()
    cu_k = make_cu_seqlens(seqlens_k).npu()
    query = make_packed_random_tensor(
        seqlens_q, max_seqlen_q, num_heads, head_size, data_type, device="npu"
    )
    key = make_packed_random_tensor(
        seqlens_k, max_seqlen_k, kv_heads, head_size, data_type, device="npu"
    )
    value = make_packed_random_tensor(
        seqlens_k, max_seqlen_k, kv_heads, head_size, data_type, device="npu"
    )
    query_ref = query.detach().cpu().requires_grad_(True)
    key_ref = key.detach().cpu().requires_grad_(True)
    value_ref = value.detach().cpu().requires_grad_(True)
    q_valid, _, atten_mask = make_padded_varlen_mask(
        seqlens_q, seqlens_k, max_seqlen_q, max_seqlen_k, is_causal, -1, -1
    )
    scale = 1.0 / (head_size**0.5)

    def reference_pair(query_ref, key_ref, value_ref, differentiable=False):
        """Pad packed inputs to BSND for the reference, then gather valid tokens back."""
        query_padded = pad_packed_tensor(query_ref, seqlens_q, max_seqlen_q)
        key_padded = pad_packed_tensor(key_ref, seqlens_k, max_seqlen_k)
        value_padded = pad_packed_tensor(value_ref, seqlens_k, max_seqlen_k)
        out_ref, lse_ref, out_pt, lse_pt = ref_flash_attention_pair(
            query_padded,
            key_padded,
            value_padded,
            scale,
            atten_mask,
            data_type,
            softcap,
            q_seqlens=seqlens_q,
            kv_seqlens=seqlens_k,
            differentiable=differentiable,
        )
        fully_masked = atten_mask.all(dim=-1)
        out_ref[fully_masked] = 0
        out_pt[fully_masked] = 0
        lse_ref = lse_ref.masked_fill(fully_masked[:, None, :], torch.inf)
        lse_pt = lse_pt.masked_fill(fully_masked[:, None, :], torch.inf)
        return (
            out_ref[q_valid],
            out_pt[q_valid],
            lse_ref.permute(0, 2, 1)[q_valid].transpose(0, 1),
            lse_pt.permute(0, 2, 1)[q_valid].transpose(0, 1),
        )

    golden_out_ref, golden_out_pt, golden_lse_ref, _ = reference_pair(query_ref, key_ref, value_ref)
    dout = make_random_tensor(golden_out_ref.shape, data_type, low=-0.5, high=0.5, device="npu")
    dq, dk, dv = torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)
    _flash_attn_varlen_backward(
        dout,
        query,
        key,
        value,
        golden_out_ref.npu().contiguous(),
        golden_lse_ref.npu().contiguous(),
        dq,
        dk,
        dv,
        cu_q,
        cu_k,
        max_seqlen_q,
        max_seqlen_k,
        0.0,
        scale,
        is_causal,
        -1,
        -1,
        softcap,
        None,
        False,
    )
    dq_ref, dk_ref, dv_ref, dq_pt, dk_pt, dv_pt = cached_autograd_grads(
        os.environ.get("GOLDEN_CACHE_NODEID", "v2-varlen"),
        (golden_out_ref, golden_out_pt),
        (query_ref, key_ref, value_ref),
        dout,
        metadata={"version": 2, "kind": "varlen-bwd-headdim", "dropout_p": 0.0},
        inputs={"query": query_ref, "key": key_ref, "value": value_ref, "dout": dout},
        rebuild=reference_pair,
    )
    assert_fa_close(dq, dq_ref, dq_pt, softcap=softcap, name="dQ")
    assert_fa_close(dk, dk_ref, dk_pt, softcap=softcap, name="dK")
    assert_fa_close(dv, dv_ref, dv_pt, softcap=softcap, name="dV")


@pytest.mark.golden_api("flash_attn_varlen_func")
def test_fa_varlen_paged_swa_overprovisioned_block_table():
    """V2 forward must use the physical block-table row width for paging."""

    data_type = torch.bfloat16
    seqlens_q, seqlens_k = [17, 11], [129, 65]
    max_seqlen_q, max_seqlen_k = max(seqlens_q), max(seqlens_k)
    batch_size, num_heads, kv_heads, head_size, block_size = 2, 2, 1, 64, 64
    logical_blocks = (max_seqlen_k + block_size - 1) // block_size
    block_table_width = logical_blocks + 2
    num_blocks = batch_size * block_table_width
    generator = torch.Generator().manual_seed(196)

    query = make_packed_random_tensor(
        seqlens_q,
        max_seqlen_q,
        num_heads,
        head_size,
        data_type,
        generator=generator,
        device="npu",
    )
    key = make_random_tensor(
        (num_blocks, block_size, kv_heads, head_size),
        data_type,
        generator=generator,
        device="npu",
    )
    value = make_random_tensor(
        (num_blocks, block_size, kv_heads, head_size),
        data_type,
        generator=generator,
        device="npu",
    )
    block_table = (
        torch.arange(num_blocks, dtype=torch.int32).reshape(batch_size, block_table_width).npu()
    )
    cu_q, cu_k = make_cu_seqlens(seqlens_q), make_cu_seqlens(seqlens_k)
    scale = head_size**-0.5
    window_size = (max_seqlen_k, 0)

    output_npu = flash_attn_varlen_func(
        query,
        key,
        value,
        cu_q.npu(),
        cu_k.npu(),
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale=scale,
        causal=False,
        window_size=window_size,
        block_table=block_table,
    )

    query_ref = query.cpu()
    key_ref = key.cpu()
    value_ref = value.cpu()
    query_padded = pad_packed_tensor(query_ref, seqlens_q, max_seqlen_q)
    key_padded, value_padded = gather_paged_kv_batch(
        key_ref, value_ref, block_table.cpu(), max_seqlen_k, block_size
    )
    q_valid, _, atten_mask = make_padded_varlen_mask(
        seqlens_q,
        seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        False,
        *window_size,
    )
    golden_out_ref, _, golden_out_pt, _ = ref_flash_attention_pair(
        query_padded,
        key_padded,
        value_padded,
        scale,
        atten_mask,
        data_type,
        0.0,
    )
    fully_masked = atten_mask.all(dim=-1)
    golden_out_ref[fully_masked] = 0
    golden_out_pt[fully_masked] = 0
    assert_fa_close(
        output_npu,
        golden_out_ref[q_valid],
        golden_out_pt[q_valid],
        name="paged_swa_overprovisioned_block_table_out",
    )


@pytest.mark.golden_api("flash_attn_varlen_func")
def test_fa_varlen_swa_invalid_prefix_clear_regression():
    """ATK SWA #146: guard multi-head output clearing for q_len > kv_len."""

    seqlens_q = [43, 21]
    seqlens_k = [512, 1]
    max_seqlen_q, max_seqlen_k = max(seqlens_q), max(seqlens_k)
    num_heads, kv_heads, head_size = 8, 1, 224
    window_size = (511, 0)
    softcap = 1.0
    generator = torch.Generator().manual_seed(146)
    query = make_packed_random_tensor(
        seqlens_q,
        max_seqlen_q,
        num_heads,
        head_size,
        torch.bfloat16,
        generator=generator,
        device="npu",
    )
    key = make_packed_random_tensor(
        seqlens_k,
        max_seqlen_k,
        kv_heads,
        head_size,
        torch.bfloat16,
        generator=generator,
        device="npu",
    )
    value = make_packed_random_tensor(
        seqlens_k,
        max_seqlen_k,
        kv_heads,
        head_size,
        torch.bfloat16,
        generator=generator,
        device="npu",
    )
    cu_q, cu_k = make_cu_seqlens(seqlens_q), make_cu_seqlens(seqlens_k)

    output_npu = flash_attn_varlen_func(
        query,
        key,
        value,
        cu_q.npu(),
        cu_k.npu(),
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=0.0,
        softmax_scale=0.0,
        causal=False,
        window_size=window_size,
        softcap=softcap,
        deterministic=True,
        return_attn_probs=False,
    )

    query_ref = query.cpu()
    key_ref = key.cpu()
    value_ref = value.cpu()
    query_padded = pad_packed_tensor(query_ref, seqlens_q, max_seqlen_q)
    key_padded = pad_packed_tensor(key_ref, seqlens_k, max_seqlen_k)
    value_padded = pad_packed_tensor(value_ref, seqlens_k, max_seqlen_k)
    q_valid, _, atten_mask = make_padded_varlen_mask(
        seqlens_q,
        seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        False,
        *window_size,
    )
    fully_masked = atten_mask.all(dim=-1)
    assert int(fully_masked[1, : seqlens_q[1]].sum()) == 20
    golden_out_ref, _, golden_out_pt, _ = ref_flash_attention_pair(
        query_padded,
        key_padded,
        value_padded,
        0.0,
        atten_mask,
        torch.bfloat16,
        softcap,
    )
    golden_out_ref[fully_masked] = 0
    golden_out_pt[fully_masked] = 0
    assert_fa_close(
        output_npu,
        golden_out_ref[q_valid],
        golden_out_pt[q_valid],
        softcap=softcap,
        name="swa_invalid_prefix_out",
    )


@pytest.mark.parametrize("entry", ["dense", "varlen", "kvpacked", "varlen_kvpacked", "kvcache"])
@pytest.mark.parametrize("num_heads,kv_heads", [(0, 1), (3, 0)])
def test_forward_rejects_zero_heads(entry, num_heads, kv_heads):
    q = torch.zeros((1, 8, num_heads, 64), dtype=torch.bfloat16, device="npu")
    k = torch.zeros((1, 8, kv_heads, 64), dtype=q.dtype, device=q.device)
    v = torch.zeros_like(k)
    cu = torch.tensor([0, 8], dtype=torch.int32, device=q.device)
    with pytest.raises(RuntimeError, match="heads in query and key/value must be positive"):
        if entry == "dense":
            flash_attn_func(q, k, v)
        elif entry == "varlen":
            flash_attn_varlen_func(q[0], k[0], v[0], cu, cu, 8, 8)
        elif entry == "kvpacked":
            flash_attn_kvpacked_func(q, torch.stack((k, v), dim=2))
        elif entry == "varlen_kvpacked":
            flash_attn_varlen_kvpacked_func(q[0], torch.stack((k[0], v[0]), dim=1), cu, cu, 8, 8)
        else:
            flash_attn_with_kvcache(q, k, v, cache_seqlens=8)


@pytest.mark.parametrize("varlen", [False, True])
def test_qkvpacked_rejects_zero_heads(varlen):
    qkv = torch.zeros((1, 8, 3, 0, 64), dtype=torch.bfloat16, device="npu")
    cu = torch.tensor([0, 8], dtype=torch.int32, device=qkv.device)
    with pytest.raises(RuntimeError, match="heads in query and key/value must be positive"):
        if varlen:
            flash_attn_varlen_qkvpacked_func(qkv[0], cu, 8)
        else:
            flash_attn_qkvpacked_func(qkv)


def _varlen_validation_inputs(dtype):
    return {
        "q": torch.randn((2, 2, 32), dtype=dtype, device="npu"),
        "k": torch.randn((3, 1, 32), dtype=dtype, device="npu"),
        "v": torch.randn((3, 1, 32), dtype=dtype, device="npu"),
        "cu_seqlens_q": torch.tensor([0, 2], dtype=torch.int32, device="npu"),
        "cu_seqlens_k": torch.tensor([0, 3], dtype=torch.int32, device="npu"),
        "max_seqlen_q": 2,
        "max_seqlen_k": 3,
    }


_VARLEN_QUERY_ERRORS = {
    "q_2d": "q must be 3-dimensional",
    "q_4d": "q must be 3-dimensional",
    "empty_batch": "batch size must be positive",
    "empty_prefix": "batch size must be positive",
    "empty_tokens": "total_q must be positive",
}


def _invalidate_varlen_query(inputs, case):
    if case.endswith("_2d"):
        name = case[0]
        inputs[name] = inputs[name][..., 0].contiguous()
    elif case == "q_4d":
        inputs["q"] = inputs["q"].unsqueeze(0)
    elif case in ("empty_batch", "empty_prefix", "empty_tokens"):
        for name in ("q", "k", "v"):
            inputs[name] = inputs[name][:0]
        if case != "empty_tokens":
            size = 1 if case == "empty_batch" else 0
            for name in ("cu_seqlens_q", "cu_seqlens_k"):
                inputs[name] = torch.zeros(size, dtype=torch.int32, device="npu")
            inputs["max_seqlen_q"] = inputs["max_seqlen_k"] = 0
        # Clearing Q/K/V can leave nonzero prefixes and max lengths in place.
        # That case has zero tokens rather than an empty prefix batch.


def _varlen_validation_forward(api, inputs, native=False):
    if native:
        return api.flash_attn_npu.varlen_fwd(
            inputs["q"],
            inputs["k"],
            inputs["v"],
            None,
            inputs["cu_seqlens_q"],
            inputs["cu_seqlens_k"],
            None,
            None,
            None,
            None,
            inputs["max_seqlen_q"],
            inputs["max_seqlen_k"],
            0.0,
            32**-0.5,
            False,
            False,
            1,
            0,
            0.0,
            False,
            None,
            None,
        )
    return api._flash_attn_varlen_forward(
        **inputs, dropout_p=0.0, softmax_scale=32**-0.5, causal=False
    )


@pytest.mark.skipif(
    not torch_npu.npu.is_available() or "Ascend910" not in torch_npu.npu.get_device_name(),
    reason="Ascend910 only",
)
class TestVarlenValidation:
    @pytest.fixture
    def api(self):
        from flash_attn_npu import flash_attn_npu_interface

        return flash_attn_npu_interface

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("execution", ["eager", "fake"])
    @pytest.mark.parametrize("case", list(_VARLEN_QUERY_ERRORS))
    def test_public_varlen_rejects_before_metadata(self, api, dtype, execution, case, monkeypatch):
        def unexpected_metadata(*args, **kwargs):
            pytest.fail("invalid inputs reached scheduler metadata creation")

        monkeypatch.setattr(api, "_get_scheduler_metadata_op", unexpected_metadata)
        with FakeTensorMode() if execution == "fake" else nullcontext():
            inputs = _varlen_validation_inputs(dtype)
            _invalidate_varlen_query(inputs, case)
            with pytest.raises(RuntimeError, match=_VARLEN_QUERY_ERRORS[case]):
                api.flash_attn_varlen_func(**inputs, window_size=(1, 0))
        if execution == "eager":
            torch.npu.synchronize()

    @pytest.mark.parametrize("case", ["q_2d", "empty_batch", "empty_tokens"])
    @pytest.mark.parametrize("native", [False, True], ids=["fake-op", "native"])
    def test_lowlevel_varlen_validation(self, api, case, native):
        with nullcontext() if native else FakeTensorMode():
            inputs = _varlen_validation_inputs(torch.float16)
            _invalidate_varlen_query(inputs, case)
            with pytest.raises(RuntimeError, match=_VARLEN_QUERY_ERRORS[case]):
                _varlen_validation_forward(api, inputs, native=native)
        if native:
            torch.npu.synchronize()

    @pytest.mark.golden_api("flash_attn_varlen_func")
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("execution", ["eager", "fake", "compile"])
    def test_valid_swa_varlen(self, api, dtype, execution):
        with FakeTensorMode() if execution == "fake" else nullcontext():
            inputs = _varlen_validation_inputs(dtype)
            forward = api.flash_attn_varlen_func
            if execution == "compile":
                forward = torch.compile(forward, backend="aot_eager", fullgraph=True, dynamic=True)
            result = forward(**inputs, window_size=(1, 0), return_attn_probs=True)
            out, lse = result[:2]
            assert out.shape == inputs["q"].shape
            assert lse.shape == (2, 2)
            if execution == "fake":
                return
        torch.npu.synchronize()
        q, k, v = (inputs[name].cpu().unsqueeze(0) for name in ("q", "k", "v"))
        rows = torch.arange(2).unsqueeze(1)
        cols = torch.arange(3).unsqueeze(0)
        center = rows + 3 - 2
        mask = (cols < center - 1) | (cols > center)
        ref, lse_ref, pt, lse_pt = ref_flash_attention_pair(q, k, v, 32**-0.5, mask, dtype)
        assert_fa_close(out.cpu(), ref[0], pt[0], name="out")
        assert_fa_close(lse.cpu(), lse_ref[0], lse_pt[0], name="lse")


def _bnsd_inputs(batch, sq, sk, dtype, num_heads, num_heads_kv, head_size, seed=2026):
    gen = torch.Generator().manual_seed(seed)
    shapes = (
        (batch, num_heads, sq, head_size),
        (batch, num_heads_kv, sk, head_size),
        (batch, num_heads_kv, sk, head_size),
    )
    return tuple(
        make_random_tensor(
            shape, dtype, generator=gen, device="npu", requires_grad=False
        ).transpose(1, 2)
        for shape in shapes
    )


def _bnsd_golden(q, k, v, dtype, scale, causal=False):
    q, k, v = (t.contiguous().cpu() for t in (q, k, v))
    mask, _, _ = make_golden_attention_mask(q.shape[1], k.shape[1], causal, -1, -1)
    return ref_flash_attention_pair(q, k, v, scale, mask, dtype, 0.0)


# BNSD (B, H, S, D) QKV layout gate cases for the 910 v2 backend.
# batch, data_type, num_heads, kv_heads, head_size, q_seqlen, kv_seqlen, is_causal
flash_attn_func_bnsd_cases = [
    (2, torch.float16, 8, 2, 128, 64, 128, False),
    (2, torch.bfloat16, 8, 2, 128, 64, 128, False),
    (2, torch.float16, 8, 2, 128, 64, 128, True),
    (2, torch.bfloat16, 8, 2, 128, 64, 128, True),
    (2, torch.bfloat16, 16, 4, 128, 64, 128, False),
]


@pytest.mark.golden_api("flash_attn_func")
@pytest.mark.parametrize(
    "batch, data_type, num_heads, kv_heads, head_size, q_seqlen, kv_seqlen, is_causal",
    flash_attn_func_bnsd_cases,
)
def test_v2_bnsd_flash_attn_func(
    batch, data_type, num_heads, kv_heads, head_size, q_seqlen, kv_seqlen, is_causal
):
    scale = 1.0 / (head_size**0.5)
    q, k, v = _bnsd_inputs(batch, q_seqlen, kv_seqlen, data_type, num_heads, kv_heads, head_size)
    out_ref, lse_ref, out_pt, lse_pt = _bnsd_golden(q, k, v, data_type, scale, causal=is_causal)

    out, lse, _ = flash_attn_func(
        q,
        k,
        v,
        softmax_scale=scale,
        causal=is_causal,
        return_attn_probs=True,
    )
    assert tuple(out.shape) == (batch, q_seqlen, num_heads, head_size)
    assert_fa_close(out, out_ref, out_pt, name="v2_bnsd_func_out")
    assert_fa_close(lse, lse_ref, lse_pt, name="v2_bnsd_lse")


# batch, data_type, num_heads, kv_heads, head_size, s_alloc, cache_seqlen, q_seqlen
flash_attn_with_kvcache_bnsd_cases = [
    (2, torch.bfloat16, 8, 2, 128, 1024, 300, 32),
    (2, torch.float16, 8, 2, 128, 1024, 512, 32),
]


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize(
    "batch, data_type, num_heads, kv_heads, head_size, s_alloc, cache_seqlen, q_seqlen",
    flash_attn_with_kvcache_bnsd_cases,
)
def test_v2_bnsd_flash_attn_with_kvcache(
    batch, data_type, num_heads, kv_heads, head_size, s_alloc, cache_seqlen, q_seqlen
):
    """BNSD KV cache: the head-plane pitch comes from the allocated length."""
    scale = 1.0 / (head_size**0.5)
    gen = torch.Generator().manual_seed(2026)
    q_cpu = torch.randn(batch, num_heads, q_seqlen, head_size, dtype=data_type, generator=gen)
    k_alloc = torch.randn(batch, kv_heads, s_alloc, head_size, dtype=data_type, generator=gen)
    v_alloc = torch.randn(batch, kv_heads, s_alloc, head_size, dtype=data_type, generator=gen)

    mask, _, _ = make_golden_attention_mask(q_seqlen, cache_seqlen, True, -1, -1)
    out_ref, lse_ref, out_pt, lse_pt = ref_flash_attention_pair(
        q_cpu.transpose(1, 2).contiguous(),
        k_alloc[:, :, :cache_seqlen].transpose(1, 2).contiguous(),
        v_alloc[:, :, :cache_seqlen].transpose(1, 2).contiguous(),
        scale,
        mask,
        data_type,
    )

    # A plane pitch taken from the used length would read this sentinel tail.
    k_junk, v_junk = k_alloc.clone(), v_alloc.clone()
    k_junk[:, :, cache_seqlen:, :] = 1e4
    v_junk[:, :, cache_seqlen:, :] = 1e4
    q, k_junk, v_junk = q_cpu.npu(), k_junk.npu(), v_junk.npu()
    cache_seqlens = torch.full((batch,), cache_seqlen, dtype=torch.int32).npu()

    out, lse = flash_attn_with_kvcache(
        q.transpose(1, 2),
        k_junk.transpose(1, 2),
        v_junk.transpose(1, 2),
        cache_seqlens=cache_seqlens,
        softmax_scale=scale,
        causal=True,
        return_softmax_lse=True,
    )
    assert tuple(out.shape) == (batch, q_seqlen, num_heads, head_size)
    assert_fa_close(out, out_ref, out_pt, name="v2_bnsd_kvcache_out")
    assert_fa_close(lse, lse_ref, lse_pt, name="v2_bnsd_kvcache_lse")


@pytest.mark.parametrize("return_softmax_d", [False, True])
@pytest.mark.parametrize("dim", [64, 128], ids=["general", "optimized"])
def test_varlen_bwd_return_softmax_d(return_softmax_d, dim):
    from flash_attn_npu.flash_attn_npu_interface import (
        _flash_attn_varlen_forward_impl,
        flash_attn_npu,
    )

    lengths, heads = (16, 9), 2
    length = max(lengths)
    q, k, v, dout = [
        torch.randn(sum(lengths), heads, dim, dtype=torch.float16, device="npu") for _ in range(4)
    ]
    cu = make_cu_seqlens(lengths).npu()
    scale = dim**-0.5
    out, lse, _, _ = _flash_attn_varlen_forward_impl(
        q, k, v, cu, cu, length, length, 0.0, scale, False
    )

    # Nondeterministic backward at D=64 uses the general fallback.
    result = flash_attn_npu.varlen_bwd(
        dout,
        q,
        k,
        v,
        out,
        lse,
        None,
        None,
        None,
        cu,
        cu,
        None,
        length,
        length,
        0.0,
        scale,
        False,
        False,
        -1,
        -1,
        0.0,
        False,
        None,
        None,
        return_softmax_d=return_softmax_d,
    )
    assert len(result) == (4 if return_softmax_d else 3)
    assert [tensor.shape for tensor in result[:3]] == [q.shape, k.shape, v.shape]
    if return_softmax_d:
        expected = (out.float() * dout.float()).sum(-1).transpose(0, 1)
        expected = torch.stack(
            [
                torch.nn.functional.pad(rows, (0, length - rows.shape[-1]))
                for rows in expected.split(lengths, dim=-1)
            ]
        )
        torch.testing.assert_close(result[3], expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "dim,lengths",
    [(128, (129, 1025)), (128, (4096,) * 4), (64, (1153,) * 2), (192, (1153,) * 2)],
    ids=["ragged", "uniform-partitioned", "dynamic-d64", "dynamic-d192"],
)
def test_varlen_bwd_deterministic_gqa(dtype, dim, lengths):
    cu = make_cu_seqlens(lengths).npu()
    q_shape = (sum(lengths), 8, dim)
    kv_shape = (sum(lengths), 2, dim)
    q, k, v, dout = make_attention_inputs(
        q_shape,
        kv_shape,
        kv_shape,
        q_shape,
        dtype,
        generator=torch.Generator().manual_seed(173),
        device="npu",
    )
    out = flash_attn_varlen_func(
        q,
        k,
        v,
        cu,
        cu,
        max(lengths),
        max(lengths),
        dropout_p=0.0,
        causal=True,
        deterministic=True,
    )
    expected = torch.autograd.grad(out, (q, k, v), dout, retain_graph=True)
    assert all(torch.isfinite(grad).all().item() for grad in expected)
    for _ in range(8):
        actual = torch.autograd.grad(out, (q, k, v), dout, retain_graph=True)
        for name, a, b in zip(("dQ", "dK", "dV"), actual, expected):
            assert torch.equal(
                a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
            ), name


@pytest.mark.parametrize("mismatched", ["k", "v", "out", "dout", "dq", "dk", "dv"])
def test_varlen_bwd_rejects_mixed_dtypes(mismatched):
    from flash_attn_npu.flash_attn_npu_interface import flash_attn_npu

    rows, heads, dim = 3, 16, 128
    tensor = torch.empty((rows, heads, dim), dtype=torch.bfloat16, device="npu")
    cu = make_cu_seqlens((rows,)).npu()
    args = {name: tensor for name in ("q", "k", "v", "out", "dout", "dq", "dk", "dv")}
    args[mismatched] = torch.empty_like(tensor, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="must share an FP16 or BF16 dtype"):
        flash_attn_npu.varlen_bwd(
            **args,
            softmax_lse=torch.empty((heads, rows), dtype=torch.float32, device="npu"),
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            alibi_slopes=None,
            max_seqlen_q=rows,
            max_seqlen_k=rows,
            dropout_p=0.0,
            softmax_scale=dim**-0.5,
            zero_tensors=False,
            is_causal=True,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            deterministic=True,
            generator=None,
            rng_state=None,
            return_softmax_d=False,
        )


@pytest.mark.parametrize("causal", [False, True])
def test_varlen_tiny_deterministic_uses_saved_state(causal):
    from flash_attn_npu.flash_attn_npu_interface import (
        _flash_attn_varlen_forward_impl,
        flash_attn_npu,
    )

    batch, rows, heads, dim = 2, 3, 16, 128
    shape = (batch * rows, heads, dim)
    q, k, v, dout = make_attention_inputs(
        shape,
        shape,
        shape,
        shape,
        torch.bfloat16,
        generator=torch.Generator().manual_seed(173),
        device="npu",
    )
    cu = make_cu_seqlens((rows,) * batch).npu()
    scale = dim**-0.5
    out, lse, _, _ = _flash_attn_varlen_forward_impl(
        q, k, v, cu, cu, rows, rows, 0.0, scale, causal
    )
    # Offsetting the saved state makes an independent softmax recomputation observable.
    saved_lse = lse + 0.25
    saved_out = out + 0.125

    def backward(return_softmax_d=False):
        return flash_attn_npu.varlen_bwd(
            dout,
            q,
            k,
            v,
            saved_out,
            saved_lse,
            None,
            None,
            None,
            cu,
            cu,
            None,
            rows,
            rows,
            0.0,
            scale,
            False,
            causal,
            -1,
            -1,
            0.0,
            True,
            None,
            None,
            return_softmax_d=return_softmax_d,
        )

    def unpack(tensor):
        return tensor.detach().cpu().float().reshape(batch, rows, heads, dim).transpose(1, 2)

    q_cpu, k_cpu, v_cpu, dout_cpu, out_cpu = map(unpack, (q, k, v, dout, saved_out))
    scores = (q_cpu @ k_cpu.transpose(-1, -2)) * scale
    if causal:
        scores = scores.masked_fill(torch.ones(rows, rows, dtype=torch.bool).triu(1), -torch.inf)
    prob = (
        scores - saved_lse.detach().cpu().reshape(heads, batch, rows).transpose(0, 1).unsqueeze(-1)
    ).exp()
    ds = prob * (
        dout_cpu @ v_cpu.transpose(-1, -2) - (dout_cpu * out_cpu).sum(dim=-1, keepdim=True)
    )
    if causal:
        # TinyDet handles the first causal row with the exact single-key derivative.
        prob[..., 0, 0] = 1
        ds[..., 0, :] = 0
    reference = (
        ds @ k_cpu * scale,
        ds.transpose(-1, -2) @ q_cpu * scale,
        prob.transpose(-1, -2) @ dout_cpu,
    )
    first, second = backward(), backward()
    expected_softmax_d = (
        (saved_out.float() * dout.float()).sum(-1).view(batch, rows, heads).transpose(1, 2)
    )
    torch.testing.assert_close(backward(return_softmax_d=True)[3], expected_softmax_d)
    for actual, repeated, expected in zip(first, second, reference):
        assert torch.equal(actual.view(torch.int16), repeated.view(torch.int16))
        torch.testing.assert_close(unpack(actual), expected, rtol=0.02, atol=0.003)


@pytest.mark.parametrize(
    ("k_shape", "v_shape", "expected"),
    [
        ((4, 2, 128), (4, 2, 128), "eager"),
        ((4, 256), (4, 2, 128), "fallback"),
        ((4, 2, 128), (4, 256), "fallback"),
        ((4, 2, 64), (4, 2, 64), "fallback"),
        ((4, 2, 128), (4, 2, 64), "fallback"),
        ((4, 3, 128), (4, 3, 128), "fallback"),
        ((4, 0, 128), (4, 0, 128), "fallback"),
        ((4, 2, 128), (3, 2, 128), "fallback"),
    ],
)
@pytest.mark.parametrize("deterministic", [False, True])
def test_eager_packed_attention_requires_compatible_shapes(
    monkeypatch, k_shape, v_shape, expected, deterministic
):
    from flash_attn_npu import flash_attn_npu_interface as api

    monkeypatch.setattr(api.flash_attn_npu, "_eager_packed_attention", lambda *args: "eager")
    monkeypatch.setattr(api.FlashAttnVarlenFunc, "apply", lambda *args: "fallback")
    q = torch.empty(4, 4, 128, requires_grad=True)
    k, v = torch.empty(k_shape), torch.empty(v_shape)
    cu = make_cu_seqlens((4,))
    assert (
        api.flash_attn_varlen_func(q, k, v, cu, cu, 4, 4, deterministic=deterministic) == expected
    )


@pytest.mark.parametrize(
    ("bad_prefixes", "error"),
    [
        (torch.tensor([[0, 4]], dtype=torch.int32), "one-dimensional"),
        (torch.tensor([0, 4], dtype=torch.int64), "dtype int32"),
        (torch.tensor([0, 2, 4], dtype=torch.int32), "same batch size"),
        (torch.tensor([0, 0, 4, 4], dtype=torch.int32)[::2], "contiguous"),
    ],
)
def test_eager_packed_attention_rejects_malformed_kv_prefixes(bad_prefixes, error):
    q = torch.empty(4, 4, 128, requires_grad=True)
    k = torch.empty(4, 2, 128)
    cu = make_cu_seqlens((4,))
    with pytest.raises(RuntimeError, match=error):
        flash_attn_varlen_func(q, k, k, cu, bad_prefixes, 4, 4, deterministic=True)


@pytest.mark.parametrize(
    ("q_lens", "k_lens", "hq", "hk", "causal", "dropout", "use_packed"),
    [
        ((3,) * 512, (3,) * 512, 16, 16, True, 0.0, True),  # T5 decoder
        ((3,) * 512, (3,) * 512, 16, 16, True, 0.1, True),
        ((4096,), (4096,), 8, 8, False, 0.0, False),
        ((8192,), (8192,), 8, 2, True, 0.1, False),
        ((2048,) * 4, (2048,) * 4, 8, 2, True, 0.0, True),
        ((2049,) * 4, (2049,) * 4, 8, 2, True, 0.0, False),
        ((4096,) * 4, (4096,) * 4, 8, 2, True, 0.1, True),
        ((64,) * 31 + (1024,), (128,) * 31 + (2048,), 8, 2, False, 0.0, False),
        ((128,) * 4, (64, 64, 64, 512), 8, 2, False, 0.1, False),
        ((64, 64, 64, 512), (128,) * 4, 8, 2, False, 0.0, False),
        ((128,) * 4, (256,) * 4, 8, 2, True, 0.0, False),
        ((128,) * 2, (256,) * 2, 8, 2, False, 0.0, True),
        ((1024,) * 2, (1024,) * 2, 8, 2, False, 0.0, False),
        ((512,) * 2, (512,) * 2, 8, 2, True, 0.0, False),
        ((512,) * 2, (512,) * 2, 10, 2, True, 0.0, True),
    ],
)
def test_varlen_packed_backward_routing(
    monkeypatch, q_lens, k_lens, hq, hk, causal, dropout, use_packed
):
    from flash_attn_npu import flash_attn_npu_interface as api

    monkeypatch.setattr(api, "_cube_core_count", lambda device: 20)
    monkeypatch.setattr(api.flash_attn_npu, "_eager_packed_attention", lambda *args: "packed")
    monkeypatch.setattr(api.FlashAttnVarlenFunc, "apply", lambda *args: "fallback")
    q = torch.empty(sum(q_lens), hq, 128, requires_grad=True)
    k = torch.empty(sum(k_lens), hk, 128)
    args = (q, k, k, make_cu_seqlens(q_lens), make_cu_seqlens(k_lens), max(q_lens), max(k_lens))
    for required in (False, True):
        path = api.flash_attn_varlen_func(
            *args, causal=causal, dropout_p=dropout, deterministic=required
        )
        assert path == ("packed" if required or use_packed else "fallback")


@pytest.mark.parametrize("cores", [16, 20, 24, 32])
@pytest.mark.parametrize(
    ("length", "causal", "dropout", "gqa"),
    [(2049, False, 0.1, False), (512, True, 0.0, False), (513, False, 0.0, True)],
)
def test_varlen_packed_backward_routing_core_boundary(
    monkeypatch, cores, length, causal, dropout, gqa
):
    from flash_attn_npu import flash_attn_npu_interface as api

    monkeypatch.setattr(api, "_cube_core_count", lambda device: cores)
    cu = make_cu_seqlens((length,))
    for heads in (cores - 1, cores, cores + 1):
        q = torch.empty(length, heads, 128, device="meta")
        k = torch.empty(length, 1, 128, device="meta") if gqa else q
        assert api._prefer_packed_backward(q, k, cu, length, length, causal, dropout) == (
            heads >= cores
        )


@pytest.mark.parametrize("count_type", [int, np.int32, np.int64, np.uint32])
def test_varlen_packed_backward_routing_device_cache(monkeypatch, count_type):
    from flash_attn_npu import flash_attn_npu_interface as api

    devices = [torch.device("npu:0"), torch.device("npu:1")]
    calls = []

    def properties(device):
        calls.append(device)
        return SimpleNamespace(cube_core_num=count_type(20 if device == devices[0] else 21))

    monkeypatch.setattr(torch.npu, "get_device_properties", properties)
    api._cube_core_count.cache_clear()
    try:
        cu = make_cu_seqlens((512, 512))
        for device, expected in zip(devices * 2, [True, False] * 2):
            q = SimpleNamespace(shape=(1024, 10, 128), device=device)
            assert api._prefer_packed_backward(q, q, cu, 512, 512, True, 0.0) is expected
            assert type(api._cube_core_count(device)) is int
        assert calls == devices
    finally:
        api._cube_core_count.cache_clear()


@pytest.mark.parametrize(
    "cores",
    [
        None,
        0,
        -1,
        True,
        np.bool_(True),
        np.int64(-1),
        1.5,
        "20",
        AttributeError,
        RuntimeError,
        TypeError,
        ValueError,
    ],
)
def test_varlen_packed_backward_routing_unknown_cores(monkeypatch, cores):
    from flash_attn_npu import flash_attn_npu_interface as api

    def unavailable(device):
        if isinstance(cores, type):
            raise cores
        return SimpleNamespace(cube_core_num=cores)

    monkeypatch.setattr(torch.npu, "get_device_properties", unavailable)
    api._cube_core_count.cache_clear()
    try:
        q = torch.empty(512, 32, 128)
        assert not api._prefer_packed_backward(q, q, make_cu_seqlens((512,)), 512, 512, True, 0.0)
    finally:
        api._cube_core_count.cache_clear()


@pytest.mark.parametrize("dropout", [0.0, 0.1])
def test_varlen_packed_backward_routing_tiny_skips_device_lookup(monkeypatch, dropout):
    from flash_attn_npu import flash_attn_npu_interface as api

    monkeypatch.setattr(api, "_cube_core_count", lambda device: pytest.fail("unexpected lookup"))
    q = torch.empty(1536, 16, 128)
    assert api._prefer_packed_backward(q, q, make_cu_seqlens((3,) * 512), 3, 3, True, dropout)


def test_varlen_optional_determinism_preserves_strided_prefix_fallback(monkeypatch):
    from flash_attn_npu import flash_attn_npu_interface as api

    monkeypatch.setattr(api.FlashAttnVarlenFunc, "apply", lambda *args: "fallback")
    q = torch.empty(4, 4, 128, requires_grad=True)
    cu = torch.tensor([0, 0, 4, 4], dtype=torch.int32)[::2]
    assert api.flash_attn_varlen_func(q, q, q, cu, cu, 4, 4) == "fallback"


def test_varlen_autograd_skips_unused_softmax_d(monkeypatch):
    from flash_attn_npu import flash_attn_npu_interface as api

    native_bwd = api.flash_attn_npu.varlen_bwd
    requests = []

    def backward(*args, **kwargs):
        requests.append(kwargs["return_softmax_d"])
        return native_bwd(*args, **kwargs)

    monkeypatch.setattr(api.flash_attn_npu, "varlen_bwd", backward)
    q, k, v = [
        torch.randn(4, 2, 64, dtype=torch.float16, device="npu", requires_grad=True)
        for _ in range(3)
    ]
    cu = make_cu_seqlens((4,)).npu()
    out = flash_attn_varlen_func(q, k, v, cu, cu, 4, 4)
    grads = torch.autograd.grad(out, (q, k, v), torch.randn_like(out))
    assert requests == [False]
    assert all(torch.isfinite(grad).all().item() for grad in grads)
