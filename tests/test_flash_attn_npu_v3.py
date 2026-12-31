# Copyright (c) 2026, Minghua Shen.

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from torch._subclasses.fake_tensor import FakeTensorMode

import os
import re
import threading
import torch
import torch_npu
import pytest
from tests.common.attention_ref import (
    cached_autograd_grads,
    ref_flash_attention_pair,
)
from tests.common.compare import assert_fa_close
from tests.common.test_utils import (
    CrossPrefix950Mixin,
    gather_paged_kv,
    gather_paged_kv_batch,
    make_attention_inputs,
    make_block_table,
    make_cu_seqlens,
    make_golden_attention_mask,
    make_packed_random_tensor,
    make_paged_kv_cache,
    make_padded_varlen_mask,
    pad_packed_tensor,
    make_random_tensor,
    make_varlen_seqlens,
    make_varlen_seqlens_with_unused,
    check_kvcache_inplace,
)
from flash_attn_npu_3 import (
    flash_attn_combine,
    flash_attn_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
)

_NPU_950 = "Ascend950" in torch_npu.npu.get_device_name()
if _NPU_950:
    from flash_attn_npu_3 import flash_attn_npu_interface_950 as api950
    from flash_attn_npu_3.flash_attn_npu_interface_950 import _flash_attn_backward
else:
    from flash_attn_npu_3.flash_attn_npu_interface import _flash_attn_backward

# flash_attn_with_kvcache test parameters
# Single-option parameters: fixed values
# batch_size: [2]
# block_size: [128]

# Two-option parameters
# data_type: [torch.float16, torch.bfloat16]
# is_causal: [False, True]
# cache_mode: [0, 1]
# layout: [BSND, TND]
# is_varied: [False, True]
# num_splits: [0, 1]

# Multi-option parameters: grouped values
# softcap,num_heads,kv_heads: A=[(0.0,6,6), (0.0,6,1), (0.0,6,3), (2.0,6,6), (2.0,6,1), (2.0,6,3)]
# head_size: A=[32, 64, 128], B=[59, 80, 256]
# q_seqlen,kv_seqlen: A=[(1,128), (64,256), (3,799), (3,1024), (16,20000), (16,131072)], B=[(128,128), (1,339), (64,800), (64,2048), (1,131072)]
# window_size_left,window_size_right: A=[(-1,-1), (512,0)], B=[(0,256), (542,647)]

# Additional coverage: tiny head sizes 1/2/4, large-GQA decode, num_splits=2,
# and special SWA windows
# kv 131072 is kept only in a few rows per mode, other rows demoted to 16383 for CI time
test_cases = [
    # data_type=torch.float16, is_causal=False, cache_mode=0
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=A
    (torch.float16, 2, 6, 6, 3, 799, 64, 0, 128, False, "BSND", False, -1, -1, 0.0, 0, False),
    (torch.float16, 2, 6, 6, 16, 16383, 64, 0, 128, False, "BSND", False, 512, 0, 2.0, 0, False),
    (torch.float16, 2, 6, 3, 64, 256, 128, 0, 128, False, "BSND", False, 512, 0, 2.0, 0, False),
    (torch.float16, 2, 6, 1, 3, 1024, 32, 0, 128, False, "BSND", False, 512, 0, 0.0, 0, False),
    (torch.float16, 2, 6, 1, 16, 20000, 32, 0, 128, False, "BSND", False, -1, -1, 2.0, 0, False),
    (torch.float16, 2, 6, 3, 1, 128, 128, 0, 128, False, "BSND", False, -1, -1, 0.0, 0, False),
    # data_type=torch.bfloat16, is_causal=False, cache_mode=0
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=B
    (torch.bfloat16, 2, 6, 1, 3, 1024, 32, 0, 128, False, "BSND", False, 542, 647, 0.0, 0, False),
    (torch.bfloat16, 2, 6, 3, 1, 128, 128, 0, 128, False, "BSND", False, 0, 256, 0.0, 0, False),
    (torch.bfloat16, 2, 6, 1, 16, 16383, 32, 0, 128, False, "BSND", False, 0, 256, 2.0, 0, False),
    (torch.bfloat16, 2, 6, 6, 16, 20000, 64, 0, 128, False, "BSND", False, 0, 256, 0.0, 0, False),
    (torch.bfloat16, 2, 6, 3, 64, 256, 128, 0, 128, False, "BSND", False, 542, 647, 2.0, 0, False),
    (torch.bfloat16, 2, 6, 6, 3, 799, 64, 0, 128, False, "BSND", False, 542, 647, 2.0, 0, False),
    # data_type=torch.float16, is_causal=True, cache_mode=0
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=A
    (torch.float16, 2, 6, 3, 64, 2048, 64, 0, 128, True, "BSND", False, -1, -1, 0.0, 0, False),
    (torch.float16, 2, 6, 1, 1, 339, 128, 0, 128, True, "BSND", False, 512, 0, 0.0, 0, False),
    (torch.float16, 2, 6, 3, 64, 800, 64, 0, 128, True, "BSND", False, 512, 0, 2.0, 0, False),
    (torch.float16, 2, 6, 6, 64, 800, 32, 0, 128, True, "BSND", False, -1, -1, 0.0, 0, False),
    (torch.float16, 2, 6, 6, 1, 131072, 32, 0, 128, True, "BSND", False, 512, 0, 2.0, 0, False),
    (torch.float16, 2, 6, 1, 128, 128, 128, 0, 128, True, "BSND", False, -1, -1, 2.0, 0, False),
    # data_type=torch.bfloat16, is_causal=True, cache_mode=0
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=B
    (torch.bfloat16, 2, 6, 3, 1, 16383, 128, 0, 128, True, "BSND", False, 542, 647, 0.0, 0, False),
    (torch.bfloat16, 2, 6, 1, 1, 339, 64, 0, 128, True, "BSND", False, 542, 647, 2.0, 0, False),
    (torch.bfloat16, 2, 6, 3, 64, 2048, 128, 0, 128, True, "BSND", False, 0, 256, 2.0, 0, False),
    (torch.bfloat16, 2, 6, 1, 128, 128, 64, 0, 128, True, "BSND", False, 0, 256, 0.0, 0, False),
    (torch.bfloat16, 2, 6, 6, 64, 800, 32, 0, 128, True, "BSND", False, 0, 256, 2.0, 0, False),
    (torch.bfloat16, 2, 6, 6, 64, 2048, 32, 0, 128, True, "BSND", False, 542, 647, 0.0, 0, False),
    # data_type=torch.float16, is_causal=False, cache_mode=1
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=A
    (torch.float16, 2, 6, 3, 3, 1024, 256, 1, 128, False, "TND", True, 512, 0, 2.0, 1, False),
    (torch.float16, 2, 6, 6, 16, 16383, 80, 1, 128, False, "TND", True, 512, 0, 2.0, 1, False),
    (torch.float16, 2, 6, 1, 3, 799, 59, 1, 128, False, "TND", True, 512, 0, 0.0, 1, False),
    (torch.float16, 2, 6, 6, 1, 128, 80, 1, 128, False, "TND", True, -1, -1, 0.0, 1, False),
    (torch.float16, 2, 6, 3, 64, 256, 256, 1, 128, False, "TND", True, -1, -1, 0.0, 1, False),
    (torch.float16, 2, 6, 1, 16, 20000, 59, 1, 128, False, "TND", True, -1, -1, 2.0, 1, False),
    # data_type=torch.bfloat16, is_causal=False, cache_mode=1
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=B
    (torch.bfloat16, 2, 6, 3, 3, 1024, 256, 1, 128, False, "TND", True, 542, 647, 2.0, 1, False),
    (torch.bfloat16, 2, 6, 1, 1, 128, 80, 1, 128, False, "TND", True, 0, 256, 2.0, 1, False),
    (torch.bfloat16, 2, 6, 3, 64, 256, 256, 1, 128, False, "TND", True, 0, 256, 0.0, 1, False),
    (torch.bfloat16, 2, 6, 6, 16, 16383, 59, 1, 128, False, "TND", True, 542, 647, 2.0, 1, False),
    (torch.bfloat16, 2, 6, 6, 3, 799, 59, 1, 128, False, "TND", True, 0, 256, 0.0, 1, False),
    (torch.bfloat16, 2, 6, 1, 16, 20000, 80, 1, 128, False, "TND", True, 542, 647, 0.0, 1, False),
    # data_type=torch.float16, is_causal=True, cache_mode=1
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=A
    (torch.float16, 2, 6, 3, 64, 800, 256, 1, 128, True, "TND", True, 512, 0, 0.0, 1, False),
    (torch.float16, 2, 6, 1, 128, 128, 80, 1, 128, True, "TND", True, 512, 0, 2.0, 1, False),
    (torch.float16, 2, 6, 3, 1, 131072, 256, 1, 128, True, "TND", True, -1, -1, 2.0, 1, False),
    (torch.float16, 2, 6, 6, 1, 16383, 59, 1, 128, True, "TND", True, 512, 0, 0.0, 1, False),
    (torch.float16, 2, 6, 6, 64, 2048, 59, 1, 128, True, "TND", True, -1, -1, 2.0, 1, False),
    (torch.float16, 2, 6, 1, 1, 339, 80, 1, 128, True, "TND", True, -1, -1, 0.0, 1, False),
    # data_type=torch.bfloat16, is_causal=True, cache_mode=1
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=B
    (torch.bfloat16, 2, 6, 1, 64, 2048, 59, 1, 128, True, "TND", True, 0, 256, 0.0, 1, False),
    (torch.bfloat16, 2, 6, 6, 128, 128, 80, 1, 128, True, "TND", True, 542, 647, 0.0, 1, False),
    (torch.bfloat16, 2, 6, 3, 128, 128, 256, 1, 128, True, "TND", True, 0, 256, 2.0, 1, False),
    (torch.bfloat16, 2, 6, 6, 64, 800, 80, 1, 128, True, "TND", True, 0, 256, 2.0, 1, False),
    (torch.bfloat16, 2, 6, 1, 1, 131072, 59, 1, 128, True, "TND", True, 542, 647, 2.0, 1, False),
    (torch.bfloat16, 2, 6, 3, 1, 339, 256, 1, 128, True, "TND", True, 542, 647, 0.0, 1, False),
    # Flash Decode with the maximum supported head dim: minimum decode,
    (torch.bfloat16, 1, 1, 1, 1, 4096, 256, 1, 128, False, "TND", True, -1, -1, 0.0, 0, False),
    (torch.float16, 1, 8, 1, 16, 4096, 256, 1, 128, True, "TND", True, -1, -1, 0.0, 1, False),
    (torch.bfloat16, 1, 8, 1, 1, 4096, 256, 1, 128, False, "TND", True, -1, -1, 0.0, 2, False),
    # Tiny head sizes: 1, 2, and 4
    (torch.bfloat16, 2, 6, 6, 256, 512, 1, 0, 128, True, "BSND", False, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 2, 6, 6, 256, 512, 2, 0, 128, True, "BSND", False, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 2, 6, 6, 256, 512, 4, 0, 128, True, "BSND", False, -1, -1, 0.0, 0, False),
    # Large num_heads/GQA decode: (64,8), (128,16), and (512,1)
    (torch.bfloat16, 2, 64, 8, 1, 2048, 128, 1, 128, True, "TND", True, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 2, 128, 16, 1, 2048, 128, 1, 128, True, "TND", True, -1, -1, 0.0, 0, False),
    (torch.float16, 2, 512, 1, 1, 1024, 128, 1, 128, True, "TND", True, -1, -1, 0.0, 0, False),
    # fp16 paged TND, B1 H96x2 Sq4 Sk8191 D1 causal ns0
    (torch.float16, 1, 96, 2, 4, 8191, 1, 1, 128, True, "TND", False, -1, -1, 0.0, 0, False),
    # Active FD with the same Q-head merge policy as normal FA.
    # Full merged block: group_size=8, qNBlockTile=8.
    (torch.bfloat16, 1, 8, 1, 4, 4096, 64, 1, 128, False, "TND", False, -1, -1, 0.0, 4, False),
    # Tail merged block: group_size=5, qNBlockTile=4, block sizes are 4 and 1.
    (torch.float16, 1, 10, 2, 3, 4096, 192, 1, 128, False, "TND", False, -1, -1, 0.0, 3, False),
    # Non-16-aligned head dim exercises packed Partial O DMA.
    (torch.float16, 1, 6, 1, 3, 4096, 59, 1, 128, False, "TND", False, -1, -1, 0.0, 4, False),
    # Maximum merged-M tile: q_seqlen=16 * 8 Q heads = 128 rows.
    (torch.bfloat16, 1, 8, 1, 16, 4096, 64, 1, 128, False, "TND", False, -1, -1, 0.0, 4, False),
    # Auto-split FD with Q-head merging and causal masking.
    (torch.float16, 1, 8, 1, 1, 4096, 128, 1, 128, True, "TND", False, -1, -1, 0.0, 0, False),
    # num_splits=2（paged+TND; q_seqlen is outside the FD gate and falls back）
    (torch.bfloat16, 2, 6, 6, 1024, 1024, 128, 1, 128, True, "TND", True, -1, -1, 0.0, 2, False),
    (torch.float16, 2, 6, 6, 1024, 2048, 128, 1, 128, False, "TND", True, -1, -1, 0.0, 2, False),
    # Special SWA windows: (826,973), (127,0), (65,412), (59,571), (746,16), and (512,0)
    (torch.float16, 2, 6, 6, 512, 1024, 128, 0, 128, True, "BSND", False, 826, 973, 0.0, 0, False),
    (torch.bfloat16, 2, 6, 6, 512, 512, 128, 0, 128, True, "BSND", False, 127, 0, 0.0, 0, False),
    (torch.float16, 2, 6, 6, 512, 512, 128, 0, 128, False, "BSND", False, 65, 412, 0.0, 0, False),
    (torch.bfloat16, 2, 6, 6, 256, 512, 128, 0, 128, False, "BSND", False, 59, 571, 0.0, 0, False),
    (torch.float16, 2, 6, 6, 512, 1024, 128, 1, 128, True, "TND", True, 746, 16, 0.0, 0, False),
    (torch.bfloat16, 2, 6, 6, 1024, 1024, 128, 1, 128, True, "TND", True, 512, 0, 0.0, 0, False),
    # Additional negative-side windows: (508,-256) and (-128,864)
    (
        torch.bfloat16,
        2,
        6,
        6,
        512,
        512,
        128,
        1,
        128,
        False,
        "BSND",
        False,
        508,
        -256,
        0.0,
        0,
        False,
    ),
    (torch.bfloat16, 1, 13, 1, 17, 1, 1, 1, 128, False, "BSND", False, 0, 0, 0.0, 0, False),
    (torch.float16, 2, 6, 6, 512, 512, 128, 1, 128, True, "BSND", False, -128, 864, 0.0, 0, False),
    # SWA Sq>>Sk (empty-prefix / neg-empty / overlong-wR).
    (torch.bfloat16, 4, 1, 1, 512, 32, 16, 0, 128, False, "TND", False, 8, -1, 0.0, 0, False),
    (torch.bfloat16, 4, 1, 1, 512, 32, 16, 0, 128, False, "BSND", False, 8, -1, 0.0, 0, False),
    (torch.bfloat16, 1, 8, 8, 64, 1, 64, 0, 128, False, "TND", False, 0, -1, 0.0, 0, False),
    (torch.bfloat16, 1, 8, 8, 64, 1, 64, 0, 128, False, "BSND", False, 0, -1, 0.0, 0, False),
    (torch.float16, 2, 8, 8, 255, 64, 128, 0, 128, False, "TND", False, 23, -1, 0.0, 0, False),
    (torch.float16, 2, 8, 8, 255, 64, 128, 0, 128, False, "BSND", False, 23, -1, 0.0, 0, False),
    # 2) negative right window with empty prefix (EndLen<=0)
    (torch.bfloat16, 1, 8, 4, 512, 7, 16, 0, 128, False, "TND", False, 3, -3, 0.0, 0, False),
    (torch.bfloat16, 1, 8, 4, 512, 7, 16, 0, 128, False, "BSND", False, 3, -3, 0.0, 0, False),
    # 3) overlong wR (>=Sk collapses to infinite, then to Sk)
    (torch.bfloat16, 2, 4, 2, 1024, 1, 16, 0, 128, False, "TND", False, 0, 2, 0.0, 0, False),
    (torch.bfloat16, 2, 4, 2, 1024, 1, 16, 0, 128, False, "BSND", False, 0, 2, 0.0, 0, False),
    # 4) GQA + medium Sq>>Sk
    (torch.float16, 2, 16, 4, 256, 8, 32, 0, 128, False, "TND", False, 4, -1, 0.0, 0, False),
    (torch.bfloat16, 2, 16, 4, 256, 8, 32, 0, 128, False, "BSND", False, 4, -1, 0.0, 0, False),
    # 5) paged Sq>>Sk SWA (TND equal-len)
    (torch.bfloat16, 2, 8, 2, 128, 4, 64, 1, 128, False, "TND", False, 2, -1, 0.0, 0, False),
    # 6) Sk>>Sq left-infinite band (complement; no empty prefix)
    (torch.bfloat16, 1, 4, 4, 7, 2048, 64, 0, 128, False, "TND", False, -1, 100, 0.0, 0, False),
    (torch.bfloat16, 1, 4, 4, 7, 2048, 64, 0, 128, False, "BSND", False, -1, 100, 0.0, 0, False),
    # Dense TND restoration: dtype, causal, MHA/GQA/MQA, odd Sq/Sk, and D crossings.
    (torch.float16, 1, 8, 4, 4, 128, 64, 0, 128, False, "TND", True, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 3, 6, 2, 7, 2048, 128, 0, 128, False, "TND", True, -1, -1, 0.0, 0, False),
    (torch.float16, 5, 4, 4, 65, 513, 59, 0, 128, True, "TND", True, -1, -1, 0.0, 1, False),
    (torch.bfloat16, 7, 8, 1, 13, 2048, 256, 0, 128, True, "TND", True, -1, -1, 0.0, 1, False),
    (torch.float16, 2, 16, 2, 16, 1024, 128, 0, 128, False, "TND", True, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 4, 32, 4, 64, 4096, 128, 0, 128, True, "TND", True, -1, -1, 0.0, 1, False),
    (torch.float16, 1, 2, 2, 129, 257, 192, 0, 128, False, "TND", True, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 3, 6, 3, 513, 1024, 64, 0, 128, True, "TND", True, -1, -1, 0.0, 1, False),
    # Normal paged+BSND dispatch across dtype, causal, heads, odd Sq, and D.
    (torch.float16, 1, 8, 4, 1, 2048, 64, 1, 128, False, "BSND", False, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 3, 6, 2, 7, 2048, 128, 1, 128, True, "BSND", False, -1, -1, 0.0, 1, False),
    (torch.float16, 5, 4, 4, 65, 513, 59, 1, 128, False, "BSND", False, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 7, 8, 1, 13, 2048, 256, 1, 128, True, "BSND", False, -1, -1, 0.0, 1, False),
    (torch.float16, 2, 16, 2, 16, 4096, 128, 1, 128, False, "BSND", False, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 4, 32, 4, 64, 4096, 128, 1, 128, True, "BSND", False, -1, -1, 0.0, 1, False),
    (torch.float16, 1, 2, 2, 129, 257, 192, 1, 128, False, "BSND", False, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 3, 6, 3, 513, 1024, 64, 1, 128, True, "BSND", False, -1, -1, 0.0, 1, False),
    # 910-only active split-KV with narrow SWA windows.
    (torch.bfloat16, 1, 128, 1, 1, 1024, 128, 1, 128, True, "TND", False, 64, 0, 0.0, 2, False),
    (torch.bfloat16, 1, 32, 4, 1, 4096, 128, 1, 128, True, "TND", False, 256, 0, 0.0, 2, False),
    (torch.float16, 1, 16, 2, 1, 4096, 128, 1, 128, True, "TND", False, 128, 0, 0.0, 2, False),
    (torch.float16, 1, 512, 1, 1, 1024, 128, 1, 128, True, "TND", False, 542, 647, 0.0, 2, False),
    # Non-power-of-two Flash Decode/JSQ4 dispatch and GQA groups 4/8/16.
    (torch.bfloat16, 1, 32, 4, 3, 2048, 128, 1, 128, False, "TND", False, -1, -1, 0.0, 1, False),
    (torch.bfloat16, 2, 16, 2, 5, 4096, 128, 1, 128, True, "TND", False, -1, -1, 0.0, 1, False),
    (torch.bfloat16, 1, 64, 4, 7, 2048, 128, 1, 128, False, "TND", False, -1, -1, 0.0, 1, False),
    (torch.bfloat16, 1, 32, 8, 13, 2048, 256, 1, 128, False, "TND", False, -1, -1, 0.0, 1, False),
    # softcap=30 across decode, multi-token, causal GQA, and D=256.
    (torch.bfloat16, 1, 32, 4, 1, 2048, 128, 1, 128, False, "TND", False, -1, -1, 30.0, 0, False),
    (torch.bfloat16, 1, 32, 4, 4, 2048, 128, 1, 128, False, "TND", False, -1, -1, 30.0, 1, False),
    (torch.bfloat16, 1, 64, 4, 8, 2048, 128, 1, 128, True, "TND", False, -1, -1, 30.0, 0, False),
    (torch.bfloat16, 1, 32, 8, 13, 2048, 256, 1, 128, False, "TND", False, -1, -1, 30.0, 1, False),
    # ATK supplement: 8K KV and non-standard GQA heads.
    (torch.bfloat16, 2, 24, 2, 6, 8192, 128, 0, 128, False, "BSND", False, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 1, 40, 2, 10, 2048, 128, 1, 128, False, "TND", False, -1, -1, 0.0, 1, False),
    (torch.bfloat16, 1, 48, 4, 9, 4096, 128, 1, 128, True, "TND", False, -1, -1, 0.0, 1, False),
    # 127/129 and 511/513 boundaries across dense BSND and varied TND.
    (torch.float16, 3, 10, 2, 127, 129, 35, 0, 128, False, "BSND", False, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 5, 24, 4, 129, 127, 59, 1, 128, True, "BSND", False, -1, -1, 0.0, 1, False),
    (torch.float16, 7, 40, 8, 511, 513, 101, 0, 128, True, "TND", True, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 8, 48, 4, 513, 511, 111, 1, 128, False, "TND", True, -1, -1, 0.0, 1, False),
    # 8K KV MQA/GQA dtype symmetry.
    (torch.float16, 3, 5, 1, 15, 8192, 151, 0, 128, False, "BSND", False, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 4, 10, 1, 65, 8192, 201, 1, 128, True, "TND", True, -1, -1, 0.0, 1, False),
    # Legal paged+TND split-KV at 129/513 and 513/1023 boundaries.
    (torch.float16, 2, 24, 2, 129, 513, 224, 1, 128, False, "TND", False, -1, -1, 0.0, 2, False),
    (torch.bfloat16, 1, 40, 8, 513, 1023, 256, 1, 128, True, "TND", False, -1, -1, 0.0, 2, False),
    # Generator upper batch tier with a minimal dense tensor footprint.
    (torch.bfloat16, 128, 1, 1, 1, 1, 1, 0, 128, False, "BSND", False, -1, -1, 0.0, 0, False),
    # GQA empty-prefix O-clear (causal window=(0,0), two O tiles)
    (torch.float16, 9, 86, 1, 9, 1, 172, 0, 128, True, "BSND", False, 0, 0, 0.0, 0, False),
    # GQA empty-prefix O-clear (bidir window=(0,1), paged TND, two O tiles)
    (torch.bfloat16, 1, 15, 1, 15, 3, 192, 1, 128, False, "TND", False, 0, 1, 0.0, 0, False),
    # Cache-update path: new_kv=True appends k_new/v_new to the existing KV cache.
    (torch.bfloat16, 1, 32, 4, 1, 2048, 128, 1, 128, False, "BSND", False, -1, -1, 0.0, 0, True),
    (torch.bfloat16, 2, 16, 2, 1, 4096, 128, 1, 128, True, "BSND", False, -1, -1, 0.0, 0, True),
    (torch.bfloat16, 1, 16, 2, 1024, 2048, 128, 1, 128, True, "BSND", False, -1, -1, 0.0, 0, True),
    (torch.bfloat16, 2, 4, 2, 513, 2048, 128, 1, 128, False, "BSND", False, -1, -1, 0.0, 0, True),
    (torch.bfloat16, 1, 16, 2, 128, 2048, 128, 0, 128, False, "BSND", False, -1, -1, 0.0, 0, True),
    (torch.bfloat16, 1, 8, 2, 512, 1024, 128, 0, 128, True, "BSND", False, -1, -1, 0.0, 0, True),
    # new_kv=True dtype symmetry at 127/129 and 511/513 cache-update boundaries.
    (torch.float16, 3, 10, 2, 127, 513, 64, 1, 128, False, "BSND", False, -1, -1, 0.0, 0, True),
    (torch.bfloat16, 5, 24, 4, 129, 511, 256, 0, 128, True, "BSND", False, -1, -1, 0.0, 0, True),
    # head_dim 512 (SplitFuse production shape: paged KV + TND varlen-q, no append-KV).
    # dtype symmetry + Flash Decode (num_splits>1) on a single decode step.
    (torch.float16, 1, 32, 8, 1, 2048, 512, 1, 128, True, "TND", False, -1, -1, 0.0, 4, False),
    (torch.bfloat16, 1, 32, 8, 1, 2048, 512, 1, 128, True, "TND", False, -1, -1, 0.0, 4, False),
    # head_dim 512 prefill (Sq>1) with FD, GQA group 8.
    (torch.bfloat16, 1, 16, 2, 64, 2048, 512, 1, 128, True, "TND", False, -1, -1, 0.0, 2, False),
    # head_dim 512 multi-KV-stack (4096 KV / 2 splits) and MHA (group 1).
    (torch.float16, 1, 16, 2, 32, 4096, 512, 1, 128, True, "TND", False, -1, -1, 0.0, 2, False),
    (torch.bfloat16, 2, 8, 8, 8, 1024, 512, 1, 128, True, "TND", False, -1, -1, 0.0, 1, False),
    # head_dim 512 bidirectional (no causal mask) with a wider GQA group.
    (torch.bfloat16, 1, 32, 4, 32, 1024, 512, 1, 128, False, "TND", False, -1, -1, 0.0, 1, False),
    # head_dim 512 dense BSND and append-KV cache update.
    (torch.bfloat16, 2, 8, 8, 64, 256, 512, 0, 128, True, "BSND", False, -1, -1, 0.0, 0, False),
    (torch.bfloat16, 1, 32, 8, 1, 2048, 512, 1, 128, True, "TND", False, -1, -1, 0.0, 0, True),
    (torch.bfloat16, 2, 8, 8, 16, 1024, 512, 0, 128, True, "BSND", False, -1, -1, 0.0, 0, True),
    (torch.float16, 1, 16, 2, 1, 1024, 512, 1, 128, True, "TND", False, -1, -1, 0.0, 0, True),
    (torch.float16, 2, 4, 4, 8, 1024, 512, 0, 128, True, "BSND", False, -1, -1, 0.0, 0, True),
    (torch.bfloat16, 1, 8, 8, 512, 2048, 512, 1, 128, True, "TND", False, -1, -1, 0.0, 0, True),
    (torch.float16, 1, 8, 8, 512, 2048, 512, 0, 128, True, "BSND", False, -1, -1, 0.0, 0, True),
    (torch.bfloat16, 1, 16, 2, 1, 1024, 512, 0, 128, True, "TND", False, -1, -1, 0.0, 0, True),
    (torch.bfloat16, 2, 8, 8, 16, 1024, 512, 1, 128, True, "BSND", False, -1, -1, 0.0, 0, True),
    (torch.float16, 1, 16, 4, 129, 4097, 512, 0, 128, False, "BSND", False, -1, -1, 0.0, 1, False),
    (torch.float16, 1, 8, 2, 129, 127, 512, 0, 128, True, "BSND", False, -1, -1, 0.0, 1, False),
    (torch.float16, 2, 8, 2, 129, 1025, 512, 0, 128, True, "TND", True, -1, -1, 0.0, 1, False),
    # head_dim <=256 controls for the same shapes (regression guard).
    (torch.float16, 1, 32, 8, 1, 2048, 256, 1, 128, True, "TND", False, -1, -1, 0.0, 4, False),
    (torch.bfloat16, 1, 16, 2, 64, 2048, 256, 1, 128, True, "TND", False, -1, -1, 0.0, 2, False),
]


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, cache_mode, block_size, is_causal, layout, is_varied, window_size_left, window_size_right, softcap, num_splits, new_kv",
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
    layout,
    is_varied,
    window_size_left,
    window_size_right,
    softcap,
    num_splits,
    new_kv,
):
    name = torch_npu.npu.get_device_name() if torch_npu.npu.device_count() > 0 else ""
    if num_splits > 1 and not (cache_mode == 1 and layout == "TND"):
        pytest.skip("num_splits>1 requires paged KV cache and TND (varlen-q) layout")
    if head_size > 256:
        # head_dim 512 follows the same TND/BSND and paged/dense routing matrix
        # as the original <=256 path, but append-KV remains unsupported.
        if head_size != 512:
            pytest.skip("head_size > 256 is only supported for exactly 512")
    elif head_size < 1:
        pytest.skip("head_size must be >= 1")
    if is_varied and layout != "TND":
        pytest.skip("is_varied requires TND (varlen-q) layout")
    if new_kv:
        if "Ascend950" in name:
            pytest.skip("Ascend950 does not support append-KV")
        if head_size % 16 != 0:
            pytest.skip("append-KV requires head dim % 16 == 0")
        if window_size_left >= 0 or window_size_right >= 0:
            pytest.skip("append-KV does not support SWA")

    block_size = 128
    gen = torch.Generator().manual_seed(1234)
    if is_varied:
        q_sequences, kv_sequences = make_varlen_seqlens(batch_size, q_seqlen, kv_seqlen, seed=1234)
    else:
        q_sequences = [q_seqlen] * batch_size
        kv_sequences = [kv_seqlen] * batch_size
    t_q_sum = sum(q_sequences)
    sum(kv_sequences)
    if layout == "BSND":
        query = make_random_tensor(
            (batch_size, q_seqlen, num_heads, head_size), data_type, generator=gen, device="npu"
        )
    elif layout == "TND":
        query = make_packed_random_tensor(
            q_sequences, q_seqlen, num_heads, head_size, data_type, generator=gen, device="npu"
        )
    key_cache = None
    value_cache = None
    block_tables = None
    if cache_mode == 1:
        # make_paged_kv_cache allocates physical blocks from kv_seqlen so long
        # KV cases cannot make block_table reference nonexistent blocks and
        # trigger an AICore DDR overrun.
        key_cache, value_cache = make_paged_kv_cache(
            batch_size,
            kv_seqlen,
            block_size,
            kv_heads,
            head_size,
            data_type,
            generator=gen,
            device="npu",
        )
        block_tables = make_block_table(batch_size, kv_seqlen, block_size).npu()
    else:
        if layout == "BSND":
            key_cache = make_random_tensor(
                (batch_size, kv_seqlen, kv_heads, head_size), data_type, generator=gen, device="npu"
            )
            value_cache = make_random_tensor(
                (batch_size, kv_seqlen, kv_heads, head_size), data_type, generator=gen, device="npu"
            )
        else:
            if new_kv:
                # append-KV uses the capacity-aligned per-batch cache layout (same as BSND).
                kv_min_range, kv_max_range = -5.0, 5.0
                key_cache = make_random_tensor(
                    (batch_size, kv_seqlen, kv_heads, head_size),
                    data_type,
                    low=kv_min_range,
                    high=kv_max_range,
                    generator=gen,
                    device="npu",
                )
                value_cache = make_random_tensor(
                    (batch_size, kv_seqlen, kv_heads, head_size),
                    data_type,
                    low=kv_min_range,
                    high=kv_max_range,
                    generator=gen,
                    device="npu",
                )
            else:
                key_cache = make_packed_random_tensor(
                    kv_sequences,
                    kv_seqlen,
                    kv_heads,
                    head_size,
                    data_type,
                    generator=gen,
                    device="npu",
                )
                value_cache = make_packed_random_tensor(
                    kv_sequences,
                    kv_seqlen,
                    kv_heads,
                    head_size,
                    data_type,
                    generator=gen,
                    device="npu",
                )
        block_tables = None
    if layout == "BSND":
        [q_seqlen] * batch_size
        kv_seqlen_list = [kv_seqlen] * batch_size
    else:
        kv_seqlen_list = kv_sequences
    scale = 1.0 / (head_size**0.5)
    is_rotary_interleaved = False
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
    new_q_seqlen_list = None
    new_q_seqlen_list_cpu = None
    new_kv_seqlen_list_cpu = None
    if layout == "TND":
        new_q_seqlen_list_cpu = [0]
        pre_seq_sum = 0
        for i in range(batch_size):
            pre_seq_sum += q_sequences[i]
            new_q_seqlen_list_cpu.append(pre_seq_sum)
        new_q_seqlen_list = torch.tensor(new_q_seqlen_list_cpu, dtype=torch.int32).npu()
        if cache_mode == 0:
            new_kv_seqlen_list_cpu = [0]
            pre_seq_sum = 0
            for i in range(batch_size):
                pre_seq_sum += kv_sequences[i]
                new_kv_seqlen_list_cpu.append(pre_seq_sum)
            torch.tensor(new_kv_seqlen_list_cpu, dtype=torch.int32).npu()
    out_out, softmax_lse, *rest = flash_attn_with_kvcache(
        query,
        key_cache,
        value_cache,
        k_new,
        v_new,
        None,
        rotary_cos=rotary_cos,
        rotary_sin=rotary_sin,
        cache_seqlens=cache_seqlens,
        page_table=block_tables,
        cu_seqlens_q=new_q_seqlen_list,
        cu_seqlens_k_new=None,
        max_seqlen_q=q_seqlen,
        rotary_seqlens=None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        softmax_scale=None,
        causal=is_causal,
        window_size=[window_size_left, window_size_right],
        attention_chunk=0,
        softcap=softcap,
        rotary_interleaved=is_rotary_interleaved,
        scheduler_metadata=None,
        num_splits=num_splits,
        pack_gqa=None,
        sm_margin=0,
        return_softmax_lse=True,
    )

    if new_kv:
        # Append-KV golden: per-batch kv = old + new. Reconstruct the linear KV
        # (cache [0, old_i) + k_new/v_new) and derive the mask against kv_len_i.
        k_new_cpu = k_new.detach().cpu()
        v_new_cpu = v_new.detach().cpu()
        cache_seqlens_cpu = cache_seqlens.detach().cpu()
        query_cpu = query.detach().cpu()
        key_cache_cpu = key_cache.detach().cpu()
        value_cache_cpu = value_cache.detach().cpu()
        block_tables_cpu = block_tables.cpu() if cache_mode == 1 else None
        golden_out_ref = torch.empty(
            (batch_size, q_seqlen, num_heads, head_size)
            if layout == "BSND"
            else (t_q_sum, num_heads, head_size),
            dtype=data_type,
        )
        golden_out_pt = torch.empty_like(golden_out_ref)
        golden_lseL_ref = torch.empty(
            (batch_size, num_heads, q_seqlen) if layout == "BSND" else (num_heads, t_q_sum),
            dtype=torch.float32,
        )
        golden_lseL_pt = torch.empty_like(golden_lseL_ref)
        for i in range(batch_size):
            q_seqlen_per_batch = q_sequences[i]
            old_i = int(cache_seqlens_cpu[i])
            kv_len_i = old_i + new_seqlen
            if layout == "BSND":
                query_cpu_per_batch = query_cpu[i : i + 1]
            else:
                query_cpu_per_batch = query_cpu[
                    new_q_seqlen_list_cpu[i] : new_q_seqlen_list_cpu[i + 1]
                ].unsqueeze(0)
            if cache_mode == 1:
                key_per_batch, value_per_batch = gather_paged_kv(
                    key_cache_cpu, value_cache_cpu, block_tables_cpu[i], old_i, block_size
                )
            elif layout == "BSND":
                key_per_batch = key_cache_cpu[i][:old_i]
                value_per_batch = value_cache_cpu[i][:old_i]
            else:
                key_per_batch = key_cache_cpu[i][:old_i]
                value_per_batch = value_cache_cpu[i][:old_i]
            key_per_batch = torch.cat([key_per_batch, k_new_cpu[i]], dim=0).unsqueeze(0)
            value_per_batch = torch.cat([value_per_batch, v_new_cpu[i]], dim=0).unsqueeze(0)
            atten_mask_i, is_causal_i, is_local_i = make_golden_attention_mask(
                q_seqlen_per_batch, kv_len_i, is_causal, window_size_left, window_size_right
            )
            out_ref, lse_ref, out_pt, lse_pt = ref_flash_attention_pair(
                query_cpu_per_batch,
                key_per_batch,
                value_per_batch,
                scale,
                atten_mask_i if (is_causal_i or is_local_i) else None,
                data_type,
                softcap,
            )
            out_ref, out_pt = out_ref[0], out_pt[0]
            lse_ref, lse_pt = lse_ref[0], lse_pt[0]
            if atten_mask_i is not None:
                fully_masked_i = atten_mask_i.all(dim=-1)
                out_ref[fully_masked_i] = 0
                out_pt[fully_masked_i] = 0
                lse_ref[:, fully_masked_i] = torch.inf
                lse_pt[:, fully_masked_i] = torch.inf
            if layout == "BSND":
                golden_out_ref[i] = out_ref
                golden_out_pt[i] = out_pt
                golden_lseL_ref[i] = lse_ref
                golden_lseL_pt[i] = lse_pt
            else:
                golden_out_ref[new_q_seqlen_list_cpu[i] : new_q_seqlen_list_cpu[i + 1]] = out_ref
                golden_out_pt[new_q_seqlen_list_cpu[i] : new_q_seqlen_list_cpu[i + 1]] = out_pt
                golden_lseL_ref[:, new_q_seqlen_list_cpu[i] : new_q_seqlen_list_cpu[i + 1]] = (
                    lse_ref
                )
                golden_lseL_pt[:, new_q_seqlen_list_cpu[i] : new_q_seqlen_list_cpu[i + 1]] = lse_pt
        assert_fa_close(out_out, golden_out_ref, golden_out_pt, softcap=softcap, name="out")
        assert_fa_close(
            softmax_lse, golden_lseL_ref, golden_lseL_pt, softcap=softcap, name="softmax_lse"
        )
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

    golden_out_ref = None
    golden_out_pt = None
    if layout == "BSND":
        golden_out_ref = torch.empty((batch_size, q_seqlen, num_heads, head_size), dtype=data_type)
        golden_out_pt = torch.empty_like(golden_out_ref)
        golden_lseL_ref = torch.empty((batch_size, num_heads, q_seqlen), dtype=torch.float32)
        golden_lseL_pt = torch.empty_like(golden_lseL_ref)
    else:
        golden_out_ref = torch.empty((t_q_sum, num_heads, head_size), dtype=data_type)
        golden_out_pt = torch.empty_like(golden_out_ref)
        golden_lseL_ref = torch.empty((num_heads, t_q_sum), dtype=torch.float32)
        golden_lseL_pt = torch.empty_like(golden_lseL_ref)
    query_cpu = query.detach().cpu()
    key_cache_cpu = key_cache.detach().cpu()
    value_cache_cpu = value_cache.detach().cpu()
    block_tables_cpu = block_tables.cpu() if cache_mode == 1 else None
    if layout == "BSND":
        atten_mask, _, _ = make_golden_attention_mask(
            q_seqlen, kv_seqlen, is_causal, window_size_left, window_size_right
        )
        if cache_mode == 1:
            key_batched, value_batched = gather_paged_kv_batch(
                key_cache_cpu, value_cache_cpu, block_tables_cpu, kv_seqlen, block_size
            )
        else:
            key_batched, value_batched = key_cache_cpu, value_cache_cpu
        golden_out_ref, golden_lseL_ref, golden_out_pt, golden_lseL_pt = ref_flash_attention_pair(
            query_cpu, key_batched, value_batched, scale, atten_mask, data_type, softcap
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
        return
    query_padded = pad_packed_tensor(query_cpu, q_sequences, q_seqlen)
    if cache_mode == 1:
        key_padded, value_padded = gather_paged_kv_batch(
            key_cache_cpu, value_cache_cpu, block_tables_cpu, kv_seqlen, block_size
        )
    else:
        key_padded = pad_packed_tensor(key_cache_cpu, kv_sequences, kv_seqlen)
        value_padded = pad_packed_tensor(value_cache_cpu, kv_sequences, kv_seqlen)
    # Align each sequence using its actual Q/K lengths, not padded bounds.
    q_valid, _, atten_mask = make_padded_varlen_mask(
        q_sequences,
        kv_sequences,
        q_seqlen,
        kv_seqlen,
        is_causal,
        window_size_left,
        window_size_right,
    )
    golden_out_ref, golden_lse_ref, golden_out_pt, golden_lse_pt = ref_flash_attention_pair(
        query_padded, key_padded, value_padded, scale, atten_mask, data_type, softcap
    )
    fully_masked = atten_mask.all(dim=-1)
    golden_out_ref[fully_masked] = 0
    golden_out_pt[fully_masked] = 0
    golden_lse_ref = golden_lse_ref.masked_fill(fully_masked[:, None, :], torch.inf)
    golden_lse_pt = golden_lse_pt.masked_fill(fully_masked[:, None, :], torch.inf)
    golden_out_ref = golden_out_ref[q_valid]
    golden_out_pt = golden_out_pt[q_valid]
    golden_lse_ref = golden_lse_ref.permute(0, 2, 1)[q_valid].transpose(0, 1)
    golden_lse_pt = golden_lse_pt.permute(0, 2, 1)[q_valid].transpose(0, 1)
    assert_fa_close(out_out, golden_out_ref, golden_out_pt, softcap=softcap, name="out")
    assert_fa_close(softmax_lse, golden_lse_ref, golden_lse_pt, softcap=softcap, name="softmax_lse")
    return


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
    # data_type=torch.float16, return_attn_probs=False, is_causal=False
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 256, 512, 40, False, False, -1, -1, 0.0),
    (torch.float16, 4, 6, 1, 108, 256, 96, False, False, 0, 256, 0.0),
    (torch.float16, 4, 6, 2, 113, 211, 59, False, False, 64, 128, 0.0),
    (torch.float16, 4, 4, 4, 113, 203, 111, False, False, -1, -1, 2.0),
    (torch.float16, 4, 4, 1, 128, 217, 64, False, False, 0, 256, 2.0),
    (torch.float16, 4, 4, 2, 256, 512, 32, False, False, 64, 128, 2.0),
    # data_type=torch.bfloat16, return_attn_probs=False, is_causal=False
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 113, 203, 40, False, False, 512, 0, 0.0),
    (torch.bfloat16, 4, 6, 1, 128, 217, 64, False, False, 542, 647, 0.0),
    (torch.bfloat16, 4, 6, 2, 113, 211, 96, False, False, 826, 973, 0.0),
    (torch.bfloat16, 4, 4, 4, 256, 512, 32, False, False, 512, 0, 2.0),
    (torch.bfloat16, 4, 4, 1, 108, 256, 59, False, False, 542, 647, 2.0),
    (torch.bfloat16, 4, 4, 2, 113, 203, 111, False, False, 826, 973, 2.0),
    # data_type=torch.float16, return_attn_probs=False, is_causal=True
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 1024, 1024, 111, False, True, 0, 256, 0.0),
    (torch.float16, 4, 6, 1, 1024, 1023, 59, False, True, -1, -1, 0.0),
    (torch.float16, 4, 6, 2, 512, 256, 32, False, True, 64, 128, 0.0),
    (torch.float16, 4, 4, 4, 2048, 2048, 96, False, True, 0, 256, 2.0),
    (torch.float16, 4, 4, 1, 1023, 1024, 40, False, True, -1, -1, 2.0),
    (torch.float16, 4, 4, 2, 1024, 1024, 64, False, True, 64, 128, 2.0),
    # data_type=torch.bfloat16, return_attn_probs=False, is_causal=True
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 1024, 1023, 64, False, True, 512, 0, 0.0),
    (torch.bfloat16, 4, 6, 1, 1023, 1024, 59, False, True, 826, 973, 0.0),
    (torch.bfloat16, 4, 6, 2, 1024, 1024, 40, False, True, 542, 647, 0.0),
    (torch.bfloat16, 4, 4, 4, 2048, 2048, 32, False, True, 512, 0, 2.0),
    (torch.bfloat16, 4, 4, 1, 512, 256, 96, False, True, 826, 973, 2.0),
    (torch.bfloat16, 4, 4, 2, 1024, 1023, 111, False, True, 542, 647, 2.0),
    # data_type=torch.float16, return_attn_probs=True, is_causal=False
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 256, 512, 256, True, False, -1, -1, 0.0),
    (torch.float16, 4, 6, 1, 113, 203, 128, True, False, 64, 128, 0.0),
    (torch.float16, 4, 6, 2, 108, 256, 224, True, False, 0, 256, 0.0),
    (torch.float16, 4, 4, 4, 113, 211, 192, True, False, -1, -1, 2.0),
    (torch.float16, 4, 4, 1, 128, 217, 160, True, False, 64, 128, 2.0),
    (torch.float16, 4, 4, 2, 256, 512, 256, True, False, 0, 256, 2.0),
    # data_type=torch.bfloat16, return_attn_probs=True, is_causal=False
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 256, 512, 256, True, False, 512, 0, 0.0),
    (torch.bfloat16, 4, 6, 1, 128, 217, 160, True, False, 542, 647, 0.0),
    (torch.bfloat16, 4, 6, 2, 113, 211, 192, True, False, 826, 973, 0.0),
    (torch.bfloat16, 4, 4, 4, 108, 256, 224, True, False, 512, 0, 2.0),
    (torch.bfloat16, 4, 4, 1, 113, 203, 128, True, False, 542, 647, 2.0),
    (torch.bfloat16, 4, 4, 2, 256, 512, 256, True, False, 826, 973, 2.0),
    # data_type=torch.float16, return_attn_probs=True, is_causal=True
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 1024, 1024, 160, True, True, -1, -1, 0.0),
    (torch.float16, 4, 6, 1, 1023, 1024, 192, True, True, 64, 128, 0.0),
    (torch.float16, 4, 6, 2, 512, 256, 128, True, True, 0, 256, 0.0),
    (torch.float16, 4, 4, 4, 2048, 2048, 256, True, True, -1, -1, 2.0),
    (torch.float16, 4, 4, 1, 1024, 1023, 224, True, True, 64, 128, 2.0),
    (torch.float16, 4, 4, 2, 1024, 1024, 160, True, True, 0, 256, 2.0),
    # data_type=torch.bfloat16, return_attn_probs=True, is_causal=True
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 1023, 1024, 192, True, True, 512, 0, 0.0),
    (torch.bfloat16, 4, 6, 1, 2048, 2048, 256, True, True, 826, 973, 0.0),
    (torch.bfloat16, 4, 6, 2, 512, 256, 128, True, True, 542, 647, 0.0),
    (torch.bfloat16, 4, 4, 4, 1024, 1023, 224, True, True, 512, 0, 2.0),
    (torch.bfloat16, 4, 4, 1, 1024, 1024, 160, True, True, 826, 973, 2.0),
    (torch.bfloat16, 4, 4, 2, 1023, 1024, 192, True, True, 542, 647, 2.0),
    # Cross-entry migration for ordinary FlashAttention shapes and softcap.
    (torch.float16, 1, 1, 1, 1024, 1024, 128, True, False, -1, -1, 0.0),
    (torch.bfloat16, 5, 4, 4, 1024, 1024, 128, False, True, -1, -1, 0.0),
    (torch.float16, 7, 1, 1, 512, 512, 128, True, False, -1, -1, 30.0),
    (torch.float16, 4, 2, 1, 513, 513, 128, False, False, -1, -1, 30.0),
    (torch.bfloat16, 1, 1, 1, 1024, 1024, 128, True, False, -1, -1, 30.0),
    (torch.bfloat16, 5, 4, 4, 1024, 1024, 128, False, True, -1, -1, 30.0),
    (torch.float16, 2, 4, 2, 777, 888, 192, True, False, -1, -1, 0.0),
    (torch.bfloat16, 3, 6, 2, 711, 8192, 111, False, True, -1, -1, 30.0),
    # 127/129, 511/513, and 8K KV migration to the ordinary API.
    (torch.float16, 3, 10, 2, 127, 129, 35, False, False, -1, -1, 0.0),
    (torch.bfloat16, 5, 24, 4, 129, 127, 59, True, True, -1, -1, 0.0),
    (torch.float16, 7, 40, 8, 511, 513, 101, True, False, -1, -1, 0.0),
    (torch.bfloat16, 4, 10, 1, 65, 8192, 201, False, True, -1, -1, 0.0),
]


@pytest.mark.golden_api("flash_attn_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, return_attn_probs, is_causal, window_size_left, window_size_right, softcap",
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
):
    name = torch_npu.npu.get_device_name() if torch_npu.npu.device_count() > 0 else ""
    if "Ascend910" not in name and "Ascend950" not in name:
        pytest.skip("flash_attn_func only supports Ascend910/Ascend950")
    query, key_cache, value_cache, dout = make_attention_inputs(
        (batch_size, q_seqlen, num_heads, head_size),
        (batch_size, kv_seqlen, kv_heads, head_size),
        (batch_size, kv_seqlen, kv_heads, head_size),
        (batch_size, q_seqlen, num_heads, head_size),
        data_type,
        device="npu",
    )
    scale = 1.0 / (head_size**0.5)
    ret = flash_attn_func(
        query,
        key_cache,
        value_cache,
        softmax_scale=scale,
        causal=is_causal,
        window_size=[window_size_left, window_size_right],
        softcap=softcap,
        return_attn_probs=return_attn_probs,
    )
    if not return_attn_probs:
        out_out = ret
    else:
        out_out, softmax_lse = ret

    query_ref = query.detach().cpu()
    key_ref = key_cache.detach().cpu()
    value_ref = value_cache.detach().cpu()
    if "Ascend910" in name:
        # Only the backward block below differentiates these leaves; grad-free
        # inputs let the reference come from the persistent cache instead.
        query_ref.requires_grad_(True)
        key_ref.requires_grad_(True)
        value_ref.requires_grad_(True)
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
    if return_attn_probs and "Ascend910" in name:
        assert_fa_close(
            softmax_lse,
            golden_lseL_ref,
            golden_lseL_pt,
            softcap=softcap,
            name="softmax_lse",
        )
    if "Ascend910" in name or (
        "Ascend950" in name and window_size_left == -1 and window_size_right == -1
    ):
        dq_ag, dk_ag, dv_ag = torch.autograd.grad(out_out, (query, key_cache, value_cache), dout)
        dout_ref = dout.detach().cpu()
        dq_ref, dk_ref, dv_ref, dq_pt, dk_pt, dv_pt = cached_autograd_grads(
            os.environ.get("GOLDEN_CACHE_NODEID", "v3"),
            (golden_out_ref, golden_out_pt),
            (query_ref, key_ref, value_ref),
            dout_ref,
            metadata={"version": 3, "kind": "bsnd"},
            rebuild=reference_pair,
        )
        assert_fa_close(dq_ag, dq_ref, dq_pt, softcap=softcap, name="dQ")
        assert_fa_close(dk_ag, dk_ref, dk_pt, softcap=softcap, name="dK")
        assert_fa_close(dv_ag, dv_ref, dv_pt, softcap=softcap, name="dV")


# head_size > 256 backward test parameters
# Single-option parameters: fixed values
# batch_size: [1]
# window_size: [(-1, -1)], dropout_p: [0.0], deterministic: [False]

# Two-option parameters
# data_type: [torch.float16, torch.bfloat16]
# is_causal: [False, True]

# Multi-option parameters: grouped values
# head_size: [256, 272, 304, 320, 384, 464, 512]; 256 is the bucket-boundary control,
# 272/304/464 cover the 16-aligned (non-64-multiple) path above 256
# num_heads,kv_heads: [(2,2), (4,2), (1,1)]
# q_seqlen,kv_seqlen: [(128,128), (64,96), (127,129)]
# softcap: [0.0, 30.0]
# The forward path still caps head_size at 256, so out/lse come from the CPU
# reference; the shared bwd entry covers BSND and TND (cu_seqlens given).
bwd_headdim_cases = [
    # data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal, softcap, case_name
    (torch.float16, 1, 2, 2, 128, 128, 512, True, 0.0, "fp16-mha-causal"),
    (torch.bfloat16, 1, 4, 2, 64, 96, 512, False, 30.0, "bf16-gqa-softcap"),
    (torch.float16, 1, 1, 1, 127, 129, 512, True, 0.0, "fp16-tail"),
    (torch.bfloat16, 1, 2, 2, 128, 128, 384, True, 0.0, "bf16-d384"),
    (torch.float16, 1, 2, 2, 128, 128, 320, False, 0.0, "fp16-d320"),
    (torch.float16, 1, 2, 2, 128, 128, 272, True, 0.0, "fp16-d272-align16"),
    (torch.bfloat16, 1, 2, 2, 128, 128, 304, False, 0.0, "bf16-d304-align16"),
    (torch.float16, 1, 2, 2, 128, 128, 464, True, 0.0, "fp16-d464-align16"),
    (torch.float16, 1, 2, 2, 128, 128, 256, True, 0.0, "fp16-d256-control"),
    (torch.bfloat16, 1, 2, 2, 128, 128, 512, True, 0.0, "bf16-d512-causal"),
    (torch.float16, 1, 4, 2, 128, 128, 512, True, 0.0, "fp16-gqa-causal"),
    (torch.bfloat16, 1, 2, 1, 1537, 261, 512, False, 0.0, "split-q-d512-gqa"),
    (torch.float16, 1, 1, 1, 1025, 187, 128, False, 0.0, "split-q-d128-mha"),
]


def _bwd_headdim(
    dout,
    query,
    key,
    value,
    out,
    softmax_lse,
    *,
    is_causal,
    softcap,
    deterministic=False,
    cu_q=None,
    cu_k=None,
    max_seqlen_q=None,
    max_seqlen_k=None,
):
    """Run the shared bwd entry; dq/dk/dv are written in place by the wrapper."""
    dq, dk, dv = torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)
    _flash_attn_backward(
        dout,
        query,
        key,
        value,
        out,
        softmax_lse,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        dq=dq,
        dk=dk,
        dv=dv,
        softmax_scale=1.0 / (query.shape[-1] ** 0.5),
        is_causal=is_causal,
        window_size_left=-1,
        window_size_right=-1,
        softcap=softcap,
        deterministic=deterministic,
    )
    return dq, dk, dv


@pytest.mark.golden_api("flash_attn_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal, softcap, case_name",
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
    dq, dk, dv = _bwd_headdim(
        dout,
        query,
        key,
        value,
        golden_out_ref.npu().contiguous(),
        golden_lse_ref.npu().contiguous(),
        is_causal=is_causal,
        softcap=softcap,
    )
    dq_ref, dk_ref, dv_ref, dq_pt, dk_pt, dv_pt = cached_autograd_grads(
        os.environ.get("GOLDEN_CACHE_NODEID", "v3"),
        (golden_out_ref, golden_out_pt),
        (query_ref, key_ref, value_ref),
        dout,
        metadata={"version": 3, "kind": "bsnd-bwd-headdim"},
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
    with pytest.raises(RuntimeError, match=r"deterministic.*(?:head dimension|headdim) > 256"):
        _bwd_headdim(
            *_bwd_headdim_invalid_inputs(), is_causal=False, softcap=0.0, deterministic=True
        )


def test_bwd_headdim_rejects_above_512():
    with pytest.raises(RuntimeError, match=r"(?:head dimension|headdim) must be in \(0, 512\]"):
        _bwd_headdim(*_bwd_headdim_invalid_inputs(513), is_causal=False, softcap=0.0)


def test_bwd_headdim_rejects_unequal():
    dout, query, _, _, out, softmax_lse = _bwd_headdim_invalid_inputs()
    key = torch.zeros((1, 16, 1, 256), dtype=torch.float16, device="npu")
    value = torch.zeros_like(key)
    with pytest.raises(RuntimeError, match="query and key must have the same head dimension"):
        _bwd_headdim(dout, query, key, value, out, softmax_lse, is_causal=False, softcap=0.0)


# flash_attn_varlen_func test parameters
# Single-option parameters: fixed values
# batch_size: [4]

# Two-option parameters
# data_type: [torch.float16, torch.bfloat16]
# is_causal: [False, True]
# add_unused_qkv: [False, True]

# Multi-option parameters: grouped values
# softcap,num_heads,kv_heads: A=[(0.0,6,6), (0.0,6,1), (0.0,6,2), (2.0,4,4), (2.0,4,1), (2.0,4,2)]
# head_size: A=[32,59,64,80,96,111], B=[128,160,192,224,256]
# q_seqlen,kv_seqlen: A=[(1,147),(113,203),(128,217),(113,211),(108,256),(256,512)], B=[(512,256),(1024,1024),(1023,1024),(1024,1023),(2048,2048)]
# window_size_left,window_size_right: A=[(-1,-1),(0,256),(64,128)], B=[(512,0),(542,647),(826,973)]
varlen_cases = [
    # 48 cases in 8 groups dtype x causal x add_unused_qkv; the last four groups repeat the baseline coverage with unused suffixes
    # data_type=torch.float16, is_causal=False, add_unused_qkv=False
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 113, 203, 59, False, -1, -1, 0.0, False),
    (torch.float16, 4, 6, 1, 108, 256, 96, False, 0, 256, 0.0, False),
    (torch.float16, 4, 6, 2, 128, 217, 64, False, 64, 128, 0.0, False),
    (torch.float16, 4, 4, 4, 256, 512, 111, False, -1, -1, 2.0, False),
    (torch.float16, 4, 4, 1, 113, 211, 80, False, 0, 256, 2.0, False),
    (torch.float16, 4, 4, 2, 1, 147, 32, False, 64, 128, 2.0, False),
    # data_type=torch.bfloat16, is_causal=False, add_unused_qkv=False
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 113, 203, 59, False, 512, 0, 0.0, False),
    (torch.bfloat16, 4, 6, 1, 113, 211, 80, False, 542, 647, 0.0, False),
    (torch.bfloat16, 4, 6, 2, 108, 256, 96, False, 826, 973, 0.0, False),
    (torch.bfloat16, 4, 4, 4, 1, 147, 32, False, 512, 0, 2.0, False),
    (torch.bfloat16, 4, 4, 1, 128, 217, 64, False, 542, 647, 2.0, False),
    (torch.bfloat16, 4, 4, 2, 256, 512, 111, False, 826, 973, 2.0, False),
    # data_type=torch.float16, is_causal=True, add_unused_qkv=False
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 1024, 1024, 111, True, 0, 256, 0.0, False),
    (torch.float16, 4, 6, 1, 1024, 1023, 64, True, -1, -1, 0.0, False),
    (torch.float16, 4, 6, 2, 512, 256, 32, True, 64, 128, 0.0, False),
    (torch.float16, 4, 4, 4, 2048, 2048, 96, True, 0, 256, 2.0, False),
    (torch.float16, 4, 4, 1, 1023, 1024, 59, True, -1, -1, 2.0, False),
    (torch.float16, 4, 4, 2, 1024, 1024, 80, True, 64, 128, 2.0, False),
    # data_type=torch.bfloat16, is_causal=True, add_unused_qkv=False
    # softcap,num_heads,kv_heads=A, head_size=A, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 1024, 1023, 80, True, 512, 0, 0.0, False),
    (torch.bfloat16, 4, 6, 1, 1023, 1024, 64, True, 826, 973, 0.0, False),
    (torch.bfloat16, 4, 6, 2, 1024, 1024, 59, True, 542, 647, 0.0, False),
    (torch.bfloat16, 4, 4, 4, 2048, 2048, 32, True, 512, 0, 2.0, False),
    (torch.bfloat16, 4, 4, 1, 512, 256, 96, True, 826, 973, 2.0, False),
    (torch.bfloat16, 4, 4, 2, 1024, 1023, 111, True, 542, 647, 2.0, False),
    # data_type=torch.float16, is_causal=False, add_unused_qkv=True
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 113, 203, 256, False, -1, -1, 0.0, True),
    (torch.float16, 4, 6, 1, 108, 256, 128, False, 64, 128, 0.0, True),
    (torch.float16, 4, 6, 2, 113, 211, 224, False, 0, 256, 0.0, True),
    (torch.float16, 4, 4, 4, 1, 147, 192, False, -1, -1, 2.0, True),
    (torch.float16, 4, 4, 1, 128, 217, 160, False, 64, 128, 2.0, True),
    (torch.float16, 4, 4, 2, 256, 512, 256, False, 0, 256, 2.0, True),
    # data_type=torch.bfloat16, is_causal=False, add_unused_qkv=True
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=A, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 1, 147, 256, False, 512, 0, 0.0, True),
    (torch.bfloat16, 4, 6, 1, 256, 512, 160, False, 542, 647, 0.0, True),
    (torch.bfloat16, 4, 6, 2, 108, 256, 192, False, 826, 973, 0.0, True),
    (torch.bfloat16, 4, 4, 4, 113, 211, 224, False, 512, 0, 2.0, True),
    (torch.bfloat16, 4, 4, 1, 113, 203, 128, False, 542, 647, 2.0, True),
    (torch.bfloat16, 4, 4, 2, 128, 217, 256, False, 826, 973, 2.0, True),
    # data_type=torch.float16, is_causal=True, add_unused_qkv=True
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=A
    (torch.float16, 4, 6, 6, 1024, 1024, 160, True, -1, -1, 0.0, True),
    (torch.float16, 4, 6, 1, 1023, 1024, 192, True, 64, 128, 0.0, True),
    (torch.float16, 4, 6, 2, 512, 256, 128, True, 0, 256, 0.0, True),
    (torch.float16, 4, 4, 4, 2048, 2048, 256, True, -1, -1, 2.0, True),
    (torch.float16, 4, 4, 1, 1024, 1023, 224, True, 64, 128, 2.0, True),
    (torch.float16, 4, 4, 2, 1024, 1024, 160, True, 0, 256, 2.0, True),
    # data_type=torch.bfloat16, is_causal=True, add_unused_qkv=True
    # softcap,num_heads,kv_heads=A, head_size=B, (q_seqlen,kv_seqlen)=B, (window_size_left,window_size_right)=B
    (torch.bfloat16, 4, 6, 6, 1023, 1024, 192, True, 512, 0, 0.0, True),
    (torch.bfloat16, 4, 6, 1, 2048, 2048, 256, True, 826, 973, 0.0, True),
    (torch.bfloat16, 4, 6, 2, 512, 256, 128, True, 542, 647, 0.0, True),
    (torch.bfloat16, 4, 4, 4, 1024, 1023, 224, True, 512, 0, 2.0, True),
    (torch.bfloat16, 4, 4, 1, 1024, 1024, 160, True, 826, 973, 2.0, True),
    (torch.bfloat16, 4, 4, 2, 1023, 1024, 192, True, 542, 647, 2.0, True),
    # Long/odd packed varlen shapes and non-default batches.
    (torch.float16, 7, 5, 1, 777, 888, 192, False, -1, -1, 0.0, False),
    (torch.float16, 7, 5, 1, 1777, 1888, 256, True, -1, -1, 0.0, False),
    (torch.bfloat16, 1, 1, 1, 7777, 8192, 64, True, -1, -1, 0.0, False),
    (torch.bfloat16, 7, 5, 1, 711, 8192, 111, True, -1, -1, 0.0, False),
    (torch.float16, 7, 5, 1, 777, 888, 192, False, -1, -1, 30.0, False),
    (torch.float16, 7, 5, 1, 1777, 1888, 256, True, -1, -1, 30.0, False),
    (torch.bfloat16, 3, 4, 1, 2, 1024, 128, True, -1, -1, 0.0, False),
    (torch.bfloat16, 1, 8, 2, 13, 2048, 256, False, -1, -1, 30.0, False),
    # Signed/near-boundary SWA windows from the ATK supplement.
    (torch.bfloat16, 2, 4, 2, 512, 512, 128, False, 508, -256, 0.0, False),
    (torch.float16, 2, 4, 2, 512, 512, 128, True, -128, 864, 0.0, False),
    (torch.bfloat16, 2, 4, 2, 256, 512, 128, False, 511, 0, 0.0, False),
    # 127/129, 511/513, and 8K KV migration to packed varlen.
    (torch.float16, 3, 10, 2, 127, 129, 35, False, -1, -1, 0.0, False),
    (torch.bfloat16, 5, 24, 4, 129, 127, 59, True, -1, -1, 0.0, False),
    (torch.float16, 7, 40, 8, 511, 513, 101, True, 127, 0, 0.0, False),
    (torch.bfloat16, 8, 48, 4, 513, 511, 111, False, 511, 0, 0.0, False),
    (torch.float16, 3, 5, 1, 15, 8192, 151, False, -1, -1, 0.0, False),
    (torch.bfloat16, 4, 10, 1, 65, 8192, 201, True, -1, -1, 0.0, False),
    (torch.bfloat16, 2, 4, 2, 513, 129, 160, False, 127, 864, 2.0, True),
    # Effective-length variants: tile boundaries, GQA, and long KV.
    (torch.float16, 7, 5, 1, 777, 888, 192, False, -1, -1, 0.0, True),
    (torch.float16, 3, 10, 2, 127, 129, 35, False, -1, -1, 0.0, True),
    (torch.float16, 7, 40, 8, 511, 513, 101, True, 127, 0, 0.0, True),
    (torch.bfloat16, 4, 10, 1, 65, 8192, 201, True, -1, -1, 0.0, True),
]


@pytest.mark.golden_api("flash_attn_varlen_func")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, is_causal, window_size_left, window_size_right, softcap, add_unused_qkv",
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
    add_unused_qkv,
):
    name = torch_npu.npu.get_device_name() if torch_npu.npu.device_count() > 0 else ""
    if "Ascend910" not in name and "Ascend950" not in name:
        pytest.skip("flash_attn_varlen_func only supports Ascend910/950")
    if add_unused_qkv:
        seqlens_q, seqlens_k, used_q_lengths, used_k_lengths = make_varlen_seqlens_with_unused(
            batch_size, q_seqlen, kv_seqlen, is_causal
        )
    else:
        seqlens_q, seqlens_k = make_varlen_seqlens(batch_size, q_seqlen, kv_seqlen)
        used_q_lengths = seqlens_q
        used_k_lengths = seqlens_k
    cu_q = make_cu_seqlens(seqlens_q)
    cu_k = make_cu_seqlens(seqlens_k)
    int(cu_q[-1].item())
    int(cu_k[-1].item())
    max_seqlen_q = max(seqlens_q)
    max_seqlen_k = max(seqlens_k)
    query = make_packed_random_tensor(
        seqlens_q, max_seqlen_q, num_heads, head_size, data_type, device="npu", requires_grad=True
    )
    key = make_packed_random_tensor(
        seqlens_k, max_seqlen_k, kv_heads, head_size, data_type, device="npu", requires_grad=True
    )
    value = make_packed_random_tensor(
        seqlens_k, max_seqlen_k, kv_heads, head_size, data_type, device="npu", requires_grad=True
    )
    actual_seq_len = cu_q.npu()
    actual_kv_len = cu_k.npu()
    seqused_q = torch.tensor(used_q_lengths, dtype=torch.int32).npu() if add_unused_qkv else None
    seqused_k = torch.tensor(used_k_lengths, dtype=torch.int32).npu() if add_unused_qkv else None

    scale = 1.0 / (head_size**0.5)

    output_npu, softmax_lse = flash_attn_varlen_func(
        query,
        key,
        value,
        actual_seq_len,
        actual_kv_len,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale=scale,
        causal=is_causal,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        window_size=(window_size_left, window_size_right),
        softcap=softcap,
        return_attn_probs=True,
    )
    query_ref = query.detach().cpu()
    key_ref = key.detach().cpu()
    value_ref = value.detach().cpu()
    if "Ascend910" in name:
        # Only the backward block below differentiates these leaves; grad-free
        # inputs let the reference come from the persistent cache instead.
        query_ref.requires_grad_(True)
        key_ref.requires_grad_(True)
        value_ref.requires_grad_(True)
    q_valid, k_valid, atten_mask = make_padded_varlen_mask(
        used_q_lengths,
        used_k_lengths,
        max_seqlen_q,
        max_seqlen_k,
        is_causal,
        window_size_left,
        window_size_right,
    )

    def reference_pair(query_ref, key_ref, value_ref, differentiable=False):
        """Reference values for this case, ``out_ref``/``out_pt`` first.

        Shared by the forward check and the ``rebuild=`` fallback of
        ``cached_autograd_grads``, so the post-processing stays in the graph.
        """
        query_padded = pad_packed_tensor(query_ref, seqlens_q, max_seqlen_q)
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
    output_compare = output_npu
    if add_unused_qkv:
        output_compare = torch.cat(
            [output_npu[int(cu_q[i]) : int(cu_q[i]) + used_q_lengths[i]] for i in range(batch_size)]
        )
    assert_fa_close(output_compare, golden_out_ref, golden_out_pt, softcap=softcap, name="out")
    if "Ascend910" in name or "Ascend950" in name:
        lse_compare = softmax_lse
        if add_unused_qkv:
            lse_compare = torch.cat(
                [
                    lse_compare[:, int(cu_q[i]) : int(cu_q[i]) + used_q_lengths[i]]
                    for i in range(batch_size)
                ],
                dim=1,
            )
        assert_fa_close(
            lse_compare, golden_lseL_ref, golden_lseL_pt, softcap=softcap, name="softmax_lse"
        )
    if "Ascend910" in name or (
        "Ascend950" in name and window_size_left == -1 and window_size_right == -1
    ):
        dout = make_random_tensor(
            output_npu.shape, output_npu.dtype, low=-0.5, high=0.5, device="npu"
        )
        if add_unused_qkv:
            dout_compare = torch.cat(
                [dout[int(cu_q[i]) : int(cu_q[i]) + used_q_lengths[i]] for i in range(batch_size)]
            )
            output_for_grad = output_compare
        else:
            dout_compare = dout
            output_for_grad = output_npu
        dq_ag, dk_ag, dv_ag = torch.autograd.grad(
            output_for_grad, (query, key, value), dout_compare
        )
        dq_ref, dk_ref, dv_ref, dq_pt, dk_pt, dv_pt = cached_autograd_grads(
            os.environ.get("GOLDEN_CACHE_NODEID", "v3-varlen"),
            (golden_out_ref, golden_out_pt),
            (query_ref, key_ref, value_ref),
            dout_compare.detach().cpu(),
            metadata={"version": 3, "kind": "varlen"},
            rebuild=reference_pair,
        )
        if add_unused_qkv:
            # Kernel gradients outside the used prefixes are unspecified.
            dq_ag, dq_ref, dq_pt = [
                torch.cat(
                    [
                        grad[int(cu_q[i]) : int(cu_q[i]) + used_q_lengths[i]]
                        for i in range(batch_size)
                    ]
                )
                for grad in (dq_ag, dq_ref, dq_pt)
            ]
            dk_ag, dk_ref, dk_pt, dv_ag, dv_ref, dv_pt = [
                torch.cat(
                    [
                        grad[int(cu_k[i]) : int(cu_k[i]) + used_k_lengths[i]]
                        for i in range(batch_size)
                    ]
                )
                for grad in (dk_ag, dk_ref, dk_pt, dv_ag, dv_ref, dv_pt)
            ]
        assert_fa_close(dq_ag, dq_ref, dq_pt, softcap=softcap, name="dQ")
        assert_fa_close(dk_ag, dk_ref, dk_pt, softcap=softcap, name="dK")
        assert_fa_close(dv_ag, dv_ref, dv_pt, softcap=softcap, name="dV")


# packed (TND) backward test parameters
# softmax_lse uses the varlen (num_heads, total_q) layout with valid tokens only.
# head_size: [512, 464]; 464 covers the 16-aligned tail path in packed layout.
varlen_bwd_headdim_cases = [
    # data_type, num_heads, kv_heads, seqlens_q, seqlens_k, head_size, is_causal, softcap, case_name
    (torch.float16, 2, 2, [33, 32, 63], [48, 31, 49], 512, True, 0.0, "fp16-d512-causal"),
    (torch.bfloat16, 4, 2, [17, 47, 65], [31, 33, 65], 512, False, 30.0, "bf16-d512-gqa-softcap"),
    (torch.float16, 2, 2, [33, 32, 63], [48, 31, 49], 464, True, 0.0, "fp16-d464-align16"),
    (torch.float16, 2, 1, [1537, 65], [261, 97], 256, False, 0.0, "split-q-d256-ragged"),
    (torch.bfloat16, 1, 1, [1025, 33], [187, 49], 512, False, 0.0, "split-q-d512-ragged"),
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
    dq, dk, dv = _bwd_headdim(
        dout,
        query,
        key,
        value,
        golden_out_ref.npu().contiguous(),
        golden_lse_ref.npu().contiguous(),
        is_causal=is_causal,
        softcap=softcap,
        cu_q=cu_q,
        cu_k=cu_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
    )
    dq_ref, dk_ref, dv_ref, dq_pt, dk_pt, dv_pt = cached_autograd_grads(
        os.environ.get("GOLDEN_CACHE_NODEID", "v3-varlen"),
        (golden_out_ref, golden_out_pt),
        (query_ref, key_ref, value_ref),
        dout,
        metadata={"version": 3, "kind": "varlen-bwd-headdim"},
        inputs={"query": query_ref, "key": key_ref, "value": value_ref, "dout": dout},
        rebuild=reference_pair,
    )
    assert_fa_close(dq, dq_ref, dq_pt, softcap=softcap, name="dQ")
    assert_fa_close(dk, dk_ref, dk_pt, softcap=softcap, name="dK")
    assert_fa_close(dv, dv_ref, dv_pt, softcap=softcap, name="dV")


@pytest.mark.skipif(not _NPU_950, reason="Ascend950 only")
class TestAscend950Backward:
    """Alignment policy, grouped schedules and asynchronous tiling lifetime."""

    def _select_alignment(
        self, d, dv=None, *, s=4096, tnd=False, causal=False, batch=1, heads=16, kv_heads=4
    ):
        prefix = (s * batch,) if tnd else (batch, s)
        q, k, v = [
            torch.empty((*prefix, n, width), device="meta", dtype=torch.float16)
            for n, width in [(heads, d), (kv_heads, d), (kv_heads, dv or d)]
        ]
        cu = torch.empty(batch + 1, device="meta", dtype=torch.int32) if tnd else None
        return api950._backward_alignment(
            q, k, v, cu, cu, s, s, None, None, causal, -1, -1, 0.0, False
        )

    @pytest.mark.parametrize("tnd", [False, True])
    def test_dense_alignment(self, tnd):
        assert self._select_alignment(127, s=16384, tnd=tnd, heads=128, kv_heads=32) == (128, 128)
        assert self._select_alignment(127, tnd=tnd, s=512) is None
        assert self._select_alignment(127, tnd=tnd, causal=True) is None
        assert self._select_alignment(127, tnd=tnd, s=2047) == (128, 128)
        assert self._select_alignment(127, tnd=tnd, s=2048, heads=8, kv_heads=8) is None
        assert self._select_alignment(120, tnd=tnd, s=4096) == (128, 128)

    def test_multi_segment_tnd_keeps_native_layout(self):
        assert self._select_alignment(127, tnd=True, batch=2) is None

    def test_estimates_and_margin(self, monkeypatch):
        assert api950._backward_pad_cost_ns(1, 512, 16, 4, 127, False) == (101081, 231912)
        assert self._select_alignment(120, s=2048) is None
        assert self._select_alignment(127, s=2048) == (128, 128)
        for cost, expected in [(91, None), (90, (128, 128))]:
            monkeypatch.setattr(
                api950, "_backward_pad_cost_ns", lambda *args, cost=cost: (100, cost)
            )
            assert self._select_alignment(127) == expected

    def test_all_head_widths(self):
        for d in range(1, 513):
            choice = self._select_alignment(d)
            if d % 16 == 0:
                assert choice is None
            if choice is not None:
                width = (d + 15) // 16 * 16
                assert choice == (width, width)
        assert self._select_alignment(111, 125) is None
        assert self._select_alignment(165, 22) is None
        assert api950._backward_head_dims(165, 22) == (192, 128)
        assert self._select_alignment(513) is None

    def test_thread_local_slots(self):
        # Hold more live threads than either former LRU could accommodate.
        workers = 33
        barrier = threading.Barrier(workers, timeout=30)

        def slots(_):
            upload, plan = api950._upload_slot(), api950._aicpu_reuse()
            barrier.wait()
            assert upload is api950._upload_slot()
            assert plan is api950._aicpu_reuse()
            return upload, plan

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(slots, range(workers)))
        for group in zip(*results):
            assert len({id(slot) for slot in group}) == workers

    def _reference_case(self, batch, seq, heads, kv_heads, dim, causal, packed):
        # Independent FP32 reference. Autograd sums gradients across shared KV heads.
        gen = torch.Generator().manual_seed(583)

        def sample(n, d):
            return torch.randn(batch, seq, n, d, generator=gen).half().float().requires_grad_()

        q, k, v = sample(heads, dim), sample(kv_heads, dim), sample(kv_heads, 128)
        scale = dim**-0.5
        kh, vh = (x.repeat_interleave(heads // kv_heads, dim=2).transpose(1, 2) for x in (k, v))
        scores = (q.transpose(1, 2) @ kh.transpose(-1, -2)) * scale
        if causal:
            scores = scores.masked_fill(torch.ones(seq, seq, dtype=torch.bool).triu(1), -torch.inf)
        lse = scores.detach().logsumexp(-1)
        out = (scores.softmax(-1) @ vh).transpose(1, 2)
        dout = sample(heads, 128).detach()
        golden = torch.autograd.grad(out, (q, k, v), dout)
        if packed:
            lse = lse.transpose(0, 1).reshape(heads, batch * seq)

        def layout(x):
            return (x.flatten(0, 1) if packed else x).contiguous()

        cu = torch.arange(batch + 1, dtype=torch.int32, device="npu") * seq if packed else None
        inputs = [layout(x.detach()).half().npu() for x in (dout, q, k, v, out)]
        return (*inputs, lse.contiguous().npu()), cu, scale, tuple(layout(x) for x in golden)

    def _check_gradients(self, grads, golden):
        for actual, expected in zip(grads, golden, strict=True):
            relative = (actual.float().cpu() - expected).norm() / expected.norm()
            assert relative < 0.003

    @pytest.mark.parametrize(
        "seq,heads,kv_heads,dim,causal,packed",
        [
            (1032, 8, 1, 128, False, False),  # BSND MQA, shared L0A/L0B
            (1025, 8, 2, 128, False, True),  # TND GQA, one-row tail
            (192, 96, 1, 192, True, True),  # MLA, multiple local heads per lane
        ],
    )
    def test_backward_schedules(self, seq, heads, kv_heads, dim, causal, packed):
        args, cu, scale, golden = self._reference_case(
            1 if causal else 2, seq, heads, kv_heads, dim, causal, packed
        )
        grads = [torch.empty_like(x) for x in args[1:4]]
        maximum = seq if packed else None
        _flash_attn_backward(*args, cu, cu, None, None, maximum, maximum, *grads, scale, causal)
        self._check_gradients(grads, golden)

    def test_async_tnd_status(self):
        args, cu, scale, golden = self._reference_case(2, 1032, 8, 1, 128, False, True)
        ready = 1 << 8  # fag_aicpu::PLAN_READY
        *grads, status = api950.flash_attn_npu_3_950._bwd_async_tnd(
            *args, cu, cu, 1032, 1032, scale
        )
        assert status.item() & ready
        self._check_gradients(grads, golden)

        invalid = cu.clone()
        invalid[0] = 1
        # Outputs of a rejected plan are undefined. Only consume the status.
        status = api950.flash_attn_npu_3_950._bwd_async_tnd(*args, invalid, cu, 1032, 1032, scale)[
            -1
        ]
        assert status.item() == 2  # fag_aicpu::Status::InvalidStart
        torch.npu.synchronize()

    def test_upload_eviction(self):
        args, _, scale, golden = self._reference_case(1, 128, 8, 1, 128, False, False)
        streams = [torch.npu.Stream(), torch.npu.Stream()]
        torch.npu.synchronize()

        def launch():
            torch.npu.set_device(args[1].device)
            slot = api950._upload_slot()
            outputs = []
            for stream in streams:
                hits, uploads = slot.hits, slot.uploads
                with torch.npu.stream(stream):
                    # Allow for a cold first plan. Nine unique successors must
                    # evict the original entry from the eight-slot ring.
                    for index in (0, 0, 0, *range(1, 10), 0, 0):
                        # Vary the plan without synchronizing on cache replacement.
                        grads = [torch.empty_like(x) for x in args[1:4]]
                        _flash_attn_backward(
                            *args,
                            dq=grads[0],
                            dk=grads[1],
                            dv=grads[2],
                            softmax_scale=scale + index * 0.001,
                        )
                        if index == 0:
                            outputs.append(grads)
                assert slot.hits > hits
                assert slot.uploads - uploads >= 11
            return outputs

        # Release the worker's slot before waiting for either stream.
        with ThreadPoolExecutor(max_workers=1) as pool:
            outputs = pool.submit(launch).result()
        for stream in streams:
            stream.synchronize()
        for grads in outputs:
            self._check_gradients(grads, golden)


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
    import inspect

    if native:
        args = inspect.signature(api._flash_attn_forward_fake).bind(**inputs)
        args.apply_defaults()
        return api.flash_attn_npu_3.fwd(*args.arguments.values())
    return api._flash_attn_forward(**inputs)


@pytest.mark.skipif(
    not torch_npu.npu.is_available() or "Ascend910" not in torch_npu.npu.get_device_name(),
    reason="Ascend910 only",
)
class TestVarlenValidation:
    @pytest.fixture
    def api(self):
        from flash_attn_npu_3 import flash_attn_npu_interface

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
                api.flash_attn_varlen_func(**inputs, window_size=(1, 0), num_splits=1)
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

    @pytest.mark.parametrize("case", ["q_2d", "empty_batch", "empty_tokens"])
    def test_v3_varlen_cache_fake_validation(self, api, case):
        with FakeTensorMode():
            inputs = _varlen_validation_inputs(torch.float16)
            _invalidate_varlen_query(inputs, case)
            inputs.pop("cu_seqlens_k")
            inputs["k"] = torch.empty((1, 3, 1, 32), dtype=torch.float16, device="npu")
            inputs["v"] = torch.empty_like(inputs["k"])
            with pytest.raises(RuntimeError, match=_VARLEN_QUERY_ERRORS[case]):
                api._flash_attn_forward(**inputs)

    @pytest.mark.golden_api("flash_attn_varlen_func")
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("execution", ["eager", "fake", "compile"])
    def test_valid_swa_varlen(self, api, dtype, execution):
        with FakeTensorMode() if execution == "fake" else nullcontext():
            inputs = _varlen_validation_inputs(dtype)
            forward = api.flash_attn_varlen_func
            if execution == "compile":
                forward = torch.compile(forward, backend="aot_eager", fullgraph=True, dynamic=True)
            result = forward(**inputs, window_size=(1, 0), num_splits=1, return_attn_probs=True)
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


# flash_attn_with_kvcache test parameters (Ascend950 head_dim<=256 coverage, NPU only)
# Single-option parameters: fixed values
# data_type: [torch.float16]
# kv_heads: [2]
# block_size: [128]
# softcap: [0.0]
# window_size_left,window_size_right: [(-1,-1)]

# Two-option parameters
# is_causal: [False, True]
# cache_mode: [0, 1]
# layout: [BSND, TND]
# num_heads: baseline coverage [16], dedicated S/N axis-fusion coverage [2, 64]

# Multi-option parameters: grouped values
# head_size: A=[35, 64, 101, 128], B=[151, 192, 201, 256]
# batch_size,q_seqlen,kv_seqlen: A=[(1,256,128), (1,136,128), (2,256,256), (4,128,256), (2,128,128)], B=[(1,1024,128), (1,256,384), (1,128,128), (1,256,512), (1,256,192)]
# num_splits: A=[0, 1, 2] for cache=1 with layout=TND; B=[0, 1] otherwise
# Dedicated S/N axis-fusion cases also cover batch=[8,16],
# q_seqlen=[16,32,64], and kv_seqlen=[16,32,64,1024]
# Targeted supplements cover D=[1,2,4,8,16,31,32,59,63,111,127,224,255,256],
# MHA/MQA/non-standard GQA, odd batch=[3,5,7], and 127/129/511/513 boundaries.

hd_cases = [
    # data_type=torch.float16, is_causal=False, cache_mode=0, layout=BSND
    # head_size=A, (batch_size,q_seqlen,kv_seqlen)=A, num_splits=[0,1]
    (torch.float16, 2, 16, 2, 128, 128, 64, 0, 128, False, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 128, 101, 0, 128, False, "BSND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 136, 128, 128, 0, 128, False, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 4, 16, 2, 128, 256, 35, 0, 128, False, "BSND", 1, -1, -1, 0.0),
    (torch.float16, 2, 16, 2, 256, 256, 64, 0, 128, False, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 2, 16, 2, 128, 128, 101, 0, 128, False, "BSND", 1, -1, -1, 0.0),
    # data_type=torch.float16, is_causal=True, cache_mode=0, layout=BSND
    # head_size=A, (batch_size,q_seqlen,kv_seqlen)=B, num_splits=[0,1]
    (torch.float16, 1, 16, 2, 256, 384, 128, 0, 128, True, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 128, 128, 101, 0, 128, True, "BSND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 1024, 128, 35, 0, 128, True, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 192, 64, 0, 128, True, "BSND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 512, 128, 0, 128, True, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 384, 101, 0, 128, True, "BSND", 1, -1, -1, 0.0),
    # data_type=torch.float16, is_causal=False, cache_mode=1, layout=BSND
    # head_size=B, (batch_size,q_seqlen,kv_seqlen)=A, num_splits=[0,1]
    (torch.float16, 4, 16, 2, 128, 256, 192, 1, 128, False, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 136, 128, 201, 1, 128, False, "BSND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 128, 256, 1, 128, False, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 2, 16, 2, 256, 256, 151, 1, 128, False, "BSND", 1, -1, -1, 0.0),
    (torch.float16, 2, 16, 2, 128, 128, 192, 1, 128, False, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 4, 16, 2, 128, 256, 201, 1, 128, False, "BSND", 1, -1, -1, 0.0),
    # data_type=torch.float16, is_causal=True, cache_mode=1, layout=BSND
    # head_size=B, (batch_size,q_seqlen,kv_seqlen)=B, num_splits=[0,1]
    (torch.float16, 1, 16, 2, 256, 512, 201, 1, 128, True, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 128, 128, 256, 1, 128, True, "BSND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 384, 151, 1, 128, True, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 192, 192, 1, 128, True, "BSND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 1024, 128, 201, 1, 128, True, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 512, 256, 1, 128, True, "BSND", 1, -1, -1, 0.0),
    # data_type=torch.float16, is_causal=False, cache_mode=0, layout=TND
    # head_size=A, (batch_size,q_seqlen,kv_seqlen)=A, num_splits=[0,1]
    (torch.float16, 4, 16, 2, 128, 256, 101, 0, 128, False, "TND", 0, -1, -1, 0.0),
    (torch.float16, 2, 16, 2, 256, 256, 128, 0, 128, False, "TND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 128, 64, 0, 128, False, "TND", 0, -1, -1, 0.0),
    (torch.float16, 2, 16, 2, 128, 128, 35, 0, 128, False, "TND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 136, 128, 101, 0, 128, False, "TND", 0, -1, -1, 0.0),
    (torch.float16, 4, 16, 2, 128, 256, 128, 0, 128, False, "TND", 1, -1, -1, 0.0),
    # data_type=torch.float16, is_causal=True, cache_mode=0, layout=TND
    # head_size=A, (batch_size,q_seqlen,kv_seqlen)=B, num_splits=[0,1]
    (torch.float16, 1, 16, 2, 1024, 128, 64, 0, 128, True, "TND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 192, 101, 0, 128, True, "TND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 128, 128, 35, 0, 128, True, "TND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 512, 128, 0, 128, True, "TND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 384, 64, 0, 128, True, "TND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 1024, 128, 101, 0, 128, True, "TND", 1, -1, -1, 0.0),
    # data_type=torch.float16, is_causal=False, cache_mode=1, layout=TND
    # head_size=B, (batch_size,q_seqlen,kv_seqlen)=A, num_splits=[0,1,2]
    (torch.float16, 2, 16, 2, 128, 128, 192, 1, 128, False, "TND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 128, 201, 1, 128, False, "TND", 1, -1, -1, 0.0),
    (torch.float16, 4, 16, 2, 128, 256, 256, 1, 128, False, "TND", 0, -1, -1, 0.0),
    (torch.float16, 2, 16, 2, 256, 256, 151, 1, 128, False, "TND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 136, 128, 192, 1, 128, False, "TND", 1, -1, -1, 0.0),
    (torch.float16, 2, 16, 2, 128, 128, 201, 1, 128, False, "TND", 1, -1, -1, 0.0),
    # data_type=torch.float16, is_causal=True, cache_mode=1, layout=TND
    # head_size=B, (batch_size,q_seqlen,kv_seqlen)=B, num_splits=[0,1,2]
    (torch.float16, 1, 16, 2, 256, 384, 192, 1, 128, True, "TND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 512, 151, 1, 128, True, "TND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 1024, 128, 201, 1, 128, True, "TND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 128, 128, 256, 1, 128, True, "TND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 192, 192, 1, 128, True, "TND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 384, 151, 1, 128, True, "TND", 1, -1, -1, 0.0),
    # Ascend950 S/N axis-fusion coverage: large batch, small S, many query
    # heads, and unaligned head_size
    (torch.float16, 16, 2, 2, 64, 64, 35, 0, 128, False, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 16, 64, 2, 32, 32, 101, 0, 128, True, "BSND", 1, -1, -1, 0.0),
    (torch.float16, 16, 2, 2, 16, 16, 151, 1, 128, False, "TND", 0, -1, -1, 0.0),
    (torch.float16, 8, 64, 2, 64, 1024, 192, 1, 128, True, "TND", 1, -1, -1, 0.0),
    (torch.float16, 8, 2, 2, 16, 1024, 201, 0, 128, False, "TND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 1024, 128, 201, 0, 128, False, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 128, 384, 256, 0, 128, False, "BSND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 136, 128, 35, 0, 128, True, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 4, 16, 2, 128, 256, 64, 0, 128, True, "BSND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 128, 35, 1, 128, False, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 4, 16, 2, 128, 256, 64, 1, 128, False, "BSND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 1024, 128, 101, 1, 128, True, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 128, 384, 128, 1, 128, True, "BSND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 1024, 128, 201, 0, 128, False, "TND", 0, -1, -1, 0.0),
    (torch.float16, 4, 16, 2, 128, 256, 256, 0, 128, False, "TND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 192, 151, 0, 128, True, "TND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 128, 384, 192, 0, 128, True, "TND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 256, 128, 35, 1, 128, False, "TND", 0, -1, -1, 0.0),
    (torch.float16, 4, 16, 2, 128, 256, 64, 1, 128, False, "TND", 1, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 1024, 128, 101, 1, 128, True, "TND", 0, -1, -1, 0.0),
    (torch.float16, 1, 16, 2, 128, 384, 128, 1, 128, True, "TND", 1, -1, -1, 0.0),
    # Tiny HD tiers crossed with MHA/MQA/GQA, odd batches, and split boundaries.
    (torch.float16, 3, 4, 4, 127, 129, 1, 0, 128, False, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 5, 8, 1, 129, 127, 2, 1, 128, True, "BSND", 1, -1, -1, 0.0),
    (torch.float16, 7, 16, 4, 511, 513, 4, 0, 128, False, "TND", 0, -1, -1, 0.0),
    (torch.float16, 3, 32, 2, 513, 511, 8, 1, 128, True, "TND", 1, -1, -1, 0.0),
    (torch.float16, 5, 24, 1, 128, 512, 16, 1, 128, False, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 7, 8, 8, 512, 128, 32, 0, 128, True, "TND", 1, -1, -1, 0.0),
    # Unaligned/upper HD tiers with MQA, MHA, and non-standard GQA groups.
    (torch.float16, 1, 40, 1, 127, 513, 59, 0, 128, True, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 2, 48, 4, 129, 511, 111, 1, 128, False, "TND", 1, -1, -1, 0.0),
    (torch.float16, 4, 8, 8, 511, 513, 224, 1, 128, True, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 1, 64, 1, 513, 127, 256, 0, 128, False, "TND", 1, -1, -1, 0.0),
    # Power-of-two-minus-one HD boundaries paired with adjacent Sq/Sk cuts.
    (torch.float16, 3, 10, 2, 127, 128, 31, 0, 128, False, "BSND", 0, -1, -1, 0.0),
    (torch.float16, 5, 24, 4, 128, 129, 63, 1, 128, True, "TND", 1, -1, -1, 0.0),
    (torch.float16, 7, 40, 1, 511, 512, 127, 0, 128, False, "TND", 0, -1, -1, 0.0),
    (torch.float16, 1, 32, 8, 512, 513, 255, 1, 128, True, "BSND", 1, -1, -1, 0.0),
]


@pytest.mark.golden_api("flash_attn_with_kvcache")
@pytest.mark.parametrize(
    "data_type, batch_size, num_heads, kv_heads, q_seqlen, kv_seqlen, head_size, cache_mode, block_size, is_causal, layout, num_splits, window_size_left, window_size_right, softcap",
    hd_cases,
)
def test_fa_kvcache_ops_with_hd_le_256(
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
    layout,
    num_splits,
    window_size_left,
    window_size_right,
    softcap,
):
    is_varied = layout == "TND"
    torch_npu.npu.get_device_name() if torch_npu.npu.device_count() > 0 else ""
    test_fa_kvcache_ops(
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
        layout,
        is_varied,
        window_size_left,
        window_size_right,
        softcap,
        num_splits,
        new_kv=False,
    )


_FWD_INT32_MAX = 2**31 - 1


def _dimension_bound_error(name, value):
    return re.escape(
        f"{name} must be in [0, {_FWD_INT32_MAX}] for the 32-bit forward scheduler; got {value}"
    )


def _dimension_test_tensor(shape, dtype):
    # A broadcast view represents the offending shape with only one head's
    # storage. The host must reject it before allocating output or launching.
    base = torch.empty((1,) * (len(shape) - 1) + (shape[-1],), dtype=dtype, device="npu")
    return base.expand(shape)


@pytest.mark.skipif(
    not torch_npu.npu.is_available() or "Ascend910" not in torch_npu.npu.get_device_name(),
    reason="Ascend910 only",
)
class TestQueryDimensionBounds:
    @pytest.mark.parametrize("num_heads,kv_heads", [(0, 1), (3, 0)])
    def test_kvcache_rejects_zero_heads(self, num_heads, kv_heads):
        q = torch.zeros((1, 200, num_heads, 1), dtype=torch.bfloat16, device="npu")
        k = torch.zeros((1, 32, kv_heads, 1), dtype=q.dtype, device=q.device)
        v = torch.zeros_like(k)
        with pytest.raises(RuntimeError, match="heads in query and key/value must be positive"):
            flash_attn_with_kvcache(q, k, v, cache_seqlens=32, window_size=(0, 1))

    @pytest.mark.parametrize("execution", ["eager", "fake"])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("axis,name", [(0, "batch_size"), (1, "seqlen_q")])
    @pytest.mark.parametrize("size", [2**31, 2**31 + 1, 2**32 + 1])
    def test_query_dimension_overflow(self, execution, dtype, axis, name, size):
        context = FakeTensorMode() if execution == "fake" else nullcontext()
        with context:
            shape = [1, 1, 1, 16]
            shape[axis] = size
            q = _dimension_test_tensor(shape, dtype)
            k = _dimension_test_tensor((1, 1, 1, 16), dtype)
            v = _dimension_test_tensor((1, 1, 1, 16), dtype)
            with pytest.raises(RuntimeError, match=_dimension_bound_error(name, size)):
                flash_attn_with_kvcache(q, k, v, num_splits=1)

    @pytest.mark.parametrize("execution", ["eager", "fake"])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("max_seqlen_q", [-1, 2**31, 2**31 + 1, 2**32 + 1])
    def test_varlen_sequence_bound_overflow(self, execution, dtype, max_seqlen_q):
        context = FakeTensorMode() if execution == "fake" else nullcontext()
        with context:
            q = _dimension_test_tensor((1, 1, 16), dtype)
            k = _dimension_test_tensor((1, 1, 1, 16), dtype)
            v = _dimension_test_tensor((1, 1, 1, 16), dtype)
            cu_q = torch.tensor([0, 1], dtype=torch.int32, device="npu")
            with pytest.raises(
                RuntimeError, match=_dimension_bound_error("max_seqlen_q", max_seqlen_q)
            ):
                flash_attn_with_kvcache(
                    q, k, v, cu_seqlens_q=cu_q, max_seqlen_q=max_seqlen_q, num_splits=1
                )

    @pytest.mark.parametrize("axis,name", [(0, "batch_size"), (1, "seqlen_q")])
    def test_native_overflow_with_preallocated_output(self, axis, name):
        import inspect
        from flash_attn_npu_3 import flash_attn_npu_interface as api

        size = 2**31 + 1
        shape = [1, 1, 1, 16]
        shape[axis] = size
        q = _dimension_test_tensor(shape, torch.float16)
        k = _dimension_test_tensor((1, 1, 1, 16), torch.float16)
        v = _dimension_test_tensor((1, 1, 1, 16), torch.float16)
        out = torch.empty((1, 1, 1, 16), dtype=torch.float16, device="npu")
        args = inspect.signature(api._flash_attn_forward_fake).bind(q, k, v, out_=out)
        args.apply_defaults()
        with pytest.raises(RuntimeError, match=_dimension_bound_error(name, size)):
            api.flash_attn_npu_3.fwd(*args.arguments.values())

    @pytest.mark.parametrize("axis", [0, 1])
    def test_fake_int32_upper_bound_is_inclusive(self, axis):
        with FakeTensorMode():
            shape = [1, 1, 1, 16]
            shape[axis] = _FWD_INT32_MAX
            q = torch.empty(shape, dtype=torch.float16, device="npu")
            k = torch.empty((1, 1, 1, 16), dtype=torch.float16, device="npu")
            v = torch.empty_like(k)
            out = flash_attn_with_kvcache(q, k, v, num_splits=1)
            assert tuple(out.shape) == tuple(shape)

    @pytest.mark.parametrize("axis,name", [(0, "batch_size"), (1, "seqlen_q")])
    @pytest.mark.parametrize("dynamic", [False, True])
    def test_compile_rejects_overflow_before_execution(self, axis, name, dynamic):
        from flash_attn_npu_3 import flash_attn_npu_interface as api

        size = 2**31 + 1
        shape = [1, 1, 1, 16]
        shape[axis] = size
        q = _dimension_test_tensor(shape, torch.float16)
        k = _dimension_test_tensor((1, 1, 1, 16), torch.float16)
        v = _dimension_test_tensor((1, 1, 1, 16), torch.float16)
        compiled = torch.compile(
            api.flash_attn_with_kvcache, backend="aot_eager", fullgraph=True, dynamic=dynamic
        )
        # Dynamic tracing reports the symbolic dimension (e.g. s0). Eager and
        # static tracing must report the original concrete value.
        error = (
            re.escape(f"{name} must be in [0, {_FWD_INT32_MAX}]")
            if dynamic
            else _dimension_bound_error(name, size)
        )
        with pytest.raises(RuntimeError, match=error):
            compiled(q, k, v, num_splits=1)


# ---------------------------------------------------------------------------
# flash_attn_combine
# ---------------------------------------------------------------------------


def _combine_ref(out_partial, lse_partial):
    lse = torch.logsumexp(lse_partial, dim=0)
    scale = torch.exp(lse_partial - lse)
    scale = torch.where(torch.isfinite(scale), scale, torch.zeros_like(scale))
    out = (scale.unsqueeze(-1) * out_partial).sum(0)
    return out, lse


def _make_combine_lse_partial(num_splits, batch, seqlen, heads):
    # Produce the seqlen-contiguous view used by the in-tree attention kernels.
    return torch.randn(
        num_splits,
        batch,
        heads,
        seqlen,
        device="npu",
        dtype=torch.float32,
    ).transpose(-1, -2)


def _assert_combine_close(out, lse, out_ref, lse_ref, data_type):
    torch.testing.assert_close(lse.float(), lse_ref, atol=1e-4, rtol=1e-4)
    cast_ref = out_ref.to(data_type)
    cast_err = (cast_ref.float() - out_ref).abs().max().item()
    diff = (out.float() - out_ref).abs().max().item()
    assert diff <= 2.0 * cast_err + 1e-3, (
        f"out max diff {diff:.6f} exceeds 2x cast error {cast_err:.6f}"
    )


# data_type, num_splits, head_dim, seqlen
flash_attn_combine_dense_cases = [
    # data_type=torch.float16
    (torch.float16, 1, 64, 1),
    (torch.float16, 1, 64, 33),
    (torch.float16, 1, 64, 113),
    (torch.float16, 1, 96, 1),
    (torch.float16, 1, 96, 33),
    (torch.float16, 1, 96, 113),
    (torch.float16, 1, 128, 1),
    (torch.float16, 1, 128, 33),
    (torch.float16, 1, 128, 113),
    (torch.float16, 2, 64, 1),
    (torch.float16, 2, 64, 33),
    (torch.float16, 2, 64, 113),
    (torch.float16, 2, 96, 1),
    (torch.float16, 2, 96, 33),
    (torch.float16, 2, 96, 113),
    (torch.float16, 2, 128, 1),
    (torch.float16, 2, 128, 33),
    (torch.float16, 2, 128, 113),
    (torch.float16, 5, 64, 1),
    (torch.float16, 5, 64, 33),
    (torch.float16, 5, 64, 113),
    (torch.float16, 5, 96, 1),
    (torch.float16, 5, 96, 33),
    (torch.float16, 5, 96, 113),
    (torch.float16, 5, 128, 1),
    (torch.float16, 5, 128, 33),
    (torch.float16, 5, 128, 113),
    (torch.float16, 17, 64, 1),
    (torch.float16, 17, 64, 33),
    (torch.float16, 17, 64, 113),
    (torch.float16, 17, 96, 1),
    (torch.float16, 17, 96, 33),
    (torch.float16, 17, 96, 113),
    (torch.float16, 17, 128, 1),
    (torch.float16, 17, 128, 33),
    (torch.float16, 17, 128, 113),
    # data_type=torch.bfloat16
    (torch.bfloat16, 1, 64, 1),
    (torch.bfloat16, 1, 64, 33),
    (torch.bfloat16, 1, 64, 113),
    (torch.bfloat16, 1, 96, 1),
    (torch.bfloat16, 1, 96, 33),
    (torch.bfloat16, 1, 96, 113),
    (torch.bfloat16, 1, 128, 1),
    (torch.bfloat16, 1, 128, 33),
    (torch.bfloat16, 1, 128, 113),
    (torch.bfloat16, 2, 64, 1),
    (torch.bfloat16, 2, 64, 33),
    (torch.bfloat16, 2, 64, 113),
    (torch.bfloat16, 2, 96, 1),
    (torch.bfloat16, 2, 96, 33),
    (torch.bfloat16, 2, 96, 113),
    (torch.bfloat16, 2, 128, 1),
    (torch.bfloat16, 2, 128, 33),
    (torch.bfloat16, 2, 128, 113),
    (torch.bfloat16, 5, 64, 1),
    (torch.bfloat16, 5, 64, 33),
    (torch.bfloat16, 5, 64, 113),
    (torch.bfloat16, 5, 96, 1),
    (torch.bfloat16, 5, 96, 33),
    (torch.bfloat16, 5, 96, 113),
    (torch.bfloat16, 5, 128, 1),
    (torch.bfloat16, 5, 128, 33),
    (torch.bfloat16, 5, 128, 113),
    (torch.bfloat16, 17, 64, 1),
    (torch.bfloat16, 17, 64, 33),
    (torch.bfloat16, 17, 64, 113),
    (torch.bfloat16, 17, 96, 1),
    (torch.bfloat16, 17, 96, 33),
    (torch.bfloat16, 17, 96, 113),
    (torch.bfloat16, 17, 128, 1),
    (torch.bfloat16, 17, 128, 33),
    (torch.bfloat16, 17, 128, 113),
]


@pytest.mark.parametrize(
    "data_type, num_splits, head_dim, seqlen",
    flash_attn_combine_dense_cases,
)
def test_combine_dense(
    data_type,
    num_splits,
    head_dim,
    seqlen,
):
    batch, heads = 2, 4
    out_partial = torch.randn(
        num_splits,
        batch,
        seqlen,
        heads,
        head_dim,
        device="npu",
        dtype=torch.float32,
    )
    lse_partial = _make_combine_lse_partial(num_splits, batch, seqlen, heads)
    lse_partial[num_splits // 2 :, : batch // 2] = float("-inf")

    out, lse = flash_attn_combine(out_partial, lse_partial, out_dtype=data_type)
    assert out.shape == (batch, seqlen, heads, head_dim)
    assert out.dtype == data_type
    assert lse.shape == (batch, seqlen, heads)
    assert lse.dtype == torch.float32

    out_ref, lse_ref = _combine_ref(out_partial, lse_partial)
    _assert_combine_close(out, lse, out_ref, lse_ref, data_type)


# data_type, num_splits, head_dim
flash_attn_combine_varlen_cases = [
    # data_type=torch.float16
    (torch.float16, 2, 64),
    (torch.float16, 2, 128),
    (torch.float16, 2, 256),
    (torch.float16, 3, 64),
    (torch.float16, 3, 128),
    (torch.float16, 3, 256),
    (torch.float16, 32, 64),
    (torch.float16, 32, 128),
    (torch.float16, 32, 256),
    # data_type=torch.bfloat16
    (torch.bfloat16, 2, 64),
    (torch.bfloat16, 2, 128),
    (torch.bfloat16, 2, 256),
    (torch.bfloat16, 3, 64),
    (torch.bfloat16, 3, 128),
    (torch.bfloat16, 3, 256),
    (torch.bfloat16, 32, 64),
    (torch.bfloat16, 32, 128),
    (torch.bfloat16, 32, 256),
]


@pytest.mark.parametrize(
    "data_type, num_splits, head_dim",
    flash_attn_combine_varlen_cases,
)
def test_combine_varlen(
    data_type,
    num_splits,
    head_dim,
):
    total_q, heads = 257, 6
    out_partial = torch.randn(
        num_splits,
        total_q,
        heads,
        head_dim,
        device="npu",
        dtype=torch.float32,
    )
    lse_partial = torch.randn(
        num_splits,
        heads,
        total_q,
        device="npu",
        dtype=torch.float32,
    ).transpose(-1, -2)
    lse_partial[num_splits // 2 :, : total_q // 3] = float("-inf")

    out, lse = flash_attn_combine(out_partial, lse_partial, out_dtype=data_type)
    assert out.shape == (total_q, heads, head_dim)
    assert lse.shape == (total_q, heads)

    out_ref, lse_ref = _combine_ref(
        out_partial.unsqueeze(1),
        lse_partial.unsqueeze(1),
    )
    _assert_combine_close(
        out,
        lse,
        out_ref.squeeze(0),
        lse_ref.squeeze(0),
        data_type,
    )


def test_combine_large_seqlen_and_dtype_default():
    num_splits, batch, seqlen, heads, head_dim = 32, 1, 1024, 8, 128
    out_partial = torch.randn(
        num_splits,
        batch,
        seqlen,
        heads,
        head_dim,
        device="npu",
        dtype=torch.float32,
    )
    lse_partial = _make_combine_lse_partial(
        num_splits,
        batch,
        seqlen,
        heads,
    )

    out, lse = flash_attn_combine(out_partial, lse_partial)
    assert out.dtype == torch.float32
    out_ref, lse_ref = _combine_ref(out_partial, lse_partial)
    torch.testing.assert_close(out, out_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lse, lse_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("layout", ["BSND", "TND"])
def test_combine_accepts_standard_lse_layout(layout):
    num_splits, batch, seqlen, heads, head_dim = 3, 2, 17, 4, 96
    if layout == "BSND":
        out_partial = torch.randn(
            num_splits,
            batch,
            seqlen,
            heads,
            head_dim,
            device="npu",
            dtype=torch.float32,
        )
        lse_partial = torch.randn(
            num_splits,
            batch,
            seqlen,
            heads,
            device="npu",
            dtype=torch.float32,
        )
        out_ref, lse_ref = _combine_ref(out_partial, lse_partial)
    else:
        out_partial = torch.randn(
            num_splits,
            seqlen,
            heads,
            head_dim,
            device="npu",
            dtype=torch.float32,
        )
        lse_partial = torch.randn(
            num_splits,
            seqlen,
            heads,
            device="npu",
            dtype=torch.float32,
        )
        out_ref, lse_ref = _combine_ref(
            out_partial.unsqueeze(1),
            lse_partial.unsqueeze(1),
        )
        out_ref = out_ref.squeeze(0)
        lse_ref = lse_ref.squeeze(0)

    out, lse = flash_attn_combine(out_partial, lse_partial, out_dtype=torch.bfloat16)
    _assert_combine_close(out, lse, out_ref, lse_ref, torch.bfloat16)


def test_combine_preallocated_out_is_written_in_place():
    num_splits, batch, seqlen, heads, head_dim = 4, 1, 64, 4, 128
    out_partial = torch.randn(
        num_splits,
        batch,
        seqlen,
        heads,
        head_dim,
        device="npu",
        dtype=torch.float32,
    )
    lse_partial = _make_combine_lse_partial(
        num_splits,
        batch,
        seqlen,
        heads,
    )
    out = torch.empty(
        batch,
        seqlen,
        heads,
        head_dim,
        device="npu",
        dtype=torch.bfloat16,
    )
    ptr = out.data_ptr()

    result, _ = flash_attn_combine(
        out_partial,
        lse_partial,
        out=out,
    )
    assert result.data_ptr() == ptr
    out_ref, _ = _combine_ref(out_partial, lse_partial)
    cast_ref = out_ref.to(torch.bfloat16)
    cast_err = (cast_ref.float() - out_ref).abs().max().item()
    assert (result.float() - out_ref).abs().max().item() <= 2.0 * cast_err + 1e-3


def test_combine_fake_tensor():
    with FakeTensorMode():
        out_partial = torch.empty(
            2,
            1,
            8,
            2,
            64,
            device="npu",
            dtype=torch.float32,
        )
        lse_partial = torch.empty(
            2,
            1,
            8,
            2,
            device="npu",
            dtype=torch.float32,
        )
        out, lse = flash_attn_combine(
            out_partial,
            lse_partial,
            out_dtype=torch.bfloat16,
        )
    assert out.shape == (1, 8, 2, 64)
    assert out.dtype == torch.bfloat16
    assert lse.shape == (1, 8, 2)
    assert lse.dtype == torch.float32


def test_combine_torch_compile():
    num_splits, batch, seqlen, heads, head_dim = 2, 1, 8, 2, 64
    out_partial = torch.randn(
        num_splits,
        batch,
        seqlen,
        heads,
        head_dim,
        device="npu",
        dtype=torch.float32,
    )
    lse_partial = torch.randn(
        num_splits,
        batch,
        seqlen,
        heads,
        device="npu",
        dtype=torch.float32,
    )
    compiled = torch.compile(
        flash_attn_combine,
        backend="aot_eager",
        fullgraph=True,
        dynamic=False,
    )
    out, lse = compiled(out_partial, lse_partial, out_dtype=torch.bfloat16)
    out_ref, lse_ref = _combine_ref(out_partial, lse_partial)
    _assert_combine_close(out, lse, out_ref, lse_ref, torch.bfloat16)


def test_combine_all_masked_rows_produce_zero():
    num_splits, batch, seqlen, heads, head_dim = 3, 1, 8, 2, 64
    out_partial = torch.randn(
        num_splits,
        batch,
        seqlen,
        heads,
        head_dim,
        device="npu",
        dtype=torch.float32,
    )
    lse_partial = _make_combine_lse_partial(
        num_splits,
        batch,
        seqlen,
        heads,
    )
    lse_partial[:, :, :2] = float("-inf")

    out, lse = flash_attn_combine(
        out_partial,
        lse_partial,
        out_dtype=torch.bfloat16,
    )
    assert torch.isfinite(out).all()
    assert out[:, :2].abs().max().item() == 0.0
    assert torch.isinf(lse[:, :2]).all()
    assert (lse[:, :2] < 0).all()


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_combine_nonfinite_out_partial_preserves_ieee_special(sign):
    num_splits, batch, seqlen, heads, head_dim = 2, 1, 8, 2, 64
    out_partial = torch.randn(
        num_splits,
        batch,
        seqlen,
        heads,
        head_dim,
        device="npu",
        dtype=torch.float32,
    )
    out_partial[0, 0, 0, 0, 0] = sign * float("inf")
    lse_partial = _make_combine_lse_partial(num_splits, batch, seqlen, heads)

    out, lse = flash_attn_combine(out_partial, lse_partial, out_dtype=torch.bfloat16)
    out_ref, lse_ref = _combine_ref(out_partial, lse_partial)
    torch.testing.assert_close(lse, lse_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        out.float(),
        out_ref.to(torch.bfloat16).float(),
        atol=1e-3,
        rtol=1e-3,
        equal_nan=True,
    )


@pytest.mark.parametrize("special_lse", [float("inf"), float("nan")])
def test_combine_nonfinite_lse_masks_weights_and_preserves_lse(special_lse):
    num_splits, batch, seqlen, heads, head_dim = 2, 1, 8, 2, 64
    out_partial = torch.randn(
        num_splits,
        batch,
        seqlen,
        heads,
        head_dim,
        device="npu",
        dtype=torch.float32,
    )
    lse_partial = _make_combine_lse_partial(num_splits, batch, seqlen, heads)
    lse_partial[0, 0, 0, 0] = special_lse

    out, lse = flash_attn_combine(out_partial, lse_partial, out_dtype=torch.bfloat16)
    out_ref, lse_ref = _combine_ref(out_partial, lse_partial)
    torch.testing.assert_close(lse, lse_ref, atol=1e-4, rtol=1e-4, equal_nan=True)
    torch.testing.assert_close(
        out.float(),
        out_ref.to(torch.bfloat16).float(),
        atol=1e-3,
        rtol=1e-3,
        equal_nan=True,
    )


def test_combine_head_dim_zero_still_writes_lse():
    num_splits, batch, seqlen, heads = 2, 1, 8, 3
    out_partial = torch.empty(
        num_splits,
        batch,
        seqlen,
        heads,
        0,
        device="npu",
        dtype=torch.float32,
    )
    lse_partial = torch.randn(
        num_splits,
        batch,
        seqlen,
        heads,
        device="npu",
        dtype=torch.float32,
    )

    out, lse = flash_attn_combine(out_partial, lse_partial, out_dtype=torch.bfloat16)
    assert out.shape == (batch, seqlen, heads, 0)
    assert out.numel() == 0
    torch.testing.assert_close(lse, torch.logsumexp(lse_partial, dim=0), atol=1e-4, rtol=1e-4)


def test_combine_error_contract():
    num_splits, batch, seqlen, heads, head_dim = 2, 1, 8, 2, 64
    out_partial = torch.randn(
        num_splits,
        batch,
        seqlen,
        heads,
        head_dim,
        device="npu",
        dtype=torch.float32,
    )
    lse_partial = _make_combine_lse_partial(
        num_splits,
        batch,
        seqlen,
        heads,
    )

    with pytest.raises(RuntimeError, match="fp32"):
        flash_attn_combine(
            out_partial.to(torch.float16),
            lse_partial,
            out_dtype=torch.float16,
        )

    bad_lse = torch.randn(
        num_splits,
        batch,
        seqlen + 1,
        heads,
        device="npu",
        dtype=torch.float32,
    )
    with pytest.raises(RuntimeError, match="shape"):
        flash_attn_combine(out_partial, bad_lse, out_dtype=torch.float16)

    big_partial = torch.randn(
        257,
        1,
        1,
        1,
        64,
        device="npu",
        dtype=torch.float32,
    )
    big_lse = torch.randn(
        257,
        1,
        1,
        1,
        device="npu",
        dtype=torch.float32,
    )
    with pytest.raises(RuntimeError, match="256"):
        flash_attn_combine(big_partial, big_lse, out_dtype=torch.float16)

    oversized_partial = torch.randn(
        1,
        1,
        1,
        1,
        1024,
        device="npu",
        dtype=torch.float32,
    )
    oversized_lse = torch.randn(1, 1, 1, 1, device="npu", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="UB budget"):
        flash_attn_combine(oversized_partial, oversized_lse, out_dtype=torch.float16)


# data_type, layout, num_splits, head_dim, seqlen
flash_attn_combine_additional_cases = [
    (torch.float16, "BSND", 256, 64, 1),
    (torch.float16, "TND", 256, 64, 1),
    (torch.bfloat16, "BSND", 256, 64, 1),
    (torch.bfloat16, "TND", 256, 64, 1),
    (torch.float16, "BSND", 1, 113, 7),
    (torch.float16, "TND", 1, 200, 3),
    (torch.bfloat16, "BSND", 1, 113, 9),
    (torch.bfloat16, "TND", 1, 200, 5),
    (torch.float16, "BSND", 8, 113, 17),
    (torch.float16, "TND", 8, 200, 17),
    (torch.bfloat16, "BSND", 8, 113, 13),
    (torch.bfloat16, "TND", 8, 200, 13),
    (torch.float16, "BSND", 32, 256, 17),
    (torch.float16, "TND", 32, 256, 17),
    (torch.bfloat16, "BSND", 32, 256, 17),
    (torch.bfloat16, "TND", 32, 256, 17),
]


@pytest.mark.parametrize(
    "data_type, layout, num_splits, head_dim, seqlen",
    flash_attn_combine_additional_cases,
)
def test_combine_additional_coverage(
    data_type,
    layout,
    num_splits,
    head_dim,
    seqlen,
):
    batch, heads = 2, 3
    if layout == "BSND":
        out_partial = torch.randn(
            num_splits,
            batch,
            seqlen,
            heads,
            head_dim,
            device="npu",
            dtype=torch.float32,
        )
        lse_partial = _make_combine_lse_partial(
            num_splits,
            batch,
            seqlen,
            heads,
        )
        if num_splits > 1:
            lse_partial[num_splits // 2 :, :, : max(1, seqlen // 3)] = float("-inf")
        out_ref, lse_ref = _combine_ref(out_partial, lse_partial)
    else:
        out_partial = torch.randn(
            num_splits,
            seqlen,
            heads,
            head_dim,
            device="npu",
            dtype=torch.float32,
        )
        lse_partial = torch.randn(
            num_splits,
            heads,
            seqlen,
            device="npu",
            dtype=torch.float32,
        ).transpose(-1, -2)
        if num_splits > 1:
            lse_partial[num_splits // 2 :, : max(1, seqlen // 3)] = float("-inf")
        out_ref, lse_ref = _combine_ref(
            out_partial.unsqueeze(1),
            lse_partial.unsqueeze(1),
        )
        out_ref = out_ref.squeeze(0)
        lse_ref = lse_ref.squeeze(0)

    out, lse = flash_attn_combine(out_partial, lse_partial, out_dtype=data_type)
    expected_shape = (
        (batch, seqlen, heads, head_dim) if layout == "BSND" else (seqlen, heads, head_dim)
    )
    assert tuple(out.shape) == expected_shape
    assert out.dtype == data_type
    assert tuple(lse.shape) == expected_shape[:-1]
    torch.testing.assert_close(lse.float(), lse_ref, atol=1e-4, rtol=1e-4)
    _assert_combine_close(out, lse, out_ref, lse_ref, data_type)


# data_type, layout, num_splits, head_dim, seqlen
flash_attn_combine_extra_cases = [
    (torch.float16, "BSND", 64, 59, 31),
    (torch.float16, "TND", 64, 111, 65),
    (torch.float16, "BSND", 128, 160, 127),
    (torch.float16, "TND", 128, 192, 65),
    (torch.float16, "BSND", 256, 255, 31),
    (torch.float16, "TND", 256, 59, 31),
    (torch.bfloat16, "BSND", 64, 111, 65),
    (torch.bfloat16, "TND", 64, 160, 127),
    (torch.bfloat16, "BSND", 128, 192, 31),
    (torch.bfloat16, "TND", 128, 255, 65),
    (torch.bfloat16, "BSND", 256, 111, 31),
    (torch.bfloat16, "TND", 256, 160, 31),
    (torch.float32, "BSND", 5, 160, 31),
    (torch.float32, "TND", 5, 192, 65),
    (torch.float32, "BSND", 1, 255, 1),
]


@pytest.mark.parametrize(
    "data_type, layout, num_splits, head_dim, seqlen",
    flash_attn_combine_extra_cases,
)
def test_combine_extra_coverage(
    data_type,
    layout,
    num_splits,
    head_dim,
    seqlen,
):
    batch, heads = 2, 2
    if layout == "BSND":
        out_partial = torch.randn(
            num_splits,
            batch,
            seqlen,
            heads,
            head_dim,
            device="npu",
            dtype=torch.float32,
        )
        lse_partial = _make_combine_lse_partial(
            num_splits,
            batch,
            seqlen,
            heads,
        )
        if num_splits > 1:
            lse_partial[num_splits // 2 :, :, : max(1, seqlen // 3)] = float("-inf")
        out_ref, lse_ref = _combine_ref(out_partial, lse_partial)
        expected_shape = (batch, seqlen, heads, head_dim)
    else:
        out_partial = torch.randn(
            num_splits,
            seqlen,
            heads,
            head_dim,
            device="npu",
            dtype=torch.float32,
        )
        lse_partial = torch.randn(
            num_splits,
            heads,
            seqlen,
            device="npu",
            dtype=torch.float32,
        ).transpose(-1, -2)
        if num_splits > 1:
            lse_partial[num_splits // 2 :, : max(1, seqlen // 3)] = float("-inf")
        out_ref, lse_ref = _combine_ref(
            out_partial.unsqueeze(1),
            lse_partial.unsqueeze(1),
        )
        out_ref = out_ref.squeeze(0)
        lse_ref = lse_ref.squeeze(0)
        expected_shape = (seqlen, heads, head_dim)

    out, lse = flash_attn_combine(out_partial, lse_partial, out_dtype=data_type)
    assert tuple(out.shape) == expected_shape
    assert out.dtype == data_type
    assert tuple(lse.shape) == expected_shape[:-1]
    torch.testing.assert_close(lse.float(), lse_ref, atol=1e-4, rtol=1e-4)
    _assert_combine_close(out, lse, out_ref, lse_ref, data_type)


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


# BNSD (B, H, S, D) QKV layout gate cases for the v3 backend (910 and 950).
# batch, data_type, num_heads, kv_heads, head_size, q_seqlen, kv_seqlen, is_causal
flash_attn_func_bnsd_cases = [
    (2, torch.float16, 8, 2, 128, 64, 128, False),
    (2, torch.bfloat16, 8, 2, 128, 64, 128, False),
    (2, torch.float16, 8, 2, 128, 64, 128, True),
    (2, torch.bfloat16, 8, 2, 128, 64, 128, True),
    (2, torch.bfloat16, 16, 4, 128, 64, 128, False),
    (2, torch.bfloat16, 8, 2, 192, 64, 128, False),
]


@pytest.mark.golden_api("flash_attn_func")
@pytest.mark.parametrize(
    "batch, data_type, num_heads, kv_heads, head_size, q_seqlen, kv_seqlen, is_causal",
    flash_attn_func_bnsd_cases,
)
def test_v3_bnsd_flash_attn_func(
    batch, data_type, num_heads, kv_heads, head_size, q_seqlen, kv_seqlen, is_causal
):
    scale = 1.0 / (head_size**0.5)
    q, k, v = _bnsd_inputs(batch, q_seqlen, kv_seqlen, data_type, num_heads, kv_heads, head_size)
    out_ref, _, out_pt, _ = _bnsd_golden(q, k, v, data_type, scale, causal=is_causal)

    out, _ = flash_attn_func(
        q,
        k,
        v,
        softmax_scale=scale,
        causal=is_causal,
        return_attn_probs=True,
    )
    assert tuple(out.shape) == (batch, q_seqlen, num_heads, head_size)
    assert_fa_close(out, out_ref, out_pt, name="v3_bnsd_func_out")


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
def test_v3_bnsd_flash_attn_with_kvcache(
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

    out, lse, *_ = flash_attn_with_kvcache(
        q.transpose(1, 2),
        k_junk.transpose(1, 2),
        v_junk.transpose(1, 2),
        cache_seqlens=cache_seqlens,
        softmax_scale=scale,
        causal=True,
        return_softmax_lse=True,
    )
    assert tuple(out.shape) == (batch, q_seqlen, num_heads, head_size)
    assert_fa_close(out, out_ref, out_pt, name="v3_bnsd_kvcache_out")
    assert_fa_close(lse, lse_ref, lse_pt, name="v3_bnsd_kvcache_lse")


# --- MLA (Multi-head Latent Attention) simple gate cases ---------------------
# Ascend910 only; Ascend950 does not support MLA.
_NPU_910 = torch_npu.npu.is_available() and "Ascend910" in torch_npu.npu.get_device_name()
skip_unless_910_mla = pytest.mark.skipif(not _NPU_910, reason="MLA is Ascend910 only")

# form, data_type, batch, q_seqlen, kv_seqlen, num_heads, kv_heads,
# head_size_qk, head_size_v, is_causal
#   prefill (unabsorbed): q/k head dim 192, v head dim 128
#   decode  (absorbed)  : q head dim 64 (rope) + qv head dim 512 (nope),
#                         k head dim 64, v head dim 512, kv_heads == 1
mla_cases = [
    ("prefill", torch.bfloat16, 1, 198, 198, 32, 32, 192, 128, True),
    ("decode", torch.bfloat16, 1, 1, 1025, 32, 1, 64, 512, False),
]


def _mla_inputs(case, seed=2026):
    form, data_type, batch, sq, sk, heads, heads_k, dq, dv, _ = case
    gen = torch.Generator().manual_seed(seed)

    def rnd(shape):
        return make_random_tensor(shape, data_type, generator=gen, device="npu")

    q = rnd((batch, sq, heads, dq))
    k = rnd((batch, sk, heads_k, dq))
    v = rnd((batch, sk, heads_k, dv))
    qv = rnd((batch, sq, heads, dv)) if form == "decode" else None
    return q, k, v, qv


def _mla_scale(case):
    form, _, _, _, _, _, _, dq, dv, _ = case
    return (dq + (dv if form == "decode" else 0)) ** -0.5


def _mla_golden(case, q, k, v, qv, scale):
    form, data_type, _, sq, sk, _, _, _, _, is_causal = case
    q_cpu = q.contiguous().cpu()
    k_cpu = k.contiguous().cpu()
    v_cpu = v.contiguous().cpu()
    if form == "decode":
        # absorbed score = scale * (q @ k^T + qv @ v^T): merge into a 576-wide
        # q/k pair so the plain prefill reference applies unchanged.
        q_cpu = torch.cat([q_cpu, qv.contiguous().cpu()], dim=-1)
        k_cpu = torch.cat([k_cpu, v_cpu], dim=-1)
    mask, _, _ = make_golden_attention_mask(sq, sk, is_causal, -1, -1)
    return ref_flash_attention_pair(q_cpu, k_cpu, v_cpu, scale, mask, data_type, 0.0)


@pytest.mark.golden_api("flash_attn_func")
@skip_unless_910_mla
@pytest.mark.parametrize("case", mla_cases, ids=["mla_prefill", "mla_decode"])
def test_v3_mla_flash_attn_func(case):
    _, _, batch, sq, _, heads, _, _, dv, is_causal = case
    scale = _mla_scale(case)
    q, k, v, qv = _mla_inputs(case)
    out_ref, _, out_pt, _ = _mla_golden(case, q, k, v, qv, scale)

    out = flash_attn_func(q, k, v, softmax_scale=scale, causal=is_causal, qv=qv)
    assert tuple(out.shape) == (batch, sq, heads, dv)
    assert_fa_close(out, out_ref, out_pt, name="v3_mla_func_out")


@pytest.mark.golden_api("flash_attn_varlen_func")
@skip_unless_910_mla
@pytest.mark.parametrize("case", mla_cases, ids=["mla_prefill", "mla_decode"])
def test_v3_mla_flash_attn_varlen_func(case):
    _, _, _, sq, sk, heads, _, _, dv, is_causal = case
    scale = _mla_scale(case)
    q, k, v, qv = _mla_inputs(case)
    out_ref, _, out_pt, _ = _mla_golden(case, q, k, v, qv, scale)

    out = flash_attn_varlen_func(
        q[0],
        k[0],
        v[0],
        make_cu_seqlens([sq]).npu(),
        make_cu_seqlens([sk]).npu(),
        max_seqlen_q=sq,
        max_seqlen_k=sk,
        qv=None if qv is None else qv[0],
        softmax_scale=scale,
        causal=is_causal,
    )
    assert tuple(out.shape) == (sq, heads, dv)
    assert_fa_close(out, out_ref[0], out_pt[0], name="v3_mla_varlen_out")


@pytest.mark.golden_api("flash_attn_with_kvcache")
@skip_unless_910_mla
@pytest.mark.parametrize("case", mla_cases, ids=["mla_prefill", "mla_decode"])
def test_v3_mla_flash_attn_with_kvcache(case):
    _, _, batch, sq, sk, heads, _, _, dv, is_causal = case
    scale = _mla_scale(case)
    q, k, v, qv = _mla_inputs(case)
    out_ref, _, out_pt, _ = _mla_golden(case, q, k, v, qv, scale)

    # k/v are handed over as the only cache content, so cache_seqlens == kv_seqlen.
    out = flash_attn_with_kvcache(
        q,
        k,
        v,
        qv=qv,
        cache_seqlens=sk,
        softmax_scale=scale,
        causal=is_causal,
    )
    assert tuple(out.shape) == (batch, sq, heads, dv)
    assert_fa_close(out, out_ref, out_pt, name="v3_mla_kvcache_out")


@pytest.mark.skipif("Ascend950" not in torch_npu.npu.get_device_name(), reason="Ascend950 only")
class TestCrossPrefix950(CrossPrefix950Mixin):
    dense = staticmethod(flash_attn_func)
    varlen = staticmethod(flash_attn_varlen_func)
    fusion = staticmethod(torch_npu.npu_fusion_attention)

    def test_single_backward_needs_no_cache(self):
        inp = tuple(self._tensor(n, 1, 128, torch.float16) for n in (1025, 187, 187))
        out = self._forward(inp, self._prefix([1025]), self._prefix([187]), 1025, 187)
        assert out.grad_fn.prefix_copy is None
        dy = torch.randn_like(out)
        grads = torch.autograd.grad(out, inp, dy)
        assert out.grad_fn.prefix_copy is None
        ref = torch_npu.npu_fusion_attention(
            *inp,
            1,
            "TND",
            scale=128**-0.5,
            keep_prob=1.0,
            actual_seq_qlen=(1025,),
            actual_seq_kvlen=(187,),
        )[0]
        for got, target in zip(grads, torch.autograd.grad(ref, inp, dy)):
            assert float((got.float() - target.float()).norm() / target.float().norm()) < 0.002
