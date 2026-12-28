# FA4 CATLASS DSL Usage Examples

Run these examples in order in a Python file on Ascend 950. Later examples reuse the imports, callbacks, and tensors defined earlier.

## Installation

Use Python 3.10–3.13 with PyTorch 2.9 or newer and a matching `torch_npu`.
Install one of the CATLASS wheels below and source the matching CANN
`set_env.sh` before running the examples.

| Wheel | Minimum CANN | FP16/BF16 and mask | MXFP8 forward | FA4 cross-process cache |
| --- | --- | --- | --- | --- |
| `ascend-catlass-dsl==2.1.0` | 9.1.0 | Yes | Requires 2.2 or newer | Requires 2.2 or newer |
| `ascend-catlass-dsl==2.2.0` or `ascend-catlass-dsl==2.2.1` | 9.2.0 | Yes | Yes | Yes |
| `ascend-catlass==2.3.0` | 9.2.0 | Yes | Yes | Yes |

Install `ascend-catlass==2.3.0` for CATLASS 2.3 (2.1.0/2.2.x use
`ascend-catlass-dsl`). With 2.1.0 or 2.2.0, run `python -m catlass.bc_compile`
after sourcing CANN to initialize the bitcode cache for the selected toolchain.
Use `tla.pipes` for the pipe constants in custom TLA callbacks.

## Fixed-length attention with a custom mask

```python
import torch
import torch_npu
from catlass import tla

from flash_attn_npu_4 import flash_attn_func, flash_attn_varlen_func
from flash_attn_npu_4.catlass_dsl import compute_block_sparsity, simt
from flash_attn_npu_4.catlass_dsl.block_sparsity import transpose_block_sparsity


torch.npu.set_device(0)


@simt
@tla.jit
def local_mask(b, h, q_idx, kv_idx, info, aux):
    # info[0] and info[1] are the segment Q/KV lengths; align bottom-right.
    center = q_idx + info[1] - info[0]
    return (kv_idx <= center) & (kv_idx >= center - 128)


q = torch.randn(2, 256, 4, 128, device="npu", dtype=torch.float16, requires_grad=True)
k = torch.randn(2, 256, 2, 128, device="npu", dtype=torch.float16, requires_grad=True)
v = torch.randn_like(k, requires_grad=True)

out, lse = flash_attn_func(q, k, v, mask_mod=local_mask, return_lse=True)
(out.float().square().mean() + lse.mean()).backward()
```

## Custom score and backward

```python
@simt
@tla.jit
def scale_score(s, b, h, q_idx, kv_idx, info, aux, scalars):
    return s * scalars[0]


@simt
@tla.jit
def scale_score_bwd(g, s, b, h, q_idx, kv_idx, info, aux, scalars):
    return g * scalars[0]


out = flash_attn_func(
    q, k, v,
    score_mod=scale_score,
    score_mod_bwd=scale_score_bwd,
    aux_scalars=(0.5,),
)
out.float().square().mean().backward()
```

## Packed attention

```python
cu = torch.tensor([0, 128, 320], dtype=torch.int32, device=q.device)
pq = torch.randn(320, 4, 128, device=q.device, dtype=q.dtype, requires_grad=True)
pk = torch.randn(320, 2, 128, device=q.device, dtype=q.dtype, requires_grad=True)
pv = torch.randn_like(pk, requires_grad=True)

pout, plse = flash_attn_varlen_func(
    pq, pk, pv,
    cu_seqlens_q=cu,
    cu_seqlens_k=cu,
    max_seqlen_q=192,
    max_seqlen_k=192,
    mask_mod=local_mask,
    return_lse=True,
)
pout.float().square().mean().backward()
```

## Block-sparse attention

```python
def sparse_attention(q, k, v):
    batch, sq, heads, _ = q.shape
    sk = k.shape[1]
    blocks = compute_block_sparsity(
        128, 128, batch, heads, sq, sk,
        local_mask, None, q.device,
    )
    blocks_bwd = transpose_block_sparsity(
        blocks,
        batch_size=batch,
        num_heads=heads,
        seqlen_q=sq,
        seqlen_k=sk,
    )
    return flash_attn_func(
        q, k, v,
        mask_mod=local_mask,
        block_sparse_tensors=blocks,
        block_sparse_tensors_bwd=blocks_bwd,
        return_lse=True,
    )


out, lse = sparse_attention(q, k, v)
out.float().square().mean().backward()
```

## torch.compile

```python
# For packed sparse construction, also enable:
# torch._dynamo.config.capture_dynamic_output_shape_ops = True

compiled_attention = torch.compile(
    sparse_attention, backend="inductor", fullgraph=True, dynamic=True,
)
out, lse = compiled_attention(q, k, v)
(out.float().square().mean() + lse.mean()).backward()
```

## Separate compiler launches

A compiler that already owns the differentiated graph can call the two
fixed-length launchers independently. Both accept FP16 or BF16 Q/K/V with
head dimension 128. Set `layout="BNSD"` for [batch, heads, sequence, 128]
or use the default `"BSND"` for [batch, sequence, heads, 128]. FA4 handles
strides, alignment, sparse-list normalization and kernel selection.

```python
from flash_attn_npu_4.catlass_dsl import flash_attn_forward, flash_attn_backward

options = dict(layout="BSND", softmax_scale=128**-0.5, mask_mod=local_mask)
out, lse = flash_attn_forward(q, k, v, **options)

# The compiler supplies the saved values and the upstream gradients.
dout = torch.randn_like(out)
dq, dk, dv = flash_attn_backward(q, k, v, out, lse, dout, **options)
```

- O has Q's shape and dtype. LSE is contiguous FP32 in [batch, query heads,
  query sequence] order for both layouts, using the natural logarithm.
  Fully masked rows have zero output and negative-infinity LSE. Pass
  `return_lse=False` for an inference result of `(out, None)`.
- Backward accepts optional `dout` and `dlse` matching O and LSE. Omitted
  gradients contribute zero. For an LSE-only loss, pass `dlse=...` and omit
  `dout`. Gradients match the shapes, dtypes and layout of Q, K and V.
- Pass the same `score_mod`, `mask_mod`, `aux_tensors`, `aux_scalars` and
  `block_sparse_tensors` to both calls. A custom score also needs the explicit
  `score_mod_bwd` VJP on backward. Backward can additionally receive
  `block_sparse_tensors_bwd` from `transpose_block_sparsity`.
- Neither call creates an autograd context. The caller must preserve the
  forward inputs, captures, sparse lists, O and LSE unchanged through the
  matching backward call. Subsequent forward/backward pairs can rebind
  or update runtime captures. The launchers use the current stream on the
  input device and record storage use with the allocator. The caller orders
  data dependencies across streams with events or stream waits.

## Prequantized MXFP8 inference

`flash_attn_func` (fixed BSND) and `flash_attn_varlen_func` (variable-length /
mixed BSND/TND) accept an optional
`scales: TensorwiseScales | BlockScales | None = None` argument at the end
of their signatures, preserving existing positional arguments. This also
applies to the top-level FA4 APIs on Ascend 950.

The preceding `config: None = None` parameter is reserved for future tuning.
Only `None` is accepted; non-`None` values raise `NotImplementedError` before
backend dispatch.

With `scales=None` (the default), the DSL uses FP16/BF16 attention. With
`scales=BlockScales(q=..., k=..., v=...)`, it uses MXFP8 inference.
The top-level FA4 API accepts `TensorwiseScales` for the native AscendC path:
FP32 `[batch, num_kv_heads]` descales on the query device, with missing members
treated as 1. Tensorwise FP8 is inference-only. Adding Flex callbacks, sparse
metadata or nonempty auxiliary inputs raises `NotImplementedError`; the direct
DSL API also rejects `TensorwiseScales`. The current MXFP8 block mode
requires `BlockScales.q`, `.k` and `.v` (unlike upstream, omitting `.v` does not
select BF16 V). The E8M0 packing below is the Ascend layout, not the upstream
CUDA `interleave_sf` buffer layout.

All three scales are required and Q/K/V must already be
`torch.float8_e4m3fn`; this API does not quantize floating-point inputs. MXFP8
is supported on Ascend 950 with head dimension
128 and logical sparse blocks of 128x128. Q/K/V and scale tensors must not
require gradients.

Scales contain E8M0 bytes, exposed as `torch.uint8` or
`torch.float8_e8m0fnu`. Byte `e` represents `2**(e-127)`, so byte 127 is scale
1.0; byte 255 is invalid. Q/K group channels by 32; V groups sequence rows by
32. Two adjacent groups are stored in the final dimension of size 2.

| Input layout | Q scale | K scale | V scale |
| --- | --- | --- | --- |
| BSND | `[B,Sq,Hq,2,2]` | `[B,Sk,Hkv,2,2]` | `[B,ceil(Sk/64),Hkv,128,2]` |
| Packed TND | `[Tq,Hq,2,2]` | `[Tk,Hkv,2,2]` | `[capacity,Hkv,128,2]` |

The public fixed-length API uses BSND. The variable-length API permits Q and
KV to independently use BSND or TND. Packed cumulative token offsets retain
the existing int32 `[B+1]` contract, including the leading zero. Packed V-scale
groups restart at each sequence boundary, and their storage is concatenated
with each segment padded to 64 rows. The caller must provide capacity of at
least `sum(ceil(segment_kv_length/64))`; extra trailing capacity is allowed.

```python
# q_fp8/k_fp8/v_fp8 and their scale tensors are supplied by the caller.
from flash_attn_npu_4.catlass_dsl import BlockScales, flash_attn_func

out, lse = flash_attn_func(
    q_fp8, k_fp8, v_fp8,
    scales=BlockScales(q=q_scale, k=k_scale, v=v_scale),
    mask_mod=local_mask,
    return_lse=True,
)
assert out.dtype == torch.bfloat16
assert lse.dtype == torch.float32
```

MXFP8 supports score/mask callbacks, GQA/MQA, causal/window masks, softcap,
full/partial sparse blocks, and `torch.compile` for forward inference.
Scaled QK scores, online softmax statistics, PV accumulation and LSE use
FP32 in every pipeline. PV uses E4M3FN probabilities with dynamic E8M0
scales per 32 elements. Normalization uses the FP32 sum of probabilities
before quantization. Performance changes must preserve these precision
choices.

Output is BF16. Fully masked rows produce zero output and
`-inf` LSE. MXFP8 backward and the separate
`torch.nn.attention.flex_attention` frontend are not supported.

The direct `catlass_dsl` API returns an `(out, lse_or_none)` pair. The top-level
FA4 API follows the fixed-length and variable-length return conventions shown
above.

## Compilation cache

Compiled kernels are cached automatically within the current process.
Different sequence lengths reuse a cached kernel when the compilation
specialization remains the same; changes to alignment, layout, callbacks,
or execution strategy can require another compilation.

To reuse compiled kernels across processes with CATLASS 2.2 or 2.3, set these
variables before importing FA4:

```bash
export FLASH_ATTENTION_CATLASS_DSL_CACHE_ENABLED=1
export FLASH_ATTENTION_CATLASS_DSL_CACHE_DIR=/path/to/attention-cache
```

Persistent caching is disabled by default. The cache directory is optional
and defaults to `/tmp/$USER/flash_attention_catlass_dsl_cache` under the
platform temporary directory.

Each CATLASS version, launch ABI, and compiler toolchain has its own cache
namespace. The first launch after upgrading compiles into the new namespace.

To clear the cache:

```python
from flash_attn_npu_4.catlass_dsl.runtime import clear_compile_cache

clear_compile_cache()                 # Clear memory; retain disk artifacts.
clear_compile_cache(persistent=True)  # Also clear the active disk cache namespace.
```
