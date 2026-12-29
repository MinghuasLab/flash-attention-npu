# Benchmark scenario packs

PR comments select scenario packs by neutral numeric name:

| Selector | Shape coverage |
| --- | --- |
| `case_1` | Broad layout, sequence, parallelism, ragged-length, and training matrix |
| `case_2` | TND head-sharing, head-dimension, batch, and sequence profiles |
| `case_3` | Gaussian TND lengths and fixed-length BSND sweep |
| `case_4` | Causal local-window TND decode/prefill with grouped-query heads |
| `case_5` | TND prefill and unequal-Q/K decode geometries |

Use one or more selectors, or `all`:

```text
run-npu-benchmark scenarios=case_4,case_5 scenario_max_cases=10
```

Optionally compare the PR head against its base commit or a trusted commit SHA:

```text
run-npu-benchmark scenarios=case_4 ref_commit=default
run-npu-benchmark scenarios=case_4 ref_commit=7cb6cfb7
```

Without `ref_commit`, only the normal benchmark run is performed. `default`
resolves to the PR base SHA when the run is admitted. Both `default` and
explicit SHAs must be reachable from the repository's default branch; a PR
targeting a branch outside the default branch's history cannot use the
comparison option.

Comparison runs use a fixed order: the PR benchmark completes first, then the
reference benchmark runs on the same runner. Cache flushing is applied as
configured, but cannot eliminate thermal or clock-frequency drift; treat small
speedup differences as indicative and repeat measurements before drawing
conclusions.

When one or more scenario packs are selected, the runner executes only those
scenario cases and skips the default BSND/TND benchmark suites.
`scenario_max_cases` caps scenario cases only. The runner reserves cases across
selected files before distributing remaining slots evenly when the cap allows.

## case_1

This pack spans:

- Causal TND with equal Q/K lengths: batch sizes 1–1024, sequence lengths
  128–262144, head-count pairs from MHA through grouped-query configurations,
  and head dimensions 128/256.
- Causal TND decode shapes with Q lengths 1–8 and KV lengths 128–262144.
- Non-masked BSND equal-length shapes and TND equal/unequal Q/K pairs, with
  batch sizes 1–96, head dimensions 64/128, and several head-count pairs.
- Forward/backward training grids in BSND and TND: head dimensions 72–256,
  sequence/token counts from 1024 into the hundreds of thousands, causal and
  non-causal cases, and multiple batch/head configurations.
- Tensor-parallel head-count and head-dimension partitions at batch 1 and
  sequence length 1024.
- Explicit ragged TND distributions, including long/short mixtures, plus
  single-batch BSND and multi-batch TND sweeps.

## case_2

All cases use TND. It contains:

- Equal-length and ragged batches for MHA, GQA, and MLA-style head layouts.
  Profiles cover sequence lengths 512–4096, batches of 4 and 32, causal and
  non-causal execution, and head dimensions 128/256.
- Cross-attention-like shapes with separate Q/K lengths, including batches
  up to 512 and ragged Q/K token distributions.
- Short operator-shaped profiles around sequence length 128/256, with
  head dimensions 128/192 and varied query/KV head counts.

## case_3

- TND: batch 320, 24 query heads, 4 KV heads, head dimension 128. Fifty
  deterministic seeds generate Gaussian ragged lengths with average 150,
  bounded from 32 to 512.
- BSND: the same batch/head/dimension profile with 50 fixed sequence lengths
  spanning 32–312.
- Both layouts include causal/non-causal forward and forward/backward runs.

## case_4

Six TND cases use 16 query heads, 1 KV head, head dimension 192, causal
attention, and local window `(511, 0)`. They cover decode (`Q=1, KV=49`) and
prefill (`Q=4096, KV=4096` or `8192`). Inputs use contiguous KV tensors; paged
cache tables and scheduler metadata are not exercised.

## case_5

Two causal TND shapes:

- Prefill: `Q=198`, `KV=198`, 32 query heads, 32 KV heads, `Dq=192`, `Dv=128`.
- Decode: `Q=1`, `KV=1025`, 32 query heads, 1 KV head, `Dq=Dv=256`.
  The latter is a supported head-dimension stand-in; cache metadata is not
  exercised.

## DSL format

Scenario inputs use line-oriented `.cases` files:

```text
group <id> layout=<layout> max_cases=<positive-count>
defaults dtype=bf16 mode=[fwd,fwd_bwd]
axis B 1 2 4
axis heads(nheads,kv_heads) 32/16 8/1
case <id> B=1 S=512 causal=true
```

`group` starts a group; `defaults` sets shared fields; `axis` expands a
Cartesian grid; and `case` adds an explicit case. Group `max_cases` is a
positive per-group limit. Runner `--max-cases` is the overall cap.

Composite axes use `axis name(field1,field2)` with slash-separated tuples.
Values support booleans, null, integers, floats, strings, and bracketed lists.
Consecutive repeated list items can use `valuexcount`, for example
`lengths_q=[276x4,67]`. Tensors are generated at runtime.

For patterned lengths, `long` sets each long sequence and explicit `other`
sets every remaining sequence, taking precedence over the residual of `T`.
Without `other`, the residual token count is distributed across remaining
sequences. `max_over_avg` controls the long-sequence/average-length ratio for
`light`, `medium`, and `long_tail`; `null` selects the pattern's built-in
ratio.

BSND scenarios require equal Q/K sequence lengths; use TND for unequal-length
decode geometries.

BSND reference results use a direct BSND CANN baseline and carry the
`baseline_protocol=cann_fusion_attention_direct_bsnd_v2` result tag. Do not
combine their speedups with historical BNSD-baseline measurements.

Forward rows also report FIA (`npu_fused_infer_attention_score`) kernel and
NPU-event timings, plus FA/FIA speedups. FIA follows the BSND/TND and causal
calling conventions from `benchmarkV4.py`; it is forward-only. FWD+BWD and
custom-window scenario rows mark FIA as unsupported rather than reporting
non-comparable timings.

If a selected pack has no successful cases and no hard errors, the runner
fails the scenario benchmark; CI does not report a green scenario run without
measurements. The CI layout filter applies to scenario packs too, so select a
layout supported by the requested cases.
