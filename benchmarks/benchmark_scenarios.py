#!/usr/bin/env python3
"""Scenario-driven FlashAttention-NPU benchmark.

Reads compact case definitions from .cases files under benchmarks/scenarios/,
expands axis grids, builds inputs on the fly, and reuses the timing/reporting
utilities from benchmark_utils.py. Only case definitions are stored on disk;
tensors are generated at runtime.
"""

from __future__ import annotations

import argparse
import inspect
import itertools
import math
import os
import random
import re
import shlex
import subprocess
import sys
import uuid
from pathlib import Path

import torch

from benchmark_attn_npu import (
    BSND_BASELINE_PROTOCOL,
    MAX_ATTENTION_MASK_BYTES,
    MODULES,
    load_backend,
    _call_supported,
    _mark_case_exception,
    _make_attention_mask,
    make_fia_call,
    record_fia_kernel_result,
    finalize_fia_result,
)
from benchmark_utils import (
    step_forward,
    step_fwd_bwd,
    profile_pair,
    measure_event_pair,
    approx_attention_flops,
    metrics,
    write_results,
    query_l2_cache_info,
    L2CacheEvictor,
    wrap_with_l2_flush,
    DEFAULT_FA_PATTERN,
    DEFAULT_BASE_PATTERN,
    DEFAULT_FIA_PATTERN,
)

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
MAX_CASE_INPUT_BYTES = 512 * 1024 * 1024


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--scenario",
        action="append",
        required=True,
        help="Path to a scenario .cases file (repeatable)",
    )
    p.add_argument("--group", action="append", default=None, help="Only run these group ids")
    p.add_argument("--case-id", action="append", default=None, help="Only run these case ids")
    p.add_argument("--layout", choices=["all", "bsnd", "tnd"], default="all")
    p.add_argument(
        "--max-cases", type=int, default=None, help="Global cap applied after DSL expansion"
    )
    p.add_argument("--fa-version", choices=["all", *MODULES], default="all")
    p.add_argument("--mode", choices=["all", "fwd", "fwd_bwd"], default="all")
    p.add_argument("--causal", choices=["both", "true", "false"], default="both")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--event-repeat", type=int, default=5)
    p.add_argument("--no-profiler", action="store_true", help="Skip profiler kernel timing")
    p.add_argument("--l2-flush", choices=["true", "false"], default="true")
    p.add_argument("--l2-flush-multiplier", type=float, default=2.0)
    p.add_argument("--l2-cache-mb", type=float, default=None)
    p.add_argument("--fa-kernel-pattern", default=DEFAULT_FA_PATTERN)
    p.add_argument("--base-kernel-pattern", default=DEFAULT_BASE_PATTERN)
    p.add_argument("--fia-kernel-pattern", default=DEFAULT_FIA_PATTERN)
    p.add_argument("--profile-root", default="/tmp/fa_npu_scenario_profiles")
    p.add_argument("--commit-id", default=os.getenv("CI_BENCHMARK_COMMIT_SHA", ""))
    p.add_argument("--out", default="/tmp/fa_npu_scenarios.csv")
    p.add_argument("--json", default="/tmp/fa_npu_scenarios.json")
    return p.parse_args()


def _resolve_commit_id(commit_id):
    if commit_id:
        return commit_id
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _sample_indexes(total, max_cases):
    if max_cases is not None and (type(max_cases) is not int or max_cases < 1):
        raise ValueError("max_cases must be a positive integer")
    if max_cases is None or total <= max_cases:
        return range(total)
    if max_cases == 1:
        return [0]
    return [round(i * (total - 1) / (max_cases - 1)) for i in range(max_cases)]


def _sample_cases(cases, max_cases):
    if max_cases is None or len(cases) <= max_cases:
        return cases
    by_source = {}
    for index, case in enumerate(cases):
        by_source.setdefault(case.get("source", ""), []).append(index)

    quotas = {source: 0 for source in by_source}
    remaining = max_cases
    if remaining < len(by_source):
        for source_index in _sample_indexes(len(by_source), remaining):
            source = list(by_source)[source_index]
            quotas[source] = 1
        remaining = 0
    else:
        for source in by_source:
            quotas[source] = 1
        remaining -= len(by_source)

    while remaining:
        progressed = False
        for source, indexes in by_source.items():
            if quotas[source] < len(indexes):
                quotas[source] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break

    selected = set()
    for source, indexes in by_source.items():
        quota = quotas[source]
        if quota:
            selected.update(indexes[i] for i in _sample_indexes(len(indexes), quota))
    return [case for index, case in enumerate(cases) if index in selected]


def _unravel(index, axes):
    values = {}
    for key, options in axes.items():
        values[key] = options[index % len(options)]
        index //= len(options)
    return values


def _parse_dsl_atom(value):
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in ("none", "null"):
        return None
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if re.fullmatch(r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", value):
        return float(value)
    return value


def _parse_dsl_value(value):
    if value.startswith("[") and value.endswith("]"):
        items = []
        for item in value[1:-1].split(","):
            item = item.strip()
            if not item:
                continue
            match = re.fullmatch(r"(.+)x([1-9]\d*)", item)
            if match:
                items.extend([_parse_dsl_atom(match.group(1))] * int(match.group(2)))
            else:
                items.append(_parse_dsl_atom(item))
        return items
    return _parse_dsl_atom(value)


def _parse_dsl_assignments(tokens):
    values = {}
    for token in tokens:
        if "=" not in token:
            raise ValueError(f"expected key=value, got {token!r}")
        key, raw_value = token.split("=", 1)
        if not key or key in values:
            raise ValueError(f"invalid or duplicate key {key!r}")
        values[key] = _parse_dsl_value(raw_value)
    return values


def _load_case_dsl(path):
    """Parse group/defaults/axis/case directives into the scenario model."""
    path = Path(path)
    if path.suffix != ".cases":
        raise ValueError(f"scenario input must be a .cases DSL file: {path}")

    groups = []
    current = None
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            tokens = shlex.split(line, comments=True)
            if not tokens:
                continue
            directive, *args = tokens
            if directive == "group":
                if not args:
                    raise ValueError("group requires an id")
                options = _parse_dsl_assignments(args[1:])
                unknown = set(options) - {"layout", "max_cases"}
                if unknown:
                    raise ValueError(f"unknown group options: {', '.join(sorted(unknown))}")
                if "max_cases" in options and (
                    type(options["max_cases"]) is not int or options["max_cases"] < 1
                ):
                    raise ValueError("group max_cases must be a positive integer")
                current = {
                    "id": args[0],
                    "defaults": {},
                    "axes": {},
                    **options,
                }
                groups.append(current)
            elif current is None:
                raise ValueError(f"{directive!r} must follow a group directive")
            elif directive == "defaults":
                current["defaults"].update(_parse_dsl_assignments(args))
            elif directive == "axis":
                if len(args) < 2:
                    raise ValueError("axis requires a name and at least one value")
                match = re.fullmatch(r"([A-Za-z_]\w*)(?:\(([^)]*)\))?", args[0])
                if not match:
                    raise ValueError(f"invalid axis declaration {args[0]!r}")
                name, component_text = match.groups()
                if name in current["axes"]:
                    raise ValueError(f"duplicate axis {name!r}")
                components = (
                    [item.strip() for item in component_text.split(",")] if component_text else None
                )
                axis_values = []
                for raw_value in args[1:]:
                    if components:
                        parts = raw_value.split("/")
                        if len(parts) != len(components):
                            raise ValueError(
                                f"axis {name!r} expects {len(components)} slash-separated values"
                            )
                        axis_values.append(
                            {key: _parse_dsl_atom(value) for key, value in zip(components, parts)}
                        )
                    else:
                        axis_values.append(_parse_dsl_atom(raw_value))
                current["axes"][name] = axis_values
            elif directive == "case":
                if not args:
                    raise ValueError("case requires an id")
                case = {"id": args[0]}
                case.update(_parse_dsl_assignments(args[1:]))
                current.setdefault("cases", []).append(case)
            else:
                raise ValueError(f"unknown directive {directive!r}")
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return {"groups": groups}


def load_cases(paths, groups_filter=None, ids_filter=None, layout_filter=None):
    cases = []
    for path in paths:
        doc = _load_case_dsl(path)
        source = str(path)
        for group in doc.get("groups", []):
            gid = group["id"]
            if groups_filter and gid not in groups_filter:
                continue
            base = dict(group.get("defaults", {}))
            base["source"] = source
            base["scenario_group"] = gid
            if "cases" in group:
                for case in group["cases"]:
                    merged = {**base, **case}
                    merged.setdefault("layout", group.get("layout", "tnd"))
                    cases.append(merged)
                continue
            axes = group.get("axes", {})
            if group.get("layout"):
                axes = {**axes, "layout": [group["layout"]]}
            total = math.prod(len(v) for v in axes.values())
            for offset, flat_index in enumerate(_sample_indexes(total, group.get("max_cases"))):
                merged = {**base, **_unravel(flat_index, axes)}
                merged["id"] = f"{gid}_{offset:04d}"
                cases.append(merged)
    if ids_filter:
        wanted = set(ids_filter)
        cases = [c for c in cases if c["id"] in wanted]
    for case in cases:
        case.setdefault("id", "case")
        case.setdefault("layout", "tnd")
        _normalize_case(case)
        case.setdefault("dim_q", case.get("dim", 128))
        case.setdefault("dim_v", case["dim_q"])
        case["causal_values"] = _as_list(case.get("causal", True))
        case["mode_values"] = _as_list(case.get("mode", ["fwd"]))
    if layout_filter not in (None, "all"):
        cases = [case for case in cases if case["layout"] == layout_filter]
    return cases


def _normalize_case(case):
    """Flatten composite axis values so data builders only see scalar fields."""
    for key in ("nheads_kv_heads", "S_pair"):
        value = case.pop(key, None)
        if isinstance(value, dict):
            for k, v in value.items():
                case.setdefault(k, v)
    if "avg_len" in case:
        case.setdefault("T", int(case["B"]) * int(case["avg_len"]))


def _as_list(value):
    return value if isinstance(value, list) else [value]


def _lengths_from_case(case):
    """Return (lengths_q, lengths_k) for a case."""
    if "lengths_q" in case:
        return list(case["lengths_q"]), list(case.get("lengths_k", case["lengths_q"]))
    B = int(case.get("B", 1))
    if "S" in case:
        return [int(case["S"])] * B, [int(case["S"])] * B
    if "S_q" in case or "S_kv" in case:
        sq, skv = int(case.get("S_q", case.get("S", 1))), int(case.get("S_kv", case.get("S_q", 1)))
        return [sq] * B, [skv] * B
    if case.get("pattern") == "gauss":
        avg = float(case.get("avg", 150))
        lo, hi = int(case.get("min", 32)), int(case.get("max", 512))
        rng = random.Random(int(case.get("seed", 42)))
        lengths = [max(lo, min(hi, int(rng.gauss(avg, avg * 0.25)))) for _ in range(B)]
        return lengths, lengths
    if "T" in case:
        T = int(case["T"])
        pattern = case.get("pattern", "uniform")
        if pattern == "uniform":
            avg = T // B
            lengths = [avg] * B
            lengths[0] += T - sum(lengths)
            return lengths, lengths
        if pattern.startswith("uniform"):
            avg = T // B
            lengths = [avg] * B
            lengths[0] += T - sum(lengths)
            return lengths, lengths
        if pattern in ("1_long_7_short", "2_long_6_mid", "2_long_14_short", "4_long_28_short"):
            long_count = int(pattern.split("_")[0])
            if long_count > B:
                raise ValueError(f"{pattern} requires at least {long_count} batch entries")
            long_len = int(case.get("long", T // B * 2))
            if "other" in case and case["other"] is not None:
                other_len = int(case["other"])
                return [long_len] * long_count + [other_len] * (B - long_count), None
            rest = T - long_count * long_len
            return [long_len] * long_count + _split(rest, B - long_count), None
        if pattern in ("light", "medium", "long_tail"):
            avg = T / B
            long_count = max(1, B // 8)
            default_ratio = {"light": 1.5, "medium": 4.0, "long_tail": 8.0}[pattern]
            ratio = case.get("max_over_avg")
            ratio = default_ratio if ratio is None else float(ratio)
            if ratio <= 0 or not math.isfinite(ratio):
                raise ValueError(f"max_over_avg must be finite and positive, got {ratio}")
            long_len = min(int(avg * ratio), T // (long_count + 1))
            rest = T - long_count * long_len
            return [long_len] * long_count + _split(max(rest, 0), B - long_count), None
    raise ValueError(f"cannot build lengths from case {case['id']}")


def _split(total, n):
    if n <= 0:
        return []
    base = total // n
    return [base + (1 if i < total - base * n else 0) for i in range(n)]


def _make_data(case, device, dtype, seed):
    lengths_q, lengths_k = _lengths_from_case(case)
    if lengths_k is None:
        lengths_k = lengths_q
    _check_bsnd_lengths(case, lengths_q, lengths_k)
    tq, tk = sum(lengths_q), sum(lengths_k)
    nheads, kv_heads = int(case["nheads"]), int(case["kv_heads"])
    dim_q, dim_v = int(case["dim_q"]), int(case["dim_v"])
    use_dense = case["layout"] == "bsnd"
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def randn(shape):
        return torch.randn(*shape, generator=gen, dtype=dtype).to(device).requires_grad_()

    q = randn((tq, nheads, dim_q))
    k = randn((tk, kv_heads, dim_q))
    v = randn((tk, kv_heads, dim_v))
    cu_q = torch.tensor([0, *itertools.accumulate(lengths_q)], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, *itertools.accumulate(lengths_k)], dtype=torch.int32, device=device)
    max_sq, max_sk = max(lengths_q), max(lengths_k)
    scale = float(case.get("scale", 1.0 / math.sqrt(dim_q)))
    if use_dense:
        q = q.view(len(lengths_q), max_sq, nheads, dim_q).detach().requires_grad_(True)
        k = k.view(len(lengths_k), max_sk, kv_heads, dim_q).detach().requires_grad_(True)
        v = v.view(len(lengths_k), max_sk, kv_heads, dim_v).detach().requires_grad_(True)
    data = {
        "layout": "bsnd" if use_dense else "tnd",
        "source_layout": case["layout"],
        "heads": nheads,
        "kv_heads": kv_heads,
        "dim": dim_q,
        "dim_v": dim_v,
        "fa_qkv": (q, k, v),
        "base_qkv": (
            q.detach().clone().requires_grad_(True),
            k.detach().clone().requires_grad_(True),
            v.detach().clone().requires_grad_(True),
        ),
        "lengths": lengths_k,
        "lengths_q": lengths_q,
        "lengths_k": lengths_k,
        "cumul": tuple(itertools.accumulate(lengths_k)),
        "cumul_q": tuple(itertools.accumulate(lengths_q)),
        "cu_q": cu_q,
        "cu_k": cu_k,
        "max_seq": max_sk,
        "max_seq_q": max_sq,
        "max_seq_k": max_sk,
        "scale": scale,
        "atten_mask": None,
        "window_size": tuple(case.get("window_size", (-1, -1))),
        "softcap": float(case.get("softcap", 0.0)),
        "num_splits": int(case["num_splits"]) if "num_splits" in case else None,
        "seqused_q": None,
        "seqused_k": None,
        "bsnd_test_style": use_dense,
        "tnd_test_style": False,
        "batch": len(lengths_q),
    }
    return data


def _fa_forward(backend, data, causal):
    extra = {}
    for key in ("window_size", "softcap", "num_splits", "seqused_q", "seqused_k"):
        value = data.get(key)
        if value is None:
            continue
        sig = inspect.signature(backend.varlen if data["layout"] == "tnd" else backend.dense)
        params = sig.parameters
        if key not in params and not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            if value not in ((-1, -1), 0.0, 0, 1, None):
                raise NotImplementedError(f"{backend.version}: unsupported parameter {key}={value}")
            continue
        extra[key] = value
    if data["layout"] == "bsnd":
        return _call_supported(
            backend.dense,
            *data["fa_qkv"],
            causal=causal,
            dropout_p=0.0,
            softmax_scale=data["scale"],
            **extra,
        )
    return _call_supported(
        backend.varlen,
        *data["fa_qkv"],
        cu_seqlens_q=data["cu_q"],
        cu_seqlens_k=data["cu_k"],
        max_seqlen_q=data["max_seq_q"],
        max_seqlen_k=data["max_seq_k"],
        causal=causal,
        dropout_p=0.0,
        softmax_scale=data["scale"],
        **extra,
    )


def _baseline_forward(data, causal):
    from benchmark_attn_npu import baseline_forward as base_fn

    window_size = tuple(data.get("window_size", (-1, -1)))
    if (causal or window_size != (-1, -1)) and data.get("atten_mask") is None:
        q = data["base_qkv"][0]
        data["atten_mask"] = _make_attention_mask(
            q, data["max_seq_q"], data["max_seq_k"], window_size, causal
        )
    return base_fn(data, causal)


def _scenario_exit_code(counts):
    if counts["error"]:
        return 1
    if counts["ok"]:
        return 0
    return 3


def _check_case_memory(case, mode, causal=False):
    lengths_q, lengths_k = _lengths_from_case(case)
    if lengths_k is None:
        lengths_k = lengths_q
    _check_bsnd_lengths(case, lengths_q, lengths_k)
    dtype_size = torch.tensor([], dtype=DTYPES[case.get("dtype", "bf16")]).element_size()
    nheads, kv_heads = int(case["nheads"]), int(case["kv_heads"])
    dim_q, dim_v = int(case["dim_q"]), int(case["dim_v"])
    q_tokens, kv_tokens = sum(lengths_q), sum(lengths_k)
    input_elements = (q_tokens * nheads * dim_q + kv_tokens * kv_heads * (dim_q + dim_v)) * 2
    if mode == "fwd_bwd":
        input_elements += q_tokens * nheads * dim_v
    input_bytes = input_elements * dtype_size
    if input_bytes > MAX_CASE_INPUT_BYTES:
        raise NotImplementedError(
            f"case inputs require {input_bytes / (1024 * 1024):.1f} MiB; "
            f"limit is {MAX_CASE_INPUT_BYTES // (1024 * 1024)} MiB"
        )
    window_size = tuple(case.get("window_size", (-1, -1)))
    if causal or window_size != (-1, -1):
        mask_bytes = max(lengths_q) * max(lengths_k)
        if mask_bytes > MAX_ATTENTION_MASK_BYTES:
            raise NotImplementedError(
                f"attention mask requires {mask_bytes / (1024 * 1024):.1f} MiB; "
                f"limit is {MAX_ATTENTION_MASK_BYTES // (1024 * 1024)} MiB"
            )


def _check_bsnd_lengths(case, lengths_q, lengths_k):
    if case.get("layout") != "bsnd":
        return
    if len(lengths_q) != len(lengths_k) or len(set(lengths_q)) != 1 or len(set(lengths_k)) != 1:
        raise NotImplementedError("BSND scenarios require uniform Q/K lengths and matching batches")
    if lengths_q[0] != lengths_k[0]:
        raise NotImplementedError("BSND scenarios require equal Q/K sequence lengths")


def _make_output_grad(data):
    q = data["fa_qkv"][0]
    shape = (*q.shape[:-1], int(data["dim_v"]))
    return torch.randn(shape, device=q.device, dtype=q.dtype)


def _check_case_supported(case, version):
    """Preflight constraints the FA kernel cannot satisfy.

    Keeps genuine out-of-capability cases (e.g. MLA-style D576) out of the
    ``error`` bucket: they are ``unsupported`` by design, not failures.
    """
    dq, dv = int(case["dim_q"]), int(case.get("dim_v", case["dim_q"]))
    if not (1 <= dq <= 256 or (dq == 512 and dv == 512)):
        raise NotImplementedError(
            f"{version} head dim unsupported: q/k={dq}, v={dv} "
            f"(only [1,256] or exact D512 Dq=Dk=Dv=512)"
        )


def _check_case_parity(case):
    window_size = tuple(case.get("window_size", (-1, -1)))
    if len(window_size) != 2:
        raise ValueError("window_size must contain (left, right)")
    softcap = float(case.get("softcap", 0.0))
    if softcap != 0.0:
        raise NotImplementedError(f"CANN baseline cannot match scenario softcap={softcap}")


def _case_has_runnable_combination(case, versions, modes, causals):
    case_modes = [mode for mode in modes if mode in case["mode_values"]]
    case_causals = [causal for causal in causals if causal in case["causal_values"]]
    if not case_modes or not case_causals:
        return False

    for version in versions:
        try:
            _check_case_supported(case, version)
            _check_case_parity(case)
        except NotImplementedError:
            continue
        except (KeyError, TypeError, ValueError):
            return True
        for mode in case_modes:
            for causal in case_causals:
                try:
                    _check_case_memory(case, mode, causal)
                except NotImplementedError:
                    continue
                except (KeyError, TypeError, ValueError):
                    return True
                return True
    return False


def _filter_runnable_cases(cases, versions, modes, causals):
    return [
        case for case in cases if _case_has_runnable_combination(case, versions, modes, causals)
    ]


def main():
    args = parse_args()
    args.commit_id = _resolve_commit_id(args.commit_id)
    torch.npu.set_device(args.device)
    device_name = torch.npu.get_device_name(args.device)
    versions = list(MODULES) if args.fa_version == "all" else [args.fa_version]
    if "Ascend950" in device_name:
        versions = [v for v in versions if v != "fa2"]

    if args.l2_flush == "false":
        l2_info = {
            "device_name": device_name,
            "l2_cache_bytes": None,
            "l2_cache_mib": None,
            "l2_cache_source": "disabled",
        }
        evictor = None
        flush_bytes = 0
    else:
        l2_info = query_l2_cache_info(args.device, args.l2_cache_mb)
        flush_bytes = int(l2_info["l2_cache_bytes"] * args.l2_flush_multiplier)
        evictor = L2CacheEvictor(args.device, flush_bytes)
    cache_meta = {
        **l2_info,
        "l2_flush_enabled": evictor is not None,
        "l2_flush_multiplier": args.l2_flush_multiplier,
        "l2_flush_bytes": flush_bytes,
    }

    cases = load_cases(args.scenario, args.group, args.case_id, args.layout)
    if not cases:
        print(
            f"[scenarios] error: no cases matched layout={args.layout} and the selected filters",
            file=sys.stderr,
        )
        return 1
    if args.max_cases is not None and args.max_cases < 1:
        raise SystemExit("--max-cases must be a positive integer")
    if args.max_cases is not None and args.max_cases > 0 and len(cases) > args.max_cases:
        modes = ["fwd", "fwd_bwd"] if args.mode == "all" else [args.mode]
        causals = [False, True] if args.causal == "both" else [args.causal == "true"]
        runnable_cases = _filter_runnable_cases(cases, versions, modes, causals)
        cases = _sample_cases(runnable_cases or cases, args.max_cases)
    run_root = Path(args.profile_root) / f"run_{uuid.uuid4().hex[:12]}"
    rows = []
    for case in cases:
        dtype = DTYPES[case.get("dtype", "bf16")]
        for version in versions:
            try:
                backend = load_backend(version)
                backend_error = None
            except Exception as exc:
                backend, backend_error = None, f"{type(exc).__name__}: {exc}"
            for causal in [False, True] if args.causal == "both" else [args.causal == "true"]:
                for mode in ["fwd", "fwd_bwd"] if args.mode == "all" else [args.mode]:
                    if mode not in case["mode_values"] or causal not in case["causal_values"]:
                        continue
                    _lq, _lk = _lengths_from_case(case)
                    _lk = _lq if _lk is None else _lk
                    row = {
                        "commit_id": args.commit_id,
                        "suite": "scenario",
                        "scenario": Path(case["source"]).stem,
                        "group": case["scenario_group"],
                        "case_id": case["id"],
                        "q_len": sum(_lq),
                        "kv_len": sum(_lk),
                        "fa_version": version,
                        "layout": case["layout"],
                        "baseline_layout": case["layout"],
                        "mode": mode,
                        "causal": causal,
                        "nheads": case["nheads"],
                        "kv_heads": case["kv_heads"],
                        "headdim": case["dim_q"],
                        "dim_v": case.get("dim_v", case["dim_q"]),
                        "dtype": case.get("dtype", "bf16"),
                        "device_name": device_name,
                        "status": "ok",
                        "error": "",
                        "fia_status": "pending" if mode == "fwd" else "unsupported",
                        "fia_error": ""
                        if mode == "fwd"
                        else "FIA inference API supports forward timing only",
                        "source": case.get("source", ""),
                    }
                    if case["layout"] == "bsnd":
                        row["baseline_protocol"] = BSND_BASELINE_PROTOCOL
                    row.update(cache_meta)
                    try:
                        if backend_error:
                            raise RuntimeError(backend_error)
                        _check_case_supported(case, version)
                        _check_case_parity(case)
                        _check_case_memory(case, mode, causal)
                        data = _build_data(case, f"npu:{args.device}", dtype, args.seed)
                        grad = _make_output_grad(data) if mode == "fwd_bwd" else None

                        def fa_fn():
                            return _fa_forward(backend, data, causal)

                        def base_fn():
                            return _baseline_forward(data, causal)

                        fia_fn, fia_state = make_fia_call(data, causal, mode)

                        flush = evictor.flush if evictor is not None else None
                        if mode == "fwd":
                            fa_step = wrap_with_l2_flush(lambda: step_forward(fa_fn), evictor)
                            base_step = wrap_with_l2_flush(lambda: step_forward(base_fn), evictor)
                            fia_step = (
                                wrap_with_l2_flush(lambda: step_forward(fia_fn), evictor)
                                if fia_fn is not None
                                else None
                            )
                        else:
                            fia_step = None

                            def fa_step():
                                return step_fwd_bwd(
                                    fa_fn, data["fa_qkv"], grad, before_fwd=flush, before_bwd=flush
                                )

                            def base_step():
                                return step_fwd_bwd(
                                    base_fn,
                                    data["base_qkv"],
                                    grad,
                                    before_fwd=flush,
                                    before_bwd=flush,
                                )

                        slug = f"{case['id']}_{version}_{mode}_c{int(causal)}"
                        prof_root = run_root / slug
                        if not args.no_profiler:
                            prof = profile_pair(
                                fa_step,
                                base_step,
                                warmup=args.warmup,
                                repeat=args.repeat,
                                prof_root=prof_root,
                                fa_pattern=args.fa_kernel_pattern,
                                base_pattern=args.base_kernel_pattern,
                                fia_step=fia_step,
                                fia_pattern=args.fia_kernel_pattern,
                            )
                            if fia_step is not None:
                                record_fia_kernel_result(row, prof, fia_state)
                            for label in ("fa", "baseline"):
                                for field in ("mean_ms", "kernels", "kernels_per_iter"):
                                    row[f"{label}_{field}"] = prof[label][field]
                            # Kernel-time speedup, same convention as the original suite:
                            # baseline / fa  (>1 means FA is faster).
                            fa_kms = prof["fa"]["mean_ms"]
                            row["speedup_fa_over_baseline"] = (
                                prof["baseline"]["mean_ms"] / fa_kms if fa_kms > 0 else None
                            )
                            row["kernel_csv_last"] = prof["kernel_csv_last"]
                        event = measure_event_pair(
                            fa_fn,
                            base_fn,
                            mode=mode,
                            fa_inputs=data["fa_qkv"],
                            baseline_inputs=data["base_qkv"],
                            fa_grad=grad,
                            baseline_grad=grad,
                            evictor=evictor,
                            warmup=args.warmup,
                            repeat=args.event_repeat,
                            fia_fn=(fia_fn if fia_state["status"] == "pending" else None),
                        )
                        row.update(event)
                        finalize_fia_result(row, fia_state)
                        try:
                            flops = approx_attention_flops(
                                len(data["lengths_q"]),
                                data["lengths_q"],
                                data["lengths_k"],
                                case["nheads"],
                                case["dim_q"],
                                causal,
                                mode,
                                dim_v=case["dim_v"],
                            )
                        except ValueError:
                            flops = None
                        row["flops"] = flops
                        for label in ("fa", "baseline"):
                            key = f"{label}_event_mean_ms"
                            if key in row and flops is not None:
                                row[f"{label}_tflops"] = metrics(flops, row[key])
                    except NotImplementedError as exc:
                        row["status"] = "unsupported"
                        row["error"] = f"{type(exc).__name__}: {exc}"[:500]
                    except Exception as exc:
                        _mark_case_exception(row, exc)
                    rows.append(row)
    write_results(rows, args.out, args.json, {"args": vars(args)})
    statuses = ("ok", "unsupported", "skipped_oom", "error")
    counts = {status: sum(r["status"] == status for r in rows) for status in statuses}
    print(f"[scenarios] cases={len(rows)} status={counts}")
    for r in rows:
        if r["status"] != "ok":
            print(
                f"[scenarios] {r['status']}: {r['case_id']} ver={r['fa_version']} "
                f"layout={r['layout']} qkv_len={r.get('q_len')}/{r.get('kv_len')} "
                f"err={r['error']}"
            )
    if not counts["ok"] and not counts["error"]:
        print(
            "[scenarios] error: no successful cases; selected cases were unsupported, "
            "skipped for memory, or filtered out"
        )
    return _scenario_exit_code(counts)


_build_data = _make_data

if __name__ == "__main__":
    sys.exit(main())
