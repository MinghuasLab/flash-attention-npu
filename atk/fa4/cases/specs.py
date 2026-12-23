# Copyright (c) 2026, Minghua Shen.

"""Sampling for the four public fa4 entry points."""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION_ROOT = ROOT.parent
ATK_ROOT = VERSION_ROOT.parent
sys.path.insert(0, str(ATK_ROOT))
from feature_cases import validate_layout  # noqa: E402

RUNNER = VERSION_ROOT / "runner"
REFERENCE = VERSION_ROOT / "reference"
REPORT = ATK_ROOT / "report"
PACKAGE = "flash_attn_npu_4"
VERSION = "fa4"
GENERATOR = "flash_fa4_cases"
API_TYPE = "flash_fa4"
SPACE = json.loads((ROOT / "sampling.json").read_text())
APIS = {
    "fixed": "flash_attn_func",
    "varlen": "flash_attn_varlen_func",
    "combine": "flash_attn_combine",
    "scheduler": "get_scheduler_metadata",
}


def pick(rng, name):
    pool = SPACE[name]
    fixed = pool.get("fixed") or []
    span = pool["max"] - pool["min"] + 1
    if fixed and rng.randrange(span + len(fixed)) < len(fixed):
        return rng.choice(fixed)
    if pool.get("boundary") and rng.random() < SPACE["boundary_probability"]:
        return rng.choice(pool["boundary"])
    return rng.randint(pool["min"], pool["max"])


def _window(rng, sq, sk, kind):
    if kind == 0:
        return [-1, -1]
    limit = 2 * max(sq, sk, 1)

    def side():
        values = [x for x in SPACE["window_boundaries"] if x <= limit]
        return rng.choice(values) if values and rng.random() < 0.7 else rng.randint(0, limit)

    if kind == 1:
        return [side(), 0]
    if kind == 2:
        return [-1, side()]
    if kind == 3:
        return [side(), -1]
    if kind == 4:
        return [0, 0]
    return [side(), side()]


def _ragged(rng, batch, cap):
    lengths = [rng.randint(0, cap) for _ in range(batch)]
    if batch > 1 and cap > 0 and len(set(lengths)) < 2:
        lengths[0] = 0
        lengths[-1] = cap
    return lengths


def input_names(spec):
    if spec["api"] == "combine":
        return ("out_partial", "lse_partial")
    return ("q", "k", "v")


def shapes(s):
    validate_layout(4, s)
    if s["api"] == "combine":
        if s["layout"] == "TND":
            length = sum(s["q_lengths"])
            return [
                [s["num_splits"], length, s["heads"], s["dim"]],
                [s["num_splits"], length, s["heads"]],
            ]
        return [
            [s["num_splits"], s["batch"], s["sq"], s["heads"], s["dim"]],
            [s["num_splits"], s["batch"], s["sq"], s["heads"]],
        ]
    b, h, hk, d = (s[k] for k in ("batch", "heads", "kv_heads", "dim"))
    packed = s["api"] in ("varlen", "scheduler")
    q = [sum(s["q_lengths"]), h, d] if packed and s.get("q_packed", True) else [b, s["sq"], h, d]
    if s["paged"]:
        k = [b * s["pages_per_batch"], s["page_size"], hk, d]
    elif packed and s.get("kv_packed", True):
        k = [sum(s["k_lengths"]), hk, d]
    else:
        k = [b, s["capacity"], hk, d]
    return [q, k, [*k[:-1], s.get("dim_v", d)]]


def _sample_combine(case_id, attempt):
    n, dtype_index = divmod(case_id, 2)
    seed = SPACE["seed"] + list(APIS).index("combine") * 100000 + case_id
    rng = random.Random(seed + attempt * 1000000007)
    batch, heads = min(pick(rng, "batch"), 8), min(pick(rng, "heads"), 32)
    dim, seq = pick(rng, "head_dim"), min(pick(rng, "q_length"), 256)
    return dict(
        api="combine",
        id=case_id,
        seed=seed,
        dtype=["fp16", "bf16"][dtype_index],
        mode="combine",
        batch=batch,
        heads=heads,
        kv_heads=heads,
        dim=dim,
        sq=seq,
        sk=seq,
        q_lengths=[seq] * batch,
        k_lengths=[seq] * batch,
        max_q=seq,
        max_k=seq,
        layout="TND" if n % 2 else "BSND",
        paged=False,
        page_size=128,
        pages_per_batch=1,
        capacity=seq,
        shuffled=False,
        causal=False,
        dropout_p=0.0,
        softmax_scale=None,
        softcap=0.0,
        window=[-1, -1],
        alibi="none",
        deterministic=False,
        return_aux=True,
        cache_kind="none",
        append=False,
        new_length=0,
        old_lengths=[],
        metadata=False,
        num_splits=2 + (n % 3),
        distribution="normal",
        backward=False,
    )


def _sample_attention(api, case_id, attempt):
    n, dtype_index = divmod(case_id, 2)
    seed = SPACE["seed"] + list(APIS).index(api) * 100000 + case_id
    rng = random.Random(seed + attempt * 1000000007)
    varlen = api in ("varlen", "scheduler")
    batch = min(pick(rng, "batch"), 8)
    if varlen:
        batch = max(batch, 2)
    heads = min(pick(rng, "heads"), 32)
    dim = pick(rng, "head_dim")
    cap_q = min(pick(rng, "q_length"), 256)
    cap_k = min(pick(rng, "kv_length"), 256)
    kv_heads = rng.choice([i for i in range(1, heads + 1) if heads % i == 0])
    if varlen:
        q_lengths = _ragged(rng, batch, cap_q)
        k_lengths = _ragged(rng, batch, cap_k)
        if sum(q_lengths) == 0:
            q_lengths[0] = cap_q
    else:
        q_lengths = [cap_q] * batch
        k_lengths = [cap_k] * batch
    seq_q, seq_k = max(q_lengths), max(k_lengths)
    return dict(
        api=api,
        id=case_id,
        seed=seed,
        dtype=["fp16", "bf16"][dtype_index],
        mode="varlen" if varlen else "fixed",
        batch=batch,
        heads=heads,
        kv_heads=kv_heads,
        dim=dim,
        sq=seq_q,
        sk=seq_k,
        q_lengths=q_lengths,
        k_lengths=k_lengths,
        max_q=seq_q,
        max_k=seq_k,
        layout="TND" if varlen else "BSND",
        paged=False,
        page_size=128,
        pages_per_batch=1,
        capacity=seq_k,
        shuffled=False,
        causal=bool(n % 2),
        dropout_p=0.0,
        softmax_scale=None,
        softcap=0.0,
        window=_window(rng, seq_q, seq_k, n % 6),
        alibi="none",
        deterministic=False,
        return_aux=True,
        cache_kind="none",
        append=False,
        new_length=0,
        old_lengths=[],
        metadata=api == "scheduler",
        num_splits=0,
        distribution="normal",
        backward=False,
    )


def validate(s, cores):
    input_shapes = shapes(s)
    assert s["dropout_p"] == 0
    if s["api"] == "combine":
        assert 1 <= s["num_splits"] <= 256 and not s["backward"]
        assert max(math.prod(shape) for shape in input_shapes) <= SPACE["tensor_elements_limit"]
        return sum(s["q_lengths"]) * s["heads"]
    if s["paged"]:
        assert s["api"] in ("varlen", "scheduler")
    if s["backward"]:
        assert (
            s["api"] != "combine"
            and not s["paged"]
            and not s.get("qv")
            and not s.get("learnable_sink")
        )
        assert all(min(s.get("seqused_" + side) or s[side + "_lengths"]) > 0 for side in ("q", "k"))
    assert s["heads"] % s["kv_heads"] == 0 and (1 <= s["dim"] <= 256 or s["dim"] == 512)
    assert sum(s["q_lengths"]) > 0 and max(s["k_lengths"]) <= 16384
    assert max(math.prod(shape) for shape in input_shapes) <= SPACE["tensor_elements_limit"]
    return sum(q * k * s["heads"] for q, k in zip(s["q_lengths"], s["k_lengths"]))


def _sample(api, case_id, attempt, cores):
    if api == "combine":
        return _sample_combine(case_id, attempt)
    return _sample_attention(api, case_id, attempt)


def generate(api, cores):
    cases, seen = [], set()
    for i in range(SPACE["case_counts"][api]):
        for attempt in range(100000):
            spec = _sample(api, i, attempt, cores)
            try:
                validate(spec, cores)
            except AssertionError:
                continue
            config = {k: v for k, v in spec.items() if k not in ("id", "seed")}
            key = json.dumps(config, sort_keys=True)
            if key not in seen:
                seen.add(key)
                spec["configuration_sha256"] = hashlib.sha256(key.encode()).hexdigest()
                cases.append(spec)
                break
        else:
            raise RuntimeError(f"Cannot construct a legal, distinct case: {api}/{i}")
    return cases


def coverage(cases):
    return {
        "dtype": dict(Counter(s["dtype"] for s in cases)),
        "mode": dict(Counter(s["mode"] for s in cases)),
        "layout": dict(Counter(s["layout"] for s in cases)),
    }
