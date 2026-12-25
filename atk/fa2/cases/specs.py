# Copyright (c) 2026, Minghua Shen.

"""Sampling for the eight public fa2 entry points."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION_ROOT = ROOT.parent
ATK_ROOT = VERSION_ROOT.parent
RUNNER = VERSION_ROOT / "runner"
REFERENCE = VERSION_ROOT / "reference"
REPORT = ATK_ROOT / "report"
PACKAGE = "flash_attn_npu"
VERSION = "fa2"
GENERATOR = "flash_fa2_cases"
API_TYPE = "flash_fa2"
SPACE = json.loads((ROOT / "sampling.json").read_text())
APIS = {
    "qkvpacked": "flash_attn_qkvpacked_func",
    "kvpacked": "flash_attn_kvpacked_func",
    "fixed": "flash_attn_func",
    "varlen_qkvpacked": "flash_attn_varlen_qkvpacked_func",
    "varlen_kvpacked": "flash_attn_varlen_kvpacked_func",
    "varlen": "flash_attn_varlen_func",
    "kvcache": "flash_attn_with_kvcache",
    "scheduler": "get_scheduler_metadata",
}
# Keep the original API positions so a Nightly seed also reproduces locally.
API_SEED_INDEX = {api: index for index, api in enumerate(APIS)}
if os.environ.get("FLASH_ATTN_SKIP_PACKED") == "1":
    APIS = {api: name for api, name in APIS.items() if not api.endswith("packed")}
    SPACE["case_counts"] = {api: SPACE["case_counts"][api] for api in APIS}

QKV_PACKED = {"qkvpacked", "varlen_qkvpacked"}
VARLEN = {"varlen", "varlen_qkvpacked", "varlen_kvpacked"}
CACHE = {"kvcache", "scheduler"}


def pick(rng, name):
    pool = SPACE[name]
    fixed = pool.get("fixed") or []
    span = pool["max"] - pool["min"] + 1
    if fixed and rng.randrange(span + len(fixed)) < len(fixed):
        return rng.choice(fixed)
    if pool.get("boundary") and rng.random() < SPACE["boundary_probability"]:
        return rng.choice(pool["boundary"])
    return rng.randint(pool["min"], pool["max"])


def input_names(spec):
    return ("q", "k", "v")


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


def shapes(s):
    b, h, hk, d = (s[k] for k in ("batch", "heads", "kv_heads", "dim"))
    if s.get("paged") and s["api"] in CACHE:
        k = [b * s["pages_per_batch"], s["page_size"], hk, d]
        return [[b, s["sq"], h, d], k, k]
    if s["api"] in VARLEN or (s["api"] == "scheduler" and s["layout"] == "TND"):
        return [
            [sum(s["q_lengths"]), h, d],
            [sum(s["k_lengths"]), hk, d],
            [sum(s["k_lengths"]), hk, d],
        ]
    return [[b, s["sq"], h, d], [b, s["capacity"], hk, d], [b, s["capacity"], hk, d]]


def _family(api):
    if api in QKV_PACKED:
        return "qkv"
    if api in VARLEN:
        return "varlen"
    if api in CACHE:
        return "cache"
    return "fixed"


def validate(s, cores):
    assert s["dropout_p"] in (0.0, 0.1) and not s["backward"]
    assert s["softcap"] in (0.0, 30.0)
    if s["api"] in CACHE:
        assert s["dropout_p"] == 0.0
    if s["paged"]:
        assert s["api"] in CACHE and s["page_size"] in (128, 256, 512)
        assert max(s["k_lengths"]) <= s["capacity"]
    assert s["heads"] % s["kv_heads"] == 0
    # Reject unsupported draws here so valid frozen seeds keep their sampling sequence.
    assert 1 <= s["dim"] <= 256 and 1 <= s["batch"] <= 32
    if s["api"] in QKV_PACKED:
        assert s["heads"] == s["kv_heads"] and s["q_lengths"] == s["k_lengths"]
    assert max(s["q_lengths"]) <= 2048 and sum(s["q_lengths"]) > 0
    assert max(s["k_lengths"]) <= 16384
    assert max(math.prod(shape) for shape in shapes(s)) <= SPACE["tensor_elements_limit"]
    cost = sum(q * k * s["heads"] for q, k in zip(s["q_lengths"], s["k_lengths"]))
    assert cost <= SPACE["attention_elements_limit"]
    return cost


def _sample(api, case_id, attempt, cores):
    n, dtype_index = divmod(case_id, 2)
    seed = SPACE["seed"] + API_SEED_INDEX[api] * 100000 + case_id
    rng = random.Random(seed + attempt * 1000000007)
    batch = min(pick(rng, "batch"), 8)
    heads = min(pick(rng, "heads"), 32)
    dim = pick(rng, "head_dim")
    seq_q = min(pick(rng, "q_length"), 256)
    seq_k = seq_q if api in QKV_PACKED else min(pick(rng, "kv_length"), 256)
    if api in QKV_PACKED:
        kv_heads = heads
    else:
        kv_heads = rng.choice([i for i in range(1, heads + 1) if heads % i == 0])
    q_lengths = [seq_q] * batch
    k_lengths = [seq_q if api in QKV_PACKED else seq_k] * batch
    layout = "TND" if api in VARLEN else "BSND"
    paged = api in CACHE and n % 2 == 1
    page_size = (128, 256, 512)[(n // 2) % 3] if paged else 256
    pages = max(1, (max(k_lengths) + page_size - 1) // page_size) if paged else 1
    capacity = pages * page_size if paged else max(k_lengths)
    dropout = 0.0 if api in CACHE or (n // 2) % 2 == 0 else 0.1
    return dict(
        api=api,
        id=case_id,
        seed=seed,
        dtype=["fp16", "bf16"][dtype_index],
        mode="paged" if paged else _family(api),
        batch=batch,
        heads=heads,
        kv_heads=kv_heads,
        dim=dim,
        sq=seq_q,
        sk=max(k_lengths),
        q_lengths=q_lengths,
        k_lengths=k_lengths,
        max_q=seq_q,
        max_k=max(k_lengths),
        layout=layout,
        paged=paged,
        page_size=page_size,
        pages_per_batch=pages,
        capacity=capacity,
        shuffled=paged and (n // 4) % 2 == 1,
        causal=bool(n % 2),
        dropout_p=dropout,
        softmax_scale=None,
        softcap=30.0 if (n // 4) % 2 else 0.0,
        window=_window(rng, seq_q, max(k_lengths), n % 6),
        alibi="none",
        deterministic=False,
        return_aux=False,
        cache_kind="tensor",
        append=False,
        new_length=0,
        old_lengths=[],
        metadata=api == "scheduler",
        num_splits=0,
        distribution="normal",
        backward=False,
    )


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
    }
