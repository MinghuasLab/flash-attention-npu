# Copyright (c) 2026, Minghua Shen.

"""Reproducible, cost-bounded sampling of the user-approved parameter space."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION_ROOT = ROOT.parent
ATK_ROOT = VERSION_ROOT.parent
RUNNER = VERSION_ROOT / "runner"
REFERENCE = VERSION_ROOT / "reference"
REPORT = ATK_ROOT / "report"
PACKAGE = "flash_attn_npu_3"
VERSION = "fa3"
GENERATOR = "flash_fa3_cases"
API_TYPE = "flash_fa3"
ACCURACY = "flash_fa3_dual"
SPACE = json.loads((ROOT / "sampling.json").read_text())
APIS = {
    "fixed": "flash_attn_func",
    "varlen": "flash_attn_varlen_func",
    "kvcache": "flash_attn_with_kvcache",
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
        return rng.choice(values) if rng.random() < 0.7 else rng.randint(0, limit)

    if kind == 1:
        return [side(), 0]
    if kind == 2:
        return [-1, side()]
    if kind == 3:
        return [side(), -1]
    if kind == 4:
        return [0, 0]
    return [side(), side()]


def _mode(api, n):
    if api == "fixed":
        return "bnsd" if n % 8 == 7 else "bsnd"
    if api == "varlen":
        return "dense"
    return ["dense", "paged", "append", "metadata"][(n // 4) % 4]


def input_names(spec):
    if spec["api"] == "combine":
        return ("out_partial", "lse_partial")
    return ("q", "k", "v")


def shapes(s):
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
    if s["api"] == "scheduler":
        s = dict(s, api="kvcache")
    b, h, hk, d = (s[k] for k in ("batch", "heads", "kv_heads", "dim"))
    if s["api"] == "varlen":
        q = [sum(s["q_lengths"]), h, d]
        if s["paged"]:
            k = [b * s["pages_per_batch"], s["page_size"], hk, d]
        else:
            k = [sum(s["k_lengths"]), hk, d]
    else:
        q = [b, s["sq"], h, d]
        k = (
            [b * s["pages_per_batch"], s["page_size"], hk, d]
            if s["paged"]
            else [b, s["capacity"], hk, d]
        )
    return [q, k, k]


def _sample_combine(case_id, attempt):
    n, dtype_index = divmod(case_id, 2)
    seed = SPACE["seed"] + list(APIS).index("combine") * 100000 + case_id
    rng = random.Random(seed + attempt * 1000000007)
    batch, heads, dim = pick(rng, "batch"), pick(rng, "heads"), pick(rng, "head_dim")
    seq = min(pick(rng, "q_length"), 512)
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
        distribution=SPACE["distributions"][(n // 2) % 5],
        backward=False,
    )


def has_empty_sequence(s):
    """Backward requires positive allocated and effective lengths for every batch item."""
    return any(
        0 in (s.get(key) or ()) for key in ("q_lengths", "k_lengths", "seqused_q", "seqused_k")
    )


def validate(s, cores):
    if s["api"] == "combine":
        assert 2 <= s["num_splits"] <= 4 and s["dropout_p"] == 0 and not s["backward"]
        assert s["layout"] in ("BSND", "TND")
        assert max(math.prod(shape) for shape in shapes(s)) <= SPACE["tensor_elements_limit"]
        return s["batch"] * s["sq"] * s["heads"]
    if s["api"] == "scheduler":
        return validate(dict(s, api="kvcache"), cores)
    for key, allocated in (("seqused_q", "q_lengths"), ("seqused_k", "k_lengths")):
        used = s.get(key)
        if used is not None:
            assert s["api"] == "varlen" and len(used) == s["batch"]
            assert all(0 <= u <= a for u, a in zip(used, s[allocated]))
    assert s["dropout_p"] == 0 and s["alibi"] == "none"
    assert not (s["api"] == "varlen" and s["paged"])
    assert s["heads"] % s["kv_heads"] == 0
    assert (1 <= s["dim"] <= 256 or s["dim"] == 512) and 1 <= s["batch"] <= 32
    assert max(s["q_lengths"]) <= 2048 and sum(s["q_lengths"]) > 0
    assert min(s["k_lengths"]) >= 0 and max(s["k_lengths"]) <= 16384
    cost = sum(q * k * s["heads"] for q, k in zip(s["q_lengths"], s["k_lengths"]))
    assert cost <= SPACE["attention_elements_limit"]
    assert max(math.prod(shape) for shape in shapes(s)) <= SPACE["tensor_elements_limit"]
    if s["dropout_p"]:
        assert (
            s["batch"] * s["heads"] * s["max_q"] * s["max_k"] <= SPACE["attention_elements_limit"]
        )
    if s["append"]:
        assert s["layout"] in ("BSND", "TND") and s["dim"] % 16 == 0
        assert s["window"] == [-1, -1] and not s["metadata"]
        assert all(k + s["new_length"] <= s["capacity"] for k in s["old_lengths"])
    if s["num_splits"] > 1:
        assert s["paged"] and s["api"] == "kvcache" and s["layout"] == "TND"
        assert 2 <= s["num_splits"] <= cores
    if s["backward"]:
        assert s["api"] in ("fixed", "varlen") and not s["paged"] and s["layout"] != "BNSD"
        assert not has_empty_sequence(s), "backward requires nonempty Q and KV sequences"
        assert not (
            s["deterministic"]
            and (s.get("seqused_q") is not None or s.get("seqused_k") is not None)
        )
    return cost


def _sample(api, case_id, attempt, cores, *, require_metadata=False):
    if api == "combine":
        return _sample_combine(case_id, attempt)
    if api == "scheduler":
        sampled = _sample("kvcache", case_id, attempt, cores, require_metadata=True)
        sampled["api"] = "scheduler"
        sampled["id"] = case_id
        sampled["seed"] = SPACE["seed"] + list(APIS).index("scheduler") * 100000 + case_id
        return sampled
    n, dtype_index = divmod(case_id, 2)
    seed = SPACE["seed"] + list(APIS).index(api) * 100000 + case_id
    rng = random.Random(seed + attempt * 1000000007)
    mode = _mode(api, n)
    # Append and precomputed metadata are mutually exclusive. Choose the mode
    # before sampling lengths, windows and splits, which all depend on it.
    if require_metadata and mode == "append":
        mode = "metadata"
    paged = mode == "paged" or (api == "kvcache" and mode in ("append", "metadata") and n % 2 == 1)
    layout = (
        "BNSD"
        if (api == "fixed" and mode == "bnsd") or (api == "kvcache" and mode == "dense" and n % 2)
        else "BSND"
    )
    if api == "kvcache":
        paged = n % 2 == 1
        layout = "TND" if (n // 2) % 2 else "BSND"
    if api == "varlen":
        layout = "TND"
    b, h, d = pick(rng, "batch"), pick(rng, "heads"), pick(rng, "head_dim")
    hk = rng.choice([i for i in range(1, h + 1) if h % i == 0])
    sq, sk = pick(rng, "q_length"), pick(rng, "kv_length")
    append = api == "kvcache" and mode == "append"
    metadata = require_metadata or (api == "kvcache" and mode == "metadata")
    split = api == "kvcache" and paged and not append and n % 4 == 1
    # 910 split-KV is implemented only for paged cache with varlen-Q/TND.
    if split:
        layout = "TND"
    if split:
        sq, sk = rng.choice(SPACE["decode_q"]), rng.choice(SPACE["split_kv"])
        if sq * (h // hk) > 128:
            hk = h
    if append:
        d = rng.choice(SPACE["append_dims"])
    window = [-1, -1] if append or split else _window(rng, sq, sk, n % 6)
    # Keep equality and both rectangular directions, not just independent lengths.
    if n % 7 == 0 and not split:
        sk = sq
    varied = api == "varlen" and n % 3 != 0
    qlens = [rng.randint(0, sq) for _ in range(b)] if varied else [sq] * b
    klens = [rng.randint(0, sk) for _ in range(b)] if varied else [sk] * b
    if not sum(qlens):
        qlens[rng.randrange(b)] = sq
    if varied and b > 1:
        qlens[n % b] = 0 if n % 4 == 0 else sq
        klens[(n + 1) % b] = 0 if n % 4 == 1 else sk
        if not sum(qlens):
            qlens[(n + 1) % b] = sq
    page_size = SPACE["page_sizes"][n % len(SPACE["page_sizes"])]
    capacity = sk
    if api == "kvcache":
        capacity = min(16384, max(1, sk) + rng.choice(SPACE["cache_extra_tokens"]))
    pages = max(1, (capacity + page_size - 1) // page_size) + (
        rng.choice(SPACE["cache_extra_pages"]) if paged else 0
    )
    if paged:
        # No allocation or effective cache length above the approved 16K bound.
        pages = min(pages, 16384 // page_size)
        capacity = pages * page_size
    cache_kind = ["none", "int", "tensor"][(n // 5) % 3] if api == "kvcache" else "tensor"
    old = []
    new_length = 0
    if append:
        cache_kind = "int" if n % 3 == 0 else "tensor"
        new_length = rng.randint(1, min(sq, capacity))
        old = [rng.randint(0, capacity - new_length) for _ in range(b)]
        if cache_kind == "int":
            old = [old[0]] * b
        klens = [x + new_length for x in old]
    elif api == "kvcache":
        if cache_kind == "none":
            klens = [capacity] * b
        elif cache_kind == "int":
            klens = [rng.randint(0, capacity)] * b
        else:
            klens = [rng.randint(0, capacity) for _ in range(b)]
            if n % 8 == 0:
                klens[0] = 0
    if api == "fixed":
        capacity = sk
    scale = None if (n // 4) % 3 == 0 else rng.uniform(*SPACE["scale_multiplier"]) / math.sqrt(d)
    softcap = 0.0 if (n // 3) % 3 == 0 else rng.uniform(*SPACE["softcap_positive"])
    maxq, maxk = max(qlens), max(klens)
    if api == "varlen":
        maxq = min(2048, maxq + rng.choice(SPACE["max_length_padding"]))
        maxk = min(16384, maxk + rng.choice(SPACE["max_length_padding"]))
    elif api == "fixed":
        maxq, maxk = sq, sk
    num_splits = (rng.randint(2, cores) if split else n % 2) if api == "kvcache" else 0
    used_q = [rng.randint(0, x) for x in qlens] if api == "varlen" and n % 4 in (1, 3) else None
    used_k = [rng.randint(0, x) for x in klens] if api == "varlen" and n % 4 in (2, 3) else None
    spec = dict(
        seqused_q=used_q,
        seqused_k=used_k,
        pack_gqa=False if n % 2 else None,
        api=api,
        id=case_id,
        seed=seed,
        dtype=["fp16", "bf16"][dtype_index],
        mode=mode,
        batch=b,
        heads=h,
        kv_heads=hk,
        dim=d,
        sq=sq,
        sk=sk,
        q_lengths=qlens,
        k_lengths=klens,
        max_q=maxq,
        max_k=maxk,
        layout=layout,
        paged=paged,
        page_size=page_size,
        pages_per_batch=pages,
        capacity=capacity,
        shuffled=bool((n // 3) % 2),
        causal=bool((n // 6) % 2),
        dropout_p=0.0,
        softmax_scale=scale,
        softcap=softcap,
        window=window,
        alibi="none",
        deterministic=bool((n // 2) % 2) and used_q is None and used_k is None,
        return_aux=bool((n // 7) % 2),
        cache_kind=cache_kind,
        append=append,
        new_length=new_length,
        old_lengths=old,
        metadata=metadata,
        num_splits=num_splits,
        distribution=SPACE["distributions"][(n // 2) % 5],
    )
    spec["backward"] = (
        api in ("fixed", "varlen")
        and not paged
        and layout != "BNSD"
        and not has_empty_sequence(spec)
    )
    return spec


def generate(api, cores):
    cases, seen = [], set()
    for i in range(SPACE["case_counts"][api]):
        for attempt in range(100000):
            s = _sample(api, i, attempt, cores)
            try:
                validate(s, cores)
            except AssertionError:
                continue
            config = {k: v for k, v in s.items() if k not in ("id", "seed")}
            key = json.dumps(config, sort_keys=True)
            if key not in seen:
                seen.add(key)
                s["configuration_sha256"] = hashlib.sha256(key.encode()).hexdigest()
                cases.append(s)
                break
        else:
            raise RuntimeError(f"Cannot construct a legal, distinct case: {api}/{i}")
    return cases


def coverage(cases):
    attrs = [
        "dtype",
        "mode",
        "layout",
        "paged",
        "backward",
        "causal",
        "deterministic",
        "return_aux",
        "distribution",
        "alibi",
        "cache_kind",
        "append",
        "metadata",
    ]
    result = {k: dict(Counter(str(s[k]) for s in cases)) for k in attrs}
    for k in (
        "batch",
        "heads",
        "kv_heads",
        "dim",
        "sq",
        "sk",
        "max_q",
        "max_k",
        "page_size",
        "num_splits",
    ):
        result[k] = sorted(set(s[k] for s in cases))
    result["max_attention_elements"] = max(validate(s, max(2, s["num_splits"])) for s in cases)
    result["empty_q_batches"] = sum(0 in s["q_lengths"] for s in cases)
    result["empty_kv_batches"] = sum(0 in s["k_lengths"] for s in cases)
    result["aligned_dims"] = sum(s["dim"] % 8 == 0 for s in cases)
    result["nonaligned_dims"] = sum(s["dim"] % 8 != 0 for s in cases)
    result["gqa"] = sum(1 < s["kv_heads"] < s["heads"] for s in cases)
    result["mqa"] = sum(s["kv_heads"] == 1 < s["heads"] for s in cases)
    result["mha"] = sum(s["kv_heads"] == s["heads"] for s in cases)
    result["unique_configurations"] = len({s["configuration_sha256"] for s in cases})
    return result
