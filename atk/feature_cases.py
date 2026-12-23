# Copyright (c) 2026, Minghua Shen.

"""Optional, seeded feature sampling. Keep the default CI sampling and frozen IDs stable."""

import hashlib
import json
import random


def _sample(version, arch, api, case_id, seed):
    rng = random.Random(seed)
    n, parity = divmod(case_id, 2)
    b = rng.choice((2, 3))
    h = rng.choice((2, 4, 8))
    hk = rng.choice((1, 2, h))
    dim = rng.choice((32, 64, 96, 128))
    sq = rng.randint(5, 65)
    sk = rng.randint(16, 260)
    packed = api.startswith("varlen") or (version == 4 and api == "scheduler")
    cache = api == "kvcache" or (version == 2 and api == "scheduler")
    qlens = [rng.randint(1, sq) for _ in range(b)] if packed else [sq] * b
    klens = [rng.randint(8, sk) for _ in range(b)] if packed or cache else [sk] * b
    if "qkvpacked" in api:
        klens, hk = qlens.copy(), h
    s = dict(
        api=api,
        id=case_id,
        seed=seed,
        arch=arch,
        dtype=("fp16", "bf16")[parity],
        mode=api,
        batch=b,
        heads=h,
        kv_heads=hk,
        dim=dim,
        layout="TND" if packed else "BSND",
        paged=False,
        page_size=128,
        shuffled=True,
        causal=rng.choice((True, False)),
        dropout_p=0.0,
        softmax_scale=rng.choice((None, 0.01, 0.125, 0.25)),
        softcap=rng.choice((0.0, 1.0, 30.0)),
        window=rng.choice(([-1, -1], [15, 0], [-1, 8], [32, -1])),
        alibi="none",
        deterministic=False,
        return_aux=True,
        cache_kind="tensor",
        append=False,
        new_length=0,
        old_lengths=[],
        metadata=api == "scheduler",
        num_splits=1,
        distribution="normal",
        backward=False,
        seqused_q=None,
        seqused_k=None,
    )
    if api == "combine":
        s.update(
            num_splits=rng.randint(2, 4),
            layout="BSND" if n % 2 else "TND",
            partial_dtype=("fp32", "bf16", "fp16")[n % 3] if version == 4 else "fp32",
            empty_split_row=bool(n % 3),
            preallocate=bool(n % 2),
            return_lse=version == 3 or n % 4 != 0,
        )
        if n % 3 == 2:
            s["dtype"] = "fp32"
        if version == 4:
            if n % 2:
                s["virtual_batch_idx"] = rng.sample(range(b), b)
            else:
                s.update(cu_seqlens=[sq * i for i in range(b + 1)], seqused=qlens)
    elif cache:
        s.update(paged=bool(n % 2), metadata=api == "scheduler" or (version == 3 and n % 4 == 2))
        if version == 3:
            s["layout"] = "TND" if n % 3 else "BSND"
        if arch == 910 and api == "kvcache" and n % 6 in (0, 1) and not s["metadata"]:
            s.update(append=True, old_lengths=klens, new_length=3, window=[-1, -1])
            klens = [k + 3 for k in klens]
        elif version == 2:
            s["alibi"] = ("none", "head", "batch")[n % 3]
        if s["paged"] and not s["append"] and (version == 2 or s["layout"] == "TND"):
            s["num_splits"] = 2
    elif version == 2:
        s.update(
            dropout_p=(0.0, 0.01, 0.1, 0.2, 0.3, 0.5, 0.75, 0.9, 0.99)[n % 9],
            alibi=("none", "head", "batch")[n % 3],
            backward=n % 3 != 2,
            deterministic=bool(n % 2),
            return_aux=n % 4 != 2,
        )
        if api == "varlen" and n % 5 == 4:
            s.update(paged=True, dropout_p=0.0, backward=False)
    elif arch == 950 and n % 5 == 0:
        s.update(
            dtype="fp8",
            dim=128,
            block_scales=version == 4 and n % 10 == 5 and api != "scheduler",
            window=[-1, -1],
            softcap=0.0,
        )
    elif arch == 950 and version == 4 and n % 5 == 1 and api != "scheduler":
        s.update(
            dim=128,
            flex=True,
            sparse=bool(n % 2),
            window=[-1, -1],
            causal=False,
            softcap=0.0,
            backward=True,
        )
    elif arch == 910 and n % 8 in (0, 1) and api != "scheduler":
        decode = n % 8 == 1
        s.update(
            dim=64 if decode else 192,
            dim_v=512 if decode else 128,
            qv=decode,
            kv_heads=1 if decode else h,
            softcap=0.0,
            window=[-1, -1],
            softmax_scale=None,
            backward=not decode,
            causal=not decode,
        )
        if decode:
            qlens = [1] * b
    elif version == 3 and api == "varlen" and n % 4 == 2 and arch == 910:
        s.update(custom_mask="packed" if n % 8 == 2 else "dense", window=[-1, -1], causal=False)
    elif arch == 910 and version == 4 and n % 5 == 2:
        s.update(learnable_sink=True, softcap=0.0, window=[-1, -1], causal=False)
    elif version == 4 and packed and n % 5 == 3:
        s.update(paged=True, num_splits=2)
    elif packed and n % 4 == 0:
        s.update(seqused_q=[max(1, k - 1) for k in qlens], seqused_k=[k - 1 for k in klens])
    elif api != "scheduler":
        s.update(backward=True, deterministic=bool(n % 2))
        if api == "fixed" and n % 3 == 0:
            s["layout"] = "BNSD"
    if arch == 950 and version == 3 and cache and n % 6 == 5:
        s.update(dtype="fp8", dim=128, softcap=0.0, window=[-1, -1])
    if arch == 910 and version == 3 and cache and n % 6 == 3 and not s["metadata"]:
        s.update(layout="TND", custom_mask="packed", window=[-1, -1], causal=False)
    if version == 4 and s["paged"] and n % 2:
        s["page_layout"] = "BNBD"
    if (
        not cache
        and not s["paged"]
        and api in ("fixed", "varlen")
        and n % 7 == 5
        and s["dtype"] != "fp8"
    ):
        s["strided"] = True
    if arch == 950:
        if s.get("flex"):
            s["dlse"] = bool(parity)
        if (s.get("flex") or s.get("block_scales")) and api == "varlen":
            if n % 3 == 1:
                s["q_packed"] = False
                qlens = [sq] * b
            if n % 3 == 2:
                s["kv_packed"] = False
                klens = [sk] * b
        if version == 3 and s["metadata"]:
            s["num_splits"] = 1
        if version == 3 and api == "kvcache" and n % 6 == 3 and not s["metadata"]:
            s.update(layout="TND", custom_mask="packed", window=[-1, -1], causal=False)
        if (
            s["dtype"] != "fp8"
            and api in ("fixed", "varlen")
            and n % 7 == 3
            and not s.get("flex")
            and not s["paged"]
        ):
            s.update(dim=128, dim_v=64, deterministic=False)
    pages = (max(klens) + 127) // 128
    s.update(
        q_lengths=qlens,
        k_lengths=klens,
        sq=max(qlens),
        sk=max(klens),
        max_q=max(qlens),
        max_k=max(klens),
        pages_per_batch=pages,
        capacity=pages * 128 if s["paged"] else max(klens),
    )
    return s


def generate_features(version, arch, api, space):
    if version == 2 and arch != 910:
        raise ValueError("FA2 has no Ascend 950 package")
    base = space["seed"] + version * 1000000 + list(space["case_counts"]).index(api) * 100000
    cases = []
    for i in range(space["case_counts"][api]):
        s = _sample(version, arch, api, i, base + i)
        key = json.dumps({k: v for k, v in s.items() if k not in ("id", "seed")}, sort_keys=True)
        s["configuration_sha256"] = hashlib.sha256(key.encode()).hexdigest()
        cases.append(s)
    return cases
