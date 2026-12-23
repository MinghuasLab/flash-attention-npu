# Copyright (c) 2026, Minghua Shen.

"""Check the public ATK layout contracts without importing the device libraries."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parent
FEATURES = runpy.run_path(str(ROOT / "feature_cases.py"))
SPECS = {
    v: SimpleNamespace(**runpy.run_path(str(ROOT / f"fa{v}" / "cases" / "specs.py")))
    for v in (2, 3, 4)
}


@pytest.mark.parametrize(
    "version,arch,expected",
    [
        (2, 910, {"fixed", "kvcache", "scheduler"}),
        (3, 910, {"fixed", "kvcache"}),
        (3, 950, {"fixed", "kvcache"}),
        (4, 910, {"fixed"}),
        (4, 950, {"fixed"}),
    ],
)
def test_generated_bnsd_interfaces(version, arch, expected):
    specs = SPECS[version]
    space = dict(seed=20261223, case_counts=dict.fromkeys(specs.APIS, 80))
    seen = set()
    for api in specs.APIS:
        cases = FEATURES["generate_features"](version, arch, api, space)
        assert len(cases) == 80
        if api == "fixed":
            assert any(s["backward"] and s["layout"] == "BSND" for s in cases)
            if arch == 950:
                assert any(s["dtype"] == "fp8" and s["layout"] == "BNSD" for s in cases)
        for s in cases:
            specs.validate(s, cores=24)
            if s["layout"] == "BNSD":
                seen.add(api)
                assert not (s["backward"] or s["paged"] or s["append"] or s.get("strided"))
                assert all(len(shape) == 4 for shape in specs.shapes(s))
        if api not in expected:
            with pytest.raises(ValueError, match=f"FA{version} {api} .*BNSD"):
                specs.validate(dict(cases[0], layout="BNSD"), cores=24)
    assert seen == expected


@pytest.mark.parametrize("version", [2, 3, 4])
def test_frozen_bnsd_and_direct_casegen(version):
    specs = SPECS[version]
    s = FEATURES["_sample"](version, 910, "fixed", 6, 42)
    s.update(layout="BNSD", backward=False, kv_heads=2)
    specs.validate(s, cores=24)
    for option in ("backward", "paged", "append", "strided", "qkvpacked", "flex", "block_scales"):
        invalid = dict(s, **{option: True})
        with pytest.raises(ValueError, match="BNSD"):
            specs.validate(invalid, cores=24)
        with pytest.raises(ValueError, match="BNSD"):
            specs.shapes(invalid)  # Direct atk case and runner input preparation.
    with pytest.raises(ValueError, match="nonempty storage"):
        specs.shapes(dict(s, capacity=0))
    if version == 2:
        with pytest.raises(ValueError, match="stride detection"):
            specs.shapes(dict(s, kv_heads=1))


@pytest.mark.parametrize("version,api", [(2, "scheduler"), (3, "kvcache")])
def test_bnsd_cache_left_window(version, api):
    specs = SPECS[version]
    s = FEATURES["_sample"](version, 910, api, 4, 42)
    s.update(layout="BNSD", metadata=version == 2, kv_heads=2, window=[1, -1])
    with pytest.raises(ValueError, match="left window"):
        specs.validate(s, cores=24)
    for left in (-1, 0, s["capacity"] - 1):
        specs.validate(dict(s, window=[left, -1]), cores=24)
    specs.validate(dict(s, api="kvcache", metadata=version == 3), cores=24)
    if version == 3:
        specs.validate(dict(s, arch=950), cores=24)


@pytest.mark.parametrize(
    "version,api",
    [
        (2, "qkvpacked"),
        (2, "kvpacked"),
        (2, "varlen_qkvpacked"),
        (2, "varlen_kvpacked"),
        (3, "fixed"),
    ],
)
def test_packed_requires_contiguous_inputs(version, api):
    specs = SPECS[version]
    s = FEATURES["_sample"](version, 910, api, 4, 42)
    if version == 3:
        s.update(
            qkvpacked=True,
            kv_heads=s["heads"],
            k_lengths=s["q_lengths"],
            capacity=s["sq"],
            sk=s["sq"],
            max_k=s["sq"],
        )
    specs.validate(s, cores=24)
    for option in (dict(strided=True), dict(page_layout="BNBD")):
        with pytest.raises(ValueError, match="Packed cases require contiguous inputs"):
            specs.validate(dict(s, **option), cores=24)
    # Keep the independent Q/K/V strided tests.
    plain = "varlen" if api.startswith("varlen") else "fixed"
    specs.validate(dict(s, api=plain, qkvpacked=False, strided=True), cores=24)
