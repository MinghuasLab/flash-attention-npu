#!/usr/bin/env python3
# Copyright (c) 2026, Minghua Shen.

"""Freeze manifests, emit ATK YAMLs and generate official ATK case JSONs."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from specs import (
    REPORT,
    API_TYPE,
    APIS,
    GENERATOR,
    PACKAGE,
    ROOT,
    SPACE,
    VERSION,
    generate,
    coverage,
    validate,
)


sys.path.insert(0, str(REPORT))
from standard_accuracy import ACCURACY  # noqa: E402


def design(api):
    def tensor(name):
        return dict(
            name=name,
            type="tensor",
            required=True,
            dtypes={
                "values": ["fp16", "bf16", "fp32"]
                if api == "combine"
                else ["fp16", "bf16", "fp8e4m3"]
            },
            ranges={"valid": {"values": [[-1.0, 1.0]]}, "invalid": {"values": []}},
            shapes={
                "dim_numbers": {"values": [1]},
                "dim_values": {"values": [1]},
                "max_length": SPACE["tensor_elements_limit"],
            },
        )

    return dict(
        api="pytorch",
        api_type=API_TYPE,
        version=VERSION,
        name=f"{PACKAGE}.{APIS[api]}",
        generate=GENERATOR,
        dtype_numbers=400,
        extra_numbers=0,
        backward=False,
        standard={"acc": ACCURACY, "perf": "not_key"},
        inputs=[
            tensor(n)
            for n in (("out_partial", "lse_partial") if api == "combine" else ("q", "k", "v"))
        ]
        + [
            dict(
                name="case_spec",
                type="attr",
                required=True,
                dtypes={"values": ["string"]},
                ranges={"valid": {"values": ["manifest"]}, "invalid": {"values": []}},
            )
        ],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cores", type=int, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--replace-manifests", action="store_true")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="master seed override (default: sampling.json frozen seed)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="total case count override, split across APIs proportionally",
    )
    parser.add_argument(
        "--features",
        type=int,
        choices=(910, 950),
        help="sample extended features for this architecture",
    )
    args = parser.parse_args()
    if args.seed is not None:
        SPACE["seed"] = args.seed
    if args.count is not None:
        # fp16/bf16 must split evenly per API, so keep every bucket and the total even.
        total = sum(SPACE["case_counts"].values())
        wanted = args.count - (args.count % 2)
        counts = {
            api: max(2, 2 * round(SPACE["case_counts"][api] * wanted / total / 2)) for api in APIS
        }
        drift = wanted - sum(counts.values())
        biggest = max(counts, key=counts.get)
        counts[biggest] += drift
        SPACE["case_counts"] = counts
    all_coverage = dict(
        seed=SPACE["seed"],
        cores=args.cores,
        total_cases=sum(SPACE["case_counts"].values()),
        interfaces={},
    )
    (ROOT / "manifests").mkdir(parents=True, exist_ok=True)
    (ROOT / "configs").mkdir(parents=True, exist_ok=True)
    for api in APIS:
        count = SPACE["case_counts"][api]
        p = ROOT / "manifests" / f"{api}.json"
        if p.exists() and not args.replace_manifests:
            cases = json.loads(p.read_text())
            if any(s.get("arch") != args.features for s in cases):
                parser.error(
                    "Frozen cases use a different profile. Use --replace-manifests to regenerate."
                )
        else:
            if args.features:
                sys.path.insert(0, str(ROOT.parents[1]))
                from feature_cases import generate_features

                cases = generate_features(4, args.features, api, SPACE)
            else:
                cases = generate(api, args.cores)
            p.write_text(json.dumps(cases, indent=2))
        assert len(cases) == count
        assert len({x["configuration_sha256"] for x in cases}) == count
        for s in cases:
            validate(s, args.cores)
        cov = coverage(cases)
        if not args.features:
            assert cov["dtype"] == {"fp16": count // 2, "bf16": count // 2}
        all_coverage["interfaces"][api] = cov
        config = ROOT / "configs" / f"{api}.yaml"
        config.write_text(yaml.safe_dump(design(api), sort_keys=False))
        if not args.freeze_only:
            command = [
                str(Path(sys.executable).parent / "atk"),
                "case",
                "-f",
                str(config),
                "-p",
                str(ROOT / "casegen.py"),
            ]
            with (ROOT / "manifests" / f"{api}_generation.log").open("w") as log:
                subprocess.run(command, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
            generated = ROOT / "result" / api / "json" / f"all_{api}.json"
            contents = json.loads(generated.read_text())
            assert len(contents) == count, (generated, len(contents))
            # ATK sorts/deduplicates cases and reassigns IDs. Preserve its output
            # and restore the frozen IDs so CLI reproduction never changes case.
            original = generated.with_suffix(".atk-original.json")
            original.write_text(json.dumps(contents, indent=2))
            for case in contents:
                spec = json.loads(
                    next(x["range_values"] for x in case["inputs"] if x["name"] == "case_spec")
                )
                case["id"] = spec["id"]
            contents.sort(key=lambda x: x["id"])
            assert [x["id"] for x in contents] == list(range(count))
            generated.write_text(json.dumps(contents, indent=2))
        print(api, len(cases), cov["mode"], flush=True)
    (ROOT / "manifests" / "coverage.json").write_text(json.dumps(all_coverage, indent=2))
    print(f"{all_coverage['total_cases']} distinct legal cases frozen; all constraints verified.")


if __name__ == "__main__":
    main()
