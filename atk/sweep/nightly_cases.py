# Copyright (c) 2026, Minghua Shen.

"""Prepare random ATK inputs during the wheel build and verify them before use."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ATK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ATK / "report"))
from standard_accuracy import ACCURACY  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def prepare(flavor, bundle):
    # Match sweep/ci.sh: a fresh seed per flavor unless dispatch supplied --seed.
    seed = os.getenv("ATK_SEED") or str(int(time.time()) % 1000000000)
    audit = ATK / flavor / "cases"
    command = [
        sys.executable,
        "generate.py",
        "--cores",
        "20",
        "--replace-manifests",
        "--seed",
        seed,
    ]
    if os.getenv("ATK_COUNT"):
        command.extend(["--count", os.environ["ATK_COUNT"]])
    subprocess.run(command, cwd=audit, check=True)
    bundle.mkdir()
    for api in read(audit / "manifests/coverage.json")["interfaces"]:
        name = f"all_{api}.json"
        shutil.copyfile(audit / "result" / api / "json" / name, bundle / name)
    (bundle / "seed").write_text(seed + "\n")


def restore(flavor, bundle):
    # The consumer regenerated manifests with --freeze-only. Check every input
    # against those manifests, not against a second copy from the same bundle.
    audit = ATK / flavor / "cases"
    for api in read(audit / "manifests/coverage.json")["interfaces"]:
        cases = read(audit / "manifests" / f"{api}.json")
        path = bundle / f"all_{api}.json"
        rows = read(path)
        if not cases or len(rows) != len(cases):
            raise ValueError(f"Invalid ATK count: {flavor}/{api}")
        for index, (row, case) in enumerate(zip(rows, cases)):
            (spec,) = [x["range_values"] for x in row["inputs"] if x["name"] == "case_spec"]
            if (
                row["id"] != index
                or case["id"] != index
                or json.loads(spec) != case
                or row["default_seed"] != case["seed"]
                or row["standard"]["acc"] != ACCURACY
            ):
                raise ValueError(f"Mismatched ATK input: {flavor}/{api}/{index}")
        target = audit / "result" / api / "json"
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "restore"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("flavors", nargs="+", choices=("fa2", "fa3", "fa4"))
    args = parser.parse_args()
    for flavor in args.flavors:
        action = prepare if args.mode == "prepare" else restore
        action(flavor, args.directory / flavor)
