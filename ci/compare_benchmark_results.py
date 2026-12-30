#!/usr/bin/env python3
"""Compare matched successful benchmark cases across two commits."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

KEY_FIELDS = (
    "suite",
    "scenario",
    "group",
    "case_id",
    "layout",
    "fa_version",
    "mode",
    "causal",
    "batch",
    "seqlen",
    "q_len",
    "kv_len",
    "nheads",
    "kv_heads",
    "headdim",
    "dim_v",
    "dtype",
)
OUTPUT_FIELDS = (
    "arch",
    *KEY_FIELDS,
    "ref_fa_kernel_ms",
    "pr_fa_kernel_ms",
    "kernel_speedup",
    "change_pct",
)


def _read_successful_rows(path: Path) -> dict[tuple[str, ...], dict[str, str]]:
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row.get("status", "ok") != "ok":
                continue
            key = tuple((row.get(field) or "").strip() for field in KEY_FIELDS)
            if key in rows:
                print(
                    f"[compare][WARN] {path}: duplicate successful benchmark key {key!r}; "
                    "keeping the first row",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            rows[key] = row
    return rows


def compare(current_path: Path, reference_path: Path, arch: str) -> list[dict[str, str]]:
    current = _read_successful_rows(current_path)
    reference = _read_successful_rows(reference_path)
    compared = []

    for key in current.keys() & reference.keys():
        try:
            pr_ms = float(current[key].get("fa_mean_ms", ""))
            ref_ms = float(reference[key].get("fa_mean_ms", ""))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(pr_ms) or not math.isfinite(ref_ms) or pr_ms <= 0 or ref_ms <= 0:
            continue

        speedup = ref_ms / pr_ms
        row = dict(zip(KEY_FIELDS, key))
        row.update(
            arch=arch,
            ref_fa_kernel_ms=f"{ref_ms:.6f}",
            pr_fa_kernel_ms=f"{pr_ms:.6f}",
            kernel_speedup=f"{speedup:.6f}",
            change_pct=f"{(1.0 / speedup - 1.0) * 100.0:.2f}",
        )
        compared.append(row)

    compared.sort(
        key=lambda row: (
            float(row["kernel_speedup"]),
            tuple(row[field] for field in KEY_FIELDS),
        )
    )
    print(
        f"[compare] matched={len(compared)} "
        f"pr_only={len(current.keys() - reference.keys())} "
        f"ref_only={len(reference.keys() - current.keys())}",
        flush=True,
    )
    return compared


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    rows = compare(args.current, args.reference, args.arch)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[compare] wrote {len(rows)} rows to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
