#!/usr/bin/env python3
# Copyright (c) 2026, Minghua Shen.

"""Unified progress for automatic ATK runs, including runs already in flight."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

from specs import ROOT, APIS


class Progress:
    def __init__(self, root):
        self.root = Path(root)
        plan = json.loads((self.root / "auto_plan.json").read_text())
        self.devices = plan["devices"]
        self.expected = {}
        for index, device in enumerate(self.devices):
            child = self.root / f"device_{device}"
            selection = child / "selection.json"
            if selection.exists():
                specs = json.loads(selection.read_text())
            else:
                specs = []
                for api in APIS:
                    if plan["api"] in ("all", api):
                        specs.extend(
                            s
                            for s in json.loads((ROOT / "manifests" / f"{api}.json").read_text())
                            if s["id"] % len(self.devices) == index
                        )
            self.expected[device] = [f"{s['api']}_{s['id']:04d}" for s in specs]
        self.cache = {}
        self.announced = set()
        self.started = time.monotonic()

    def update(self):
        total = Counter()
        cards = []
        for device in self.devices:
            counts = Counter()
            pending = []
            for key in self.expected[device]:
                path = self.root / f"device_{device}" / "results" / f"{key}.json"
                try:
                    stamp = path.stat().st_mtime_ns
                    cached = self.cache.get(path)
                    if cached is None or cached[0] != stamp:
                        result = json.loads(path.read_text())
                        self.cache[path] = (stamp, result)
                    else:
                        result = cached[1]
                except (FileNotFoundError, json.JSONDecodeError):
                    pending.append(key)
                    continue
                status = result["status"]
                if status not in ("passed", "failed", "error"):
                    pending.append(key)
                    continue
                counts[status] += 1
                marker = (device, key, status)
                if status != "passed" and marker not in self.announced:
                    failed = [
                        name
                        for name, metric in result.get("metrics", {}).items()
                        if not metric.get("passed")
                    ]
                    stage = (result.get("error") or {}).get("stage", "comparison")
                    print(
                        f"[NPU {device}] {key} {status}; stage={stage}; outputs={failed}; details={path}",
                        flush=True,
                    )
                    self.announced.add(marker)
            done = sum(counts.values())
            total.update(counts)
            phase = pending[0].rsplit("_", 1)[0] if pending else "done"
            cards.append(
                f"NPU{device} {done}/{len(self.expected[device])} P/F/E={counts['passed']}/{counts['failed']}/{counts['error']} phase={phase}"
            )
        expected = sum(map(len, self.expected.values()))
        done = sum(total.values())
        percent = 100 * done / expected if expected else 0
        print(
            f"[TOTAL {done}/{expected} {percent:.1f}%] passed={total['passed']} failed={total['failed']} error={total['error']} remaining={expected - done} | "
            + " | ".join(cards),
            flush=True,
        )
        snapshot = dict(
            expected=expected,
            completed=done,
            passed=total["passed"],
            failed=total["failed"],
            error=total["error"],
            remaining=expected - done,
        )
        temporary = self.root / f"progress.{os.getpid()}.tmp"
        temporary.write_text(json.dumps(snapshot, indent=2))
        temporary.replace(self.root / "progress.json")
        return snapshot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--interval", type=float, default=5)
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    if args.interval <= 0:
        p.error("--interval must be positive")
    progress = Progress(args.run_dir)
    try:
        while True:
            state = progress.update()
            if args.once or state["remaining"] == 0:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
