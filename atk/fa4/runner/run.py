#!/usr/bin/env python3
# Copyright (c) 2026, Minghua Shen.

"""Run official ATK serially, with bounded subprocess batches and honest totals."""

from __future__ import annotations

import argparse
import collections
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml

from specs import ATK_ROOT, REFERENCE, REPORT, ROOT, RUNNER, APIS


def execution_started(folder, verdict):
    """Passing verdicts remain valid after deliberate tensor-file cleanup."""
    return (folder / "inputs.pt").exists() or bool(verdict and verdict["status"] == "passed")


def features(s):
    keys = (
        "api",
        "mode",
        "dtype",
        "layout",
        "backward",
        "paged",
        "metadata",
        "append",
        "causal",
        "return_aux",
        "deterministic",
        "alibi",
        "cache_kind",
        "distribution",
        "page_size",
    )
    values = {(k, str(s[k])) for k in keys}
    values.add(("execution_branch", str((s["mode"], s["layout"], s["paged"], s["dtype"]))))
    values |= {
        ("dropout", "yes" if s["dropout_p"] else "no"),
        ("softcap", "yes" if s["softcap"] else "no"),
        ("scale", "default" if s["softmax_scale"] is None else "explicit"),
        ("window", str([x < 0 for x in s["window"]])),
        ("dim", "aligned" if s["dim"] % 8 == 0 else "unaligned"),
        ("kv_empty", str(0 in s["k_lengths"])),
        ("split", str(s["num_splits"] > 1)),
        ("group", "mha" if s["heads"] == s["kv_heads"] else "mqa" if s["kv_heads"] == 1 else "gqa"),
    }
    return values


def smoke_cases(cases):
    uncovered = set().union(*(features(s) for s in cases))
    selected = []
    remaining = list(cases)
    while uncovered:
        # Break coverage ties in favor of cheaper independent CPU references.
        def rank(s):
            cost = sum(q * k * s["heads"] for q, k in zip(s["q_lengths"], s["k_lengths"]))
            return len(features(s) & uncovered), -cost, -s["id"]

        winner = max(remaining, key=rank)
        selected.append(winner)
        uncovered -= features(winner)
        remaining.remove(winner)
    return sorted(selected, key=lambda x: x["id"])


def summarize(run_dir, expected):
    summary = dict(expected=len(expected), interfaces={})
    for api in APIS:
        specs = [s for s in expected if s["api"] == api]
        counts = collections.Counter()
        for s in specs:
            p = run_dir / "results" / f"{api}_{s['id']:04d}.json"
            counts[json.loads(p.read_text())["status"] if p.exists() else "not_executed"] += 1
        summary["interfaces"][api] = {
            k: counts[k] for k in ("passed", "failed", "error", "not_executed")
        }
    summary["totals"] = {
        k: sum(v[k] for v in summary["interfaces"].values())
        for k in ("passed", "failed", "error", "not_executed")
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0, help="Physical NPU ID")
    parser.add_argument("--api", choices=list(APIS) + ["all"], default="all")
    parser.add_argument("--case-id", help="single case id or comma-separated list, e.g. 13,19")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("Invalid shard index/count")
    if args.case_id is not None and args.api == "all":
        parser.error("--case-id requires --api")
    env = os.environ.copy()
    env.update(
        ASCEND_RT_VISIBLE_DEVICES=str(args.device),
        OMP_NUM_THREADS="8",
        MKL_NUM_THREADS="8",
        ATK_BIND_CPU_TYPE="0",
        TVM_TEST_DATA_ROOT_PATH=str(ROOT / ".cache" / "tvm"),
    )
    env["PYTHONPATH"] = (
        ":".join(str(p) for p in (ROOT, RUNNER, REFERENCE, REPORT, args.repo))
        + ":"
        + env.get("PYTHONPATH", "")
    )
    run_dir = (
        args.run_dir
        or ROOT
        / "runs"
        / datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime(
            "%Y%m%d_%H%M%S"
        )
    ).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results").mkdir(exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    if not args.resume and any((run_dir / "results").glob("*.json")):
        parser.error("Run directory already has results; use --resume or a new --run-dir")
    env["FLASH_ATTN_RUN_DIR"] = str(run_dir)
    # Serialize all scripts using this physical card; no parallel NPU workers.
    inherited_lock = os.environ.get("FLASH_ATTN_DEVICE_LOCK_FD")
    lock = (
        os.fdopen(os.dup(int(inherited_lock)), "a")
        if inherited_lock
        else open(f"/tmp/flash-attn-device-{args.device}.lock", "a")
    )
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    selected = []
    for api in APIS:
        if args.api not in ("all", api):
            continue
        cases = json.loads((ROOT / "manifests" / f"{api}.json").read_text())
        if args.case_id is not None:
            wanted = {int(x) for x in str(args.case_id).split(",") if x.strip()}
            cases = [s for s in cases if s["id"] in wanted]
        if args.smoke:
            cases = smoke_cases(cases)
        selected.extend(s for s in cases if s["id"] % args.shard_count == args.shard_index)
    if not selected:
        parser.error("No matching cases")
    selection_file = run_dir / "selection.json"
    if args.resume and selection_file.exists():
        if json.loads(selection_file.read_text()) != selected:
            parser.error("Resume must use the original selection and frozen manifests")
    selection_file.write_text(json.dumps(selected, indent=2))
    inventory = dict(
        device=args.device,
        python=sys.executable,
        repo=str(args.repo),
        selected=len(selected),
        sampling_sha256=hashlib.sha256((ROOT / "sampling.json").read_bytes()).hexdigest(),
        operator_commit=subprocess.check_output(
            ["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    source_files = [
        args.repo / "flash_attn_npu_3" / "flash_attn_npu_interface.py",
        *sorted((args.repo / "flash_attn_npu_3").glob("*.so")),
    ]
    inventory["operator_sha256"] = {
        str(p.relative_to(args.repo)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_files
    }
    project_files = [
        p for folder in (ROOT, RUNNER, REFERENCE, REPORT) for p in sorted(folder.glob("*.py"))
    ]
    inventory["project_sha256"] = {
        str(p.relative_to(ATK_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in project_files
    }
    inventory["operator_working_tree_dirty"] = bool(
        subprocess.check_output(["git", "-C", str(args.repo), "status", "--porcelain"], text=True)
    )
    inventory_file = run_dir / "environment.json"
    if args.resume and inventory_file.exists():
        previous = json.loads(inventory_file.read_text())
        for name, digest in previous.get("operator_sha256", {}).items():
            current_digest = hashlib.sha256((args.repo / name).read_bytes()).hexdigest()
            if current_digest != digest:
                parser.error("Operator changed since this run; use a new run directory")
        previous["resume_count"] = previous.get("resume_count", 0) + 1
        previous["recovery_project_sha256"] = {
            str(p.relative_to(ATK_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in project_files
        }
        inventory = previous
    inventory_file.write_text(json.dumps(inventory, indent=2))
    if not args.resume:
        with (run_dir / "operator-working-tree.patch").open("w") as patch:
            subprocess.run(["git", "-C", str(args.repo), "diff", "HEAD"], stdout=patch, check=True)
    nodes = dict(
        nodes=[
            dict(
                backend="npu",
                name="target",
                devices=[0],
                task=["accuracy"],
                output_path=str(run_dir),
            ),
            dict(
                backend="cpu",
                name="reference",
                devices=[0],
                task=["accuracy"],
                output_path=str(run_dir),
            ),
        ]
    )
    node_file = run_dir / "nodes.yaml"
    node_file.write_text(yaml.safe_dump(nodes, sort_keys=False))
    started = time.monotonic()
    print(f"Run directory: {run_dir}; selected {len(selected)} cases", flush=True)
    batches = len(list(run_dir.glob("*_batch_*.json")))
    for api in APIS:
        specs = [s for s in selected if s["api"] == api]
        config = ROOT / "result" / api / "json" / f"all_{api}.json"
        all_atk = {}
        if specs:
            for x in json.loads(config.read_text()):
                frozen_id = json.loads(
                    next(v["range_values"] for v in x["inputs"] if v["name"] == "case_spec")
                )["id"]
                all_atk[frozen_id] = x | {"id": frozen_id}
        if args.resume:
            for s in specs:
                result_file = run_dir / "results" / f"{api}_{s['id']:04d}.json"
                folder = run_dir / "cases" / api / f"{s['id']:04d}"
                # A poisoned NPU stream can prevent ATK from reaching the next
                # public API at all. Keep that infrastructure attempt, then
                # execute the exact original case in a clean process.
                if result_file.exists() and not (folder / "inputs.pt").exists():
                    result = json.loads(result_file.read_text())
                    if result["status"] == "error":
                        history = run_dir / "history" / f"{api}_{s['id']:04d}_{time.time_ns()}"
                        history.mkdir(parents=True)
                        shutil.move(str(result_file), str(history / "result.json"))
                        if folder.exists():
                            shutil.move(str(folder), str(history / "artifacts"))
            specs = [
                s for s in specs if not (run_dir / "results" / f"{api}_{s['id']:04d}.json").exists()
            ]
        queue = [specs[i : i + args.batch_size] for i in range(0, len(specs), args.batch_size)]
        while queue:
            batch = queue.pop(0)
            batch_file = run_dir / f"{api}_batch_{batches:03d}.json"
            batch_file.write_text(json.dumps([all_atk[s["id"]] for s in batch]))
            atk_executable = os.environ.get("ATK_EXECUTABLE") or shutil.which("atk")
            if not atk_executable:
                raise RuntimeError(
                    "ATK executable not found; activate the conda environment or set ATK_EXECUTABLE"
                )
            command = [
                atk_executable,
                "task",
                "-c",
                str(batch_file),
                "-p",
                str(RUNNER / "function_flash.py"),
                "-n",
                str(node_file),
                "--single_process",
                "--bind_cpu_type",
                "0",
                "--save_report_json",
                "-to",
                "7200",
            ]
            log_path = run_dir / "logs" / f"{api}_{batches:03d}.log"
            print(
                f"Starting {api} batch {batches + 1}: {len(batch)} cases; log={log_path}",
                flush=True,
            )
            with log_path.open("w") as log:
                proc = subprocess.Popen(
                    command, cwd=run_dir, env=env, stdout=log, stderr=subprocess.STDOUT
                )
                reported = set()
                last_update = time.monotonic()
                while True:
                    for spec in batch:
                        case_id = spec["id"]
                        result_path = run_dir / "results" / f"{api}_{case_id:04d}.json"
                        if case_id in reported or not result_path.exists():
                            continue
                        result = json.loads(result_path.read_text())
                        status = result["status"]
                        detail = ""
                        if status != "passed":
                            error = result.get("error") or {}
                            failed = [
                                name
                                for name, metric in result.get("metrics", {}).items()
                                if not metric.get("passed")
                            ]
                            detail = f"; stage={error.get('stage', 'comparison')}; failed_outputs={failed}; details={result_path}"
                        print(
                            f"[{api} {case_id:04d}] {status} ({len(reported) + 1}/{len(batch)} in batch){detail}",
                            flush=True,
                        )
                        reported.add(case_id)
                        last_update = time.monotonic()
                    if proc.poll() is not None:
                        break
                    if time.monotonic() - last_update >= 20:
                        print(
                            f"[{api}] running: {len(reported)}/{len(batch)} results; elapsed={time.monotonic() - started:.1f}s; log={log_path}",
                            flush=True,
                        )
                        last_update = time.monotonic()
                    try:
                        proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
            pending = []
            for s in batch:
                result_file = run_dir / "results" / f"{api}_{s['id']:04d}.json"
                folder = run_dir / "cases" / api / f"{s['id']:04d}"
                verdict = json.loads(result_file.read_text()) if result_file.exists() else None
                if not execution_started(folder, verdict):
                    # Not launched, even if a later CPU node wrote a spurious
                    # FileNotFoundError. Never count it as an operator verdict.
                    if folder.exists() or result_file.exists():
                        history = run_dir / "history" / f"{api}_{s['id']:04d}_{time.time_ns()}"
                        history.mkdir(parents=True)
                        if folder.exists():
                            shutil.move(str(folder), str(history / "artifacts"))
                        if result_file.exists():
                            shutil.move(str(result_file), str(history / "result.json"))
                    pending.append(s)
                    continue
                if not result_file.exists() and (folder / "error.json").exists():
                    result_file.write_text(
                        json.dumps(
                            dict(
                                api=api,
                                id=s["id"],
                                seed=s["seed"],
                                status="error",
                                error=json.loads((folder / "error.json").read_text()),
                                reproduce=f"bash atk/sweep/run.sh --api {api} --case-id {s['id']}",
                                artifact_dir=str(folder),
                            ),
                            indent=2,
                        )
                    )
                elif not result_file.exists():
                    result_file.write_text(
                        json.dumps(
                            dict(
                                api=api,
                                id=s["id"],
                                seed=s["seed"],
                                status="error",
                                error=dict(
                                    stage="atk_process",
                                    message=f"ATK exited before verdict, code={proc.returncode}",
                                ),
                                reproduce=f"bash atk/sweep/run.sh --api {api} --case-id {s['id']}",
                                artifact_dir=str(folder),
                            ),
                            indent=2,
                        )
                    )
            batches += 1
            summary = summarize(run_dir, selected)
            print(
                f"After {api} batch {batches}: {summary['totals']}; ATK exit={proc.returncode}; elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )
            # No input artifact means ATK never reached the executor: abort an
            # infrastructure failure instead of pretending later cases ran.
            if len(pending) == len(batch):
                raise RuntimeError(f"ATK produced no case results; inspect {run_dir / 'logs'}")
            if pending:
                queue.insert(0, pending)
                print(
                    f"Continuing {len(pending)} not-yet-launched cases in a fresh process",
                    flush=True,
                )
    summary = summarize(run_dir, selected)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["totals"]["passed"] == len(selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
