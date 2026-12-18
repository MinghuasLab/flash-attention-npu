#!/usr/bin/env python3
# Copyright (c) 2026, Minghua Shen.

"""Select idle physical NPUs (default: all available) and run disjoint ATK shards."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from specs import REPORT, RUNNER


# The id and name share a cell on older drivers. Exclude bus IDs (containing
# a colon) so a utilization row cannot be mistaken for a device header.
_DEVICE_ROW = re.compile(r"\|\s*(\d+)(?:\s*\|\s*|\s+)[^\s:|][^:|]*\|([^|]*)\|")
_BUS_ID = re.compile(r"^[0-9a-fA-F:.]+$")


def _table_row(line):
    if not line.startswith("|"):
        return None
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def idle_devices(output):
    """Require no processes and zero AICore use. Skip Alarm and Critical cards.

    npu-smi 25.7 prints "| id | name | OK |" and a following row with a blank
    id column: "| | | bus-id | util ... |". Older tables put the id on both rows.
    """
    no_process = {int(x) for x in re.findall(r"No running processes found in NPU\s+(\d+)", output)}
    idle = set()
    current = None
    for line in output.splitlines():
        cells = _table_row(line)
        if cells is None:
            continue
        head = _DEVICE_ROW.match(line)
        if head:
            health = head.group(2).strip().casefold()
            current = int(head.group(1)) if health and health not in {"alarm", "critical"} else None
            continue
        if current is None:
            continue
        util = None
        if len(cells) >= 4 and cells[0] == "" and _BUS_ID.fullmatch(cells[2] or ""):
            util = cells[3].split()[0] if cells[3] else ""
        elif len(cells) >= 3 and cells[0].isdigit() and _BUS_ID.fullmatch(cells[1] or ""):
            util = cells[2].split()[0] if cells[2] else ""
        if util is None:
            continue
        if util.isdigit() and int(util) == 0:
            idle.add(current)
        current = None
    return sorted(no_process & idle)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--api", choices=["all", "fixed", "varlen", "kvcache"], default="all")
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument(
        "--max-devices",
        type=int,
        default=None,
        help="Maximum idle NPUs to use (positive integer; default: all idle cards)",
    )
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.max_devices is not None and args.max_devices < 1:
        p.error("--max-devices must be a positive integer")
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "auto_plan.json"
    if plan_path.exists():
        if not args.resume:
            p.error("Run directory already has an auto plan; use a new directory or --resume")
        plan = json.loads(plan_path.read_text())
        if plan["repo"] != str(args.repo.resolve()) or plan["api"] != args.api:
            p.error("Resume repo/api must match the original plan")
        devices = plan["devices"]
        available = set(idle_devices(subprocess.check_output(["npu-smi", "info"], text=True)))
        if not set(devices) <= available:
            p.error("Original resume devices are busy; retry when they are idle")
    else:
        # Two observations avoid choosing a card between short kernels.
        first = set(idle_devices(subprocess.check_output(["npu-smi", "info"], text=True)))
        time.sleep(1)
        available = first & set(
            idle_devices(subprocess.check_output(["npu-smi", "info"], text=True))
        )
        devices = sorted(available)
    use_locks = os.environ.get("FLASH_ATTN_SKIP_DEVICE_LOCK") != "1"
    locks, selected = {}, []
    for device in devices:
        if use_locks:
            # Pass the reservation to the single-card runner to keep it across startup.
            lock = open(f"/tmp/flash-attn-device-{device}.lock", "a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                if args.resume:
                    p.error(f"Resume device {device} is reserved; retry when it is free")
                continue
            locks[device] = lock
        selected.append(device)
        if len(selected) == (len(devices) if args.resume else (args.max_devices or len(devices))):
            break
    devices = selected
    if not devices:
        p.error("No available idle NPU found; retry when a card is free")
    if args.resume and devices != plan["devices"]:
        p.error("All original devices are required to preserve resume shards")
    plan = dict(devices=devices, repo=str(args.repo.resolve()), api=args.api, shards=len(devices))
    plan_path.write_text(json.dumps(plan, indent=2))
    print(
        f"ATK auto: devices={devices}; {len(devices)} disjoint shard(s); run_dir={root}", flush=True
    )
    workers = []
    worker_logs = []
    try:
        for index, device in enumerate(devices):
            env = os.environ.copy()
            pass_fds = ()
            if device in locks:
                lock_fd = locks[device].fileno()
                env["FLASH_ATTN_DEVICE_LOCK_FD"] = str(lock_fd)
                pass_fds = (lock_fd,)
            command = [
                sys.executable,
                str(RUNNER / "run.py"),
                "--repo",
                plan["repo"],
                "--device",
                str(device),
                "--api",
                args.api,
                "--batch-size",
                str(args.batch_size),
                "--shard-index",
                str(index),
                "--shard-count",
                str(len(devices)),
                "--run-dir",
                str(root / f"device_{device}"),
            ]
            if args.resume:
                command.append("--resume")
            log_path = root / f"device_{device}" / "worker.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log = log_path.open("a" if args.resume else "w")
            worker_logs.append(log)
            print(f"NPU {device}: worker log={log_path}", flush=True)
            workers.append(
                subprocess.Popen(
                    command,
                    env=env,
                    pass_fds=pass_fds,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
        from progress import Progress

        progress = Progress(root)
        while True:
            progress.update()
            if all(worker.poll() is not None for worker in workers):
                break
            time.sleep(5)
        codes = [worker.wait() for worker in workers]
        for device, code in zip(devices, codes):
            print(
                f"NPU {device}: ATK runner exit={code}; log={root / f'device_{device}' / 'worker.log'}",
                flush=True,
            )
    except BaseException:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        for worker in workers:
            worker.wait()
        raise
    finally:
        for log in worker_logs:
            log.close()
        for lock in locks.values():
            lock.close()
    # Merge named outputs and case artifacts without copying large tensors.
    selection, device_map = [], {}
    (root / "results").mkdir(exist_ok=True)
    for device in devices:
        child = root / f"device_{device}"
        selection_file = child / "selection.json"
        if not selection_file.exists():
            continue
        specs = json.loads(selection_file.read_text())
        selection.extend(specs)
        for s in specs:
            key = f"{s['api']}_{s['id']:04d}"
            device_map[key] = device
            result = child / "results" / f"{key}.json"
            dest = root / "results" / result.name
            if result.exists() and not dest.is_symlink():
                dest.symlink_to(result)
            case = child / "cases" / s["api"] / f"{s['id']:04d}"
            target = root / "cases" / s["api"] / case.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if case.exists() and not target.is_symlink():
                target.symlink_to(case, target_is_directory=True)
    (root / "selection.json").write_text(json.dumps(selection, indent=2))
    (root / "environment.json").write_text(
        json.dumps(dict(device="auto", repo=plan["repo"], case_devices=device_map), indent=2)
    )
    from run import summarize

    summary = summarize(root, selection)
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    subprocess.run([sys.executable, str(REPORT / "report.py"), str(root)], check=True)
    return 0 if all(code == 0 for code in codes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
