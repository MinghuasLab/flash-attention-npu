# Copyright (c) 2026, Minghua Shen.

"""Select idle physical NPUs and map them to CANN runtime IDs."""

import re
import subprocess
import time
import warnings


def _table_row(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def idle_devices(output):
    """Require no processes and zero AICore use. Skip Alarm and Critical cards."""
    no_process = {int(x) for x in re.findall(r"No running processes found in NPU\s+(\d+)", output)}
    idle = set()
    rows = [_table_row(line) for line in output.splitlines() if line.startswith("|")]
    for head, detail in zip(rows, rows[1:]):
        if len(head) < 3 or len(detail) < 3:
            continue
        device = head[0].split(maxsplit=1)
        if not device or not device[0].isdigit():
            continue
        # Older drivers combine ID and name, then put the chip ID on the next row.
        if len(device) == 2 and detail[0].isdigit():
            health, stats = head[1], detail[2]
        elif len(device) == 1 and head[1] and len(detail) >= 4 and detail[0] == detail[1] == "":
            health, stats = head[2], detail[3]
        else:
            continue
        if not health or health.casefold() in {"alarm", "critical"}:
            continue
        util = stats.split()[0] if stats else ""
        if util.isdigit() and int(util) == 0:
            idle.add(int(device[0]))
    candidates = sorted(no_process & idle)
    if not candidates:
        print(
            f"ATK NPU probe: no processes={sorted(no_process)}, "
            f"healthy with 0% utilization={sorted(idle)}",
            flush=True,
        )
    return candidates


def wait_for_idle_devices(wait_seconds):
    """Wait for at least one card to be idle in two consecutive observations."""
    deadline = time.monotonic() + wait_seconds

    def probe():
        return set(
            idle_devices(subprocess.check_output(["npu-smi", "info"], text=True, timeout=30))
        )

    while True:
        try:
            first = probe()
            if first:
                time.sleep(1)
                second = probe()
                if first & second:
                    return sorted(first & second)
                print(f"ATK idle devices changed: {sorted(first)} -> {sorted(second)}", flush=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            if time.monotonic() >= deadline:
                raise
            print(f"ATK NPU probe failed: {exc}", flush=True)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return []
        delay = min(15, remaining)
        print(
            f"ATK waiting for an idle NPU, retry in {delay:.0f}s ({remaining:.0f}s left)",
            flush=True,
        )
        time.sleep(delay)


def logical_device_id(physical_id):
    """Use the lowest mapped compute Chip ID on the card (normally Chip 0).

    ATK reserves and shards by physical card, with one worker per card.
    Logical IDs can be reordered or renumbered inside the container.
    """
    try:
        output = subprocess.check_output(["npu-smi", "info", "-m"], text=True, timeout=30)
    except FileNotFoundError:
        # Manual --device runs also support containers without driver tools.
        warnings.warn(
            f"npu-smi unavailable, assuming physical NPU {physical_id} has the same logical ID"
        )
        return physical_id

    # 950DT reports physical chip IDs and inserts Slot ID. Its third column
    # is the chip number *within* a card (often zero on every card).
    header = " ".join(output.replace("|", " ").split())
    physical_chips = "Chip Phy-ID" in header
    index = 2 if "Slot ID" in header else 1
    by_chip = {}
    for line in output.splitlines():
        fields = line.replace("|", " ").split()
        if not fields or fields[0] != str(physical_id):
            continue
        # Older drivers report NPU ID | Chip ID | Chip Logic ID | Chip Name.
        # MCU rows have no numeric device mapping.
        if len(fields) <= index + 1 or not all(f.isdecimal() for f in fields[index : index + 2]):
            continue
        chip, device_id = map(int, fields[index : index + 2])
        if physical_chips:
            import acl

            logical_id, rc = acl.rt.get_logic_dev_id_by_phy_dev_id(device_id)
            if rc != 0 or logical_id < 0:
                raise RuntimeError(f"CANN cannot map physical chip {device_id} (error {rc})")
        else:
            logical_id = device_id
        if chip in by_chip and by_chip[chip] != logical_id:
            raise RuntimeError(
                f"Conflicting logical IDs for physical NPU {physical_id} chip {chip}: "
                f"{by_chip[chip]} and {logical_id}"
            )
        by_chip[chip] = logical_id
    if not by_chip:
        raise RuntimeError(f"No Chip Logic ID for physical NPU {physical_id} in npu-smi info -m")
    chip = min(by_chip)
    if len(by_chip) > 1:
        print(
            f"ATK physical NPU {physical_id}: chip-to-logical mapping {by_chip}, "
            f"selected chip {chip} (logical {by_chip[chip]})",
            flush=True,
        )
    return by_chip[chip]
