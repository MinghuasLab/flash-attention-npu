# Copyright (c) 2026, Minghua Shen.

"""Translate physical ATK card IDs to CANN runtime IDs inside the runner."""

import subprocess
import warnings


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

    by_chip = {}
    for line in output.splitlines():
        # NPU ID | Chip ID | Chip Logic ID | Chip Name. MCU rows have no logic ID.
        fields = line.replace("|", " ").split()
        if len(fields) < 3 or not all(field.isdecimal() for field in fields[:3]):
            continue
        card, chip, logical_id = map(int, fields[:3])
        if card != physical_id:
            continue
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
