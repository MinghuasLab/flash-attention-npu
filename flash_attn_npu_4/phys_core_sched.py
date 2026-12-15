# SPDX-License-Identifier: Apache-2.0
"""Host-side physical-core-ID self-calibration and Deficit-Weighted RR job table builder.

Matches the binary control-tail layout in
``csrc/ascend910/flash_attn_npu_4/phys_core_sched.hpp`` for Ascend 910C/A3 FA4
(24C Ascend910_9382 and 20C Ascend910_9362).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Sequence

MAX_PHYS_CORES = 32
MAX_JOBS_PER_CORE = 256
CTRL_HDR_OFFSET = 0
CTRL_TIMING_OFFSET = 256
CTRL_CV_PHYS_OFFSET = 2304
CTRL_TABLE_OFFSET = 8192
CTRL_TAIL_BYTES = 40960
L2_CORE_STRIDE_PAD_ELEMENTS = 16384

MODE_UNIFORM = 0
MODE_PHYS_TABLE = 1
MODE_CAL_UNIFORM = 2
MODE_CAL_PHYS_TABLE = 3


@dataclass(frozen=True)
class PhysCorePlan:
    """Calibrated physical-core schedule for one Ascend 910C/A3 die."""

    mode: int
    active_phys_ids: tuple[int, ...]
    ws_core_idx_by_phys: dict[int, int]
    jobs_by_phys: dict[int, tuple[int, ...]]
    weights_by_phys: dict[int, float]
    phys_stable: bool


def pack_core_header(ws_core_idx: int, job_count: int) -> int:
    if not (0 <= ws_core_idx < MAX_PHYS_CORES and 0 <= job_count <= MAX_JOBS_PER_CORE):
        raise ValueError(
            f"Out-of-range header fields: ws_core_idx={ws_core_idx}, job_count={job_count}"
        )
    return (ws_core_idx << 16) | (job_count & 0xFFFF)


def unpack_core_header(packed: int) -> tuple[int, int]:
    return (packed >> 16) & 0xFFFF, packed & 0xFFFF


def check_phys_id_stability(pass_phys_sets: Sequence[Sequence[int]], expected_cores: int) -> bool:
    """Return True iff every calibration pass exposes the exact same physical AIC set.

    Guards against rotating sub-die / vNPU allocations where the active physical core
    IDs change across kernel launches; when unstable, callers must fall back to uniform
    round-robin scheduling.
    """
    if not pass_phys_sets or expected_cores <= 0 or expected_cores > MAX_PHYS_CORES:
        return False
    ref = sorted(int(p) for p in pass_phys_sets[0])
    if len(ref) != expected_cores or len(set(ref)) != expected_cores:
        return False
    if any(not (0 <= p < MAX_PHYS_CORES) for p in ref):
        return False
    return all(sorted(int(p) for p in cur) == ref for cur in pass_phys_sets[1:])


def estimate_weights_from_cycles(
    work_by_phys: dict[int, float],
    cycles_by_phys: dict[int, float],
    *,
    min_weight: float = 0.70,
    max_weight: float = 1.30,
) -> dict[int, float]:
    """Compute relative per-core throughput weights.

    Rate_p = work_p / cycles_p, normalized to unit mean across active physical cores
    so a common scaling of all measured cycles cancels out.
    """
    if not work_by_phys or set(work_by_phys) != set(cycles_by_phys):
        raise ValueError("work_by_phys and cycles_by_phys must cover the exact same physical IDs")
    if not (0.0 < min_weight <= max_weight and math.isfinite(max_weight)):
        raise ValueError("Invalid calibration bounds")
    rates: dict[int, float] = {}
    for p, work in work_by_phys.items():
        cyc = float(cycles_by_phys[p])
        if not (math.isfinite(work) and math.isfinite(cyc) and work > 0.0 and cyc > 0.0):
            raise ValueError(
                f"Invalid calibration measurement for physId={p}: work={work}, cycles={cyc}"
            )
        rates[p] = float(work) / cyc
    if any(r <= 0.0 or not math.isfinite(r) for r in rates.values()):
        raise ValueError("Invalid calibration rate")
    mean_rate = sum(rates.values()) / len(rates)
    if not math.isfinite(mean_rate):
        raise ValueError("Invalid mean calibration rate")
    raw = {p: max(min_weight, min(max_weight, r / mean_rate)) for p, r in rates.items()}
    norm = sum(raw.values()) / len(raw)
    return {p: w / norm for p, w in raw.items()}


def build_phys_core_job_table(
    active_phys_ids: Sequence[int],
    weights_by_phys: dict[int, float],
    full_jobs: int,
    tail_jobs: int = 0,
    tail_weight: float = 1.0,
    *,
    phys_stable: bool = True,
    mode: int = MODE_PHYS_TABLE,
) -> PhysCorePlan:
    """Build a Deficit-Weighted Round-Robin job table indexed by hardware physId."""
    phys_ids = tuple(int(p) for p in active_phys_ids)
    total_jobs = int(full_jobs) + int(tail_jobs)
    if not phys_stable or mode not in (MODE_PHYS_TABLE, MODE_CAL_PHYS_TABLE):
        return PhysCorePlan(
            mode=MODE_CAL_UNIFORM
            if mode in (MODE_CAL_UNIFORM, MODE_CAL_PHYS_TABLE)
            else MODE_UNIFORM,
            active_phys_ids=phys_ids,
            ws_core_idx_by_phys={},
            jobs_by_phys={},
            weights_by_phys=dict(weights_by_phys),
            phys_stable=phys_stable,
        )
    if not phys_ids or len(phys_ids) > MAX_PHYS_CORES or len(set(phys_ids)) != len(phys_ids):
        raise ValueError(f"Invalid active_phys_ids: {phys_ids}")
    if any(
        not (0 <= p < MAX_PHYS_CORES)
        or not math.isfinite(weights_by_phys.get(p, 0.0))
        or weights_by_phys.get(p, 0.0) <= 0.0
        for p in phys_ids
    ):
        raise ValueError("Every active physical core must be in [0, 32) with a positive weight")
    if full_jobs < 0 or tail_jobs < 0 or not math.isfinite(tail_weight):
        raise ValueError("Expected nonnegative job counts and a finite tail weight")
    if total_jobs <= 0 or total_jobs > len(phys_ids) * MAX_JOBS_PER_CORE:
        raise ValueError(f"Job count {total_jobs} exceeds table capacity for {len(phys_ids)} cores")

    clamped_tail_w = max(0.25, min(1.0, float(tail_weight)))
    buckets: dict[int, list[int]] = {p: [] for p in phys_ids}
    work_acc: dict[int, float] = {p: 0.0 for p in phys_ids}

    for j in range(total_jobs):
        jw = 1.0 if j < full_jobs else clamped_tail_w
        best_p = None
        best_score = float("inf")
        for p in phys_ids:
            if len(buckets[p]) >= MAX_JOBS_PER_CORE:
                continue
            score = (work_acc[p] + 0.5 * jw) / weights_by_phys[p]
            if best_p is None or score < best_score:
                best_score = score
                best_p = p
        assert best_p is not None  # total capacity was validated before scheduling
        buckets[best_p].append(j)
        work_acc[best_p] += jw

    ws_map = {p: idx for idx, p in enumerate(phys_ids)}
    return PhysCorePlan(
        mode=mode,
        active_phys_ids=phys_ids,
        ws_core_idx_by_phys=ws_map,
        jobs_by_phys={p: tuple(jobs) for p, jobs in buckets.items()},
        weights_by_phys={p: float(weights_by_phys[p]) for p in phys_ids},
        phys_stable=True,
    )


def pack_control_tail(plan: PhysCorePlan) -> bytes:
    """Serialize ``PhysCorePlan`` into the exact 40 KiB workspace control tail."""
    buf = bytearray(CTRL_TAIL_BYTES)
    struct.pack_into("<I", buf, CTRL_HDR_OFFSET, plan.mode)
    if plan.mode in (MODE_PHYS_TABLE, MODE_CAL_PHYS_TABLE):
        for p in plan.active_phys_ids:
            jobs = plan.jobs_by_phys[p]
            ws_idx = plan.ws_core_idx_by_phys[p]
            struct.pack_into(
                "<I", buf, CTRL_HDR_OFFSET + 4 * (1 + p), pack_core_header(ws_idx, len(jobs))
            )
            base = CTRL_TABLE_OFFSET + p * MAX_JOBS_PER_CORE * 4
            for k, job in enumerate(jobs):
                struct.pack_into("<I", buf, base + 4 * k, job)
    return bytes(buf)
