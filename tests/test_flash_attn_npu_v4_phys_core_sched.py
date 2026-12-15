# SPDX-License-Identifier: Apache-2.0
"""Host unit tests for Ascend 910C/A3 physical-core-ID self-calibrating FA4 scheduling."""

from __future__ import annotations

import importlib.util
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# This is a host-only test. Importing the package would initialize torch_npu
# even when testing an editable checkout on a machine without Ascend.
_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "_fa4_test_phys_core_sched", _ROOT / "flash_attn_npu_4" / "phys_core_sched.py"
)
assert _spec is not None and _spec.loader is not None
_pcs = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _pcs
try:
    _spec.loader.exec_module(_pcs)
finally:
    del sys.modules[_spec.name]

CTRL_HDR_OFFSET = _pcs.CTRL_HDR_OFFSET
CTRL_TABLE_OFFSET = _pcs.CTRL_TABLE_OFFSET
CTRL_TAIL_BYTES = _pcs.CTRL_TAIL_BYTES
MAX_JOBS_PER_CORE = _pcs.MAX_JOBS_PER_CORE
MODE_PHYS_TABLE = _pcs.MODE_PHYS_TABLE
MODE_UNIFORM = _pcs.MODE_UNIFORM
build_phys_core_job_table = _pcs.build_phys_core_job_table
check_phys_id_stability = _pcs.check_phys_id_stability
estimate_weights_from_cycles = _pcs.estimate_weights_from_cycles
pack_control_tail = _pcs.pack_control_tail
unpack_core_header = _pcs.unpack_core_header


class TestPhysCoreSched(unittest.TestCase):
    def test_24c_and_20c_exact_job_bijection(self) -> None:
        # MiniMax-H3-Image 4K dense BF16 shape: S=16504 -> 64 full Q256 tiles + 1 tail (120 rows) x 56 heads
        full_jobs = 64 * 56
        tail_jobs = 56
        tail_weight = 120.0 / 256.0
        for num_cores in (24, 20):
            phys_ids = list(range(num_cores))
            weights = {p: (0.91 if p in (12, 13, 14, 15) else 1.02) for p in phys_ids}
            plan = build_phys_core_job_table(phys_ids, weights, full_jobs, tail_jobs, tail_weight)
            self.assertEqual(plan.mode, MODE_PHYS_TABLE)
            assigned = [j for p in phys_ids for j in plan.jobs_by_phys[p]]
            self.assertEqual(sorted(assigned), list(range(full_jobs + tail_jobs)))
            # Workspace slot indices form a strict bijection 0..num_cores-1
            self.assertEqual(sorted(plan.ws_core_idx_by_phys.values()), list(range(num_cores)))

    def test_slow_core_cluster_balancing_reduces_straggler_skew(self) -> None:
        # Reproduce Ascend910_9382 physical slow-core cluster {12, 13, 14, 15, 24} (~10.5% slower)
        phys_ids = [i for i in range(25) if i != 20]  # 24 physical AICs including physId=24
        slow = {12, 13, 14, 15, 24}
        true_speed = {p: (0.905 if p in slow else 1.0) for p in phys_ids}
        full_jobs, tail_jobs, tail_w = 64 * 56, 56, 120.0 / 256.0

        # Pass 1: uniform work -> simulate measured cycles (scaled by arbitrary DVFS freq=1.6 GHz)
        uniform_work = {p: (full_jobs + tail_jobs * tail_w) / 24.0 for p in phys_ids}
        measured_cycles = {p: (uniform_work[p] / true_speed[p]) * 1.6e6 for p in phys_ids}
        weights = estimate_weights_from_cycles(uniform_work, measured_cycles)

        # Frequency invariance: scaling all cycles by 0.85x yields identical weights
        weights_dvfs = estimate_weights_from_cycles(
            uniform_work, {p: c * 0.85 for p, c in measured_cycles.items()}
        )
        for p in phys_ids:
            self.assertAlmostEqual(weights[p], weights_dvfs[p], places=12)

        plan = build_phys_core_job_table(phys_ids, weights, full_jobs, tail_jobs, tail_w)
        # Compute simulated per-core completion time under uniform vs physical-ID weighted schedule
        uniform_max = max(uniform_work[p] / true_speed[p] for p in phys_ids)
        uniform_mean = sum(uniform_work[p] / true_speed[p] for p in phys_ids) / len(phys_ids)
        weighted_times = [
            sum(1.0 if j < full_jobs else tail_w for j in plan.jobs_by_phys[p]) / true_speed[p]
            for p in phys_ids
        ]
        weighted_max = max(weighted_times)
        weighted_mean = sum(weighted_times) / len(weighted_times)

        self.assertGreater(uniform_max / uniform_mean, 1.07)
        self.assertLess(weighted_max / weighted_mean, 1.01)

    def test_stars_logical_rotation_immunity_and_binary_packing(self) -> None:
        phys_ids = [0, 1, 2, 3, 12, 13, 14, 15, 24, 25, 26, 27, 4, 5, 6, 7, 8, 9, 10, 11]
        weights = {p: 1.0 for p in phys_ids}
        plan = build_phys_core_job_table(
            phys_ids, weights, full_jobs=400, tail_jobs=20, tail_weight=0.5
        )
        raw = pack_control_tail(plan)
        self.assertEqual(len(raw), CTRL_TAIL_BYTES)

        mode = struct.unpack_from("<I", raw, CTRL_HDR_OFFSET)[0]
        self.assertEqual(mode, MODE_PHYS_TABLE)
        # Regardless of how STARS permutes logical GetBlockIdx() -> physId,
        # each physical core looks up its own hdr[1+physId] and table[physId*256].
        recovered = []
        ws_slots = set()
        for p in reversed(phys_ids):
            packed = struct.unpack_from("<I", raw, CTRL_HDR_OFFSET + 4 * (1 + p))[0]
            ws_idx, cnt = unpack_core_header(packed)
            ws_slots.add(ws_idx)
            base = CTRL_TABLE_OFFSET + p * MAX_JOBS_PER_CORE * 4
            jobs = [struct.unpack_from("<I", raw, base + 4 * k)[0] for k in range(cnt)]
            self.assertEqual(tuple(jobs), plan.jobs_by_phys[p])
            recovered.extend(jobs)
        self.assertEqual(ws_slots, set(range(len(phys_ids))))
        self.assertEqual(sorted(recovered), list(range(420)))

    def test_subdie_rotation_guard_falls_back_to_uniform(self) -> None:
        pass1 = list(range(20))
        pass2 = list(range(4, 24))  # Simulated vNPU sub-die rotation across launches
        self.assertFalse(check_phys_id_stability([pass1, pass2], expected_cores=20))
        self.assertTrue(check_phys_id_stability([pass1, list(reversed(pass1))], expected_cores=20))

        plan = build_phys_core_job_table(
            pass1, {p: 1.0 for p in pass1}, full_jobs=400, phys_stable=False
        )
        self.assertEqual(plan.mode, MODE_UNIFORM)
        raw = pack_control_tail(plan)
        self.assertEqual(struct.unpack_from("<I", raw, CTRL_HDR_OFFSET)[0], MODE_UNIFORM)

    def test_unstable_physical_ids_keep_calibration_enabled(self) -> None:
        for requested, fallback in (
            (MODE_UNIFORM, MODE_UNIFORM),
            (MODE_PHYS_TABLE, MODE_UNIFORM),
            (_pcs.MODE_CAL_UNIFORM, _pcs.MODE_CAL_UNIFORM),
            (_pcs.MODE_CAL_PHYS_TABLE, _pcs.MODE_CAL_UNIFORM),
        ):
            with self.subTest(requested=requested):
                plan = build_phys_core_job_table(
                    [31, 3], {31: 1.0, 3: 1.0}, 128, phys_stable=False, mode=requested
                )
                self.assertEqual(plan.mode, fallback)
                self.assertFalse(plan.jobs_by_phys)
                self.assertEqual(
                    pack_control_tail(plan), bytes([fallback]) + bytes(CTRL_TAIL_BYTES - 1)
                )

    def test_invalid_or_extreme_inputs(self) -> None:
        ids = [31, 3]
        for bad in (0.0, -1.0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                build_phys_core_job_table(ids, {31: bad, 3: 1.0}, 1)
            with self.assertRaises(ValueError):
                estimate_weights_from_cycles({31: 1.0}, {31: bad})
        for full, tail in ((-1, 2), (2, -1), (0xFFFFFFFF, 2), (513, 0)):
            with self.assertRaises(ValueError):
                build_phys_core_job_table(ids, {31: 1.0, 3: 1.0}, full, tail)
        for bad_ids in ([3, 3], [32], [-1], []):
            with self.assertRaises(ValueError):
                build_phys_core_job_table(bad_ids, {31: 1.0, 3: 1.0}, 1)
        with self.assertRaises(ValueError):
            build_phys_core_job_table(ids, {31: 1.0, 3: 1.0}, 1, 2, math.nan)
        plan = build_phys_core_job_table(ids, {31: 1e-310, 3: 1e-310}, 512)
        self.assertEqual([len(plan.jobs_by_phys[i]) for i in ids], [256, 256])

    @unittest.skipUnless(shutil.which("c++"), "requires a C++17 compiler")
    def test_cpp_sparse_ids_and_binary_parity(self) -> None:
        # Compile the public host header with no CANN or PyTorch dependencies.
        # The fixture also exercises a reused control tail and invalid job counts.
        with tempfile.TemporaryDirectory() as temp:
            exe = Path(temp) / "phys_sched"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    str(_ROOT / "csrc/ascend910/flash_attn_npu_4"),
                    str(Path(__file__).with_name("phys_core_sched_host.cpp")),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            actual = subprocess.check_output([str(exe)])
        ids = [31, 3]
        expected = build_phys_core_job_table(ids, {31: 0.8, 3: 1.2}, 200, 11, 0.5)
        self.assertEqual(actual, pack_control_tail(expected))


if __name__ == "__main__":
    unittest.main()
