# Copyright (c) 2026, Minghua Shen.

"""Exercise ATK card selection without an NPU or generated case files."""

import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class TestIdleDevices(unittest.TestCase):
    def test_health_and_idle_checks(self):
        for version in ("fa2", "fa3", "fa4"):
            runner = Path(__file__).resolve().parents[1] / version / "runner" / "auto_run.py"
            with patch.dict(sys.modules, specs=SimpleNamespace(REPORT=None, RUNNER=None)):
                idle_devices = runpy.run_path(str(runner))["idle_devices"]
            for legacy in (True, False):
                with self.subTest(version=version, legacy=legacy):
                    rows = []
                    for device, health in enumerate(
                        ["OK", "Warning", "Alarm", "Critical", "Unknown", "", "Warning", "OK"]
                    ):
                        util = 50 if device == 6 else 0
                        if legacy:
                            rows.append(f"| {device}  910B | {health} | 60 |")
                            rows.append(f"| 0      | 0000:1A:00.0 | {util}  0 / 0 |")
                        else:
                            rows.append(f"| {device} | Ascend 950 | {health} | 60 |")
                            rows.append(f"|   |     | 0000:1A:00.0 | {util}  0 / 0 |")
                    # Card 7 has no explicit confirmation that it is process-free.
                    rows.extend(f"| No running processes found in NPU {i} |" for i in range(7))
                    self.assertEqual(idle_devices("\n".join(rows)), [0, 1, 4])
