# Copyright (c) 2026, Minghua Shen.

import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class TestFA4Lengths(unittest.TestCase):
    def test_empty_sequences_are_forward_only(self):
        # Load FA4 independently of the other runners' modules named specs.
        root = Path(__file__).resolve().parents[1]
        specs = SimpleNamespace(**runpy.run_path(str(root / "cases" / "specs.py")))
        with patch.dict(sys.modules, specs=specs, torch=SimpleNamespace()):
            execute = runpy.run_path(str(root / "runner" / "execution.py"))["execute"]

        specs.SPACE["seed"] = 796980017
        for api in ("fixed", "varlen", "scheduler"):
            with self.subTest(api=api):
                cases = specs.generate(api, cores=20)
                empty = [s for s in cases if 0 in s["q_lengths"] or 0 in s["k_lengths"]]
                self.assertTrue(empty)
                self.assertTrue(all(not s["backward"] for s in empty))
                invalid = dict(empty[0], backward=True)
                with self.assertRaises(AssertionError):
                    specs.validate(invalid, cores=20)
                with self.assertRaisesRegex(ValueError, "forward-only"):
                    execute({"spec": invalid})
