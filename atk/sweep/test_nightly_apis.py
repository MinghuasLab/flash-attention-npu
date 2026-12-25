# Copyright (c) 2026, Minghua Shen.

"""Check Nightly API selection and seed stability without an NPU."""

import os
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


class TestNightlyAPIs(unittest.TestCase):
    def test_fa2_nonpacked_cases_are_unchanged(self):
        specs = Path(__file__).resolve().parents[1] / "fa2" / "cases" / "specs.py"
        with patch.dict(os.environ, FLASH_ATTN_SKIP_PACKED="0"):
            local = runpy.run_path(str(specs))
        with patch.dict(os.environ, FLASH_ATTN_SKIP_PACKED="1"):
            nightly = runpy.run_path(str(specs))

        packed = {"qkvpacked", "kvpacked", "varlen_qkvpacked", "varlen_kvpacked"}
        self.assertEqual(set(local["APIS"]) - set(nightly["APIS"]), packed)
        self.assertEqual(set(nightly["APIS"]), {"fixed", "varlen", "kvcache", "scheduler"})
        self.assertEqual(set(nightly["SPACE"]["case_counts"]), set(nightly["APIS"]))
        for api in nightly["APIS"]:
            with self.subTest(api=api):
                self.assertEqual(nightly["generate"](api, 20), local["generate"](api, 20))
