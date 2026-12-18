# Copyright (c) 2026, Minghua Shen.

import unittest
from unittest.mock import patch

from specs import APIS, SPACE, generate


class TestSchedulerSampling(unittest.TestCase):
    def test_metadata_is_covered_by_kvcache_without_append(self):
        self.assertNotIn("scheduler", SPACE["case_counts"])
        self.assertNotIn("scheduler", APIS)
        with patch.dict(SPACE, seed=796979369):
            cases = generate("kvcache", cores=20)
        metadata_cases = [case for case in cases if case["metadata"]]
        self.assertTrue(metadata_cases)
        for case in metadata_cases:
            with self.subTest(case_id=case["id"]):
                self.assertTrue(case["metadata"])
                self.assertFalse(case["append"])
                self.assertEqual(case["new_length"], 0)
                self.assertEqual(case["old_lengths"], [])
