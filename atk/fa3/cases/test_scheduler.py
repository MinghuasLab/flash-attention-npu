# Copyright (c) 2026, Minghua Shen.

import unittest
from unittest.mock import patch

from specs import SPACE, generate


class TestSchedulerSampling(unittest.TestCase):
    def test_scheduler_excludes_append(self):
        # The first append slot (case 16) used to exhaust every retry.
        with patch.dict(SPACE, seed=796979369):
            cases = generate("scheduler", cores=20)
        self.assertEqual(len(cases), SPACE["case_counts"]["scheduler"])
        for case in cases:
            with self.subTest(case_id=case["id"]):
                self.assertTrue(case["metadata"])
                self.assertFalse(case["append"])
                self.assertEqual(case["new_length"], 0)
                self.assertEqual(case["old_lengths"], [])
