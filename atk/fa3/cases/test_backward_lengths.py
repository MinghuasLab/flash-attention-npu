# Copyright (c) 2026, Minghua Shen.

import unittest
from unittest.mock import patch

from specs import SPACE, generate, validate


class TestBackwardLengths(unittest.TestCase):
    def test_empty_sequences_are_forward_only(self):
        with patch.dict(SPACE, seed=796979369):
            cases = generate("varlen", cores=20)
        self.assertTrue(any(case["backward"] for case in cases))
        fields = ("q_lengths", "k_lengths", "seqused_q", "seqused_k")
        for key in fields:
            with self.subTest(key=key):
                # Isolate one empty sequence in an otherwise nonempty batch.
                empty = [
                    case
                    for case in cases
                    if 0 in (case[key] or [])
                    and sum(case[key]) > 0
                    and all(0 not in (case[k] or []) for k in fields if k != key)
                ]
                self.assertTrue(empty)
                self.assertTrue(all(not case["backward"] for case in empty))
                with self.assertRaises(AssertionError):
                    validate(dict(empty[0], backward=True), cores=20)
