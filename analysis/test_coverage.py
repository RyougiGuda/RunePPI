import unittest

import numpy as np

from .coverage import coverage


class CoverageTest(unittest.TestCase):
    def test_coverage_with_partial_tie_and_exclusion(self):
        scores = np.array([99., 6., 4., 4., 4., 1.], dtype=np.float32)
        scores.flags.writeable = False
        panel = dict(pairs=np.array([[0, 2], [1, 2]], dtype=np.int64),
                     blocked=np.array([[0, 1]], dtype=np.int64))
        result = coverage(scores, panel, 2)
        # Packed indices 1 and 2 correspond to (0, 2) and (0, 3).
        self.assertEqual(result["unique_proteins"], 3)
        self.assertEqual(result["coverage_pct"], 75)
        self.assertEqual(result["endpoint_share_pct"], 50)
        self.assertEqual(result["tied_at_cutoff"], 3)
        self.assertEqual(result["tie_slots"], 1)
        self.assertAlmostEqual(result["expected_hits"], 1 + 1/3)
        self.assertEqual(scores[0], 99)

    def test_round_up_and_validate(self):
        empty = np.empty((0, 2), dtype=np.int64)
        panel = dict(pairs=empty, blocked=empty)
        scores = np.arange(5050, dtype=np.float64)
        self.assertEqual(coverage(scores, panel, 1)["top_one_pct_proteins"], 2)
        with self.assertRaises(ValueError):
            coverage(scores[:-1], panel, 1)
        with self.assertRaises(ValueError):
            coverage(scores, panel, 5051)
        edge = np.array([[0, 1]], dtype=np.int64)
        with self.assertRaises(ValueError):
            coverage(scores, dict(pairs=edge, blocked=edge), 1)
        scores[0] = np.nan
        with self.assertRaises(ValueError):
            coverage(scores, panel, 1)
