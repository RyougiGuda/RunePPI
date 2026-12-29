"""Offline tests for the shortlist and packed pair order."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluation.metrics import pack
from screen import endpoints, main, select
from evaluation.utils import REFERENCE


class ShortlistTest(unittest.TestCase):
    def test_endpoints(self):
        for n in (2, 7, 29):
            ids = np.arange(n * (n - 1) // 2, dtype=np.int64)
            pairs = np.column_stack(endpoints(n, ids))
            np.testing.assert_array_equal(pack(n, pairs), ids)
            np.testing.assert_array_equal(pairs.T, np.triu_indices(n, 1))

    def test_eligibility_and_ties(self):
        values = np.array([0., 4., 9., 3., 3., 3.], dtype=np.float32)
        blocked = np.array([2], dtype=np.int64)
        ids, width = select(values.copy(), blocked, 3)
        np.testing.assert_array_equal(ids, [1, 3, 4])
        self.assertEqual(width, 3)
        with self.assertRaises(ValueError):
            select(values.copy(), blocked, 6)

    def test_mismatched_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fasta = root / "two.fasta"
            fasta.write_text(">A\nAC\n>B\nDE\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                main(["--fasta", str(fasta), "--model-dir", tmp, "--checkpoint", str(fasta),
                      "--top", "1", "--out", str(root / "out"), "--device", "cpu",
                      "--verify-checkpoint", next(iter(REFERENCE["checkpoints"]))])
            self.assertFalse((root / "out").exists())

    @unittest.skipUnless(os.environ.get("TINY_ESM") == "1", "Set TINY_ESM=1 for local ESM test")
    def test_screen_and_evaluate_offline(self):
        """Temporary random weights exercise both CLIs without downloading assets."""
        import torch
        from examples.demo import run

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo"
            with contextlib.redirect_stdout(io.StringIO()):
                run(path)
            out = path / "screen"
            with (out / "shortlist.tsv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual(len(rows), 5)
            self.assertEqual({r["protein_a"] + r["protein_b"] for r in rows},
                             {"ac", "ad", "bc", "bd", "cd"})
            scores = [float(r["score"]) for r in rows]
            self.assertEqual(scores, sorted(scores, reverse=True))
            report = path / "report.json"
            summary = json.loads(report.read_text(encoding="utf-8"))["common"]
            self.assertEqual((summary["candidates"], summary["positives"]), (5, 1))


if __name__ == '__main__':
    unittest.main()
