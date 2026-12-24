"""Offline tests for the shortlist and packed pair order."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluation.metrics import pack
from screen import endpoints, main, select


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

    @unittest.skipUnless(os.environ.get("TINY_ESM") == "1", "Set TINY_ESM=1 for local ESM test")
    def test_screen_and_evaluate_offline(self):
        """Temporary random weights exercise both CLIs without downloading assets."""
        import torch
        from transformers import EsmConfig, EsmModel, EsmTokenizer
        from training.model import Retriever, PureQK
        from evaluation.evaluate import main as evaluate

        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            path = Path(tmp)
            torch.manual_seed(42)
            vocab = path / "vocab.txt"
            vocab.write_text("<cls>\n<pad>\n<eos>\n<unk>\nA\nC\nD\nE\n<mask>\n", encoding="ascii")
            EsmTokenizer(vocab_file=str(vocab)).save_pretrained(path)
            # Keep the checkpoint's required output width but use only one layer.
            config = EsmConfig(vocab_size=9, hidden_size=1280, num_attention_heads=20,
                               num_hidden_layers=1, intermediate_size=32, pad_token_id=1,
                               mask_token_id=8, token_dropout=False, use_cache=False)
            config.save_pretrained(path)
            net = Retriever(EsmModel(config, add_pooling_layer=False))
            head = PureQK(1280)
            checkpoint = path / "synthetic.pt"
            torch.save(dict(dataset="dscript", arm="g2", seed=42, step=0,
                            model=net.state_dict(), metric=head.state_dict()), checkpoint)
            fasta = path / "tiny.fasta"
            fasta.write_text(">a\nAC\n>b\nCD\n>c\nDE\n>d\nEA\n", encoding="ascii")
            labels = path / "pairs.npz"
            np.savez(labels, blocked=np.array([[0, 1]], dtype=np.int64),
                     pairs=np.array([[1, 3]], dtype=np.int64))
            out = path / "out"
            args = ["screen.py", "--checkpoint", str(checkpoint), "--model-dir", str(path),
                    "--fasta", str(fasta), "--exclude", str(labels), "--top", "5",
                    "--device", "cpu", "--out", str(out)]
            with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()):
                main()
            with (out / "shortlist.tsv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual(len(rows), 5)
            self.assertEqual({r["protein_a"] + r["protein_b"] for r in rows},
                             {"ac", "ad", "bc", "bd", "cd"})
            scores = [float(r["score"]) for r in rows]
            self.assertEqual(scores, sorted(scores, reverse=True))
            report = path / "report.json"
            args = ["evaluate", "--scores", str(out / "scores.npy"), "--labels", str(labels),
                    "--out", str(report), "--target", "1"]
            with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()):
                evaluate()
            summary = json.loads(report.read_text(encoding="utf-8"))["common"]
            self.assertEqual((summary["candidates"], summary["positives"]), (5, 1))


if __name__ == '__main__':
    unittest.main()
