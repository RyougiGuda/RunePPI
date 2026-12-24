"""Additional offline tests for the scoring and classification dependencies."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from training.data import verify_model
from training.model import PureQK, Cosine
from .utils import sha
from .evaluate import classification
from .score import score_packed, score_pairs, read_fasta


class TestScore(unittest.TestCase):
    def test_inference_checks_tokenizer_and_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "vocab.txt").write_bytes(b"A\nB\n")
            (root / "config.json").write_bytes(b"{}")
            hashes = {p.name: sha(p) for p in root.iterdir()}
            hashes["model.safetensors"] = "0" * 64
            with patch("training.data.MODEL_FILES", hashes):
                verify_model(root, include_pretrained_weights=False)
                with self.assertRaises(FileNotFoundError):
                    verify_model(root)
                (root / "vocab.txt").write_bytes(b"B\nA\n")
                with self.assertRaisesRegex(ValueError, "vocab.txt"):
                    verify_model(root, include_pretrained_weights=False)

    def test_packed_blocks(self):
        z = torch.randn(528, 7, generator=torch.Generator().manual_seed(12))
        for metric in (PureQK(7), Cosine(7)):
            q, k = metric.index_vectors(z)
            packed = score_packed(q, k)
            expected = (q @ k.T).detach().numpy()[np.triu_indices(len(z), 1)]
            np.testing.assert_allclose(packed, expected, atol=2e-5, rtol=2e-6)

    def test_classification(self):
        values = np.array([10.0, 7.0, 7.0, -1.0])
        data = dict(labels=np.array([1, 1, 0, 0]), entity_new=np.array([1, 0, 0, 1], bool))
        out = classification(values, data)
        self.assertAlmostEqual(out["common"]["AP"], 5 / 6)
        self.assertAlmostEqual(out["common"]["AUROC"], 7 / 8)
        self.assertEqual(out["entity_new"]["AP"], 1.0)

    def test_pairs_keep_rows(self):
        net = SimpleNamespace(device="cpu", head=PureQK(1))
        seq = ["AA", "CC", "DD", "EE"]
        pairs = np.array([[3, 0], [0, 1], [3, 0]])
        with patch("evaluation.score.vectors") as vectors:
            vectors.return_value = net.head.index_vectors(torch.tensor([[0.], [1.], [3.]]))
            np.testing.assert_allclose(score_pairs(net, seq, pairs), [-9, -1, -9], atol=1e-5)
            vectors.assert_called_once_with(net, ["AA", "CC", "EE"], "pairs")
            vectors.return_value = net.head.index_vectors(torch.arange(4.).reshape(-1, 1))
            np.testing.assert_allclose(score_pairs(net, seq, pairs, gold=True),
                                       [-90, -10, -90], atol=1e-5)

    def test_fasta(self):
        with tempfile.TemporaryDirectory() as directory:
            f = Path(directory) / "test.fasta"
            f.write_text(">b\nac\nD\n>a\nF\n", encoding="ascii")
            self.assertEqual(read_fasta(f), ["ACD", "F"])
            f.write_text(">b\nAC\n>a\nAC\n", encoding="ascii")
            with self.assertRaises(ValueError):
                read_fasta(f)
