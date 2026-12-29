"""Run screening and evaluation on four artificial sequences with random weights."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluation.evaluate import main as evaluate
from screen import main as screen


def make_checkpoint(path):
    import torch
    from transformers import EsmConfig, EsmModel, EsmTokenizer
    from training.model import PureQK, Retriever

    vocab = path / "vocab.txt"
    vocab.write_text("<cls>\n<pad>\n<eos>\n<unk>\nA\nC\nD\nE\n<mask>\n", encoding="ascii")
    EsmTokenizer(vocab_file=str(vocab)).save_pretrained(path)
    # Keep the required output width but use only one layer.
    config = EsmConfig(vocab_size=9, hidden_size=1280, num_attention_heads=20,
                       num_hidden_layers=1, intermediate_size=32, pad_token_id=1,
                       mask_token_id=8, token_dropout=False, use_cache=False)
    config.save_pretrained(path)
    net = Retriever(EsmModel(config, add_pooling_layer=False))
    head = PureQK(1280)
    checkpoint = path / "synthetic.pt"
    torch.save(dict(dataset="synthetic", arm="g2", seed=42, step=0,
                    model=net.state_dict(), metric=head.state_dict()), checkpoint)
    return checkpoint


def run(out):
    import torch

    out.mkdir(parents=True, exist_ok=False)
    fasta = out / "tiny.fasta"
    fasta.write_text(">a\nAC\n>b\nCD\n>c\nDE\n>d\nEA\n", encoding="ascii")
    labels = out / "pairs.npz"
    np.savez(labels, blocked=np.array([[0, 1]], dtype=np.int64),
             pairs=np.array([[1, 3]], dtype=np.int64))
    print("Synthetic CPU demonstration with random weights. Scores have no biological interpretation.")
    with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        checkpoint = make_checkpoint(Path(tmp))
        screen(["--checkpoint", str(checkpoint), "--model-dir", tmp, "--fasta", str(fasta),
                "--exclude", str(labels), "--top", "5", "--device", "cpu",
                "--out", str(out / "screen")])
    evaluate(["--scores", str(out / "screen" / "scores.npy"), "--labels", str(labels),
              "--target", "1", "--out", str(out / "report.json")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for the demo")
    run(parser.parse_args().out)
