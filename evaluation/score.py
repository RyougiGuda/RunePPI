"""Score an ordered sequence catalog with a RunePPI or ablation checkpoint."""
import argparse
import gzip
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import torch

from .utils import REFERENCE, check, sha, write_json


def read_fasta(path):
    """Preserve file order. All evaluation indices refer to this order."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    sequences, names = [], set()
    chunks = None
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if chunks is not None:
                    sequences.append("".join(chunks))
                fields = line[1:].split()
                check(fields and fields[0] not in names, "Empty or duplicate FASTA identifier")
                names.add(fields[0])
                chunks = []
            else:
                check(chunks is not None, "Missing FASTA header")
                chunks.append(line.upper())
    if chunks is not None:
        sequences.append("".join(chunks))
    check(len(sequences) >= 2 and all(re.fullmatch("[A-Z]+", s) for s in sequences),
          "Expected at least two nonempty protein sequences")
    check(len(set(sequences)) == len(sequences), "Use a catalog deduplicated by full sequence")
    return sequences


def checkpoint_digest(checkpoint, model_dir, reference=None):
    """Check the original files before loading any archived model."""
    digest = sha(checkpoint)
    if reference:
        from training.data import verify_model

        ref = REFERENCE["checkpoints"][reference]
        check(digest == ref["checkpoint_sha256"], "Checkpoint fingerprint mismatch")
        verify_model(model_dir, include_pretrained_weights=False)
    return digest


def load(checkpoint, model_dir, device="cuda:0", reference=None):
    """Load a best-step checkpoint from the training package."""
    from transformers import EsmConfig, EsmModel
    from training.model import Retriever, make_metric

    device = torch.device(device)
    check(device.type in ("cpu", "cuda"), "Choose a CPU or CUDA device")
    if device.type == "cuda":
        with torch.cuda.device(device):
            check(torch.cuda.is_bf16_supported(), "A BF16-capable GPU is required")
        torch.backends.cuda.matmul.allow_tf32 = False
    cfg = EsmConfig.from_pretrained(model_dir, local_files_only=True)
    cfg.use_cache = False
    check(cfg.hidden_size == 1280, "Expected ESM-2 650M")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = {k: state[k] for k in ("dataset", "arm", "seed", "step")}
    if reference:
        ref = REFERENCE["checkpoints"][reference]
        check(all(identity[k] == ref[k] for k in identity), "Checkpoint metadata mismatch")
    check(identity["arm"] in ("g2", "cosine", "supervised_only", "random_weak"),
          "Unrecognized checkpoint arm")
    model = Retriever(EsmModel(cfg, add_pooling_layer=False)).float()
    head = make_metric(cfg.hidden_size, identity["arm"])
    model.load_state_dict(state["model"], strict=True)
    head.load_state_dict(state["metric"], strict=True)
    check(head.logit_bias.item() == 0, "Expected a zero logit bias")
    return SimpleNamespace(model=model.to(device).eval(), head=head.to(device).eval(),
                           device=device, model_dir=model_dir, identity=identity)


@torch.inference_mode()
def vectors(net, sequences, tag="catalog"):
    from training.data import tokens_for
    from training.model import encode_catalog

    check(len(sequences) > 0, "Empty catalog")
    tok = tokens_for(sequences, net.model_dir)
    check(tok["max_residues"] == 1024 and len(tok["tokens"]) == len(sequences)
          and all(len(t) == min(1024, len(s)) + 2 for t, s in zip(tok["tokens"], sequences)),
          "Unexpected token lengths")
    z = encode_catalog(net.model, tok, range(len(sequences)), net.device, tag=tag)
    check(z.shape == (len(sequences), net.model.backbone.config.hidden_size)
          and torch.isfinite(z).all().item(), "Invalid embeddings")
    return net.head.index_vectors(z.to(net.device))


@torch.inference_mode()
def score_packed(q, k):
    """Compute the strict upper triangle in row-major order, before exclusions."""
    check(q.shape == k.shape and q.ndim == 2, "Mismatched index matrices")
    n = len(q)
    scores = np.empty(n * (n - 1) // 2, dtype=np.float32)
    first = 0
    for start in range(0, n - 1, 512):
        end = min(start + 512, n - 1)
        block = (q[start:end] @ k[start + 1:].T).float().cpu().numpy()
        for i in range(start, end):
            row = block[i - start, i - start:]
            scores[first:first + len(row)] = row
            first += len(row)
    check(first == scores.size and np.isfinite(scores).all(), "Invalid packed scores")
    return scores


def score_all(net, sequences, tag="catalog"):
    return score_packed(*vectors(net, sequences, tag))


@torch.inference_mode()
def score_pairs(net, sequences, pairs, gold=False):
    """Preserve the order and multiplicities of the labeled pair table."""
    check(pairs.dtype.kind in "iu" and pairs.ndim == 2 and pairs.shape[1] == 2
          and pairs.size and pairs.min() >= 0 and pairs.max() < len(sequences),
          "Expected a nonempty two-column array of sequence indices")
    ids = np.arange(len(sequences)) if gold else np.unique(pairs)
    q, k = vectors(net, [sequences[i] for i in ids], "pairs")
    index = np.searchsorted(ids, pairs)
    batch = 2048 if gold else 4096
    scores = np.empty(len(pairs), dtype=np.float32)
    for i in range(0, len(pairs), batch):
        a, b = torch.as_tensor(index[i:i + batch], device=net.device).T
        raw = (q[a] * k[b]).sum(-1)
        scores[i:i + len(a)] = (net.head.logit(raw) if gold else raw).float().cpu().numpy()
    check(np.isfinite(scores).all(), "Nonfinite classification scores")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New .npy file")
    parser.add_argument("--pairs", type=Path, help="Optional classification .npz containing pairs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--verify-checkpoint", choices=REFERENCE["checkpoints"],
                        help="Require the exact archived checkpoint for this internal run ID")
    args = parser.parse_args()
    stamp = args.out.with_suffix(".json")
    check(args.out.suffix == ".npy" and not args.out.exists() and not stamp.exists(),
          "Provide an unused .npy output and .json sidecar path")
    digest = checkpoint_digest(args.checkpoint, args.model_dir, args.verify_checkpoint)
    sequences = read_fasta(args.fasta)
    net = load(args.checkpoint, args.model_dir, args.device, args.verify_checkpoint)
    metadata = dict(net.identity, checkpoint_sha256=digest, fasta_sha256=sha(args.fasta),
                    proteins=len(sequences), torch=str(torch.__version__), device=args.device)
    if args.pairs:
        with np.load(args.pairs, allow_pickle=False) as source:
            pairs = source["pairs"]
        scores = score_pairs(net, sequences, pairs, net.identity["dataset"] == "gold")
        metadata.update(mode="classification", pairs_sha256=sha(args.pairs))
    else:
        scores = score_all(net, sequences)
        metadata.update(mode="retrieval")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        np.save(stream, scores, allow_pickle=False)
    write_json(stamp, dict(metadata, scores_sha256=sha(args.out), pairs=len(scores)))


if __name__ == "__main__":
    main()
