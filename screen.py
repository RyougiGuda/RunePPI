"""Rank all distinct protein pairs in a FASTA file with a local RunePPI checkpoint."""
import argparse
import csv
import gzip
import os
import time
from pathlib import Path

import numpy as np

from evaluation.metrics import pack
from evaluation.utils import REFERENCE, check, sha, write_json


def select(scores, blocked, count):
    """Select by descending score, then ascending packed pair ID, on a private buffer."""
    check(scores.ndim == 1 and scores.dtype.kind == 'f' and scores.flags.writeable,
          'Expected a writable vector of floating-point scores')
    check(0 < count <= scores.size - len(blocked), 'Budget exceeds eligible pairs or is zero')
    scores[blocked] = -np.inf
    cut = np.partition(scores, -count)[-count]
    check(np.isfinite(cut), 'Invalid cutoff')
    above = np.flatnonzero(scores > cut)
    tied = np.flatnonzero(scores == cut)
    ids = np.concatenate([above, tied[:count - len(above)]])
    check(len(ids) == count, 'Failed to fill budget')
    return ids[np.lexsort((ids, -scores[ids]))], len(tied)


def endpoints(n, ids):
    rows = np.arange(n, dtype=np.int64)
    start = rows * (2 * n - rows - 1) // 2
    i = np.searchsorted(start, ids, side='right') - 1
    return i, i + 1 + (ids - start[i])


def save(path, values):
    with path.open('xb') as fh:
        np.save(fh, values, allow_pickle=False)
        fh.flush()
        os.fsync(fh.fileno())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fasta', type=Path, required=True, help='Ordered FASTA or FASTA.gz catalog')
    parser.add_argument('--checkpoint', type=Path, required=True, help='Selected best-step-*.pt')
    parser.add_argument('--model-dir', type=Path, required=True, help='Local ESM-2 config and tokenizer')
    parser.add_argument('--verify-checkpoint', choices=REFERENCE['checkpoints'],
                        help='Require the exact archived checkpoint and ESM-2 configuration')
    parser.add_argument('--out', type=Path, required=True, help='New output folder')
    parser.add_argument('--exclude', type=Path, help='NPZ file with a sorted int64 blocked array')
    parser.add_argument('--top', type=int, default=100_000)
    parser.add_argument('--device', choices=['cpu', 'cuda:0'], default='cuda:0')
    args = parser.parse_args(argv)

    import torch
    from evaluation.score import checkpoint_digest, load, read_fasta, vectors, score_packed

    sequences = read_fasta(args.fasta)
    opener = gzip.open if args.fasta.suffix == '.gz' else open
    with opener(args.fasta, 'rt', encoding='utf-8-sig') as stream:
        names = [s.strip()[1:].split()[0] for s in stream if s.lstrip().startswith('>')]
    n = len(sequences)
    check(n == len(names), 'Catalog length mismatch')
    total = n * (n - 1) // 2
    blocked = np.empty(0, dtype=np.int64)
    if args.exclude:
        with np.load(args.exclude, allow_pickle=False) as source:
            blocked = pack(n, source['blocked'])
    check(0 < args.top <= total - len(blocked), 'Set --top between 1 and the eligible pair count')
    check(not args.out.exists(), 'Choose a new output directory')
    digest = checkpoint_digest(args.checkpoint, args.model_dir, args.verify_checkpoint)
    args.out.mkdir(parents=True, exist_ok=False)
    gpu = args.device.startswith('cuda')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    if gpu:
        torch.cuda.init()
        torch.backends.cuda.matmul.allow_tf32 = False

    def mark():
        if gpu:
            torch.cuda.synchronize()
        return time.perf_counter()

    with torch.inference_mode():
        t0 = mark()
        net = load(args.checkpoint, args.model_dir, args.device, args.verify_checkpoint)
        t1 = mark()
        q, k = vectors(net, sequences)
        t2 = mark()
        scores = score_packed(q, k)
        score_file = args.out / 'scores.npy'
        save(score_file, scores)
        del scores
        t3 = mark()
        private = np.load(score_file, allow_pickle=False)
        ids, width = select(private, blocked, args.top)
        shortlist = np.empty(len(ids), dtype=[('pair_id', '<i8'), ('score', '<f4')])
        shortlist['pair_id'], shortlist['score'] = ids, private[ids]
        save(args.out / 'shortlist.npy', shortlist)
        t4 = mark()

    left, right = endpoints(n, ids)
    with (args.out / 'shortlist.tsv').open('x', encoding='utf-8', newline='') as fp:
        writer = csv.writer(fp, delimiter='\t', lineterminator='\n')
        writer.writerow(['rank', 'protein_a', 'protein_b', 'score'])
        for rank, (a, b, value) in enumerate(zip(left, right, shortlist['score']), 1):
            writer.writerow([rank, names[a], names[b], float(value)])
    write_json(args.out / 'scores.json', dict(
        net.identity, mode='retrieval', fasta_sha256=sha(args.fasta),
        checkpoint_sha256=digest, scores_sha256=sha(score_file),
        proteins=n, pairs=total, torch=str(torch.__version__), device=args.device))
    write_json(args.out / 'screen.json', dict(
        proteins=n, candidates=total-len(blocked), top=args.top, ties_at_cutoff=width,
        blocked_pairs=len(blocked), exclude_sha256=sha(args.exclude) if args.exclude else None,
        device=torch.cuda.get_device_name(0) if gpu else 'cpu',
        seconds=dict(load=t1-t0, encode=t2-t1, score_and_write=t3-t2,
                     postprocess=t4-t3, total=t4-t0)))
    print(args.out / 'shortlist.tsv')


if __name__ == '__main__':
    main()
