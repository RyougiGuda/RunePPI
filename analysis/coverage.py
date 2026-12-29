"""Measure protein coverage and endpoint concentration in a global shortlist (Table 2)."""
import argparse
import csv
import json
from math import isqrt
from pathlib import Path

import numpy as np

from evaluation.evaluate import check_panel
from evaluation.metrics import pack
from evaluation.utils import check, sha, write_json
from screen import endpoints, select


def coverage(scores, data, k):
    """Compute coverage for a deterministic list and expected recovery at its tie boundary."""
    n = (1 + isqrt(1 + 8 * scores.size)) // 2
    check(n >= 2 and scores.shape == (n * (n - 1) // 2,), "Invalid packed score vector")
    check(scores.dtype in (np.float32, np.float64) and np.isfinite(scores).all(),
          "Expected finite float32 or float64 scores")
    positives = pack(n, data["pairs"])
    blocked = pack(n, data["blocked"])
    check(not np.intersect1d(positives, blocked, assume_unique=True).size,
          "A positive is also blocked")
    ids, width = select(np.array(scores, copy=True), blocked, k)
    left, right = endpoints(n, ids)
    counts = np.bincount(np.concatenate((left, right)), minlength=n)
    head = (n + 99) // 100
    high = int(np.sort(counts)[-head:].sum())
    unique = int(np.count_nonzero(counts))
    cut = scores[ids[-1]]
    slots = int(np.count_nonzero(scores[ids] == cut))
    pos = scores[positives]
    hits = int(np.count_nonzero(pos > cut)) + np.count_nonzero(pos == cut) * slots / width
    return dict(proteins=n, candidates=scores.size - len(blocked), top=k,
                unique_proteins=unique, coverage_pct=100 * unique / n,
                top_one_pct_proteins=head, top_one_pct_endpoints=high,
                endpoint_share_pct=100 * high / (2 * k), expected_hits=float(hits),
                tied_at_cutoff=width, tie_slots=slots)


def reference_rows():
    path = Path(__file__).resolve().parents[1] / "results" / "human_coverage_by_run.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {r["model"]: r for r in csv.DictReader(stream)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="Packed, unmasked .npy scores")
    parser.add_argument("--labels", type=Path, required=True, help="NPZ with pairs and blocked")
    parser.add_argument("--top", type=int, default=100_000)
    parser.add_argument("--out", type=Path, help="New JSON report (default: print only)")
    parser.add_argument("--reference", choices=reference_rows(),
                        help="Verify the exact archived scores, human panel and Table 2 result")
    args = parser.parse_args(argv)
    digest = sha(args.scores)
    with np.load(args.labels, allow_pickle=False) as data:
        if args.reference:
            row = reference_rows()[args.reference]
            check(args.top == 100_000, "Reference requires --top 100000")
            check(digest == row["score_sha256"], "Archived score fingerprint mismatch")
            check_panel(data, "human")
        scores = np.load(args.scores, mmap_mode="r", allow_pickle=False)
        result = coverage(scores, data, args.top)
    if args.reference:
        check(result["unique_proteins"] == int(row["unique_proteins"])
              and result["top_one_pct_endpoints"] == int(row["top_204_endpoints"])
              and abs(result["expected_hits"] - float(row["hits_at_100k"])) < 1e-6,
              "Coverage or hit count differs from Table 2")
    result.update(reference=args.reference, scores_sha256=digest, labels_sha256=sha(args.labels))
    if args.out:
        write_json(args.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
