"""Evaluate a packed screening vector or scores in labeled-pair order."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import metrics as m
from .utils import REFERENCE, check, sha, write_json


def check_panel(data, panel):
    """Check canonical arrays independent of NPZ container metadata."""
    reference = REFERENCE["panels"][panel]
    for key in ("pairs", "blocked", "keep", "distant"):
        field = key + "_sha256"
        if field in reference:
            value = data[key]
            check(value.dtype == (np.bool_ if key in ("keep", "distant") else np.int64),
                  "Invalid dtype for " + key)
            check(hashlib.sha256(value.tobytes()).hexdigest() == reference[field],
                  "Reference mismatch for " + key)
    return reference


def retrieval(scores, data, panel=None, target=None, details=None):
    """Rank on the full candidate graph and optional independently masked subsets."""
    reference = check_panel(data, panel) if panel else None
    pairs, blocked = data["pairs"], data["blocked"]
    # Solve n*(n-1)/2 = len(scores) and verify the result before taking a subset.
    n = (1 + int((1 + 8 * len(scores)) ** 0.5)) // 2
    check(scores.shape == (n * (n - 1) // 2,) and n >= 2, "Invalid packed score shape")
    check(scores.dtype in (np.float32, np.float64), "Expected float32 or float64 scores")
    for edges in (pairs, blocked):
        m.pack(n, edges)
    result = {"ties": m.TIES}
    if panel in (None, "human"):
        for field, name in (("keep", "entity_new"), ("distant", "sequence_distant")):
            if field not in data:
                continue
            mask = data[field]
            check(mask.dtype == np.bool_ and mask.shape == (n,), "Invalid " + field + " mask")
            sub = m.strict_scores(scores, mask, pairs, blocked, name,
                                  details if details is not None else {})
            if reference:
                check(tuple(sub[k] for k in ("proteins", "candidates", "positives", "queries"))
                      == m.STRICT[name], "Wrong strict panel size")
            result[name] = sub
    # Sorting is destructive. Never sort a memory map or a caller's scores.
    kind = "external" if panel in ("yeast", "fly") else "common"
    summary, first, last = m.evaluate(np.array(scores, copy=True), n, pairs, blocked, kind, details)
    if reference:
        check(all(summary[key] == reference[key] for key in
                  ("proteins", "candidates", "positives", "queries")), "Wrong panel size")
        if target is None:
            target = reference["target"]
    if kind == "external":
        summary["hits"]["1000000"] = m.at_k(first, last, 1_000_000)
    if target is not None:
        check(isinstance(target, int) and target > 0, "Expected an integer target > 0")
        summary["target_hits"] = target
        summary["minimum_budget"] = m.slots(first, last, target)
    result["common"] = summary
    return result


def classification(scores, data):
    """AP and ROC AUC on labeled rows. Group ties using scikit-learn conventions."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = data["labels"]
    check(y.ndim == 1 and scores.shape == y.shape and np.isfinite(scores).all()
          and np.isin(y, (0, 1)).all(), "Invalid labels or scores")
    out = {}
    for name in ("common", "entity_new", "sequence_distant"):
        if name == "common":
            mask = np.ones(len(y), dtype=bool)
        elif name in data:
            mask = data[name]
            check(mask.dtype == np.bool_ and mask.shape == y.shape, "Invalid classification mask")
        else:
            continue
        truth, s = y[mask], scores[mask]
        positives = int(truth.sum())
        check(0 < positives < len(truth), "Expected both classes in " + name)
        out[name] = dict(positives=positives, negatives=len(truth) - positives,
                         AP=float(average_precision_score(truth, s)),
                         AUROC=float(roc_auc_score(truth, s)))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="1D .npy score vector")
    parser.add_argument("--labels", type=Path, required=True, help="Input .npz file")
    parser.add_argument("--out", type=Path, required=True, help="New JSON report")
    parser.add_argument("--panel", choices=REFERENCE["panels"],
                        help="Check the reference catalog and labels for this species")
    parser.add_argument("--target", type=int, help="Minimum budget to recover this many hits")
    parser.add_argument("--details", type=Path, help="Optional output .npz of ranks and query metrics")
    parser.add_argument("--classification", action="store_true", help="Use labeled pair rows")
    args = parser.parse_args(argv)
    check(not args.out.exists(), "Choose an unused report path")
    if args.classification:
        check(args.panel is None and args.target is None and args.details is None,
              "Panel, target and details apply only to retrieval")
    if args.details:
        check(not args.details.exists() and args.details != args.out, "Choose a new details path")
    report = dict(labels_sha256=sha(args.labels), scores_sha256=sha(args.scores),
                  numpy=np.__version__, panel=args.panel, classification=args.classification)
    stamp = args.scores.with_suffix(".json")
    if stamp.exists():
        info = json.loads(stamp.read_text(encoding="utf-8"))
        check(info["scores_sha256"] == report["scores_sha256"], "Score digest mismatch")
        mode = "classification" if args.classification else "retrieval"
        check(info.get("mode", "retrieval") == mode, "Wrong score format")
        if args.classification:
            check(info["pairs_sha256"] == report["labels_sha256"], "Pair table changed")
        if args.panel:
            expected = REFERENCE["panels"][args.panel]
            check(info["fasta_sha256"] == expected["fasta_sha256"], "FASTA mismatch")
        for key in ("fasta_sha256", "checkpoint_sha256"):
            report[key] = info[key]
    elif args.panel:
        parser.error("--panel requires a score sidecar identifying the FASTA and scores")
    scores = np.load(args.scores, mmap_mode="r", allow_pickle=False)
    details = {} if args.details else None
    with np.load(args.labels, allow_pickle=False) as data:
        if args.classification:
            report.update(classification(scores, data))
        else:
            report.update(retrieval(scores, data, args.panel, args.target, details))
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        with args.details.open("xb") as stream:
            np.savez_compressed(stream, **details)
        report["details_sha256"] = sha(args.details)
    write_json(args.out, report)
    print(json.dumps(report["common"], indent=2))


if __name__ == "__main__":
    main()
