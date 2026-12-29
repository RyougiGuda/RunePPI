"""Check recovery and matched budgets against the original evaluation ZIP."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from verify import ROOT, RUN_NAMES, check, coverage_runs, rows, table, verify_human


def mass(first, last, k):
    """Expected top-k membership under a uniform tie break, using 1-based ranks."""
    return np.clip((k - first + 1) / (last - first + 1), 0, 1)


def verify_archive(archive):
    verify_human()
    catalogs = json.loads((ROOT / "catalogs.json").read_text(encoding="utf-8"))
    coverage = coverage_runs()
    budgets = {r["Species"]: r for r in rows("matched_budget.csv")}
    locks = json.loads((ROOT / "checkpoints.json").read_text(encoding="utf-8"))
    for lock in locks:
        section = "gold" if lock["dataset"] == "gold" else "human"
        run = lock["model"]
        identity = json.loads(archive.read(f"reports/{section}/{run}.json"))["identity"]
        if any(identity[k] != v for k, v in lock.items()):
            raise ValueError(f"Different checkpoint for {run}")

    for row in rows("recovery_by_run.csv"):
        species = row["Species"].lower()
        run = RUN_NAMES[row["Model"]]
        key = f"{run}-{species}"
        section = f"human/{run}" if species == "human" else f"external/{key}"
        report = json.loads(archive.read(f"reports/{section}.json"))
        if report["pairs_sha256"] != catalogs[species]["pairs_sha256"]:
            raise ValueError(f"Pair reference mismatch for {key}")
        if species == "human" and coverage[row["Model"]]["score_sha256"] != report["score_sha256"]:
            raise ValueError(f"Coverage score mismatch for {key}")
        payload = archive.read(f"reports/details/{key}.npz")
        if hashlib.sha256(payload).hexdigest() != report["details_sha256"]:
            raise ValueError(f"Invalid rank file for {key}")
        with np.load(io.BytesIO(payload), allow_pickle=False) as ranks:
            lo, hi = (ranks[k].astype(np.int64) for k in ("first", "last"))
            if len(lo) != int(row["Known pairs"]) or not np.all(
                (1 <= lo) & (lo <= hi) & (hi <= int(row["Candidates"]))
            ):
                raise ValueError(f"Invalid rank intervals for {key}")
            for k, name in ((10000, "H@10K"), (100000, "H@100K"), (1000000, "H@1M")):
                if not np.isclose(float(row[name]), mass(lo, hi, k).sum(), rtol=0, atol=1e-8):
                    raise ValueError(f"Hit count mismatch for {key} at {k}")
            if run.startswith("g2-"):
                b = budgets[row["Species"]]
                target = int(b["Target hits"])
                k = int(b["Seed " + run.split("-")[-1]])
                if not mass(lo, hi, k - 1).sum() < target <= mass(lo, hi, k).sum():
                    raise ValueError(f"Matched budget mismatch for {key}")
            first, last = (ranks[k].astype(np.int64) for k in ("partner_first", "partner_last"))
            degree = ranks["degree"]
            for k in (10, 100):
                recall = 100 * (mass(first, last, k) / np.repeat(degree, degree)).sum() / len(degree)
                check(row[f"R@{k} (%)"], recall, key)

    methods = {"Supervised only": "supervised_only", "Random + QK": "random_weak",
               "Mined + cosine": "cosine"}
    for row in table(8):
        if row["Variant"] in methods:
            run = methods[row["Variant"]]
            report = json.loads(archive.read(f"reports/human/{run}.json"))
            if report["pairs_sha256"] != catalogs["human"]["pairs_sha256"]:
                raise ValueError(f"Pair reference mismatch for {run} on human")
            with np.load(io.BytesIO(archive.read(f"reports/details/{run}-human.npz")),
                         allow_pickle=False) as ranks:
                for k in (10, 100):
                    check(row[f"Human H@{k}K"], mass(ranks["first"], ranks["last"], k * 1000).sum(), run)
                check(row["Human R@10 (%)"], 100 * ranks["r10"].mean(), run)
            for species in ("yeast", "fly"):
                report = json.loads(archive.read(f"reports/external/{run}-{species}.json"))
                if report["pairs_sha256"] != catalogs[species]["pairs_sha256"]:
                    raise ValueError(f"Pair reference mismatch for {run} on {species}")
                hits = report["screens"][species.title()]["hits"]["100000"]
                check(row[f"{species.title()} H@100K"], hits, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="formal evaluation ZIP containing reports/")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        verify_archive(archive)
    print("Verified checkpoints, coverage digests, rank intervals, matched budgets and ablation recovery.")
