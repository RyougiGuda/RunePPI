"""Recompute the shared-partner splits and validation flow from the original files."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

from check_ranks import mass
from verify import ROOT, RUN_NAMES, SEED_NAMES, check, index_by, rows, table, verify_human


def verify_file(path, digest):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"Unexpected checksum for {path.name}")


def source_pairs(path, digest):
    verify_file(path, digest)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            yield row["query"], row["text"], int(row["label"])


def sequences(path):
    records = path.read_text(encoding="ascii").split(">")[1:]
    for record in records:
        header, *lines = record.splitlines()
        yield header.split()[0], "".join(lines).upper()


def external_positives(files, hashes):
    verify_file(files.logo_fasta, hashes["logo-development/proteins.fasta"])
    logo = dict(sequences(files.logo_fasta))
    pairs = source_pairs(files.logo_pairs, hashes["logo-development/human_train_clean.csv"])
    yield ((logo[a], logo[b]) for a, b, label in pairs if label == 1)

    verify_file(files.raft, hashes["raft/train.parquet"])
    batches = pq.ParquetFile(files.raft).iter_batches(
        batch_size=4096, columns=["prot_1", "prot_2", "label"]
    )
    yield ((r["prot_1"], r["prot_2"]) for b in batches for r in b.to_pylist() if r["label"] == 1)

    verify_file(files.tuna_fasta, hashes["tuna/seqs/human.fasta"])
    verify_file(files.tuna_pairs, hashes["tuna/pairs/human_train.tsv"])
    tuna = dict(sequences(files.tuna_fasta))
    with files.tuna_pairs.open(encoding="utf-8", newline="") as f:
        yield ((tuna[a], tuna[b]) for a, b, y in csv.reader(f, delimiter="\t") if int(y) == 1)


def shared(network, catalog, pairs):
    # The common neighbor may be outside the catalog.
    neighbors = [network.get(seq, set()) for seq in catalog]
    return np.array([not neighbors[i].isdisjoint(neighbors[j]) for i, j in pairs])


def validation_pairs(records, index, blocked):
    counts = Counter()
    labels = defaultdict(set)
    for a, b, y in records:
        counts["input"] += y
        if a not in index or b not in index:
            counts["unmapped"] += y
        elif a == b:
            counts["self"] += y
        else:
            key = tuple(sorted((index[a], index[b])))
            if key in blocked:
                counts["overlap"] += y
            else:
                if y in labels[key]:
                    counts["duplicate"] += y
                labels[key].add(y)
    counts["conflict"] = sum(len(x) == 2 for x in labels.values())
    remaining = counts["input"]
    first, *steps = table("S7")
    check(first["Positives retained"], remaining, "public validation split")
    for key, step in zip(("unmapped", "self", "overlap", "duplicate", "conflict"), steps, strict=True):
        remaining -= counts[key]
        check(step["Positives removed"], counts[key], key)
        check(step["Positives retained"], remaining, key)
    return {key for key, y in labels.items() if y == {1}}


def verify_split(source, mask, hits):
    for name, row in source.items():
        for label, chosen in (("Shared", mask), ("No shared", ~mask)):
            check(row[label + " known"], chosen.sum(), name)
            check(row[label + " hits"], hits[name][chosen].sum(), name)


def recovery(ranks, pairs, candidates):
    if not np.array_equal(pairs, ranks["pairs"]):
        raise ValueError("Reference pairs or pair order differ from the human panel")
    lo, hi = ranks["first"], ranks["last"]
    if (lo.shape != hi.shape or lo.shape != (len(pairs),)
            or lo.dtype.kind not in "iu" or hi.dtype.kind not in "iu"
            or not np.all((1 <= lo) & (lo <= hi) & (hi <= candidates))):
        raise ValueError("Invalid rank intervals")
    return mass(lo.astype(np.int64), hi.astype(np.int64), 100_000)


def audit(files, archive=None):
    verify_human()
    report = json.loads((ROOT / "development_sources.json").read_text(encoding="utf-8"))
    hashes = report["development_source_sha256"]
    human = json.loads((ROOT / "catalogs.json").read_text(encoding="utf-8"))["human"]
    catalog = list(dict.fromkeys(s for _, s in sequences(files.fasta)))
    order = "".join(f">{i}\n{s}\n" for i, s in enumerate(catalog)).encode()
    if hashlib.sha256(order).hexdigest() != human["fasta_sha256"]:
        raise ValueError("Human catalog sequences or order differ from the benchmark")
    index = {s: i for i, s in enumerate(catalog)}
    graph = defaultdict(set)
    blocked = set()
    for a, b, y in source_pairs(files.train, hashes["dscript/train/human.ppi.qrels.seq.train.csv"]):
        if a == b:
            continue
        if y == 1:
            graph[a].add(b)
            graph[b].add(a)
        if a in index and b in index:
            blocked.add(tuple(sorted((index[a], index[b]))))
    val = source_pairs(files.val, hashes["dscript/val/human.ppi.qrels.seq.test.csv"])
    validation = validation_pairs(val, index, blocked)
    if len(validation) != 3716 or shared(graph, catalog, validation).sum() != 2945:
        raise ValueError("Validation shared partners differ from Section 4.2")
    panel = io.BytesIO(archive.read("data/human.npz")) if archive else files.panel
    with np.load(panel, allow_pickle=False) as reference:
        for key in ("blocked", "pairs"):
            data = reference[key]
            if (data.shape != (human["positives" if key == "pairs" else key], 2)
                    or data.dtype != np.int64
                    or hashlib.sha256(data.tobytes()).hexdigest() != human[key + "_sha256"]):
                raise ValueError(f"Reference mismatch for {key}")
        excluded = set(map(tuple, reference["blocked"].tolist()))
        pairs = reference["pairs"]
    if not (validation | blocked) <= excluded or excluded.intersection(map(tuple, pairs.tolist())):
        raise ValueError("Training, validation and external references overlap")

    single = shared(graph, catalog, pairs)
    union = single.copy()
    for edges in external_positives(files, hashes):
        # Test both legs of the two-hop path within one network at a time.
        network = defaultdict(set)
        for a, b in edges:
            a, b = a.strip().upper(), b.strip().upper()
            if a != b:
                network[a].add(b)
                network[b].add(a)
        if any(catalog[j] in network.get(catalog[i], ()) for i, j in pairs):
            raise ValueError("External reference contains a training positive")
        union |= shared(network, catalog, pairs)

    if not archive:
        with np.load(files.details, allow_pickle=False) as ranks:
            weights = recovery(ranks, pairs, human["candidates"])
        output = {"budget": 100_000, "details_sha256": hashlib.sha256(files.details.read_bytes()).hexdigest()}
        for name, mask in (("any_of_four", union), ("runeppi_only", single)):
            output[name] = {}
            for group, rows_in_group in (("shared", mask), ("no_shared", ~mask)):
                known = int(rows_in_group.sum())
                hits = float(weights[rows_in_group].sum())
                output[name][group] = dict(known=known, hits=hits, recall_pct=100 * hits / known)
        print(json.dumps(output, indent=2))
        return

    hits = {}
    for name, run in RUN_NAMES.items():
        payload = archive.read(f"reports/details/{run}-human.npz")
        with np.load(io.BytesIO(payload), allow_pickle=False) as ranks:
            hits[name] = recovery(ranks, pairs, human["candidates"])
    verify_split(index_by(rows("shared_partner_by_run.csv"), "Method", RUN_NAMES, "Table 5"),
                 union, hits)
    verify_split(index_by(rows("runeppi_partner_by_seed.csv"), "Method", SEED_NAMES, "Section 4.2"),
                 single, hits)
    print(f"Shared partners among {len(pairs):,} human references: "
          f"{union.sum():,} across four networks and {single.sum():,} in RunePPI's network.")
    print("Verified Table 5, Table S7 and Section 4.2 against training data and frozen rankings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", type=Path, help="Check the original evaluation ZIP")
    mode.add_argument("--details", type=Path, help="Analyze a new human rank NPZ from evaluation.evaluate")
    parser.add_argument("--panel", type=Path, help="Matching human.npz for --details")
    for key in ("train", "val", "fasta", "logo-pairs", "logo-fasta",
                "raft", "tuna-pairs", "tuna-fasta"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if bool(args.panel) != bool(args.details):
        parser.error("Supply --details and --panel together")
    if args.archive:
        with ZipFile(args.archive) as archive:
            audit(args, archive)
    else:
        audit(args)
