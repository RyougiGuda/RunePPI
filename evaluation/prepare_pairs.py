"""Prepare RunePPI labeled-pair inputs for the five-species and Gold tests."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .development import develop, fasta, key
from .prepare import SOURCES, inputs
from .utils import check, sha


REFERENCE = json.loads(Path(__file__).with_name("classification.json").read_text(encoding="utf-8"))


def encode(rows):
    catalog, pairs, labels = {}, [], []
    for a, b, label in rows:
        check(label in (0, 1), "Expected binary labels")
        pairs.append((catalog.setdefault(a, len(catalog)), catalog.setdefault(b, len(catalog))))
        labels.append(int(label))
    return list(catalog), np.asarray(pairs, dtype="<i8"), np.asarray(labels, dtype="i1")


def gold_rows(path):
    from pyarrow.parquet import ParquetFile

    def normalize(seq):
        value = "".join(seq.split()).upper()
        check(value.isascii() and value.isalpha(), "Invalid Gold sequence")
        return value

    with ParquetFile(path) as source:
        for batch in source.iter_batches(columns=["prot_1", "prot_2", "label"]):
            for row in batch.to_pylist():
                yield normalize(row["prot_1"]), normalize(row["prot_2"]), float(row["label"])


def gold(raw):
    ref = REFERENCE["gold"]
    path = raw / "gold" / ref["filename"]
    check(sha(path) == ref["source_sha256"], "Wrong Gold release")
    catalog, pairs, labels = encode(gold_rows(path))
    payload = json.dumps(catalog, separators=(",", ":")).encode("ascii") + pairs.tobytes() + labels.tobytes()
    check(hashlib.sha256(payload).hexdigest() == ref["order_sha256"], "Gold row order mismatch")
    return {"gold": (catalog, dict(pairs=pairs, labels=labels))}


def filtered(pairs, labels, ids, seen, blocked):
    """Resolve conflicts before keeping one source row per unordered sequence pair."""
    classes = defaultdict(set)
    for (a, b), label in zip(pairs, labels):
        classes[key(a, b)].add(label)
    rows, counted = [], set()
    for source, ((a, b), label) in enumerate(zip(pairs, labels)):
        edge = key(a, b)
        if len(classes[edge]) > 1 or edge in counted:
            continue
        counted.add(edge)
        i, j = ids[a], ids[b]
        if key(i, j) not in blocked:
            rows.append((source, a, b, label, 1, int(i not in seen and j not in seen)))
    return np.array(rows, dtype="<i8").reshape(-1, 6)


def attach_mask(species, rows):
    ref = REFERENCE["five"][species]
    check(hashlib.sha256(rows.tobytes()).hexdigest() == ref["rows_sha256"],
          "Filtered classification rows changed for " + species)
    path = Path(__file__).with_name("classification_masks") / f"{species}.txt"
    bits = "".join(path.read_text(encoding="ascii").split())
    check(len(bits) == len(rows) and set(bits) <= {"0", "1"}, "Invalid row mask")
    distant = np.frombuffer(bits.encode("ascii"), dtype="u1") == ord("1")
    full = np.column_stack((rows, distant)).astype("<i8")
    check(hashlib.sha256(full.tobytes()).hexdigest() == ref["complete_sha256"],
          "Sequence-distant mask mismatch for " + species)
    return dict(pairs=rows[:, 1:3], labels=rows[:, 3].astype("i1"), source_row=rows[:, 0],
                entity_new=rows[:, 5].astype(bool), sequence_distant=distant)


def five(raw):
    inputs(raw, "development")
    human = raw / "human" / "human.fasta"
    check(sha(human) == SOURCES["human"]["human.fasta"]["sha256"], "Wrong human FASTA")
    folder = raw / "five"
    library, encoded = {}, {}
    for species in REFERENCE["five"]:
        for name, seq in fasta(folder / f"{species}.fasta").items():
            check(library.setdefault(name, seq) == seq, f"Conflicting FASTA record {name}")
    for species, ref in REFERENCE["five"].items():
        with (folder / ref["labels"]).open(encoding="utf-8-sig", newline="") as stream:
            encoded[species] = encode((library[a], library[b], float(y))
                                      for a, b, y in csv.reader(stream, delimiter="\t"))
    endpoints = set(fasta(human).values())
    for catalog, _, _ in encoded.values():
        endpoints.update(catalog)
    endpoints = sorted(endpoints)
    query = "".join(f">{i}\n{s}\n" for i, s in enumerate(endpoints)).encode("ascii")
    check(hashlib.sha256(query).hexdigest() == REFERENCE["alignment"]["query_sha256"],
          "Combined sequence catalog differs from the original MMseqs2 queries")
    index = {seq: i for i, seq in enumerate(endpoints)}
    seen, blocked, _, _ = develop(raw / "development", endpoints, include_self=True)
    result = {}
    for species, (catalog, pairs, labels) in encoded.items():
        ids = [index[seq] for seq in catalog]
        rows = filtered(pairs, labels, ids, seen, blocked)
        result[species] = catalog, attach_mask(species, rows)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=["five", "gold"], required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New classification data directory")
    args = parser.parse_args(argv)
    check(not args.out.exists(), "Choose a new classification directory")
    results = gold(args.raw) if args.panel == "gold" else five(args.raw)
    args.out.mkdir(parents=True)
    for name, (catalog, data) in results.items():
        with (args.out / f"{name}.fasta").open("x", encoding="ascii", newline="\n") as stream:
            for i, seq in enumerate(catalog):
                stream.write(f">{i}\n{seq}\n")
        with (args.out / f"{name}-pairs.npz").open("xb") as stream:
            np.savez(stream, **data)
        print(f"{name} | {len(catalog)} sequences | {len(data['pairs'])} rows")


if __name__ == "__main__":
    main()
