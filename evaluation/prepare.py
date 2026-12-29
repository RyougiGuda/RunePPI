"""Rebuild and verify a frozen screening panel from local source files."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import panels
from .development import develop
from .evaluate import check_panel
from .utils import REFERENCE, check, sha


SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf-8"))


def inputs(root, group):
    files = {}
    for name, spec in SOURCES[group].items():
        path = root / group / name
        check(path.is_file(), f"Missing {path} (see {spec['url']})")
        check(sha(path) == spec["sha256"], f"Source digest mismatch for {path}")
        files[name] = path
    return files


def arrays(n, positives, followup, seen, excluded):
    """Development exposure determines endpoint eligibility independent of follow-up tests."""
    def edges(rows):
        check(all(0 <= i < j < n for i, j in rows), "Invalid edge")
        return np.asarray(sorted(rows), dtype="<i8").reshape(-1, 2)

    check(all(i in seen and j in seen for i, j in excluded), "Unknown development endpoints")
    blocked = excluded | followup
    return dict(pairs=edges(positives - blocked), blocked=edges(blocked),
                keep=np.array([i not in seen for i in range(n)], dtype=np.bool_))


def human_distant(n):
    indices = np.loadtxt(Path(__file__).with_name("human_distant.txt"), dtype=np.int64)
    check(indices.shape == (2038,) and indices.min() >= 0 and indices.max() < n
          and np.all(np.diff(indices) > 0), "Invalid human endpoint indices")
    mask = np.zeros(n, dtype=np.bool_)
    mask[indices] = True
    return mask


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=REFERENCE["panels"], required=True)
    parser.add_argument("--raw", type=Path, required=True, help="Root of the sources.json tree")
    parser.add_argument("--out", type=Path, required=True, help="Directory for FASTA and NPZ files")
    args = parser.parse_args(argv)
    species = args.panel
    fasta = args.out / f"{species}.fasta"
    archive = args.out / f"{species}.npz"
    check(not fasta.exists() and not archive.exists(), "Choose unused output paths")
    files = inputs(args.raw, species)
    inputs(args.raw, "development")
    seqs, positives, followup = getattr(panels, species)(files)
    encoded = "".join(f">{i}\n{s}\n" for i, s in enumerate(seqs)).encode("ascii")
    check(hashlib.sha256(encoded).hexdigest() == REFERENCE["panels"][species]["fasta_sha256"],
          "Catalog order or sequences differ from the reference")
    seen, excluded, _, _ = develop(args.raw / "development", seqs)
    data = arrays(len(seqs), positives, followup, seen, excluded)
    if species == "human":
        data["distant"] = human_distant(len(seqs))
    check_panel(data, species)
    args.out.mkdir(parents=True, exist_ok=True)
    with fasta.open("xb") as stream:
        stream.write(encoded)
    with archive.open("xb") as stream:
        np.savez(stream, **data)
    print(f"Verified {species} | {len(seqs)} proteins | {len(data['pairs'])} interactions")


if __name__ == "__main__":
    main()
