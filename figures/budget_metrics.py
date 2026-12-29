"""Validate both panels of Figure 2 without optional plotting dependencies."""
import csv
import math
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "results"
METHODS = ["RaftPPI", "LoGoPPI", "ProteomeLM-PPI", "Frozen ESM-2"]
SEEDS = ["RunePPI_42", "RunePPI_43", "RunePPI_44"]
MARKS = {"1K": 1000, "10K": 10000, "50K": 50000, "100K": 100000,
         "1M": 1000000, "1.5M": 1500000, "1.6M": 1600000, "10M": 10000000}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def check_curve(rows):
    if len(rows) != 8200 or rows[0]["K"] != "1000" or rows[-1]["K"] != "10000000":
        raise ValueError("Unexpected human budget grid")
    previous = [0.] * 7
    previous_k = 0
    gains = {}
    records = {}
    for row in rows:
        k = int(row["K"])
        hits = [float(row[m]) for m in METHODS + SEEDS]
        if k <= previous_k or not all(a <= b <= min(70580, k, a + k - previous_k) + 1e-8
                                     for a, b in zip(previous, hits)):
            raise ValueError(f"Unexpected hit count or budget at K={k}")
        previous_k, previous = k, hits
        best = max(hits[:4])
        names = "/".join(m for m, h in zip(METHODS, hits) if h == best)
        if best <= 0 or names != row["best_baseline"]:
            raise ValueError(f"Unexpected best baseline at K={k}")
        values = [100 * (h / best - 1) for h in hits[4:]]
        for field, value in (("min", min(values)), ("max", max(values)), ("mean", mean(values))):
            if not math.isclose(float(row[field + "_gain_pct"]), value, abs_tol=1e-9):
                raise ValueError(f"Incorrect {field} gain at K={k}")
        gains[k] = mean(values)
        records[k] = hits[:4] + [mean(hits[4:])]
    for i, row in enumerate(read(ROOT / "tables/table_S1.csv")):
        if row["Method"] != (METHODS + ["RunePPI"])[i]:
            raise ValueError("Table S1 model mismatch")
        for name, k in MARKS.items():
            if not abs(float(row[name].replace(",", "")) - records[k][i]) <= .050001:
                raise ValueError(f"Table S1 discrepancy at K={k}")
    return gains


def check(svg):
    ElementTree.fromstring(svg)
    gains = check_curve(read(HERE / "human_budget.csv"))
    labels = ["Relative gain in human interaction recovery across screening budgets",
              "Shortlist length at matched recovery", "Range across three seeds"]
    for k in (10000, 100000, 1000000, 1600000, 10000000):
        gain = f"{gains[k]:+.1f}%".replace("-", "−")
        labels.append(gain + (" at 1.6M" if k == 1600000 else ""))
    matched = read(ROOT / "matched_budget.csv")
    table = read(ROOT / "tables/table_S2.csv")
    if len(matched) != 3:
        raise ValueError("Expected three species")
    for row, reference in zip(matched, table, strict=True):
        lengths = [int(row[f"Seed {s}"]) for s in (42, 43, 44)]
        avg = mean(lengths)
        reduction = 100 * (1 - avg / 100000)
        expected = [row["Species"], f"{int(row['Target hits']):,}", *[f"{v:,}" for v in lengths],
                    f"{avg:,.0f}", f"{reduction:.1f}%"]
        if (list(reference.values()) != expected
                or not math.isclose(float(row["Mean K"]), avg)
                or not math.isclose(float(row["Reduction (%)"]), reduction)):
            raise ValueError("Table S2 discrepancy for " + row["Species"])
        labels.extend(expected[:2] + expected[-2:])
    for label in labels:
        if f"<!-- {label} -->" not in svg:
            raise ValueError("Missing Figure 2 annotation: " + label)
