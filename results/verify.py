"""Cross-check paper tables against the included seed-level measurements."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SPECIES = ("Human", "Yeast", "Fly")
SEEDS = (42, 43, 44)
METHOD = "RunePPI"


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        data = list(reader)
        if not data or any(None in row or None in row.values() for row in data):
            raise ValueError(f"Empty or malformed file {name}")
        return data


def table(key):
    return rows(f"tables/table_{key}.csv")


def check(actual, expected, context):
    # Compare at the precision of the displayed cell.
    text = str(actual).replace(",", "").rstrip("%")
    decimals = len(text.partition(".")[2])
    if not math.isclose(float(text), expected, rel_tol=0, abs_tol=0.5 * 10**(-decimals) + 1e-10):
        raise ValueError(f"{context} gave {actual}, expected {expected}")


def verify_screening():
    catalogs = json.loads((ROOT / "catalogs.json").read_text(encoding="utf-8"))
    runs = rows("recovery_by_run.csv")
    main = {r["Method"]: r for r in table(1)}
    ablations = {r["Variant"]: r for r in table(6)}
    budgets = {r["Species"]: r for r in rows("matched_budget.csv")}
    targets = {r["Catalog"]: r for r in table("S2")}
    summary = {r["Catalog"]: r for r in table("S3")}
    for species in SPECIES:
        c = catalogs[species.lower()]
        if c["candidates"] + c["blocked"] != math.comb(c["proteins"], 2):
            raise ValueError(f"{species} pair accounting failed")
        for name, key in (("Proteins", "proteins"), ("Eligible pairs", "candidates"),
                          ("Known pairs", "positives"), ("Queries", "queries")):
            check(summary[species][name], c[key], species)
        check(summary[species]["K = 1M (%)"], 1e8 / c["candidates"], species)
        by_model = {r["Model"]: r for r in runs if r["Species"] == species}
        ours = [by_model[f"{METHOD} seed {s}"] for s in SEEDS]
        baselines = [m for m in by_model if not m.startswith(f"{METHOD} seed ")]
        if len(by_model) != 7 or len(baselines) != 4:
            raise ValueError(f"{species} model count changed")
        for row in by_model.values():
            check(row["Candidates"], c["candidates"], species)
            check(row["Known pairs"], c["positives"], species)
        for metric in ("H@10K", "H@100K", "H@1M"):
            col = f"{species} {metric}"
            for m in baselines:
                check(main[m][col], float(by_model[m][metric]), f"{col} {m}")
            values = [float(r[metric]) for r in ours]
            for name, fn in ((METHOD, mean), (METHOD + " SD", stdev)):
                check(main[name][col], fn(values), f"{col} {name}")
            if metric == "H@100K" or (metric == "H@10K" and species == "Human"):
                check(ablations[f"Mined + QK ({METHOD})"][col], mean(values), col)
                check(ablations[METHOD + " SD"][col], stdev(values), col)
        t = max(float(by_model[m]["H@100K"]) for m in baselines)
        row = budgets[species]
        check(row["Target hits"], t, species)
        check(targets[species]["Target"], t, species)
        sizes = [int(row[f"Seed {s}"]) for s in SEEDS]
        for seed, size in zip(SEEDS, sizes):
            check(targets[species][f"Seed {seed}"], size, species)
        for output, col in ((row, "Reduction (%)"), (targets[species], "Reduction")):
            check(output["Mean K"], mean(sizes), species)
            check(output[col], 100 * (1 - mean(sizes) / 100000), species)
    timing = {r["Method"].removesuffix(" seed 42"): r for r in table(2)}
    for row in rows("screening_time.csv"):
        model = row["Method"]
        check(timing[model]["Total (s)"], float(row["Time (s)"]), model)
        check(main[model]["Human H@100K"], float(row["Formal H@100K"]), model)


def verify_seeds():
    means = {}
    for row in rows("seed_statistics.csv"):
        key = (row["Panel"], row["Metric"])
        values = [float(row[f"Seed {s}"]) for s in SEEDS]
        check(row["Mean"], mean(values), key)
        check(row["Sample SD"], stdev(values), key)
        means[key] = mean(values)
    for key, panel in ((4, "Five-species classification"), (5, "Human partners"),
                       ("S1", "Human global (extended)"), ("S4", "Species and filtered AP")):
        ours = next(r for r in table(key) if r["Method"] == METHOD)
        for (section, name), value in means.items():
            if section == panel:
                col = name.upper() if key == "S1" else f"{name} (%)" if key == 4 else name
                check(ours[col], value, (key, col))
    strict = next(r for r in table(3) if r["Method"] == METHOD)
    partners = [r for r in table("S5") if r["Model"] == METHOD]
    for subset, row in zip(("Entity-new", "Sequence-distant"), partners, strict=True):
        for (section, name), value in means.items():
            if section == f"Human {subset.lower()}":
                if name in ("H@10k", "H@100k", "R@10 (%)"):
                    check(strict[f"{subset} {name.replace('k', 'K')}"], value, subset)
                if name in row:
                    check(row[name], value, subset)


if __name__ == "__main__":
    verify_screening()
    verify_seeds()
    print("Verified catalog sizes, global recovery, matched budgets, timing and seed summaries.")
