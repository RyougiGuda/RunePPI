"""Cross-check paper tables against the included seed-level measurements."""

import csv
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SPECIES = ("Human", "Yeast", "Fly")
SEEDS = (42, 43, 44)
METHOD = "RunePPI"
SEED_NAMES = tuple(f"{METHOD} seed {s}" for s in SEEDS)
RUN_NAMES = {
    "RaftPPI": "raftppi",
    "LoGoPPI": "logoppi",
    "ProteomeLM-PPI": "proteomelm-ppi",
    "Frozen ESM-2": "esm_mean_cosine",
    **{name: f"g2-{seed}" for name, seed in zip(SEED_NAMES, SEEDS)},
}
BASELINES = tuple(name for name in RUN_NAMES if name not in SEED_NAMES)
METHODS = (*BASELINES, METHOD)
CLASSIFIERS = ("RaftPPI", "LoGoPPI", "ProteomeLM-PPI", "PLM-interact", "PPLM-PPI", METHOD)
SUMMARY = (*METHODS, METHOD + " SD")
VARIANTS = ("Supervised only", "Random + QK", "Mined + cosine",
            f"Mined + QK ({METHOD})", METHOD + " SD")


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        data = list(reader)
        keys = reader.fieldnames or []
        if not data or not all(keys) or len(keys) != len(set(keys)):
            raise ValueError(f"Empty file or invalid header in {name}")
        if any(None in row or None in row.values() for row in data):
            raise ValueError(f"Empty or malformed file {name}")
        return data


def index_by(data, field, expected, context):
    """Check the entire set of keys before using a keyed view of the rows."""
    indexed = {}
    for item in data:
        key = item[field]
        if key in indexed:
            raise ValueError(f"Duplicate {field} {key} in {context}")
        indexed[key] = item
    if set(indexed) != set(expected):
        raise ValueError(f"Unexpected or missing {field} in {context}: {set(indexed) ^ set(expected)}")
    return indexed


def table(key):
    return rows(f"tables/table_{key}.csv")


def check(actual, expected, context):
    # Compare at the precision of the displayed cell.
    if not re.fullmatch(r"-?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?%?", str(actual)):
        raise ValueError(f"{context} has invalid number {actual!r}")
    text = str(actual).replace(",", "").rstrip("%")
    decimals = len(text.partition(".")[2])
    if not math.isfinite(expected) or not math.isclose(
        float(text), expected, rel_tol=0, abs_tol=0.5 * 10**(-decimals) + 1e-10
    ):
        raise ValueError(f"{context} gave {actual}, expected {expected}")


def by_method(key, methods=METHODS):
    return index_by(table(key), "Method", methods, f"Table {key}")


def human_runs():
    return index_by((r for r in rows("recovery_by_run.csv") if r["Species"] == "Human"),
                    "Model", RUN_NAMES, "human recovery")


def coverage_runs():
    raw = {k: v.replace("g2-", "RunePPI-") for k, v in RUN_NAMES.items()}
    data = index_by(rows("human_coverage_by_run.csv"), "model", raw.values(), "human coverage")
    return {name: data[key] for name, key in raw.items()}


def verify_screening():
    catalogs = json.loads((ROOT / "catalogs.json").read_text(encoding="utf-8"))
    runs = rows("recovery_by_run.csv")
    if len(runs) != len(RUN_NAMES) * len(SPECIES):
        raise ValueError("Expected seven rankings per species in recovery_by_run.csv")
    main = by_method(1, SUMMARY)
    partners = by_method(7, SUMMARY)
    extended = by_method("S1")
    ablations = index_by(table(8), "Variant", VARIANTS, "Table 8")
    budgets = index_by(rows("matched_budget.csv"), "Species", SPECIES, "matched budgets")
    targets = index_by(table("S2"), "Catalog", SPECIES, "Table S2")
    summary = index_by(table("S3"), "Catalog", SPECIES, "Table S3")
    for species in SPECIES:
        c = catalogs[species.lower()]
        if c["candidates"] + c["blocked"] != math.comb(c["proteins"], 2):
            raise ValueError(f"{species} pair accounting failed")
        for name, key in (("Proteins", "proteins"), ("Eligible pairs", "candidates"),
                          ("Known pairs", "positives"), ("Queries", "queries")):
            check(summary[species][name], c[key], species)
        check(summary[species]["K = 1M (%)"], 1e8 / c["candidates"], species)
        by_model = index_by((r for r in runs if r["Species"] == species), "Model", RUN_NAMES, species)
        ours = [by_model[name] for name in SEED_NAMES]
        for row in by_model.values():
            check(row["Candidates"], c["candidates"], species)
            check(row["Known pairs"], c["positives"], species)
            h10, h100, h1m = (float(row[k]) for k in ("H@10K", "H@100K", "H@1M"))
            if not (0 <= h10 <= h100 <= h1m <= c["positives"] and
                    0 <= float(row["R@10 (%)"]) <= float(row["R@100 (%)"]) <= 100):
                raise ValueError(f"Invalid recovery counts or recalls for {species} {row['Model']}")
        for cutoff in ((10, 100) if species == "Human" else (10,)):
            column = ("" if species == "Human" else f"{species} ") + f"R@{cutoff}"
            field = f"R@{cutoff} (%)"
            for m in BASELINES:
                check(partners[m][column], float(by_model[m][field]), (m, column))
            values = [float(r[field]) for r in ours]
            check(partners[METHOD][column], mean(values), column)
            check(partners[METHOD + " SD"][column], stdev(values), column)
        for metric in ("H@10K", "H@100K", "H@1M"):
            col = f"{species} {metric}"
            for m in BASELINES:
                check(main[m][col], float(by_model[m][metric]), f"{col} {m}")
                if species == "Human":
                    check(extended[m][metric[2:]], float(by_model[m][metric]), f"{col} {m}")
            values = [float(r[metric]) for r in ours]
            for name, fn in ((METHOD, mean), (METHOD + " SD", stdev)):
                check(main[name][col], fn(values), f"{col} {name}")
            if metric == "H@100K" or (metric == "H@10K" and species == "Human"):
                check(ablations[f"Mined + QK ({METHOD})"][col], mean(values), col)
                check(ablations[METHOD + " SD"][col], stdev(values), col)
        t = max(float(by_model[m]["H@100K"]) for m in BASELINES)
        row = budgets[species]
        check(row["Target hits"], t, species)
        check(targets[species]["Target"], t, species)
        sizes = [int(row[f"Seed {s}"]) for s in SEEDS]
        for seed, size in zip(SEEDS, sizes):
            check(targets[species][f"Seed {seed}"], size, species)
        for output, col in ((row, "Reduction (%)"), (targets[species], "Reduction")):
            check(output["Mean K"], mean(sizes), species)
            check(output[col], 100 * (1 - mean(sizes) / 100000), species)
    timing = by_method(3, (*BASELINES, SEED_NAMES[0]))
    for model, row in index_by(rows("screening_time.csv"), "Method", METHODS, "timing").items():
        seconds = float(row["Time (s)"])
        check(timing[SEED_NAMES[0] if model == METHOD else model]["Total (s)"], seconds, model)
        check(row["Time (min)"], seconds / 60, model)
        check(main[model]["Human H@100K"], float(row["Formal H@100K"]), model)


def verify_human():
    """Rebuild Tables 2 and 5 from each model's own ranked list."""
    human = json.loads((ROOT / "catalogs.json").read_text(encoding="utf-8"))["human"]
    runs = human_runs()
    coverage = coverage_runs()
    shared = index_by(rows("shared_partner_by_run.csv"), "Method", RUN_NAMES, "four networks")
    single = index_by(rows("runeppi_partner_by_seed.csv"), "Method", SEED_NAMES, "RunePPI network")
    for run, row in runs.items():
        counts = coverage[run]
        covered = int(counts["unique_proteins"])
        high = int(counts["top_204_endpoints"])
        if not 204 <= covered <= human["proteins"] or not 204 / covered <= high / 200000 <= 1:
            raise ValueError(f"Invalid coverage or endpoint count for {run}")
        if not re.fullmatch("[0-9a-f]{64}", counts["score_sha256"]):
            raise ValueError(f"Invalid score digest for {run}")
        total = float(row["H@100K"])
        check(counts["hits_at_100k"], total, f"{run} coverage")
        for data, count in ((shared, 1493), (single, 1355)):
            if run not in data:
                continue
            partner = data[run]
            a, b = float(partner["Shared hits"]), float(partner["No shared hits"])
            check(partner["Shared known"], count, run)
            check(partner["No shared known"], human["positives"] - count, run)
            if not (0 <= a <= count and 0 <= b <= human["positives"] - count
                    and math.isclose(a + b, total, rel_tol=0, abs_tol=1e-8)):
                raise ValueError(f"Shared-partner counts do not partition {run}")

    screen, split = by_method(2), by_method(5)
    for name in METHODS:
        names = SEED_NAMES if name == METHOD else (name,)
        proteins = mean(int(coverage[n]["unique_proteins"]) for n in names)
        endpoints = mean(int(coverage[n]["top_204_endpoints"]) for n in names)
        hits = mean(float(runs[n]["H@100K"]) for n in names)
        check(screen[name]["Unique proteins"], proteins, name)
        check(screen[name]["Coverage (%)"], 100 * proteins / human["proteins"], name)
        check(screen[name]["Top 1% endpoint share (%)"], 100 * endpoints / 200000, name)
        check(screen[name]["H@100K ↑"], hits, name)
        for group in ("Shared", "No shared"):
            total = int(shared[names[0]][group + " known"])
            found = mean(float(shared[n][group + " hits"]) for n in names)
            check(split[name][group + " H@100K"], found, name)
            check(split[name][group + " recall (%)"], 100 * found / total, name)
    for group, expected in (("Shared", "41.01"), ("No shared", "1.71")):
        recalls = [100 * float(r[group + " hits"]) / int(r[group + " known"]) for r in single.values()]
        check(expected, mean(recalls), f"Section 4.2 {group} recall")


def verify_sources():
    report = json.loads((ROOT / "development_sources.json").read_text(encoding="utf-8"))
    counts = {path: item["rows"] for data in report["development"].values()
              for path, item in data["source_rows"].items()}
    train = "dscript/train/human.ppi.qrels.seq.train.csv"
    paths = {"RaftPPI": "raft/train.parquet", "LoGoPPI": "logo-development/human_train_clean.csv",
             "ProteomeLM-PPI": "tuna/pairs/human_train.tsv", "PPLM-PPI": "pplm/human.corrected.tsv",
             "PLM-interact": train, METHOD: train}
    methods = by_method("S6", (*paths, "Frozen ESM-2"))
    for name, path in paths.items():
        check(methods[name]["Pairs"].removesuffix("*"), counts[path], name)
    if methods["Frozen ESM-2"]["Pairs"] != "—" or not methods["PPLM-PPI"]["Pairs"].endswith("*"):
        raise ValueError("Check unsupervised and cross-validation entries in Table S6")

    flow = table("S7")
    if len(flow) != 6 or flow[0]["Positives removed"] != "—":
        raise ValueError("Expected the initial split and five filtering steps in Table S7")
    retained = 4794
    check(flow[0]["Positives retained"], retained, "initial validation positives")
    for step in flow[1:]:
        removed = int(step["Positives removed"].replace(",", ""))
        if not 0 <= removed <= retained:
            raise ValueError(f"Invalid removal count at {step['Processing step']}")
        retained -= removed
        check(step["Positives retained"], retained, step["Processing step"])
    if retained != 3716:
        raise ValueError(f"Validation retained {retained} positives, expected 3,716")


def verify_seeds():
    means = {}
    deviations = {}
    for row in rows("seed_statistics.csv"):
        key = (row["Panel"], row["Metric"])
        if key in means:
            raise ValueError(f"Duplicate seed summary for {key}")
        values = [float(row[f"Seed {s}"]) for s in SEEDS]
        check(row["Mean"], mean(values), key)
        check(row["Sample SD"], stdev(values), key)
        means[key] = mean(values)
        deviations[key] = stdev(values)
    if len(means) != 47:
        raise ValueError(f"Unexpected seed summary count: {len(means)}")
    panels = ((6, "Five-species classification", CLASSIFIERS),
              (7, "Human partners", SUMMARY), ("S1", "Human global (extended)", METHODS),
              ("S4", "Species and filtered AP", (*CLASSIFIERS, "Positives", "Negatives")))
    for key, panel, methods in panels:
        data = by_method(key, methods)
        for (section, name), value in means.items():
            if section == panel:
                col = name.upper() if key == "S1" else f"{name} (%)" if key == 6 else name
                check(data[METHOD][col], value, (key, col))
                if key == 7:
                    check(data[METHOD + " SD"][col], deviations[section, name], col)
    ablations = index_by(table(8), "Variant", VARIANTS, "Table 8")
    for col, pair in (("Five AP (%)", ("Five-species classification", "Five AP")),
                      ("Human R@10 (%)", ("Human partners", "R@10"))):
        check(ablations[f"Mined + QK ({METHOD})"][col], means[pair], col)
        check(ablations[METHOD + " SD"][col], deviations[pair], col)
    strict = by_method(4)
    partners = table("S5")
    if len(partners) != 2 * len(METHODS):
        raise ValueError("Expected two five-method groups in Table S5")
    for n, subset in enumerate(("Entity-new", "Sequence-distant")):
        group = partners[n * len(METHODS):(n + 1) * len(METHODS)]
        if group[0]["Subset"] != ("Entity-new", "Seq.-distant")[n]:
            raise ValueError(f"Missing {subset} in Table S5")
        models = index_by(group, "Model", METHODS, subset)
        for model in METHODS:
            check(models[model]["R@10 (%)"], float(strict[model][f"{subset} R@10 (%)"]), subset)
        row = models[METHOD]
        for (section, name), value in means.items():
            if section == f"Human {subset.lower()}":
                if name in ("H@10k", "H@100k", "R@10 (%)"):
                    check(strict[METHOD][f"{subset} {name.replace('k', 'K')}"], value, subset)
                if name in row:
                    check(row[name], value, subset)


if __name__ == "__main__":
    verify_screening()
    verify_human()
    verify_sources()
    verify_seeds()
    print("Checked screening, coverage, shared partners, training counts, validation flow, "
          "timing and per-seed summaries across Tables 1-8 and S1-S7.")
