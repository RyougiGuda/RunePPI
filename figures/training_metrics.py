"""Recompute Figure 4 from the bundled D-SCRIPT measurements using the standard library."""

import csv
import math
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "training"
RUNS = ("g2-42", "g2-43", "g2-44", "random_weak")
LEFT, RIGHT = 8_000, 14_800


def read_rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def measurements(name):
    by_run = {run: {} for run in RUNS}
    for row in read_rows(name):
        run, step = row["run"], int(row["step"])
        if run not in by_run or step in by_run[run]:
            raise ValueError(f"{name}: unexpected or duplicate {run} at step {step}")
        by_run[run][step] = row
    return by_run


def run_curves(run, probes, validation):
    end = RIGHT if run == "random_weak" else 16_000
    steps = list(range(0, end + 1, 400))
    if sorted(validation) != steps or sorted(probes) != [1, *range(100, end + 1, 100)]:
        raise ValueError(f"Unexpected validation or probe schedule for {run}")
    ratios = {}
    for step, row in probes.items():
        a, b, weight = (float(row[k]) for k in ("norm_A", "norm_B", "weight"))
        if not (a > 0 and b > 0 and weight == 0.2):
            raise ValueError(f"Invalid norm or weight for {run} at step {step}")
        ratio = weight * b / a
        if not math.isfinite(ratio) or not math.isclose(ratio, float(row["weighted_norm_ratio"])):
            raise ValueError(f"Gradient ratio mismatch for {run} at step {step}")
        ratios[step] = ratio

    def window(start, stop):
        return median(value for step, value in ratios.items() if start <= step <= stop)

    ap = [float(validation[t]["AP_percent"]) for t in steps]
    recall = [float(validation[t]["global_recall_at_100k_percent"]) for t in steps]
    if not all(0 <= value <= 100 for value in ap + recall):
        raise ValueError(f"Invalid validation percentage for {run}")
    # The first gradient measurement follows the first update.
    centers = [1, *steps[1:]]
    return dict(run=run, t=steps, ap=ap, rr=recall, gx=centers,
                ratio=[window(t - 1000, t + 1000) for t in centers],
                early=window(1, 2000), late=window(LEFT, RIGHT))


def summary(curve):
    row = {"run": curve["run"], "median_ratio_steps_1_2000": curve.get("early", ""),
           "median_ratio_steps_8000_14800": curve.get("late", "")}
    left, right = (curve["t"].index(step) for step in (LEFT, RIGHT))
    for key, metric in (("ap", "ap"), ("rr", "r100k")):
        row[f"{metric}_8000_pct"] = curve[key][left]
        row[f"{metric}_14800_pct"] = curve[key][right]
        row[f"{metric}_delta_pp"] = curve[key][right] - curve[key][left]
    return row


def data():
    probes = measurements("probes.csv")
    validation = measurements("validation.csv")
    curves = [run_curves(run, probes[run], validation[run]) for run in RUNS]
    average = {"run": "RunePPI_mean", "t": curves[0]["t"]}
    for key in ("ap", "rr"):
        average[key] = [(a + b + c) / 3 for a, b, c in zip(*(z[key] for z in curves[:3]), strict=True)]
    return curves, average, [summary(z) for z in curves + [average]]


def compare(name, expected):
    for i, (row, record) in enumerate(zip(read_rows(name), expected, strict=True), start=2):
        if row.keys() != record.keys():
            raise ValueError(f"Unexpected columns in {name}")
        for key, value in record.items():
            actual = row[key]
            if isinstance(value, str):
                matches = value == actual
            else:
                matches = math.isclose(value, float(actual), rel_tol=1e-12, abs_tol=1e-12)
            if not matches:
                raise ValueError(f"{name}, line {i}: mismatch in {key}")


def check(svg):
    curves, _, rows = data()
    compare("comparison.csv", rows)
    compare("median_curves.csv", (
        dict(run=z["run"], step=t, median_ratio=r)
        for z in curves for t, r in zip(z["gx"], z["ratio"], strict=True)
    ))
    # Matplotlib embeds these strings alongside the glyph outlines in the SVG.
    labels = [f"{z['late']:.2f}" for z in curves]
    for row in rows[-2:]:
        for metric in ("ap", "r100k"):
            labels.append(f"{row[metric + '_delta_pp']:+.2f} pp")
            labels.append(f"{row[metric + '_8000_pct']:.2f}%  →  {row[metric + '_14800_pct']:.2f}%")
    for label in labels:
        if f"<!-- {label} -->" not in svg:
            raise ValueError(f"Missing Figure 4 annotation: {label}")
