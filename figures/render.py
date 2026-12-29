"""Recreate Figures 2 and 3 or check the four manuscript figures."""

import argparse
import csv
import math
from html import escape
from pathlib import Path
from statistics import stdev
from xml.etree import ElementTree

if __package__:
    from . import training_metrics
else:
    import training_metrics

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"


def rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def shortlist():
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 258" '
        'width="960" height="258" font-family="Arial, Helvetica, sans-serif" '
        'fill="#000">'
        '<rect width="960" height="258" fill="#fff"/>'
    ]

    def label(x, y, value, size=18, anchor="middle", weight="400"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                     f'fill="#000" font-weight="{weight}">{escape(str(value))}</text>')

    def line(x, y, x2, y2, color="#161616", width=1):
        parts.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')

    def pos(k):
        return 195 + k * 5.54 / 1000

    label(8, 23, "Species", 18, "start", "bold")
    label(169, 23, "Target", 18, "end", "bold")
    label(472, 23, "Candidate pairs needed to reach the target", 18, "middle", "bold")
    label(843, 23, "Mean K", 18, "end", "bold")
    label(952, 23, "Fewer", 18, "end", "bold")
    for k in range(0, 100001, 20000):
        x = pos(k)
        line(x, 36, x, 203, "#ceced1" if k < 100000 else "#151515", 1 if k < 100000 else 1.7)
        label(x, 227, f"{k // 1000}K" if k else "0", 17)
    for i, row in enumerate(rows("matched_budget.csv")):
        y = 62 + i * 56
        label(8, y + 6, row["Species"], 19, "start")
        label(169, y + 6, f"{int(row['Target hits']):,}", 19, "end")
        mean = float(row["Mean K"])
        parts.append(f'<rect x="195" y="{y-12}" width="554" height="24" fill="#e9edef"/>'
                     f'<rect x="195" y="{y-12}" width="{pos(mean)-195}" height="24" fill="#629ec8"/>')
        for seed, offset in zip((42, 43, 44), (0, -8, 8)):
            x = pos(int(row[f"Seed {seed}"]))
            parts.append(f'<circle cx="{x}" cy="{y+offset}" r="4.9" fill="white" '
                         'stroke="#101010" stroke-width="1.8"/>')
        label(843, y + 6, f"{mean:,.0f}", 19, "end")
        label(952, y + 6, f"{float(row['Reduction (%)']):.1f}%", 19, "end", "bold")
    line(195, 36, 195, 201)
    line(195, 201, pos(100000), 201)
    line(pos(100000), 36, pos(100000), 201)
    label(472, 252, "Global screening budget (pairs)", 18)
    return "".join(parts) + "</svg>"


def screening():
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-label="Human H@100K and single-GPU retrieval time" viewBox="0 0 900 416" '
        'width="900" height="416" font-family="Arial, Helvetica, sans-serif" '
        'font-size="16" fill="#000"><rect width="900" height="416" fill="white"/>'
    ]

    def x(minutes):
        return 88 + 774 * math.log(minutes / 0.76) / math.log(190 / 0.76)

    def y(hits):
        return 354 - 305 * hits / 2000

    def label(a, b, value, size=16, anchor="start", weight=400):
        parts.append(f'<text x="{a:.2f}" y="{b:.2f}" font-size="{size}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>')

    def line(a, b, c, d, color="#000", width=1):
        parts.append(f'<path d="M{a:.2f} {b:.2f} L{c:.2f} {d:.2f}" stroke="{color}" '
                     f'stroke-width="{width}" fill="none"/>')

    label(88, 25, "Known interactions in the top 100,000 pairs", 18, weight=600)
    for t in range(0, 2001, 500):
        line(88, y(t), 862, y(t), "#dfe4e7")
        label(75, y(t) + 5, f"{t:,}", 16, "end")
    for t in (1, 2, 5, 10, 20, 50, 100, 150):
        line(x(t), 354, x(t), 359)
        label(x(t), 378, str(t), 16, "middle")
    line(88, 49, 88, 354, width=1.2)
    line(88, 354, 862, 354, width=1.2)
    label(475, 403, "Single-GPU wall-clock time (min, log scale)", 16, "middle")
    symbols = [
        ("#375ab1", '<circle r="6.2"/>', 15, -7, "start"),
        ("#c44e17", '<path d="M0 -9 L9 0 L0 9 L-9 0Z"/>', 17, -7, "start"),
        ("#676b70", '<rect x="-5.5" y="-5.5" width="11" height="11"/>', 0, -32, "middle"),
        ("#19826d", '<path d="M0 -7.5 L7 5.5 L-7 5.5Z"/>', 15, -7, "start"),
        ("#836091", '<path d="M-6 -3 L0 -7 L6 -3 L6 3 L0 7 L-6 3Z"/>', -16, -7, "end"),
    ]
    # Use the original sample SD for plotting. The displayed summary rounds it to one decimal.
    seed_sd = stdev(float(r["H@100K"]) for r in rows("recovery_by_run.csv")
                    if r["Species"] == "Human" and " seed " in r["Model"])
    for row, (color, symbol, dx, dy, anchor) in zip(rows("screening_time.csv"), symbols, strict=True):
        name = row["Method"]
        seconds = float(row["Time (s)"])
        hits = float(row["Formal H@100K"])
        sd = seed_sd if row["Formal H@100K SD"] else 0
        px, py = x(seconds / 60), y(hits)
        if sd:
            lo, hi = y(hits - sd), y(hits + sd)
            line(px, lo, px, hi, width=1.7)
            for cap in (lo, hi):
                line(px - 5, cap, px + 5, cap, width=1.7)
        parts.append(f'<g transform="translate({px:.2f},{py:.2f})" fill="{color}" '
                     f'stroke="black" stroke-width="0.8"><title>{escape(name)} · '
                     f'{hits:,.0f} hits · {seconds:.2f} s</title>{symbol}</g>')
        label(px + dx, py + dy, name, 16 if sd else 17, anchor, 700 if sd else 500)
        label(px + dx, py + dy + 19, f"{hits:,.0f}", 16, anchor)
    return "".join(parts) + "</svg>"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without writing")
    parser.add_argument("--out", type=Path, default=HERE, help="directory for Figures 2 and 3")
    args = parser.parse_args()
    if args.check:
        diagram = ElementTree.parse(HERE / "fig1.svg")
        if "λ" not in diagram.getroot().itertext():
            raise SystemExit("Missing auxiliary loss coefficient in fig1.svg")
        print("Verified fig1.svg markup and loss coefficient")
    for name, svg in (("fig2.svg", shortlist()), ("fig3.svg", screening())):
        target = args.out / name
        if args.check:
            if target.read_text(encoding="utf-8").strip() != svg:
                raise SystemExit(f"Mismatch in {name}")
            print(f"Verified {name}")
        else:
            args.out.mkdir(exist_ok=True, parents=True)
            target.write_text(svg, encoding="utf-8")
            print(f"Wrote {name}")
    if args.check:
        svg = (HERE / "fig4.svg").read_text(encoding="utf-8")
        ElementTree.fromstring(svg)
        training_metrics.check(svg)
        print("Verified fig4.svg data, summary statistics and annotations")
