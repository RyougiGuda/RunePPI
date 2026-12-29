"""Render Figure 4 from the validation metrics and gradient probes."""

import argparse
from io import StringIO
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

if __package__:
    from .training_metrics import LEFT, RIGHT, data
else:
    from training_metrics import LEFT, RIGHT, data


NAMES = ("RunePPI (42)", "RunePPI (43)", "RunePPI (44)", "Random Weak (42)")
COLORS = ("#1461A2", "#008577", "#8D52A9", "#D05B0F")
MEAN = "#144E81"
MARKERS = ("o", "s", "^", "D")
PANELS = ((.733, .202), (.445, .202), (.11, .25))
TITLES = ("Pair classification", "Global retrieval", "Weak vs. supervised gradients")


def style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    families = ("Arial", "Liberation Sans", "DejaVu Sans")
    font = next(name for name in families if name in available)
    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": font, "font.size": 9.6, "axes.linewidth": .65,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.pad": 4, "ytick.major.pad": 4,
        "mathtext.fontset": "stixsans", "svg.fonttype": "path",
        "svg.hashsalt": "RunePPI-training", "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "savefig.facecolor": "white",
    })
    return font


def label(fig, x, y, text, size=9.5, bold=False, ha="left"):
    fig.text(x, y, text, fontsize=size, va="center", ha=ha,
             fontweight="bold" if bold else "normal")


def line(fig, x0, x1, y, color="#9CAAB5", lw=.55, **kwargs):
    fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure,
                          color=color, linewidth=lw, **kwargs))


def panel_axes(fig):
    left, right = .096, .676
    axes = [fig.add_axes((left, y, right - left, h)) for y, h in PANELS]
    ticks = np.arange(0, 16_001, 2000)
    for i, (ax, (y, h), title) in enumerate(zip(axes, PANELS, TITLES)):
        label(fig, .018, y + h + .036, "ABC"[i], 14, True)
        label(fig, left - .002, y + h + .036, title, 12.1, True)
        ax.set_xlim(0, 16_000)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.axvspan(LEFT, RIGHT, color="#EDF3F7", linewidth=0, zorder=-4)
        for step in (LEFT, RIGHT):
            ax.axvline(step, color="#9DADB9", linewidth=.7, linestyle=(0, (2.6, 2.6)), zorder=-1)
        ax.grid(axis="y", color="#D8DFE5", lw=.51)
        ax.set_xticks(ticks, [str(t // 1000) for t in ticks])
        ax.tick_params(labelbottom=i == 2, axis="x")
        ax.tick_params(axis="both", labelsize=10.8)
    axes[2].set_xlabel("Training steps (thousands)", fontsize=11.4, labelpad=5)
    return axes


def gradient_panel(fig, ax, curves):
    ax.set_yscale("log")
    ax.set_ylim(.1, 650)
    ax.set_yticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.axhline(1, ls=(0, (3, 3)), c="#41484D", lw=.9)
    ax.set_ylabel(r"$0.2\,\Vert\nabla\mathcal{L}_{B}\Vert\,/\,\Vert\nabla\mathcal{L}_{A}\Vert$",
                  fontsize=12)
    for j, curve in enumerate(curves):
        ax.plot(curve["gx"], curve["ratio"], lw=1.48 if j < 3 else 1.65, c=COLORS[j],
                ls="-" if j < 3 else (0, (4, 1.9)), marker=MARKERS[j], ms=3.6,
                markevery=list(range(2 + j % 3, len(curve["gx"]) - 1, 5)),
                mec="white", mew=.45, zorder=3)
    ax.text(360, 1.35, "Equal norms", fontsize=9.65)
    label(fig, .676, sum(PANELS[2]) + .036, "Running median (±1,000 steps)", 10.1, ha="right")


def validation_panels(fig, axes, curves, average):
    for bottom, height in PANELS[:2]:
        y = bottom + height + .036
        fig.add_artist(plt.Rectangle((.676 - .263, y - .008), .021, .016, color="#C4D9EA",
                                     transform=fig.transFigure, linewidth=0))
        label(fig, .676 - .235, y, "RunePPI range across seeds", 10.4)
    labels = ["Validation AP (%)", "Global Recall@100K (%)"]
    control = curves[-1]
    for i, (ax, key, ylabel) in enumerate(zip(axes[:2], ("ap", "rr"), labels)):
        main = np.stack([curve[key] for curve in curves[:3]])
        ax.set_ylim((0, 103) if i == 0 else (0, 65))
        ax.set_yticks([0, 25, 50, 75, 100] if i == 0 else [0, 20, 40, 60])
        ax.fill_between(average["t"], main.min(0), main.max(0), color="#ACC9E0", alpha=.7, lw=0)
        ax.plot(average["t"], average[key], color=MEAN, lw=1.75, zorder=3)
        ax.plot(control["t"], control[key], color=COLORS[3], ls=(0, (4.2, 2.1)), lw=1.55, zorder=4)
        if i == 1:
            for curve, color, mark in [(average, MEAN, "o"), (control, COLORS[3], "D")]:
                endpoints = [curve[key][curve["t"].index(t)] for t in (LEFT, RIGHT)]
                ax.plot([LEFT, RIGHT], endpoints, linestyle="none", marker=mark, ms=4.6,
                        c=color, mec="white", mew=.6, zorder=5)
        ax.set_ylabel(ylabel, fontsize=10.45)


def ap_inset(ax, curves, average):
    ax.add_patch(plt.Rectangle((LEFT, 90.6), RIGHT - LEFT, 8.8, fill=False, lw=.66,
                               edgecolor="#566675", zorder=6))
    ax.add_patch(plt.Rectangle((3170, 3.8), 12160, 72.7, fc="white", ec="#939FA9",
                               zorder=5, lw=.55))
    ax.plot([LEFT, 6350], [90.6, 76.5], color="#83919D", lw=.6, zorder=5)
    ax.plot([RIGHT, 14900], [90.6, 76.5], color="#83919D", lw=.6, zorder=5)
    ax.text(3420, 48, "Late AP (%)", fontsize=9.55, va="center", zorder=6)
    ax.text(3420, 32, "8k–14.8k", fontsize=9.55, va="center", zorder=6)
    zoom = ax.inset_axes([.42, .18, .51, .51], zorder=7)
    zoom.set_xlim(7900, 14900)
    zoom.set_ylim(93.25, 95.30)
    zoom.set_yticks([93.5, 94, 94.5, 95], ["93.5", "94.0", "94.5", "95.0"])
    zoom.set_xticks([8000, 10000, 12000, 14800], ["8k", "10k", "12k", "14.8k"])
    zoom.tick_params(axis="both", labelsize=9.25, length=1.8, pad=1.6)
    zoom.spines[["top", "right"]].set_visible(False)
    zoom.spines[["bottom", "left"]].set_linewidth(.45)
    zoom.grid(axis="y", color="#DFE5E8", lw=.45)
    zoom.set_axisbelow(True)

    # The displayed interval is shared by all four runs.
    span = slice(average["t"].index(LEFT), average["t"].index(RIGHT) + 1)
    ap = np.stack([curve["ap"][span] for curve in curves[:3]])
    zoom.fill_between(average["t"][span], ap.min(0), ap.max(0), color="#B4CFE4", lw=0)
    for curve, color, pattern in [(average, MEAN, "-"), (curves[-1], COLORS[3], (0, (4, 1.9)))]:
        zoom.plot(curve["t"][span], curve["ap"][span], color=color, lw=1.1, ls=pattern)


def annotations(fig, curves, rows):
    left, right = .71, .978
    top = sum(PANELS[2])
    label(fig, left, top + .005, "Steps 8,000 to 14,800", 11.1, True)
    label(fig, left, top - .024, "Model (seed)", 10.4)
    label(fig, right, top - .024, "Median ratio", 10.4, ha="right")
    line(fig, left, right, top - .044)
    for j, curve in enumerate(curves):
        y = top - .070 - .049 * j
        line(fig, left, left + .033, y, COLORS[j], 1.6, ls="-" if j != 3 else (0, (3, 1.45)))
        fig.add_artist(Line2D([left + .0165], [y], transform=fig.transFigure,
                              color=COLORS[j], marker=MARKERS[j], ms=4.2, mec="white", mew=.4, ls="none"))
        label(fig, left + .045, y, NAMES[j], 10.5)
        label(fig, right, y, f"{curve['late']:.2f}", 10.6, ha="right")
    line(fig, left, right, PANELS[2][0] + .012)
    comparisons = [("RunePPI mean", rows[-1], MEAN), ("Random Weak", rows[-2], COLORS[3])]
    for (y, h), metric in zip(PANELS[:2], ("ap", "r100k")):
        label(fig, left, y + h - .004, "Steps 8,000 to 14,800", 11.1, True)
        line(fig, left, right, y + h - .026)
        for j, (name, row, color) in enumerate(comparisons):
            yy = y + h - .052 - j * .081
            line(fig, left, left + .034, yy, color, 1.7, ls="-" if j == 0 else (0, (3, 1.45)))
            label(fig, left + .045, yy, name, 10.5)
            label(fig, right, yy, f"{row[metric + '_delta_pp']:+.2f} pp", 10.5, True, "right")
            values = f"{row[metric + '_8000_pct']:.2f}%  →  {row[metric + '_14800_pct']:.2f}%"
            label(fig, left + .045, yy - .032, values, 10.4)
        line(fig, left, right, y + .007)


def render():
    curves, average, rows = data()
    font = style()
    fig = plt.figure(figsize=(9.4, 6.65), facecolor="white")
    axes = panel_axes(fig)
    gradient_panel(fig, axes[2], curves)
    validation_panels(fig, axes, curves, average)
    ap_inset(axes[0], curves, average)
    for ax in axes:
        ax.yaxis.set_label_coords(-.103, .5)
    annotations(fig, curves, rows)
    buffer = StringIO()
    fig.savefig(buffer, format="svg", dpi=300, metadata={"Date": None})
    plt.close(fig)
    svg = "\n".join(s.rstrip() for s in buffer.getvalue().splitlines()) + "\n"
    return svg, font


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("fig4.svg"))
    parser.add_argument("--check", action="store_true", help="compare SVGs in the same rendering environment")
    args = parser.parse_args()
    svg, font = render()
    if args.check:
        if args.out.read_text(encoding="utf-8") != svg:
            raise SystemExit(f"Figure 4 differs with {font} and Matplotlib {mpl.__version__}. "
                             "Use render.py --check for platform-independent checks.")
        print(f"Verified {args.out.name} with {font} and Matplotlib {mpl.__version__}")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(svg, encoding="utf-8", newline="\n")
        print(f"Wrote {args.out.name} with {font} and Matplotlib {mpl.__version__}")
