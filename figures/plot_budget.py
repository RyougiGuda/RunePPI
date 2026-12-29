"""Plot Figure 2 from the bundled screening results or verify its source ranks."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

if __package__:
    from .budget_metrics import HERE, ROOT, MARKS, METHODS, SEEDS, read, check_curve
else:
    from budget_metrics import HERE, ROOT, MARKS, METHODS, SEEDS, read, check_curve


RUNS = ['raftppi', 'logoppi', 'proteomelm-ppi', 'esm_mean_cosine',
        'g2-42', 'g2-43', 'g2-44']
NAVY, BAND, BLUE = '#144E81', '#C3DBEE', '#669FCC'
GRID, REF, LINE = '#D9E1E6', '#47525C', '#1D252A'


def hit_curve(first, last, budgets):
    # One-based ranks. A tie contributes a linear fraction to expected H@K.
    unique, idx, size = np.unique(first, return_index=True, return_counts=True)
    right = last[idx]
    assert np.all(unique >= 1) and np.all(right >= unique)
    assert np.all(unique[1:] > right[:-1]) and np.all(size <= right - unique + 1)
    assert np.array_equal(right[np.searchsorted(unique, first)], last)
    total = size.cumsum()
    x = np.column_stack((unique - 1, right)).ravel()
    y = np.column_stack((total - size, total)).ravel()
    return np.interp(budgets, x, y, left=0, right=len(first))


def extract(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != (
        'c2fcd5c1db2dc52fc796f8bdf4a5d612993cd5702725b95843bd19e1411fbd81'):
        raise ValueError('Formal archive checksum mismatch')
    # Dense logarithmic grid, with exact integer budgets at manuscript landmarks.
    # No moving average, fitted response or smoothing of small-budget variation.
    k = np.unique(np.r_[np.rint(np.geomspace(1000, 10_000_000, 8193)),
                        list(MARKS.values()), 5000, 4_000_000, 5_000_000, 6_000_000]).astype('i8')
    all_hits = []
    with ZipFile(archive) as z:
        for run in RUNS:
            with np.load(io.BytesIO(z.read(f'reports/details/{run}-human.npz')),
                         allow_pickle=False) as r:
                first, last = (r[key].astype('i8') for key in ('first', 'last'))
            assert first.shape == last.shape == (70580,)
            all_hits.append(hit_curve(first, last, k))
    hits = np.stack(all_hits)
    best = hits[:4].max(axis=0)
    assert best.min() > 0
    gains = 100 * (hits[4:] / best - 1)
    result = io.StringIO()
    writer = csv.writer(result, lineterminator='\n')
    writer.writerow(['K', *METHODS, *SEEDS, 'best_baseline', 'mean_gain_pct',
                     'min_gain_pct', 'max_gain_pct'])
    for i, x in enumerate(k):
        names = '/'.join(name for name, h in zip(METHODS, hits[:4]) if h[i] == best[i])
        writer.writerow([x, *hits[:, i], names, gains[:, i].mean(), gains[:, i].min(), gains[:, i].max()])
    result.seek(0)
    check_curve(list(csv.DictReader(result)))
    return result.getvalue()


def label(fig, x, y, s, size=9.0, weight='normal', align='left'):
    return fig.text(x, y, s, ha=align, va='center', color='black',
                    fontsize=size, weight=weight)


def heading(fig, letter, title, y):
    label(fig, .012, y, letter, 13.5, 'bold')
    label(fig, .064, y, title, 11.4, 'bold')


def panel_a(fig, rows):
    k = np.array([int(r['K']) for r in rows])
    mean, low, high = (np.array([float(r[field + '_gain_pct']) for r in rows])
                       for field in ('mean', 'min', 'max'))
    heading(fig, 'A', 'Relative gain in human interaction recovery across screening budgets', .958)
    ax = fig.add_axes([.108, .506, .855, .389])
    ax.set_xscale('log')
    ax.set_xlim(1e3, 1e7)
    ax.set_ylim(-20, 165)
    ax.set_yticks([0, 50, 100, 150])
    ax.set_xticks([1e3, 1e4, 1e5, 1e6, 1e7], ['1K', '10K', '100K', '1M', '10M'])
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis='x', which='minor', width=.4, length=1.8, color=REF)
    ax.tick_params(axis='both', which='major', pad=3.4)
    ax.set_xlabel('Candidate pairs screened, K (log scale)', labelpad=5, fontsize=9.4)
    ax.set_ylabel('Gain over best baseline at K (%)', fontsize=9.4, labelpad=5)
    ax.spines[['top', 'right']].set_visible(False)
    for y in (50, 100, 150):
        ax.axhline(y, color=GRID, lw=.53, zorder=0)
    ax.axhline(0, color=REF, lw=.78, ls=(0, (3.5, 2.5)), zorder=1)
    ax.fill_between(k, low, high, color=BAND, lw=0, zorder=2)
    ax.plot(k, mean, color=NAVY, lw=1.54, zorder=3)
    ax.legend(handles=[Line2D([], [], color=NAVY, lw=1.55, label='RunePPI mean'),
                       Patch(fc=BAND, ec='none', label='Range across three seeds')],
              loc='upper right', bbox_to_anchor=(1.004, .992), borderpad=.25,
              frameon=True, framealpha=1, facecolor='white', edgecolor='none',
              fontsize=8.65, labelspacing=.58, handlelength=2,
              handletextpad=.7)
    # Label exact values at the main, high-cost and widest budgets.
    for budget, offset, align in [(1e4, (0, -23), 'center'), (1e5, (11, 18), 'left'),
                                  (1e6, (-3, 34), 'right'), (1.6e6, (9, 44), 'left'),
                                  (1e7, (-3, 20), 'right')]:
        idx = np.searchsorted(k, budget)
        assert k[idx] == budget
        val = mean[idx]
        ax.plot(budget, val, 'o', ms=5.1, mec='white', mew=.72, mfc=NAVY, zorder=6, clip_on=False)
        text = f'{val:+.1f}%'.replace('-', '−')
        if budget == 1.6e6:
            text += ' at 1.6M'
        ax.annotate(text, xy=(budget, val), xytext=offset, textcoords='offset points',
                    ha=align, va='center', fontsize=8.7, weight='bold', color='black',
                    bbox=dict(boxstyle='square,pad=0.12', facecolor='white', edgecolor='none'),
                    arrowprops=dict(arrowstyle='-', color=REF, lw=.63, shrinkB=3, shrinkA=2),
                    zorder=5, annotation_clip=False)


def panel_b(fig):
    heading(fig, 'B', 'Shortlist length at matched recovery', .369)
    rows = read(ROOT / 'matched_budget.csv')
    x0, x1 = .266, .697
    ax = fig.add_axes([x0, .097, x1-x0, .181])
    ax.set_xlim(0, 100_000)
    ax.set_ylim(-.5, 2.5)
    for x, align, text in [(.024, 'left', 'Species'), (.232, 'right', 'Target hits'),
                           ((x0+x1)/2, 'center', 'Pairs needed by RunePPI'),
                           (.826, 'right', 'Mean K'), (.979, 'right', 'Reduction')]:
        label(fig, x, .303, text, 8.8, 'bold', align)
    ax.set_yticks([])
    ax.set_xticks(np.arange(0, 100_001, 20_000), ['0', '20K', '40K', '60K', '80K', '100K'])
    ax.tick_params(axis='x', labelsize=8.35, pad=3)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x', lw=.52, color=GRID)
    ax.axvline(100_000, color=LINE, lw=.93, zorder=4, clip_on=False)
    for i, row in enumerate(rows):
        y = 2-i
        center = .097 + (y+.5)*.181/3
        seeds = np.array([int(row[f'Seed {s}']) for s in [42, 43, 44]])
        avg = seeds.mean()
        reduction = 100*(1-avg/100_000)
        assert abs(avg-float(row['Mean K'])) < 1e-7
        assert abs(reduction-float(row['Reduction (%)'])) < 1e-7
        label(fig, .024, center, row['Species'], 9.25)
        label(fig, .232, center, f"{int(row['Target hits']):,}", 9.25, align='right')
        label(fig, .826, center, f'{avg:,.0f}', 9.25, align='right')
        label(fig, .979, center, f'{reduction:.1f}%', 9.45, 'bold', 'right')
        ax.barh(y, 100000, height=.48, color='#E8EDF1', lw=0)
        ax.barh(y, avg, height=.48, color=BLUE, lw=0)
        ax.scatter(seeds, y+np.array([0,.187,-.187]), s=18, fc='white',
                   ec=LINE, lw=.89, zorder=4)
    line = Line2D([.693,.727], [.369,.369], transform=fig.transFigure, c=BLUE,
                  lw=6.5, solid_capstyle='butt')
    fig.add_artist(line)
    label(fig,.739,.369,'Mean',8.5)
    fig.add_artist(Line2D([.829], [.369], transform=fig.transFigure,
                         marker='o', ms=4.2, mfc='white', mec=LINE, mew=.89))
    label(fig,.844,.369,'Individual seeds',8.5)
    return label(fig, .50, .022, 'For each species, the target is the best baseline’s hit count among its top 100,000 pairs.',
                 8.45, align='center')


def render(rows=None):
    if rows is None:
        rows = read(HERE / "human_budget.csv")
    check_curve(rows)
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.size': 9,
        'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'xtick.labelsize': 8.75, 'ytick.labelsize': 8.75,
        'axes.linewidth': .65, 'xtick.major.size': 3, 'ytick.major.size': 3,
        'xtick.major.width': .6, 'ytick.major.width': .6, 'text.color': 'black',
        'xtick.color': 'black', 'ytick.color': 'black', 'axes.labelcolor': 'black',
        'lines.solid_joinstyle': 'round', 'lines.solid_capstyle': 'round',
        'svg.fonttype': 'path', 'svg.hashsalt': 'RunePPI-Figure-2-preview',
        'pdf.fonttype': 42, 'savefig.facecolor': 'white',
    })
    fig = plt.figure(figsize=(7.55,5.4))
    panel_a(fig, rows)
    panel_b(fig)
    buf = io.StringIO()
    fig.savefig(buf, format="svg", metadata={"Date": None})
    plt.close(fig)
    return "\n".join(line.rstrip() for line in buf.getvalue().splitlines()) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "fig2.svg")
    parser.add_argument("--archive", type=Path, help="Recompute Panel A from the original evaluation ZIP")
    parser.add_argument("--csv-out", type=Path, help="Save recalculated CSV to a new file")
    parser.add_argument("--check", action="store_true", help="Check exact rendering in the same environment")
    args = parser.parse_args()
    if args.csv_out and (not args.archive or args.check or args.out.resolve() == args.csv_out.resolve()):
        parser.error("--csv-out needs --archive, a different path from --out and no --check")
    rows = None
    if args.archive:
        raw = extract(args.archive)
        rows = list(csv.DictReader(io.StringIO(raw)))
        if args.check and raw != (HERE / "human_budget.csv").read_text(encoding="utf-8"):
            raise SystemExit("The recomputed budget CSV differs from human_budget.csv")
        if args.csv_out:
            args.csv_out.parent.mkdir(parents=True, exist_ok=True)
            with args.csv_out.open("x", encoding="utf-8", newline="") as stream:
                stream.write(raw)
    svg = render(rows)
    if args.check:
        if args.out.read_text(encoding="utf-8") != svg:
            raise SystemExit("Figure 2 rendering differs. Use render.py --check for portable checks.")
        print(f"Verified {args.out.name} with Matplotlib {mpl.__version__}")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(svg, encoding="utf-8", newline="\n")
        print(f"Wrote {args.out.name}")
