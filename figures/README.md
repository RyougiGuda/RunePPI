# RunePPI figures

Run these commands from the repository root with Python 3.10 or later.
The standard-library check parses Figure 1 and checks its loss coefficient,
rebuilds Figure 3 in memory, and verifies the measurements, summary
statistics and numerical annotations of Figures 2 and 4.

```sh
python figures/render.py --check
```

To regenerate the plots from the bundled CSVs, run the following commands.
Figures 2 and 4 need NumPy and Matplotlib.

```sh
python -m pip install -r figures/requirements.txt
python figures/render.py
python figures/plot_training.py
```

To save a separate copy, use `render.py --out DIRECTORY` for Figures 2 and 3,
or `plot_training.py --out DIRECTORY/fig4.svg` for Figure 4.

## 1. Shared encoder, symmetric scoring and dynamic mining

![RunePPI training workflow and two retrieval tasks](fig1.svg)

The same symmetric QK score ranks candidates during training and supports
both retrieval tasks at inference. The matrix and shortlists are illustrative.
The standalone SVG is the editable source for this diagram.

## 2. Screening budget and recovery of known interactions

![Relative gain in human interaction recovery and shortlist lengths at matched recovery](fig2.svg)

**A.** At each human screening budget K, the reference B(K) is the highest
hit count among the four external baselines. The curve shows
`100 × (mean RunePPI hits − B(K)) / B(K)` in percent. Shading spans the
minimum and maximum gains across three seeds. RaftPPI achieved the highest
baseline hit count at 1K, Frozen ESM-2 at 5K, and LoGoPPI throughout the
10K–10M range. The [source CSV](human_budget.csv) contains 8,200 integer
budgets and tie-aware hit counts for all seven rankings. See
[Table S1](../results/tables/table_S1.csv) for selected budgets.

**B.** Within each species, the target is the largest external baseline hit count at
100,000 pairs. The blue bars give the mean shortest RunePPI list length across
three training seeds. Circles show individual seeds. Reductions are relative
to 100,000 pairs. See
[Table S2](../results/tables/table_S2.csv) and [the source values](../results/matched_budget.csv).

Run `python figures/plot_budget.py --check` for an exact SVG check using
Arial, Matplotlib 3.10.8 and NumPy 2.2.6. Add `--archive /path/to/formal-results.zip`
to also check the CSV against the original human rank intervals. With access
to the [original archive](../results/README.md), regenerate both files in a
new directory using the following command.

```sh
python figures/plot_budget.py --archive /path/to/formal-results.zip \
    --csv-out runs/figure2/human_budget.csv --out runs/figure2/fig2.svg
```

## 3. Human screening time and recovery

![Single-GPU wall-clock time and human hits at 100,000](fig3.svg)

The x-axis shows the wall-clock time of one single-GPU run per method
([Table 3](../results/tables/table_3.csv)). The y-axis shows known interactions
recovered in the formal evaluation ([Table 1](../results/tables/table_1.csv)).
The RunePPI diamond shows the mean of three seeds. Its error bar spans one
sample standard deviation in each direction. The script reads
[timings and formal counts](../results/screening_time.csv) and computes
the standard deviation from [individual runs](../results/recovery_by_run.csv).

## 4. Training dynamics on the human D-SCRIPT validation set

![Validation AP, global recall and the auxiliary-to-supervised gradient norm ratio](fig4.svg)

Panels A and B use [validation measurements](training/validation.csv) every
400 updates. Panel A reports average precision on 52,725 pairs including
4,794 positives. Panel B reports global Recall@100K for the 3,716 eligible
positives ([Table S7](../results/tables/table_S7.csv)). The solid line and
band show the mean and range of the three RunePPI runs (`g2-42`, `g2-43`,
`g2-44`). The dashed line shows Random Weak (`random_weak`, seed 42).
The traces span each run, including evaluations after checkpoint selection.

Panel C uses [gradient probes](training/probes.csv) at step 1 and every 100
updates. For each loss, gradients were averaged over queries in a batch
before computing the norm over all trainable parameters, before clipping.
The plotted ratio is `0.2 × norm_B / norm_A`, where B is the auxiliary loss
and A is the supervised loss. Each [running median](training/median_curves.csv)
uses probes within 1,000 steps on either side of the displayed step.

The [summary values](training/comparison.csv) compare step 8,000 with 14,800,
the last shared validation step. AP and recall changes are in percentage
points, calculated before rounding. Each gradient summary is the median of
the 69 raw ratios in this interval, inclusive. The plotting script computes
these values directly from the validation measurements and gradient probes.

The bundled Figure 4 uses Arial with Matplotlib 3.10.8 and NumPy 2.2.6.
Text is stored as vector outlines. When redrawing, the script falls back to
Liberation Sans and then DejaVu Sans. For an exact SVG comparison in a
matching environment, run `python figures/plot_training.py --check`.
