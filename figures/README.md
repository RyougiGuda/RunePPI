# RunePPI figures

## 1. Shared encoder, symmetric scoring and dynamic mining

![RunePPI training workflow and two retrieval tasks](fig1.svg)

The matrix and shortlists illustrate the computation. The standalone vector
diagram is editable in an SVG editor.

## 2. Screening budgets at matched recovery

![Matched shortlist lengths](fig2.svg)

Within each species, the target is the largest external hit count at
100,000 pairs. The blue bars give the mean shortest RunePPI list length across
three training seeds. Circles show individual seeds.

## 3. Human screening time and recovery

![End-to-end time and human hits at 100,000](fig3.svg)

The x-axis uses one measured run per method on a single GPU. The y-axis
uses the formal benchmark. The RunePPI diamond shows the mean of three seeds and
the vertical bar is one sample SD in each direction.

To regenerate Figures 2 and 3 from the [summary data](../results/README.md),
run `python figures/render.py` at the repository root. Use
`python figures/render.py --check` to compare without changing files.
Both commands need Python 3.10 or later and the standard library.
