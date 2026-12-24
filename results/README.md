# RunePPI benchmark results

The CSV tables report recovery of documented interactions. Other eligible pairs
are unlabeled. Hit rates therefore do not estimate the experimental success
rate of new predictions.

## Reading the tables

| Table | Scope |
| --- | --- |
| [1](tables/table_1.csv) | Known interactions among the top 10,000, 100,000 and 1,000,000 pairs for each proteome |
| [2](tables/table_2.csv) | Single-GPU human screening time from local model loading to the ranked list |
| [3](tables/table_3.csv) | Global and query-level retrieval on two human subgraphs ranked independently |
| [4](tables/table_4.csv) | Equal-species means of AP and AUROC on five species, plus the separately trained Bernett Gold test |
| [5](tables/table_5.csv) | Partner retrieval for individual proteins. The first five metrics are human results |
| [6](tables/table_6.csv) | Supervision, candidate sampling and scoring ablations |
| [S1](tables/table_S1.csv) | Human recovery over the extended range of global budgets |
| [S2](tables/table_S2.csv) | Shortest lists matching the strongest external method at 100,000 pairs in each catalog |
| [S3](tables/table_S3.csv) | Catalog sizes and reference coverage |
| [S4](tables/table_S4.csv) | Species-specific AP and equal-species AP with endpoint filters |
| [S5](tables/table_S5.csv) | Additional human retrieval metrics with both endpoints restricted |

CSV files use UTF-8. Display tables use thousands separators and rounded
numbers. The separate summary CSVs keep the available numerical precision.
An em dash denotes an unavailable comparison. Recall and classification scores
are percentages. MRR is on a 0–1 scale. H@K counts reference interactions with
fractional credit for ties across the cutoff. R@K averages recall over queries
with at least one eligible reference partner.

## Which runs are represented?

* **RunePPI** averages independently ranked results from seeds 42, 43 and 44.
  Validation global recall at 100,000 selected steps 16,000, 14,000 and 15,200
  respectively. SD is the sample standard deviation. Scores were never averaged
  across seeds before ranking.
* **Gold** uses its own training split and seed 42. Validation AP selected step
  5,200. Evaluation used all 52,048 official test rows.
* **Ablations** each use seed 42. The complete method in Table 6 uses the same
  three-seed summary as the main comparison. The yeast and fly columns both
  use H@100K.
* **Timing** uses one run per method on a single RTX PRO 6000 Blackwell Max-Q
  at 250 W. The timed RunePPI checkpoint used seed 42. The recovery axis of [Figure
  3](../figures/fig3.svg) uses the formal evaluation. [screening_time.csv](screening_time.csv)
  retains both the formal and the separate timed hit counts.

[checkpoints.json](checkpoints.json) records the seven checkpoint identities.
RunePPI retains the internal identifiers `g2-42`, `g2-43`, `g2-44` and
`gold-g2-42` in the original evaluation reports and checksum records.
Each record distinguishes the selected step from the number of training
steps completed. [catalogs.json](catalogs.json) records the candidate counts
and SHA-256 digests of the references and exclusion masks.

The human reference merges HI-union and Lit-BM. The yeast reference combines
YeRI and ValBin-24. The fly reference combines FlyBi, Lit-BM-20 and the
audited MIST extension. Both endpoints in the entity-new evaluation had to be
absent from the checked supervision and development sets. The sequence-distant
screen removed endpoints with an MMseqs2 match at 40% identity or above and
at least 80% coverage in both directions.

## Supporting measurements

* [recovery_by_run.csv](recovery_by_run.csv) contains the three catalogs ×
  seven rankings. [seed_statistics.csv](seed_statistics.csv) gives per-seed
  results for additional classification and retrieval metrics.
* [matched_budget.csv](matched_budget.csv) provides the per-seed shortest list
  lengths, their mean and the percentage reduction relative to 100,000 pairs.
* [paired_bootstrap.json](paired_bootstrap.json) compares fixed seed-42 and
  LoGoPPI checkpoints by resampling human queries. The interval excludes
  training variation.
* [query_competition.csv](query_competition.csv) covers 7,616 directed records
  where all three seed-42 methods ranked the held-out partner above all mapped
  training negatives. The query weights were assigned before conditioning.
  For example, `ge100_given_win` is the conditional fraction with at least
  100 higher-scoring competitors after excluding known positives, the query itself
  and development pairs. These diagnostic fractions are on a 0–1 scale.

## Recheck the numbers

Run from the repository root with Python 3.10 or newer.

```sh
python results/verify.py
python figures/render.py --check
```

The first command cross-checks the published summaries against the included
aggregates. The second recreates the two quantitative SVGs and compares them
to the stored figures. Both run offline using the standard library.
The architecture diagram is a standalone SVG.

The following optional check requires NumPy and the original formal evaluation
ZIP. It verifies checkpoint identities, recomputes global hits and query recalls
from the 21 sets of rank intervals, checks minimal list lengths and verifies
the external H@100K ablations. The raw run archives are excluded from this
repository. These checks do not run inference or reconstruct the original
screens from individual protein sequences.

```sh
python results/check_ranks.py /path/to/formal-results.zip
```

| Original input archive | SHA-256 |
| --- | --- |
| Formal evaluation | `c2fcd5c1db2dc52fc796f8bdf4a5d612993cd5702725b95843bd19e1411fbd81` |
| Single-GPU timing | `06dba48d839557693e81f4fee048b7b7a68d8cefcc18c77cc197b6f30fa96954` |
