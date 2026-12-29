# RunePPI benchmark results

The CSV tables report recovery of documented interactions. Other eligible pairs
are unlabeled. Hit rates therefore do not estimate the experimental success
rate of new predictions.

## Reading the tables

| Table | Scope |
| --- | --- |
| [1](tables/table_1.csv) | Known interactions among the top 10,000, 100,000 and 1,000,000 pairs for each proteome |
| [2](tables/table_2.csv) | Protein coverage and endpoint concentration among the top 100,000 human pairs |
| [3](tables/table_3.csv) | Single-GPU human screening time from local model loading to the ranked list |
| [4](tables/table_4.csv) | Global and query-level retrieval on two human subgraphs ranked independently |
| [5](tables/table_5.csv) | Human recovery at 100,000 pairs with and without a shared partner in any of four training networks |
| [6](tables/table_6.csv) | Equal-species means of AP and AUROC on five species, plus the separately trained Bernett Gold test |
| [7](tables/table_7.csv) | Partner retrieval for individual proteins. The first five metrics are human results |
| [8](tables/table_8.csv) | Supervision, candidate sampling and scoring ablations |
| [S1](tables/table_S1.csv) | Human recovery over the extended range of global budgets |
| [S2](tables/table_S2.csv) | Shortest lists matching the strongest external method at 100,000 pairs in each catalog |
| [S3](tables/table_S3.csv) | Catalog sizes and reference coverage |
| [S4](tables/table_S4.csv) | Species-specific AP and equal-species AP with endpoint filters |
| [S5](tables/table_S5.csv) | Additional human retrieval metrics with both endpoints restricted |
| [S6](tables/table_S6.csv) | Backbones, training split sizes and objectives |
| [S7](tables/table_S7.csv) | Filtering human D-SCRIPT validation positives for global retrieval |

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
* **Ablations** each use seed 42. The complete method in Table 8 uses the same
  three-seed summary as the main comparison. The yeast and fly columns both
  use H@100K.
* **Timing** uses one run per method on a single RTX PRO 6000 Blackwell Max-Q
  at 250 W. The timed RunePPI checkpoint used seed 42. The recovery axis of [Figure
  3](../figures/fig3.svg) uses the formal evaluation. [screening_time.csv](screening_time.csv)
  retains both the formal and the separate timed hit counts.

[checkpoints.json](checkpoints.json) records the seven checkpoint identities.
RunePPI retains the internal identifiers `g2-42`, `g2-43`, `g2-44` and
`gold-g2-42` in the original evaluation reports and checksum records. For
example, `g2-42`, `RunePPI-42` and `RunePPI seed 42` refer to the same run.
The ablation IDs `supervised_only`, `random_weak` and `cosine` correspond to
the first three rows of Table 8.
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
* [human_coverage_by_run.csv](human_coverage_by_run.csv) records the number of
  distinct proteins among 20,315 and the number of endpoints contributed by
  the 204 most frequent proteins out of 200,000 endpoints. Each list defines
  its own high-frequency proteins. The two frozen ESM-2 pairs tied at the
  cutoff give identical summary statistics. To recompute from packed model
  scores, see [the coverage script](../analysis/coverage.py).
* [shared_partner_by_run.csv](shared_partner_by_run.csv) assigns a human
  reference pair to the shared group when both endpoints have a common
  positive partner within at least one of the RunePPI, RaftPPI, LoGoPPI or
  ProteomeLM-PPI training networks. A two-edge path must lie within a single
  network. Table 5 splits the hits in the same global top 100,000, keeping the
  budget fixed across both groups combined. Section 4.2 uses only RunePPI's
  training network for [its separate breakdown](runeppi_partner_by_seed.csv).
* [development_sources.json](development_sources.json) records source hashes
  and row counts for Table S6. Sizes in that table cover backbones only.
  The asterisk indicates that PPLM-PPI used nine folds per run from the
  474,085-pair pool. Table S7 counts positive validation examples only.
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

The first command checks the tables against the included aggregates. The second
checks all four figures, including the training measurements in Figure 4.
Both run offline using the standard library. See the
[figure instructions](../figures/README.md) for plotting dependencies.

The following optional check requires NumPy and the original formal evaluation
ZIP. It verifies checkpoint identities, recomputes global hits and query recalls
from the 21 sets of rank intervals, checks minimal list lengths and verifies
the ablation recovery counts and score digests used for coverage. The raw run archives are excluded from this
repository. These checks do not run inference or reconstruct the original
screens from individual protein sequences.

```sh
python results/check_ranks.py /path/to/formal-results.zip
```

### Shared training partners

To compute Table 5 for your own human run, install NumPy and PyArrow and follow
the [evaluation guide](../evaluation/README.md) through the command that writes
`runs/human-42-ranks.npz`. Use the original development inputs from
[sources.json](../evaluation/sources.json) and the same human panel. This script
rebuilds the four training graphs, checks the validation flow in Table S7 and
prints the two breakdowns for your run. The four-network split corresponds to
Table 5. The RunePPI training network alone gives the split in Section 4.2.

```sh
D=data/raw/development
python results/check_partners.py --panel data/human.npz --details runs/human-42-ranks.npz \
  --train "$D/dscript/train/human.ppi.qrels.seq.train.csv" \
  --val "$D/dscript/val/human.ppi.qrels.seq.test.csv" \
  --fasta data/raw/human/human.fasta --raft "$D/raft/train.parquet" \
  --logo-pairs "$D/logo-development/human_train_clean.csv" \
  --logo-fasta "$D/logo-development/proteins.fasta" \
  --tuna-pairs "$D/tuna/pairs/human_train.tsv" --tuna-fasta "$D/tuna/seqs/human.fasta"
```

To check the archived rankings against the bundled tables, replace
`--panel data/human.npz --details runs/human-42-ranks.npz` with
`--archive /path/to/formal-results.zip`. The archived ZIP is optional and is
only needed for this comparison and the original rank audit above.

| Original input archive | SHA-256 |
| --- | --- |
| Formal evaluation | `c2fcd5c1db2dc52fc796f8bdf4a5d612993cd5702725b95843bd19e1411fbd81` |
| Single-GPU timing | `06dba48d839557693e81f4fee048b7b7a68d8cefcc18c77cc197b6f30fa96954` |
