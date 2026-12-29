# Shortlist coverage (Table 2)

Count each endpoint of every shortlisted pair once. Coverage is the fraction of the entire catalog that appears in the list. To measure concentration, rank proteins by their endpoint counts and sum the largest 1% of counts, rounding the number of proteins up. In the human panel this gives 204 of 20,315 proteins and 200,000 endpoints at K = 100,000.

From the repository root, use the unmasked packed score vector and its matching [evaluation panel](../evaluation/README.md). Indices in the panel must refer to the same FASTA order as the scores.

```bash
python -m analysis.coverage --scores runs/human-42.npy --labels data/human.npz \
    --top 100000 --out runs/human-42-coverage.json
```

The script excludes blocked pairs before ranking. At a tied cutoff, it selects pairs in ascending packed index order for endpoint counts. Expected hits use fractional credit across the full tie. Each seed has its own shortlist and its own set of frequent proteins. Average the resulting statistics across seeds to obtain the RunePPI row.

For an exact archived input, add `--reference RunePPI-42` or another model ID from the [per-run records](../results/human_coverage_by_run.csv). This checks the score digest, the human panel arrays and the result. Without archived vectors, run `python results/verify.py` to check the table against the recorded per-run counts.

After running the [offline example](../README.md#offline-example), try the same calculation on five eligible pairs.

```bash
python -m analysis.coverage --scores runs/demo/screen/scores.npy --labels runs/demo/pairs.npz --top 5
```
