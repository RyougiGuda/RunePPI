# Evaluating RunePPI

Run commands from the repository root. The scripts read local files only. Ranking a supplied
score vector requires NumPy. Classification additionally uses scikit-learn. Scoring sequences
uses PyTorch, Transformers and the [training package](../training/README.md). The offline CPU
checks passed with NumPy 2.2.6, scikit-learn 1.7.2, PyTorch 2.7.1 and Transformers 4.57.3.
These are tested versions and do not specify the historical GPU environment.

```bash
python -m unittest evaluation.test_metrics
python -m unittest evaluation.test_score
python -m unittest evaluation.test_prepare
```

## Prepare a reference screening panel

Install NumPy and PyArrow for this step. Obtain the source files listed in
[sources.json](sources.json) from their providers, subject to their terms. Stage each
file as `data/raw/<group>/<key>`, preserving subdirectories in the key. Each run
needs the 12 files in `development` and the files for the selected species. For
example, the human run expects `data/raw/development/raft/train.parquet`,
`data/raw/human/human.fasta` and the other entries under these two groups.
For MIST use the fly physical interaction ZIP from the linked download page.

```bash
python -m evaluation.prepare --raw data/raw --panel human --out data
python -m evaluation.prepare --raw data/raw --panel yeast --out data
python -m evaluation.prepare --raw data/raw --panel fly --out data
```

Each command verifies SHA-256 digests before reading local source data. It rebuilds
the ordered FASTA, maps positive interactions, removes development exposures of both
classes and checks the FASTA and each label array against [reference.json](reference.json).
On success the command writes a new `<panel>.fasta` and `<panel>.npz` for the steps
below. No predictions or model weights are needed to select the panels. Historical
releases matter. Some links, including HGNC and NCBI gene information, point to
changing files. If a checksum differs, obtain the matching snapshot before using
the reference mode. A current download alone may be insufficient.

## Screen a sequence catalog

Supply a local ESM-2 directory with the original configuration and tokenizer, a trusted
`best-step-*.pt` checkpoint and an ordered FASTA. Each FASTA entry must have a unique
identifier and a distinct full sequence. Pair indices refer to FASTA order, starting at zero.
Deduplicate full sequences before constructing the labels or masks. The encoder takes up
to 1,024 residues per sequence. The scorer uses BF16 for CUDA encoding, FP32 for matching
and disables TF32 matrix products. Use `--device cpu` for a small FP32 check.

```bash
python -m evaluation.score --model-dir models/esm2 \
  --checkpoint checkpoints/best-step-16000.pt --fasta data/human.fasta \
  --out runs/human-42.npy
python -m evaluation.evaluate --scores runs/human-42.npy \
  --labels data/human.npz --out runs/human-42-report.json \
  --panel human --details runs/human-42-ranks.npz
```

The scorer creates an unfiltered, one-dimensional float32 array and a JSON sidecar with
the checkpoint, FASTA and output digests. All unordered pairs appear in strict upper-triangle
order, row by row, omitting the diagonal. At 20,315 proteins this is 206,339,455 scores
before exclusions. The evaluator reads the array with a read-only memory map and sorts a
private copy. Allow at least the size of an extra score vector in RAM, plus working memory.
An external model can supply float32 or float64 scores in exactly the same order.

The retrieval label archive is a NumPy `.npz` without Python objects.

| Array | Type and shape | Contents |
| --- | --- | --- |
| `pairs` | int64 (P, 2) | Known eligible interactions |
| `blocked` | int64 (B, 2) | Pair exclusions shared across methods, including any follow-up exclusions |
| `keep` | bool (N,) | Entity-new endpoint eligibility |
| `distant` | bool (N,) | Sequence-distant endpoint eligibility |

Each edge array contains unique rows with `0 <= i < j < N`, sorted by i and then j. Use
an empty `(0, 2)` array when no edges are excluded. Remove all excluded edges from
`pairs`. Every other unrecorded interaction stays in the candidate set.

The optional `--panel human`, `--panel yeast` and `--panel fly` modes require a
verified input layout. They compare score and FASTA digests in the sidecar and check
the label, exclusion and mask arrays against [reference.json](reference.json).
The reference FASTAs use a decimal zero-based header and a single uppercase sequence
line per entry, both with LF endings. Pair array digests use little-endian int64 in C
order. All three archived packages contain `keep`. Only human has `distant`.
For external scores the JSON sidecar must provide `scores_sha256`, `fasta_sha256` and
`checkpoint_sha256`. Each digest is computed on the original file bytes.
An optional `--verify-checkpoint g2-42` flag on **score** checks the archived
RunePPI checkpoint, its metadata and the original ESM-2 configuration and tokenizer.
The fine-tuned checkpoint already includes the encoder weights. Leave this flag out
when evaluating a new run.

For a new catalog, omit `--panel`. Both endpoint masks and the score sidecar are then
optional. Provide `--target 100` to compute the shortest list with 100 expected known
hits, or choose another attainable integer. If using scores from a third party without a
sidecar, independently verify that the score and label orders agree.

## Reference panels

| Panel | Sequences | Eligible pairs | Positives | Queries | Matched target |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human | 20,315 | 205,920,101 | 70,580 | 11,133 | 902 |
| Human, entity-new | 3,152 | 4,965,976 | 517 | 418 | — |
| Human, sequence-distant | 2,038 | 2,075,703 | 129 | 145 | — |
| Yeast | 6,630 | 21,975,135 | 11,288 | 3,946 | 2,014 |
| Fly | 13,815 | 95,419,917 | 10,916 | 4,336 | 294 |

* Human uses the Swiss-Prot catalog and the union of [HI-union](https://interactome-atlas.org/data/HI-union.tsv)
  and [Lit-BM](https://interactome-atlas.org/data/Lit-BM.tsv). Map Ensembl gene identifiers
  to UniProt accessions through HGNC and retain edges with one unambiguous, distinct
  sequence per endpoint.
* Yeast uses the SGD S288C R64-5-1 translated ORF catalog and the union of
  [ValBin-24 and YeRI](https://github.com/CCSB-DFCI/ai-interactome-experimental-assessment/tree/fb05ab3ca2cc0fcaf402bb0df568e95a5158178b/supplementary_tables).
* Fly uses the [FlyBase r6.45](https://s3ftp.flybase.org/genomes/Drosophila_melanogaster/dmel_r6.45_FB2022_02/fasta/)
  longest translation per gene, breaking ties by FBpp identifier. Positive evidence
  combines FlyBi, Lit-BM-20 and 136 reviewed MIST additions. Exclude 287 targeted follow-up
  pairs as well as one pair matched to development data.

Use the same exclusion mask for every method. The reference protocol removes known
supervised training and development pairs of either class from the participating methods
by full sequence. It also matches 1,024-residue prefixes for the in-house model,
PLM-interact and RaftPPI, and 800-residue prefixes for LoGoPPI. Entity-new excludes all
matched endpoints. Sequence-distant excludes endpoints with MMseqs2 matches of at least
40% identity and 80% coverage in both directions to development sequences. Apply the
two masks independently. Each subset induces a new graph on the qualifying proteins,
then reranks both globally and by query.

### Frozen decisions used in panel preparation

* [human_distant.txt](human_distant.txt) lists the 2,038 zero-based indices that
  passed the historical human MMseqs2 screen. The preparation command checks both the
  catalog order and the expanded binary mask. It reuses the original screen rather
  than rerunning the alignments. The original search used `-s 7.5 --alignment-mode 3
  --max-seqs 5000 --min-seq-id 0.4 -c 0.8 --cov-mode 0 -e 100000`.
* [fly_decisions.txt](fly_decisions.txt) stores one inclusion bit per reviewed MIST
  nomination in ascending sequence-index pair order. The builder merges reciprocal
  MIST records, requires at least one direct method code present in the
  [Lit-BM-20 supplement](https://www.nature.com/articles/s41467-023-37876-0)
  and either two eligible codes or two numeric PubMed IDs. It removes pairs already
  represented in the literature or screen tables, including targeted follow-ups.
  Before applying the decisions it verifies the digest of all 817 nominations as
  sorted, tab-separated index pairs with LF endings and no header.
  The original review counted qualifying binary evidence from at least two distinct
  publications or two assay families, checking pair and publication matches in
  BioGRID 5.0.264, FlyBase FB2026_04, IntAct and the authors' MAPPIT supplement.
  A zero leaves a candidate unlabeled. The 136 accepted additions supplement the
  FlyBi and Lit-BM-20 union.

The two files preserve the results of the original alignment and evidence review.
The repository does not redistribute the source datasets, underlying alignment
records, third-party implementations or model weights.

## Reading the metrics

Global hits count known interactions among the highest-scoring eligible pairs. Partner
recall is a macro average over proteins with at least one eligible known partner. The
1% budget rounds up separately for each query. All cutoffs use a uniform ordering
within exact score ties. MRR uses the expected reciprocal rank of the first known
partner in its best tie group. These are retrospective measures of known interaction
recovery. The unlabeled candidates have unknown experimental status.

The matched target is the strongest external baseline's hit count at 100,000 pairs
in that species. The minimum budget is the first integer cutoff attaining it in
expectation. Compute all metrics separately for each training seed, then report their
arithmetic mean and sample standard deviation. The archive uses `g2` in internal run IDs.

## Labeled pair classification

Table 6 uses the releases and cohort checksums in [classification.json](classification.json).
Store the five corrected PPLM-PPI TSVs and five LoGoPPI test FASTAs together in
`data/raw/five/`, named as in their original URLs. The fly TSV has the original
spelling `fly_test.coorrected.tsv`. Include `data/raw/human/human.fasta` and all
`data/raw/development/` inputs from [sources.json](sources.json) for the common
exclusion and sequence checks. Gold only needs its pinned
`data/raw/gold/test-00000-of-00001.parquet`. Use separate new output directories
to keep the fly and yeast classification FASTAs distinct from the screening catalogs.

```bash
python -m evaluation.prepare_pairs --panel five --raw data/raw --out data/five
python -m evaluation.prepare_pairs --panel gold --raw data/raw --out data/gold
```

Within each species, assign indices by first occurrence of each full sequence.
Drop every row of a pair with conflicting labels, keep the first occurrence of
same-label repeats and remove development pairs by the same full-sequence and prefix
rules used in screening. All three checks use unordered sequence pairs. The retained
rows preserve their original orientation. The builder checks the combined sequence
catalog and the ordered rows, including source indices, labels and entity-new flags.
Only then does it apply the archived MMseqs2 decisions in
[classification_masks](classification_masks) and verify the full seven-column digest.
Each digit is one sequence-distant eligibility flag in common-row order. The masks
were checked against all three archived runs. Gold retains every test row and
verifies its release, sequence order, pair indices and labels independently.

| Common test rows | Positive | Negative |
| --- | ---: | ---: |
| Mouse | 4,916 | 49,967 |
| Fly | 4,998 | 49,920 |
| Worm | 4,992 | 49,967 |
| Yeast | 4,984 | 49,955 |
| E. coli | 1,999 | 16,226 |
| Bernett Gold | 26,024 | 26,024 |

Use a separate archive containing `pairs` (rows of zero-based indices) and `labels`
(one binary value per row). Keep row order, orientations and repeats. Optional
`entity_new` and `sequence_distant` boolean vectors select **rows** in this mode.

```bash
python -m evaluation.score --model-dir models/esm2 \
  --checkpoint checkpoints/best-step-16000.pt --fasta data/five/mouse.fasta \
  --pairs data/five/mouse-pairs.npz --out runs/mouse-42.npy
python -m evaluation.evaluate --classification --scores runs/mouse-42.npy \
  --labels data/five/mouse-pairs.npz --out runs/mouse-42-report.json
```

The five-species result is the equal-weight mean of separate AP and AUROC values for
mouse, fly, worm, yeast and E. coli. Bernett Gold uses its own Gold-trained checkpoint
and all 52,048 official test rows (26,024 positives). The Gold score is the head logit.
The other classification runs use raw pair scores.
