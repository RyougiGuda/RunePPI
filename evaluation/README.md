# Evaluating RunePPI

Run commands from the repository root. The scripts read local files only. Ranking a supplied
score vector requires NumPy. Classification additionally uses scikit-learn. Scoring sequences
uses PyTorch, Transformers and the [training package](../training/README.md). The offline CPU
checks passed with NumPy 2.2.6, scikit-learn 1.7.2, PyTorch 2.7.1 and Transformers 4.57.3.
These are tested versions and do not specify the historical GPU environment.

```bash
python -m unittest evaluation.test_metrics
python -m unittest evaluation.test_score
```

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

The original external data, curated mappings, MMseqs2 masks, third-party model
implementations and weights are separate inputs. This package starts with prepared
catalogs and pair indices. The hashes let you check those inputs. They cannot reconstruct
the exact historical datasets by themselves.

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

Use a separate archive containing `pairs` (rows of zero-based indices) and `labels`
(one binary value per row). Keep row order, orientations and repeats. Optional
`entity_new` and `sequence_distant` boolean vectors select **rows** in this mode.

```bash
python -m evaluation.score --model-dir models/esm2 \
  --checkpoint checkpoints/best-step-16000.pt --fasta data/mouse.fasta \
  --pairs data/mouse-pairs.npz --out runs/mouse-42.npy
python -m evaluation.evaluate --classification --scores runs/mouse-42.npy \
  --labels data/mouse-pairs.npz --out runs/mouse-42-report.json
```

The five-species result is the equal-weight mean of separate AP and AUROC values for
mouse, fly, worm, yeast and E. coli. Bernett Gold uses its own Gold-trained checkpoint
and all 52,048 official test rows (26,024 positives). The Gold score is the head logit.
The other classification runs use raw pair scores.
