# RunePPI

**Learning to rank protein pairs for efficient proteome-wide interaction screening**

RunePPI ranks protein pairs for follow-up using amino acid sequences alone. It can produce a single shortlist across a proteome or retrieve candidate partners for an individual protein.

The model encodes each protein independently with a shared ESM-2 encoder. It averages normalized residue vectors and scores pairs with a symmetric query–key (QK) head. During training, the current QK scores identify high-scoring unlabeled partners across the training catalog. Two ranking terms compare known partners with labeled negatives and mined candidates, respectively. At inference, the same QK head scores all pairs by matrix multiplication.

![RunePPI shared encoder, symmetric matching and dynamic candidate selection](figures/fig1.svg)

## Known interactions recovered in the top 100,000

| Proteome | Eligible pairs | Known interactions | RunePPI, mean ± SD | Best external method |
| --- | ---: | ---: | ---: | ---: |
| Human | 205,920,101 | 70,580 | 1,736.0 ± 60.8 | 902 (LoGoPPI) |
| Yeast | 21,975,135 | 11,288 | 2,297.3 ± 133.2 | 2,014 (LoGoPPI) |
| Fly | 95,419,917 | 10,916 | 450.7 ± 36.6 | 294 (LoGoPPI) |

Each model ranks the same eligible pairs within a species. H@K counts documented interactions recovered among the top K pairs. RunePPI results are means and sample standard deviations across three independently ranked runs. See [Table 1](results/tables/table_1.csv) for the three main budgets and [Table S1](results/tables/table_S1.csv) for the extended human results.

For the human proteome, RunePPI recovered 902 known interactions with **33,875 pairs** on average, a 66.1% shorter list than the 100,000-pair LoGoPPI reference ([Table S2](results/tables/table_S2.csv)). The top 100,000 RunePPI pairs covered 9,863 distinct proteins on average ([Table 2](results/tables/table_2.csv)). The separate single-GPU timing run took 272.04 seconds for seed 42 ([Table 3](results/tables/table_3.csv)).

## Start here

| Goal | Entry point |
| --- | --- |
| Inspect the eight main tables, seven supplementary tables and per-run statistics | [Results](results/README.md) |
| Run a small CPU example without pretrained weights | [Offline example](#offline-example) |
| Find input revisions and train a model | [Training](training/README.md) |
| Reconstruct screening panels and evaluate retrieval and classification | [Evaluation](evaluation/README.md) |
| Recompute protein coverage and endpoint concentration | [Shortlist analysis](analysis/README.md) |
| Inspect all four vector figures and reproduce the plots | [Figures](figures/README.md) |

The internal run ID `g2` identifies RunePPI in the archived checkpoints. D-SCRIPT validation selected steps 16,000, 14,000 and 15,200 for seeds 42, 43 and 44. The three ablations and the separately trained Bernett Gold model each use seed 42. [Checkpoint records](results/checkpoints.json) give the selection criteria and SHA-256 fingerprints.

## Check the reported results offline

From the root of this repository, use Python 3.10 or newer.

```bash
python results/verify.py
python figures/render.py --check
```

These commands check the reported aggregates, figure inputs and SVGs using the Python standard library. They require no GPU, checkpoint or external dataset.

## Offline example

Install the packages in [requirements.txt](requirements.txt) in a dedicated environment with a suitable PyTorch build. The reference training runs used PyTorch 2.8.0 with CUDA 12.8.

```bash
python -m pip install -r requirements.txt
python -m examples.demo --out runs/demo
python -m unittest discover
```

The [demo](examples/demo.py) creates a temporary, randomly initialized one-layer ESM on CPU. Four artificial sequences give six distinct pairs. Excluding one pair leaves five rows in `runs/demo/screen/shortlist.tsv`. The evaluation report in `runs/demo/report.json` uses one synthetic positive. The example checks the data flow only. Choose a fresh output directory for each run.

To include the one-layer ESM in the test suite, use `TINY_ESM=1 python -m unittest discover` in Bash or set `$env:TINY_ESM='1'` in PowerShell before running the tests.

## Screen a catalog

Use the checkpoint selected by [training](training/README.md) and the matching ESM-2 tokenizer and configuration. Supply one FASTA record per distinct full sequence with a unique identifier. For the human benchmark, use the ordered evaluation catalog documented in [Evaluation](evaluation/README.md). The raw Swiss-Prot input used during training has a different file fingerprint.

```bash
python screen.py --checkpoint /path/to/best-step-16000.pt --model-dir /path/to/esm2 \
    --fasta /path/to/catalog.fasta --top 100000 --out runs/shortlist
```

Use a new output directory and set the budget no higher than the eligible pair count. The default device is a BF16-capable GPU. For small tests, use `--device cpu`. Optional `--exclude masks.npz` reads a sorted, unique, zero-based int64 array named `blocked` with two columns, each row satisfying `i < j`. Its indices refer to the exact FASTA order. Without this option, the command screens all distinct pairs. For benchmark comparisons, use the panel's common exclusions.

The output includes a ranked `shortlist.tsv`, binary scores, pair indices and input hashes. The shortlist orders ties by pair index. For quantitative evaluation, the [metric implementation](evaluation/metrics.py) takes the expected value under uniform tie breaking. Storage for all scores grows quadratically with the number of sequences.

For an archived model, add `--verify-checkpoint g2-42` (or the corresponding [run ID](evaluation/reference.json)) to verify the weights, metadata and ESM configuration. A newly trained model has its own fingerprint. The timings in `screen.json` are local diagnostics. [Table 3](results/tables/table_3.csv) reports a separate wall-clock benchmark of five methods on one NVIDIA RTX PRO 6000 Blackwell Max-Q GPU (250 W).

## Availability, citation and license

This repository includes training, screening and evaluation code, aggregate results and figure data. To run RunePPI on a new catalog, first [train a checkpoint](training/README.md#running). To reconstruct the reference panels, obtain the [evaluation sources](evaluation/sources.json). The repository excludes trained weights, third-party model implementations, source datasets and full score vectors.

Use [CITATION.cff](CITATION.cff) to cite the software and record the commit used in your analysis. The [MIT License](LICENSE) applies to the original RunePPI software and accompanying documentation. Third-party software, datasets and model weights retain their own terms.
