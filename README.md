# RunePPI

**Learning to rank protein pairs for efficient proteome-wide interaction screening**

RunePPI (**R**anking with **Un**labeled **E**xamples for protein–protein interaction screening) prioritizes protein pairs for follow-up when only a fraction of the proteome can be examined. It uses amino acid sequences as input.

The model encodes each protein once with a shared ESM-2 encoder. It averages normalized residue vectors and scores pairs with a symmetric query–key head. During training, the model periodically retrieves high-scoring unlabeled partners from the training catalog. A separate ranking term compares them with known partners. The same scoring function produces a global shortlist and per-protein partner rankings.

![RunePPI shared encoder, symmetric matching and dynamic candidate selection](figures/fig1.svg)

## Known interactions recovered in the top 100,000

| Proteome | Eligible pairs | Known interactions | RunePPI, mean ± SD | Best external method |
| --- | ---: | ---: | ---: | ---: |
| Human | 205,920,101 | 70,580 | 1,736.0 ± 60.8 | 902 (LoGoPPI) |
| Yeast | 21,975,135 | 11,288 | 2,297.3 ± 133.2 | 2,014 (LoGoPPI) |
| Fly | 95,419,917 | 10,916 | 450.7 ± 36.6 | 294 (LoGoPPI) |

Each model ranks the same eligible pairs within a species. The counts measure recovery of documented interactions. Other candidates are incompletely labeled. See [Table 1](results/tables/table_1.csv) for all retrieval baselines and [Table S3](results/tables/table_S3.csv) for coverage.

## Start here

| Goal | Entry point |
| --- | --- |
| Inspect the six main tables and five supplementary tables | [Results](results/README.md) |
| Find input revisions and train a model | [Training](training/README.md) |
| Check selected weights and benchmark populations | [Reference fingerprints](evaluation/reference.json) |
| Compute retrieval and classification metrics | [Evaluation](evaluation/README.md) |
| Inspect the vector figures and their data | [Figures](figures/README.md) |

The internal run ID `g2` identifies RunePPI in the archived checkpoints. The D-SCRIPT runs use seeds 42, 43 and 44 with checkpoints selected at 16,000, 14,000 and 15,200 updates. Retrieval metrics are computed separately and averaged across runs. The three ablations and the separately trained Bernett Gold model each use seed 42. The hardware benchmark measures one seed in a separate run.

## Check the reported results offline

From the root of this repository, use Python 3.10 or newer.

```bash
python results/verify.py
python figures/render.py --check
```

These commands check aggregate consistency and the two data-driven SVG figures. They require no GPU or checkpoint. The architecture schematic is a standalone SVG.

## Screen a catalog

Install the packages in [requirements.txt](requirements.txt) in a dedicated environment with a suitable PyTorch build. The reference training runs used PyTorch 2.8.0 with CUDA 12.8.

```bash
python -m pip install -r requirements.txt
python -m unittest discover
```

For an end-to-end CPU test without downloads, run `TINY_ESM=1 python -m unittest discover` in Bash. In PowerShell, set `$env:TINY_ESM='1'` before running the tests. This option uses a randomly initialized one-layer model and four synthetic FASTA records to check the path from scoring to a masked shortlist and a retrieval report.

Use the checkpoint selected by [training](training/README.md) and the matching ESM-2 tokenizer and configuration. Supply one FASTA record per distinct full sequence with a unique identifier. For the human benchmark, use the ordered evaluation catalog documented in [Evaluation](evaluation/README.md). The raw Swiss-Prot input used during training has a different file fingerprint.

```bash
python screen.py --checkpoint /path/to/best-step-16000.pt --model-dir /path/to/esm2 \
    --fasta /path/to/catalog.fasta --top 100000 --out runs/shortlist
```

Use a new output directory and set the budget no higher than the eligible pair count. The default device is a BF16-capable GPU. For small tests, use `--device cpu`. Optional `--exclude masks.npz` reads a sorted, unique, zero-based int64 array named `blocked` with two columns, each row satisfying `i < j`. Its indices refer to the exact FASTA order. Without this option, the command screens all distinct pairs. For benchmark comparisons, use the panel's common exclusions.

The output includes a ranked `shortlist.tsv`, binary scores, pair indices and input hashes. The shortlist orders ties by pair index. For quantitative evaluation, the [metric implementation](evaluation/metrics.py) takes the expected value under uniform tie breaking. Storage for all scores grows quadratically with the number of sequences.

The timings in `screen.json` are local diagnostics. They include first-use imports and depend on the device and filesystem. [Table 2](results/tables/table_2.csv) reports a separate controlled benchmark of five methods on one GPU.

## Data and code availability

This checkout contains portable research code and aggregate data. Full training and evaluation require separately obtained model files, source datasets and prepared benchmark panels. The external baseline implementations, raw predictions, training checkpoints and original cluster orchestration are excluded. See the individual guides for provenance, verification and scope.
