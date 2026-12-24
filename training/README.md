# RunePPI training and checkpoint selection

Use `--arm runeppi` or the default for the main model. The alias `--arm g2` is retained for compatibility. Both write the original `g2` identifier in metadata and checkpoints.

Run commands from the repository root. The code uses `g2` as an internal experiment identifier. Each process trains one seed on one BF16-capable CUDA GPU. The original D-SCRIPT main runs used A100 80 GB GPUs and PyTorch 2.8.0 with CUDA 12.8. Training requires Python 3.10+, PyTorch, NumPy, Transformers, safetensors, scikit-learn and, for Gold, PyArrow. Use a dedicated output directory on a filesystem with enough room for the optimizer, selected weights and temporary checkpoint files.

## Pinned inputs

Supply local copies of the following files. The training CLI never downloads data. The files remain subject to their respective distribution terms. Hashes and revisions are in [records.py](records.py) and [data.py](data.py).

| Argument | Input | Files |
| --- | --- | --- |
| `--model` | [ESM-2 650M](https://huggingface.co/biohub/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c) | `config.json`, `model.safetensors`, `special_tokens_map.json`, `tokenizer_config.json`, `vocab.txt` |
| `--data` for D-SCRIPT | [PLM-Interact cross-species benchmark](https://huggingface.co/datasets/danliu1226/cross_species_benchmarking/tree/19dbed25184466fda5341b5ba70c2560ade1bf85) | `train/human.ppi.qrels.seq.train.csv`, `val/human.ppi.qrels.seq.test.csv` |
| `--fasta` for D-SCRIPT | [Human Swiss-Prot snapshot](https://raw.githubusercontent.com/AndyJZhao/RaftPPI/5dc6c348ee507fd4b4b2ebfbc68e6541cc119b32/data/human_swissprot_oneliner.fasta) | Unmodified FASTA, 20,315 unique sequences |
| `--data` for Gold | [Bernett Gold](https://huggingface.co/datasets/andyjzhao/ppi_gold/tree/c148d4e8f7a39c6ccccf16efc418e50dc96688a0) | `train-00000-of-00001.parquet`, `val-00000-of-00001.parquet` |

Keep the relative paths in the table. D-SCRIPT uses the human file under `val/` as development data despite the `.test.csv` suffix. Gold strips whitespace and converts amino acid sequences to uppercase. The loaders preserve row order. Only the training graph masks self-pairs and excludes negative edges that also carry positive training labels. Both datasets use full sequence identity for the graph and up to 1,024 residues for encoder inputs.

## Running

Set the paths below to your input and run directories. Use separate output directories for all runs. The CPU preflight checks the original bytes, ordering, counts, supervised draw stream and human validation mapping without loading the model into GPU memory.

```bash
ESM=/path/to/esm2
DS=/path/to/dscript
GOLD=/path/to/gold
HUMAN=/path/to/human_swissprot_oneliner.fasta
OUT=/path/to/runs

python -m training.train --dataset dscript --data "$DS" --model "$ESM" --fasta "$HUMAN" --check-inputs
python -m training.train --dataset gold --data "$GOLD" --model "$ESM" --check-inputs
```

Expose one GPU to the process, for example with `CUDA_VISIBLE_DEVICES=0`. The commands below run sequentially in Bash.

```bash
set -e
export CUDA_VISIBLE_DEVICES=0
for seed in 42 43 44; do
  python -m training.train --dataset dscript --data "$DS" --model "$ESM" --fasta "$HUMAN" \
    --arm runeppi --seed "$seed" --output "$OUT/dscript-runeppi-$seed"
done

for arm in supervised_only random_weak cosine; do
  python -m training.train --dataset dscript --data "$DS" --model "$ESM" --fasta "$HUMAN" \
    --arm "$arm" --seed 42 --output "$OUT/dscript-$arm-42"
done

python -m training.train --dataset gold --data "$GOLD" --model "$ESM" \
  --arm runeppi --seed 42 --output "$OUT/gold-runeppi-42"
```

## Model and protocol

- A shared ESM-2 encoder returns the mean of individually L2-normalized residue vectors. The symmetric query–key head starts at negative squared Euclidean distance. The `cosine` control replaces the trainable head with cosine similarity.
- Each update processes up to eight queries. Each query draws two known positives and eight dataset negatives when available. For each positive, compute a log-sum-exp ranking loss separately against the dataset negatives and against eight mined competitors. The temperature is 0.1. The joint loss is the supervised loss plus 0.2 times the mined loss. Queries with no dataset negatives use only the mined term.
- The current model scores the training catalog initially and every 400 updates. Identical encoder input prefixes are collapsed. Each query excludes itself and all training-labeled partners before taking ranks 21–200. The `random_weak` control uses the same positions in a random permutation of the eligible set. The `supervised_only` control omits the second loss entirely.
- AdamW uses 100 warmup updates, cosine decay through eight epochs and a floor of 10% of the peak rates. The encoder and head peak rates are 1e-5 and 3e-4. Each run has a cap of 16,000 updates. Early stopping begins at 10,000 updates and checks for six validation intervals without improvement.
- D-SCRIPT selects the first maximum of exact global Recall@100,000 on human validation data with 3,716 known positive pairs and 206,023,498 eligible pairs. The Gold runs select by validation AP. Training reads neither the cross-species test partitions nor the external screening labels.

## Outputs and resumption

`CHECKPOINT_LOCK.json` records the selected `best-step-*.pt` file and its SHA-256. The selected checkpoint contains `model`, `metric`, `dataset`, `arm`, `seed` and `step`. Use this file for evaluation. The checkpoint retained under `last.pt` contains optimizer and generator state for resuming the run. Use `--resume` with the same arguments and the same code only for a trusted run you created yourself. The restart file includes Python objects. Do not load arbitrary third-party restart files.

To pause, send SIGINT or create `STOP_REQUESTED` in the run directory and wait for the training loop to exit at an update boundary. Remove that marker before resuming. `metrics.json` contains the history and selection decision. The `draws-*.npy` audit files are local run artifacts.

## Verification and scope

```bash
python -m unittest training.test_training -v
```

These CPU tests exercise masking, sampling, score symmetry, both loss gradients, validation selection, ties, early stopping and pause/resume on synthetic data. Optionally set `TINY_ESM=1` to use a randomly initialized, one-layer ESM instead of a small embedding model. No weights or real protein data are needed for the tests.

This portable version reads the pinned CSV and Parquet files directly, replacing the original prebuilt dataset cache. It consolidates the training variants into a single CLI. The new code and input manifest hashes differ from the original run environment. Original restart files are incompatible. Numerical equivalence of full GPU training across environments has not been established.
