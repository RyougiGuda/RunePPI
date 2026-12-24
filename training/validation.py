"""Human development labels and exact global-budget checkpoint selection."""
from collections import Counter

import numpy as np

from .records import sha, require
from .screen import global_recovery, read_fasta


BUDGETS = (10_000, 100_000)
PRIMARY_BUDGET = 100_000

def pack_indices(starts, rows):
    return starts[rows[:, 0]] + rows[:, 1] - rows[:, 0] - 1


def mapped_development(bench, catalog):
    """Map independently of model scores; exclude all of our training labels."""
    index = {sequence: i for i, sequence in enumerate(catalog)}
    mapping = np.array([index.get(s, -1) for s in bench.sequences], dtype=np.int64)
    train = mapping[bench.pairs['train'][0]]
    train = train[(train >= 0).all(axis=1) & (train[:, 0] != train[:, 1])]
    blocked = {tuple(row) for row in np.sort(train, axis=1).tolist()}
    rows, labels = bench.pairs['val']
    candidates = {}
    audit = Counter()
    for (a, b), label in zip(mapping[rows].tolist(), labels.tolist(), strict=True):
        if min(a, b) < 0:
            audit[f'unmapped_rows_{label}'] += 1
        elif a == b:
            audit[f'self_rows_{label}'] += 1
        else:
            pair = (min(a, b), max(a, b))
            if pair in blocked:
                audit[f'training_overlap_rows_{label}'] += 1
            else:
                candidates[pair] = candidates.get(pair, 0) | (1 << label)
    truth = sorted(pair for pair, flags in candidates.items() if flags == 2)
    if not truth:
        raise ValueError('No mapped human validation positives remain')
    audit['conflicting_unique_validation_pairs'] = sum(flags == 3 for flags in candidates.values())
    audit['known_positive_pairs'] = len(truth)
    audit['excluded_training_pairs'] = len(blocked)
    return np.asarray(sorted(blocked), dtype=np.int64).reshape(-1, 2), np.asarray(truth, dtype=np.int64), dict(audit)


class GlobalValidation:
    def __init__(self, bench, device, expected_digest, tokenize, path):
        if sha(path) != expected_digest:
            raise ValueError('Human validation catalog changed')
        catalog, _ = read_fasta(path)
        if len(catalog) != 20_315:
            raise ValueError('Unexpected human validation catalog size')
        blocked, truth, audit = mapped_development(bench, catalog)
        rows = np.arange(len(catalog), dtype=np.int64)
        self.starts = rows * (2 * len(catalog) - rows - 1) // 2
        self.blocked = pack_indices(self.starts, blocked)
        self.truth = pack_indices(self.starts, truth)
        self.eligible = int(self.starts[-1]) - len(blocked)
        require((self.eligible, len(self.truth)) == (206023498, 3716), 'Human validation counts changed')
        self.device = device
        self.tokens = tokenize(catalog)
        self.identity = {'fasta_sha256': expected_digest, 'proteins': len(catalog),
                         'eligible_pairs': self.eligible, 'mapping_audit': audit,
                         'truth_scope': 'human validation positives, with own labeled training pairs excluded',
                         'budgets': list(BUDGETS), 'primary_budget': PRIMARY_BUDGET}

    def __call__(self, model, metric, step):
        import torch
        from .model import encode_catalog

        with torch.inference_mode():
            n = len(self.starts)
            z = encode_catalog(model, self.tokens, range(n), self.device, tag=f'human_validation_{step}')
            query, key = metric.index_vectors(z.to(self.device))
            packed = np.empty(int(self.starts[-1]), dtype=np.float32)
            for first in range(0, n - 1, 512):
                last = min(first + 512, n - 1)
                block = metric.logit(query[first:last] @ key[first + 1:].T).cpu().numpy()
                if not np.isfinite(block).all():
                    raise ValueError('Non-finite global scores')
                for row in range(first, last):
                    packed[self.starts[row]:self.starts[row + 1]] = block[row - first, row - first:]
        packed[self.blocked] = -np.inf
        return global_recovery(packed, packed[self.truth], self.eligible, BUDGETS)


def pair_metrics(labels, scores):
    from sklearn.metrics import average_precision_score, roc_auc_score
    return dict(pairs=len(labels), positives=int(labels.sum()),
                AP=float(average_precision_score(labels, scores)),
                AUROC=float(roc_auc_score(labels, scores)))


def validation_metrics(vectors, bench, metric):
    import torch
    with torch.no_grad():
        pairs, labels = bench.pairs['val']
        q, k = metric.index_vectors(vectors)
        preds = []
        for start in range(0, len(labels), 2048):
            i, j = pairs[start:start+2048].T
            preds.append(metric.logit((q[i] * k[j]).sum(-1)).cpu())
        scores = torch.cat(preds).numpy()
        # Per-query validation, excluding known training positives, expected ties at K.
        catalog = bench.catalogs['val']
        local = {i: j for j, i in enumerate(catalog)}
        queries = sorted(bench.positive['val'])
        keys = k[catalog].T.contiguous()
        recalls = []
        for start in range(0, len(queries), 256):
            group = queries[start:start+256]
            block = metric.logit(q[group] @ keys).cpu().numpy()
            require(np.isfinite(block).all(), 'Invalid validation score')
            for i, row in zip(group, block):
                skip = {i} | bench.positive['train'].get(i, set())
                truth = [local[j] for j in bench.positive['val'][i] - skip]
                if not truth:
                    continue
                mask = [local[j] for j in skip if j in local]
                row[mask] = -np.inf
                budget = min(100, len(row) - len(mask))
                threshold = np.partition(row, -budget)[-budget]
                frac = (budget - (row > threshold).sum()) / (row == threshold).sum()
                vals = row[truth]
                recalls.append(float(((vals > threshold) + frac * (vals == threshold)).mean()))
    return dict(pair_classification=pair_metrics(labels, scores),
                macro={'Recall@100': float(np.mean(recalls)) if recalls else None}, queries=len(recalls))
