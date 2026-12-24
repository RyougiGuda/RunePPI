"""Uniform supervision and matched full-catalog candidate controls."""
import hashlib
import numpy as np
import torch
from torch.nn import functional as F

from .model import TEMPERATURE
from .records import require

POS, NEG, WEAK = 2, 8, 8
FIRST, LAST = 21, 200
RANK_WEIGHT = POS / (POS + NEG)
ARMS = ('g2', 'supervised_only', 'random_weak', 'cosine')


def draw(rng, pool, n):
    if len(pool) >= n:
        return rng.choice(pool, size=n, replace=False)
    require(len(pool) > 0, 'Attempt to draw from an empty pool')
    return np.concatenate((rng.permutation(pool), rng.choice(pool, size=n-len(pool))))


def epoch_rows(queries, seed, epoch):
    """Counter-based epoch seed. Position in the epoch follows from the update number."""
    rng = np.random.default_rng([seed, epoch, 0])
    rows = np.full((len(queries), 1 + POS + NEG), -1, dtype=np.int64)
    for row, idx in zip(rows, rng.permutation(len(queries))):
        q, positive, negative = queries[idx]
        row[0] = q
        row[1:1+POS] = draw(rng, positive, POS)
        if negative:
            row[1+POS:] = draw(rng, negative, NEG)
    return rows


def digest(rows):
    return hashlib.sha256(np.asarray(rows, dtype='<i8').tobytes()).hexdigest()


def _catalog(bench):
    by_prefix = {}
    for i in sorted(bench.train_ids):
        by_prefix.setdefault(bench.prefix[i], i)
    catalog = list(by_prefix.values())
    local = {bench.prefix[i]: j for j, i in enumerate(catalog)}
    return catalog, local


def random_pools(bench, seed, step):
    """Uniformly permute eligible candidates per query at each refresh.

    The independent stream leaves the epoch and eight-candidate draws untouched.
    Keep positions 21--200 of the permutation, with the same prefix handling,
    exclusions, order of exclusions and pool sizes as the mined arm.
    """
    catalog, local = _catalog(bench)
    rng = np.random.default_rng([seed, step, 2])
    pools = {}
    mask = np.ones(len(catalog), dtype=bool)
    for q, pos, neg in bench.queries:
        blocked = {bench.prefix[j] for j in [q, *pos, *neg]}
        excluded = [local[prefix] for prefix in blocked]
        mask[excluded] = False
        indices = rng.permutation(np.flatnonzero(mask))[FIRST-1:LAST]
        mask[excluded] = True
        pool = [catalog[j] for j in indices.tolist()]
        names = {bench.prefix[j] for j in pool}
        require(len(pool) >= WEAK, f'Query {q}: only {len(pool)} eligible competitors')
        require(len(pool) == len(names) and blocked.isdisjoint(names), f'Invalid pool for {q}')
        pools[q] = pool
    return pools


@torch.no_grad()
def mine(bench, vectors, metric):
    """Collapse identical input prefixes before ranking and mask all train labels."""
    catalog, local = _catalog(bench)
    qvec, kvec = metric.index_vectors(vectors[catalog])
    pools = {}
    for start in range(0, len(bench.queries), 128):
        block = bench.queries[start:start+128]
        scores = qvec[[local[bench.prefix[q]] for q, _, _ in block]] @ kvec.T
        require(torch.isfinite(scores).all(), 'Invalid mining scores')
        lengths = []
        for row, (q, pos, neg) in enumerate(block):
            excluded = sorted({local[bench.prefix[j]] for j in [q, *pos, *neg]})
            scores[row, excluded] = -torch.inf
            lengths.append(len(catalog) - len(excluded))
        order = scores.argsort(dim=1, descending=True, stable=True)[:, :LAST].cpu().tolist()
        for (q, pos, neg), indices, count in zip(block, order, lengths):
            pool = [catalog[j] for j in indices[FIRST-1:count]]
            blocked = {bench.prefix[j] for j in [q, *pos, *neg]}
            names = {bench.prefix[j] for j in pool}
            require(len(pool) >= WEAK, f'Query {q}: only {len(pool)} eligible competitors')
            require(len(pool) == len(names) and blocked.isdisjoint(names), f'Invalid pool for {q}')
            pools[q] = pool
    return pools


def loss_terms(metric, z, has_negative, arm='g2'):
    """Compute both ranking losses with independent normalizers."""
    require(arm in ARMS, 'Unknown ranking arm')
    n = POS + (NEG if has_negative else 0)
    require(len(z) == 1 + n + (0 if arm == 'supervised_only' else WEAK), 'Draw count mismatch')
    raw = metric.pair(z[0], z[1:])
    positive = raw[:POS] / TEMPERATURE
    a = torch.zeros_like(positive)
    if has_negative:
        a = F.softplus(torch.logsumexp(raw[POS:n] / TEMPERATURE, 0) - positive)
    if arm == 'supervised_only':
        require(has_negative, 'Supervised-only training requires labeled negatives')
        return a.mean(), raw.new_zeros(())
    log_zu = torch.logsumexp(raw[n:] / TEMPERATURE, 0) - positive
    return a.mean(), F.softplus(log_zu).mean()
