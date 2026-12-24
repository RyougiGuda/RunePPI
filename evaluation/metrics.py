"""Compute publication metrics directly from newly generated upper-triangle scores."""
from functools import lru_cache

from .utils import check

KS = (1000, 10000, 50000, 100000, 1000000, 1500000, 1600000, 10000000)
TIES = 'Uniform ordering within each score tie for global hits, partner recall and MRR.'
STRICT = {'entity_new':(3152,4965976,517,418),
          'sequence_distant':(2038,2075703,129,145)}


def pack(n, pairs):
    import numpy as np
    check(pairs.dtype == np.int64 and pairs.ndim == 2 and pairs.shape[1] == 2,
          'Expected a two-column int64 pair array')
    a, b = pairs.T
    check(np.all((0 <= a) & (a < b) & (b < n)), 'Invalid unordered pair')
    ids = a * (2*n - a - 1) // 2 + b - a - 1
    check(np.all(np.diff(ids) > 0), 'Pair order or uniqueness mismatch')
    return ids


def at_k(first, last, k):
    """Expected true positives at an integer budget, using 1-based tie intervals."""
    import numpy as np
    return float(np.clip((k - first + 1) / (last - first + 1), 0, 1).sum())


def slots(first, last, target=250):
    """Minimum integer budget reaching target in expectation, using exact tie arithmetic."""
    import numpy as np
    check(0 < target <= len(first), 'Not enough positives for requested target')
    f = int(np.partition(first, target-1)[target-1])
    in_group = first == f
    n = int(in_group.sum())
    width = int(last[in_group][0]) - f + 1
    needed = target - int((first < f).sum())
    check(n <= width and np.all(last[in_group] == f + width - 1), 'Inconsistent tie interval')
    return f - 1 + (needed * width + n - 1) // n


def restrict(x, mask, pairs, blocked):
    """Induce a subgraph on the eligible entities BEFORE ranking, retaining both endpoints."""
    import numpy as np
    keep = np.flatnonzero(mask)
    n = len(keep)
    inverse = np.full(len(mask), -1, dtype=np.int64)
    inverse[keep] = np.arange(n)
    def remap(edges):
        return inverse[edges[mask[edges].all(axis=1)]]
    a, b = np.triu_indices(n, 1)
    ids = pack(len(mask), np.column_stack((keep[a],keep[b])))
    return x[ids], n, remap(pairs), remap(blocked)


@lru_cache(maxsize=32768)
def reciprocal(above, width, known):
    """Expected reciprocal rank of the first of known positives in a uniform tie."""
    if width==known:
        return 1.0/(above+1)
    import numpy as np
    # P(first=t) = C(width-t, known-1) / C(width, known). Evaluate by recurrence.
    t = np.arange(1, width-known+1, dtype=np.float64)
    p = np.r_[known/width, (known/width)*np.cumprod((width-t-known+1)/(width-t))]
    return float((p/(above+np.arange(1, len(p)+1))).sum())


def ranks(sorted_scores, truth):
    import numpy as np
    n = len(sorted_scores)
    return (n - np.searchsorted(sorted_scores,truth,side='right') + 1,
            n - np.searchsorted(sorted_scores,truth,side='left'))


def partners(x, n, pairs, size, only10, details=None):
    import numpy as np
    a, b = pairs.T
    q, j = np.r_[a,b], np.r_[b,a]
    order = np.lexsort((j,q))
    q, j = q[order], j[order]
    queries, ix, degree = np.unique(q, return_index=True, return_counts=True)
    catalog = np.arange(n,dtype=np.int64)
    offset = catalog * (2*n-catalog-1)//2
    first, last = np.empty_like(q), np.empty_like(q)
    mrr = []
    for i, start, count in zip(queries, ix, degree):
        lo = np.minimum(i,catalog)
        idx = offset[lo] + np.maximum(i,catalog) - lo - 1
        idx[i] = 0
        row = x[idx]
        row[i] = -np.inf
        seg = slice(start,start+count)
        positive = row[j[seg]]
        row.sort()
        first[seg], last[seg] = ranks(row,positive)
        if not only10:
            best = int(first[seg].argmin()) + start
            mrr.append(reciprocal(int(first[best]-1), int(last[best]-first[best]+1),
                                  int((first[seg]==first[best]).sum())))
    check(np.all((first>=1)&(first<=last)&(last<=size[q])), 'Invalid partner rank')
    result = dict(queries=len(queries))
    if details is not None:
        details.update(queries=queries,degree=degree,eligible=size[queries],
                       partner_ids=j,partner_first=first,partner_last=last)
    budgets = {'r10':10}
    if not only10:
        result['mrr'] = float(np.mean(mrr))
        if details is not None:
            details['mrr'] = np.asarray(mrr,dtype=np.float64)
        budgets.update(r50=50,r100=100,r1pct=(size[q]+99)//100)
    for key,k in budgets.items():
        recovered = np.clip((k-first+1)/(last-first+1),0,1)
        per_query = np.add.reduceat(recovered,ix)/degree
        result[key] = float(np.mean(per_query))
        if details is not None:
            details[key] = per_query
    return result


def evaluate(x,n,pairs,blocked,kind,details=None):
    """Compute local and global recovery on a private, disposable score vector."""
    import numpy as np
    check(x.flags.owndata and x.flags.writeable and not isinstance(x,np.memmap),
          'Need a private, writable score vector')
    check(x.dtype in (np.float32, np.float64), 'Expected float32 or float64 scores')
    for start in range(0, x.size, 4_000_000):
        check(np.isfinite(x[start:start+4_000_000]).all(), 'Nonfinite raw scores')
    ids, forbidden = pack(n,pairs), pack(n,blocked)
    check(len(ids)>0 and not np.isin(ids,forbidden).any(), 'Invalid positive set')
    eligible = n*(n-1)//2 - len(forbidden)
    check(x.shape==(eligible+len(forbidden),), 'Wrong packed score shape')
    x[forbidden] = -np.inf
    size = n - 1 - np.bincount(blocked.ravel(),minlength=n)
    check(size.sum()==2*eligible, 'Invalid candidate mask')
    result = dict(candidates=eligible,positives=len(ids),proteins=n)
    result.update(partners(x,n,pairs,size,kind in ('ablation','external'),details))
    truth = x[ids]
    x.sort()
    check(np.isfinite(x[-eligible]) and (not len(forbidden) or np.isneginf(x[-eligible-1])),
          'Invalid eligible count')
    first,last = ranks(x,truth)
    check(np.all((1<=first)&(first<=last)&(last<=eligible)), 'Invalid global ranks')
    if details is not None:
        details.update(pairs=pairs,first=first,last=last)
    if kind in STRICT:
        result['k01pct'] = (eligible+999)//1000
        result['h01pct'] = at_k(first,last,result['k01pct'])
        ks = (10000,100000)
    elif kind=='ablation':
        ks = (10000,50000,100000)
    elif kind=='external':
        ks = (10000,100000)
    else:
        check(kind=='common','Unknown panel')
        if len(first) >= 250:
            result['slots250'] = slots(first,last)
        ks = KS
    result['hits'] = {str(k):at_k(first,last,k) for k in ks}
    return result,first,last


def strict_scores(x,mask,pairs,blocked,kind,details):
    """Rerank the induced graph and map restricted indices back to the full catalog."""
    import numpy as np
    local = {}
    result,_,_ = evaluate(*restrict(x,mask,pairs,blocked),kind,details=local)
    ids = np.flatnonzero(mask)
    for k in ('queries','partner_ids','pairs'):
        local[k] = ids[local[k]]
    details.update({kind+'_'+k:v for k,v in local.items()})
    return result
