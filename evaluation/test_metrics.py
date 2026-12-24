"""Offline tests with synthetic scores only. Run python -m unittest evaluation.test_metrics."""
import itertools
import math
import unittest
import numpy as np

from . import metrics as m
from .evaluate import retrieval


def direct_hits(scores, positive, k):
    k = min(k, len(scores))
    cut = np.partition(scores,-k)[-k]
    share = (k-(scores>cut).sum()) / (scores==cut).sum()
    return float((positive>cut).sum() + share*(positive==cut).sum())


class TestMetrics(unittest.TestCase):
    def test_expected_mrr(self):
        for width in range(1,10):
            for k in range(1,width+1):
                for above in (0,3,55):
                    all_ranks = itertools.combinations(range(1,width+1),k)
                    brute = np.mean([1/(above+t[0]) for t in all_ranks])
                    self.assertAlmostEqual(m.reciprocal(above,width,k),brute,places=12)
        self.assertAlmostEqual(m.reciprocal(0,20314,1),np.mean(1/np.arange(1,20315)))

    def test_graphs(self):
        rng=np.random.default_rng(76)
        n=480
        edges=np.column_stack(np.triu_indices(n,1))
        order=rng.choice(len(edges),7500,replace=False)
        block=edges[np.sort(order[:2500])]
        pairs=edges[np.sort(order[2500:])]
        for categories,dtype in ((1,'float32'),(7,'float64'),(20000,'float32')):
            x=rng.integers(categories,size=len(edges)).astype(dtype)
            mask=rng.random(n)<.8
            for kind,v,h,e,b in [('common',x.copy(),n,pairs,block),
                                 ('entity_new',*m.restrict(x,mask,pairs,block))]:
                matrix=np.full((n,n),-np.inf)
                matrix[tuple(edges.T)]=matrix[tuple(edges[:,::-1].T)]=x
                matrix[tuple(block.T)]=matrix[tuple(block[:,::-1].T)]=-np.inf
                if kind=='entity_new':
                    matrix=matrix[mask][:,mask]
                details={}
                ans,first,last=m.evaluate(v,h,e,b,kind,details)
                np.testing.assert_array_equal(details['pairs'],e)
                np.testing.assert_array_equal(details['first'],first)
                np.testing.assert_array_equal(details['last'],last)
                np.testing.assert_array_equal(details['queries'],np.unique(e))
                self.assertAlmostEqual(details['mrr'].mean(),ans['mrr'],places=13)
                raw=matrix[np.triu_indices(h,1)]
                full=raw[np.isfinite(raw)]
                truth=matrix[tuple(e.T)]
                for key,val in ans['hits'].items():
                    self.assertAlmostEqual(val,direct_hits(full,truth,int(key)),places=8)
                if kind=='common':
                    k=ans['slots250']
                    self.assertGreaterEqual(direct_hits(full,truth,k)+1e-9,250)
                    self.assertLess(direct_hits(full,truth,k-1),250)
                else:
                    k=math.ceil(len(full)/1000)
                    self.assertAlmostEqual(ans['h01pct'], direct_hits(full,truth,k))
                vals=[]
                for q in np.unique(e):
                    partners=e[(e==q).any(axis=1)].sum(axis=1)-q
                    scores=matrix[q,np.isfinite(matrix[q])]
                    y=matrix[q,partners]
                    vals.append([direct_hits(scores,y,k)/len(y)
                                 for k in (10,50,100,math.ceil(len(scores)/100))])
                np.testing.assert_allclose(np.mean(vals,axis=0),
                                           [ans[k] for k in ('r10','r50','r100','r1pct')],atol=1e-12)
                np.testing.assert_allclose(vals,np.column_stack([details[key] for key in
                                           ('r10','r50','r100','r1pct')]),atol=1e-12)

    def test_distant_independent_rerank(self):
        # Best globally is absent in this induced subgraph and its runner-up is blocked.
        n=8
        edges=np.column_stack(np.triu_indices(n,1)).astype('int64')
        x=np.zeros(len(edges),dtype=np.float32)
        mask=np.isin(np.arange(n),[1,3,4,7])
        blocked=np.array([[1,3],[3,6]],dtype='int64')
        pairs=np.array([[0,1],[1,7],[3,4],[4,7]],dtype='int64')
        x[m.pack(n,pairs)]=[10,5,2,2]
        x[m.pack(n,blocked)]=9
        original=x.copy()
        details={}
        ans=m.strict_scores(x,mask,pairs,blocked,'sequence_distant',details)
        self.assertEqual(tuple(ans[k] for k in ('proteins','candidates','positives','queries')),(4,5,3,4))
        self.assertEqual(ans['h01pct'],1)
        for key,expected in dict(pairs=pairs[1:],queries=[1,3,4,7],degree=[1,1,2,2],
                                 first=[1,2,2],last=[1,3,3],
                                 partner_ids=[7,4,3,7,1,4],eligible=[2,2,3,3],
                                 partner_first=[1,1,1,1,1,2],partner_last=[1,1,2,2,1,2]).items():
            np.testing.assert_array_equal(details['sequence_distant_'+key],expected)
        np.testing.assert_array_equal(x,original)

    def test_targets_and_immutable_scores(self):
        data = dict(pairs=np.array([[0, 1], [2, 3]], dtype=np.int64),
                    blocked=np.array([[1, 3]], dtype=np.int64))
        x = np.array([1, 3, 1, 1, 9, 1], dtype=np.float32)
        x.flags.writeable = False
        out = retrieval(x, data, target=1)["common"]
        self.assertEqual(out["candidates"], 5)
        self.assertEqual(out["minimum_budget"], 3)
        self.assertEqual(out["hits"]["10000"], 2)
        self.assertEqual(x[4], 9)
        with self.assertRaises(ValueError):
            retrieval(x, dict(data, blocked=data["pairs"]), target=1)
        with self.assertRaises(ValueError):
            retrieval(x, dict(data, pairs=data["pairs"][::-1]))
        with self.assertRaises(ValueError):
            retrieval(x, data, target=3)


if __name__ == "__main__":
    unittest.main()
