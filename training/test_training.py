"""Offline CPU tests. Set TINY_ESM=1 for a one-layer random ESM."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import Benchmark, dscript_rows, gold_rows
from .model import Retriever, PureQK, Cosine, TEMPERATURE
from .records import read, sha
from .sampling import epoch_rows, digest, loss_terms, mine, random_pools
from .screen import global_recovery
from .validation import mapped_development
from . import train as tr

torch.set_num_threads(1)


def reference_draws(queries, epoch, seed=42):
    """Independently reproduce the sampling stream of labeled pairs."""
    rng = np.random.default_rng([seed, epoch, 0])

    def take(pool, size):
        if len(pool) >= size:
            return rng.choice(pool, size=size, replace=False)
        return np.concatenate([rng.permutation(pool), rng.choice(pool, size=size-len(pool))])

    rows = []
    for i in rng.permutation(len(queries)):
        q, pos, neg = queries[i]
        rows.append([q, *take(pos, 2), *take(neg, 8)])
    return np.asarray(rows, dtype=np.int64)


class Rows(list):
    def __getitem__(self, item):
        return [r[item] for r in self] if isinstance(item, str) else super().__getitem__(item)


def dataset():
    train, val = Rows(), Rows()

    def add(split, i, j, label):
        split.append({'prot_1': f'a{i:03}', 'prot_2': f'a{j:03}', 'label': label})

    # Ten queries give a short last optimizer batch. Include small and large pools.
    for i, n in enumerate((1, 2, 3, 5, 8, 10, 15, 17, 22, 29)):
        if i > 0:
            add(train, i, i-1, 1)
        for j in range(n):
            add(train, i, 10 + (i*11+j) % 60, 0)
    add(val, 100, 101, 1)
    add(val, 101, 102, 0)
    bench = Benchmark(dict(train=train, val=val), {}, 'dscript')
    content = dict(tokens=[torch.tensor([0, 4+i%17, 4+i//17, 2])
                           for i in range(len(bench.sequences))], pad_id=1, special_ids=[0,1,2])
    return bench, content


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=12)
        self.embedding = nn.Embedding(33, 12)
        self.dropout = nn.Dropout(0.1)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.dropout(self.embedding(input_ids)))


def net():
    if os.environ.get('TINY_ESM') == '1':
        from transformers import EsmModel, EsmConfig
        cfg = EsmConfig(vocab_size=33, hidden_size=12, num_attention_heads=2, num_hidden_layers=1,
                        intermediate_size=24, pad_token_id=1, mask_token_id=32, token_dropout=False)
        model = EsmModel(cfg, add_pooling_layer=False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        return Retriever(model)
    return Retriever(Tiny())


class FakeGlobal:
    identity = {'name': 'synthetic'}

    def __call__(self, model, metric, step):
        if metric.logit_bias.requires_grad or metric.logit_bias.item() != 0:
            raise AssertionError('RunePPI must freeze the unused bias at zero')
        # 10K favors step 0. 100K peaks at 2, ties at 4 and drops at 6.
        return [{'budget': 10_000, 'known_positive_recall': .4 - step/50},
                {'budget': 100_000, 'known_positive_recall': {0: .5, 2: .7, 4: .7, 6: .6}[step]}]


def run(path, arm='g2', seed=42, pause=None, maximum=8):
    torch.manual_seed(seed)
    bench, content = dataset()
    model = net()
    path.mkdir(exist_ok=True)
    val = {'pair_classification': {'AP': .9, 'AUROC': .95}, 'macro': {'Recall@100': .5}}
    with contextlib.redirect_stdout(io.StringIO()), patch.object(tr, 'validation_metrics', return_value=val), \
            patch.multiple(tr, MINIMUM=4, MAXIMUM=maximum, PATIENCE=2, WARMUP=1, EVAL=2, SAVE=2, PROBE=2):
        steps = iter(range(10))
        return tr.train(bench, content, model, FakeGlobal(), torch.device('cpu'), path,
                        'dscript', arm, seed, lambda: pause is not None and next(steps) >= pause)


JOBS = [('g2', s) for s in (42, 43, 44)] + [
    (arm, 42) for arm in ('supervised_only', 'random_weak', 'cosine')
]


class TestRunePPITraining(unittest.TestCase):
    def test_source_formats(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp)/'rows.csv'
            csv.write_text('query,text,label\nAAA,BBB,0\nBBB,CCC,1\n', encoding='utf-8')
            parquet = Path(tmp)/'rows.parquet'
            pq.write_table(pa.table({'prot_1': ['a aa', 'bbb'], 'prot_2': ['BBB', 'cCc'],
                                     'label': [0, 1]}), parquet)
            expected = [{'prot_1': 'AAA', 'prot_2': 'BBB', 'label': 0},
                        {'prot_1': 'BBB', 'prot_2': 'CCC', 'label': 1}]
            self.assertEqual(list(dscript_rows(csv)), expected)
            self.assertEqual(list(gold_rows(parquet)), expected)

    def test_global_development_and_ties(self):
        def r(a, b, y):
            return {'prot_1': a, 'prot_2': b, 'label': y}
        bench = Benchmark({'train': [r('A','B',1), r('B','A',0), r('B','C',0)],
                           'val': [r('A','B',1), r('B','C',1), r('C','A',1), r('A','C',1),
                                   r('D','C',1), r('C','D',0), r('C','C',1)]}, {}, 'dscript')
        self.assertEqual(bench.audit['conflicting_unique_nonself_train_pairs_masked'], 1)
        blocked, truth, audit = mapped_development(bench, ['A', 'B', 'C', 'D'])
        self.assertEqual(blocked.tolist(), [[0, 1], [1, 2]])
        self.assertEqual(truth.tolist(), [[0, 2]])
        self.assertEqual(audit['conflicting_unique_validation_pairs'], 1)
        scores = np.array([-np.inf, 3, 2, -np.inf, 2, 1.])
        row = global_recovery(scores, scores[[1,2]], 4, [2])[0]
        self.assertEqual(row['known_positive_hits_expected'], 1.5)

    def test_gold_selection_and_positive_only_queries(self):
        torch.manual_seed(42)
        original, content = dataset()
        data = original.data
        data['train'] = [row for row in data['train'] if row['label'] or row['prot_1'] != 'a000']
        bench = Benchmark(data, {}, 'gold')
        self.assertEqual(bench.no_negative, 1)
        # Gold's synthetic train and validation protein sets are disjoint.
        self.assertFalse(bench.train_ids.intersection(bench.catalogs['val']))
        sequences = {s: t for s, t in zip(original.sequences, content['tokens'])}
        content['tokens'] = [sequences[s] for s in bench.sequences]
        def validation(ap):
            return {'pair_classification': {'AP': ap, 'AUROC': .5}, 'macro': {'Recall@100': .2}}
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.multiple(tr, MAXIMUM=4, EVAL=2, PROBE=2, WARMUP=1), \
                patch.object(tr, 'validation_metrics', side_effect=map(validation, [.4, .6, .5])):
            path = Path(tmp)
            self.assertTrue(tr.train(bench, content, net(), None, torch.device('cpu'), path,
                                     'gold', 'g2', 42, lambda: False))
            lock = read(path/'CHECKPOINT_LOCK.json')
            self.assertEqual((lock['selected_step'], lock['selection_rule']), (2, 'validation_AP'))
            ckpt = torch.load(path/lock['checkpoint'], map_location='cpu', weights_only=True)
            self.assertEqual((ckpt['arm'], ckpt['dataset'], ckpt['seed']), ('g2', 'gold', 42))
            self.assertTrue({'model','metric','step'} <= ckpt.keys())

    def test_labeled_draws(self):
        bench, _ = dataset()
        for epoch in (0, 1, 8, 17, 29):
            fingerprints = set()
            for seed in (42, 43, 44):
                rows = epoch_rows(bench.queries, seed, epoch)
                np.testing.assert_array_equal(rows, reference_draws(bench.queries, epoch, seed))
                fingerprints.add(digest(rows))
            self.assertEqual(len(fingerprints), 3)

    def test_training_masks_and_refresh(self):
        # Alias 0 and 1 share an input prefix. Several other aliases are eligible.
        bench = SimpleNamespace(train_ids=set(range(310)), queries=[(1, [2], [3]), (4, [5], [6])],
                                prefix=[0, 0] + list(range(2, 300)) + list(range(10, 20)))
        vectors = torch.zeros(len(bench.prefix), 1)
        mined = mine(bench, vectors, PureQK(1))
        random = random_pools(bench, 42, 0)
        self.assertEqual(random, random_pools(bench, 42, 0))
        self.assertNotEqual(random, random_pools(bench, 42, 400))
        self.assertNotEqual(random, random_pools(bench, 43, 0))
        for q, p, n in bench.queries:
            blocked = {bench.prefix[j] for j in [q, *p, *n]}
            eligible = sorted(set(bench.prefix) - blocked)
            self.assertEqual(mined[q], eligible[20:200])
            chosen = [bench.prefix[j] for j in random[q]]
            self.assertEqual(len(chosen), 180)
            self.assertEqual(len(set(chosen)), 180)
            self.assertTrue(set(chosen) <= set(eligible))
            self.assertTrue(set(chosen) - set(mined[q]))

    def test_cosine_index_pair_and_mining(self):
        torch.manual_seed(3)
        m = Cosine(6)
        z = torch.randn(280, 6) * torch.rand(280, 1)
        ref = F.cosine_similarity(z[0:1], z, dim=-1)
        torch.testing.assert_close(m.pair(z[0], z), ref)
        q, k = m.index_vectors(z)
        torch.testing.assert_close((q @ k.T)[0], ref)
        bench = SimpleNamespace(train_ids=set(range(280)), queries=[(0, [1], [2])],
                                prefix=list(range(280)))
        expected = (ref[3:].argsort(descending=True, stable=True)[20:200] + 3).tolist()
        self.assertEqual(mine(bench, z, m)[0], expected)

    def test_objectives_and_gradients(self):
        # Independent cross-entropy reference for the two separate rankings.
        for arm in ('g2', 'supervised_only', 'cosine', 'random_weak'):
            with self.subTest(arm=arm):
                torch.manual_seed(17)
                m = Cosine(6) if arm == 'cosine' else PureQK(6)
                if arm != 'cosine':
                    with torch.no_grad():
                        m.delta_q.normal_(std=.1)
                        m.delta_k.normal_(std=.1)
                weak = arm != 'supervised_only'
                z = (torch.randn(19 if weak else 11, 6)*.12).requires_grad_()
                scores = m.pair(z[0], z[1:]) / TEMPERATURE

                def rank(neg):
                    logits = torch.cat([scores[:2, None], neg.expand(2, -1)], dim=1)
                    return F.cross_entropy(logits, torch.zeros(2, dtype=torch.long))

                ref = rank(scores[2:10])
                if weak:
                    ref = ref + .2 * rank(scores[10:])
                a, b = loss_terms(m, z, True, arm)
                if not weak:
                    self.assertEqual(float(b), 0.)
                actual = a + .2*b
                torch.testing.assert_close(actual, ref)
                expected_grad, = torch.autograd.grad(ref, z)
                actual.backward()
                torch.testing.assert_close(z.grad, expected_grad)
                self.assertTrue(torch.isfinite(z.grad).all() and (z.grad.norm(dim=1)>0).all())
                if arm != 'cosine':
                    self.assertTrue(m.delta_q.grad.norm()>0 and m.delta_k.grad.norm()>0)
                self.assertIsNone(m.logit_bias.grad)

    def test_production_schedule(self):
        self.assertEqual((tr.BATCH, tr.EVAL, tr.PATIENCE, tr.MINIMUM, tr.MAXIMUM),
                         (8, 400, 6, 10000, 16000))
        self.assertEqual(tr.lr_factor(7496, 7496), .1)
        self.assertEqual(tr.lr_factor(16000, 7496), .1)
        self.assertFalse(tr.must_stop(9600, 6400))
        self.assertFalse(tr.must_stop(10000, 8000))
        self.assertTrue(tr.must_stop(10400, 8000))

    def verify_run(self, where, arm, seed):
        bench, _ = dataset()
        report = read(where/'metrics.json')
        lock = read(where/'CHECKPOINT_LOCK.json')
        self.assertEqual(lock['metrics_sha256'], sha(where/'metrics.json'))
        self.assertEqual(lock['checkpoint_sha256'], sha(where/lock['checkpoint']))
        self.assertEqual(lock['selected_step'], 2)
        self.assertEqual(lock['selection_rule'], 'validation_global_R100000')
        self.assertEqual((lock['dataset'], lock['job'], lock['seed']), ('dscript', arm, seed))
        self.assertEqual((lock['completed_updates'], lock['stop_reason']), (6, 'validation_patience'))
        self.assertEqual([r['selection_key'] for r in report['history']], [.5, .7, .7, .6])
        weak = arm != 'supervised_only'
        self.assertEqual([r['step'] for r in report['mining']], [0, 2, 4] if weak else [])
        settings = report['settings']
        self.assertEqual((report['query_exposures'], report['weak_pairs']), (30, 240 if weak else 0))
        source = 'none' if not weak else 'random_permutation' if arm == 'random_weak' else 'mined'
        norm = 'supervised_only' if not weak else 'separate'
        expected_settings = dict(lr_decay_end=16, fixed_weight=.2 if weak else 0., positive=2,
                                 uniform_negative=8, weak=8 if weak else 0, static_hard_negative=0,
                                 trainable_bias=False, supervised_loss='ranking', initial_bias=0.,
                                 mining_ranks=[21, 200] if weak else None, refresh_every=2 if weak else None,
                                 weak_source=source, normalization=norm, seed=seed, job=arm,
                                 scoring='cosine' if arm == 'cosine' else 'symmetric_qk')
        for k, v in expected_settings.items():
            self.assertEqual(settings[k], v, k)
        self.assertFalse((where/'static-pools.json').exists())
        self.assertTrue(all(r['logit_bias'] == 0 for r in report['history']))
        audit = report.pop('audit_files')
        x = np.concatenate([np.load(where/r['name']) for r in audit])
        expected = np.concatenate([reference_draws(bench.queries, i, seed) for i in range(3)])
        self.assertEqual(settings['first_epoch_sha256'], digest(expected[:10]))
        np.testing.assert_array_equal(x[:, 2:13], expected)
        for row in x:
            q = int(row[2])
            known = {q, *bench.positive['train'][q], *bench.negative['train'][q]}
            drawn = row[13:][row[13:] >= 0]
            self.assertEqual(len(set(drawn)), 8 if weak else 0)
            self.assertTrue(set(drawn) <= bench.train_ids-known)
        return report, x

    def test_selection_early_pause_resume_and_masks(self):
        for arm, seed in JOBS:
            with self.subTest(arm=arm, seed=seed), tempfile.TemporaryDirectory() as temp:
                direct, paused = (Path(temp)/name for name in ('direct', 'paused'))
                self.assertTrue(run(direct, arm, seed))
                # Stop once during the first epoch and again just after a refresh.
                for step in (1, 2):
                    self.assertFalse(run(paused, arm, seed, pause=step))
                    self.assertFalse((paused/'CHECKPOINT_LOCK.json').exists())
                self.assertTrue(run(paused, arm, seed))
                a, x = self.verify_run(direct, arm, seed)
                b, y = self.verify_run(paused, arm, seed)
                np.testing.assert_array_equal(x, y)
                self.assertEqual(a, b)
                final, resumed = [torch.load(p/'last.pt', map_location='cpu', weights_only=False)
                                  for p in (direct, paused)]
                for group in ('model', 'metric'):
                    for k, v in final[group].items():
                        self.assertTrue(torch.equal(v, resumed[group][k]), k)
                self.assertEqual(final['pools'], resumed['pools'])
                self.assertTrue(torch.equal(final['torch_rng'], resumed['torch_rng']))

    def test_guard_against_cross_run_resume_and_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            self.assertFalse(run(out, 'g2', 43, pause=1))
            with self.assertRaises(ValueError):
                run(out, 'g2', 44)
            with self.assertRaises(ValueError):
                run(out, 'random_weak', 42)
            self.assertTrue(run(out, 'g2', 43))
            with self.assertRaises(ValueError):
                run(out, 'g2', 43)

    def test_budget_cap(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertTrue(run(Path(temp), maximum=4))
            lock = read(Path(temp)/'CHECKPOINT_LOCK.json')
            self.assertEqual((lock['completed_updates'], lock['stop_reason']), (4, 'budget_cap'))
            self.assertEqual(lock['selected_step'], 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
