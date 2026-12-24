"""Only train edges determine supervision and mining. Keep validation rows intact."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import csv

import numpy as np
import torch

from .records import (CONFLICT_POLICY, DEV_SPLITS, MAX_RESIDUES, MODEL_FILES,
                      REVISIONS, require, sha)


SOURCES = {
    'dscript': {
        'train': ('train/human.ppi.qrels.seq.train.csv',
                  '86c5134846df36df17455500154eab6049cd07250c79d6d263afcb5dcb6bf5fd'),
        'val': ('val/human.ppi.qrels.seq.test.csv',
                'abb126f34f617fdc4c956e1f056df5cb0921ab3c12d6f0d87948411d34a7b9f3'),
    },
    'gold': {
        'train': ('train-00000-of-00001.parquet',
                  'b307c77806b515b1866e0df9f63acb1202883afab2bd3baa3817266d34a1470b'),
        'val': ('val-00000-of-00001.parquet',
                '10a614953c37de64799fdeef823974fda362cf92001c0da2859807ba701d6635'),
    },
}


def training_negative_graph(positive, negative):
    """Mask contradictory TRAIN edges, without changing source labels or eval rows.

    Call only with the training split's own graph. Never use held-out labels.
    Returns a new graph; the supplied negative graph remains unchanged.
    """
    cleaned = {q: set(v) - positive.get(q, set()) for q, v in negative.items()}
    removed = {(min(q, p), max(q, p)) for q, v in negative.items()
               for p in v & positive.get(q, set())}
    return cleaned, {'conflicting_unique_nonself_train_pairs_masked': len(removed),
                     'directed_train_negative_candidates_before': sum(map(len, negative.values())),
                     'directed_train_negative_candidates_after': sum(map(len, cleaned.values()))}


class Benchmark:
    def __init__(self, data, manifest, dataset):
        require(set(data) == {'train','val'}, 'Unexpected split in training environment')
        self.data, self.manifest = data, manifest
        split_sequences = {s: {r[col] for r in d for col in ('prot_1', 'prot_2')} for s, d in self.data.items()}
        self.sequences = sorted(set.union(*split_sequences.values()))
        ids = {s: i for i, s in enumerate(self.sequences)}
        self.train_ids = {ids[s] for s in split_sequences['train']}
        self.pairs, self.positive, self.negative = {}, {}, {}
        for split, rows in self.data.items():
            indices, labels = [], []
            positive, negative = defaultdict(set), defaultdict(set)
            for row in rows:
                a, b, y = ids[row['prot_1']], ids[row['prot_2']], int(row['label'])
                indices.append((a, b))
                labels.append(y)
                if a != b:
                    graph = positive if y else negative
                    graph[a].add(b)
                    graph[b].add(a)
            self.pairs[split] = (np.asarray(indices, dtype=np.int64), np.asarray(labels))
            if split == 'train':
                negative, self.sampling_audit = training_negative_graph(positive, negative)
            self.positive[split], self.negative[split] = positive, negative
        self.catalogs = {'val': sorted(self.train_ids | set(self.pairs['val'][0].ravel().tolist()))
                         if dataset == 'dscript' else sorted(set(self.pairs['val'][0].ravel().tolist()))}
        self.sequence_hash = hashlib.sha256('\n'.join(self.sequences).encode()).hexdigest()
        self.digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        self.queries = [(q, sorted(pos), sorted(self.negative['train'].get(q, set())))
                        for q, pos in sorted(self.positive['train'].items()) if pos]
        self.prefix = [s[:MAX_RESIDUES] for s in self.sequences]
        self.no_negative = sum(not neg for _, _, neg in self.queries)
        require(len(self.queries) > self.no_negative, 'No usable supervised negatives')
        self.audit = dict(train_proteins=len(self.train_ids), queries=len(self.queries),
                          positive_only_queries=self.no_negative, **self.sampling_audit)


def dscript_rows(path):
    """Preserve original CSV row order, orientation and sequences."""
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        require({'query', 'text', 'label'} <= set(reader.fieldnames or []), 'Unexpected CSV schema')
        for i, row in enumerate(reader):
            a, b, y = row['query'], row['text'], int(row['label'])
            require(y in (0, 1) and a and b and not any(c.isspace() for c in a+b),
                    f'Invalid D-SCRIPT row {i}')
            yield {'prot_1': a, 'prot_2': b, 'label': y}


def gold_rows(path):
    import pyarrow.parquet as pq

    def normalize(seq):
        seq = ''.join(seq.split()).upper()
        require(seq and seq.isascii() and seq.isalpha(), 'Invalid Gold sequence')
        return seq

    table = pq.ParquetFile(path)
    for batch in table.iter_batches(columns=['prot_1', 'prot_2', 'label']):
        for row in batch.to_pylist():
            y = int(row['label'])
            require(y in (0, 1), 'Invalid Gold label')
            yield {'prot_1': normalize(row['prot_1']), 'prot_2': normalize(row['prot_2']), 'label': y}


def load_benchmark(dataset, root):
    """Verify published bytes before parsing the train and validation splits."""
    data = {}
    hashes = {}
    parse = gold_rows if dataset == 'gold' else dscript_rows
    for split in DEV_SPLITS:
        relative, expected = SOURCES[dataset][split]
        path = root / relative
        hashes[split] = sha(path)
        require(hashes[split] == expected, f'Source checksum mismatch: {relative}')
        data[split] = list(parse(path))
    manifest = {'source': {'revision': REVISIONS[dataset], 'raw_sha256': hashes},
                'conflict_policy': CONFLICT_POLICY}
    bench = Benchmark(data, manifest, dataset)
    if dataset == 'dscript':
        require(bench.sequence_hash == '8a7c86cf7e59e1374615d830507a977e52e549a1bf180ab65bbc3b75fec20740',
                'D-SCRIPT sequence order changed')
        expected_counts = (15631, 7492, 0)
    else:
        require((len(data['train']), len(data['val'])) == (163192, 59260), 'Unexpected Gold rows')
        require(not ({bench.prefix[i] for i in bench.train_ids} &
                     {bench.prefix[i] for i in bench.catalogs['val']}), 'Gold identity overlap')
        expected_counts = (4286, 4243, 88)
    require((len(bench.train_ids), len(bench.queries), bench.no_negative) == expected_counts,
            f'Unexpected training counts: {bench.audit}')
    return bench


def verify_model(path, *, include_pretrained_weights=True):
    """A fine-tuned checkpoint already supplies its own encoder weights."""
    for name, digest in MODEL_FILES.items():
        if not include_pretrained_weights and name == 'model.safetensors':
            continue
        if sha(Path(path) / name) != digest:
            raise ValueError(f'Original ESM2-650M file hash mismatch: {name}')


def tokens_for(sequences, path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokens = []
    for offset in range(0, len(sequences), 1024):
        batch = [sequence[:MAX_RESIDUES] for sequence in sequences[offset:offset + 1024]]
        rows = tokenizer(batch, padding=False, add_special_tokens=True)['input_ids']
        tokens.extend(torch.tensor(row, dtype=torch.int16) for row in rows)
    return {'tokens': tokens, 'pad_id': tokenizer.pad_token_id,
            'special_ids': list(tokenizer.all_special_ids), 'max_residues': MAX_RESIDUES}
