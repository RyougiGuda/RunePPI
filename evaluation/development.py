"""Identify evaluation pairs and endpoints exposed in any development source."""
import csv
import gzip
import re
from collections import defaultdict


LOGO_DATA = ('proteins.fasta', 'human_train_clean.csv', 'human_validation_selection.csv',
             'human_validation_calibration.csv')
DSCRIPT = ('dscript/train/human.ppi.qrels.seq.train.csv', 'dscript/val/human.ppi.qrels.seq.test.csv')
TUNA_FASTA = 'tuna/seqs/human.fasta'
TUNA_TABLES = ('tuna/pairs/human_train.tsv', 'tuna/pairs/human_test.tsv')
PPLM_TABLE = 'pplm/human.corrected.tsv'
RAFT_TABLES = ('raft/train.parquet', 'raft/val.parquet')
LOGO_FASTA, *LOGO_TABLES = (f'logo-development/{name}' for name in LOGO_DATA)


def accession(name):
    parts = name.split('|')
    return parts[1] if len(parts) == 3 and parts[0] in ('sp', 'tr') else name


def fasta(path):
    opener = gzip.open if path.suffix == '.gz' else open
    records = {}
    with opener(path, 'rt', encoding='utf-8-sig') as stream:
        current = None
        for line in stream:
            line = line.strip()
            if line.startswith('>'):
                current = line[1:].split()[0]
                if current in records:
                    raise ValueError(f'Duplicate FASTA ID {current} in {path}')
                records[current] = []
            elif line:
                if current is None:
                    raise ValueError(f'Missing FASTA header in {path}')
                records[current].append(line.upper())
    sequences = {name: ''.join(chunks) for name, chunks in records.items()}
    if not sequences or any(re.fullmatch('[A-Z]+', seq) is None for seq in sequences.values()):
        raise ValueError(f'Invalid FASTA in {path}')
    return sequences


def key(a, b):
    return (min(a, b), max(a, b))


def with_aliases(records):
    output = {}
    for name, sequence in records.items():
        for alias in (name, accession(name)):
            if output.setdefault(alias, sequence) != sequence:
                raise ValueError(f'Ambiguous FASTA alias: {alias}')
    return output


def csv_pairs(path, library=None):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'query', 'text', 'label'}.issubset(reader.fieldnames or ()):
            raise ValueError(f'Unexpected CSV schema: {path}')
        for row in reader:
            a, b = row['query'], row['text']
            yield (a, b) if library is None else (library[a], library[b])


def tsv_pairs(path, library=None):
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            a, b, *_ = line.split()
            yield (a, b) if library is None else (library[a], library[b])


def parquet_pairs(path):
    from pyarrow.parquet import ParquetFile
    with ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(columns=["prot_1", "prot_2"]):
            yield from zip(batch.column(0).to_pylist(), batch.column(1).to_pylist())


def develop(raw, endpoints, *, include_self=False):
    human = with_aliases(fasta(raw / TUNA_FASTA))
    logo = with_aliases(fasta(raw / LOGO_FASTA))
    # PPLM and TUnA use the original D-SCRIPT identifiers. Prefer the corresponding human FASTA.
    pplm = {**logo, **human}
    groups = (
        (('ours', 'plm-interact'), [(name, csv_pairs(raw / name)) for name in DSCRIPT], 1024),
        (('pplm-ppi',), [(PPLM_TABLE, tsv_pairs(raw / PPLM_TABLE, pplm))], None),
        (('logoppi',), [(name, csv_pairs(raw / name, logo)) for name in LOGO_TABLES], 800),
        (('raftppi',), [(name, parquet_pairs(raw / name)) for name in RAFT_TABLES], 1024),
        (('proteomelm-ppi',), [(name, tsv_pairs(raw / name, human)) for name in TUNA_TABLES], None),
    )
    seen, blocked, reference, report = set(), set(), set(), {}
    for models, inputs, prefix in groups:
        views = []
        for cap in (None, prefix) if prefix else (None,):
            indexed = defaultdict(list)
            for index, sequence in enumerate(endpoints):
                indexed[sequence[:cap]].append(index)
            views.append((cap, indexed))
        local_seen, local_blocked, local_ref, records = set(), set(), set(), {}
        for name, rows in inputs:
            count, mapped = 0, 0
            for a, b in rows:
                a, b = a.strip().upper(), b.strip().upper()
                local_ref.update((a, b))
                count += 1
                match = False
                for cap, indexed in views:
                    left, right = indexed.get(a[:cap], ()), indexed.get(b[:cap], ())
                    local_seen.update(left)
                    local_seen.update(right)
                    local_blocked.update(key(i, j) for i in left for j in right if include_self or i != j)
                    match |= bool(left and right)
                mapped += match
            if not count:
                raise ValueError(f'Empty development table: {name}')
            records[name] = {'rows': count, 'rows_with_both_endpoints_in_evaluation': mapped}
            print(f'Development rows checked: {name} ({count:,})', flush=True)
        if any(not re.fullmatch('[A-Z]+', sequence) for sequence in local_ref):
            raise ValueError(f'Invalid amino-acid sequence in {models}')
        reference.update(local_ref)
        blocked.update(local_blocked)
        seen.update(local_seen)
        report[' + '.join(models)] = {'source_rows': records, 'additional_exact_prefix': prefix,
                                     'reference_endpoints': len(local_ref), 'matched_endpoints': len(local_seen),
                                     'matched_pairs': len(local_blocked)}
    return seen, blocked, sorted(reference), report
