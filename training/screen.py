"""Global recovery and FASTA parsing for the human validation proteome."""
import gzip
import re

import numpy as np


def read_fasta(path):
    opener = gzip.open if path.suffix == '.gz' else open
    entries, ids = {}, set()
    name, lines = None, []

    def finish():
        if name is None:
            return
        sequence = ''.join(lines).upper()
        if name in ids or not re.fullmatch(r'[A-Z]+', sequence):
            raise ValueError(f'Duplicate identifier or invalid sequence: {name}')
        ids.add(name)
        entries.setdefault(sequence, []).append(name)

    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                finish()
                fields = line[1:].split()
                if not fields:
                    raise ValueError('Empty FASTA header')
                parts = fields[0].split('|')
                name = parts[1] if len(parts) == 3 and parts[0] in {'sp', 'tr'} else fields[0]
                lines = []
            elif name is None:
                raise ValueError('FASTA sequence found before header')
            else:
                lines.append(line)
    finish()
    if len(entries) < 2:
        raise ValueError('Need at least two distinct FASTA sequences')
    sequences = list(entries)
    return sequences, [entries[s] for s in sequences]


def global_recovery(packed, positive_scores, eligible, budgets):
    """Exact cutoffs with expected positive recovery when a score tie spans a cutoff."""
    cuts = [len(packed) - budget for budget in budgets]
    work = packed.copy()
    work.partition(cuts)
    thresholds = {budget: float(work[cut]) for budget, cut in zip(budgets, cuts)}
    del work
    result = []
    for budget, score in thresholds.items():
        greater = int(np.count_nonzero(packed > score))
        equal = int(np.count_nonzero(packed == score))
        positive_greater = int(np.count_nonzero(positive_scores > score))
        positive_equal = int(np.count_nonzero(positive_scores == score))
        if not np.isfinite(score) or not greater < budget <= greater + equal:
            raise ValueError('Invalid global cutoff')
        recovered = positive_greater + positive_equal * (budget - greater) / equal
        result.append({'budget': budget, 'fraction_of_eligible_pairs': budget / eligible,
                       'score_cutoff': score, 'pairs_above_cutoff': greater, 'pairs_at_cutoff': equal,
                       'known_positive_hits_expected': recovered,
                       'known_positive_recall': recovered / len(positive_scores),
                       'random_expected_recall': budget / eligible})
    return result
