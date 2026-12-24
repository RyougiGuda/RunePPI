"""Immutable inputs and atomic file utilities."""
import hashlib
import json
from pathlib import Path

CONFLICT_POLICY = 'preserve_source_rows; mask_train_negative_pairs_also_positive_in_train'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2 ** 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)

MODEL = 'biohub/esm2_t33_650M_UR50D'
MODEL_REVISION = '08e4846e537177426273712802403f7ba8261b6c'
MODEL_FILES = {
    'config.json': '539095c22efc52a09d6147074ba4ca119f76a890df5901213b2b55f7d2f96b2b',
    'model.safetensors': 'a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0',
    'special_tokens_map.json': '3aedcd4211c0d43aec4e607ff60a63255f3174ead795e997350f09a5f8cd9ee1',
    'tokenizer_config.json': '7e9161ecdb548ec45a41cbc6b24aa4476fdd418461f491c4207baa99419a29ad',
    'vocab.txt': '0b82cc0a7c7cf9e567b1e5892d793285b9fbae822c964ca48696f7db44598e03',
}
FASTA_URL = ('https://raw.githubusercontent.com/AndyJZhao/RaftPPI/'
             '5dc6c348ee507fd4b4b2ebfbc68e6541cc119b32/data/human_swissprot_oneliner.fasta')
FASTA_SHA256 = 'bdead5d21bbd2fccb1b50908ab4fbb978e82f57dfeceb604dfaccd0526e9e401'
DEV_SPLITS = ('train', 'val')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

MAX_RESIDUES = 1024
REVISIONS = {
    'dscript': '19dbed25184466fda5341b5ba70c2560ade1bf85',
    'gold': 'c148d4e8f7a39c6ccccf16efc418e50dc96688a0',
}


def code_hashes():
    return {p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def log(event, **info):
    print(json.dumps(dict(event=event, **info), allow_nan=False), flush=True)
