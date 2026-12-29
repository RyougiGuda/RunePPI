"""Offline checks for reference preparation."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import development as dev, panels, prepare, prepare_pairs
from .utils import REFERENCE


class PanelTests(unittest.TestCase):
    def test_classification_filter_order(self):
        rows = [("MD", "MA", 1), ("MA", "MD", 1), ("MA", "MT", 1),
                ("MT", "MA", 0), ("MK", "MD", 0), ("MK", "MT", 0)]
        catalog, pairs, labels = prepare_pairs.encode(rows)
        self.assertEqual(catalog, ["MD", "MA", "MT", "MK"])
        selected = prepare_pairs.filtered(pairs, labels, [2, 3, 4, 5], {2, 5}, {(2, 5)})
        np.testing.assert_array_equal(selected, [[0, 0, 1, 1, 1, 0], [5, 3, 2, 0, 1, 0]])

    def test_wrong_classification_order(self):
        with self.assertRaisesRegex(ValueError, "Filtered classification rows"):
            prepare_pairs.attach_mask("fly", np.zeros((2, 6), dtype="<i8"))

    def test_human_mapping(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            raw = {
                "human.fasta": ">sp|A|one\nMA\n>B\nMA\n>C\nMK\n>D\nMD\n",
                "hgnc.tsv": "ensembl_gene_id\tuniprot_ids\nx\tA|B\ny\tC\nz\tC|D\nw\tB\n",
                "HI-union.tsv": "x\ty\nx\tw\nz\tx\n",
                "Lit-BM.tsv": "y\tx\nw\tunknown\n",
            }
            files = {name: Path(tmp) / name for name in raw}
            for name, body in raw.items():
                files[name].write_text(body, encoding="ascii")
            self.assertEqual(panels.human(files), (["MA", "MK", "MD"], {(0, 1)}, set()))

    def test_followup_is_pair_only(self):
        data = prepare.arrays(4, {(0, 1), (1, 2), (2, 3)}, {(2, 3)}, {0, 1}, {(0, 1)})
        np.testing.assert_array_equal(data["pairs"], [[1, 2]])
        np.testing.assert_array_equal(data["blocked"], [[0, 1], [2, 3]])
        np.testing.assert_array_equal(data["keep"], [False, False, True, True])
        self.assertEqual(prepare.arrays(2, {(0, 1)}, set(), set(), set())["blocked"].shape, (0, 2))

    def test_development_sources(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("Optional PyArrow dependency is unavailable")
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            for name in prepare.SOURCES["development"]:
                (root / name).parent.mkdir(exist_ok=True, parents=True)
            logo = "A" * 800
            raft = "C" * 1024
            for name in (dev.TUNA_FASTA, dev.LOGO_FASTA):
                (root / name).write_text(f">a\n{logo}K\n>b\nMD\n>c\nMA\n", encoding="ascii")
            for name in (*dev.TUNA_TABLES, dev.PPLM_TABLE):
                (root / name).write_text("b\tc\t1\n", encoding="ascii")
            for name in dev.LOGO_TABLES:
                (root / name).write_text("query,text,label\na,b,0\n", encoding="ascii")
            for name in dev.DSCRIPT:
                (root / name).write_text("query,text,label\nMD,MA,1\n", encoding="ascii")
            for name in dev.RAFT_TABLES:
                pq.write_table(pa.table({"prot_1": [raft + "K"], "prot_2": ["MA"]}), root / name)
            seen, excluded, _, _ = dev.develop(root, ["MD", "MA", logo + "Y", raft + "Y", "MK"])
            self.assertEqual(seen, {0, 1, 2, 3})
            self.assertEqual(excluded, {(0, 1), (0, 2), (1, 3)})

    def test_distant_indices(self):
        ref = REFERENCE["panels"]["human"]
        mask = prepare.human_distant(ref["proteins"])
        self.assertEqual(hashlib.sha256(mask.tobytes()).hexdigest(), ref["distant_sha256"])

    def test_local_source_verification(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            raw = Path(tmp)
            (raw / "human").mkdir()
            (raw / "human" / "human.fasta").write_text("mismatch", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                prepare.inputs(raw, "human")
