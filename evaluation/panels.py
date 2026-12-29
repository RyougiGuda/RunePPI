"""Construct the three sequence catalogs and project the published interaction sets."""
import csv
import gzip
import hashlib
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from .development import accession, fasta, key
from .utils import check


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def human(files):
    catalog, ids = {}, {}
    for name, seq in fasta(files["human.fasta"]).items():
        acc = accession(name)
        check(acc not in ids, "Duplicate Swiss-Prot accession")
        ids[acc] = catalog.setdefault(seq, len(catalog))
    genes = defaultdict(set)
    for row in table(files["hgnc.tsv"]):
        genes[row["ensembl_gene_id"]].update(
            ids[a] for a in row["uniprot_ids"].split("|") if a in ids
        )
    pairs = set()
    for name in ("HI-union.tsv", "Lit-BM.tsv"):
        with files[name].open(encoding="utf-8-sig", newline="") as stream:
            for a, b in csv.reader(stream, delimiter="\t"):
                left, right = genes[a], genes[b]
                if len(left) == len(right) == 1 and left != right:
                    pairs.add(key(next(iter(left)), next(iter(right))))
    return list(catalog), pairs, set()


def yeast(files):
    genes = {}
    with gzip.open(files["sgd.gz"], "rt", encoding="utf-8") as stream:
        for record in re.split(r"(?m)^>", stream.read())[1:]:
            header, *lines = record.splitlines()
            check("Genome Release 64-5-1," in header, "Wrong SGD release")
            seq = "".join(lines).upper().removesuffix("*")
            if "*" not in seq:
                genes[header.split()[0]] = seq
    catalog = sorted(set(genes.values()))
    index = {s: i for i, s in enumerate(catalog)}
    ids = {g: index[s] for g, s in genes.items()}
    pairs = set()
    for name, left, right in (("YeRI.tsv", "ad_orf_name", "db_orf_name"),
                              ("ValBin-24.tsv", "orf_name_a", "orf_name_b")):
        for row in table(files[name]):
            a, b = row[left], row[right]
            if a in ids and b in ids and ids[a] != ids[b]:
                pairs.add(key(ids[a], ids[b]))
    return catalog, pairs, set()


def fly_catalog(files):
    isoforms = defaultdict(list)
    with gzip.open(files["fly.fasta.gz"], "rt", encoding="utf-8") as stream:
        for record in stream.read().split(">")[1:]:
            header, *lines = record.splitlines()
            gene = re.search(r"parent=(FBgn[0-9]+),", header)[1]
            isoforms[gene].append((header.split()[0], "".join(lines).upper()))
    catalog, ids = {}, {}
    for gene in sorted(isoforms):
        _, seq = min(isoforms[gene], key=lambda x: (-len(x[1]), x[0]))
        ids[gene] = catalog.setdefault(seq, len(catalog))
    aliases = defaultdict(set)
    with gzip.open(files["fbgn.tsv.gz"], "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            row = line.rstrip("\n").split("\t")
            if row[1] == "Dmel" and row[2] in ids:
                for alias in [row[2]] + row[3].split(","):
                    if alias:
                        aliases[alias].add(row[2])
    entrez = defaultdict(set)
    with gzip.open(files["gene_info.gz"], "rt", encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["#tax_id"] == "7227":
                for gene in re.findall(r"FLYBASE:(FBgn\d+)", row["dbXrefs"]):
                    entrez[row["GeneID"]].update({gene} if gene in ids else aliases.get(gene, ()))
    resolved = {name: ids[next(iter(matches))] for name, matches in {**entrez, **aliases}.items()
                if len(matches) == 1}
    return list(catalog), {**resolved, **ids}


def sheet(path):
    """Read the relevant text columns of the two pinned supplementary workbooks."""
    with ZipFile(path) as archive:
        strings = ["".join(s.itertext()) for s in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        root = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        for row in root.findall(".//{*}row")[1:]:
            values = {}
            for cell in row.findall("{*}c"):
                value = cell.findtext("{*}v", "")
                if cell.get("t") == "s" and value:
                    value = strings[int(value)]
                values[re.sub("[0-9]+", "", cell.get("r"))] = value
            if values.get("A") and values.get("C"):
                yield values


def mist_additions(path, ids, terms, excluded):
    evidence = defaultdict(set)
    publications = defaultdict(set)
    with ZipFile(path) as archive, archive.open(archive.namelist()[0]) as stream:
        for line in stream:
            fields = line.decode().rstrip("\r\n").split("\t")
            check(len(fields) == 20 and fields[6] == "ppi", "Unexpected MIST schema")
            a, b = fields[2], fields[4]
            if fields[1] != "7227" or fields[3] != "7227" or a not in ids or b not in ids:
                continue
            if ids[a] == ids[b] or key(ids[a], ids[b]) in excluded:
                continue
            edge = key(a, b)
            evidence[edge].update(set(fields[7].split(";")) & terms)
            publications[edge].update(p for p in fields[11].split(";") if p.isdigit())
    nominated = sorted(key(ids[a], ids[b]) for (a, b), methods in evidence.items()
                       if methods and (len(methods) > 1 or len(publications[a, b]) > 1))
    serial = "".join(f"{i}\t{j}\n" for i, j in nominated).encode("ascii")
    check(hashlib.sha256(serial).hexdigest() ==
          "5345766c808f904928122e34f544b1dbacad4a5b19942e804a47ff8d6ed92b34",
          "The ordered MIST nominations differ from the reviewed set")
    flags = Path(__file__).with_name("fly_decisions.txt").read_text(encoding="ascii").strip()
    check(len(flags) == len(nominated) == 817 and set(flags) == {"0", "1"} and flags.count("1") == 136,
          "Invalid MIST decision vector")
    return {pair for pair, decision in zip(nominated, flags) if decision == "1"}


def fly(files):
    catalog, ids = fly_catalog(files)
    core, targeted, terms = set(), set(), set()
    for name in ("LitBM-S3.xlsx", "FlyBi-S5.xlsx"):
        for row in sheet(files[name]):
            if name == "LitBM-S3.xlsx":
                terms.update(t for t in row.get("H", "").split(";") if t)
            a, b = row["A"], row["C"]
            if a in ids and b in ids and ids[a] != ids[b]:
                group = core if name == "LitBM-S3.xlsx" or "Screen_" in row["F"] else targeted
                group.add(key(ids[a], ids[b]))
    followup = targeted - core
    check((len(core), len(followup)) == (10780, 287), "Unexpected FlyBi and Lit-BM-20 union")
    extra = mist_additions(files["MIST_fly.zip"], ids, terms, core | followup)
    return catalog, core | extra, followup
