"""Where each query set's files live. MS MARCO sets share the 1M subset; each BEIR set is its own collection."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MSMARCO_SETS = ("dev", "dl19", "dl20")
BEIR_SETS = ("trec-covid", "fiqa")


def files(qset: str) -> dict:
    """docs, doc_ids, queries, qids, qrels and a short collection tag for index/run names."""
    if qset in MSMARCO_SETS:
        return {
            "collection": "msmarco",
            "docs": DATA / "docs_1m.csr",
            "doc_ids": DATA / "doc_ids_1m.txt",
            "queries": DATA / f"queries_{qset}.csr",
            "qids": DATA / f"qids_{qset}.txt",
            "qrels": DATA / "raw" / f"qrels.{qset}.tsv",
        }
    if qset in BEIR_SETS:
        d = DATA / "beir" / qset
        return {
            "collection": qset,
            "docs": d / "docs.csr",
            "doc_ids": d / "doc_ids.txt",
            "queries": d / "queries_test.csr",
            "qids": d / "qids_test.txt",
            "qrels": d / "qrels.test.tsv",
        }
    raise ValueError(f"unknown query set {qset}")
