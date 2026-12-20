# This file says where the files for each query set live
# The MS MARCO query sets all share the same 1M passage subset
# Each BEIR query set comes with its own collection
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MSMARCO_SETS = ("dev", "dl19", "dl20")
BEIR_SETS = ("trec-covid", "fiqa")


# Give back the docs, doc ids, queries, query ids and relevance labels for a query set
# It also gives a short collection name that we use when naming indexes and runs
def files(qset: str) -> dict:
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
