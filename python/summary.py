"""Fastest setting per method group at each recall@10 target, for every collection (RQ4 table).

    python python/summary.py     # results/final_{msmarco,fiqa,trec-covid}.csv -> results/summary_targets.csv

Groups (run name after its prefix):
  MaxScore                maxscore_*
  HNSW                    hnsw_*
  MaxScore seeds + graph  mshybrid_*, msladr_*
  Seismic                 seismic_*
  Seismic seeds + graph   szhybrid_*, szladr_*
Two-step rerank and random seeds are left out (they are controls, never the fastest).
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TARGETS = (0.90, 0.95, 0.98, 0.99)
GROUPS = [
    ("MaxScore", ("maxscore_",)),
    ("HNSW", ("hnsw_",)),
    ("MaxScore seeds + graph", ("mshybrid_", "msladr_")),
    ("Seismic", ("seismic_",)),
    ("Seismic seeds + graph", ("szhybrid_", "szladr_")),
]
# collection -> (csv, query set used for the table)
SOURCES = [("MS MARCO 1M (dev)", "final_msmarco.csv", "dev"),
           ("MS MARCO 1M (DL19)", "final_msmarco.csv", "dl19"),
           ("MS MARCO 1M (DL20)", "final_msmarco.csv", "dl20"),
           ("FiQA", "final_fiqa.csv", "fiqa"),
           ("TREC-COVID", "final_trec-covid.csv", "trec-covid")]


def group_of(name: str):
    base = name.split("_", 1)[1] if name.split("_", 1)[0] in ("final", "b") else name
    for g, prefixes in GROUPS:
        if base.startswith(prefixes):
            return g, base
    return None, base


def load(csv_name: str, qset: str):
    path = RESULTS / csv_name
    if not path.exists():
        return []
    return [r for r in csv.DictReader(open(path)) if r["set"] == qset and r["ms_mean"]]


def main():
    out = []
    for coll, csv_name, qset in SOURCES:
        rows = load(csv_name, qset)
        if not rows:
            continue
        print(f"\n{coll}  (ms/query, mean of repeats; setting; recall@10)")
        print("target  " + "  ".join(f"{g:>24s}" for g, _ in GROUPS))
        for t in TARGETS:
            cells = []
            for g, _ in GROUPS:
                cand = [(float(r["ms_mean"]), r) for r in rows if group_of(r["name"])[0] == g and float(r["recall10_exact"]) >= t]
                if cand:
                    ms, r = min(cand, key=lambda x: x[0])
                    cells.append(f"{ms:.3f}")
                    out.append({"collection": coll, "set": qset, "target": t, "group": g, "ms": f"{ms:.3f}",
                                "setting": group_of(r["name"])[1], "recall10": r["recall10_exact"],
                                "quality": r["ndcg10"] or r["mrr10"]})
                else:
                    cells.append("-")
            print(f"{t:.2f}    " + "  ".join(f"{c:>24s}" for c in cells))
    with open(RESULTS / "summary_targets.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["collection", "set", "target", "group", "ms", "setting", "recall10", "quality"])
        w.writeheader()
        w.writerows(out)
    print(f"\nwrote {RESULTS / 'summary_targets.csv'}: {len(out)} rows")


if __name__ == "__main__":
    main()
