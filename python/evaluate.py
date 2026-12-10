"""Score runs into one table: results/metrics.csv (one row per run).

    python python/evaluate.py                      # every runs/*_k{k}_{set}.trec
    python python/evaluate.py runs/final_*.trec    # only these

Run files are named <name>_k<k>_<set>.trec with a matching <name>_k<k>_<set>.stats.jsonl.
Repeated timing runs are named <name>_r<i>_k<k>_<set>; they are grouped under <name>, with the
latency averaged over repeats (quality is identical across repeats, so it is taken once).

Columns
- recall10_exact: share of exact SPLADE's top 10 found in the run's top 10 (the "same accuracy" measure, D7)
- ndcg10 (every set but dev), mrr10 (rel >= 2 on DL, >= 1 on dev and BEIR), recall1000 (only when k >= 1000)
- ms_mean, ms_p50, ms_p99 (per-query latency, mean over repeats), repeats
- docs_scored, postings, hops, seed_ms (means from the stats files, when present)
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import BEIR_SETS, MSMARCO_SETS, files  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS, RESULTS = ROOT / "runs", ROOT / "results"
SETS = "|".join(re.escape(s) for s in MSMARCO_SETS + BEIR_SETS)
NAME = re.compile(rf"^(?P<name>.+?)(?:_r(?P<rep>\d+))?_k(?P<k>\d+)_(?P<set>{SETS})$")


def read_run(path, depth: int = 1000) -> dict[str, list[str]]:
    run = defaultdict(list)
    with open(path) as f:
        for line in f:
            qid, _, docid, rank, _, _ = line.split()
            if int(rank) <= depth:
                run[qid].append(docid)
    return run


def recall_vs_exact(run: dict, exact: dict, k: int = 10) -> float:
    """Share of exact top-k found in the run's top-k, averaged over the exact run's queries."""
    vals = [len(set(run.get(q, [])[:k]) & set(e[:k])) / k for q, e in exact.items()]
    return float(np.mean(vals))


def latency(stats_path) -> dict:
    us = [json.loads(line)["us"] for line in open(stats_path)]
    return {"mean_ms": np.mean(us) / 1000, "p99_ms": np.percentile(us, 99) / 1000}


def quality(run_path: Path, qset: str, k: int, exact: dict) -> dict:
    import ir_measures as M
    from ir_measures import RR, R, nDCG

    qrels = list(M.read_trec_qrels(str(files(qset)["qrels"])))
    rel = 2 if qset in ("dl19", "dl20") else 1
    measures = [RR(rel=rel) @ 10] + ([nDCG @ 10] if qset != "dev" else []) + ([R(rel=rel) @ 1000] if k >= 1000 else [])
    agg = M.calc_aggregate(measures, qrels, list(M.read_trec_run(str(run_path))))
    out = {"recall10_exact": recall_vs_exact(read_run(run_path, 10), exact, 10), "mrr10": agg[RR(rel=rel) @ 10]}
    if qset != "dev":
        out["ndcg10"] = agg[nDCG @ 10]
    if k >= 1000:
        out["recall1000"] = agg[R(rel=rel) @ 1000]
    return out


def stats(stats_path: Path) -> dict:
    rows = [json.loads(line) for line in open(stats_path)]
    us = np.array([r["us"] for r in rows])
    out = {"ms_mean": us.mean() / 1000, "ms_p50": np.percentile(us, 50) / 1000, "ms_p99": np.percentile(us, 99) / 1000}
    for key, col, scale in [("docs_scored", "docs_scored", 1), ("postings", "postings", 1), ("hops", "hops", 1), ("seed_us", "seed_ms", 1000)]:
        if key in rows[0]:
            out[col] = np.mean([r[key] for r in rows]) / scale
    return out


def main(paths: list[Path]):
    groups = defaultdict(list)  # (name, k, set) -> [run paths]
    for p in paths:
        m = NAME.match(p.name[: -len(".trec")])
        if m and m["name"] != "exact":
            groups[(m["name"], int(m["k"]), m["set"])].append(p)
    exact = {s: read_run(RUNS / f"exact_{s}.trec", 10) for s in MSMARCO_SETS + BEIR_SETS if (RUNS / f"exact_{s}.trec").exists()}

    rows = []
    for (name, k, qset), files in sorted(groups.items()):
        files.sort()
        row = {"name": name, "set": qset, "k": k, "repeats": len(files)}
        row.update(quality(files[0], qset, k, exact[qset]))
        per = [stats(f.with_suffix(".stats.jsonl")) for f in files if f.with_suffix(".stats.jsonl").exists()]
        for col in per[0] if per else []:
            row[col] = float(np.mean([p[col] for p in per]))
        if len(per) > 1:
            row["ms_mean_sd"] = float(np.std([p["ms_mean"] for p in per]))
        rows.append(row)

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "metrics.csv"
    cols = ["name", "set", "k", "repeats", "recall10_exact", "ndcg10", "mrr10", "recall1000",
            "ms_mean", "ms_mean_sd", "ms_p50", "ms_p99", "docs_scored", "postings", "hops", "seed_ms"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (f"{v:.4f}" if isinstance(v, float) else v) for c, v in r.items()})
    print(f"wrote {out}: {len(rows)} runs")


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]]
    main(args or sorted(RUNS.glob("*_k*_*.trec")))
