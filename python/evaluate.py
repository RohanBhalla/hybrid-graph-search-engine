# This file scores all the search runs and puts them into one table in results/metrics csv
# Run it with no arguments to score every run in the runs folder, or pass it the run files you want
#
# Each run file has a matching stats file with the time each query took
# When a setting was run several times for timing, the repeats are grouped under one name
# The times are averaged over the repeats and the quality is taken once since it never changes
#
# The table has these columns
# recall10_exact is the share of exact SPLADE's top 10 that the run also found in its top 10
# ndcg10 and mrr10 measure quality against the real relevance labels
# recall1000 is only filled in when the run returned 1000 results
# ms_mean, ms_p50 and ms_p99 are the average, middle and slowest query times
# docs_scored, postings, hops and seed_ms show how much work each query did
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import BEIR_SETS, MSMARCO_SETS, files

ROOT = Path(__file__).resolve().parent.parent
RUNS, RESULTS = ROOT / "runs", ROOT / "results"
SETS = "|".join(re.escape(s) for s in MSMARCO_SETS + BEIR_SETS)
# This pattern splits a run file name into the setting name, the repeat number, k and the query set
NAME = re.compile(rf"^(?P<name>.+?)(?:_r(?P<rep>\d+))?_k(?P<k>\d+)_(?P<set>{SETS})$")


# Read a run file into a list of ranked doc ids for each query
def read_run(path, depth: int = 1000) -> dict[str, list[str]]:
    run = defaultdict(list)
    with open(path) as f:
        for line in f:
            qid, _, docid, rank, _, _ = line.split()
            if int(rank) <= depth:
                run[qid].append(docid)
    return run


# Find how much of the exact top k the run also found in its own top k
# This is averaged over all the queries in the exact run
def recall_vs_exact(run: dict, exact: dict, k: int = 10) -> float:
    vals = [len(set(run.get(q, [])[:k]) & set(e[:k])) / k for q, e in exact.items()]
    return float(np.mean(vals))


# Work out the average and slowest query times in milliseconds from a stats file
def latency(stats_path) -> dict:
    us = [json.loads(line)["us"] for line in open(stats_path)]
    return {"mean_ms": np.mean(us) / 1000, "p99_ms": np.percentile(us, 99) / 1000}


# Score one run against the relevance labels and against the exact results
def quality(run_path: Path, qset: str, k: int, exact: dict) -> dict:
    import ir_measures as M
    from ir_measures import RR, R, nDCG

    qrels = list(M.read_trec_qrels(str(files(qset)["qrels"])))
    # TREC DL counts a passage as relevant from label 2 and the other sets from label 1
    rel = 2 if qset in ("dl19", "dl20") else 1
    measures = [RR(rel=rel) @ 10] + ([nDCG @ 10] if qset != "dev" else []) + ([R(rel=rel) @ 1000] if k >= 1000 else [])
    agg = M.calc_aggregate(measures, qrels, list(M.read_trec_run(str(run_path))))
    out = {"recall10_exact": recall_vs_exact(read_run(run_path, 10), exact, 10), "mrr10": agg[RR(rel=rel) @ 10]}
    if qset != "dev":
        out["ndcg10"] = agg[nDCG @ 10]
    if k >= 1000:
        out["recall1000"] = agg[R(rel=rel) @ 1000]
    return out


# Read a stats file and give back the query times and the average work done per query
def stats(stats_path: Path) -> dict:
    rows = [json.loads(line) for line in open(stats_path)]
    us = np.array([r["us"] for r in rows])
    out = {"ms_mean": us.mean() / 1000, "ms_p50": np.percentile(us, 50) / 1000, "ms_p99": np.percentile(us, 99) / 1000}
    for key, col, scale in [("docs_scored", "docs_scored", 1), ("postings", "postings", 1), ("hops", "hops", 1), ("seed_us", "seed_ms", 1000)]:
        if key in rows[0]:
            out[col] = np.mean([r[key] for r in rows]) / scale
    return out


def main(paths: list[Path]):
    # Group the run files so that all repeats of one setting on one query set sit together
    groups = defaultdict(list)
    for p in paths:
        m = NAME.match(p.name[: -len(".trec")])
        if m and m["name"] != "exact":
            groups[(m["name"], int(m["k"]), m["set"])].append(p)
    # Load the exact top 10 for every query set we have
    exact = {s: read_run(RUNS / f"exact_{s}.trec", 10) for s in MSMARCO_SETS + BEIR_SETS if (RUNS / f"exact_{s}.trec").exists()}

    rows = []
    for (name, k, qset), files in sorted(groups.items()):
        files.sort()
        row = {"name": name, "set": qset, "k": k, "repeats": len(files)}
        # Quality is the same in every repeat so we only score the first one
        row.update(quality(files[0], qset, k, exact[qset]))
        # Times change between repeats so we average them over all repeats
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
