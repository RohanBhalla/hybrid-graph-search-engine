"""Score runs: recall@10 vs exact SPLADE, nDCG@10, MRR@10, Recall@1000, latency.

TREC DL: labels >= 2 count as relevant for MRR and recall.
"""
import json
from collections import defaultdict

import numpy as np


def read_run(path: str, depth: int = 1000) -> dict[str, list[str]]:
    run = defaultdict(list)
    with open(path) as f:
        for line in f:
            qid, _, docid, rank, _, _ = line.split()
            if int(rank) <= depth:
                run[qid].append(docid)
    return run


def recall_vs_exact(run: dict, exact: dict, k: int = 10) -> float:
    """Share of exact top-k found in the run's top-k, averaged over queries."""
    vals = [len(set(run.get(q, [])[:k]) & set(e[:k])) / k for q, e in exact.items()]
    return float(np.mean(vals))


def latency(stats_path: str) -> dict:
    us = [json.loads(line)["us"] for line in open(stats_path)]
    return {"mean_ms": np.mean(us) / 1000, "p99_ms": np.percentile(us, 99) / 1000}

# TODO: nDCG@10, MRR@10, Recall@1000 with ir_measures; write results/metrics.csv
