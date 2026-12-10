"""Seismic baseline (Bruch, Nardini, Rulli, Venturini, SIGIR 2024) on the same 1M SPLADE vectors.

    python python/seismic_run.py export                      # data/seismic_docs_1m.jsonl (temporary, ~1.6 GB)
    python python/seismic_run.py build --n-postings 500      # index/seismic_np500.bin
    python python/seismic_run.py search --n-postings 500 --set dev --query-cut 4 --heap-factor 0.9
    python python/seismic_run.py seeds  --n-postings 500 --set dev --query-cut 4 --heap-factor 1.0 --seeds 10
        -> runs/seeds/seismic_np500_qc4_hf1.0_s10_dev.tsv: qid \t microseconds \t comma-separated doc rows
           (the hybrid's seed step, decision D13; read by `search --seed-file`)

Build settings follow the authors' tuned configs for splade-cocondenser on MS MARCO
(experiments/best_configs/msmarco-v1/splade-cocondenser, mem_budget_1.5, dotvbyte values), with
n_postings scaled from the 8.8M collection to our 1M subset (4000 / 8.8 ~ 450).

Timing: one thread. RAYON_NUM_THREADS=1 is forced, because Seismic's batch_search builds a
1-thread pool but searches in rayon's global pool. Two numbers are reported:
  - batch mean: batch_search over all queries / n (no per-call Python overhead)
  - per query:  one `search` call per query, timed in Python (includes ~µs of call overhead), for p99
Output: runs/seismic_np{N}_qc{qc}_hf{hf}_k10_{set}.trec + .stats.jsonl (same format as our runs).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["RAYON_NUM_THREADS"] = "1"  # must be set before seismic (rayon) starts

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from csr import read_csr  # noqa: E402
from paths import files  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA, INDEX, RUNS = ROOT / "data", ROOT / "index", ROOT / "runs"
def jsonl(collection: str) -> Path:
    return DATA / ("seismic_docs_1m.jsonl" if collection == "msmarco" else f"seismic_docs_{collection}.jsonl")


def export(qset: str = "dev"):
    f_ = files(qset)
    JSONL = jsonl(f_["collection"])
    m = read_csr(f_["docs"])
    with open(JSONL, "w") as f:
        for i in range(m.shape[0]):
            a, b = m.indptr[i], m.indptr[i + 1]
            vec = {str(t): float(w) for t, w in zip(m.indices[a:b], m.data[a:b])}
            f.write(json.dumps({"id": i, "content": "", "vector": vec}) + "\n")
    print(f"wrote {JSONL} ({JSONL.stat().st_size / 1e9:.2f} GB)")


def index_path(n_postings: int, collection: str = "msmarco") -> Path:
    prefix = "" if collection == "msmarco" else f"{collection}_"
    return INDEX / f"seismic_{prefix}np{n_postings}.bin"


def build(n_postings: int, qset: str = "dev"):
    from seismic import SeismicIndexDotVByte

    coll = files(qset)["collection"]
    t = time.time()
    idx = SeismicIndexDotVByte.build(
        str(jsonl(coll)), n_postings=n_postings, centroid_fraction=0.2, min_cluster_size=2,
        summary_energy=0.5, max_fraction=3.0, doc_cut=15, load_content=False, num_threads=0,
    )
    secs = time.time() - t
    idx.save(str(index_path(n_postings, coll)))
    size = sum(p.stat().st_size for p in INDEX.glob(index_path(n_postings, coll).name + "*"))
    print(f"seismic n_postings={n_postings}: build {secs:.0f}s (all threads), index on disk {size / 1e6:.0f} MB")


def load_queries(name: str):
    f = files(name)
    q = read_csr(f["queries"])
    qids = [l.strip() for l in open(f["qids"])]
    return q, qids


def seeds(n_postings: int, name: str, query_cut: int, heap_factor: float, s: int):
    """Top-s Seismic results per query as seeds, with each query's search time (1 thread)."""
    import seismic
    from seismic import SeismicIndexDotVByte

    idx = SeismicIndexDotVByte.load(str(index_path(n_postings, files(name)["collection"])) + ".index.seismic")
    q, qids = load_queries(name)
    st = seismic.get_seismic_string()
    comps, vals = [], []
    for i in range(q.shape[0]):
        a, b = q.indptr[i], q.indptr[i + 1]
        comps.append(np.array([str(t) for t in q.indices[a:b]], dtype=st))
        vals.append(np.asarray(q.data[a:b], dtype=np.float32))
    one = lambda i: idx.search(qids[i], comps[i], vals[i], k=s, query_cut=query_cut, heap_factor=heap_factor)
    for i in range(len(qids)):  # warm-up
        one(i)
    out_dir = RUNS / "seeds"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"seismic_np{n_postings}_qc{query_cut}_hf{heap_factor}_s{s}_{name}.tsv"
    per = []
    with open(path, "w") as f:
        for i, qid in enumerate(qids):
            t = time.perf_counter()
            res = one(i)
            us = (time.perf_counter() - t) * 1e6
            per.append(us)
            f.write(f"{qid}\t{us:.1f}\t{','.join(str(int(doc)) for _, _, doc in res)}\n")
    print(f"{path.name}: mean {np.mean(per) / 1000:.3f} ms/query")


def search(n_postings: int, name: str, query_cut: int, heap_factor: float, k: int = 10):
    import seismic
    from seismic import SeismicIndexDotVByte

    # save() appends ".index.seismic" to the path it is given; load() wants the full name
    idx = SeismicIndexDotVByte.load(str(index_path(n_postings, files(name)["collection"])) + ".index.seismic")
    q, qids = load_queries(name)
    doc_ids = [l.strip() for l in open(files(name)["doc_ids"])]
    st = seismic.get_seismic_string()
    comps, vals = [], []
    for i in range(q.shape[0]):
        a, b = q.indptr[i], q.indptr[i + 1]
        comps.append(np.array([str(t) for t in q.indices[a:b]], dtype=st))
        vals.append(np.asarray(q.data[a:b], dtype=np.float32))
    qid_arr = np.array(qids, dtype=st)

    def one(i):
        return idx.search(qids[i], comps[i], vals[i], k=k, query_cut=query_cut, heap_factor=heap_factor)

    for i in range(len(qids)):  # warm-up, like our runs
        one(i)
    t = time.perf_counter()
    idx.batch_search(qid_arr, comps, vals, k=k, query_cut=query_cut, heap_factor=heap_factor, num_threads=1)
    batch_ms = (time.perf_counter() - t) * 1000 / len(qids)

    tag = f"seismic_np{n_postings}_qc{query_cut}_hf{heap_factor}"
    with open(RUNS / f"{tag}_k{k}_{name}.trec", "w") as out, open(RUNS / f"{tag}_k{k}_{name}.stats.jsonl", "w") as so:
        per = []
        for i, qid in enumerate(qids):
            t = time.perf_counter()
            res = one(i)
            us = (time.perf_counter() - t) * 1e6
            per.append(us)
            for rank, (_, score, doc) in enumerate(res):
                out.write(f"{qid} Q0 {doc_ids[int(doc)]} {rank + 1} {score:.6f} seismic\n")
            so.write(json.dumps({"qid": qid, "us": int(us), "batch_mean_us": int(batch_ms * 1000)}) + "\n")
    print(f"{tag} {name}: batch mean {batch_ms:.2f} ms/query, per-query mean {np.mean(per) / 1000:.2f} ms, "
          f"p99 {np.percentile(per, 99) / 1000:.2f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "build", "search", "seeds"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n-postings", type=int, default=500)
    ap.add_argument("--set", default="dev")
    ap.add_argument("--query-cut", type=int, default=4)
    ap.add_argument("--heap-factor", type=float, default=0.9)
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.set)
    elif a.cmd == "build":
        build(a.n_postings, a.set)
    elif a.cmd == "seeds":
        seeds(a.n_postings, a.set, a.query_cut, a.heap_factor, a.seeds)
    else:
        search(a.n_postings, a.set, a.query_cut, a.heap_factor)


if __name__ == "__main__":
    main()
