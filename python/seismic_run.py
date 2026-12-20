# This file runs the Seismic baseline from Bruch, Nardini, Rulli and Venturini at SIGIR 2024
# It uses the same SPLADE vectors as the rest of the project
#
# There are four commands
# export writes the documents to a temporary JSON lines file that Seismic can read, which is about 1 GB
# build makes a Seismic index with a given n_postings value
# search runs Seismic on its own over a query set and writes a run file and a stats file
# seeds runs Seismic to get the top few documents for each query to use as seeds for the hybrid
# The seeds file has one line per query with the query id, the time in microseconds and the seed rows
# The Rust search program reads this file through its seed file option
#
# The build settings follow the authors' tuned settings for SPLADE cocondenser on MS MARCO
# We scaled n_postings down from the 8 point 8M collection to our 1M subset, which gives about 450
#
# All timing uses one thread
# We force RAYON_NUM_THREADS to 1 because Seismic's batch search makes a one thread pool
# but then searches in rayon's global pool anyway
# We report two numbers
# The batch mean is the time for a batch search over all queries divided by the number of queries
# The per query time comes from calling search once per query in Python, which adds a few microseconds
# and lets us get the slowest query times too
# The output files use the same format as our own runs
import argparse
import json
import os
import sys
import time
from pathlib import Path

# This has to be set before Seismic and rayon start up
os.environ["RAYON_NUM_THREADS"] = "1"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from csr import read_csr
from paths import files

ROOT = Path(__file__).resolve().parent.parent
DATA, INDEX, RUNS = ROOT / "data", ROOT / "index", ROOT / "runs"
# Where the temporary JSON lines file for a collection goes
def jsonl(collection: str) -> Path:
    return DATA / ("seismic_docs_1m.jsonl" if collection == "msmarco" else f"seismic_docs_{collection}.jsonl")


# Write every document as one JSON line with its word ids and weights so Seismic can build from it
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


# Where the Seismic index for a collection and n_postings value is saved
def index_path(n_postings: int, collection: str = "msmarco") -> Path:
    prefix = "" if collection == "msmarco" else f"{collection}_"
    return INDEX / f"seismic_{prefix}np{n_postings}.bin"


# Build a Seismic index and report how long it took and how big it is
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


# Load the query vectors and query ids for a query set
def load_queries(name: str):
    f = files(name)
    q = read_csr(f["queries"])
    qids = [l.strip() for l in open(f["qids"])]
    return q, qids


# Get the top s Seismic results for each query to use as seeds
# We also save the time each query took on one thread so the hybrid's total time includes it
def seeds(n_postings: int, name: str, query_cut: int, heap_factor: float, s: int):
    import seismic
    from seismic import SeismicIndexDotVByte

    idx = SeismicIndexDotVByte.load(str(index_path(n_postings, files(name)["collection"])) + ".index.seismic")
    q, qids = load_queries(name)
    # Turn each query into the word strings and weights that Seismic expects
    st = seismic.get_seismic_string()
    comps, vals = [], []
    for i in range(q.shape[0]):
        a, b = q.indptr[i], q.indptr[i + 1]
        comps.append(np.array([str(t) for t in q.indices[a:b]], dtype=st))
        vals.append(np.asarray(q.data[a:b], dtype=np.float32))
    one = lambda i: idx.search(qids[i], comps[i], vals[i], k=s, query_cut=query_cut, heap_factor=heap_factor)
    # Run every query once first to warm up before we time anything
    for i in range(len(qids)):
        one(i)
    out_dir = RUNS / "seeds"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"seismic_np{n_postings}_qc{query_cut}_hf{heap_factor}_s{s}_{name}.tsv"
    # Time each query and write its seeds
    per = []
    with open(path, "w") as f:
        for i, qid in enumerate(qids):
            t = time.perf_counter()
            res = one(i)
            us = (time.perf_counter() - t) * 1e6
            per.append(us)
            f.write(f"{qid}\t{us:.1f}\t{','.join(str(int(doc)) for _, _, doc in res)}\n")
    print(f"{path.name}: mean {np.mean(per) / 1000:.3f} ms/query")


# Run Seismic on its own over a query set and write a run file and a stats file
def search(n_postings: int, name: str, query_cut: int, heap_factor: float, k: int = 10):
    import seismic
    from seismic import SeismicIndexDotVByte

    # Saving adds index seismic to the end of the path, so loading needs the full name
    idx = SeismicIndexDotVByte.load(str(index_path(n_postings, files(name)["collection"])) + ".index.seismic")
    q, qids = load_queries(name)
    doc_ids = [l.strip() for l in open(files(name)["doc_ids"])]
    # Turn each query into the word strings and weights that Seismic expects
    st = seismic.get_seismic_string()
    comps, vals = [], []
    for i in range(q.shape[0]):
        a, b = q.indptr[i], q.indptr[i + 1]
        comps.append(np.array([str(t) for t in q.indices[a:b]], dtype=st))
        vals.append(np.asarray(q.data[a:b], dtype=np.float32))
    qid_arr = np.array(qids, dtype=st)

    def one(i):
        return idx.search(qids[i], comps[i], vals[i], k=k, query_cut=query_cut, heap_factor=heap_factor)

    # Run every query once first to warm up, just like we do in our own runs
    for i in range(len(qids)):
        one(i)
    # Time one batch search over all the queries
    t = time.perf_counter()
    idx.batch_search(qid_arr, comps, vals, k=k, query_cut=query_cut, heap_factor=heap_factor, num_threads=1)
    batch_ms = (time.perf_counter() - t) * 1000 / len(qids)

    # Then time each query on its own and write the results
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
