# This file builds the 1M passage MS MARCO subset from the SPLADE vectors of the Big ANN 2023 sparse track
#
# It relies on a few facts that we checked on 6 December 2026
# Row i of the Big ANN base_full file is MS MARCO passage id i
# The Big ANN 1M file is just the first million passages, so it misses many passages that have relevance labels
# That is why we use the pset3 subset ids instead, which include every judged passage
# The Big ANN query vectors cover every query that has labels
# The DL19 and DL20 queries are in the eval file and the 1000 dev queries are in the dev file
# The queries use the same SPLADE model as the documents so we do not need to encode anything
#
# The full document file is 5 point 9 GB compressed and 9 GB raw
# So the docs command streams it and only keeps the rows in our subset
# The output rows are sorted by passage id, so row i matches line i of doc_ids_1m txt
#
# Run it from the repo root with the queries command first and then the docs command
# The docs command can also take a source, which is a URL or a local path to the full file
import argparse
import gzip
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from csr import write_csr

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"
BIGANN = "https://storage.googleapis.com/ann-challenge-sparse-vectors"
FULL_URL = f"{BIGANN}/csr/base_full.csr.gz"
# Which Big ANN query file holds the queries for each of our query sets
QUERY_SETS = {"dl19": "eval", "dl20": "eval", "dev": "dev"}
# The BERT vocab size, and the Big ANN documents only use word ids below 30109
NCOL = 30522
# How many entries we read from the stream at a time, which is 64 MB of int32 values
CHUNK = 1 << 24


# Queries

# Get the query ids from a relevance label file in the order they first appear
def qrels_qids(name: str) -> list[str]:
    seen, order = set(), []
    for line in open(RAW / f"qrels.{name}.tsv"):
        q = line.split()[0]
        if q not in seen:
            seen.add(q)
            order.append(q)
    return order


# Download the Big ANN query vectors and save the ones we need for each query set
def prepare_queries() -> None:
    loaded = {}
    for name, src in QUERY_SETS.items():
        if src not in loaded:
            path = RAW / f"queries.{src}.json.gz"
            if not path.exists():
                print(f"downloading {path.name}")
                urllib.request.urlretrieve(f"{BIGANN}/msmarco-v1-passage/queries/{path.name}", path)
            loaded[src] = {v["id"]: v for v in json.load(gzip.open(path))["vectors"]}
        vecs = loaded[src]
        qids = qrels_qids(name)
        # Stop if any labelled query has no vector
        missing = [q for q in qids if q not in vecs]
        assert not missing, f"{name}: {len(missing)} queries missing"
        # Build one sparse row per query in the same order as the label file
        indptr, indices, data = [0], [], []
        for q in qids:
            indices += vecs[q]["coordinates"]
            data += vecs[q]["values"]
            indptr.append(len(indices))
        m = csr_matrix((np.array(data, "f4"), np.array(indices, "i4"), np.array(indptr, "i8")),
                       shape=(len(qids), NCOL))
        write_csr(OUT / f"queries_{name}.csr", m)
        (OUT / f"qids_{name}.txt").write_text("\n".join(qids) + "\n")
        print(f"{name}: {len(qids)} queries, avg {m.nnz / len(qids):.1f} terms")


# Documents

# This class reads an exact number of bytes from a gzip file that can be local or on the web
class Stream:

    def __init__(self, source: str):
        raw = urllib.request.urlopen(source) if "://" in source else open(source, "rb")
        self.f = gzip.GzipFile(fileobj=raw)
        self.read_bytes = 0

    # Read exactly n bytes, reading in pieces until we have them all
    def take(self, n: int) -> bytes:
        parts, left = [], n
        while left:
            b = self.f.read(min(left, 1 << 26))
            if not b:
                raise EOFError(f"stream ended {left} bytes early")
            parts.append(b)
            left -= len(b)
        self.read_bytes += n
        return b"".join(parts)

    # Read a number of values of one type as a numpy array
    def array(self, dtype: str, count: int) -> np.ndarray:
        return np.frombuffer(self.take(np.dtype(dtype).itemsize * count), dtype)


# Find which positions in the chunk from c0 up to c1 fall inside one of the kept ranges
# The kept ranges go from starts to ends, are sorted and never overlap
# The positions come back counted from the start of the chunk
def kept_positions(starts, ends, c0, c1):
    lo = np.searchsorted(ends, c0, side="right")
    hi = np.searchsorted(starts, c1, side="left")
    if lo >= hi:
        return np.empty(0, np.int64)
    s = np.maximum(starts[lo:hi], c0) - c0
    e = np.minimum(ends[lo:hi], c1) - c0
    lens = e - s
    offs = np.repeat(s - np.cumsum(np.r_[0, lens[:-1]]), lens)
    return np.arange(lens.sum()) + offs


# Copy one section of the file chunk by chunk and keep only the values that belong to our subset
def copy_section(stream, out, dtype, nnz, starts, ends, label, chunk_size=CHUNK, quiet=False):
    t0, done, kept = time.time(), 0, 0
    while done < nnz:
        n = min(chunk_size, nnz - done)
        chunk = stream.array(dtype, n)
        pos = kept_positions(starts, ends, done, done + n)
        chunk[pos].astype(dtype).tofile(out)
        kept += len(pos)
        done += n
        if not quiet:
            mb = stream.read_bytes / 1e6
            print(f"\r  {label}: {done / nnz:6.1%}  ({mb:,.0f} MB read, {time.time() - t0:,.0f}s)", end="", flush=True)
    if not quiet:
        print()
    return kept


# Stream the full document file and write out only the passages in our subset
def prepare_docs(source: str, ids: Path, out_name: str = "1m", out_dir: Path = OUT,
                 chunk_size: int = CHUNK, quiet: bool = False) -> None:
    pids = np.array(sorted(int(x) for x in open(ids).read().split()), np.int64)
    assert len(np.unique(pids)) == len(pids), "duplicate ids in subset"

    # Read the header and the row offsets so we know where each kept passage starts and ends
    stream = Stream(source)
    nrow, ncol, nnz = (int(x) for x in stream.array("<i8", 3))
    log = (lambda *a: None) if quiet else print
    log(f"source: {nrow:,} rows, {ncol:,} cols, {nnz:,} non-zeros")
    assert pids.max() < nrow
    indptr = stream.array("<i8", nrow + 1).astype(np.int64)
    starts, ends = indptr[pids], indptr[pids + 1]
    new_indptr = np.r_[0, np.cumsum(ends - starts)]
    sub_nnz = int(new_indptr[-1])
    log(f"subset: {len(pids):,} rows, {sub_nnz:,} non-zeros (avg {sub_nnz / len(pids):.1f}/row), "
          f"output ~{(24 + 8 * len(new_indptr) + 8 * sub_nnz) / 1e9:.2f} GB")

    # Write to a temporary file first so a run that stops halfway never leaves a broken file behind
    tmp = out_dir / f"docs_{out_name}.csr.part"
    with open(tmp, "wb") as out:
        np.array([len(pids), max(ncol, NCOL), sub_nnz], "<i8").tofile(out)
        new_indptr.astype("<i8").tofile(out)
        k1 = copy_section(stream, out, "<i4", nnz, starts, ends, "term ids", chunk_size, quiet)
        k2 = copy_section(stream, out, "<f4", nnz, starts, ends, "weights ", chunk_size, quiet)
    # Make sure we kept the same number of word ids and weights
    assert k1 == k2 == sub_nnz, (k1, k2, sub_nnz)
    tmp.rename(out_dir / f"docs_{out_name}.csr")
    (out_dir / f"doc_ids_{out_name}.txt").write_text("\n".join(map(str, pids)) + "\n")
    log(f"wrote {out_dir}/docs_{out_name}.csr and doc_ids_{out_name}.txt")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("queries")
    d = sub.add_parser("docs")
    d.add_argument("--source", default=FULL_URL, help="URL or local path of base_full.csr.gz")
    d.add_argument("--ids", default=str(RAW / "subset_ids.tsv"), help="passage ids to keep")
    d.add_argument("--name", default="1m", help="output suffix")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    prepare_queries() if a.cmd == "queries" else prepare_docs(a.source, Path(a.ids), a.name)


if __name__ == "__main__":
    main()
