"""Build the MS MARCO 1M subset from the Big-ANN 2023 sparse-track SPLADE vectors.

Facts this relies on (checked 2026-12-06):
- Row i of Big-ANN `base_full.csr` is MS MARCO passage id i.
- Big-ANN `base_1M.csr` is just passages 0..999,999, so it misses judged passages.
  We use the pset3 subset ids instead (contains every judged passage).
- Big-ANN query vectors cover all qrels queries: DL19 + DL20 are in queries.eval, the 1000 dev
  queries are in queries.dev. Same SPLADE model as the docs, so no encoding needed.

The full file is 5.9 GB compressed / 9.0 GB raw, so `docs` streams it and keeps only subset rows.
Output rows are sorted by passage id; row i -> line i of doc_ids_1m.txt.

Usage (from repo root):
    python python/prepare_data.py queries
    python python/prepare_data.py docs [--source URL_OR_PATH]
"""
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
from csr import write_csr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"
BIGANN = "https://storage.googleapis.com/ann-challenge-sparse-vectors"
FULL_URL = f"{BIGANN}/csr/base_full.csr.gz"
QUERY_SETS = {"dl19": "eval", "dl20": "eval", "dev": "dev"}  # qrels set -> Big-ANN query file
NCOL = 30522  # BERT vocab size; Big-ANN docs use ids < 30109
CHUNK = 1 << 24  # entries per streamed chunk (64 MB of int32)


# ---------- queries ----------

def qrels_qids(name: str) -> list[str]:
    seen, order = set(), []
    for line in open(RAW / f"qrels.{name}.tsv"):
        q = line.split()[0]
        if q not in seen:
            seen.add(q)
            order.append(q)
    return order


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
        missing = [q for q in qids if q not in vecs]
        assert not missing, f"{name}: {len(missing)} queries missing"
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


# ---------- documents ----------

class Stream:
    """Read exact byte counts from a (possibly remote) gzip file."""

    def __init__(self, source: str):
        raw = urllib.request.urlopen(source) if "://" in source else open(source, "rb")
        self.f = gzip.GzipFile(fileobj=raw)
        self.read_bytes = 0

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

    def array(self, dtype: str, count: int) -> np.ndarray:
        return np.frombuffer(self.take(np.dtype(dtype).itemsize * count), dtype)


def kept_positions(starts, ends, c0, c1):
    """Positions in [c0, c1) that fall inside any [starts[k], ends[k]) (ranges sorted, disjoint)."""
    lo = np.searchsorted(ends, c0, side="right")
    hi = np.searchsorted(starts, c1, side="left")
    if lo >= hi:
        return np.empty(0, np.int64)
    s = np.maximum(starts[lo:hi], c0) - c0
    e = np.minimum(ends[lo:hi], c1) - c0
    lens = e - s
    offs = np.repeat(s - np.cumsum(np.r_[0, lens[:-1]]), lens)
    return np.arange(lens.sum()) + offs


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


def prepare_docs(source: str, ids: Path, out_name: str = "1m", out_dir: Path = OUT,
                 chunk_size: int = CHUNK, quiet: bool = False) -> None:
    pids = np.array(sorted(int(x) for x in open(ids).read().split()), np.int64)
    assert len(np.unique(pids)) == len(pids), "duplicate ids in subset"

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

    tmp = out_dir / f"docs_{out_name}.csr.part"
    with open(tmp, "wb") as out:
        np.array([len(pids), max(ncol, NCOL), sub_nnz], "<i8").tofile(out)
        new_indptr.astype("<i8").tofile(out)
        k1 = copy_section(stream, out, "<i4", nnz, starts, ends, "term ids", chunk_size, quiet)
        k2 = copy_section(stream, out, "<f4", nnz, starts, ends, "weights ", chunk_size, quiet)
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
