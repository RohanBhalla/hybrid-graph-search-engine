"""Encode BEIR collections with the same SPLADE model as the Big-ANN MS MARCO vectors (RQ4).

    python python/encode.py check                   # encode a few MS MARCO dev queries, compare with Big-ANN
    python python/encode.py beir --name trec-covid  # -> data/beir/trec-covid/{docs.csr, doc_ids.txt, ...}
    python python/encode.py beir --name fiqa

Model: naver/splade-cocondenser-ensembledistil (Big-ANN's README names it). SPLADE vector =
max over tokens of log(1 + relu(MLM logits)), masked; only weights > 0 are kept.
Text: BEIR convention "title text" for docs. max_length 256 for docs (same budget as the MS MARCO
passages; long TREC-COVID abstracts get cut), 64 for queries.
Device: Apple GPU (MPS) when available, else CPU. Batches are capped at 2,048 padded tokens (memory).
Docs are encoded in shards of 20,000 so an
interrupted run resumes where it stopped (data/beir/<name>/shards/).

Outputs in data/beir/<name>/:
  docs.csr, doc_ids.txt               BEIR corpus ids, one per row
  queries_test.csr, qids_test.txt     test queries
  qrels.test.tsv                      TREC format "qid 0 docid rel" (for ir_measures / evaluate.py)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, vstack

sys.path.insert(0, str(Path(__file__).resolve().parent))
from csr import read_csr, write_csr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BEIR = ROOT / "data" / "beir"
MODEL = "naver/splade-cocondenser-ensembledistil"
VOCAB = 30522
SHARD = 20_000


class Splade:
    def __init__(self):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForMaskedLM.from_pretrained(MODEL).to(self.device).eval()

    def encode(self, texts: list[str], max_length: int, token_budget: int = 2048, max_batch: int = 64) -> csr_matrix:
        """Batches hold at most `token_budget` padded tokens. The MLM logits are batch x tokens x
        30,522 floats (32 x 256 tokens = 1 GB), so long-doc batches must stay small on a 16 GB Mac."""
        torch = self.torch
        rows = []
        lens = [len(self.tok(t, max_length=max_length, truncation=True)["input_ids"]) for t in texts]
        order = np.argsort(lens)  # similar lengths per batch = less padding
        out = [None] * len(texts)
        with torch.inference_mode():
            i = 0
            while i < len(order):
                n = max(1, min(max_batch, token_budget // max(lens[order[min(i + max_batch, len(order)) - 1]], 1)))
                idx = order[i:i + n]
                i += n
                enc = self.tok([texts[j] for j in idx], max_length=max_length, truncation=True,
                               padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits
                logits.relu_().log1p_()  # in place: no extra full-size copies
                logits.mul_(enc["attention_mask"].unsqueeze(-1))
                vecs = logits.max(dim=1).values.float().cpu().numpy()
                del logits, enc
                if self.device == "mps":
                    torch.mps.empty_cache()
                for j, v in zip(idx, vecs):
                    nz = np.flatnonzero(v > 0)
                    out[j] = (nz.astype(np.int32), v[nz].astype(np.float32))
        for cols, vals in out:
            rows.append(csr_matrix((vals, cols, [0, len(cols)]), shape=(1, VOCAB)))
        return vstack(rows, format="csr")


def check():
    """Encode MS MARCO dev queries and compare with Big-ANN's vectors for the same queries."""
    texts = {}
    for line in open(ROOT.parent / "pset3" / "data" / "queries.dev.tsv"):
        qid, text = line.rstrip("\n").split("\t", 1)
        texts[qid] = text
    qids = [l.strip() for l in open(ROOT / "data" / "qids_dev.txt")][:20]
    ref = read_csr(ROOT / "data" / "queries_dev.csr")[:20]
    got = Splade().encode([texts[q] for q in qids], 64)
    for i, q in enumerate(qids[:20]):
        a, b = ref[i].toarray().ravel()[:VOCAB], got[i].toarray().ravel()
        cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
        top_a, top_b = set(np.argsort(-a)[:10]), set(np.argsort(-b)[:10])
        print(f"{q}: cosine {cos:.4f}, top-10 terms shared {len(top_a & top_b)}/10, nnz {int((a > 0).sum())} vs {got[i].nnz}")


def beir(name: str):
    src = BEIR / "raw" / name
    dst = BEIR / name
    (dst / "shards").mkdir(parents=True, exist_ok=True)

    ids, texts = [], []
    for line in open(src / "corpus.jsonl"):
        d = json.loads(line)
        ids.append(d["_id"])
        texts.append((d.get("title", "") + " " + d.get("text", "")).strip())
    (dst / "doc_ids.txt").write_text("\n".join(ids) + "\n")

    qrels = [l.rstrip("\n").split("\t") for l in open(src / "qrels" / "test.tsv")][1:]
    with open(dst / "qrels.test.tsv", "w") as f:
        for qid, did, rel in qrels:
            f.write(f"{qid} 0 {did} {rel}\n")
    test_q = sorted({q for q, _, _ in qrels}, key=lambda x: (len(x), x))
    qtext = {}
    for line in open(src / "queries.jsonl"):
        d = json.loads(line)
        qtext[d["_id"]] = d["text"]

    enc = Splade()
    print(f"{name}: {len(ids):,} docs, {len(test_q)} test queries, device {enc.device}")
    write_csr(dst / "queries_test.csr", enc.encode([qtext[q] for q in test_q], 64))
    (dst / "qids_test.txt").write_text("\n".join(test_q) + "\n")

    t0 = time.time()
    shards = []
    for s in range(0, len(texts), SHARD):
        path = dst / "shards" / f"{s // SHARD:04d}.csr"
        if not path.exists():
            write_csr(path, enc.encode(texts[s:s + SHARD], 256))
            done = min(s + SHARD, len(texts))
            print(f"  {done:,}/{len(texts):,} docs, {done / (time.time() - t0):.0f} docs/s", flush=True)
        shards.append(read_csr(path))
    docs = vstack(shards, format="csr")
    write_csr(dst / "docs.csr", docs)
    print(f"{name}: wrote docs.csr ({docs.shape[0]:,} docs, avg {docs.nnz / docs.shape[0]:.0f} terms), "
          f"queries avg {read_csr(dst / 'queries_test.csr').nnz / len(test_q):.0f} terms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "beir"])
    ap.add_argument("--name", default="trec-covid")
    a = ap.parse_args()
    check() if a.cmd == "check" else beir(a.name)


if __name__ == "__main__":
    main()
