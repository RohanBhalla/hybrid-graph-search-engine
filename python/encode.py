# This file turns the BEIR collections into SPLADE vectors for RQ4
# It uses the same SPLADE model that made the Big ANN MS MARCO vectors so all collections match
#
# The check command encodes a few MS MARCO dev queries and compares them with the Big ANN vectors
# The beir command encodes a whole BEIR collection given by its name, like fiqa or trec covid
#
# The model is naver/splade cocondenser ensembledistil, which is the one the Big ANN README names
# A SPLADE vector takes the largest value over all tokens of log of one plus the model output
# Padding tokens are masked out and only words with a weight above zero are kept
#
# Each document is its title and its text joined together, which is the usual BEIR way
# Documents are cut at 256 tokens, the same budget as the MS MARCO passages, so long abstracts lose their end
# Queries are cut at 64 tokens
#
# It runs on the Apple GPU when there is one and on the CPU when there is not
# Each batch holds at most 2048 padded tokens so the laptop does not run out of memory
# Documents are encoded in shards of 20000 so a run that stops can pick up where it left off
#
# Everything it writes goes into data/beir under the collection name
# docs csr and doc_ids txt hold the document vectors and their BEIR ids with one id per row
# queries_test csr and qids_test txt hold the test queries
# qrels test tsv holds the relevance labels in the TREC format that evaluate py reads
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, vstack

sys.path.insert(0, str(Path(__file__).resolve().parent))
from csr import read_csr, write_csr

ROOT = Path(__file__).resolve().parent.parent
BEIR = ROOT / "data" / "beir"
MODEL = "naver/splade-cocondenser-ensembledistil"
VOCAB = 30522
SHARD = 20_000


# This class loads the SPLADE model once and then encodes lists of texts
class Splade:
    def __init__(self):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForMaskedLM.from_pretrained(MODEL).to(self.device).eval()

    # Encode a list of texts into one sparse vector each
    # Each batch holds at most token_budget padded tokens
    # The model output is batch size times tokens times 30522 numbers, so 32 texts of 256 tokens take 1 GB
    # That is why batches of long documents have to stay small on a 16 GB Mac
    def encode(self, texts: list[str], max_length: int, token_budget: int = 2048, max_batch: int = 64) -> csr_matrix:
        torch = self.torch
        rows = []
        lens = [len(self.tok(t, max_length=max_length, truncation=True)["input_ids"]) for t in texts]
        # Sort the texts by length so each batch has texts of about the same length and needs less padding
        order = np.argsort(lens)
        out = [None] * len(texts)
        with torch.inference_mode():
            i = 0
            while i < len(order):
                # Fit as many texts in the batch as the token budget allows
                n = max(1, min(max_batch, token_budget // max(lens[order[min(i + max_batch, len(order)) - 1]], 1)))
                idx = order[i:i + n]
                i += n
                enc = self.tok([texts[j] for j in idx], max_length=max_length, truncation=True,
                               padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits
                # Do the SPLADE math in place so we do not make extra full size copies
                logits.relu_().log1p_()
                logits.mul_(enc["attention_mask"].unsqueeze(-1))
                vecs = logits.max(dim=1).values.float().cpu().numpy()
                # Free the GPU memory right away before the next batch
                del logits, enc
                if self.device == "mps":
                    torch.mps.empty_cache()
                # Keep only the words with a weight above zero
                for j, v in zip(idx, vecs):
                    nz = np.flatnonzero(v > 0)
                    out[j] = (nz.astype(np.int32), v[nz].astype(np.float32))
        # Put the vectors back in the original order of the texts
        for cols, vals in out:
            rows.append(csr_matrix((vals, cols, [0, len(cols)]), shape=(1, VOCAB)))
        return vstack(rows, format="csr")


# Encode some MS MARCO dev queries and compare them with the Big ANN vectors for the same queries
# If our encoder is set up right the two should be almost the same
def check():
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


# Encode one BEIR collection and write out its documents, queries and relevance labels
def beir(name: str):
    src = BEIR / "raw" / name
    dst = BEIR / name
    (dst / "shards").mkdir(parents=True, exist_ok=True)

    # Read the documents and join each title with its text
    ids, texts = [], []
    for line in open(src / "corpus.jsonl"):
        d = json.loads(line)
        ids.append(d["_id"])
        texts.append((d.get("title", "") + " " + d.get("text", "")).strip())
    (dst / "doc_ids.txt").write_text("\n".join(ids) + "\n")

    # Turn the relevance labels into the TREC format and find which queries are in the test set
    qrels = [l.rstrip("\n").split("\t") for l in open(src / "qrels" / "test.tsv")][1:]
    with open(dst / "qrels.test.tsv", "w") as f:
        for qid, did, rel in qrels:
            f.write(f"{qid} 0 {did} {rel}\n")
    test_q = sorted({q for q, _, _ in qrels}, key=lambda x: (len(x), x))
    qtext = {}
    for line in open(src / "queries.jsonl"):
        d = json.loads(line)
        qtext[d["_id"]] = d["text"]

    # Encode the test queries first since there are only a few of them
    enc = Splade()
    print(f"{name}: {len(ids):,} docs, {len(test_q)} test queries, device {enc.device}")
    write_csr(dst / "queries_test.csr", enc.encode([qtext[q] for q in test_q], 64))
    (dst / "qids_test.txt").write_text("\n".join(test_q) + "\n")

    # Encode the documents one shard at a time and skip any shard that is already done
    t0 = time.time()
    shards = []
    for s in range(0, len(texts), SHARD):
        path = dst / "shards" / f"{s // SHARD:04d}.csr"
        if not path.exists():
            write_csr(path, enc.encode(texts[s:s + SHARD], 256))
            done = min(s + SHARD, len(texts))
            print(f"  {done:,}/{len(texts):,} docs, {done / (time.time() - t0):.0f} docs/s", flush=True)
        shards.append(read_csr(path))
    # Stack all the shards into one document file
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
