# Hybrid Graph Search Engine

Fast approximate search over SPLADE vectors. A cheap inverted-index lookup on the query's strongest words picks starting points, and an HNSW graph walk finishes the search.

Course project for CS 6913 Web Search Engines (NYU, Fall 2026). Full plan: [docs/PLAN.md](docs/PLAN.md).

## Research questions
1. Is graph search faster than the inverted index for SPLADE at the same accuracy?
2. Is the hybrid faster than both?
3. Why is graph search harder on sparse vectors, and do simple fixes help?
4. Do the results hold beyond MS MARCO (BEIR TREC-COVID, FiQA)?

## How it works
```
query → SPLADE vector
  A  inverted index, full query (MaxScore / Block-Max WAND)
  B  HNSW from its fixed entry point
  C  top-t words → inverted index → top-s seeds → HNSW walk from the seeds   (hybrid)
  D  same seeds → flat k-NN graph expansion                                 (LADR-style)
```

Rust does everything that gets timed. Python does data prep, evaluation and plots. They only share files:
- vectors: Big-ANN 2023 sparse CSR format
- results: TREC run files
- stats: one JSON line per query (µs, docs scored, postings read, hops)

## Data
`python/prepare_data.py` builds everything in `data/` (gitignored):
- `docs_1m.csr` (1.02 GB): SPLADE vectors for the pset3 1M MS MARCO subset (every judged passage included), streamed out of the Big-ANN 2023 `base_full.csr.gz` without storing the 9 GB file. Row i of Big-ANN = passage id i.
- `queries_{dl19,dl20,dev}.csr`: Big-ANN query vectors (same SPLADE model), no encoding needed.
- Needs `data/raw/subset_ids.tsv` and `data/raw/qrels.{dl19,dl20,dev}.tsv` from the course starter files.

Sanity check: exact SPLADE on DL19 gives nDCG@10 0.749, MRR@10 0.911, Recall@1000 0.940.

## Inverted index
```bash
target/release/build_index --docs data/docs_1m.csr --out index/invidx.bin
target/release/search --method daat --index index/invidx.bin --queries data/queries_dl19.csr \
  --query-ids data/qids_dl19.txt --doc-ids data/doc_ids_1m.txt --k 1000 \
  --out runs/daat_dl19.trec --stats runs/daat_dl19.stats.jsonl
```
289 MB, built in under 3 s. Exhaustive search: ~49 ms/query, scores ~74% of all docs per query (SPLADE's long lists).

## Layout
```
rust/core     sparse vectors, CSR files, dot products
rust/invidx   inverted index, MaxScore, BMW, seeding
rust/graph    hnsw_rs wrapper (doc-id nodes + sparse distance), seeded search
rust/vendor   hnsw_rs 0.3.5 with multi-entry layer-0 search and hop counts
rust/cli      programs: exact, build_index, build_hnsw, search
python/       prepare_data, encode, sweep, evaluate, plots
configs/      sweep settings
docs/         plan
```

## Setup
```bash
cargo build --release
cargo test --release

python3 -m venv .venv && source .venv/bin/activate
pip install -r python/requirements.txt
```

## Status
- [x] Repo layout, CSR reader/writer (Rust + Python), sparse dot products
- [x] Exact brute-force search (`exact`)
- [x] hnsw_rs sparse distance (`C − dot`) with a call counter
- [x] Data prep: 1M subset (`python/prepare_data.py`), query vectors from Big-ANN
- [x] In-memory inverted index (8-bit weights, 128-posting blocks, block max scores) + exhaustive DAAT search
- [x] MaxScore, Block-Max WAND (both safe: same top k as exhaustive), query word pruning (`--query-terms N`)
- [x] HNSW build + search with hnsw_rs (`build_hnsw`, `search --method hnsw`), save/reload
- [x] Seeded HNSW search (vendored hnsw_rs in `rust/vendor/hnsw_rs`, see VENDORED.md)
- [x] Hybrid: `search --method hybrid --seed-terms t --seeds s --ef N`
- [x] LADR-style variant (`ladr-pro`, `ladr-ada`) on HNSW layer-0 neighbour lists; two-step `rerank` baseline; `--seed-mode random` ablation
- [ ] Seismic baseline
- [ ] Experiments, BEIR, report
