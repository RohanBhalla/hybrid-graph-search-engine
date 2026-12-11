
# Hybrid Inverted Index + Graph Search for SPLADE

## The idea
- SPLADE beats BM25 on quality but is slow: queries have many words, so inverted-index speed tricks work poorly
- HNSW is fast for dense vectors, but each step costs more on sparse vectors
- **Plan:** inverted index with only the query's strongest words → good starting points → HNSW finishes the search

> [!quote] Professor feedback
> "An interesting project. For related work, please look at https://arxiv.org/pdf/2307.16779 and https://smac.pub/ecir2024-reverted and related papers."
> → LADR is the closest prior idea, so the plan adds a **LADR-style variant** as a direct comparison.

## Research questions + hypotheses
**Main question:** can a cheap inverted-index lookup give HNSW better starting points, so the graph reaches the same accuracy with less work than either method alone?

| RQ | Question | Hypothesis |
|---|---|---|
| RQ1 | Is graph search faster than the inverted index at the same accuracy? | Yes at high recall. HNSW visits a few thousand docs; MaxScore/BMW still walk long lists for 30–100 query words |
| RQ2 | Is the hybrid faster than both? | Yes. Seeds from the top 3–5 words sit near the answer → fewer hops and score computations |
| RQ3 | Why is graph search harder on sparse vectors? Do simple fixes help? | Each sparse dot product is a slow list merge. Dense query array, doc pruning, 8-bit weights cut cost a lot |
| RQ4 | Do results hold beyond MS MARCO? | Ranking of methods holds; hybrid gains less where top query words are weaker signals |

## Datasets
| Dataset | Size | Queries / labels | Role |
|---|---|---|---|
| MS MARCO passages | 1M of 8.8M | TREC DL 2019 (43), DL 2020 (54), graded 0–3; dev for extra | Main test |
| Big-ANN 2023 sparse track | 8.8M vectors | Ready SPLADE vectors + exact answers for dev | Skip encoding |
| BEIR TREC-COVID | 171K | 50 queries | Science |
| BEIR FiQA | 57K | 648 queries | Finance |
| BEIR NQ | 2.68M | 3,452 queries | Wikipedia, only if time allows |

- 1M subset must contain every judged passage (same as pset3)
- BEIR needs SPLADE encoding → GPU

## Architecture + data flow
```
OFFLINE
Passages → SPLADE encoder (or Big-ANN vectors) → doc vectors (~120 term,weight each)
   ├─ Inverted index   (pset2 engine, int weights, blocks + max scores)
   ├─ Forward index    (doc → vector, in RAM)
   └─ HNSW graph       (edges by sparse dot product)

QUERY TIME
Query → SPLADE query (30–100 words)
   A: inverted index, full query (MaxScore / BMW)
   B: HNSW from fixed entry point (scores via forward index)
   C: top-t words → inverted index → top-s seeds → HNSW bottom layer from seeds (full query scores)
→ top-10 / top-100

EVAL
exact SPLADE top-k (brute force) + qrels → recall vs exact, nDCG, MRR, latency, memory → plots
```
Hybrid knobs: `t` = seed words (1–10), `s` = seeds (10–1000), `ef` = graph candidate list size

## Tests to run
| ID | Test | What varies | Answers |
|---|---|---|---|
| T0 | Exact SPLADE (brute force) | — | Ground truth + ceiling |
| T1 | Inverted index sweep | exhaustive, MaxScore, BMW; query word pruning | RQ1 |
| T2 | HNSW sweep | M, efConstruction, efSearch | RQ1 |
| T3 | Hybrid sweep | t, s, ef | RQ2 |
| T4 | LADR-style variant | same seeds, flat k-NN graph, expand neighbours | RQ2 vs prior work |
| T5 | Sparse graph cost study | dense query array, doc pruning, 8-bit weights, reordering | RQ3 |
| T6 | Seeding ablation | random vs top-word seeds vs entry point | Is seeding the reason? |
| T7 | BEIR repeat | best settings | RQ4 |

## Evaluation
**Accuracy**
- **Recall@10 vs exact SPLADE** → main "same accuracy" measure
- nDCG@10, MRR@10, Recall@1000 vs human labels (TREC DL: label ≥ 2 relevant for MRR/recall)

**Cost**
- Mean + p99 ms/query, single thread, same machine
- Search memory, index size, build time
- Machine-independent: docs scored, postings read, graph hops

**Comparison**
- Recall vs ms/query curve per method (up-left wins)
- Speed at fixed recall targets (90%, 95% of exact top-10)
- 5 timing runs, mean, warm cache
- Paired t-test on nDCG@10

## Build checklist
**Phase 1: Data + vectors**
- [ ] Get SPLADE doc vectors (Big-ANN or own encoding)
- [ ] Build 1M subset with all judged passages
- [ ] Encode TREC DL 2019/2020 + dev queries
- [ ] One binary vector format all tools read

**Phase 2: Ground truth + inverted index**
- [ ] Brute-force exact top-1000 for all queries
- [ ] Integer SPLADE weights into pset2 inverted index
- [ ] Per-block max scores; MaxScore + Block-Max WAND
- [ ] Query word pruning

**Phase 3: Graph search**
- [ ] Forward index: doc ID → sparse vector
- [ ] Sparse dot product (merge + dense-query-array versions)
- [ ] hnsw_rs with custom sparse distance (`C − dot`)
- [ ] Counters: score computations, hops
- [ ] Run Seismic on the same 1M vectors

**Phase 4: Hybrid**
- [ ] Seed step: top-t words → inverted index → top-s docs
- [ ] Local copy of hnsw_rs + `search_from_seeds` on bottom layer
- [ ] LADR-style variant (flat k-NN graph + expansion)

**Phase 5: Experiments + write-up**
- [ ] Eval script: recall vs exact, nDCG, MRR, latency, memory
- [ ] Run T0–T6 on MS MARCO 1M
- [ ] Encode BEIR, run T7
- [ ] Plots + tables
- [ ] Report

## Related work
| Work | What it does | Same | Different |
|---|---|---|---|
| **LADR** (Kulkarni, MacAvaney et al., SIGIR 2023) — *feedback* | BM25 seeds → dense k-NN doc graph expansion; adaptive version repeats until top results stop changing | Lexical seeds + graph. Closest idea | Dense vectors + separate BM25; one-hop expansion. Ours: one SPLADE model, HNSW walk |
| **Query-Document Graph** (Frayling, MacAvaney et al., ECIR 2024) — *feedback* | Graph with query + doc nodes; walk depends on the query, during re-ranking | Graph walk finds docs first stage missed | Quality goal (+5.8% nDCG@10 DL19), not speed; costly re-ranker |
| **GAR** (MacAvaney et al., CIKM 2022) | Adaptive re-ranking over a corpus graph | Corpus graph seeded by first stage | Quality, not speed. Base of LADR + QDG |
| **Seismic** (Bruch, Nardini, Rulli, Venturini, SIGIR 2024) | Fast approximate SPLADE: pruned, blocked inverted lists with summaries | Same problem + vectors | Inverted index only. Strongest baseline |
| **Seismic + k-NN graph** (same authors, CIKM 2024) | Adds k-NN graph, scores neighbours of found docs | Very close: inverted index then graph, for SPLADE | One-hop expansion, not HNSW walk; no sparse-cost study |
| **Big-ANN 2023 sparse track** (NeurIPS 2023) | Competition on SPLADE MS MARCO; graph methods did well | Graph on SPLADE | No inverted-index seeding |
| **BMP** (Mallia et al., SIGIR 2024) | Block-max pruning for learned sparse | Speeds up SPLADE | Inverted index only |
| **Bridging dense + sparse MIPS** (Bruch et al., TOIS 2024) | Sparse → dense sketches for dense ANN | ANN for sparse | Changes vectors; we keep exact scores |

> [!tip] What is new here
> - **One representation end to end**: seeds + graph both SPLADE (LADR needs BM25 + dense model)
> - **Seeds feed an HNSW walk**, not a fixed one-hop expansion
> - **Explains the sparse graph slowdown** (RQ3) with counters + simple fixes
> - **Head-to-head on one engine + machine**: inverted index vs HNSW vs hybrid vs LADR-style, plus BEIR

> [!warning] Verify
> Seismic + k-NN graph, BMP and Bridging MIPS citations are from memory. Seismic + k-NN graph is the biggest novelty risk → read it first.

## Rust + Python setup
Rust does everything that gets timed. Python does everything around it. They only share files.

| Rust (fast, timed) | Python (setup, analysis) |
|---|---|
| Read SPLADE vectors | Download Big-ANN vectors, BEIR data |
| Build inverted index, forward index, HNSW (hnsw_rs) | Encode queries + BEIR passages |
| Search: MaxScore/BMW, HNSW, hybrid, LADR-style | Build 1M subset with judged passages |
| Exact brute-force top-k | Run sweeps by calling Rust programs; run Seismic |
| Per-query time, docs scored, postings, hops, peak memory | Score runs (ir_measures), plots, tables |

**Files between them**
- Vectors: Big-ANN sparse format as is: header (rows, cols, nnz) → `indptr` i64, `indices` i32, `data` f32. In Python = `scipy.sparse.csr_matrix`
- Results: TREC run file `qid Q0 docid rank score tag`
- Stats: one JSON line per query (µs, docs scored, postings, hops)

**Repo layout**
```
rust/      core/ (vectors, dot product)  invidx/ (MaxScore, BMW)
           graph/ (hnsw_rs wrapper, seeded search, LADR-style)
           vendor/hnsw_rs/  (local copy with search_from_seeds)
           bins: exact, build_index, build_hnsw, search
python/    prepare_data.py  encode.py  sweep.py  evaluate.py  plots.py
configs/   sweep settings     data/  runs/  results/
```

> [!warning] hnsw_rs (v0.3.5): two changes needed (checked in the crate source)
> - **Seeded search:** `search_layer` is private and starts from one entry point → keep a local copy of the crate, add `search_from_seeds(query, seeds, ef)`
> - **No negative distances:** crate asserts `dist >= 0` → use `C − dot` with `C` above the largest possible score (rankings unchanged)
> - Vectors = slices of `(term u32, weight f32)`; a counter inside the custom distance gives score computations

## Decisions (2026-12-06)
| # | Topic | Decision |
|---|---|---|
| D1 | Language | Rust engine + Python for data, eval, plots |
| D2 | HNSW | hnsw_rs + custom sparse distance; local copy for seeded search |
| D3 | Vectors | Big-ANN 2023 cut to 1M; encode only queries |
| D4 | Corpus size | 1M only. No 8.8M run (not needed for any RQ). Report notes the subset is built around judged passages, so scores run higher than on the full collection |
| D5 | Hybrid design | HNSW walk from seeds + LADR-style variant |
| D6 | Baselines | Own MaxScore/BMW + Seismic |
| D7 | "Same accuracy" | Recall@10 vs exact at 90% + 95%, plus nDCG@10 |
| D8 | Seed words | Highest SPLADE query weight |
| D9 | BEIR | TREC-COVID + FiQA; NQ only if time allows |
| D10 | Timing machine | Laptop, single thread (plugged in, apps closed; memory = peak RSS) |
| D11 | Index weights | 8-bit (0–255). Kept: DL19 +0.0003, DL20 −0.0025, dev MRR +0.0004 nDCG/MRR vs exact; top-10 overlap ≥ 99.3% (within noise) |
| D12 | Index location | Fully in memory, same as HNSW (timings compare search work, not disk) |
| D13 | Response to Seismic | Swap MaxScore for Seismic as the hybrid's seed step; test whether the graph still adds anything (2026-12-10) |
| D14 | CPU flags | target-cpu=native for our engine too, same as Seismic (2026-12-10) |

## Ground truth (exact SPLADE, 1M subset, 2026-12-09)
| Set | Queries | nDCG@10 | MRR@10 | Recall@1000 | Time |
|---|---|---|---|---|---|
| DL19 | 43 | 0.749 | 0.911 | 0.940 | 5.7 s |
| DL20 | 54 | 0.730 | 0.844 | 0.946 | 5.7 s |
| dev | 1000 | — | 0.675 | 0.992 | 98 s |

- Dev MRR@10 is far above full-collection numbers (~0.38) because the subset is built around judged passages (few distractors). Report this.
- `C` for hnsw_rs = 205 (max doc norm 14.2, max query norm 7.3); highest real query score is 33.1.

## Inverted index baselines (dev, 1000 queries, laptop, 1 thread, 2026-12-09)
| Method | k | ms/query | p99 ms | Docs scored | Recall@10 vs exact | MRR@10 |
|---|---|---|---|---|---|---|
| Exhaustive DAAT | 10 | 49.2 | 102 | 748K | 0.993 | 0.676 |
| **MaxScore** | 10 | **19.6** | 61 | 365K | 0.993 | 0.676 |
| BMW | 10 | 315 | 1334 | 8K | 0.993 | 0.676 |
| MaxScore, top 30 words | 10 | 11.9 | 23 | 293K | 0.964 | 0.677 |
| MaxScore, top 20 words | 10 | 7.7 | 15 | 229K | 0.927 | 0.674 |
| MaxScore, top 10 words | 10 | 2.9 | 7 | 122K | 0.820 | 0.666 |
| MaxScore, top 5 words | 10 | 1.0 | 3 | 57K | 0.654 | 0.633 |
| Exhaustive / MaxScore / BMW | 1000 | 49.8 / 34.1 / 605 | | | | |

- Recall 0.993 (not 1.0) for the full methods = 8-bit weights; MaxScore and BMW match exhaustive exactly
- BMW is slow on SPLADE (~50-word queries): matches Mackenzie, Trotman & Lin 2021 ("Wacky Weights")
- **Targets for HNSW / hybrid:** 95% recall@10 → beat ~12 ms; 90% → beat ~6–7 ms
- Top 5 words alone find 65% of exact top 10 in 1 ms → promising seeds for the hybrid

## HNSW first results (M=16, efC=100, dev k=10, 2026-12-09) — ⚠️ INVALID, see bug below
Build: 9 min on 8 cores, 2.9 GB peak RAM, 1.6 GB on disk (572 MB graph + 1,032 MB vector copy).

| efSearch | ms/query | Docs scored | Recall@10 vs exact | MRR@10 |
|---|---|---|---|---|
| 10 | 0.35 | 390 | 0.526 | 0.382 |
| 40 | 0.84 | 880 | 0.660 | 0.499 |
| 160 | 2.25 | 2,489 | 0.724 | 0.560 |
| 640 | 7.61 | 7,992 | 0.756 | 0.571 |
| 5000 (100 q) | 44.8 | 45,530 | 0.761 | — |

- **Recall plateaus at ~0.76** even scoring 45K docs → true top-10 docs are hard to reach, not an ef problem
- Likely cause: inner product is not a distance (a doc is not closest to itself); high-weight "hub" docs fill neighbour lists, normal docs lose incoming links → core RQ3 finding
- Intermittent SIGBUS (exit 138) when loading the graph: 6 of ~25 runs, all soon after the build; not reproducible later (14 clean runs). Runs now retry and keep logs in runs/logs/

### Fix 1: MIPS→L2 transform (Bachrach et al. 2014) — does not work for SPLADE
- Idea: add one term √(M² − |x|²) per doc so all docs have length M; L2 nearest = highest score
- Distance is exact (0 error on every pair), but on a 3,000-doc test the L2 graph found 29% of the true top 10 at ef=100 and 89% at ef=3000 (= every doc), vs 99% for the dot graph
- Why: SPLADE doc lengths vary (median 7.5, max 14.2), so the extra term holds **72%** of the median doc's squared length (59% at p10). Doc–doc distances mostly compare lengths, so the graph links docs by length, not content
- Not built at 1M (would be worse). Code kept (`--dist l2`) as a documented negative result for RQ3

### ⚠️ Bug: hnsw_rs corrupts sparse vectors on reload (found 2026-12-09)
- hnsw_rs reloads every saved vector at one fixed length (the first vector's). Built for dense vectors.
  Long sparse vectors get cut; short ones read past their buffer → wrong scores + the random SIGBUS crashes
- So the first 1M sweep searched corrupted vectors: **the 0.76 plateau and the "hub" explanation are not valid**
- Fix: graph nodes store only the doc id; the distance looks the vector up in our own docs_1m.csr.
  Reload is now exact (tested), and the graph no longer stores a second 1 GB copy of the vectors
- Rebuilding the 1M graph and re-running the sweep

## HNSW results after the fix (M=16, efC=100, dot, dev k=10, 2026-12-09)
Build: 9.7 min on 8 cores, 2.9 GB peak RAM. On disk: 573 MB graph + 24 MB ids (was 1.6 GB). Search RSS ~3.5–4.3 GB.

| Method | ms/query | p99 ms | Docs scored | Recall@10 vs exact | MRR@10 |
|---|---|---|---|---|---|
| HNSW ef=10 | 0.47 | 1.0 | 399 | 0.655 | 0.430 |
| HNSW ef=40 | 1.07 | 2.3 | 892 | 0.830 | 0.564 |
| HNSW ef=80 | 1.85 | 4.1 | 1,453 | 0.875 | 0.595 |
| HNSW ef=160 | 2.81 | 5.3 | 2,502 | 0.910 | 0.625 |
| HNSW ef=320 | 5.43 | 9.8 | 4,457 | 0.934 | 0.643 |
| HNSW ef=640 | 9.22 | 16.2 | 8,074 | 0.951 | 0.651 |
| MaxScore top 20 words | 7.67 | 14.8 | 229K | 0.927 | 0.674 |
| MaxScore top 30 words | 11.91 | 22.7 | 293K | 0.964 | 0.677 |

**RQ1 so far:** at 90% recall HNSW is ~2.5× faster than MaxScore (2.8 ms vs ~6.5 ms); at 95% they are about even (9.2 ms vs ~10 ms). HNSW scores 30–100× fewer docs, but each graph step costs more.
**Note:** at the same recall HNSW has lower MRR@10 (0.625 vs 0.674): HNSW tends to miss the very top docs, while pruned MaxScore misses lower-ranked ones. Worth a closer look for the hybrid (seeds should catch the top docs).

## Hybrid results (RQ2) — dev, 1000 queries, k=10, laptop, 1 thread, 2026-12-09
Hybrid = MaxScore on the query's top t words → top s docs as seeds → HNSW layer-0 search from them (M=16, efC=100 graph).
Rerank = same seeds re-scored with the full query, no graph (two-step baseline, Mackenzie et al.).

**Fastest setting reaching each recall@10 target (vs exact SPLADE):**
| Target | HNSW | MaxScore (pruned) | Rerank (no graph) | **Hybrid** |
|---|---|---|---|---|
| ≥ 0.90 | 2.96 ms (ef=160) | 7.67 ms (top 20 words) | 1.58 ms (t=5, s=100) | **0.86 ms** (t=3, s=10, ef=20) |
| ≥ 0.95 | 9.55 ms (ef=640) | 11.9 ms (top 30 words) | 3.17 ms (t=5, s=1000) | **0.98 ms** (t=3, s=100, ef=10) |
| ≥ 0.99 | — | 19.6 ms (all words) | 4.22 ms (t=10, s=100) | **2.40 ms** (t=5, s=100, ef=20) |

- Hybrid MRR@10 0.664–0.675 ≈ exact (0.675); plain HNSW only 0.62–0.65 at the same recall
- Graph adds real value over seeds alone: t=3 s=10 → rerank 0.497 recall, hybrid 0.928 (+0.4 ms)
- Seed step is most of the hybrid's time (0.45 of 0.98 ms at the 95% point); graph needs only 10–20 hops vs 170–650 for plain HNSW
- Speedups: ~10× vs HNSW and MaxScore at 95%; 1.8–3.2× vs the two-step rerank baseline
- Still to check: DL19/DL20 (nDCG@10), seeding ablation (random seeds), LADR-style variant, Seismic

## Seeding ablation (T6) and LADR-style variant (T4) — dev, k=10, 2026-12-09
**T6: random seeds ≈ plain HNSW** (hybrid with s random docs: 0.906 recall at ef=160 vs 0.910 plain HNSW; 0.738 vs 0.758 at ef=20). Starting from many points does nothing by itself; the seeds must come from the strong query words.

**T4: adaptive LADR on the same graph ties the HNSW walk** (HNSW layer-0 neighbour lists as the doc graph, same seeds):
| Seeds | Proactive LADR | Adaptive LADR (c=10 / c=20) | Hybrid HNSW walk (ef=10–20) |
|---|---|---|---|
| t=3 s=10 | 0.63 ms, 0.734 | 0.76 ms 0.903 / 0.98 ms 0.939 | 0.86 ms, 0.928 |
| t=3 s=100 | 2.27 ms, 0.912 | 1.04 ms 0.957 / 1.18 ms 0.971 | 0.98 ms 0.953 / 1.17 ms 0.968 |
| t=5 s=100 | 3.00 ms, 0.978 | 1.76 ms 0.985 / 1.93 ms 0.992 | 2.40 ms, 0.991 |

- The big win is **seeding from the inverted index**; *how* the graph is walked afterwards matters little (HNSW walk ≈ adaptive LADR; LADR slightly faster at 99%)
- Proactive LADR (one expansion round) is clearly worse
- ⚠️ Weakens the novelty claim "seeds feed an HNSW walk instead of LADR's expansion" — report it honestly. What stays new: one SPLADE model for seeds and graph (LADR used BM25 + dense), sparse-graph cost study (RQ3), head-to-head on one engine

## TREC DL 2019 / 2020 (k=10, nDCG@10, paired t-test vs exact) — 2026-12-09
| Method | DL19 nDCG@10 | DL19 R@10 | DL19 ms | DL20 nDCG@10 | DL20 R@10 | DL20 ms |
|---|---|---|---|---|---|---|
| Exact | 0.749 | 1.000 | — | 0.730 | 1.000 | — |
| MaxScore (all words) | 0.749 | 1.000 | 15.5 | 0.727 | 0.994 | 17.4 |
| MaxScore top 20 words | 0.755 | 0.940 | 5.7 | 0.726 | 0.937 | 6.5 |
| HNSW ef=160 | 0.727 | 0.977 | 2.5 | 0.731 | 0.980 | 2.8 |
| **Hybrid t3 s10 ef20** | 0.749 | 0.991 | **0.64** | 0.733 | 0.974 | **0.68** |
| Hybrid t3 s100 ef10 | 0.750 | 0.993 | 0.79 | 0.728 | 0.993 | 0.94 |
| Rerank t5 s100 | 0.748 | 0.998 | 1.48 | 0.727 | 0.993 | 1.63 |
| Adaptive LADR t3 s100 c10 | 0.750 | 0.993 | 0.80 | 0.730 | 0.994 | 0.93 |
| Hybrid, random seeds | 0.727 | 0.977 | 2.75 | 0.731 | 0.980 | 2.63 |

- No method differs significantly from exact on nDCG@10 (all p > 0.14; only 43 / 54 queries)
- DL queries are easier than dev: hybrid reaches 97–99% of the exact top 10 in under 1 ms
- Same picture as dev: hybrid ≈ adaptive LADR, both ~2× faster than two-step rerank, ~4× faster than HNSW, ~8–25× faster than MaxScore

## RQ3 cost study (T5) — dev, k=10, all configs timed in one session, 2026-12-09
Switches (apply to HNSW, hybrid, LADR, rerank): `--scorer merge|dense|compact`, `--visited hash|stamp`.

**Time per score computation on the graph side (µs, seed step excluded):**
| Run | merge + hash (baseline) | dense + hash | dense + stamp | compact + stamp |
|---|---|---|---|---|
| HNSW ef=160 | 1.20 | 0.55 | 0.57 | 0.53 |
| HNSW ef=640 | 1.21 | 0.57 | 0.53 | 0.53 |
| Hybrid t3 s100 ef10 | 1.18 | 0.57 | 0.56 | 0.64 |
| Adaptive LADR t3 s100 c10 | 1.01 | 0.44 | 0.40 | 0.38 |

**Whole query (ms) and recall@10:**
| Run | merge + hash | dense + hash | compact + stamp |
|---|---|---|---|
| HNSW ef=160 | 2.99 (0.910) | 1.38 (0.910) | 1.32 (0.906) |
| HNSW ef=640 | 9.73 (0.951) | 4.56 (0.951) | 4.27 (0.945) |
| Hybrid t3 s100 ef10 | 0.98 (0.953) | 0.83 (0.953) | 0.86 (0.947) |
| Hybrid t5 s100 ef20 | 1.98 (0.991) | 1.70 (0.991) | 1.78 (0.985) |
| Adaptive LADR t3 s100 c10 | 0.96 (0.957) | 0.80 (0.957) | 0.78 (0.952) |
| Rerank t5 s100 | 1.63 (0.947) | 1.51 (0.947) | 1.67 (0.942) |

- **Biggest cost was the list merge:** query in an array halves the cost per score (1.2 → 0.55 µs) with identical results. HNSW gets 2.2× faster (ef=640: 9.7 → 4.6 ms, now 2.6× faster than MaxScore at 95%)
- **Visited HashMap was not the bottleneck** (stamp array: within noise)
- **Compact u16/u8 docs:** 383 MB instead of 1 GB, small speed gain for HNSW only, recall −0.5 to −0.7 points → not worth it at 1M
- **Hybrid only gains 1.1–1.2×**: its graph part is now ~0.15–0.3 ms; the MaxScore seed step (0.45–1.5 ms) is most of the time → the seed step is the next bottleneck
- Remaining ~0.4–0.55 µs per step: heap entries allocated per candidate (Arc), lock per neighbour list, random memory access to docs
- ⚠️ Timings vary ~±10–20% between sessions (hybrid t5 s100 ef20: 2.40 ms earlier, 1.98 ms here). Final tables need repeated runs (plan: 5 runs, mean)

## Seismic baseline (D6) — dev, k=10, 1 thread, 2026-12-10
Built with the authors' tuned splade-cocondenser settings (dotvbyte, centroid 0.2, energy 0.5, max_fraction 3), n_postings scaled to 1M (500 / 1000). Build 2–3 min (all threads), 0.9 / 1.3 GB on disk. Compiled with target-cpu=native (authors' recommendation); our engine is not yet.

**Fastest setting reaching each recall@10 target (vs exact SPLADE):**
| Target | MaxScore | HNSW (dense) | Hybrid (dense) | Adaptive LADR (dense) | **Seismic** |
|---|---|---|---|---|---|
| ≥ 0.90 | 7.67 ms | 1.38 ms | 0.66 ms | ~0.7 ms | **0.10 ms** (np500 qc6 hf1.0) |
| ≥ 0.95 | 11.9 ms | 4.56 ms | 0.83 ms | 0.80 ms | **0.135 ms** (np1000 qc4 hf0.9) |
| ≈ 0.99 | 19.6 ms | — | 1.70 ms | 1.67 ms | **0.44 ms** (np1000 qc10 hf0.7, R 0.990) |

- **Seismic is 6–8× faster than our hybrid at 90–95%, ~4× at 99%**, at the same MRR@10 (0.675)
- RQ2 answer, honestly: the hybrid beats plain HNSW, MaxScore and two-step rerank, but **not** a state-of-the-art approximate inverted index
- Our hybrid's bottleneck is its MaxScore seed step (0.45–1.5 ms) — Seismic alone is faster than our seed step
- Natural follow-ups: (a) Seismic as the seed step for the graph; (b) Seismic's built-in k-NN graph mode (nknn), i.e. the CIKM 2024 "Seismic + k-NN graph" paper — the closest related work

## Seismic seeds + graph (D13) — dev, k=10, native build, dense + stamp, 2026-12-10
Seed step = Seismic top-s (1 thread, time measured per query and included), then our graph step from those seeds.

**Fastest setting reaching each recall@10 target:**
| Target | Seismic alone | Seismic seeds + adaptive LADR | Seismic seeds + HNSW walk | Seismic seeds + rerank only | MaxScore seeds + LADR |
|---|---|---|---|---|---|
| ≥ 0.90 | **0.096 ms** | 0.148 | 0.169 | 0.127 | 0.79 |
| ≥ 0.95 | **0.134 ms** | 0.148 | 0.169 | 0.217 | 0.79 |
| ≥ 0.97 | **0.186 ms** | 0.215 | 0.234 | 0.217 | 1.69 |
| ≥ 0.98 | 0.235 | **0.215 ms** | 0.248 | — | 1.69 |
| ≥ 0.99 | ~0.44 (best 0.990) | **0.282 ms** | 0.307 | — | 1.69 |

- **Below ~95% recall, Seismic alone is best.** The graph step costs ~0.08–0.1 ms, more than it saves
- **At 98–99% recall, Seismic seeds + graph beats Seismic alone** (~1.5× at 99%): 10–30 cheap seeds plus a short graph walk reach the last few % that Seismic only gets by scanning much more
- Graph adds a lot over rerank-only (s10 seeds: 0.856 → 0.962 recall for +0.08 ms)
- Adaptive LADR stays slightly ahead of the HNSW walk from the same seeds
- Native CPU flags changed our timings little (MaxScore 19.7 ms, HNSW ef=160 1.35 ms)
- **Story for the report:** inverted-index seeding is what makes graph search on SPLADE fast; with a strong seed step (Seismic), a graph step is a cheap way to push recall from ~97% to 99%+

## ✅ Final MS MARCO results (5 interleaved repeats, native build, 1 thread, 2026-12-10)
Full table: `results/final_msmarco.csv` · Plots: `results/plots/recall_vs_ms_final_{dev,dl19,dl20}.png`
Repeat-to-repeat SD mostly < 5% of the mean (larger for HNSW ef=640 and one Seismic setting).

**Dev (1000 queries) — fastest per recall@10 target, ms/query (mean of 5):**
| Target | MaxScore | HNSW | MaxScore seeds + graph | Seismic alone | **Seismic seeds + graph** |
|---|---|---|---|---|---|
| ≥ 0.90 | 7.82 | 1.38 | 0.68 (hybrid t3 s10) | **0.110** | 0.165 (LADR) |
| ≥ 0.95 | 11.93 | 5.53 | 0.84 (hybrid t3 s100) | **0.140** | 0.165 (LADR, 0.962) |
| ≥ 0.98 | 19.80 | — | 1.66 (LADR) | 0.295 | **0.210** (LADR, 0.984) |
| ≥ 0.99 | 19.80 | — | 1.66 (LADR) | 0.517 | **0.308** (LADR, 0.993) |

- MRR@10 ≈ 0.675 for everything seeded; plain HNSW lower (0.56–0.65); random seeds = plain HNSW
- DL19 / DL20: same ordering; Seismic seeds + LADR reaches 0.991 recall in 0.10 / 0.12 ms; nDCG@10 within ±0.005 of exact for all seeded methods
- **Answers:** RQ1 HNSW beats MaxScore at equal recall (2.5–6×) but loses MRR. RQ2 the hybrid idea works: seeds are what matter; with Seismic seeds a short graph step is the fastest way to ≥98% recall (1.4–1.7× vs Seismic alone). RQ3 list-merge scoring was the main per-step cost (fix: 2.2×); MIPS→L2 fails; hnsw_rs reload bug. RQ4 BEIR next

## ✅ BEIR FiQA (RQ4) — 57,638 docs, 648 queries, 3 interleaved repeats, 2026-12-10
Exact SPLADE: nDCG@10 0.348, MRR@10 0.419, R@1000 0.840 (published SPLADE++ ≈ 0.34–0.35 → encoding OK).
Indexes: inverted 21 MB (0.1 s build), HNSW M16 efC100 32 s on 8 threads, Seismic np50 / np150 (15 / 24 s).
Seismic n_postings scaled from MS MARCO (500 at 1M ≈ top 0.05% per word → ~30 at 57K); np50 tops out at 82% recall, so np150 added.
Config: `configs/beir_fiqa.toml` (written by `python/make_beir_config.py fiqa 50 150`). Table: `results/final_fiqa.csv`.

**Fastest ms/query per recall@10 target:**
| Target | MaxScore | HNSW | MaxScore seeds + graph | Seismic | **Seismic seeds + graph** |
|---|---|---|---|---|---|
| ≥ 0.90 | 2.33 | 0.48 | 0.51 | 0.180 | **0.151** |
| ≥ 0.95 | 3.88 | 0.83 | 0.51 | 0.292 | **0.243** |
| ≥ 0.98 | 3.88 | 2.75 | 0.67 | 0.463 | **0.326** |
| ≥ 0.99 | 3.88 | — | — (0.989) | — (0.984) | **0.573** (0.998) |

- Same ordering as MS MARCO; Seismic seeds + graph is now fastest at **every** target (FiQA is harder for Seismic's static pruning)
- Random seeds = plain HNSW again (0.964 vs 0.963 recall at ef160); rerank-only t5 s100 0.874 → graph 0.965 (+0.14 ms)
- Plain HNSW loses nDCG@10 at the same recall (0.335 at 96% vs exact 0.348, p < 0.001); seeded methods ≈ exact

## ✅ BEIR TREC-COVID (RQ4) — 171,332 docs, 50 queries, 3 interleaved repeats, 2026-12-11
Encoding: 2 h 24 min on the M1 GPU (~20 docs/s), token-budget batches + MPS memory cap (0.6/0.5 watermarks); RSS ≤ 0.9 GB, no new swap.
Exact SPLADE: nDCG@10 0.728, MRR@10 0.908 (published SPLADE++ ≈ 0.71–0.73 → encoding OK). Avg 163 terms/doc, 60/query.
Seismic n_postings 100 / 300 (scaled like FiQA); np100 tops out at 67%. Extra high-recall settings added at the end of `configs/beir_trec-covid.toml`.
Table: `results/final_trec-covid.csv`.

**Fastest ms/query per recall@10 target:**
| Target | MaxScore | HNSW | MaxScore seeds + graph | Seismic | **Seismic seeds + graph** |
|---|---|---|---|---|---|
| ≥ 0.90 | 8.82 | 1.57 | 1.86 | **0.347** | 0.489 |
| ≥ 0.95 | 10.99 | 9.19 | 2.00 | 0.591 | **0.489** |
| ≥ 0.98 | 13.88 | — (0.956) | 3.56 | — (0.974) | **0.851** |
| ≥ 0.99 | — (0.982, 8-bit) | — | 3.90 (t10 s200) | — | **1.112** (0.992) |

- Hardest collection for graph search: HNSW stops at 95.6% (ef 2560, 16K docs scored, 9.2 ms)
- Top-word seeds are weaker (RQ4 hypothesis): MaxScore seeds need the top 10 words to pass 98%
- Seeds-only rerank 0.878 → with graph 0.946; random seeds 0.878 vs HNSW 0.890
- No method differs significantly from exact on nDCG@10 (50 queries; all p > 0.05)

## ✅ RQ4 answer + final summary (2026-12-11)
`python python/summary.py` → `results/summary_targets.csv`; `python python/significance.py ...` → `results/significance.csv`;
`python python/report_plots.py` → `results/plots/report_{pareto,targets}.png`.

- **Same ranking of methods on all three collections.** Seismic seeds + graph is the only method reaching 99% everywhere (0.31 / 0.57 / 1.11 ms)
- The hybrid's edge over Seismic alone **grows** on BEIR (Seismic's static pruning struggles more), opposite to the hypothesis that it would shrink
- Seeds matter (random = plain HNSW everywhere); the graph step adds 7–9 recall points over seeds-only for ~0.15 ms
- Report (simple-language, with charts): https://claude.ai/artifact/YQnXQGPhsTViqVnJS2AvqS
