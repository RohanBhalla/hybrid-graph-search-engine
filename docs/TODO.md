# Remaining work (RQ4 + wrap-up)

Rule for every step: one heavy job at a time (timing runs never share the machine), watch memory
(`vm_stat`, swap) while the encoder runs, keep >= 5 GB disk free.

- [x] 1. FiQA: exact ground truth (k=1000)
- [x] 2. FiQA: inverted index + HNSW graph (M=16, efc=100)
- [x] 3. FiQA: Seismic export + build (n_postings 50 and 150)
- [x] 4. FiQA: sweep (3 repeats), evaluate, plot
- [x] 5. TREC-COVID: encode on GPU (memory-watched)
- [x] 6. TREC-COVID: steps 1-4 again
- [x] 7. RQ4 summary table (MS MARCO vs FiQA vs TREC-COVID)
- [x] 8. Significance tests (paired t-test, per-query nDCG@10 / MRR@10 vs exact)
- [x] 9. Final plots for the report
- [x] 10. Report (Claude doc) + PLAN.md / Obsidian / artifact updates
- [x] 11. Cleanup temp files, commit, push
