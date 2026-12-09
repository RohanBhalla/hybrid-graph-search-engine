//! Run one search method over a query set. Writes a TREC run + one stats JSON line per query.
//!
//! Inverted index (--index index/invidx.bin):
//!   search --method maxscore --index index/invidx.bin ...
//! HNSW (--docs data/docs_1m.csr --graph-dir index --graph hnsw_m16_efc100 --ef 64):
//!   search --method hnsw --docs data/docs_1m.csr --graph-dir index --graph hnsw_m16_efc100 --ef 64 ...
//! Common: --queries q.csr --query-ids qids.txt --doc-ids doc_ids_1m.txt --k 10 --out run.trec --stats run.jsonl
//!
//! Hybrid (needs both --index and the graph args):
//!   search --method hybrid --seed-terms 5 --seeds 10 --ef 40 ...
//!   = MaxScore on the query's top `seed-terms` words for the top `seeds` docs, then the HNSW
//!     layer-0 search starts from those docs (full query scores) instead of HNSW's entry point.
//!
//! Two-step rerank baseline (no graph; Mackenzie et al.): same seed step, then re-score the
//! seeds with the full query and keep the top k:
//!   search --method rerank --docs data/docs_1m.csr --seed-terms 3 --seeds 100 ...
//!
//! Methods: daat (exhaustive), maxscore, bmw, hnsw, hybrid, rerank. Coming: ladr.
//! --query-terms N keeps only the N highest-weight query words (default: all).
//! Timing covers the search call only (index and queries are loaded first, plus one warm-up pass).

use hgs_cli::{args, need};
use hgs_core::{read_ids, top_terms, write_trec, Csr, Entry, QueryStats};
use hgs_invidx::InvIndex;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let a = args();
    let method = need(&a, "method").to_string();
    let k: usize = a.get("k").and_then(|s| s.parse().ok()).unwrap_or(1000);
    let queries = Csr::load(need(&a, "queries"))?;
    let qids = read_ids(need(&a, "query-ids"))?;
    let doc_ids = read_ids(need(&a, "doc-ids"))?;
    let qt: usize = a.get("query-terms").and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let qs: Vec<Vec<Entry>> = (0..queries.nrow()).map(|q| top_terms(queries.row(q), qt)).collect();

    let t_load = Instant::now();
    let uses_index = matches!(method.as_str(), "daat" | "maxscore" | "bmw" | "hybrid" | "rerank");
    let uses_graph = matches!(method.as_str(), "hnsw" | "hybrid");
    let idx = if uses_index { Some(InvIndex::load(need(&a, "index"))?) } else { None };
    let graph = if uses_graph {
        let docs = Csr::load(need(&a, "docs"))?;
        Some(hgs_graph::load(Path::new(need(&a, "graph-dir")), need(&a, "graph"), &docs)?)
    } else {
        None
    };
    eprintln!("[search] index loaded in {:.1}s", t_load.elapsed().as_secs_f64());
    let fwd = if method == "rerank" { Some(Csr::load(need(&a, "docs"))?) } else { None };
    let ef: usize = a.get("ef").and_then(|s| s.parse().ok()).unwrap_or(64);
    let seed_terms: usize = a.get("seed-terms").and_then(|s| s.parse().ok()).unwrap_or(5);
    let n_seeds: usize = a.get("seeds").and_then(|s| s.parse().ok()).unwrap_or(10);
    let table = graph.as_ref().filter(|_| method == "hybrid").map(hgs_graph::SeedTable::new);
    let seed_qs: Vec<Vec<Entry>> = qs.iter().map(|q| top_terms(q, seed_terms)).collect();

    let run = |q: usize, st: &mut QueryStats| -> Vec<(u32, f32)> {
        match method.as_str() {
            "daat" => idx.as_ref().unwrap().search_exhaustive(&qs[q], k, st),
            "maxscore" => idx.as_ref().unwrap().search_maxscore(&qs[q], k, st),
            "bmw" => idx.as_ref().unwrap().search_bmw(&qs[q], k, st),
            "hnsw" => {
                let r = hgs_graph::search(graph.as_ref().unwrap(), &qs[q], k, ef);
                st.docs_scored += r.calls;
                st.hops += r.hops;
                r.hits
            }
            "rerank" => {
                let t = Instant::now();
                let mut seed_st = QueryStats::default();
                let seeds = idx.as_ref().unwrap().search_maxscore(&seed_qs[q], n_seeds, &mut seed_st);
                st.seed_micros = t.elapsed().as_micros() as u64;
                st.seed_docs = seed_st.docs_scored;
                st.postings_read += seed_st.postings_read;
                let docs = fwd.as_ref().unwrap();
                let mut top = hgs_core::TopK::new(k);
                for (d, _) in &seeds {
                    top.push(*d, hgs_core::dot_merge(&qs[q], docs.row(*d as usize)));
                }
                st.docs_scored += seed_st.docs_scored + seeds.len() as u64;
                top.into_sorted()
            }
            "hybrid" => {
                let t = Instant::now();
                let mut seed_st = QueryStats::default();
                let seeds: Vec<u32> = idx.as_ref().unwrap().search_maxscore(&seed_qs[q], n_seeds, &mut seed_st).iter().map(|h| h.0).collect();
                st.seed_micros = t.elapsed().as_micros() as u64;
                st.seed_docs = seed_st.docs_scored;
                st.postings_read += seed_st.postings_read;
                let r = hgs_graph::search_from_seeds(graph.as_ref().unwrap(), table.as_ref().unwrap(), &qs[q], &seeds, k, ef);
                st.docs_scored += seed_st.docs_scored + r.calls;
                st.hops += r.hops;
                r.hits
            }
            m => {
                eprintln!("unknown method {m}");
                std::process::exit(2)
            }
        }
    };

    // warm-up pass so every method starts with its index in cache
    for q in 0..queries.nrow() {
        run(q, &mut QueryStats::default());
    }

    eprintln!("[search] warm-up done");
    let mut out = BufWriter::new(File::create(need(&a, "out"))?);
    let mut stats_out = BufWriter::new(File::create(need(&a, "stats"))?);
    let mut total_us = 0u64;
    for q in 0..queries.nrow() {
        let mut st = QueryStats::default();
        let t = Instant::now();
        let hits = run(q, &mut st);
        st.micros = t.elapsed().as_micros() as u64;
        total_us += st.micros;
        let hits: Vec<(String, f32)> = hits.into_iter().map(|(d, s)| (doc_ids[d as usize].clone(), s)).collect();
        write_trec(&mut out, &qids[q], &hits, &method)?;
        writeln!(stats_out, "{}", st.to_json(&qids[q]))?;
    }
    eprintln!("{method}: {} queries, mean {:.2} ms/query", queries.nrow(), total_us as f64 / 1000.0 / queries.nrow() as f64);
    Ok(())
}
