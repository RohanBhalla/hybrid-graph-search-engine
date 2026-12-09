//! Run one search method over a query set. Writes a TREC run + one stats JSON line per query.
//!
//! Inverted index (--index index/invidx.bin):
//!   search --method maxscore --index index/invidx.bin ...
//! HNSW (--docs data/docs_1m.csr --graph-dir index --graph hnsw_m16_efc100 --ef 64):
//!   search --method hnsw --docs data/docs_1m.csr --graph-dir index --graph hnsw_m16_efc100 --ef 64 ...
//! Common: --queries q.csr --query-ids qids.txt --doc-ids doc_ids_1m.txt --k 10 --out run.trec --stats run.jsonl
//!
//! Methods: daat (exhaustive), maxscore, bmw, hnsw. Coming: hybrid, ladr.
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
    let uses_index = matches!(method.as_str(), "daat" | "maxscore" | "bmw");
    let idx = if uses_index { Some(InvIndex::load(need(&a, "index"))?) } else { None };
    let graph = if method == "hnsw" {
        let docs = Csr::load(need(&a, "docs"))?;
        Some(hgs_graph::load(Path::new(need(&a, "graph-dir")), need(&a, "graph"), &docs)?)
    } else {
        None
    };
    eprintln!("[search] index loaded in {:.1}s", t_load.elapsed().as_secs_f64());
    let ef: usize = a.get("ef").and_then(|s| s.parse().ok()).unwrap_or(64);

    let run = |q: usize, st: &mut QueryStats| -> Vec<(u32, f32)> {
        match method.as_str() {
            "daat" => idx.as_ref().unwrap().search_exhaustive(&qs[q], k, st),
            "maxscore" => idx.as_ref().unwrap().search_maxscore(&qs[q], k, st),
            "bmw" => idx.as_ref().unwrap().search_bmw(&qs[q], k, st),
            "hnsw" => {
                let (hits, calls) = hgs_graph::search(graph.as_ref().unwrap(), &qs[q], k, ef);
                st.docs_scored += calls;
                hits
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
