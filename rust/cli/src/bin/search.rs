//! Run one search method over a query set. Writes a TREC run + one stats JSON line per query.
//!
//! Common: --queries q.csr --query-ids qids.txt --doc-ids doc_ids_1m.txt --k 10 --out run.trec --stats run.jsonl
//! Inverted index needs --index index/invidx.bin. Graph methods need --docs data/docs_1m.csr
//! --graph-dir index --graph hnsw_m16_efc100.
//!
//! Methods
//!   daat | maxscore | bmw     inverted index (exhaustive / MaxScore / Block-Max WAND)
//!   hnsw --ef N               plain HNSW
//!   hybrid --seed-terms t --seeds s --ef N
//!                             MaxScore on the query's top t words -> top s docs = seeds, then the
//!                             HNSW layer-0 search starts from them (full query scores)
//!   rerank --seed-terms t --seeds s
//!                             two-step baseline (Mackenzie et al.): re-score the seeds, no graph
//!   ladr-pro / ladr-ada --seed-terms t --seeds s [--depth c]
//!                             LADR-style (Kulkarni et al.): score seeds + their layer-0 neighbours,
//!                             once (pro) or until the top c is all expanded (ada, default c = k)
//!
//! --seed-mode words|random   (hybrid, ladr) random = s random docs as seeds (ablation T6)
//! --seed-file f.tsv          (hybrid, ladr, rerank) seeds from another system, e.g. Seismic (D13):
//!                            lines "qid \t microseconds \t row,row,...". The file's time is added
//!                            to each query's measured time, so totals include the seed step.
//! --scorer merge|dense|compact  query-doc scoring for hnsw/hybrid/ladr/rerank (RQ3, default merge)
//! --visited hash|stamp       visited/scored sets for hnsw/hybrid/ladr (RQ3, default hash)
//! --query-terms N            keep only the N highest-weight query words (default: all)
//! Timing covers the search call only (indexes and queries are loaded first, plus one warm-up pass).

use hgs_cli::{args, need};
use hgs_core::{read_ids, top_terms, write_trec, Csr, Entry, QueryStats, TopK};
use hgs_graph::{set_fast_visited, Adjacency, LadrMode, ScoreMode, Scorer, SeedTable};
use hgs_invidx::InvIndex;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let a = args();
    let method = need(&a, "method").to_string();
    let num = |key: &str, default: usize| a.get(key).and_then(|s| s.parse().ok()).unwrap_or(default);
    let k = num("k", 1000);
    let queries = Csr::load(need(&a, "queries"))?;
    let qids = read_ids(need(&a, "query-ids"))?;
    let doc_ids = read_ids(need(&a, "doc-ids"))?;
    let qs: Vec<Vec<Entry>> = (0..queries.nrow()).map(|q| top_terms(queries.row(q), num("query-terms", usize::MAX))).collect();

    let m = method.as_str();
    let seeded = matches!(m, "hybrid" | "rerank" | "ladr-pro" | "ladr-ada");
    let uses_index = matches!(m, "daat" | "maxscore" | "bmw") || seeded;
    let uses_docs = matches!(m, "hnsw") || seeded;
    let uses_graph = matches!(m, "hnsw" | "hybrid" | "ladr-pro" | "ladr-ada");

    let t_load = Instant::now();
    let idx = if uses_index { Some(InvIndex::load(need(&a, "index"))?) } else { None };
    let docs = if uses_docs { Some(Arc::new(Csr::load(need(&a, "docs"))?)) } else { None };
    let graph = if uses_graph {
        Some(hgs_graph::load(Path::new(need(&a, "graph-dir")), need(&a, "graph"), docs.clone().unwrap())?)
    } else {
        None
    };
    let table = graph.as_ref().filter(|_| uses_graph && seeded).map(SeedTable::new);
    let adj = if m.starts_with("ladr") { table.as_ref().map(Adjacency::new) } else { None };
    if let Some(adj) = &adj {
        eprintln!("[search] layer-0 adjacency: {:.1} neighbours/doc", adj.avg_degree());
    }
    // one scorer for every graph-side method (the graph's own, or a fresh one for rerank)
    let scorer: Option<Arc<Scorer>> = match (&graph, &docs) {
        (Some(g), _) => Some(g.get_distance().scorer.clone()),
        (None, Some(d)) => Some(Arc::new(Scorer::new(d.clone()))),
        _ => None,
    };
    let mode = ScoreMode::parse(a.get("scorer").map(|s| s.as_str()).unwrap_or("merge"))?;
    if let Some(sc) = &scorer {
        let extra = sc.set_mode(mode);
        if extra > 0 {
            eprintln!("[search] compact docs: {:.0} MB", extra as f64 / 1e6);
        }
    }
    let stamps = match a.get("visited").map(|s| s.as_str()).unwrap_or("hash") {
        "hash" => false,
        "stamp" => true,
        o => anyhow::bail!("unknown --visited {o} (hash|stamp)"),
    };
    set_fast_visited(stamps);
    eprintln!("[search] loaded in {:.1}s (scorer {mode:?}, visited {})", t_load.elapsed().as_secs_f64(), if stamps { "stamp" } else { "hash" });

    let ef = num("ef", 64);
    let n_seeds = num("seeds", 10);
    let depth = num("depth", k);
    let random_seeds = a.get("seed-mode").map(|s| s.as_str()) == Some("random");
    let seed_qs: Vec<Vec<Entry>> = qs.iter().map(|q| top_terms(q, num("seed-terms", 5))).collect();
    let n_docs = docs.as_ref().map(|d| d.nrow()).unwrap_or(0) as u64;
    // external seeds: query index -> (seed time in µs, seed rows)
    let seed_file: Option<Vec<(u64, Vec<u32>)>> = match a.get("seed-file") {
        None => None,
        Some(path) => {
            let mut by_qid = std::collections::HashMap::new();
            for line in std::fs::read_to_string(path)?.lines() {
                let mut f = line.split('\t');
                let (qid, us, rows) = (f.next().unwrap_or(""), f.next().unwrap_or("0"), f.next().unwrap_or(""));
                let rows: Vec<u32> = rows.split(',').filter(|x| !x.is_empty()).map(|x| x.parse()).collect::<Result<_, _>>()?;
                by_qid.insert(qid.to_string(), (us.parse::<f64>()? as u64, rows));
            }
            Some(qids.iter().map(|q| by_qid.remove(q).ok_or_else(|| anyhow::anyhow!("query {q} missing from seed file"))).collect::<anyhow::Result<_>>()?)
        }
    };

    // seed step shared by hybrid / rerank / ladr: returns seed doc rows
    let seed_step = |q: usize, st: &mut QueryStats| -> Vec<u32> {
        if let Some(sf) = &seed_file {
            st.seed_micros = sf[q].0;
            return sf[q].1.clone();
        }
        let t = Instant::now();
        let seeds = if random_seeds {
            // fixed per query, so every run sees the same seeds
            let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (q as u64 + 1);
            (0..n_seeds)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % n_docs) as u32
                })
                .collect()
        } else {
            let mut seed_st = QueryStats::default();
            let s: Vec<u32> = idx.as_ref().unwrap().search_maxscore(&seed_qs[q], n_seeds, &mut seed_st).iter().map(|h| h.0).collect();
            st.seed_docs = seed_st.docs_scored;
            st.postings_read += seed_st.postings_read;
            st.docs_scored += seed_st.docs_scored;
            s
        };
        st.seed_micros = t.elapsed().as_micros() as u64;
        seeds
    };

    let run = |q: usize, st: &mut QueryStats| -> Vec<(u32, f32)> {
        match m {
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
                let seeds = seed_step(q, st);
                let sc = scorer.as_ref().unwrap();
                sc.prepare(&qs[q]);
                let mut top = TopK::new(k);
                for &d in &seeds {
                    top.push(d, sc.score(d));
                }
                st.docs_scored += seeds.len() as u64;
                top.into_sorted()
            }
            "hybrid" => {
                let seeds = seed_step(q, st);
                let r = hgs_graph::search_from_seeds(graph.as_ref().unwrap(), table.as_ref().unwrap(), &qs[q], &seeds, k, ef);
                st.docs_scored += r.calls;
                st.hops += r.hops;
                r.hits
            }
            "ladr-pro" | "ladr-ada" => {
                let seeds = seed_step(q, st);
                let mode = if m == "ladr-pro" { LadrMode::Proactive } else { LadrMode::Adaptive { c: depth } };
                let (hits, scored, expanded) = hgs_graph::ladr(adj.as_ref().unwrap(), scorer.as_ref().unwrap(), &qs[q], &seeds, k, mode, stamps);
                st.docs_scored += scored;
                st.hops += expanded;
                hits
            }
            other => {
                eprintln!("unknown method {other}");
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
        if seed_file.is_some() {
            st.micros += st.seed_micros; // seed step ran in another process; add its measured time
        }
        total_us += st.micros;
        let hits: Vec<(String, f32)> = hits.into_iter().map(|(d, s)| (doc_ids[d as usize].clone(), s)).collect();
        write_trec(&mut out, &qids[q], &hits, &method)?;
        writeln!(stats_out, "{}", st.to_json(&qids[q]))?;
    }
    eprintln!("{method}: {} queries, mean {:.2} ms/query", queries.nrow(), total_us as f64 / 1000.0 / queries.nrow() as f64);
    Ok(())
}
