//! Exact SPLADE top-k by brute force (ground truth).
//!
//! exact --docs docs.csr --doc-ids doc_ids.txt --queries q.csr --query-ids qids.txt --k 1000 --out runs/exact.trec

use hgs_cli::{args, need};
use hgs_core::{read_ids, write_trec, Csr, DenseQuery, TopK};
use std::fs::File;
use std::io::BufWriter;

fn main() -> std::io::Result<()> {
    let a = args();
    let docs = Csr::load(need(&a, "docs"))?;
    let doc_ids = read_ids(need(&a, "doc-ids"))?;
    let queries = Csr::load(need(&a, "queries"))?;
    let qids = read_ids(need(&a, "query-ids"))?;
    let k: usize = a.get("k").and_then(|s| s.parse().ok()).unwrap_or(1000);
    let mut out = BufWriter::new(File::create(need(&a, "out"))?);

    let mut dq = DenseQuery::new(docs.ncol.max(queries.ncol));
    for qi in 0..queries.nrow() {
        dq.load(queries.row(qi));
        let mut top = TopK::new(k);
        for d in 0..docs.nrow() {
            top.push(d as u32, dq.dot(docs.row(d)));
        }
        let hits: Vec<(String, f32)> = top.into_sorted().into_iter().map(|(d, s)| (doc_ids[d as usize].clone(), s)).collect();
        write_trec(&mut out, &qids[qi], &hits, "exact")?;
    }
    Ok(())
}
