//! Exact SPLADE top-k by brute force (ground truth).
//!
//! exact --docs docs.csr --doc-ids doc_ids.txt --queries q.csr --query-ids qids.txt --k 1000 --out runs/exact.trec

use hgs_cli::{args, need};
use hgs_core::{read_ids, write_trec, Csr, DenseQuery};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::BufWriter;

#[derive(PartialEq, PartialOrd)]
struct Score(f32);
impl Eq for Score {}
impl Ord for Score {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0)
    }
}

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
        let mut heap: BinaryHeap<Reverse<(Score, usize)>> = BinaryHeap::with_capacity(k + 1);
        for d in 0..docs.nrow() {
            let s = dq.dot(docs.row(d));
            if heap.len() < k {
                heap.push(Reverse((Score(s), d)));
            } else if s > heap.peek().unwrap().0 .0 .0 {
                heap.pop();
                heap.push(Reverse((Score(s), d)));
            }
        }
        let mut hits: Vec<(String, f32)> =
            heap.into_iter().map(|Reverse((Score(s), d))| (doc_ids[d].clone(), s)).collect();
        hits.sort_by(|x, y| y.1.total_cmp(&x.1));
        write_trec(&mut out, &qids[qi], &hits, "exact")?;
    }
    Ok(())
}
