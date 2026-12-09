//! Build the in-memory inverted index from SPLADE doc vectors and save it.
//!
//! build_index --docs data/docs_1m.csr --out index/invidx.bin

use hgs_cli::{args, need};
use hgs_core::Csr;
use hgs_invidx::InvIndex;
use std::time::Instant;

fn main() -> std::io::Result<()> {
    let a = args();
    let t0 = Instant::now();
    let docs = Csr::load(need(&a, "docs"))?;
    let t_load = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let idx = InvIndex::build(&docs);
    let t_build = t1.elapsed().as_secs_f64();
    drop(docs);

    let out = need(&a, "out");
    if let Some(dir) = std::path::Path::new(out).parent() {
        std::fs::create_dir_all(dir)?;
    }
    idx.save(out)?;

    let live = idx.terms.iter().filter(|t| t.df > 0).count();
    let longest = idx.terms.iter().map(|t| t.df).max().unwrap_or(0);
    println!("docs {}, terms with postings {}, postings {}", idx.n_docs, live, idx.n_postings());
    println!("longest list {} postings ({:.0}% of docs)", longest, 100.0 * longest as f64 / idx.n_docs as f64);
    println!(
        "size {:.0} MB  (doc ids {:.0} MB = {:.2} B/posting, weights {:.0} MB, block info {:.0} MB)",
        idx.size_bytes() as f64 / 1e6,
        idx.docs.len() as f64 / 1e6,
        idx.docs.len() as f64 / idx.n_postings() as f64,
        idx.weights.len() as f64 / 1e6,
        idx.blocks.len() as f64 * 9.0 / 1e6
    );
    println!("weight scale {:.5} (u8 255 = {:.3})", idx.scale, idx.scale * 255.0);
    println!("load {t_load:.1}s, build {t_build:.1}s");
    Ok(())
}
