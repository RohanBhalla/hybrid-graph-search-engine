// This program builds the inverted index from the SPLADE document vectors and saves it to disk
// Give it the document file and the path to write the index to

use hgs_cli::{args, need};
use hgs_core::Csr;
use hgs_invidx::InvIndex;
use std::time::Instant;

fn main() -> std::io::Result<()> {
    let a = args();
    // Load the documents and time how long it takes
    let t0 = Instant::now();
    let docs = Csr::load(need(&a, "docs"))?;
    let t_load = t0.elapsed().as_secs_f64();

    // Build the index and free the documents since we do not need them anymore
    let t1 = Instant::now();
    let idx = InvIndex::build(&docs);
    let t_build = t1.elapsed().as_secs_f64();
    drop(docs);

    // Make the folder if it is not there yet and save the index
    let out = need(&a, "out");
    if let Some(dir) = std::path::Path::new(out).parent() {
        std::fs::create_dir_all(dir)?;
    }
    idx.save(out)?;

    // Print some facts about the index like its size and its longest word list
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
