// This program builds an HNSW graph over the SPLADE document vectors and saves it to disk
// It uses the hnsw_rs library and all the CPU threads
// Give it the documents, the distance type, m, the build width, the query files, a folder and a name
//
// The distance is dot by default
// The other choice is l2, which turns the dot product search into a distance search
// That trick does not work well for SPLADE and rust/graph explains why
// The queries are only used in dot mode to pick a constant that is bigger than every query score

use hgs_cli::{args, need};
use hgs_core::Csr;
use hgs_graph::{build, save, Params, SparseDist};
use std::sync::Arc;
use std::path::Path;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let a = args();
    let docs = Csr::load(need(&a, "docs"))?;
    let queries: Vec<Csr> = need(&a, "queries").split(',').map(Csr::load).collect::<Result<_, _>>()?;
    let p = Params {
        m: need(&a, "m").parse()?,
        ef_construction: need(&a, "efc").parse()?,
    };
    // Count the CPU threads so we can report how many the build used
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let mode = a.get("dist").map(|s| s.as_str()).unwrap_or("dot");
    let n = docs.nrow();
    // Set up the distance function the graph uses
    let dist = match mode {
        "dot" => SparseDist::dot(Arc::new(docs), &queries.iter().collect::<Vec<_>>()),
        "l2" => SparseDist::l2(&docs),
        m => anyhow::bail!("unknown --dist {m}"),
    };
    eprintln!("building {p:?} on {n} docs, distance {:?}, {threads} threads", dist.kind);

    // Build the graph and count how many scores it had to compute
    let t = Instant::now();
    let g = build(p, dist);
    let secs = t.elapsed().as_secs_f64();
    let calls = g.get_distance().take_calls();

    // Save the graph and print how long it took and how big the files are
    let dir = Path::new(need(&a, "dir"));
    let name = need(&a, "name");
    save(&g, dir, name)?;
    let size = |ext: &str| std::fs::metadata(dir.join(format!("{name}.{ext}"))).map(|m| m.len()).unwrap_or(0) as f64 / 1e6;
    println!(
        "{name}: build {secs:.0}s ({threads} threads), {:.0} score computations/doc, graph file {:.0} MB, data file {:.0} MB",
        calls as f64 / n as f64,
        size("hnsw.graph"),
        size("hnsw.data")
    );
    Ok(())
}
