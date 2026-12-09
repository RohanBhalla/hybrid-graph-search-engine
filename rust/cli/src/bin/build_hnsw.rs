//! Build an HNSW graph over SPLADE doc vectors (hnsw_rs, all CPU threads) and save it.
//!
//! build_hnsw --docs data/docs_1m.csr --m 16 --efc 100 \
//!            --queries data/queries_dl19.csr,data/queries_dl20.csr,data/queries_dev.csr \
//!            --dir index --name hnsw_m16_efc100
//!
//! --queries is only used to set C above every query score (see SparseDot::for_data).

use hgs_cli::{args, need};
use hgs_core::Csr;
use hgs_graph::{build, save, Params, SparseDot};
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
    let dist = SparseDot::for_data(&docs, &queries.iter().collect::<Vec<_>>());
    let c = dist.c;
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    eprintln!("building {p:?} on {} docs, C = {c:.1}, {threads} threads", docs.nrow());

    let t = Instant::now();
    let g = build(&docs, p, dist);
    let secs = t.elapsed().as_secs_f64();
    let calls = g.get_distance().take_calls();

    let dir = Path::new(need(&a, "dir"));
    let name = need(&a, "name");
    save(&g, dir, name)?;
    let size = |ext: &str| std::fs::metadata(dir.join(format!("{name}.{ext}"))).map(|m| m.len()).unwrap_or(0) as f64 / 1e6;
    println!(
        "{name}: build {secs:.0}s ({threads} threads), {:.0} score computations/doc, graph file {:.0} MB, data file {:.0} MB",
        calls as f64 / docs.nrow() as f64,
        size("hnsw.graph"),
        size("hnsw.data")
    );
    Ok(())
}
