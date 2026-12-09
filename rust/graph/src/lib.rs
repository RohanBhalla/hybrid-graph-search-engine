//! Graph search over SPLADE vectors with hnsw_rs.
//!
//! hnsw_rs needs distances >= 0, so we use `C - dot` with `C` above the
//! largest possible score. Ranking is unchanged.
//!
//! TODO
//! - local copy of hnsw_rs with `search_from_seeds(query, seeds, ef)` on layer 0
//! - LADR-style variant: flat k-NN graph + neighbour expansion

use hgs_core::{dot_merge, Csr, Entry};
use hnsw_rs::anndists::dist::distances::Distance;
use hnsw_rs::prelude::{AnnT, Hnsw, HnswIo};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub type Graph = Hnsw<'static, Entry, SparseDot>;

/// HNSW settings. `m` = neighbours per node on upper layers (layer 0 keeps 2*m).
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub m: usize,
    pub ef_construction: usize,
}

/// Build the graph with all CPU threads (rayon). Node id = row number in `docs`.
pub fn build(docs: &Csr, p: Params, dist: SparseDot) -> Graph {
    let n = docs.nrow();
    let g: Graph = Hnsw::new(p.m, n, 16, p.ef_construction, dist);
    let rows: Vec<(&[Entry], usize)> = (0..n).map(|i| (docs.row(i), i)).collect();
    g.parallel_insert_slice(&rows);
    g
}

/// Save as `<dir>/<name>.hnsw.graph` + `<dir>/<name>.hnsw.data`, plus `<name>.c` holding C.
pub fn save(g: &Graph, dir: &Path, name: &str) -> anyhow::Result<()> {
    std::fs::create_dir_all(dir)?;
    for ext in ["hnsw.graph", "hnsw.data"] {
        let _ = std::fs::remove_file(dir.join(format!("{name}.{ext}")));
    }
    let written = g.file_dump(dir, name)?;
    anyhow::ensure!(written == name, "hnsw_rs wrote {written} instead of {name}");
    std::fs::write(dir.join(format!("{name}.c")), g.get_distance().c.to_string())?;
    Ok(())
}

/// Reload a saved graph with the same distance (same C) it was built with.
pub fn load(dir: &Path, name: &str) -> anyhow::Result<Graph> {
    let c: f32 = std::fs::read_to_string(dir.join(format!("{name}.c")))?.trim().parse()?;
    // hnsw_rs ties the graph's lifetime to its loader; the loader is tiny, so keep it for the run
    let io: &'static HnswIo = Box::leak(Box::new(HnswIo::new(dir, name)));
    let mut g: Graph = io.load_hnsw_with_dist(SparseDot::with_c(c))?;
    g.set_searching_mode(true);
    Ok(g)
}

/// Top-k by HNSW search with candidate list size `ef`. Returns (row, score), best first.
/// Also returns the number of score computations used.
pub fn search(g: &Graph, q: &[Entry], k: usize, ef: usize) -> (Vec<(u32, f32)>, u64) {
    let d = g.get_distance();
    d.take_calls();
    let res = g.search(q, k, ef.max(k));
    let calls = d.take_calls();
    let mut hits: Vec<(u32, f32)> = res.iter().map(|n| (n.d_id as u32, d.c - n.distance)).collect();
    hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    (hits, calls)
}

/// Sparse inner-product distance that also counts how often it is called.
pub struct SparseDot {
    pub c: f32,
    pub calls: AtomicU64,
}

impl SparseDot {
    /// `C` from the data: every dot product (doc-doc during build, query-doc during search)
    /// is at most max_norm(a) * max_norm(b) by Cauchy-Schwarz. 1% margin for float rounding.
    pub fn for_data(docs: &Csr, queries: &[&Csr]) -> Self {
        let d = docs.max_norm();
        let q = queries.iter().map(|m| m.max_norm()).fold(0.0, f32::max);
        Self::with_c(d * d.max(q) * 1.01 + 1.0)
    }

    pub fn with_c(c: f32) -> Self {
        SparseDot { c, calls: AtomicU64::new(0) }
    }

    /// Return and reset the call counter.
    pub fn take_calls(&self) -> u64 {
        self.calls.swap(0, Ordering::Relaxed)
    }
}

impl Distance<Entry> for SparseDot {
    fn eval(&self, a: &[Entry], b: &[Entry]) -> f32 {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let dist = self.c - dot_merge(a, b);
        debug_assert!(dist >= 0.0, "C = {} is below a real score; raise C", self.c);
        dist.max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn csr(rows: &[&[(u32, f32)]]) -> Csr {
        let mut indptr = vec![0];
        let mut entries = vec![];
        for r in rows {
            entries.extend(r.iter().map(|&(term, weight)| Entry { term, weight }));
            indptr.push(entries.len());
        }
        Csr { ncol: 10, indptr, entries }
    }

    #[test]
    fn c_bounds_every_score() {
        let docs = csr(&[&[(1, 3.0), (2, 4.0)], &[(1, 1.0)], &[(2, 2.0), (5, 2.0)]]);
        let qs = csr(&[&[(1, 2.0), (2, 9.0)]]);
        let d = SparseDot::for_data(&docs, &[&qs]);
        for i in 0..docs.nrow() {
            for j in 0..docs.nrow() {
                assert!(d.eval(docs.row(i), docs.row(j)) > 0.0);
            }
            assert!(d.eval(qs.row(0), docs.row(i)) > 0.0);
        }
        assert_eq!(d.take_calls(), 12);
        assert_eq!(d.take_calls(), 0);
    }

    /// Small random corpus: HNSW should find almost all of the exact top 10, and survive save/load.
    #[test]
    fn hnsw_finds_exact_neighbours_and_reloads() {
        let mut x = 7u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut rows: Vec<Vec<(u32, f32)>> = vec![];
        for _ in 0..3000 {
            let mut r: Vec<(u32, f32)> = (0..20).map(|_| ((rnd() % 400) as u32, 0.1 + (rnd() % 100) as f32 / 50.0)).collect();
            r.sort_by_key(|e| e.0);
            r.dedup_by_key(|e| e.0);
            rows.push(r);
        }
        let refs: Vec<&[(u32, f32)]> = rows.iter().map(|r| r.as_slice()).collect();
        let docs = csr(&refs);
        let docs = Csr { ncol: 400, ..docs };
        let qs = csr(&refs[..20]);
        let g = build(&docs, Params { m: 16, ef_construction: 100 }, SparseDot::for_data(&docs, &[&qs]));
        let recall = |g: &Graph| {
            let mut found = 0;
            for qi in 0..qs.nrow() {
                let q = qs.row(qi);
                let mut exact: Vec<(u32, f32)> = (0..docs.nrow()).map(|d| (d as u32, dot_merge(q, docs.row(d)))).collect();
                exact.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top: Vec<u32> = exact[..10].iter().map(|e| e.0).collect();
                let (hits, calls) = search(g, q, 10, 100);
                assert!(calls > 0);
                found += hits.iter().filter(|h| top.contains(&h.0)).count();
            }
            found as f32 / (10 * qs.nrow()) as f32
        };
        let r1 = recall(&g);
        assert!(r1 > 0.9, "recall {r1}");
        let dir = std::env::temp_dir().join("hgs_hnsw_test");
        save(&g, &dir, "t").unwrap();
        let g2 = load(&dir, "t").unwrap();
        assert_eq!(recall(&g2), r1);
    }

    #[test]
    fn smaller_distance_means_higher_score() {
        let d = SparseDot::with_c(100.0);
        let q = [Entry { term: 1, weight: 1.0 }];
        let hi = [Entry { term: 1, weight: 5.0 }];
        let lo = [Entry { term: 1, weight: 2.0 }];
        assert!(d.eval(&q, &hi) < d.eval(&q, &lo));
    }
}
