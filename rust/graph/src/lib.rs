//! Graph search over SPLADE vectors with hnsw_rs. Two distances:
//!
//! - `Dot`: `C - q.x`, with `C` above every score (hnsw_rs needs distances >= 0).
//!   Not a true distance (a doc is not closest to itself); recall plateaus at ~0.76 on dev.
//! - `L2` (MIPS->L2, Bachrach et al. 2014): every doc gets one extra term with weight
//!   sqrt(M^2 - |x|^2), so all docs have length M. Queries get no extra term, so q.x is unchanged and
//!   |q - x'|^2 = |q|^2 + M^2 - 2 q.x: nearest in L2 = highest SPLADE score, on a real metric.
//!   Each vector also carries its squared length as a last "norm" entry (term `NORM_TERM`) so the
//!   distance needs one merge, not three passes.
//!   Result: does NOT work for SPLADE. Doc lengths vary a lot (median 7.5, max 14.2), so the extra
//!   term holds ~72% of a typical doc's squared length and doc-doc distances mostly compare lengths.
//!
//! TODO
//! - local copy of hnsw_rs with `search_from_seeds(query, seeds, ef)` on layer 0
//! - LADR-style variant: flat k-NN graph + neighbour expansion

use hgs_core::{dot_merge, Csr, Entry};
use hnsw_rs::anndists::dist::distances::Distance;
use hnsw_rs::prelude::{AnnT, Hnsw, HnswIo};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub type Graph = Hnsw<'static, Entry, SparseDist>;

/// Term id of the hidden last entry that stores a vector's squared length (L2 mode).
pub const NORM_TERM: u32 = u32::MAX;

/// HNSW settings. `m` = neighbours per node on upper layers (layer 0 keeps 2*m).
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub m: usize,
    pub ef_construction: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// `C - dot`
    Dot { c: f32 },
    /// squared L2 on augmented vectors; `m2` = M^2 (every augmented doc's squared length)
    L2 { m2: f32 },
}

impl Kind {
    fn to_line(self) -> String {
        match self {
            Kind::Dot { c } => format!("dot {c}"),
            Kind::L2 { m2 } => format!("l2 {m2}"),
        }
    }

    fn from_line(s: &str) -> anyhow::Result<Self> {
        let mut it = s.split_whitespace();
        let (kind, v) = (it.next().unwrap_or(""), it.next().unwrap_or(""));
        Ok(match kind {
            "dot" => Kind::Dot { c: v.parse()? },
            "l2" => Kind::L2 { m2: v.parse()? },
            // graphs saved before L2 existed hold just the number C
            other => Kind::Dot { c: other.parse()? },
        })
    }
}

/// Sparse distance that also counts how often it is called (= score computations).
pub struct SparseDist {
    pub kind: Kind,
    pub calls: AtomicU64,
}

impl SparseDist {
    pub fn new(kind: Kind) -> Self {
        SparseDist { kind, calls: AtomicU64::new(0) }
    }

    /// Dot mode with `C` from the data: every dot product (doc-doc during build, query-doc during
    /// search) is at most max_norm(a) * max_norm(b) by Cauchy-Schwarz. 1% margin for rounding.
    pub fn dot_for_data(docs: &Csr, queries: &[&Csr]) -> Self {
        let d = docs.max_norm();
        let q = queries.iter().map(|m| m.max_norm()).fold(0.0, f32::max);
        Self::new(Kind::Dot { c: d * d.max(q) * 1.01 + 1.0 })
    }

    /// Return and reset the call counter.
    pub fn take_calls(&self) -> u64 {
        self.calls.swap(0, Ordering::Relaxed)
    }
}

impl Distance<Entry> for SparseDist {
    fn eval(&self, a: &[Entry], b: &[Entry]) -> f32 {
        self.calls.fetch_add(1, Ordering::Relaxed);
        match self.kind {
            Kind::Dot { c } => {
                let dist = c - dot_merge(a, b);
                debug_assert!(dist >= 0.0, "C = {c} is below a real score; raise C");
                dist.max(0.0)
            }
            Kind::L2 { .. } => {
                let (na, a) = a.split_last().unwrap();
                let (nb, b) = b.split_last().unwrap();
                debug_assert!(na.term == NORM_TERM && nb.term == NORM_TERM);
                (na.weight + nb.weight - 2.0 * dot_merge(a, b)).max(0.0)
            }
        }
    }
}

fn sq_norm(v: &[Entry]) -> f32 {
    v.iter().map(|e| e.weight * e.weight).sum()
}

/// L2 mode: add the equal-length term (id = docs.ncol) and the norm entry to every doc.
/// Returns the augmented docs and M^2.
pub fn augment_docs(docs: &Csr) -> (Csr, f32) {
    let m2 = (0..docs.nrow()).map(|i| sq_norm(docs.row(i))).fold(0.0f32, f32::max);
    let extra = docs.ncol as u32;
    let mut indptr = Vec::with_capacity(docs.nrow() + 1);
    let mut entries = Vec::with_capacity(docs.entries.len() + 2 * docs.nrow());
    indptr.push(0);
    for i in 0..docs.nrow() {
        let r = docs.row(i);
        entries.extend_from_slice(r);
        entries.push(Entry { term: extra, weight: (m2 - sq_norm(r)).max(0.0).sqrt() });
        entries.push(Entry { term: NORM_TERM, weight: m2 });
        indptr.push(entries.len());
    }
    (Csr { ncol: docs.ncol + 1, indptr, entries }, m2)
}

/// L2 mode: a query only gets the norm entry (no extra term, so q.x is unchanged).
pub fn augment_query(q: &[Entry]) -> Vec<Entry> {
    let mut v = q.to_vec();
    v.push(Entry { term: NORM_TERM, weight: sq_norm(q) });
    v
}

/// Build the graph with all CPU threads (rayon). Node id = row number in `docs`.
/// In L2 mode pass the output of `augment_docs`.
pub fn build(docs: &Csr, p: Params, dist: SparseDist) -> Graph {
    let n = docs.nrow();
    let g: Graph = Hnsw::new(p.m, n, 16, p.ef_construction, dist);
    let rows: Vec<(&[Entry], usize)> = (0..n).map(|i| (docs.row(i), i)).collect();
    g.parallel_insert_slice(&rows);
    g
}

/// Save as `<dir>/<name>.hnsw.graph` + `.hnsw.data`, plus `<name>.c` holding the distance kind.
pub fn save(g: &Graph, dir: &Path, name: &str) -> anyhow::Result<()> {
    std::fs::create_dir_all(dir)?;
    for ext in ["hnsw.graph", "hnsw.data"] {
        let _ = std::fs::remove_file(dir.join(format!("{name}.{ext}")));
    }
    let written = g.file_dump(dir, name)?;
    anyhow::ensure!(written == name, "hnsw_rs wrote {written} instead of {name}");
    std::fs::write(dir.join(format!("{name}.c")), g.get_distance().kind.to_line())?;
    Ok(())
}

/// Reload a saved graph with the same distance it was built with.
pub fn load(dir: &Path, name: &str) -> anyhow::Result<Graph> {
    let kind = Kind::from_line(std::fs::read_to_string(dir.join(format!("{name}.c")))?.trim())?;
    // hnsw_rs ties the graph's lifetime to its loader; the loader is tiny, so keep it for the run
    let io: &'static HnswIo = Box::leak(Box::new(HnswIo::new(dir, name)));
    let mut g: Graph = io.load_hnsw_with_dist(SparseDist::new(kind))?;
    g.set_searching_mode(true);
    Ok(g)
}

/// Top-k by HNSW search with candidate list size `ef`. Returns (row, SPLADE score), best first,
/// and the number of score computations used. `q` is a plain query (augmented here if needed).
pub fn search(g: &Graph, q: &[Entry], k: usize, ef: usize) -> (Vec<(u32, f32)>, u64) {
    let d = g.get_distance();
    d.take_calls();
    let (res, to_score): (_, Box<dyn Fn(f32) -> f32>) = match d.kind {
        Kind::Dot { c } => (g.search(q, k, ef.max(k)), Box::new(move |dist| c - dist)),
        Kind::L2 { m2 } => {
            let qa = augment_query(q);
            let qn = qa.last().unwrap().weight;
            (g.search(&qa, k, ef.max(k)), Box::new(move |dist| (qn + m2 - dist) / 2.0))
        }
    };
    let calls = d.take_calls();
    let mut hits: Vec<(u32, f32)> = res.iter().map(|n| (n.d_id as u32, to_score(n.distance))).collect();
    hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    (hits, calls)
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

    fn random_corpus() -> (Csr, Csr) {
        let mut x = 7u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut rows: Vec<Vec<(u32, f32)>> = vec![];
        for i in 0..3000 {
            // uneven lengths on purpose, like SPLADE: some docs have many heavy terms
            let n = 5 + (i % 7) * 6;
            let mut r: Vec<(u32, f32)> = (0..n).map(|_| ((rnd() % 400) as u32, 0.1 + (rnd() % 100) as f32 / 50.0)).collect();
            r.sort_by_key(|e| e.0);
            r.dedup_by_key(|e| e.0);
            rows.push(r);
        }
        let refs: Vec<&[(u32, f32)]> = rows.iter().map(|r| r.as_slice()).collect();
        let docs = Csr { ncol: 400, ..csr(&refs) };
        let qs = Csr { ncol: 400, ..csr(&refs[..30]) };
        (docs, qs)
    }

    fn recall(g: &Graph, docs: &Csr, qs: &Csr) -> f32 {
        let mut found = 0;
        for qi in 0..qs.nrow() {
            let q = qs.row(qi);
            let mut exact: Vec<(u32, f32)> = (0..docs.nrow()).map(|d| (d as u32, dot_merge(q, docs.row(d)))).collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let (hits, calls) = search(g, q, 10, 100);
            assert!(calls > 0);
            // returned scores must be real SPLADE scores
            for h in &hits {
                let real = dot_merge(q, docs.row(h.0 as usize));
                assert!((h.1 - real).abs() < 1e-2 * real.max(1.0), "score {} vs real {real}", h.1);
            }
            let top: Vec<u32> = exact[..10].iter().map(|e| e.0).collect();
            found += hits.iter().filter(|h| top.contains(&h.0)).count();
        }
        found as f32 / (10 * qs.nrow()) as f32
    }

    #[test]
    fn dot_and_l2_graphs_find_neighbours_and_reload() {
        let (docs, qs) = random_corpus();
        let p = Params { m: 16, ef_construction: 100 };
        let gd = build(&docs, p, SparseDist::dot_for_data(&docs, &[&qs]));
        let (aug, m2) = augment_docs(&docs);
        let gl = build(&aug, p, SparseDist::new(Kind::L2 { m2 }));
        let (rd, rl) = (recall(&gd, &docs, &qs), recall(&gl, &docs, &qs));
        // Dot works here. L2 does not: when doc lengths vary a lot, the extra equal-length term
        // dominates doc-doc distances, so the graph links docs by length, not content
        // (on real SPLADE docs it holds 72% of the median doc's squared length). Kept as a
        // documented negative result for RQ3; this test only pins that behaviour down.
        assert!(rd > 0.9, "dot {rd}");
        assert!(rl < rd, "l2 {rl} vs dot {rd}");
        let dir = std::env::temp_dir().join("hgs_hnsw_test");
        save(&gl, &dir, "l2").unwrap();
        assert_eq!(recall(&load(&dir, "l2").unwrap(), &docs, &qs), rl);
        save(&gd, &dir, "dot").unwrap();
        assert_eq!(recall(&load(&dir, "dot").unwrap(), &docs, &qs), rd);
    }

    #[test]
    fn l2_ranks_like_dot_for_queries() {
        let (docs, qs) = random_corpus();
        let (aug, m2) = augment_docs(&docs);
        let d = SparseDist::new(Kind::L2 { m2 });
        let q = qs.row(3);
        let qa = augment_query(q);
        let mut by_dot: Vec<u32> = (0..docs.nrow() as u32).collect();
        by_dot.sort_by(|&a, &b| dot_merge(q, docs.row(b as usize)).total_cmp(&dot_merge(q, docs.row(a as usize))));
        let mut by_l2: Vec<u32> = (0..docs.nrow() as u32).collect();
        by_l2.sort_by(|&a, &b| d.eval(&qa, aug.row(a as usize)).total_cmp(&d.eval(&qa, aug.row(b as usize))));
        assert_eq!(by_dot[..20], by_l2[..20]);
        // every augmented doc has the same length M
        for i in 0..aug.nrow() {
            let r = aug.row(i);
            assert!((sq_norm(&r[..r.len() - 1]) - m2).abs() < 1e-2 * m2);
        }
    }

    #[test]
    fn c_bounds_every_score() {
        let docs = csr(&[&[(1, 3.0), (2, 4.0)], &[(1, 1.0)], &[(2, 2.0), (5, 2.0)]]);
        let qs = csr(&[&[(1, 2.0), (2, 9.0)]]);
        let d = SparseDist::dot_for_data(&docs, &[&qs]);
        for i in 0..docs.nrow() {
            for j in 0..docs.nrow() {
                assert!(d.eval(docs.row(i), docs.row(j)) > 0.0);
            }
            assert!(d.eval(qs.row(0), docs.row(i)) > 0.0);
        }
        assert_eq!(d.take_calls(), 12);
        assert_eq!(d.take_calls(), 0);
    }
}

