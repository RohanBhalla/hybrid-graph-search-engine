//! Graph search over SPLADE vectors with hnsw_rs.
//!
//! Graph nodes store only a doc id (`[u32; 1]`); the distance looks the sparse vector up in our own
//! `Csr`. Why: hnsw_rs reloads every saved vector at one fixed length (the first vector's), which
//! cuts long sparse vectors and reads past the end of short ones (wrong scores, random SIGBUS).
//! Fixed-size ids reload exactly, and the graph no longer keeps a second 1 GB copy of the vectors.
//! The query is passed as the id `QUERY_ID`, with its vector in a thread-local slot.
//!
//! Distances:
//! - `Dot`: `C - q.x`, with `C` above every score (hnsw_rs needs distances >= 0).
//! - `L2` (MIPS->L2, Bachrach et al. 2014): every doc gets one extra term sqrt(M^2 - |x|^2) so all
//!   docs have length M; |q - x'|^2 = |q|^2 + M^2 - 2 q.x. Exact, but does NOT work for SPLADE:
//!   doc lengths vary (median 7.5, max 14.2), so the extra term holds ~72% of a typical doc's
//!   squared length and doc-doc distances mostly compare lengths, not content. Kept for RQ3.
//!
//! Seeded search (the hybrid): `search_from_seeds` skips HNSW's upper layers and starts the layer-0
//! search from given docs (vendored hnsw_rs, see rust/vendor/hnsw_rs/VENDORED.md).
//!
//! LADR-style variant (Kulkarni et al., SIGIR 2023): score the seeds, then their neighbours in a
//! doc graph. We reuse HNSW's layer-0 neighbour lists as that graph (`Adjacency`); the LADR paper
//! found approximate (HNSW-built) graphs about on par with exact k-NN graphs.

use hgs_core::{dot_merge, Csr, Entry, TopK};
use hnsw_rs::anndists::dist::distances::Distance;
use hnsw_rs::prelude::{AnnT, Hnsw, HnswIo, Neighbour, Point};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub type Graph = Hnsw<'static, u32, SparseDist>;

/// Node id that means "the current query" (see `search`).
pub const QUERY_ID: u32 = u32::MAX;

thread_local! {
    /// (query vector, its squared length) for the search running on this thread.
    static QUERY: RefCell<(Vec<Entry>, f32)> = const { RefCell::new((Vec::new(), 0.0)) };
}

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
            other => anyhow::bail!("unknown distance kind {other}"),
        })
    }
}

/// Sparse distance between doc ids (or the query), counting calls (= score computations).
pub struct SparseDist {
    pub kind: Kind,
    pub calls: AtomicU64,
    /// Doc vectors (augmented in L2 mode).
    docs: Arc<Csr>,
}

impl SparseDist {
    /// Doc-doc dot products are at most max_norm(docs)^2 and query-doc ones at most
    /// max_norm(q) * max_norm(docs) (Cauchy-Schwarz), so C above both keeps distances >= 0.
    pub fn dot(docs: Arc<Csr>, queries: &[&Csr]) -> Self {
        let d = docs.max_norm();
        let q = queries.iter().map(|m| m.max_norm()).fold(0.0, f32::max);
        Self::new(Kind::Dot { c: d * d.max(q) * 1.01 + 1.0 }, docs)
    }

    /// L2 mode: augments the docs (adds the equal-length term).
    pub fn l2(docs: &Csr) -> Self {
        let (aug, m2) = augment_docs(docs);
        Self::new(Kind::L2 { m2 }, Arc::new(aug))
    }

    fn new(kind: Kind, docs: Arc<Csr>) -> Self {
        SparseDist { kind, calls: AtomicU64::new(0), docs }
    }

    /// Return and reset the call counter.
    pub fn take_calls(&self) -> u64 {
        self.calls.swap(0, Ordering::Relaxed)
    }

    fn between(&self, a: u32, b: u32) -> f32 {
        let pair = |x: &[Entry], nx: f32, y: &[Entry], ny: f32| match self.kind {
            Kind::Dot { c } => {
                let d = c - dot_merge(x, y);
                debug_assert!(d >= 0.0, "C = {c} is below a real score; raise C");
                d.max(0.0)
            }
            Kind::L2 { .. } => (nx + ny - 2.0 * dot_merge(x, y)).max(0.0),
        };
        let m2 = match self.kind {
            Kind::L2 { m2 } => m2,
            Kind::Dot { .. } => 0.0,
        };
        match (a == QUERY_ID, b == QUERY_ID) {
            (false, false) => pair(self.docs.row(a as usize), m2, self.docs.row(b as usize), m2),
            (true, false) | (false, true) => {
                let doc = self.docs.row(if a == QUERY_ID { b } else { a } as usize);
                QUERY.with(|q| {
                    let q = q.borrow();
                    pair(&q.0, q.1, doc, m2)
                })
            }
            (true, true) => 0.0,
        }
    }
}

impl Distance<u32> for SparseDist {
    fn eval(&self, a: &[u32], b: &[u32]) -> f32 {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.between(a[0], b[0])
    }
}

fn sq_norm(v: &[Entry]) -> f32 {
    v.iter().map(|e| e.weight * e.weight).sum()
}

/// L2 mode: add the equal-length term (id = docs.ncol) to every doc. Returns the docs and M^2.
pub fn augment_docs(docs: &Csr) -> (Csr, f32) {
    let m2 = (0..docs.nrow()).map(|i| sq_norm(docs.row(i))).fold(0.0f32, f32::max);
    let extra = docs.ncol as u32;
    let mut indptr = Vec::with_capacity(docs.nrow() + 1);
    let mut entries = Vec::with_capacity(docs.entries.len() + docs.nrow());
    indptr.push(0);
    for i in 0..docs.nrow() {
        let r = docs.row(i);
        entries.extend_from_slice(r);
        entries.push(Entry { term: extra, weight: (m2 - sq_norm(r)).max(0.0).sqrt() });
        indptr.push(entries.len());
    }
    (Csr { ncol: docs.ncol + 1, indptr, entries }, m2)
}

/// Build the graph with all CPU threads (rayon). Node id = row number in the docs.
pub fn build(p: Params, dist: SparseDist) -> Graph {
    let n = dist.docs.nrow();
    let ids: Vec<u32> = (0..n as u32).collect();
    let g: Graph = Hnsw::new(p.m, n, 16, p.ef_construction, dist);
    let rows: Vec<(&[u32], usize)> = ids.iter().map(|i| (std::slice::from_ref(i), *i as usize)).collect();
    g.parallel_insert_slice(&rows);
    g
}

/// Save as `<dir>/<name>.hnsw.graph` + `.hnsw.data` (ids only), plus `<name>.c` with the distance.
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

/// Reload a saved graph. `docs` must be the same plain (un-augmented) doc vectors it was built on.
pub fn load(dir: &Path, name: &str, docs: Arc<Csr>) -> anyhow::Result<Graph> {
    let kind = Kind::from_line(std::fs::read_to_string(dir.join(format!("{name}.c")))?.trim())?;
    let dist = match kind {
        Kind::Dot { .. } => SparseDist::new(kind, docs.clone()),
        Kind::L2 { m2 } => {
            let d = SparseDist::l2(&docs);
            anyhow::ensure!(d.kind == Kind::L2 { m2 }, "docs differ from the ones the graph was built on");
            d
        }
    };
    // hnsw_rs ties the graph's lifetime to its loader; the loader is tiny, so keep it for the run
    let io: &'static HnswIo = Box::leak(Box::new(HnswIo::new(dir, name)));
    let mut g: Graph = io.load_hnsw_with_dist(dist)?;
    anyhow::ensure!(g.get_nb_point() == docs.nrow(), "graph has {} nodes, docs have {}", g.get_nb_point(), docs.nrow());
    g.set_searching_mode(true);
    Ok(g)
}

/// One graph search's output: (row, SPLADE score) best first, score computations, layer-0 hops.
pub struct GraphHits {
    pub hits: Vec<(u32, f32)>,
    pub calls: u64,
    pub hops: u64,
}

/// Put the query in this thread's slot, run `f`, turn distances back into SPLADE scores.
fn run_query(g: &Graph, q: &[Entry], f: impl FnOnce(&Graph) -> (Vec<Neighbour>, usize)) -> GraphHits {
    let d = g.get_distance();
    let qn = sq_norm(q);
    QUERY.with(|slot| {
        let mut s = slot.borrow_mut();
        s.0.clear();
        s.0.extend_from_slice(q);
        s.1 = qn;
    });
    d.take_calls();
    let (res, hops) = f(g);
    let calls = d.take_calls();
    let to_score = |dist: f32| match d.kind {
        Kind::Dot { c } => c - dist,
        Kind::L2 { m2 } => (qn + m2 - dist) / 2.0,
    };
    let mut hits: Vec<(u32, f32)> = res.iter().map(|n| (n.d_id as u32, to_score(n.distance))).collect();
    hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    GraphHits { hits, calls, hops: hops as u64 }
}

/// Plain HNSW search with candidate list size `ef` (upper layers, then layer 0).
pub fn search(g: &Graph, q: &[Entry], k: usize, ef: usize) -> GraphHits {
    run_query(g, q, |g| g.search_counted(&[QUERY_ID], k, ef))
}

/// Doc row -> graph point, for turning seed doc ids into start points. Build once per graph.
pub struct SeedTable(Vec<Option<Arc<Point<'static, u32>>>>);

impl SeedTable {
    pub fn new(g: &Graph) -> Self {
        SeedTable(g.points_by_origin())
    }
}

/// Hybrid step 2: start the layer-0 search from the seed docs instead of HNSW's entry point.
/// With no seeds this is the plain search.
pub fn search_from_seeds(g: &Graph, table: &SeedTable, q: &[Entry], seeds: &[u32], k: usize, ef: usize) -> GraphHits {
    let points: Vec<Arc<Point<'static, u32>>> =
        seeds.iter().filter_map(|&s| table.0.get(s as usize).and_then(|p| p.clone())).collect();
    run_query(g, q, |g| g.search_from_points(&[QUERY_ID], &points, k, ef))
}

/// Layer-0 neighbour lists by doc row (HNSW's diversified neighbours, at most 2m per doc).
pub struct Adjacency(pub Vec<Vec<u32>>);

impl Adjacency {
    pub fn new(table: &SeedTable) -> Self {
        Adjacency(
            table.0.iter()
                .map(|p| p.as_ref().map(|p| p.get_neighborhood_id()[0].iter().map(|n| n.d_id as u32).collect()).unwrap_or_default())
                .collect(),
        )
    }

    pub fn avg_degree(&self) -> f64 {
        self.0.iter().map(|v| v.len()).sum::<usize>() as f64 / self.0.len().max(1) as f64
    }
}

#[derive(Clone, Copy, Debug)]
pub enum LadrMode {
    /// score seeds + all neighbours of every seed, once
    Proactive,
    /// repeat: expand the neighbours of the current top `c` until the top `c` is all expanded
    Adaptive { c: usize },
}

/// LADR-style search from seed docs. Scores with the full query (same scorer as the graph search).
/// Returns (top k, docs scored, docs expanded).
pub fn ladr(adj: &Adjacency, docs: &Csr, q: &[Entry], seeds: &[u32], k: usize, mode: LadrMode) -> (Vec<(u32, f32)>, u64, u64) {
    let mut scored: HashMap<u32, f32> = HashMap::with_capacity(4096);
    let score = |d: u32, scored: &mut HashMap<u32, f32>| {
        scored.entry(d).or_insert_with(|| dot_merge(q, docs.row(d as usize)));
    };
    for &s in seeds {
        score(s, &mut scored);
    }
    let mut expanded = 0u64;
    match mode {
        LadrMode::Proactive => {
            for &s in seeds {
                for &n in &adj.0[s as usize] {
                    score(n, &mut scored);
                }
                expanded += 1;
            }
        }
        LadrMode::Adaptive { c } => {
            let mut done: HashSet<u32> = HashSet::new();
            loop {
                let mut top = TopK::new(c);
                for (&d, &v) in &scored {
                    top.push(d, v);
                }
                let todo: Vec<u32> = top.into_sorted().into_iter().map(|h| h.0).filter(|d| !done.contains(d)).collect();
                if todo.is_empty() {
                    break;
                }
                for d in todo {
                    done.insert(d);
                    expanded += 1;
                    for &n in &adj.0[d as usize] {
                        score(n, &mut scored);
                    }
                }
            }
        }
    }
    let mut top = TopK::new(k);
    for (&d, &v) in &scored {
        top.push(d, v);
    }
    (top.into_sorted(), scored.len() as u64, expanded)
}

impl Clone for SparseDist {
    fn clone(&self) -> Self {
        SparseDist::new(self.kind, self.docs.clone())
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

    /// Uneven lengths on purpose (5..41 terms), like SPLADE.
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
            let n = 5 + (i % 7) * 6;
            let mut r: Vec<(u32, f32)> = (0..n).map(|_| ((rnd() % 400) as u32, 0.1 + (rnd() % 100) as f32 / 50.0)).collect();
            r.sort_by_key(|e| e.0);
            r.dedup_by_key(|e| e.0);
            rows.push(r);
        }
        let refs: Vec<&[(u32, f32)]> = rows.iter().map(|r| r.as_slice()).collect();
        (Csr { ncol: 400, ..csr(&refs) }, Csr { ncol: 400, ..csr(&refs[..30]) })
    }

    /// Recall@10 vs brute force; also checks every returned score is the real SPLADE score.
    fn recall(g: &Graph, docs: &Csr, qs: &Csr, ef: usize) -> f32 {
        let mut found = 0;
        for qi in 0..qs.nrow() {
            let q = qs.row(qi);
            let mut exact: Vec<(u32, f32)> = (0..docs.nrow()).map(|d| (d as u32, dot_merge(q, docs.row(d)))).collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let GraphHits { hits, calls, hops } = search(g, q, 10, ef);
            assert!(calls > 0 && hops > 0);
            for h in &hits {
                let real = dot_merge(q, docs.row(h.0 as usize));
                assert!((h.1 - real).abs() < 1e-3 * real.max(1.0), "score {} vs real {real}", h.1);
            }
            let top: Vec<u32> = exact[..10].iter().map(|e| e.0).collect();
            found += hits.iter().filter(|h| top.contains(&h.0)).count();
        }
        found as f32 / (10 * qs.nrow()) as f32
    }

    #[test]
    fn dot_graph_finds_neighbours_and_reloads_exactly() {
        let (docs, qs) = random_corpus();
        let g = build(Params { m: 16, ef_construction: 100 }, SparseDist::dot(Arc::new(docs.clone()), &[&qs]));
        let r = recall(&g, &docs, &qs, 100);
        assert!(r > 0.9, "dot recall {r}");
        let dir = std::env::temp_dir().join("hgs_hnsw_test");
        save(&g, &dir, "dot").unwrap();
        let g2 = load(&dir, "dot", Arc::new(docs.clone())).unwrap();
        assert_eq!(recall(&g2, &docs, &qs, 100), r);
    }

    #[test]
    fn l2_scores_are_exact_but_graph_is_worse() {
        let (docs, qs) = random_corpus();
        let p = Params { m: 16, ef_construction: 100 };
        let gd = build(p, SparseDist::dot(Arc::new(docs.clone()), &[&qs]));
        let gl = build(p, SparseDist::l2(&docs));
        let (rd, rl) = (recall(&gd, &docs, &qs, 100), recall(&gl, &docs, &qs, 100));
        // see module docs: the equal-length term swamps doc-doc distances
        assert!(rl < rd, "l2 {rl} vs dot {rd}");
        let dir = std::env::temp_dir().join("hgs_hnsw_test");
        save(&gl, &dir, "l2").unwrap();
        assert_eq!(recall(&load(&dir, "l2", Arc::new(docs.clone())).unwrap(), &docs, &qs, 100), rl);
    }

    #[test]
    fn seeded_search_starts_from_seeds() {
        let (docs, qs) = random_corpus();
        let g = build(Params { m: 16, ef_construction: 100 }, SparseDist::dot(Arc::new(docs.clone()), &[&qs]));
        let table = SeedTable::new(&g);
        let (mut plain, mut seeded) = (0, 0);
        for qi in 0..qs.nrow() {
            let q = qs.row(qi);
            let mut exact: Vec<(u32, f32)> = (0..docs.nrow()).map(|d| (d as u32, dot_merge(q, docs.row(d)))).collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top: Vec<u32> = exact[..10].iter().map(|e| e.0).collect();
            // seeding with the exact answers must return them, even with a tiny ef
            let r = search_from_seeds(&g, &table, q, &top, 10, 10);
            assert_eq!(r.hits.iter().map(|h| h.0).collect::<Vec<_>>(), top);
            // good seeds beat the plain search at the same small ef
            let few: Vec<u32> = top[..3].to_vec();
            seeded += search_from_seeds(&g, &table, q, &few, 10, 10).hits.iter().filter(|h| top.contains(&h.0)).count();
            plain += search(&g, q, 10, 10).hits.iter().filter(|h| top.contains(&h.0)).count();
            // no seeds = plain search
            assert_eq!(search_from_seeds(&g, &table, q, &[], 10, 40).hits, search(&g, q, 10, 40).hits);
        }
        assert!(seeded >= plain, "seeded {seeded} vs plain {plain}");
    }

    #[test]
    fn ladr_finds_top_docs_from_seeds() {
        let (docs, qs) = random_corpus();
        let g = build(Params { m: 16, ef_construction: 100 }, SparseDist::dot(Arc::new(docs.clone()), &[&qs]));
        let adj = Adjacency::new(&SeedTable::new(&g));
        assert!(adj.avg_degree() > 5.0);
        let (mut pro, mut ada) = (0, 0);
        for qi in 0..qs.nrow() {
            let q = qs.row(qi);
            let mut exact: Vec<(u32, f32)> = (0..docs.nrow()).map(|d| (d as u32, dot_merge(q, docs.row(d)))).collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top: Vec<u32> = exact[..10].iter().map(|e| e.0).collect();
            let seeds: Vec<u32> = exact[5..15].iter().map(|e| e.0).collect(); // decent but not perfect
            let (p, np, _) = ladr(&adj, &docs, q, &seeds, 10, LadrMode::Proactive);
            let (a, na, ea) = ladr(&adj, &docs, q, &seeds, 10, LadrMode::Adaptive { c: 10 });
            assert!(np >= seeds.len() as u64 && na >= np && ea >= 10);
            for h in p.iter().chain(&a) {
                assert!((h.1 - dot_merge(q, docs.row(h.0 as usize))).abs() < 1e-5);
            }
            pro += p.iter().filter(|h| top.contains(&h.0)).count();
            ada += a.iter().filter(|h| top.contains(&h.0)).count();
        }
        // adaptive keeps expanding, so it finds at least as much as proactive
        assert!(ada >= pro && pro > 100, "pro {pro} ada {ada}");
    }

    #[test]
    fn c_bounds_every_score() {
        let docs = Arc::new(csr(&[&[(1, 3.0), (2, 4.0)], &[(1, 1.0)], &[(2, 2.0), (5, 2.0)]]));
        let qs = csr(&[&[(1, 2.0), (2, 9.0)]]);
        let d = SparseDist::dot(docs.clone(), &[&qs]);
        QUERY.with(|s| *s.borrow_mut() = (qs.row(0).to_vec(), 0.0));
        for i in 0..3u32 {
            for j in 0..3u32 {
                assert!(d.eval(&[i], &[j]) > 0.0);
            }
            assert!(d.eval(&[QUERY_ID], &[i]) > 0.0);
        }
        assert_eq!(d.take_calls(), 12);
        assert_eq!(d.take_calls(), 0);
    }
}
