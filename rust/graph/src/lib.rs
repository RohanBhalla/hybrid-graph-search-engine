// Graph search over the SPLADE vectors using the hnsw_rs library
//
// Each graph node only stores a doc id and the distance function looks up the sparse vector in our own matrix
// We do this because hnsw_rs reloads every saved vector at one fixed length, which is the length of the first vector
// That cuts off long sparse vectors and reads past the end of short ones, which gave wrong scores and random crashes
// Doc ids all have the same size so they reload exactly, and the graph no longer keeps a second 1 GB copy of the vectors
// The query is passed in as the special id QUERY_ID and its vector sits in a slot that belongs to the thread
//
// There are two distances
// Dot uses C minus the dot product, where C is bigger than every score because hnsw_rs needs distances of zero or more
// L2 follows Bachrach et al from 2014 and turns the dot product search into a distance search
// It gives every document one extra word so all documents have the same length M
// The math is exact but it does not work for SPLADE
// Document lengths vary a lot, from a middle value of 7 and a half up to about 14
// So the extra word holds about 72% of a typical document's squared length
// That means distances between documents mostly compare their lengths and not what they are about
// We kept it for RQ3
//
// The seeded search for the hybrid skips the upper layers of HNSW and starts the bottom layer search from the given documents
// This needed changes to hnsw_rs, which we keep in rust/vendor/hnsw_rs
//
// The LADR style search follows Kulkarni et al from SIGIR 2023
// It scores the seeds and then their neighbours in a document graph
// We reuse the bottom layer neighbour lists of HNSW as that graph
// The LADR paper found that graphs built by HNSW work about as well as exact nearest neighbour graphs

use hgs_core::{dot_merge, Csr, Entry, TopK};
use hnsw_rs::anndists::dist::distances::Distance;
pub use hnsw_rs::prelude::set_fast_visited;
use hnsw_rs::prelude::{AnnT, Hnsw, HnswIo, Neighbour, Point};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};

// The HNSW graph type we use everywhere, with doc ids as the stored data
pub type Graph = Hnsw<'static, u32, SparseDist>;

// The node id that means the current query
pub const QUERY_ID: u32 = u32::MAX;

// The query being scored on this thread
// It holds the query words, the squared length and for the dense and compact modes
// the weights spread out into an array with one slot for every word in the vocabulary
struct Slot {
    q: Vec<Entry>,
    norm: f32,
    dense: Vec<f32>,
}

// Each thread has its own query slot
thread_local! {
    static QUERY: RefCell<Slot> = const { RefCell::new(Slot { q: Vec::new(), norm: 0.0, dense: Vec::new() }) };
}

// How a query is scored against a document, which we compare in RQ3
// Every graph method uses the same choice so they are always compared fairly
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScoreMode {
    // Walk through two lists sorted by word id together, with one comparison and branch per step
    Merge,
    // The query is spread out into an array, so it is one lookup for each document word
    Dense,
    // Like dense but the documents are stored with 16 bit word ids and 8 bit weights, so 3 bytes per word instead of 8
    Compact,
}

impl ScoreMode {
    // Read the mode from its name on the command line
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        Ok(match s {
            "merge" => ScoreMode::Merge,
            "dense" => ScoreMode::Dense,
            "compact" => ScoreMode::Compact,
            o => anyhow::bail!("unknown scorer {o} (merge|dense|compact)"),
        })
    }
}

// The documents stored with 16 bit word ids and 8 bit weights, rounded the same way as in the inverted index
pub struct Compact {
    indptr: Vec<u32>,
    terms: Vec<u16>,
    weights: Vec<u8>,
    scale: f32,
}

impl Compact {
    // Make the compact copy of the documents
    fn new(docs: &Csr) -> Self {
        assert!(docs.ncol <= 1 << 16, "compact docs need term ids < 65536");
        let max = docs.entries.iter().map(|e| e.weight).fold(0.0f32, f32::max);
        Compact {
            indptr: docs.indptr.iter().map(|&p| p as u32).collect(),
            terms: docs.entries.iter().map(|e| e.term as u16).collect(),
            weights: docs.entries.iter().map(|e| (e.weight / max * 255.0).round().clamp(1.0, 255.0) as u8).collect(),
            scale: max / 255.0,
        }
    }

    // How many bytes the compact copy takes
    pub fn size_bytes(&self) -> usize {
        self.indptr.len() * 4 + self.terms.len() * 2 + self.weights.len()
    }
}

// Scores the current query against documents using the chosen mode
// The query has to be set up with prepare first
pub struct Scorer {
    mode: AtomicU8,
    docs: Arc<Csr>,
    compact: OnceLock<Compact>,
}

impl Scorer {
    // Make a scorer that starts in merge mode
    pub fn new(docs: Arc<Csr>) -> Self {
        Scorer { mode: AtomicU8::new(0), docs, compact: OnceLock::new() }
    }

    // The document vectors this scorer uses
    pub fn docs(&self) -> &Csr {
        &self.docs
    }

    // The mode the scorer is in right now
    pub fn mode(&self) -> ScoreMode {
        match self.mode.load(Ordering::Relaxed) {
            0 => ScoreMode::Merge,
            1 => ScoreMode::Dense,
            _ => ScoreMode::Compact,
        }
    }

    // Switch to another mode
    // Compact mode builds its copy of the documents the first time and this gives back its size in bytes
    pub fn set_mode(&self, m: ScoreMode) -> usize {
        let size = if m == ScoreMode::Compact { self.compact.get_or_init(|| Compact::new(&self.docs)).size_bytes() } else { 0 };
        self.mode.store(m as u8, Ordering::Relaxed);
        size
    }

    // Make q the current query on this thread and give back its squared length
    pub fn prepare(&self, q: &[Entry]) -> f32 {
        let dense = self.mode() != ScoreMode::Merge;
        QUERY.with(|slot| {
            let mut s = slot.borrow_mut();
            let s = &mut *s;
            if s.dense.len() < self.docs.ncol {
                s.dense.resize(self.docs.ncol, 0.0);
            }
            // Clear only the slots the last query used
            for e in &s.q {
                if let Some(x) = s.dense.get_mut(e.term as usize) {
                    *x = 0.0;
                }
            }
            s.q.clear();
            s.q.extend_from_slice(q);
            s.norm = sq_norm(q);
            if dense {
                for e in q {
                    if let Some(x) = s.dense.get_mut(e.term as usize) {
                        *x = e.weight;
                    }
                }
            }
            s.norm
        })
    }

    // The squared length of the current query
    pub fn query_norm(&self) -> f32 {
        QUERY.with(|s| s.borrow().norm)
    }

    // The dot product of the current query and document d
    #[inline]
    pub fn score(&self, d: u32) -> f32 {
        QUERY.with(|slot| {
            let s = slot.borrow();
            match self.mode() {
                ScoreMode::Merge => dot_merge(&s.q, self.docs.row(d as usize)),
                ScoreMode::Dense => self.docs.row(d as usize).iter().map(|e| s.dense[e.term as usize] * e.weight).sum(),
                ScoreMode::Compact => {
                    let c = self.compact.get().unwrap();
                    let (a, b) = (c.indptr[d as usize] as usize, c.indptr[d as usize + 1] as usize);
                    let mut acc = 0.0f32;
                    for i in a..b {
                        acc += s.dense[c.terms[i] as usize] * c.weights[i] as f32;
                    }
                    acc * c.scale
                }
            }
        })
    }
}

// The HNSW settings
// m is the number of neighbours per node on the upper layers and the bottom layer keeps twice that
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub m: usize,
    pub ef_construction: usize,
}

// Which distance the graph uses
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    // C minus the dot product
    Dot { c: f32 },
    // The squared distance between the vectors with the extra word, where m2 is the squared length every document now has
    L2 { m2: f32 },
}

impl Kind {
    // Write the distance as one line so it can be saved next to the graph
    fn to_line(self) -> String {
        match self {
            Kind::Dot { c } => format!("dot {c}"),
            Kind::L2 { m2 } => format!("l2 {m2}"),
        }
    }

    // Read the distance back from that line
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

// The distance between two doc ids or between the query and a doc id
// It also counts how many times it is called, which is how many scores were computed
pub struct SparseDist {
    pub kind: Kind,
    pub calls: AtomicU64,
    // The document vectors, with the extra word in L2 mode, and the query scorer
    pub scorer: Arc<Scorer>,
}

impl SparseDist {
    // Set up the dot distance
    // A dot product between two documents is at most the largest document length squared
    // and one between a query and a document is at most the largest query length times the largest document length
    // So a C bigger than both keeps every distance at zero or more
    pub fn dot(docs: Arc<Csr>, queries: &[&Csr]) -> Self {
        let d = docs.max_norm();
        let q = queries.iter().map(|m| m.max_norm()).fold(0.0, f32::max);
        Self::new(Kind::Dot { c: d * d.max(q) * 1.01 + 1.0 }, docs)
    }

    // Set up the L2 distance by adding the extra word that makes every document the same length
    pub fn l2(docs: &Csr) -> Self {
        let (aug, m2) = augment_docs(docs);
        Self::new(Kind::L2 { m2 }, Arc::new(aug))
    }

    // Make the distance with a fresh call counter
    fn new(kind: Kind, docs: Arc<Csr>) -> Self {
        SparseDist { kind, calls: AtomicU64::new(0), scorer: Arc::new(Scorer::new(docs)) }
    }

    // Give back the call count and set it back to zero
    pub fn take_calls(&self) -> u64 {
        self.calls.swap(0, Ordering::Relaxed)
    }

    // The distance between a and b, where either one can be the query
    fn between(&self, a: u32, b: u32) -> f32 {
        // Two documents, which only happens while building, always use the merge on full vectors
        // A query and a document go through the scorer
        let dot = match (a == QUERY_ID, b == QUERY_ID) {
            (false, false) => {
                let docs = self.scorer.docs();
                dot_merge(docs.row(a as usize), docs.row(b as usize))
            }
            (true, false) | (false, true) => self.scorer.score(if a == QUERY_ID { b } else { a }),
            (true, true) => return 0.0,
        };
        match self.kind {
            Kind::Dot { c } => {
                debug_assert!(c - dot >= 0.0, "C = {c} is below a real score; raise C");
                (c - dot).max(0.0)
            }
            Kind::L2 { m2 } => {
                let na = if a == QUERY_ID { self.scorer.query_norm() } else { m2 };
                let nb = if b == QUERY_ID { self.scorer.query_norm() } else { m2 };
                (na + nb - 2.0 * dot).max(0.0)
            }
        }
    }
}

// This is how hnsw_rs asks for a distance, and each call is counted
impl Distance<u32> for SparseDist {
    fn eval(&self, a: &[u32], b: &[u32]) -> f32 {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.between(a[0], b[0])
    }
}

// The squared length of a sparse vector
fn sq_norm(v: &[Entry]) -> f32 {
    v.iter().map(|e| e.weight * e.weight).sum()
}

// For L2 mode add the extra word to every document so they all have the same length
// The extra word gets the next free word id and this gives back the new documents and the squared length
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

// Build the graph using all the CPU threads
// Each node id is the row number of its document
pub fn build(p: Params, dist: SparseDist) -> Graph {
    let n = dist.scorer.docs().nrow();
    let ids: Vec<u32> = (0..n as u32).collect();
    let g: Graph = Hnsw::new(p.m, n, 16, p.ef_construction, dist);
    let rows: Vec<(&[u32], usize)> = ids.iter().map(|i| (std::slice::from_ref(i), *i as usize)).collect();
    g.parallel_insert_slice(&rows);
    g
}

// Save the graph as a graph file and a data file that only holds ids
// We also save a small file with the distance so it can be loaded the same way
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

// Load a saved graph
// The documents passed in have to be the same plain vectors it was built on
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
    // hnsw_rs ties the graph to its loader, and the loader is tiny, so we just keep it for the whole run
    let io: &'static HnswIo = Box::leak(Box::new(HnswIo::new(dir, name)));
    let mut g: Graph = io.load_hnsw_with_dist(dist)?;
    anyhow::ensure!(g.get_nb_point() == docs.nrow(), "graph has {} nodes, docs have {}", g.get_nb_point(), docs.nrow());
    g.set_searching_mode(true);
    Ok(g)
}

// What one graph search gives back
// The hits are rows with their SPLADE scores best first, plus how many scores and bottom layer steps it took
pub struct GraphHits {
    pub hits: Vec<(u32, f32)>,
    pub calls: u64,
    pub hops: u64,
}

// Put the query in this thread's slot, run the search and turn the distances back into SPLADE scores
fn run_query(g: &Graph, q: &[Entry], f: impl FnOnce(&Graph) -> (Vec<Neighbour>, usize)) -> GraphHits {
    let d = g.get_distance();
    let qn = d.scorer.prepare(q);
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

// Plain HNSW search that goes through the upper layers and then the bottom layer with a search width of ef
pub fn search(g: &Graph, q: &[Entry], k: usize, ef: usize) -> GraphHits {
    run_query(g, q, |g| g.search_counted(&[QUERY_ID], k, ef))
}

// A table from document row to graph point that turns seed doc ids into starting points
// It is built once for each graph
pub struct SeedTable(Vec<Option<Arc<Point<'static, u32>>>>);

impl SeedTable {
    // Build the table from the graph
    pub fn new(g: &Graph) -> Self {
        SeedTable(g.points_by_origin())
    }
}

// The second step of the hybrid, which starts the bottom layer search from the seed documents
// instead of from HNSW's usual entry point
// With no seeds this is the same as the plain search
pub fn search_from_seeds(g: &Graph, table: &SeedTable, q: &[Entry], seeds: &[u32], k: usize, ef: usize) -> GraphHits {
    let points: Vec<Arc<Point<'static, u32>>> =
        seeds.iter().filter_map(|&s| table.0.get(s as usize).and_then(|p| p.clone())).collect();
    run_query(g, q, |g| g.search_from_points(&[QUERY_ID], &points, k, ef))
}

// The bottom layer neighbour list of every document row, with at most twice m neighbours each
pub struct Adjacency(pub Vec<Vec<u32>>);

impl Adjacency {
    // Copy the neighbour lists out of the graph
    pub fn new(table: &SeedTable) -> Self {
        Adjacency(
            table.0.iter()
                .map(|p| p.as_ref().map(|p| p.get_neighborhood_id()[0].iter().map(|n| n.d_id as u32).collect()).unwrap_or_default())
                .collect(),
        )
    }

    // The average number of neighbours per document
    pub fn avg_degree(&self) -> f64 {
        self.0.iter().map(|v| v.len()).sum::<usize>() as f64 / self.0.len().max(1) as f64
    }
}

// The two ways LADR can expand from the seeds
#[derive(Clone, Copy, Debug)]
pub enum LadrMode {
    // Score the seeds and all the neighbours of every seed, just once
    Proactive,
    // Keep expanding the neighbours of the current top c until all of the top c have been expanded
    Adaptive { c: usize },
}

// Keeps track of which documents LADR has scored and expanded
// The hash version uses a hash map and a hash set
// The stamp version uses arrays indexed by doc id that get reused, which is the same choice as the HNSW visited set
trait LadrStore {
    // Score d if it has not been scored yet
    fn score(&mut self, d: u32, scorer: &Scorer);
    // Mark d as expanded and give back false if it already was
    fn expand(&mut self, d: u32) -> bool;
    // Every document scored so far with its score
    fn scored(&self) -> Vec<(u32, f32)>;
}

// The hash map and hash set version
struct HashStore(HashMap<u32, f32>, HashSet<u32>);

impl LadrStore for HashStore {
    fn score(&mut self, d: u32, scorer: &Scorer) {
        self.0.entry(d).or_insert_with(|| scorer.score(d));
    }
    fn expand(&mut self, d: u32) -> bool {
        self.1.insert(d)
    }
    fn scored(&self) -> Vec<(u32, f32)> {
        self.0.iter().map(|(&d, &v)| (d, v)).collect()
    }
}

// The stamp version, where a slot counts as set only if it holds the current stamp
#[derive(Default)]
struct StampStore {
    epoch: u32,
    seen: Vec<u32>,
    done: Vec<u32>,
    value: Vec<f32>,
    list: Vec<u32>,
}

impl StampStore {
    // Start a new query by moving to the next stamp, which clears every slot at once
    // When the stamp wraps around to zero we clear the arrays for real
    fn reset(&mut self, n: usize) {
        if self.seen.len() < n {
            self.seen.resize(n, 0);
            self.done.resize(n, 0);
            self.value.resize(n, 0.0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen.iter_mut().for_each(|x| *x = 0);
            self.done.iter_mut().for_each(|x| *x = 0);
            self.epoch = 1;
        }
        self.list.clear();
    }
}

impl LadrStore for StampStore {
    fn score(&mut self, d: u32, scorer: &Scorer) {
        let i = d as usize;
        if self.seen[i] != self.epoch {
            self.seen[i] = self.epoch;
            self.value[i] = scorer.score(d);
            self.list.push(d);
        }
    }
    fn expand(&mut self, d: u32) -> bool {
        let i = d as usize;
        let new = self.done[i] != self.epoch;
        self.done[i] = self.epoch;
        new
    }
    fn scored(&self) -> Vec<(u32, f32)> {
        self.list.iter().map(|&d| (d, self.value[d as usize])).collect()
    }
}

// Each thread keeps its own stamp arrays so they can be reused across queries
thread_local! {
    static LADR_STAMPS: RefCell<StampStore> = RefCell::new(StampStore::default());
}

// The LADR search itself, which works with either kind of store
fn ladr_with(adj: &Adjacency, scorer: &Scorer, seeds: &[u32], k: usize, mode: LadrMode, st: &mut dyn LadrStore) -> (Vec<(u32, f32)>, u64, u64) {
    let top_of = |st: &dyn LadrStore, n: usize| {
        let mut top = TopK::new(n);
        for (d, v) in st.scored() {
            top.push(d, v);
        }
        top.into_sorted()
    };
    for &s in seeds {
        st.score(s, scorer);
    }
    let mut expanded = 0u64;
    match mode {
        LadrMode::Proactive => {
            for &s in seeds {
                if st.expand(s) {
                    expanded += 1;
                    for &n in &adj.0[s as usize] {
                        st.score(n, scorer);
                    }
                }
            }
        }
        LadrMode::Adaptive { c } => loop {
            let todo: Vec<u32> = top_of(st, c).into_iter().map(|h| h.0).collect();
            let mut any = false;
            for d in todo {
                if st.expand(d) {
                    any = true;
                    expanded += 1;
                    for &n in &adj.0[d as usize] {
                        st.score(n, scorer);
                    }
                }
            }
            if !any {
                break;
            }
        },
    }
    let n_scored = st.scored().len() as u64;
    (top_of(st, k), n_scored, expanded)
}

// LADR style search from the seed documents using the same scorer as the graph search
// When stamps is true it uses the reusable stamp arrays instead of a hash map and hash set
// It gives back the top k, how many documents were scored and how many were expanded
pub fn ladr(adj: &Adjacency, scorer: &Scorer, q: &[Entry], seeds: &[u32], k: usize, mode: LadrMode, stamps: bool) -> (Vec<(u32, f32)>, u64, u64) {
    scorer.prepare(q);
    if stamps {
        LADR_STAMPS.with(|s| {
            let mut s = s.borrow_mut();
            s.reset(scorer.docs().nrow());
            ladr_with(adj, scorer, seeds, k, mode, &mut *s)
        })
    } else {
        ladr_with(adj, scorer, seeds, k, mode, &mut HashStore(HashMap::with_capacity(4096), HashSet::new()))
    }
}

// A copy of the distance shares the same scorer but starts with a fresh call counter
impl Clone for SparseDist {
    fn clone(&self) -> Self {
        SparseDist { kind: self.kind, calls: AtomicU64::new(0), scorer: self.scorer.clone() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Make a small matrix from a list of rows
    fn csr(rows: &[&[(u32, f32)]]) -> Csr {
        let mut indptr = vec![0];
        let mut entries = vec![];
        for r in rows {
            entries.extend(r.iter().map(|&(term, weight)| Entry { term, weight }));
            indptr.push(entries.len());
        }
        Csr { ncol: 10, indptr, entries }
    }

    // A random set of documents with lengths from 5 to 41 words on purpose, which is uneven like SPLADE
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

    // Find recall at 10 against scoring everything, and also check that every score that comes back is the real SPLADE score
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

    // The dot graph should find most neighbours and give the same results after saving and loading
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

    // L2 gives the right scores but builds a worse graph than dot
    #[test]
    fn l2_scores_are_exact_but_graph_is_worse() {
        let (docs, qs) = random_corpus();
        let p = Params { m: 16, ef_construction: 100 };
        let gd = build(p, SparseDist::dot(Arc::new(docs.clone()), &[&qs]));
        let gl = build(p, SparseDist::l2(&docs));
        let (rd, rl) = (recall(&gd, &docs, &qs, 100), recall(&gl, &docs, &qs, 100));
        // The extra word swamps the distances between documents, as explained at the top of this file
        assert!(rl < rd, "l2 {rl} vs dot {rd}");
        let dir = std::env::temp_dir().join("hgs_hnsw_test");
        save(&gl, &dir, "l2").unwrap();
        assert_eq!(recall(&load(&dir, "l2", Arc::new(docs.clone())).unwrap(), &docs, &qs, 100), rl);
    }

    // The seeded search should really start from the seeds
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
            // Seeding with the exact answers has to give them back, even with a tiny search width
            let r = search_from_seeds(&g, &table, q, &top, 10, 10);
            assert_eq!(r.hits.iter().map(|h| h.0).collect::<Vec<_>>(), top);
            // Good seeds should beat the plain search at the same small search width
            let few: Vec<u32> = top[..3].to_vec();
            seeded += search_from_seeds(&g, &table, q, &few, 10, 10).hits.iter().filter(|h| top.contains(&h.0)).count();
            plain += search(&g, q, 10, 10).hits.iter().filter(|h| top.contains(&h.0)).count();
            // With no seeds it should be the same as the plain search
            assert_eq!(search_from_seeds(&g, &table, q, &[], 10, 40).hits, search(&g, q, 10, 40).hits);
        }
        assert!(seeded >= plain, "seeded {seeded} vs plain {plain}");
    }

    // LADR should find the top documents starting from decent seeds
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
            // The seeds are decent but not perfect
            let seeds: Vec<u32> = exact[5..15].iter().map(|e| e.0).collect();
            let sc = &g.get_distance().scorer;
            let (p, np, _) = ladr(&adj, sc, q, &seeds, 10, LadrMode::Proactive, false);
            let (a, na, ea) = ladr(&adj, sc, q, &seeds, 10, LadrMode::Adaptive { c: 10 }, false);
            // The stamp arrays should give the same answer as the hash map and hash set
            assert_eq!(ladr(&adj, sc, q, &seeds, 10, LadrMode::Adaptive { c: 10 }, true).0, a);
            assert_eq!(ladr(&adj, sc, q, &seeds, 10, LadrMode::Proactive, true).0, p);
            assert!(np >= seeds.len() as u64 && na >= np && ea >= 10);
            for h in p.iter().chain(&a) {
                assert!((h.1 - dot_merge(q, docs.row(h.0 as usize))).abs() < 1e-5);
            }
            pro += p.iter().filter(|h| top.contains(&h.0)).count();
            ada += a.iter().filter(|h| top.contains(&h.0)).count();
        }
        // The adaptive mode keeps expanding, so it should find at least as much as the proactive mode
        assert!(ada >= pro && pro > 100, "pro {pro} ada {ada}");
    }

    // Dense has to match merge since it adds up the same numbers, only in a different order which gives tiny float noise
    // Compact uses 8 bit weights so it is close but not the same
    // The fast visited set must not change the results
    #[test]
    fn score_modes_and_fast_visited_agree() {
        let (docs, qs) = random_corpus();
        let g = build(Params { m: 16, ef_construction: 100 }, SparseDist::dot(Arc::new(docs.clone()), &[&qs]));
        let sc = g.get_distance().scorer.clone();
        let table = SeedTable::new(&g);
        for qi in 0..qs.nrow() {
            let q = qs.row(qi);
            sc.set_mode(ScoreMode::Merge);
            set_fast_visited(false);
            let base = search(&g, q, 10, 40);
            let seeded = search_from_seeds(&g, &table, q, &[1, 2, 3], 10, 20);
            sc.prepare(q);
            let exact: Vec<f32> = (0..50).map(|d| sc.score(d)).collect();
            sc.set_mode(ScoreMode::Dense);
            sc.prepare(q);
            for d in 0..50 {
                assert!((sc.score(d) - exact[d as usize]).abs() < 1e-4);
            }
            let dense = search(&g, q, 10, 40);
            assert_eq!(dense.hits.iter().map(|h| h.0).collect::<Vec<_>>(), base.hits.iter().map(|h| h.0).collect::<Vec<_>>());
            set_fast_visited(true);
            let fast = search(&g, q, 10, 40);
            assert_eq!(fast.hits.iter().map(|h| h.0).collect::<Vec<_>>(), dense.hits.iter().map(|h| h.0).collect::<Vec<_>>());
            assert_eq!(fast.calls, dense.calls);
            let fast_seeded = search_from_seeds(&g, &table, q, &[1, 2, 3], 10, 20);
            assert_eq!(fast_seeded.hits.iter().map(|h| h.0).collect::<Vec<_>>(), seeded.hits.iter().map(|h| h.0).collect::<Vec<_>>());
            sc.set_mode(ScoreMode::Compact);
            sc.prepare(q);
            for d in 0..50 {
                assert!((sc.score(d) - exact[d as usize]).abs() < 0.02 * exact[d as usize].max(1.0));
            }
        }
        set_fast_visited(false);
        sc.set_mode(ScoreMode::Merge);
    }

    // C has to be bigger than every score so no distance is ever below zero
    #[test]
    fn c_bounds_every_score() {
        let docs = Arc::new(csr(&[&[(1, 3.0), (2, 4.0)], &[(1, 1.0)], &[(2, 2.0), (5, 2.0)]]));
        let qs = csr(&[&[(1, 2.0), (2, 9.0)]]);
        let d = SparseDist::dot(docs.clone(), &[&qs]);
        d.scorer.prepare(qs.row(0));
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
