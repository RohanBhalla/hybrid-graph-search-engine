//! Shared pieces: sparse vectors, the Big-ANN CSR file format, dot products.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

/// One non-zero entry of a SPLADE vector. Serializable so hnsw_rs can save graphs.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Entry {
    pub term: u32,
    pub weight: f32,
}

/// Sparse matrix in CSR layout. Row i = document (or query) i.
///
/// File format (Big-ANN 2023 sparse track), little-endian:
/// `nrow: i64, ncol: i64, nnz: i64, indptr: [i64; nrow+1], indices: [i32; nnz], data: [f32; nnz]`
#[derive(Clone)]
pub struct Csr {
    pub ncol: usize,
    pub indptr: Vec<usize>,
    pub entries: Vec<Entry>,
}

impl Csr {
    pub fn nrow(&self) -> usize {
        self.indptr.len() - 1
    }

    /// Row `i` as a slice of (term, weight), sorted by term.
    pub fn row(&self, i: usize) -> &[Entry] {
        &self.entries[self.indptr[i]..self.indptr[i + 1]]
    }

    /// Reads straight into the final `entries` layout (term ids first, then weights filled in),
    /// so peak memory is about the size of the file, not twice it.
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
        let nrow = read_i64(&mut r)? as usize;
        let ncol = read_i64(&mut r)? as usize;
        let nnz = read_i64(&mut r)? as usize;
        let mut indptr = Vec::with_capacity(nrow + 1);
        read_chunks(&mut r, nrow + 1, 8, |b| indptr.push(i64::from_le_bytes(b.try_into().unwrap()) as usize))?;
        if indptr[nrow] != nnz {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "indptr does not end at nnz"));
        }
        let mut entries = Vec::with_capacity(nnz);
        read_chunks(&mut r, nnz, 4, |b| {
            entries.push(Entry { term: i32::from_le_bytes(b.try_into().unwrap()) as u32, weight: 0.0 })
        })?;
        let mut i = 0;
        read_chunks(&mut r, nnz, 4, |b| {
            entries[i].weight = f32::from_le_bytes(b.try_into().unwrap());
            i += 1;
        })?;
        let mut m = Csr { ncol, indptr, entries };
        m.sort_rows();
        Ok(m)
    }

    /// Largest L2 norm of any row. By Cauchy-Schwarz, a.b <= |a| |b|, so this bounds every score.
    pub fn max_norm(&self) -> f32 {
        (0..self.nrow())
            .map(|i| self.row(i).iter().map(|e| e.weight * e.weight).sum::<f32>().sqrt())
            .fold(0.0, f32::max)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        for v in [self.nrow(), self.ncol, self.entries.len()] {
            w.write_all(&(v as i64).to_le_bytes())?;
        }
        for &p in &self.indptr {
            w.write_all(&(p as i64).to_le_bytes())?;
        }
        for e in &self.entries {
            w.write_all(&(e.term as i32).to_le_bytes())?;
        }
        for e in &self.entries {
            w.write_all(&e.weight.to_le_bytes())?;
        }
        w.flush()
    }

    fn sort_rows(&mut self) {
        for i in 0..self.nrow() {
            let (a, b) = (self.indptr[i], self.indptr[i + 1]);
            self.entries[a..b].sort_unstable_by_key(|e| e.term);
        }
    }
}

/// Read `count` fixed-size items in 4 MB blocks and hand each item's bytes to `f`.
fn read_chunks(r: &mut impl Read, count: usize, size: usize, mut f: impl FnMut(&[u8])) -> io::Result<()> {
    let per_block = (4 << 20) / size;
    let mut buf = vec![0u8; per_block * size];
    let mut left = count;
    while left > 0 {
        let n = left.min(per_block);
        r.read_exact(&mut buf[..n * size])?;
        buf[..n * size].chunks_exact(size).for_each(&mut f);
        left -= n;
    }
    Ok(())
}

fn read_i64(r: &mut impl Read) -> io::Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

/// Dot product of two term-sorted sparse vectors (merge walk).
pub fn dot_merge(a: &[Entry], b: &[Entry]) -> f32 {
    let (mut i, mut j, mut s) = (0, 0, 0.0f32);
    while i < a.len() && j < b.len() {
        match a[i].term.cmp(&b[j].term) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                s += a[i].weight * b[j].weight;
                i += 1;
                j += 1;
            }
        }
    }
    s
}

/// Query loaded into a dense array, so scoring a doc is one lookup per doc term.
pub struct DenseQuery {
    weights: Vec<f32>,
    terms: Vec<u32>,
}

impl DenseQuery {
    pub fn new(ncol: usize) -> Self {
        DenseQuery { weights: vec![0.0; ncol], terms: Vec::new() }
    }

    pub fn load(&mut self, q: &[Entry]) {
        for &t in &self.terms {
            self.weights[t as usize] = 0.0;
        }
        self.terms.clear();
        for e in q {
            self.weights[e.term as usize] = e.weight;
            self.terms.push(e.term);
        }
    }

    pub fn dot(&self, doc: &[Entry]) -> f32 {
        doc.iter().map(|e| self.weights[e.term as usize] * e.weight).sum()
    }
}

/// The n highest-weight terms of a query (query word pruning; also the hybrid's seed words).
/// Returned sorted by term id, like every other vector here.
pub fn top_terms(q: &[Entry], n: usize) -> Vec<Entry> {
    let mut v = q.to_vec();
    if n < v.len() {
        v.sort_by(|a, b| b.weight.total_cmp(&a.weight).then(a.term.cmp(&b.term)));
        v.truncate(n);
        v.sort_unstable_by_key(|e| e.term);
    }
    v
}

/// Keeps the k highest-scoring docs seen so far (min-heap on score).
pub struct TopK {
    k: usize,
    heap: std::collections::BinaryHeap<std::cmp::Reverse<(OrdF32, u32)>>,
}

#[derive(PartialEq, PartialOrd, Clone, Copy)]
struct OrdF32(f32);
impl Eq for OrdF32 {}
impl Ord for OrdF32 {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0)
    }
}

impl TopK {
    pub fn new(k: usize) -> Self {
        TopK { k, heap: std::collections::BinaryHeap::with_capacity(k + 1) }
    }

    /// Score a doc must beat to get in (0 until the heap is full).
    #[inline]
    pub fn threshold(&self) -> f32 {
        if self.heap.len() < self.k { 0.0 } else { self.heap.peek().unwrap().0 .0 .0 }
    }

    /// Returns true if the doc was kept.
    #[inline]
    pub fn push(&mut self, doc: u32, score: f32) -> bool {
        if self.heap.len() < self.k {
            self.heap.push(std::cmp::Reverse((OrdF32(score), doc)));
            true
        } else if score > self.threshold() {
            self.heap.pop();
            self.heap.push(std::cmp::Reverse((OrdF32(score), doc)));
            true
        } else {
            false
        }
    }

    /// Best first.
    pub fn into_sorted(self) -> Vec<(u32, f32)> {
        let mut v: Vec<(u32, f32)> = self.heap.into_iter().map(|std::cmp::Reverse((s, d))| (d, s.0)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    }
}

/// Per-query counters, written as one JSON line per query.
#[derive(Default, Clone, Debug)]
pub struct QueryStats {
    pub micros: u64,
    pub docs_scored: u64,
    pub postings_read: u64,
    pub hops: u64,
    /// Hybrid only: time and docs scored in the seed step (already included in micros / docs_scored).
    pub seed_micros: u64,
    pub seed_docs: u64,
}

impl QueryStats {
    pub fn to_json(&self, qid: &str) -> String {
        format!(
            "{{\"qid\":\"{}\",\"us\":{},\"docs_scored\":{},\"postings\":{},\"hops\":{},\"seed_us\":{},\"seed_docs\":{}}}",
            qid, self.micros, self.docs_scored, self.postings_read, self.hops, self.seed_micros, self.seed_docs
        )
    }
}

/// Write one query's results as TREC run lines: `qid Q0 docid rank score tag`.
pub fn write_trec(w: &mut impl Write, qid: &str, hits: &[(String, f32)], tag: &str) -> io::Result<()> {
    for (rank, (docid, score)) in hits.iter().enumerate() {
        writeln!(w, "{} Q0 {} {} {:.6} {}", qid, docid, rank + 1, score, tag)?;
    }
    Ok(())
}

/// Read one id per line (row i of a CSR file -> external id).
pub fn read_ids(path: impl AsRef<Path>) -> io::Result<Vec<String>> {
    Ok(std::fs::read_to_string(path)?.lines().map(|s| s.trim().to_string()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(p: &[(u32, f32)]) -> Vec<Entry> {
        p.iter().map(|&(term, weight)| Entry { term, weight }).collect()
    }

    #[test]
    fn dots_agree() {
        let a = v(&[(1, 2.0), (5, 1.0), (9, 0.5)]);
        let b = v(&[(0, 3.0), (5, 4.0), (9, 2.0)]);
        assert_eq!(dot_merge(&a, &b), 5.0);
        let mut q = DenseQuery::new(10);
        q.load(&a);
        assert_eq!(q.dot(&b), 5.0);
    }

    #[test]
    fn csr_round_trip() {
        let m = Csr { ncol: 10, indptr: vec![0, 2, 3], entries: v(&[(1, 1.0), (4, 2.0), (7, 3.0)]) };
        let p = std::env::temp_dir().join("hgs_csr_test.csr");
        m.save(&p).unwrap();
        let m2 = Csr::load(&p).unwrap();
        assert_eq!(m2.nrow(), 2);
        assert_eq!(m2.row(0), m.row(0));
        assert_eq!(m2.row(1), m.row(1));
    }
}
