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
use std::sync::atomic::{AtomicU64, Ordering};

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

    #[test]
    fn smaller_distance_means_higher_score() {
        let d = SparseDot::with_c(100.0);
        let q = [Entry { term: 1, weight: 1.0 }];
        let hi = [Entry { term: 1, weight: 5.0 }];
        let lo = [Entry { term: 1, weight: 2.0 }];
        assert!(d.eval(&q, &hi) < d.eval(&q, &lo));
    }
}
