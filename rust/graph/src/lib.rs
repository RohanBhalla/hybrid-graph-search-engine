//! Graph search over SPLADE vectors with hnsw_rs.
//!
//! hnsw_rs needs distances >= 0, so we use `C - dot` with `C` above the
//! largest possible score. Ranking is unchanged.
//!
//! TODO
//! - local copy of hnsw_rs with `search_from_seeds(query, seeds, ef)` on layer 0
//! - LADR-style variant: flat k-NN graph + neighbour expansion

use hgs_core::{dot_merge, Entry};
use hnsw_rs::anndists::dist::distances::Distance;
use std::sync::atomic::{AtomicU64, Ordering};

/// Sparse inner-product distance that also counts how often it is called.
pub struct SparseDot {
    pub c: f32,
    pub calls: AtomicU64,
}

impl SparseDot {
    pub fn new(c: f32) -> Self {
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
        (self.c - dot_merge(a, b)).max(0.0)
    }
}
