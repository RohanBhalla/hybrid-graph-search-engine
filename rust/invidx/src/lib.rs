//! Inverted index over SPLADE weights (ported from the pset2 engine).
//!
//! TODO
//! - quantize weights to integers, build blocked + compressed posting lists
//! - per-block max scores
//! - exhaustive DAAT, MaxScore, Block-Max WAND
//! - query word pruning: keep top-k words by weight
//! - seed step for the hybrid: top-t words -> top-s doc ids
