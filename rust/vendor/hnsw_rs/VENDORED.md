# Vendored hnsw_rs 0.3.5

Copied from crates.io (MIT / Apache-2.0, licenses included). Local changes, all in `src/hnsw.rs`:

- `search_layer_multi`: layer-0 greedy search that starts from several entry points and counts hops
  (candidates expanded). The original `search_layer` starts from one point.
- `Hnsw::search_counted`: normal search (descend upper layers, then layer 0) that also returns hops.
- `Hnsw::search_from_points`: skip the upper layers and start layer 0 from given points (the hybrid's seeds).
- `Hnsw::points_by_origin`: table from external id (doc row) to graph point, used to turn seed doc ids into points.

Upstream also reloads every saved vector at one fixed length, which corrupts variable-length data;
we avoid that by storing only a doc id per node (see rust/graph).
