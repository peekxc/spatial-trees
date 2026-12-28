# Changelog

All notable changes to `spatial-trees` will be documented in this file.

## [0.1.0] - Unreleased

### Added
- Pure-Rust (`spatial_trees-core`), Python (`spatial-trees`), and tree-shakable WebAssembly (`packages/spatial_trees`) implementations of:
  - Spatial and metric trees: `KdTree` (with `copy_data=False` zero-copy borrowing, sliding-midpoint/median splits, vEB/BFS compaction, and compact-kernel ball means/sums), `CoverTree` (dynamic insert/remove, DFS/BFS/vEB compaction), `GreedyTree` (Gonzalez/Clarkson/FVM builders, approximate permutations), `SplitTree` (fair splits), `QuadTree` (exact 2D queries, order-0/2 Barnes–Hut, and dual-tree Taylor FMM across 8 kernels).
  - Ordered and interval trees: `BTree` (order statistics), `SpatialBTree` (2D Morton dynamic range index with free-list slot reuse), `SegmentTree` (Lee elementary intervals, lazy range ops, Klee 2D sweep-line area/perimeter), and `IntervalTree`.
  - Geometric algorithms: generic dual-tree traversals (`dual_knn`, `dual_radius_graph`, `dual_kernel_sum`), exact and approximate `Wspd` (`closest_pair`, `k_closest_pairs`, `t_spanner`, `approx_diameter`, `approx_mst`), exact metric `mst` (Dual-Tree Borůvka + matrix-free Prim + mutual reachability), `NNDescent`, and 11 built-in coordinate metrics plus precomputed distance matrices.
  - Pickle/deepcopy support (`__getstate__`/`__setstate__`) across all tree and index wrappers, optional Rayon parallelism (`--features parallel`), isolated `spatial_trees.display` SVG/HTML rendering subpackage, and automated Node ESM WASM smoke tests.
