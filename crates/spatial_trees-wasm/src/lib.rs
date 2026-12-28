//! WebAssembly (`wasm-bindgen`) bindings for `spatial_trees-core`.
//!
//! Exposes every arena-allocated tree family (`KdTree`, `CoverTree`, `GreedyTree`, `SplitTree`,
//! `QuadTree`, `SegmentTree`, `IntervalTree`, `BTree`, `SpatialBTree`, `NNDescent`), the
//! Well-Separated Pair Decomposition (`Wspd`), Dual-Tree Borůvka MST, and planar Barnes-Hut /
//! Taylor FMM kernel sums using flat `Float64Array` / `Uint32Array` transfers with zero OS-thread,
//! filesystem, or `ndarray` dependencies.
//!
//! Each family is gated behind an independent Cargo feature (`kdtree`, `covertree`, `greedy-tree`,
//! `metric-trees`, `wspd`, `quadtree`, `kernels`, `segment-tree`, `btree`, `nndescent`, `mst`,
//! and `inspect`) so consumers can compile lean standalone WebAssembly submodules for bundler-level
//! tree shaking, or enable `full` (default) for the combined bundle.

use wasm_bindgen::prelude::*;

mod common;

#[cfg(feature = "btree")]
mod btree;
#[cfg(feature = "covertree")]
mod covertree;
#[cfg(feature = "greedy-tree")]
mod greedy_tree;
#[cfg(feature = "kdtree")]
mod kdtree;
#[cfg(feature = "mst")]
mod mst;
#[cfg(feature = "nndescent")]
mod nndescent;
#[cfg(feature = "quadtree")]
mod quadtree;
#[cfg(feature = "segment-tree")]
mod segment_tree;
#[cfg(feature = "wspd")]
mod wspd;

#[cfg(feature = "btree")]
pub use btree::{BTree, SpatialBTree, hilbert_encode_2d, morton_encode_2d};
#[cfg(any(
    feature = "kdtree",
    feature = "covertree",
    feature = "greedy-tree",
    feature = "wspd",
    feature = "quadtree",
    feature = "nndescent",
    feature = "mst"
))]
pub use common::*;
#[cfg(feature = "covertree")]
pub use covertree::CoverTree;
#[cfg(all(feature = "covertree", feature = "inspect"))]
pub use covertree::WasmCoverStructure;
#[cfg(feature = "greedy-tree")]
pub use greedy_tree::GreedyTree;
#[cfg(all(feature = "greedy-tree", feature = "inspect"))]
pub use greedy_tree::WasmGreedyStructure;
#[cfg(feature = "kdtree")]
pub use kdtree::KdTree;
#[cfg(all(feature = "kdtree", feature = "inspect"))]
pub use kdtree::WasmKdStructure;
#[cfg(feature = "mst")]
pub use mst::{WasmMrMstResult, mst, mst_mutual_reachability, prim_mst};
#[cfg(feature = "nndescent")]
pub use nndescent::NNDescent;
#[cfg(feature = "quadtree")]
pub use quadtree::QuadTree;
#[cfg(all(feature = "quadtree", feature = "inspect"))]
pub use quadtree::WasmQuadStructure;
#[cfg(feature = "kernels")]
pub use quadtree::{WasmBarnesHutResult, WasmDualKernelResult};
#[cfg(feature = "segment-tree")]
pub use segment_tree::{IntervalTree, SegmentTree, union_area_2d, union_perimeter_2d};
#[cfg(feature = "wspd")]
pub use wspd::{SplitTree, WasmClosestPairsResult, WasmDiameterResult, WasmSpannerResult, Wspd};
#[cfg(all(feature = "wspd", feature = "inspect"))]
pub use wspd::{WasmPairGeometry, WasmSplitStructure};

/// Returns the crate semantic version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}
