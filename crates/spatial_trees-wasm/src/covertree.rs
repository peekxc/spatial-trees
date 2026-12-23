//! WebAssembly bindings for [`spatial_trees_core::CoverTree`].

use spatial_trees_core::{CoverMetric, CoverTree as CoreCoverTree, MetricTree, Precomputed};
use wasm_bindgen::prelude::*;

use crate::common::{
    flat_2d, impl_tree_meta, impl_tree_mst, impl_tree_queries, parse_general_metric, to_js_err,
};
#[cfg(feature = "inspect")]
use crate::common::{ids_to_i32, wasm_vec_getters};

/// Flat structural snapshot of a `CoverTree` for interactive canvas rendering.
#[cfg(feature = "inspect")]
#[wasm_bindgen]
pub struct WasmCoverStructure {
    #[wasm_bindgen(readonly)]
    pub n_nodes: usize,
    #[wasm_bindgen(readonly)]
    pub base: f64,
    point_ids: Vec<u32>,
    parent: Vec<i32>,
    level: Vec<i32>,
    max_dist: Vec<f64>,
    counts: Vec<u32>,
}

#[cfg(feature = "inspect")]
wasm_vec_getters!(WasmCoverStructure {
    point_ids: u32,
    parent: i32,
    level: i32,
    max_dist: f64,
    counts: u32,
});

/// Dynamic simplified nearest-ancestor cover tree over arbitrary metric spaces.
#[wasm_bindgen]
pub struct CoverTree {
    inner: CoreCoverTree,
}

impl_tree_meta!(CoverTree, num_logical_nodes);
impl_tree_queries!(CoverTree, query_knn_approx_flat);
impl_tree_mst!(CoverTree);

#[wasm_bindgen]
impl CoverTree {
    /// Builds a `CoverTree` from flat row-major `(n * dim)` coordinates.
    #[wasm_bindgen(constructor)]
    pub fn new(
        points: &[f64],
        dim: usize,
        metric: Option<String>,
        p: Option<f64>,
        base: Option<f64>,
    ) -> Result<Self, JsError> {
        let mat = flat_2d(points, dim)?;
        let gm = parse_general_metric(metric.as_deref().unwrap_or("euclidean"), p)?;
        let inner = CoreCoverTree::build_flat(mat, CoverMetric::from(gm), base.unwrap_or(1.3))
            .map_err(to_js_err)?;
        Ok(Self { inner })
    }

    /// Builds a `CoverTree` from a flat row-major `n * n` symmetric distance matrix.
    pub fn from_square(matrix: &[f64], n: usize, base: Option<f64>) -> Result<Self, JsError> {
        let pre = Precomputed::from_square(n, matrix).map_err(to_js_err)?;
        let inner = CoreCoverTree::from_precomputed(pre, base.unwrap_or(1.3)).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn root_radius(&self) -> f64 {
        self.inner.root_radius()
    }

    /// Inserts flat row-major coordinates and returns their assigned point IDs.
    pub fn insert(&mut self, points: &[f64]) -> Result<Vec<u32>, JsError> {
        let mat = flat_2d(points, self.inner.dim())?;
        self.inner.insert_flat(mat).map_err(to_js_err)
    }

    /// Removes the given caller point IDs.
    pub fn remove(&mut self, indices: &[u32]) -> Result<(), JsError> {
        self.inner.remove(indices).map_err(to_js_err)
    }

    /// Rebuilds the flat read-only arena contiguously.
    pub fn compact(&mut self) {
        self.inner.compact();
    }

    /// Returns a flat structural snapshot of the cover-tree hierarchy.
    #[cfg(feature = "inspect")]
    pub fn structure_flat(&self) -> WasmCoverStructure {
        let s = self.inner.structure();
        WasmCoverStructure {
            n_nodes: s.n_nodes,
            base: s.base,
            point_ids: s.point_ids,
            parent: ids_to_i32(&s.parent),
            level: s.level,
            max_dist: s.max_dist,
            counts: s.counts,
        }
    }
}
