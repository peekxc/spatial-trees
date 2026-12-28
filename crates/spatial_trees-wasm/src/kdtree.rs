//! WebAssembly bindings for [`spatial_trees_core::KdTree`].

use spatial_trees_core::{
    CompactKernel, KdTree as CoreKdTree, LpMetric, MetricTree, SplitRule, TreeLayout,
};
use wasm_bindgen::prelude::*;

use crate::common::{
    flat_2d, impl_tree_meta, impl_tree_mst, impl_tree_queries, parse_lp_metric, to_js_err,
};
#[cfg(feature = "inspect")]
use crate::common::{ids_to_i32, wasm_vec_getters};

/// Flat structural snapshot of a `KdTree` for interactive canvas rendering.
#[cfg(feature = "inspect")]
#[wasm_bindgen]
pub struct WasmKdStructure {
    #[wasm_bindgen(readonly)]
    pub n_nodes: usize,
    #[wasm_bindgen(readonly)]
    pub dim: usize,
    split_dim: Vec<i32>,
    split_val: Vec<f64>,
    depths: Vec<u32>,
    aabb_mins: Vec<f64>,
    aabb_maxs: Vec<f64>,
}

#[cfg(feature = "inspect")]
wasm_vec_getters!(WasmKdStructure {
    split_dim: i32,
    split_val: f64,
    depths: u32,
    aabb_mins: f64,
    aabb_maxs: f64,
});

/// Arena-allocated $k$-d tree supporting $L_p$ metrics and vEB compaction.
#[wasm_bindgen]
pub struct KdTree {
    inner: CoreKdTree<LpMetric>,
}

impl_tree_meta!(KdTree, num_nodes);
impl_tree_queries!(KdTree, query_knn_approx_flat);
impl_tree_mst!(KdTree);

#[wasm_bindgen]
impl KdTree {
    /// Builds a `KdTree` from flat row-major `(n * dim)` coordinates.
    #[wasm_bindgen(constructor)]
    pub fn new(
        points: &[f64],
        dim: usize,
        metric: Option<String>,
        p: Option<f64>,
        leaf_size: Option<usize>,
        split_rule: Option<String>,
    ) -> Result<Self, JsError> {
        let mat = flat_2d(points, dim)?;
        let lp = parse_lp_metric(metric.as_deref().unwrap_or("euclidean"), p)?;
        let rule = SplitRule::from_name(split_rule.as_deref().unwrap_or("sliding_midpoint"))
            .map_err(to_js_err)?;
        let inner =
            CoreKdTree::build_flat(mat, lp, leaf_size.unwrap_or(16), rule).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    /// Reorders the arena into `"dfs"`, `"bfs"`, or `"veb"` layout.
    pub fn compact(&mut self, layout: &str) -> Result<(), JsError> {
        let lay = TreeLayout::from_name(layout).map_err(to_js_err)?;
        self.inner.compact(lay);
        Ok(())
    }

    /// Returns sorted point indices inside closed box `[low, high]`.
    pub fn query_box(&self, low: &[f64], high: &[f64]) -> Result<Vec<u32>, JsError> {
        self.inner.query_box(low, high).map_err(to_js_err)
    }

    /// Evaluates exact compactly supported radial kernel sums within closed radius `radius`.
    pub fn radius_kernel_sum(
        &self,
        queries: &[f64],
        radius: f64,
        kernel: Option<String>,
        weights: Option<Vec<f64>>,
    ) -> Result<Vec<f64>, JsError> {
        let mat = flat_2d(queries, self.inner.dim())?;
        let kern =
            CompactKernel::from_name(kernel.as_deref().unwrap_or("uniform")).map_err(to_js_err)?;
        self.inner
            .radius_kernel_sum_flat(mat, radius, kern, weights.as_deref())
            .map_err(to_js_err)
    }

    /// Returns a flat structural snapshot for canvas/SVG visualization.
    #[cfg(feature = "inspect")]
    pub fn structure_flat(&self) -> WasmKdStructure {
        let s = self.inner.structure();
        WasmKdStructure {
            n_nodes: s.n_nodes,
            dim: s.dim,
            split_dim: ids_to_i32(&s.split_dim),
            split_val: s.split_val,
            depths: s.depth,
            aabb_mins: s.aabb_mins,
            aabb_maxs: s.aabb_maxs,
        }
    }
}
