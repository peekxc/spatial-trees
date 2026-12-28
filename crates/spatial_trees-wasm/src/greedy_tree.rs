//! WebAssembly bindings for [`spatial_trees_core::GreedyTree`].

use spatial_trees_core::{GreedyTree as CoreGreedyTree, MetricTree, TreeLayout};
use wasm_bindgen::prelude::*;

use crate::common::{
    flat_2d, impl_tree_meta, impl_tree_mst, impl_tree_queries, parse_general_metric, to_js_err,
};
#[cfg(feature = "inspect")]
use crate::common::{ids_to_i32, wasm_vec_getters};

/// Flat structural snapshot of a `GreedyTree` permutation and insertion radii.
#[cfg(feature = "inspect")]
#[wasm_bindgen]
pub struct WasmGreedyStructure {
    order: Vec<u32>,
    predecessors: Vec<i32>,
    radii: Vec<f64>,
}

#[cfg(feature = "inspect")]
#[wasm_bindgen]
impl WasmGreedyStructure {
    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.order.len()
    }
}

#[cfg(feature = "inspect")]
wasm_vec_getters!(WasmGreedyStructure {
    order: u32,
    predecessors: i32,
    radii: f64,
});

/// Binary hereditary greedy ball tree over arbitrary metric spaces.
#[wasm_bindgen]
pub struct GreedyTree {
    inner: CoreGreedyTree,
}

impl_tree_meta!(GreedyTree, num_nodes);
impl_tree_queries!(GreedyTree, query_knn_flat);
impl_tree_mst!(GreedyTree);

#[wasm_bindgen]
impl GreedyTree {
    #[wasm_bindgen(constructor)]
    pub fn new(
        points: &[f64],
        dim: usize,
        metric: Option<String>,
        p: Option<f64>,
        start: Option<usize>,
    ) -> Result<Self, JsError> {
        let mat = flat_2d(points, dim)?;
        let gm = parse_general_metric(metric.as_deref().unwrap_or("euclidean"), p)?;
        let inner = CoreGreedyTree::build_flat(mat, gm, start.unwrap_or(0)).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    pub fn compact(&mut self, layout: &str) -> Result<(), JsError> {
        let lay = TreeLayout::from_name(layout).map_err(to_js_err)?;
        self.inner.compact(lay);
        Ok(())
    }

    /// Returns the first `k` landmarks of the greedy permutation.
    pub fn prefix_net(&self, k: usize) -> Vec<u32> {
        self.inner.prefix_net(k).to_vec()
    }

    /// Returns a nested metric $r$-net at scale `radius`.
    pub fn net_at_radius(&self, radius: f64) -> Result<Vec<u32>, JsError> {
        if !radius.is_finite() || radius < 0.0 {
            return Err(JsError::new("radius must be finite and non-negative"));
        }
        Ok(self.inner.net_at_radius(radius).to_vec())
    }

    /// Returns the greedy permutation order, predecessors, and insertion radii.
    #[cfg(feature = "inspect")]
    pub fn structure_flat(&self) -> WasmGreedyStructure {
        let s = self.inner.structure();
        WasmGreedyStructure {
            order: s.permutation,
            predecessors: ids_to_i32(&s.predecessors),
            radii: s.insertion_radii,
        }
    }
}
