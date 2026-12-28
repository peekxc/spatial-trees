//! WebAssembly bindings for [`spatial_trees_core::NNDescent`].

use spatial_trees_core::{NNDescent as CoreNNDescent, NNDescentConfig};
use wasm_bindgen::prelude::*;

use crate::common::{WasmKnnResult, flat_2d, parse_general_metric, to_js_err, wrap_knn};

/// Approximate nearest-neighbor graph and query index built via NN-Descent and RP-tree forests.
#[wasm_bindgen]
pub struct NNDescent {
    inner: CoreNNDescent,
}

#[wasm_bindgen]
impl NNDescent {
    /// Builds an NN-Descent index from flat row-major `points` of length `n * dim`.
    #[wasm_bindgen(constructor)]
    pub fn new(
        points: &[f64],
        dim: usize,
        n_neighbors: Option<usize>,
        metric: Option<String>,
        p: Option<f64>,
        seed: Option<u64>,
    ) -> Result<Self, JsError> {
        let mat = flat_2d(points, dim)?;
        let gm = parse_general_metric(metric.as_deref().unwrap_or("euclidean"), p)?;
        let cfg = NNDescentConfig {
            n_neighbors: n_neighbors.unwrap_or(15),
            seed: seed.unwrap_or(42),
            ..NNDescentConfig::default()
        };
        let inner = CoreNNDescent::build_flat(mat, gm, cfg).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.inner.num_points()
    }

    #[wasm_bindgen(getter)]
    pub fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[wasm_bindgen(getter)]
    pub fn n_neighbors(&self) -> usize {
        self.inner.n_neighbors()
    }

    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> u32 {
        self.inner.stats().iterations
    }

    #[wasm_bindgen(getter)]
    pub fn distance_evals(&self) -> f64 {
        self.inner.stats().distance_evals as f64
    }

    /// Returns the built approximate non-self $k$-NN graph over the indexed points.
    pub fn neighbor_graph(&self) -> WasmKnnResult {
        wrap_knn(self.inner.neighbor_graph())
    }

    /// Answers approximate $k$-NN queries for flat `queries` via greedy beam search.
    pub fn query_knn(
        &self,
        queries: &[f64],
        k: usize,
        epsilon: Option<f64>,
    ) -> Result<WasmKnnResult, JsError> {
        let mat = flat_2d(queries, self.inner.dim())?;
        let res = self
            .inner
            .query_knn_flat(mat, k, epsilon.unwrap_or(0.1))
            .map_err(to_js_err)?;
        Ok(wrap_knn(res))
    }
}
