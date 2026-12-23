//! Shared error conversion, flat-slice matrix helpers, and canonical result wrappers.

use spatial_trees_core::{FlatMatrix, GeneralMetric, LpMetric, NULL_NODE, TreeError};
use wasm_bindgen::prelude::*;

#[allow(dead_code)]
pub(crate) fn to_js_err(err: TreeError) -> JsError {
    JsError::new(&err.to_string())
}

#[allow(dead_code)]
pub(crate) fn flat_2d(flat: &[f64], dim: usize) -> Result<FlatMatrix<'_>, JsError> {
    FlatMatrix::from_slice(flat, dim).map_err(to_js_err)
}

#[allow(dead_code)]
pub(crate) fn flat_chunks<'a, const N: usize>(
    flat: &'a [f64],
    msg: &str,
) -> Result<&'a [[f64; N]], JsError> {
    let (chunks, rem) = flat.as_chunks::<N>();
    if !rem.is_empty() {
        return Err(JsError::new(msg));
    }
    Ok(chunks)
}

#[allow(dead_code)]
pub(crate) fn parse_general_metric(metric: &str, p: Option<f64>) -> Result<GeneralMetric, JsError> {
    GeneralMetric::from_spec(metric, p).map_err(to_js_err)
}

#[allow(dead_code)]
pub(crate) fn parse_lp_metric(metric: &str, p: Option<f64>) -> Result<LpMetric, JsError> {
    LpMetric::from_spec(metric, p).map_err(to_js_err)
}

#[allow(dead_code)]
pub(crate) fn ids_to_i32(ids: &[u32]) -> Vec<i32> {
    ids.iter()
        .map(|&id| if id == NULL_NODE { -1 } else { id as i32 })
        .collect()
}

#[allow(dead_code)]
pub(crate) fn usize_to_u32(vals: Vec<usize>) -> Vec<u32> {
    vals.into_iter().map(|v| v as u32).collect()
}

/// Emits cloned `Vec<T>` accessors on a `#[wasm_bindgen]` wrapper struct.
#[allow(unused_macros)]
macro_rules! wasm_vec_getters {
    ($ty:ident { $( $(#[$meta:meta])* $field:ident : $elem:ty ),* $(,)? }) => {
        #[wasm_bindgen]
        impl $ty {
            $(
                $(#[$meta])*
                pub fn $field(&self) -> Vec<$elem> {
                    self.$field.clone()
                }
            )*
        }
    };
}
#[allow(unused_imports)]
pub(crate) use wasm_vec_getters;

/// Emits standard `n_points`, `dim`, `n_nodes`, and `height` getters on a spatial tree wrapper.
#[allow(unused_macros)]
macro_rules! impl_tree_meta {
    ($ty:ident, $nodes_fn:ident) => {
        #[wasm_bindgen]
        impl $ty {
            #[wasm_bindgen(getter)]
            pub fn n_points(&self) -> usize {
                self.inner.num_points()
            }

            #[wasm_bindgen(getter)]
            pub fn dim(&self) -> usize {
                self.inner.dim()
            }

            #[wasm_bindgen(getter)]
            pub fn n_nodes(&self) -> usize {
                self.inner.$nodes_fn()
            }

            #[wasm_bindgen(getter)]
            pub fn height(&self) -> u32 {
                self.inner.height()
            }
        }
    };
}
#[allow(unused_imports)]
pub(crate) use impl_tree_meta;

/// Emits `query_knn`, `query_radius`, and `count_radius` methods on a flat-matrix tree wrapper.
#[allow(unused_macros)]
macro_rules! impl_tree_queries {
    ($ty:ident, $knn_fn:ident) => {
        #[wasm_bindgen]
        impl $ty {
            /// Exact or $(1 + \varepsilon)$-approximate $k$-NN query.
            pub fn query_knn(
                &self,
                queries: &[f64],
                k: usize,
                eps: Option<f64>,
            ) -> Result<crate::common::WasmKnnResult, JsError> {
                let mat = crate::common::flat_2d(queries, self.inner.dim())?;
                let res = self
                    .inner
                    .$knn_fn(mat, k, eps.unwrap_or(0.0))
                    .map_err(crate::common::to_js_err)?;
                Ok(crate::common::wrap_knn(res))
            }

            /// Fixed-radius query returning a CSR graph.
            pub fn query_radius(
                &self,
                queries: &[f64],
                radius: f64,
            ) -> Result<crate::common::WasmRadiusGraph, JsError> {
                let mat = crate::common::flat_2d(queries, self.inner.dim())?;
                Ok(crate::common::wrap_csr(
                    self.inner
                        .query_radius_flat(mat, radius)
                        .map_err(crate::common::to_js_err)?,
                ))
            }

            /// Counts reference points within closed ball `radius` per query row.
            pub fn count_radius(&self, queries: &[f64], radius: f64) -> Result<Vec<u32>, JsError> {
                let mat = crate::common::flat_2d(queries, self.inner.dim())?;
                let counts = self
                    .inner
                    .count_radius_flat(mat, radius)
                    .map_err(crate::common::to_js_err)?;
                Ok(crate::common::usize_to_u32(counts))
            }
        }
    };
}
#[allow(unused_imports)]
pub(crate) use impl_tree_queries;

/// Emits a feature-gated `mst` method calling `dual_tree_mst_dfs`.
#[allow(unused_macros)]
macro_rules! impl_tree_mst {
    ($ty:ident) => {
        impl_tree_mst!(@emit $ty, |this| &this.inner);
    };
    ($ty:ident, deref) => {
        impl_tree_mst!(@emit $ty, |this| this.inner.as_ref());
    };
    (@emit $ty:ident, |$this:ident| $inner:expr) => {
        #[cfg(feature = "mst")]
        #[wasm_bindgen]
        impl $ty {
            /// Exact minimum spanning tree via Dual-Tree Borůvka.
            pub fn mst(&self) -> Result<crate::common::WasmMstResult, JsError> {
                let $this = self;
                let res = spatial_trees_core::dual_tree_mst_dfs($inner)
                    .map_err(crate::common::to_js_err)?;
                Ok(crate::common::wrap_mst(res))
            }
        }
    };
}
#[allow(unused_imports)]
pub(crate) use impl_tree_mst;

// ---------------------------------------------------------------------------
// Shared Result Types
// ---------------------------------------------------------------------------

#[cfg(any(
    feature = "kdtree",
    feature = "covertree",
    feature = "greedy-tree",
    feature = "wspd",
    feature = "quadtree",
    feature = "nndescent"
))]
mod knn_result {
    use super::*;

    /// Fixed-neighborhood $k$-NN result storing row-major `indices` and `distances`.
    #[wasm_bindgen]
    pub struct WasmKnnResult {
        /// Number of query rows.
        #[wasm_bindgen(readonly)]
        pub n_queries: usize,
        /// Number of neighbors returned per query row.
        #[wasm_bindgen(readonly)]
        pub k: usize,
        indices: Vec<u32>,
        distances: Vec<f64>,
    }

    wasm_vec_getters!(WasmKnnResult {
        /// Flat row-major `(n_queries * k)` neighbor indices (`Uint32Array`).
        indices: u32,
        /// Flat row-major `(n_queries * k)` neighbor distances (`Float64Array`).
        distances: f64,
    });

    pub(crate) fn wrap_knn(res: spatial_trees_core::KnnResult) -> WasmKnnResult {
        WasmKnnResult {
            n_queries: res.num_queries,
            k: res.k,
            indices: res.indices,
            distances: res.distances,
        }
    }
}
#[cfg(any(
    feature = "kdtree",
    feature = "covertree",
    feature = "greedy-tree",
    feature = "wspd",
    feature = "quadtree",
    feature = "nndescent"
))]
pub use knn_result::WasmKnnResult;
#[cfg(any(
    feature = "kdtree",
    feature = "covertree",
    feature = "greedy-tree",
    feature = "wspd",
    feature = "quadtree",
    feature = "nndescent"
))]
pub(crate) use knn_result::wrap_knn;

#[cfg(any(
    feature = "kdtree",
    feature = "covertree",
    feature = "greedy-tree",
    feature = "wspd",
    feature = "quadtree"
))]
mod radius_graph {
    use super::*;

    /// Compressed sparse row (CSR) radius-neighbor graph.
    #[wasm_bindgen]
    pub struct WasmRadiusGraph {
        indptr: Vec<u32>,
        indices: Vec<u32>,
        data: Vec<f64>,
    }

    #[wasm_bindgen]
    impl WasmRadiusGraph {
        /// Number of query rows.
        #[wasm_bindgen(getter)]
        pub fn n_rows(&self) -> usize {
            self.indptr.len().saturating_sub(1)
        }

        /// Total number of stored neighbor pairs.
        #[wasm_bindgen(getter)]
        pub fn nnz(&self) -> usize {
            self.indices.len()
        }
    }

    wasm_vec_getters!(WasmRadiusGraph {
        /// Row offset array of length `n_rows + 1`.
        indptr: u32,
        /// Flat neighbor index array of length `nnz`.
        indices: u32,
        /// Flat neighbor distance array of length `nnz`.
        data: f64,
    });

    pub(crate) fn wrap_csr(csr: spatial_trees_core::CsrGraph) -> WasmRadiusGraph {
        WasmRadiusGraph {
            indptr: usize_to_u32(csr.indptr),
            indices: csr.indices,
            data: csr.data,
        }
    }
}
#[cfg(any(
    feature = "kdtree",
    feature = "covertree",
    feature = "greedy-tree",
    feature = "wspd",
    feature = "quadtree"
))]
pub use radius_graph::WasmRadiusGraph;
#[cfg(any(
    feature = "kdtree",
    feature = "covertree",
    feature = "greedy-tree",
    feature = "wspd",
    feature = "quadtree"
))]
pub(crate) use radius_graph::wrap_csr;

#[cfg(any(feature = "mst", feature = "wspd"))]
mod mst_result {
    use super::*;

    /// Minimum spanning tree result holding flat `(n - 1) * 2` edges and weights.
    #[wasm_bindgen]
    pub struct WasmMstResult {
        edges: Vec<u32>,
        weights: Vec<f64>,
    }

    #[wasm_bindgen]
    impl WasmMstResult {
        /// Number of tree edges (`n - 1` when `n >= 1`).
        #[wasm_bindgen(getter)]
        pub fn n_edges(&self) -> usize {
            self.weights.len()
        }

        /// Sum of all tree edge weights.
        #[wasm_bindgen(getter)]
        pub fn total_weight(&self) -> f64 {
            self.weights.iter().sum()
        }
    }

    wasm_vec_getters!(WasmMstResult {
        /// Flat `(n_edges * 2)` vertex index pairs `[u0, v0, u1, v1, ...]`.
        edges: u32,
        /// Edge weights matching `edges`.
        weights: f64,
    });

    pub(crate) fn wrap_mst(res: spatial_trees_core::MstResult) -> WasmMstResult {
        WasmMstResult {
            edges: res.edges.into_flattened(),
            weights: res.weights,
        }
    }
}
#[cfg(any(feature = "mst", feature = "wspd"))]
pub use mst_result::WasmMstResult;
#[cfg(any(feature = "mst", feature = "wspd"))]
pub(crate) use mst_result::wrap_mst;
