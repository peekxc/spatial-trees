//! WebAssembly bindings for [`spatial_trees_core::QuadTree`] and planar kernel sums.

#[cfg(feature = "kernels")]
use spatial_trees_core::{
    BarnesHutStats, BuiltinScalarKernel, BuiltinVectorKernel, CauchyKernel, CentroidSummary,
    ConstantScalarModel, ConstantVectorModel, DualKernelConfig, DualKernelStats, GaussianKernel,
    InverseDistanceKernel, InverseSquareKernel, LaplaceKernel, LinearScalarModel,
    LinearVectorModel, LogarithmicKernel, Matern32Kernel, QuadraticSummary, ScalarCauchyKernel,
    TreeError, evaluate_barnes_hut, evaluate_dual_kernel_sum_dfs,
};
use spatial_trees_core::{MetricTree, QuadTree as CoreQuadTree};
use wasm_bindgen::prelude::*;

#[cfg(feature = "kernels")]
use crate::common::flat_chunks;
#[cfg(feature = "inspect")]
use crate::common::ids_to_i32;
#[cfg(any(feature = "kernels", feature = "inspect"))]
use crate::common::wasm_vec_getters;
use crate::common::{
    WasmKnnResult, WasmRadiusGraph, flat_2d, impl_tree_mst, to_js_err, usize_to_u32, wrap_csr,
    wrap_knn,
};

/// Hierarchical planar Barnes-Hut kernel summation result.
#[cfg(feature = "kernels")]
#[wasm_bindgen]
pub struct WasmBarnesHutResult {
    values: Vec<f64>,
    /// Number of direct point-to-point evaluations performed.
    #[wasm_bindgen(readonly)]
    pub direct_evals: u32,
    /// Number of far-field cell-summary evaluations accepted.
    #[wasm_bindgen(readonly)]
    pub far_field_evals: u32,
}

#[cfg(feature = "kernels")]
wasm_vec_getters!(WasmBarnesHutResult {
    /// Flat output sums (`(m * 2)` for vector kernels, `(m)` for scalar kernels).
    values: f64,
});

/// Dual-tree Taylor FMM planar kernel summation result.
#[cfg(feature = "kernels")]
#[wasm_bindgen]
pub struct WasmDualKernelResult {
    values: Vec<f64>,
    /// Number of direct point-to-point leaf evaluations performed.
    #[wasm_bindgen(readonly)]
    pub p2p_evals: u32,
    /// Number of cell-to-cell local translations accumulated.
    #[wasm_bindgen(readonly)]
    pub m2l_evals: u32,
    /// Number of hybrid cell-to-point evaluations on small target leaves.
    #[wasm_bindgen(readonly)]
    pub m2p_evals: u32,
    /// Number of node pairs accepted or pruned during dual-tree traversal.
    #[wasm_bindgen(readonly)]
    pub prunes: u32,
}

#[cfg(feature = "kernels")]
wasm_vec_getters!(WasmDualKernelResult {
    /// Flat output sums (`(m * 2)` for vector kernels, `(m)` for scalar kernels).
    values: f64,
});

/// Flat structural snapshot of a 2D `QuadTree` including Barnes-Hut centroids.
#[cfg(feature = "inspect")]
#[wasm_bindgen]
pub struct WasmQuadStructure {
    #[wasm_bindgen(readonly)]
    pub n_nodes: usize,
    children: Vec<i32>,
    depths: Vec<u32>,
    counts: Vec<u32>,
    cell_centers: Vec<f64>,
    cell_sides: Vec<f64>,
    centroids: Vec<f64>,
    total_weight: Vec<f64>,
}

#[cfg(feature = "inspect")]
wasm_vec_getters!(WasmQuadStructure {
    children: i32,
    depths: u32,
    counts: u32,
    cell_centers: f64,
    cell_sides: f64,
    centroids: f64,
    total_weight: f64,
});

#[cfg(feature = "kernels")]
enum ParsedKernel {
    Vector(BuiltinVectorKernel),
    Scalar(BuiltinScalarKernel),
}

#[cfg(feature = "kernels")]
fn parse_planar_kernel(kernel: &str, param: f64) -> Result<ParsedKernel, JsError> {
    match kernel {
        "inverse_square" => Ok(ParsedKernel::Vector(BuiltinVectorKernel::InverseSquare(
            InverseSquareKernel::new(param),
        ))),
        "inverse_distance" => Ok(ParsedKernel::Vector(BuiltinVectorKernel::InverseDistance(
            InverseDistanceKernel::new(param),
        ))),
        "cauchy" => Ok(ParsedKernel::Vector(BuiltinVectorKernel::Cauchy(
            CauchyKernel::new(param),
        ))),
        "gaussian" => Ok(ParsedKernel::Scalar(BuiltinScalarKernel::Gaussian(
            GaussianKernel::new(param),
        ))),
        "logarithmic" => Ok(ParsedKernel::Scalar(BuiltinScalarKernel::Logarithmic(
            LogarithmicKernel::new(param),
        ))),
        "laplace" => Ok(ParsedKernel::Scalar(BuiltinScalarKernel::Laplace(
            LaplaceKernel::new(param),
        ))),
        "scalar_cauchy" => Ok(ParsedKernel::Scalar(BuiltinScalarKernel::ScalarCauchy(
            ScalarCauchyKernel::new(param),
        ))),
        "matern32" => Ok(ParsedKernel::Scalar(BuiltinScalarKernel::Matern32(
            Matern32Kernel::new(param),
        ))),
        _ => Err(JsError::new("unsupported planar kernel")),
    }
}

#[cfg(feature = "kernels")]
trait IntoFlatF64 {
    fn into_flat_f64(self) -> Vec<f64>;
}

#[cfg(feature = "kernels")]
impl IntoFlatF64 for Vec<f64> {
    fn into_flat_f64(self) -> Vec<f64> {
        self
    }
}

#[cfg(feature = "kernels")]
impl IntoFlatF64 for Vec<[f64; 2]> {
    fn into_flat_f64(self) -> Vec<f64> {
        self.into_flattened()
    }
}

#[cfg(feature = "kernels")]
fn wrap_bh<T: IntoFlatF64>(
    res: Result<(T, BarnesHutStats), TreeError>,
) -> Result<WasmBarnesHutResult, JsError> {
    let (vals, stats) = res.map_err(to_js_err)?;
    Ok(WasmBarnesHutResult {
        values: vals.into_flat_f64(),
        direct_evals: stats.direct_evals as u32,
        far_field_evals: stats.far_field_evals as u32,
    })
}

#[cfg(feature = "kernels")]
fn wrap_dk<T: IntoFlatF64>(
    res: Result<(T, DualKernelStats), TreeError>,
) -> Result<WasmDualKernelResult, JsError> {
    let (vals, stats) = res.map_err(to_js_err)?;
    Ok(WasmDualKernelResult {
        values: vals.into_flat_f64(),
        p2p_evals: stats.p2p_evals as u32,
        m2l_evals: stats.m2l_evals as u32,
        m2p_evals: stats.m2p_evals as u32,
        prunes: stats.traversal.prunes as u32,
    })
}

/// Planar 2D quadtree supporting spatial queries and $O(n \log n)$ Barnes-Hut kernel sums.
#[wasm_bindgen]
pub struct QuadTree {
    inner: CoreQuadTree,
}

impl_tree_mst!(QuadTree);

#[wasm_bindgen]
impl QuadTree {
    #[wasm_bindgen(constructor)]
    pub fn new(
        points: &[f64],
        weights: Option<Vec<f64>>,
        leaf_size: Option<usize>,
        max_depth: Option<u32>,
    ) -> Result<Self, JsError> {
        let mat = flat_2d(points, 2)?;
        let inner = CoreQuadTree::build_flat(
            mat,
            weights.as_deref(),
            leaf_size.unwrap_or(8),
            max_depth.unwrap_or(32),
        )
        .map_err(to_js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.inner.num_points()
    }

    #[wasm_bindgen(getter)]
    pub fn n_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    pub fn query_box(
        &self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> Result<Vec<u32>, JsError> {
        self.inner
            .query_box([min_x, min_y], [max_x, max_y])
            .map_err(to_js_err)
    }

    pub fn query_knn(&self, queries: &[f64], k: usize) -> Result<WasmKnnResult, JsError> {
        let mat = flat_2d(queries, 2)?;
        Ok(wrap_knn(
            self.inner.query_knn_flat(mat, k).map_err(to_js_err)?,
        ))
    }

    pub fn query_radius(&self, queries: &[f64], radius: f64) -> Result<WasmRadiusGraph, JsError> {
        let mat = flat_2d(queries, 2)?;
        Ok(wrap_csr(
            self.inner
                .query_radius_flat(mat, radius)
                .map_err(to_js_err)?,
        ))
    }

    pub fn count_radius(&self, queries: &[f64], radius: f64) -> Result<Vec<u32>, JsError> {
        let mat = flat_2d(queries, 2)?;
        let counts = self
            .inner
            .count_radius_flat(mat, radius)
            .map_err(to_js_err)?;
        Ok(usize_to_u32(counts))
    }

    /// Evaluates a built-in Barnes-Hut kernel (`inverse_square`, `inverse_distance`, `cauchy`,
    /// `gaussian`, `logarithmic`, `laplace`, `scalar_cauchy`, or `matern32`) at order 0 or 2.
    #[cfg(feature = "kernels")]
    pub fn barnes_hut(
        &self,
        kernel: &str,
        order: u8,
        theta: f64,
        param: f64,
        targets: Option<Vec<f64>>,
        exclude_self: Option<bool>,
    ) -> Result<WasmBarnesHutResult, JsError> {
        let parsed = parse_planar_kernel(kernel, param)?;
        let (pts_flat, weights) = self.inner.points_and_weights_caller_order();
        let (t_slice, self_ids): (&[[f64; 2]], Option<Vec<u32>>) = match targets.as_deref() {
            Some(flat) => (
                flat_chunks::<2>(flat, "targets flat array must have even length")?,
                None,
            ),
            None => {
                let n = self.inner.num_points();
                let (chunks, _) = pts_flat.as_chunks::<2>();
                let skip = exclude_self
                    .unwrap_or(true)
                    .then(|| (0..n as u32).collect());
                (chunks, skip)
            }
        };
        let skip_ref = self_ids.as_deref();
        macro_rules! eval_bh {
            ($k:expr, $sum:ty) => {
                wrap_bh(evaluate_barnes_hut::<$sum, _>(
                    &self.inner,
                    &weights,
                    t_slice,
                    &$k,
                    theta,
                    skip_ref,
                ))
            };
        }
        match (parsed, order) {
            (ParsedKernel::Vector(k), 0) => eval_bh!(k, CentroidSummary),
            (ParsedKernel::Vector(k), 2) => eval_bh!(k, QuadraticSummary),
            (ParsedKernel::Scalar(k), 0) => eval_bh!(k, CentroidSummary),
            (ParsedKernel::Scalar(k), 2) => eval_bh!(k, QuadraticSummary),
            _ => Err(JsError::new(
                "unsupported Barnes-Hut order (expected 0 or 2)",
            )),
        }
    }

    /// Evaluates a built-in planar kernel via three-pass dual-tree Taylor FMM (`order` 0 or 1).
    #[cfg(feature = "kernels")]
    #[allow(clippy::too_many_arguments)]
    pub fn dual_kernel_sum(
        &self,
        kernel: &str,
        order: u8,
        theta: f64,
        param: f64,
        targets: Option<Vec<f64>>,
        exclude_self: Option<bool>,
        m2p_threshold: Option<usize>,
    ) -> Result<WasmDualKernelResult, JsError> {
        let parsed = parse_planar_kernel(kernel, param)?;
        let (_, weights) = self.inner.points_and_weights_caller_order();
        let owned_target_tree = match targets {
            Some(flat) => {
                let mat = flat_2d(&flat, 2)?;
                Some(CoreQuadTree::build_flat(mat, None, 6, 16).map_err(to_js_err)?)
            }
            None => None,
        };
        let q_tree = owned_target_tree.as_ref().unwrap_or(&self.inner);
        let cfg = DualKernelConfig {
            theta,
            exclude_self: exclude_self.unwrap_or(owned_target_tree.is_none()),
            m2p_threshold: m2p_threshold.unwrap_or(4),
            ..DualKernelConfig::default()
        };
        macro_rules! eval_dk {
            ($k:expr, $model:ty) => {
                wrap_dk(evaluate_dual_kernel_sum_dfs::<CentroidSummary, $model, _>(
                    q_tree,
                    &self.inner,
                    &weights,
                    &$k,
                    cfg,
                ))
            };
        }
        match (parsed, order) {
            (ParsedKernel::Vector(k), 0) => eval_dk!(k, ConstantVectorModel),
            (ParsedKernel::Vector(k), 1) => eval_dk!(k, LinearVectorModel),
            (ParsedKernel::Scalar(k), 0) => eval_dk!(k, ConstantScalarModel),
            (ParsedKernel::Scalar(k), 1) => eval_dk!(k, LinearScalarModel),
            _ => Err(JsError::new(
                "unsupported dual-tree kernel order (expected 0 or 1)",
            )),
        }
    }

    /// Returns a flat structural snapshot of quadtree cells and weighted centroids.
    #[cfg(feature = "inspect")]
    pub fn structure_flat(&self) -> WasmQuadStructure {
        let s = self.inner.structure();
        WasmQuadStructure {
            n_nodes: s.n_nodes,
            children: ids_to_i32(&s.children),
            depths: s.depth,
            counts: s.counts,
            cell_centers: s.cell_centers,
            cell_sides: s.cell_sides,
            centroids: s.centroids,
            total_weight: s.total_weight,
        }
    }
}
