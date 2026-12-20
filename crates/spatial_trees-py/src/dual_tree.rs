//! PyO3 bindings for generic dual-tree queries and Dual-Tree Borůvka MST.

use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spatial_trees_core::{
    CauchyKernel, CentroidSummary, ConstantScalarModel, ConstantVectorModel, DualKernelConfig,
    DualKernelStats, GaussianKernel, GeneralMetric, InverseDistanceKernel, InverseSquareKernel,
    LaplaceKernel, LinearScalarModel, LinearVectorModel, LogarithmicKernel, Matern32Kernel,
    Precomputed, QuadTree, ScalarCauchyKernel, TraversalConfig, TraversalOrder, TraversalStats,
    dual_tree_knn, dual_tree_mst, dual_tree_mutual_reachability_mst, dual_tree_radius,
    evaluate_dual_kernel_sum, prim_mst_coords, prim_mst_precomputed,
};

use crate::covertree::PyCoverTree;
use crate::greedy_tree::PyGreedyTree;
use crate::kdtree::{PyKdTree, to_py_err};
use crate::quadtree::PyQuadTree;

type StatsTuple = (u64, u64, u64, u32);
type DualKnnReturn<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f64>>,
    StatsTuple,
);
type DualRadiusReturn<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    StatsTuple,
);
type MstReturn<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<f64>>,
    StatsTuple,
);

type ConfigTuple = (String, bool, f64, bool);

fn stats_to_tuple(s: TraversalStats) -> StatsTuple {
    (s.base_cases, s.node_scores, s.prunes, s.rounds)
}

fn build_config(config: ConfigTuple) -> PyResult<TraversalConfig> {
    let (traversal, pruning, eps, exclude_self) = config;
    let order = TraversalOrder::from_name(&traversal).map_err(to_py_err)?;
    let cfg = TraversalConfig {
        order,
        pruning,
        eps,
        exclude_self,
    };
    cfg.validate().map_err(to_py_err)?;
    Ok(cfg)
}

#[pyfunction]
pub fn dual_kdtree_knn<'py>(
    py: Python<'py>,
    query_tree: &PyKdTree,
    ref_tree: &PyKdTree,
    k: usize,
    config: ConfigTuple,
) -> PyResult<DualKnnReturn<'py>> {
    let cfg = build_config(config)?;
    let (res, stats) = py
        .allow_threads(|| dual_tree_knn(&query_tree.inner, &ref_tree.inner, k, cfg))
        .map_err(to_py_err)?;
    let idx_i64: Vec<i64> = res.indices.into_iter().map(i64::from).collect();
    let idx_arr = Array2::from_shape_vec((res.num_queries, res.k), idx_i64)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dist_arr = Array2::from_shape_vec((res.num_queries, res.k), res.distances)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        idx_arr.into_pyarray(py),
        dist_arr.into_pyarray(py),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_kdtree_radius<'py>(
    py: Python<'py>,
    query_tree: &PyKdTree,
    ref_tree: &PyKdTree,
    radius: f64,
    config: ConfigTuple,
) -> PyResult<DualRadiusReturn<'py>> {
    let cfg = build_config(config)?;
    let (csr, stats) = py
        .allow_threads(|| dual_tree_radius(&query_tree.inner, &ref_tree.inner, radius, cfg))
        .map_err(to_py_err)?;
    let indptr: Vec<i64> = csr.indptr.into_iter().map(|v| v as i64).collect();
    let indices: Vec<i64> = csr.indices.into_iter().map(i64::from).collect();
    Ok((
        PyArray1::from_vec(py, indptr),
        PyArray1::from_vec(py, indices),
        PyArray1::from_vec(py, csr.data),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_kdtree_mst<'py>(
    py: Python<'py>,
    tree: &PyKdTree,
    config: ConfigTuple,
) -> PyResult<MstReturn<'py>> {
    let cfg = build_config(config)?;
    let res = py
        .allow_threads(|| dual_tree_mst(&tree.inner, cfg))
        .map_err(to_py_err)?;
    mst_to_py(py, res)
}

#[pyfunction]
pub fn dual_kdtree_mutual_reachability_mst<'py>(
    py: Python<'py>,
    tree: &PyKdTree,
    core_distances: PyReadonlyArray1<'py, f64>,
    config: ConfigTuple,
) -> PyResult<MstReturn<'py>> {
    let cfg = build_config(config)?;
    let cores = core_distances.as_slice()?;
    let res = py
        .allow_threads(|| dual_tree_mutual_reachability_mst(&tree.inner, cores, cfg))
        .map_err(to_py_err)?;
    mst_to_py(py, res)
}

#[pyfunction]
pub fn dual_covertree_knn<'py>(
    py: Python<'py>,
    query_tree: &PyCoverTree,
    ref_tree: &PyCoverTree,
    k: usize,
    config: ConfigTuple,
) -> PyResult<DualKnnReturn<'py>> {
    let cfg = build_config(config)?;
    let (res, stats) = py
        .allow_threads(|| dual_tree_knn(&query_tree.inner, &ref_tree.inner, k, cfg))
        .map_err(to_py_err)?;
    let idx_i64: Vec<i64> = res.indices.into_iter().map(i64::from).collect();
    let idx_arr = Array2::from_shape_vec((res.num_queries, res.k), idx_i64)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dist_arr = Array2::from_shape_vec((res.num_queries, res.k), res.distances)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        idx_arr.into_pyarray(py),
        dist_arr.into_pyarray(py),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_covertree_radius<'py>(
    py: Python<'py>,
    query_tree: &PyCoverTree,
    ref_tree: &PyCoverTree,
    radius: f64,
    config: ConfigTuple,
) -> PyResult<DualRadiusReturn<'py>> {
    let cfg = build_config(config)?;
    let (csr, stats) = py
        .allow_threads(|| dual_tree_radius(&query_tree.inner, &ref_tree.inner, radius, cfg))
        .map_err(to_py_err)?;
    let indptr: Vec<i64> = csr.indptr.into_iter().map(|v| v as i64).collect();
    let indices: Vec<i64> = csr.indices.into_iter().map(i64::from).collect();
    Ok((
        PyArray1::from_vec(py, indptr),
        PyArray1::from_vec(py, indices),
        PyArray1::from_vec(py, csr.data),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_covertree_mst<'py>(
    py: Python<'py>,
    tree: &PyCoverTree,
    config: ConfigTuple,
) -> PyResult<MstReturn<'py>> {
    let cfg = build_config(config)?;
    let res = py
        .allow_threads(|| dual_tree_mst(&tree.inner, cfg))
        .map_err(to_py_err)?;
    mst_to_py(py, res)
}

#[pyfunction]
pub fn dual_covertree_mutual_reachability_mst<'py>(
    py: Python<'py>,
    tree: &PyCoverTree,
    core_distances: PyReadonlyArray1<'py, f64>,
    config: ConfigTuple,
) -> PyResult<MstReturn<'py>> {
    let cfg = build_config(config)?;
    let cores = core_distances.as_slice()?;
    let res = py
        .allow_threads(|| dual_tree_mutual_reachability_mst(&tree.inner, cores, cfg))
        .map_err(to_py_err)?;
    mst_to_py(py, res)
}

#[pyfunction]
pub fn dual_quadtree_knn<'py>(
    py: Python<'py>,
    query_tree: &PyQuadTree,
    ref_tree: &PyQuadTree,
    k: usize,
    config: ConfigTuple,
) -> PyResult<DualKnnReturn<'py>> {
    let cfg = build_config(config)?;
    let (res, stats) = py
        .allow_threads(|| dual_tree_knn(&query_tree.inner, &ref_tree.inner, k, cfg))
        .map_err(to_py_err)?;
    let idx_i64: Vec<i64> = res.indices.into_iter().map(i64::from).collect();
    let idx_arr = Array2::from_shape_vec((res.num_queries, res.k), idx_i64)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dist_arr = Array2::from_shape_vec((res.num_queries, res.k), res.distances)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        idx_arr.into_pyarray(py),
        dist_arr.into_pyarray(py),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_quadtree_radius<'py>(
    py: Python<'py>,
    query_tree: &PyQuadTree,
    ref_tree: &PyQuadTree,
    radius: f64,
    config: ConfigTuple,
) -> PyResult<DualRadiusReturn<'py>> {
    let cfg = build_config(config)?;
    let (csr, stats) = py
        .allow_threads(|| dual_tree_radius(&query_tree.inner, &ref_tree.inner, radius, cfg))
        .map_err(to_py_err)?;
    let indptr: Vec<i64> = csr.indptr.into_iter().map(|v| v as i64).collect();
    let indices: Vec<i64> = csr.indices.into_iter().map(i64::from).collect();
    Ok((
        PyArray1::from_vec(py, indptr),
        PyArray1::from_vec(py, indices),
        PyArray1::from_vec(py, csr.data),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_quadtree_mst<'py>(
    py: Python<'py>,
    tree: &PyQuadTree,
    config: ConfigTuple,
) -> PyResult<MstReturn<'py>> {
    let cfg = build_config(config)?;
    let res = py
        .allow_threads(|| dual_tree_mst(&tree.inner, cfg))
        .map_err(to_py_err)?;
    mst_to_py(py, res)
}

#[pyfunction]
pub fn dual_quadtree_mutual_reachability_mst<'py>(
    py: Python<'py>,
    tree: &PyQuadTree,
    core_distances: PyReadonlyArray1<'py, f64>,
    config: ConfigTuple,
) -> PyResult<MstReturn<'py>> {
    let cfg = build_config(config)?;
    let cores = core_distances.as_slice()?;
    let res = py
        .allow_threads(|| dual_tree_mutual_reachability_mst(&tree.inner, cores, cfg))
        .map_err(to_py_err)?;
    mst_to_py(py, res)
}

#[pyfunction]
pub fn dual_greedytree_knn<'py>(
    py: Python<'py>,
    query_tree: &PyGreedyTree,
    ref_tree: &PyGreedyTree,
    k: usize,
    config: ConfigTuple,
) -> PyResult<DualKnnReturn<'py>> {
    let cfg = build_config(config)?;
    let (res, stats) = py
        .allow_threads(|| dual_tree_knn(&query_tree.inner, &ref_tree.inner, k, cfg))
        .map_err(to_py_err)?;
    let idx_i64: Vec<i64> = res.indices.into_iter().map(i64::from).collect();
    let idx_arr = Array2::from_shape_vec((res.num_queries, res.k), idx_i64)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dist_arr = Array2::from_shape_vec((res.num_queries, res.k), res.distances)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        idx_arr.into_pyarray(py),
        dist_arr.into_pyarray(py),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_greedytree_radius<'py>(
    py: Python<'py>,
    query_tree: &PyGreedyTree,
    ref_tree: &PyGreedyTree,
    radius: f64,
    config: ConfigTuple,
) -> PyResult<DualRadiusReturn<'py>> {
    let cfg = build_config(config)?;
    let (csr, stats) = py
        .allow_threads(|| dual_tree_radius(&query_tree.inner, &ref_tree.inner, radius, cfg))
        .map_err(to_py_err)?;
    let indptr: Vec<i64> = csr.indptr.into_iter().map(|v| v as i64).collect();
    let indices: Vec<i64> = csr.indices.into_iter().map(i64::from).collect();
    Ok((
        PyArray1::from_vec(py, indptr),
        PyArray1::from_vec(py, indices),
        PyArray1::from_vec(py, csr.data),
        stats_to_tuple(stats),
    ))
}

#[pyfunction]
pub fn dual_greedytree_mst<'py>(
    py: Python<'py>,
    tree: &PyGreedyTree,
    config: ConfigTuple,
) -> PyResult<MstReturn<'py>> {
    let cfg = build_config(config)?;
    let res = py
        .allow_threads(|| dual_tree_mst(&tree.inner, cfg))
        .map_err(to_py_err)?;
    mst_to_py(py, res)
}

#[pyfunction]
pub fn dual_greedytree_mutual_reachability_mst<'py>(
    py: Python<'py>,
    tree: &PyGreedyTree,
    core_distances: PyReadonlyArray1<'py, f64>,
    config: ConfigTuple,
) -> PyResult<MstReturn<'py>> {
    let cfg = build_config(config)?;
    let cores = core_distances.as_slice()?;
    let res = py
        .allow_threads(|| dual_tree_mutual_reachability_mst(&tree.inner, cores, cfg))
        .map_err(to_py_err)?;
    mst_to_py(py, res)
}

#[pyfunction]
#[pyo3(signature = (points, metric="euclidean", p=None))]
pub fn prim_coords_mst<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    metric: &str,
    p: Option<f64>,
) -> PyResult<MstReturn<'py>> {
    let gm = GeneralMetric::from_spec(metric, p).map_err(to_py_err)?;
    let view = points.as_array();
    let res = py
        .allow_threads(|| {
            if let Some(slice) = view.as_slice() {
                gm.validate_points(slice, view.ncols())?;
            } else {
                let buf: Vec<f64> = view.iter().copied().collect();
                gm.validate_points(&buf, view.ncols())?;
            }
            prim_mst_coords(view, &gm)
        })
        .map_err(to_py_err)?;
    mst_to_py(py, res)
}

#[pyfunction]
pub fn prim_square_mst<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArray2<'py, f64>,
) -> PyResult<MstReturn<'py>> {
    let view = matrix.as_array();
    let (n, m) = view.dim();
    if n != m {
        return Err(PyValueError::new_err(format!(
            "precomputed distance matrix must be square, got ({n}, {m})"
        )));
    }
    let flat: Vec<f64> = view.iter().copied().collect();
    let res = py
        .allow_threads(|| {
            let pre = Precomputed::from_square(n, &flat)?;
            Ok(prim_mst_precomputed(&pre))
        })
        .map_err(to_py_err)?;
    mst_to_py(py, res)
}

#[pyfunction]
pub fn prim_condensed_mst<'py>(
    py: Python<'py>,
    n_points: usize,
    condensed: PyReadonlyArray1<'py, f64>,
) -> PyResult<MstReturn<'py>> {
    let vals = condensed.as_slice()?.to_vec();
    let res = py
        .allow_threads(|| {
            let pre = Precomputed::from_condensed(n_points, vals)?;
            Ok(prim_mst_precomputed(&pre))
        })
        .map_err(to_py_err)?;
    mst_to_py(py, res)
}

type DualKernelStatsTuple = (u64, u64, u64, StatsTuple);
type DualKernelVecReturn<'py> = (Bound<'py, PyArray2<f64>>, DualKernelStatsTuple);
type DualKernelScalarReturn<'py> = (Bound<'py, PyArray1<f64>>, DualKernelStatsTuple);
type DualKernelSpec = (String, u8, f64, f64);
type DualKernelTravTuple = (String, bool, bool, usize);

fn dual_kernel_stats_to_tuple(s: DualKernelStats) -> DualKernelStatsTuple {
    (
        s.p2p_evals,
        s.m2l_evals,
        s.m2p_evals,
        stats_to_tuple(s.traversal),
    )
}

fn build_dual_kernel_config(theta: f64, trav: DualKernelTravTuple) -> PyResult<DualKernelConfig> {
    let (traversal, pruning, exclude_self, m2p_threshold) = trav;
    let order = TraversalOrder::from_name(&traversal).map_err(to_py_err)?;
    let cfg = DualKernelConfig {
        theta,
        order,
        pruning,
        exclude_self,
        m2p_threshold,
    };
    cfg.validate().map_err(to_py_err)?;
    Ok(cfg)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_dual_vector_kernel(
    q_tree: &QuadTree,
    r_tree: &QuadTree,
    sources: &[f64],
    kernel: &str,
    order: u8,
    param: f64,
    cfg: DualKernelConfig,
) -> Result<(Vec<[f64; 2]>, DualKernelStats), spatial_trees_core::TreeError> {
    match (kernel, order) {
        ("inverse_square", 0) => {
            evaluate_dual_kernel_sum::<CentroidSummary, ConstantVectorModel, _>(
                q_tree,
                r_tree,
                sources,
                &InverseSquareKernel::new(param),
                cfg,
            )
        }
        ("inverse_square", 1) => evaluate_dual_kernel_sum::<CentroidSummary, LinearVectorModel, _>(
            q_tree,
            r_tree,
            sources,
            &InverseSquareKernel::new(param),
            cfg,
        ),
        ("inverse_distance", 0) => {
            evaluate_dual_kernel_sum::<CentroidSummary, ConstantVectorModel, _>(
                q_tree,
                r_tree,
                sources,
                &InverseDistanceKernel::new(param),
                cfg,
            )
        }
        ("inverse_distance", 1) => {
            evaluate_dual_kernel_sum::<CentroidSummary, LinearVectorModel, _>(
                q_tree,
                r_tree,
                sources,
                &InverseDistanceKernel::new(param),
                cfg,
            )
        }
        ("cauchy", 0) => evaluate_dual_kernel_sum::<CentroidSummary, ConstantVectorModel, _>(
            q_tree,
            r_tree,
            sources,
            &CauchyKernel::new(param),
            cfg,
        ),
        ("cauchy", 1) => evaluate_dual_kernel_sum::<CentroidSummary, LinearVectorModel, _>(
            q_tree,
            r_tree,
            sources,
            &CauchyKernel::new(param),
            cfg,
        ),
        _ => Err(spatial_trees_core::TreeError::InvalidParameter(format!(
            "unsupported dual-tree vector kernel/order pair ({kernel:?}, {order})"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_dual_scalar_kernel(
    q_tree: &QuadTree,
    r_tree: &QuadTree,
    sources: &[f64],
    kernel: &str,
    order: u8,
    param: f64,
    cfg: DualKernelConfig,
) -> Result<(Vec<f64>, DualKernelStats), spatial_trees_core::TreeError> {
    match (kernel, order) {
        ("gaussian", 0) => evaluate_dual_kernel_sum::<CentroidSummary, ConstantScalarModel, _>(
            q_tree,
            r_tree,
            sources,
            &GaussianKernel::new(param),
            cfg,
        ),
        ("gaussian", 1) => evaluate_dual_kernel_sum::<CentroidSummary, LinearScalarModel, _>(
            q_tree,
            r_tree,
            sources,
            &GaussianKernel::new(param),
            cfg,
        ),
        ("logarithmic", 0) => evaluate_dual_kernel_sum::<CentroidSummary, ConstantScalarModel, _>(
            q_tree,
            r_tree,
            sources,
            &LogarithmicKernel::new(param),
            cfg,
        ),
        ("logarithmic", 1) => evaluate_dual_kernel_sum::<CentroidSummary, LinearScalarModel, _>(
            q_tree,
            r_tree,
            sources,
            &LogarithmicKernel::new(param),
            cfg,
        ),
        ("laplace", 0) => evaluate_dual_kernel_sum::<CentroidSummary, ConstantScalarModel, _>(
            q_tree,
            r_tree,
            sources,
            &LaplaceKernel::new(param),
            cfg,
        ),
        ("laplace", 1) => evaluate_dual_kernel_sum::<CentroidSummary, LinearScalarModel, _>(
            q_tree,
            r_tree,
            sources,
            &LaplaceKernel::new(param),
            cfg,
        ),
        ("scalar_cauchy", 0) => {
            evaluate_dual_kernel_sum::<CentroidSummary, ConstantScalarModel, _>(
                q_tree,
                r_tree,
                sources,
                &ScalarCauchyKernel::new(param),
                cfg,
            )
        }
        ("scalar_cauchy", 1) => evaluate_dual_kernel_sum::<CentroidSummary, LinearScalarModel, _>(
            q_tree,
            r_tree,
            sources,
            &ScalarCauchyKernel::new(param),
            cfg,
        ),
        ("matern32", 0) => evaluate_dual_kernel_sum::<CentroidSummary, ConstantScalarModel, _>(
            q_tree,
            r_tree,
            sources,
            &Matern32Kernel::new(param),
            cfg,
        ),
        ("matern32", 1) => evaluate_dual_kernel_sum::<CentroidSummary, LinearScalarModel, _>(
            q_tree,
            r_tree,
            sources,
            &Matern32Kernel::new(param),
            cfg,
        ),
        _ => Err(spatial_trees_core::TreeError::InvalidParameter(format!(
            "unsupported dual-tree scalar kernel/order pair ({kernel:?}, {order})"
        ))),
    }
}

#[pyfunction]
pub fn dual_quadtree_kernel_sum_vector<'py>(
    py: Python<'py>,
    query_tree: &PyQuadTree,
    ref_tree: &PyQuadTree,
    sources: PyReadonlyArray1<'py, f64>,
    kernel_cfg: DualKernelSpec,
    trav_cfg: DualKernelTravTuple,
) -> PyResult<DualKernelVecReturn<'py>> {
    let (kernel_name, order, theta, param) = kernel_cfg;
    let cfg = build_dual_kernel_config(theta, trav_cfg)?;
    let s_vals = sources.as_slice()?.to_vec();
    let (vecs, stats) = py
        .allow_threads(|| {
            dispatch_dual_vector_kernel(
                &query_tree.inner,
                &ref_tree.inner,
                &s_vals,
                &kernel_name,
                order,
                param,
                cfg,
            )
        })
        .map_err(to_py_err)?;
    let m = vecs.len();
    let mut flat = Vec::with_capacity(m * 2);
    for [fx, fy] in vecs {
        flat.push(fx);
        flat.push(fy);
    }
    let arr =
        Array2::from_shape_vec((m, 2), flat).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((arr.into_pyarray(py), dual_kernel_stats_to_tuple(stats)))
}

#[pyfunction]
pub fn dual_quadtree_kernel_sum_scalar<'py>(
    py: Python<'py>,
    query_tree: &PyQuadTree,
    ref_tree: &PyQuadTree,
    sources: PyReadonlyArray1<'py, f64>,
    kernel_cfg: DualKernelSpec,
    trav_cfg: DualKernelTravTuple,
) -> PyResult<DualKernelScalarReturn<'py>> {
    let (kernel_name, order, theta, param) = kernel_cfg;
    let cfg = build_dual_kernel_config(theta, trav_cfg)?;
    let s_vals = sources.as_slice()?.to_vec();
    let (vals, stats) = py
        .allow_threads(|| {
            dispatch_dual_scalar_kernel(
                &query_tree.inner,
                &ref_tree.inner,
                &s_vals,
                &kernel_name,
                order,
                param,
                cfg,
            )
        })
        .map_err(to_py_err)?;
    Ok((
        PyArray1::from_vec(py, vals),
        dual_kernel_stats_to_tuple(stats),
    ))
}

fn mst_to_py<'py>(py: Python<'py>, res: spatial_trees_core::MstResult) -> PyResult<MstReturn<'py>> {
    let n_edges = res.edges.len();
    let mut flat = Vec::with_capacity(n_edges * 2);
    for [u, v] in res.edges {
        flat.push(i64::from(u));
        flat.push(i64::from(v));
    }
    let edges_arr = Array2::from_shape_vec((n_edges, 2), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        edges_arr.into_pyarray(py),
        PyArray1::from_vec(py, res.weights),
        stats_to_tuple(res.stats),
    ))
}
