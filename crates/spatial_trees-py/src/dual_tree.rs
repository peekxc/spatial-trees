//! PyO3 bindings for generic dual-tree queries and Dual-Tree Borůvka MST.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use spatial_trees_core::{
    CauchyKernel, CentroidSummary, ConstantScalarModel, ConstantVectorModel, DualKernelConfig,
    DualKernelStats, DualKernelSum, GaussianKernel, GeneralMetric, InverseDistanceKernel,
    InverseSquareKernel, KernelSum, LaplaceKernel, LinearScalarModel, LinearVectorModel,
    LocalModel, LogarithmicKernel, Matern32Kernel, Precomputed, QuadTree, ScalarCauchyKernel,
    TraversalOrder, TreeError, dual_tree_knn, dual_tree_mst, dual_tree_mutual_reachability_mst,
    dual_tree_radius, evaluate_dual_kernel_sum, prim_mst_coords, prim_mst_precomputed,
};

use crate::convert::{
    ConfigTuple, DualKnnReturn, DualRadiusReturn, MstReturn, StatsTuple, build_config, csr_to_py,
    extract_square_matrix, knn_to_py, mst_to_py, stats_to_tuple, to_py_err, vec2_to_pyarray,
};
use crate::covertree::PyCoverTree;
use crate::greedy_tree::PyGreedyTree;
use crate::kdtree::PyKdTree;
use crate::quadtree::PyQuadTree;
use crate::split_tree::PySplitTree;

macro_rules! dispatch_tree_pair {
    ($q:expr, $r:expr, |$qt:ident, $rt:ident| $body:expr) => {{
        if let (Ok(q), Ok(r)) = (
            $q.extract::<PyRef<'_, PyKdTree>>(),
            $r.extract::<PyRef<'_, PyKdTree>>(),
        ) {
            let ($qt, $rt) = (&q.inner, &r.inner);
            $body
        } else if let (Ok(q), Ok(r)) = (
            $q.extract::<PyRef<'_, PyCoverTree>>(),
            $r.extract::<PyRef<'_, PyCoverTree>>(),
        ) {
            let ($qt, $rt) = (&q.inner, &r.inner);
            $body
        } else if let (Ok(q), Ok(r)) = (
            $q.extract::<PyRef<'_, PyQuadTree>>(),
            $r.extract::<PyRef<'_, PyQuadTree>>(),
        ) {
            let ($qt, $rt) = (&q.inner, &r.inner);
            $body
        } else if let (Ok(q), Ok(r)) = (
            $q.extract::<PyRef<'_, PyGreedyTree>>(),
            $r.extract::<PyRef<'_, PyGreedyTree>>(),
        ) {
            let ($qt, $rt) = (&q.inner, &r.inner);
            $body
        } else if let (Ok(q), Ok(r)) = (
            $q.extract::<PyRef<'_, PySplitTree>>(),
            $r.extract::<PyRef<'_, PySplitTree>>(),
        ) {
            let ($qt, $rt) = (q.inner.as_ref(), r.inner.as_ref());
            $body
        } else {
            return Err(PyTypeError::new_err(
                "query_tree and ref_tree must be a matching pair of spatial trees",
            ));
        }
    }};
}

macro_rules! dispatch_tree {
    ($t:expr, |$tree:ident| $body:expr) => {{
        if let Ok(t) = $t.extract::<PyRef<'_, PyKdTree>>() {
            let $tree = &t.inner;
            $body
        } else if let Ok(t) = $t.extract::<PyRef<'_, PyCoverTree>>() {
            let $tree = &t.inner;
            $body
        } else if let Ok(t) = $t.extract::<PyRef<'_, PyQuadTree>>() {
            let $tree = &t.inner;
            $body
        } else if let Ok(t) = $t.extract::<PyRef<'_, PyGreedyTree>>() {
            let $tree = &t.inner;
            $body
        } else if let Ok(t) = $t.extract::<PyRef<'_, PySplitTree>>() {
            let $tree = t.inner.as_ref();
            $body
        } else {
            return Err(PyTypeError::new_err("unsupported spatial tree type"));
        }
    }};
}

#[pyfunction(name = "dual_tree_knn")]
pub fn py_dual_tree_knn<'py>(
    py: Python<'py>,
    query_tree: &Bound<'_, PyAny>,
    ref_tree: &Bound<'_, PyAny>,
    k: usize,
    config: ConfigTuple,
) -> PyResult<DualKnnReturn<'py>> {
    let cfg = build_config(config)?;
    let (res, stats) = dispatch_tree_pair!(query_tree, ref_tree, |qt, rt| {
        py.allow_threads(|| dual_tree_knn(qt, rt, k, cfg))
            .map_err(to_py_err)?
    });
    let (idx_arr, dist_arr) = knn_to_py(py, res)?;
    Ok((idx_arr, dist_arr, stats_to_tuple(stats)))
}

#[pyfunction(name = "dual_tree_radius")]
pub fn py_dual_tree_radius<'py>(
    py: Python<'py>,
    query_tree: &Bound<'_, PyAny>,
    ref_tree: &Bound<'_, PyAny>,
    radius: f64,
    config: ConfigTuple,
) -> PyResult<DualRadiusReturn<'py>> {
    let cfg = build_config(config)?;
    let (csr, stats) = dispatch_tree_pair!(query_tree, ref_tree, |qt, rt| {
        py.allow_threads(|| dual_tree_radius(qt, rt, radius, cfg))
            .map_err(to_py_err)?
    });
    let (indptr, indices, data) = csr_to_py(py, csr);
    Ok((indptr, indices, data, stats_to_tuple(stats)))
}

#[pyfunction(name = "dual_tree_mst")]
pub fn py_dual_tree_mst<'py>(
    py: Python<'py>,
    tree: &Bound<'_, PyAny>,
    config: ConfigTuple,
) -> PyResult<MstReturn<'py>> {
    let cfg = build_config(config)?;
    let res = dispatch_tree!(tree, |t| {
        py.allow_threads(|| dual_tree_mst(t, cfg))
            .map_err(to_py_err)?
    });
    mst_to_py(py, res)
}

#[pyfunction(name = "dual_tree_mutual_reachability_mst")]
pub fn py_dual_tree_mutual_reachability_mst<'py>(
    py: Python<'py>,
    tree: &Bound<'_, PyAny>,
    core_distances: PyReadonlyArray1<'py, f64>,
    config: ConfigTuple,
) -> PyResult<MstReturn<'py>> {
    let cfg = build_config(config)?;
    let cores = core_distances.as_slice()?;
    let res = dispatch_tree!(tree, |t| {
        py.allow_threads(|| dual_tree_mutual_reachability_mst(t, cores, cfg))
            .map_err(to_py_err)?
    });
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
    let (n, flat) = extract_square_matrix(matrix)?;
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

fn eval_dual_order<K, M0, M1>(
    q_tree: &QuadTree,
    r_tree: &QuadTree,
    sources: &[f64],
    kernel: &K,
    order: u8,
    cfg: DualKernelConfig,
) -> Result<(Vec<K::Output>, DualKernelStats), TreeError>
where
    K: KernelSum<CentroidSummary>
        + DualKernelSum<CentroidSummary, M0>
        + DualKernelSum<CentroidSummary, M1>,
    M0: LocalModel<Output = K::Output>,
    M1: LocalModel<Output = K::Output>,
{
    match order {
        0 => {
            evaluate_dual_kernel_sum::<CentroidSummary, M0, _>(q_tree, r_tree, sources, kernel, cfg)
        }
        1 => {
            evaluate_dual_kernel_sum::<CentroidSummary, M1, _>(q_tree, r_tree, sources, kernel, cfg)
        }
        _ => Err(TreeError::InvalidParameter(format!(
            "unsupported dual-tree local order {order}; expected 0 or 1"
        ))),
    }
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
) -> Result<(Vec<[f64; 2]>, DualKernelStats), TreeError> {
    match kernel {
        "inverse_square" => eval_dual_order::<_, ConstantVectorModel, LinearVectorModel>(
            q_tree,
            r_tree,
            sources,
            &InverseSquareKernel::new(param),
            order,
            cfg,
        ),
        "inverse_distance" => eval_dual_order::<_, ConstantVectorModel, LinearVectorModel>(
            q_tree,
            r_tree,
            sources,
            &InverseDistanceKernel::new(param),
            order,
            cfg,
        ),
        "cauchy" => eval_dual_order::<_, ConstantVectorModel, LinearVectorModel>(
            q_tree,
            r_tree,
            sources,
            &CauchyKernel::new(param),
            order,
            cfg,
        ),
        _ => Err(TreeError::InvalidParameter(format!(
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
) -> Result<(Vec<f64>, DualKernelStats), TreeError> {
    match kernel {
        "gaussian" => eval_dual_order::<_, ConstantScalarModel, LinearScalarModel>(
            q_tree,
            r_tree,
            sources,
            &GaussianKernel::new(param),
            order,
            cfg,
        ),
        "logarithmic" => eval_dual_order::<_, ConstantScalarModel, LinearScalarModel>(
            q_tree,
            r_tree,
            sources,
            &LogarithmicKernel::new(param),
            order,
            cfg,
        ),
        "laplace" => eval_dual_order::<_, ConstantScalarModel, LinearScalarModel>(
            q_tree,
            r_tree,
            sources,
            &LaplaceKernel::new(param),
            order,
            cfg,
        ),
        "scalar_cauchy" => eval_dual_order::<_, ConstantScalarModel, LinearScalarModel>(
            q_tree,
            r_tree,
            sources,
            &ScalarCauchyKernel::new(param),
            order,
            cfg,
        ),
        "matern32" => eval_dual_order::<_, ConstantScalarModel, LinearScalarModel>(
            q_tree,
            r_tree,
            sources,
            &Matern32Kernel::new(param),
            order,
            cfg,
        ),
        _ => Err(TreeError::InvalidParameter(format!(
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
    Ok((
        vec2_to_pyarray(py, vecs)?,
        dual_kernel_stats_to_tuple(stats),
    ))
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
