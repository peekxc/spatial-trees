//! PyO3 bindings for 2D [`spatial_trees_core::QuadTree`] and generic Barnes-Hut kernel sums.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spatial_trees_core::{
    BarnesHutStats, CentroidSummary, KernelSum, MetricTree, PointId, QuadTree, QuadraticSummary,
    TreeError, evaluate_barnes_hut,
};

use crate::convert::{
    KnnArrays, detached, impl_py_tree, knn_to_py, node_ids_to_i64, read_fixed_rows, to_pyarray2,
    to_u32_id, vec2_to_pyarray, widen_u32, widen_u32_slice, with_scalar_kernel, with_vector_kernel,
};

type BhStats = (u64, u64);
type BhVecReturn<'py> = (Bound<'py, PyArray2<f64>>, BhStats);
type BhScalarReturn<'py> = (Bound<'py, PyArray1<f64>>, BhStats);
type QuadMetaTuple = (usize, usize, u32);
type QuadArrayTuple<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
);
type QuadStructureTuple<'py> = (QuadMetaTuple, QuadArrayTuple<'py>);
type BhConfig = (String, u8, f64, f64);

fn read_targets_2d(targets: PyReadonlyArray2<'_, f64>) -> PyResult<Vec<[f64; 2]>> {
    let out = read_fixed_rows::<2>(targets, "targets")?;
    if out.iter().any(|&[x, y]| !x.is_finite() || !y.is_finite()) {
        return Err(PyValueError::new_err(
            "targets must contain only finite values",
        ));
    }
    Ok(out)
}

fn read_self_ids(self_ids: Option<PyReadonlyArray1<'_, i64>>) -> PyResult<Option<Vec<PointId>>> {
    let Some(arr) = self_ids else {
        return Ok(None);
    };
    let slice = arr.as_slice()?;
    let mut out = Vec::with_capacity(slice.len());
    for &id in slice {
        out.push(to_u32_id(id, "self_ids")?);
    }
    Ok(Some(out))
}

/// Compiled Rust 2D QuadTree exposed to Python as `spatial_trees._core._QuadTree`.
#[pyclass(name = "_QuadTree", module = "spatial_trees._core")]
pub struct PyQuadTree {
    pub(crate) inner: QuadTree,
}

impl_py_tree!(PyQuadTree, num_nodes, @radius);

#[pymethods]
impl PyQuadTree {
    #[new]
    #[pyo3(signature = (points, weights=None, leaf_size=8, max_depth=32))]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        weights: Option<PyReadonlyArray1<'_, f64>>,
        leaf_size: usize,
        max_depth: u32,
    ) -> PyResult<Self> {
        let view = points.as_array();
        let w_slice = match &weights {
            Some(w) => Some(w.as_slice()?),
            None => None,
        };
        let inner = detached(py, || QuadTree::build(view, w_slice, leaf_size, max_depth))?;
        Ok(Self { inner })
    }

    #[getter]
    fn leaf_size(&self) -> usize {
        self.inner.leaf_size()
    }

    #[getter]
    fn max_depth(&self) -> u32 {
        self.inner.max_depth()
    }

    #[getter]
    fn metric(&self) -> &'static str {
        "euclidean"
    }

    #[getter]
    fn bounds(&self) -> Option<(f64, f64, f64, f64)> {
        self.inner
            .bounds()
            .map(|(lo, hi)| (lo[0], lo[1], hi[0], hi[1]))
    }

    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (pts, _) = py.allow_threads(|| self.inner.points_and_weights_caller_order());
        to_pyarray2(py, self.inner.num_points(), 2, pts)
    }

    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let (_, w) = py.allow_threads(|| self.inner.points_and_weights_caller_order());
        PyArray1::from_vec(py, w)
    }

    fn query_box<'py>(
        &self,
        py: Python<'py>,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let out = detached(py, || {
            self.inner
                .query_box([min_x, min_y], [max_x, max_y])
                .map(widen_u32)
        })?;
        Ok(PyArray1::from_vec(py, out))
    }

    #[pyo3(signature = (queries, k=1, eps=0.0))]
    fn query_knn<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f64>,
        k: usize,
        eps: f64,
    ) -> PyResult<KnnArrays<'py>> {
        let view = queries.as_array();
        let res = detached(py, || self.inner.query_knn_approx(view, k, eps))?;
        knn_to_py(py, res)
    }

    /// Evaluates a 2D vector-valued kernel (`inverse_square`, `inverse_distance`, `cauchy`)
    /// using an order-0 (`CentroidSummary`) or order-2 (`QuadraticSummary`) Taylor expansion.
    fn barnes_hut_vector<'py>(
        &self,
        py: Python<'py>,
        targets: PyReadonlyArray2<'py, f64>,
        sources: PyReadonlyArray1<'py, f64>,
        config: BhConfig,
        self_ids: Option<PyReadonlyArray1<'py, i64>>,
    ) -> PyResult<BhVecReturn<'py>> {
        let (kernel_name, order, theta, param) = config;
        let t_pts = read_targets_2d(targets)?;
        let s_vals = sources.as_slice()?;
        let skip = read_self_ids(self_ids)?;

        let (vecs, stats): (Vec<[f64; 2]>, BarnesHutStats) = detached(py, || {
            with_vector_kernel!(
                kernel_name.as_str(),
                param,
                |k| eval_bh_order(
                    &self.inner,
                    s_vals,
                    &t_pts,
                    &k,
                    order,
                    theta,
                    skip.as_deref()
                ),
                format!("unsupported vector kernel/order pair ({kernel_name:?}, {order})")
            )
        })?;

        Ok((
            vec2_to_pyarray(py, vecs)?,
            (stats.direct_evals, stats.far_field_evals),
        ))
    }

    /// Evaluates a scalar-valued kernel (`gaussian`, `logarithmic`, `laplace`, `scalar_cauchy`,
    /// `matern32`) using an order-0 (`CentroidSummary`) or order-2 (`QuadraticSummary`) Taylor
    /// expansion.
    fn barnes_hut_scalar<'py>(
        &self,
        py: Python<'py>,
        targets: PyReadonlyArray2<'py, f64>,
        sources: PyReadonlyArray1<'py, f64>,
        config: BhConfig,
        self_ids: Option<PyReadonlyArray1<'py, i64>>,
    ) -> PyResult<BhScalarReturn<'py>> {
        let (kernel_name, order, theta, param) = config;
        let t_pts = read_targets_2d(targets)?;
        let s_vals = sources.as_slice()?;
        let skip = read_self_ids(self_ids)?;

        let (vals, stats): (Vec<f64>, BarnesHutStats) = detached(py, || {
            with_scalar_kernel!(
                kernel_name.as_str(),
                param,
                |k| eval_bh_order(
                    &self.inner,
                    s_vals,
                    &t_pts,
                    &k,
                    order,
                    theta,
                    skip.as_deref()
                ),
                format!("unsupported scalar kernel/order pair ({kernel_name:?}, {order})")
            )
        })?;

        Ok((
            PyArray1::from_vec(py, vals),
            (stats.direct_evals, stats.far_field_evals),
        ))
    }

    fn structure<'py>(&self, py: Python<'py>) -> PyResult<QuadStructureTuple<'py>> {
        let s = py.allow_threads(|| self.inner.structure());
        Ok((
            (s.n_points, s.n_nodes, s.height),
            (
                to_pyarray2(py, s.n_nodes, 4, node_ids_to_i64(&s.children))?,
                PyArray1::from_vec(py, node_ids_to_i64(&s.parent)),
                PyArray1::from_vec(py, widen_u32_slice(&s.depth)),
                PyArray1::from_vec(py, widen_u32_slice(&s.counts)),
                to_pyarray2(py, s.n_nodes, 2, s.cell_centers)?,
                PyArray1::from_vec(py, s.cell_sides),
                PyArray1::from_vec(py, s.total_weight),
                to_pyarray2(py, s.n_nodes, 2, s.centroids)?,
                to_pyarray2(py, s.n_points, 2, s.points)?,
                PyArray1::from_vec(py, s.weights),
            ),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_bh_order<K>(
    tree: &QuadTree,
    sources: &[f64],
    targets: &[[f64; 2]],
    kernel: &K,
    order: u8,
    theta: f64,
    self_ids: Option<&[PointId]>,
) -> Result<
    (
        Vec<<K as KernelSum<CentroidSummary>>::Output>,
        BarnesHutStats,
    ),
    TreeError,
>
where
    K: KernelSum<CentroidSummary>
        + KernelSum<QuadraticSummary, Output = <K as KernelSum<CentroidSummary>>::Output>,
{
    match order {
        0 => evaluate_barnes_hut::<CentroidSummary, _>(
            tree, sources, targets, kernel, theta, self_ids,
        ),
        2 => evaluate_barnes_hut::<QuadraticSummary, _>(
            tree, sources, targets, kernel, theta, self_ids,
        ),
        _ => Err(TreeError::InvalidParameter(format!(
            "unsupported Barnes-Hut order {order}; expected 0 or 2"
        ))),
    }
}
