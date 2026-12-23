//! PyO3 bindings for [`spatial_trees_core::SplitTree`].

use std::sync::Arc;

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use spatial_trees_core::{LpMetric, Metric, MetricTree, SplitTree, TreeLayout};

use crate::convert::{
    BoundsPair, CsrArrays, KnnArrays, csr_to_py, knn_to_py, node_ids_to_i64, to_py_err,
    to_pyarray2, widen_u32, widen_u32_slice, widen_usize,
};

type SplitMetaTuple = (usize, usize, usize, u32);
type SplitArrayTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
);
type SplitStructureTuple<'py> = (SplitMetaTuple, SplitArrayTuple<'py>);

/// Compiled Rust fair split tree exposed to Python as `spatial_trees._core._SplitTree`.
#[pyclass(name = "_SplitTree", module = "spatial_trees._core")]
pub struct PySplitTree {
    pub(crate) inner: Arc<SplitTree<LpMetric>>,
}

#[pymethods]
impl PySplitTree {
    #[new]
    #[pyo3(signature = (points, metric="euclidean", p=None))]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        metric: &str,
        p: Option<f64>,
    ) -> PyResult<Self> {
        let lp = LpMetric::from_spec(metric, p).map_err(to_py_err)?;
        let view = points.as_array();
        let tree = py
            .allow_threads(|| SplitTree::build(view, lp))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(tree),
        })
    }

    #[getter]
    fn n_points(&self) -> usize {
        self.inner.num_points()
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height()
    }

    #[getter]
    fn metric(&self) -> String {
        self.inner.metric().name()
    }

    #[getter]
    fn layout(&self) -> &'static str {
        self.inner.layout().as_str()
    }

    #[getter]
    fn root_radius(&self) -> f64 {
        self.inner.root_radius()
    }

    fn enclosing_radius(&self, node: i64) -> PyResult<f64> {
        if node < 0 || (node as usize) >= self.inner.num_nodes() {
            return Err(PyIndexError::new_err(format!(
                "node index {node} out of range for {} nodes",
                self.inner.num_nodes()
            )));
        }
        Ok(self.inner.enclosing_radius(node as u32))
    }

    fn bounds<'py>(&self, py: Python<'py>) -> Option<BoundsPair<'py>> {
        self.inner
            .bounds()
            .map(|(lo, hi)| (PyArray1::from_slice(py, lo), PyArray1::from_slice(py, hi)))
    }

    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let flat = py.allow_threads(|| self.inner.points_in_caller_order());
        to_pyarray2(py, self.inner.num_points(), self.inner.dim(), flat)
    }

    #[pyo3(signature = (layout="veb"))]
    fn compact(&mut self, py: Python<'_>, layout: &str) -> PyResult<()> {
        let lay = TreeLayout::from_name(layout).map_err(to_py_err)?;
        py.allow_threads(|| Arc::make_mut(&mut self.inner).compact(lay));
        Ok(())
    }

    fn verify_invariants(&self) -> PyResult<()> {
        self.inner.verify_invariants().map_err(to_py_err)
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
        let res = py
            .allow_threads(|| self.inner.query_knn_approx(view, k, eps))
            .map_err(to_py_err)?;
        knn_to_py(py, res)
    }

    fn query_radius<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f64>,
        radius: f64,
    ) -> PyResult<CsrArrays<'py>> {
        let view = queries.as_array();
        let csr = py
            .allow_threads(|| self.inner.query_radius(view, radius))
            .map_err(to_py_err)?;
        Ok(csr_to_py(py, csr))
    }

    fn count_radius<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f64>,
        radius: f64,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let view = queries.as_array();
        let out = py
            .allow_threads(|| self.inner.count_radius(view, radius).map(widen_usize))
            .map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, out))
    }

    fn query_box<'py>(
        &self,
        py: Python<'py>,
        low: PyReadonlyArray1<'py, f64>,
        high: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let lo = low.as_slice()?;
        let hi = high.as_slice()?;
        let out = py
            .allow_threads(|| self.inner.query_box(lo, hi).map(widen_u32))
            .map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, out))
    }

    fn structure<'py>(&self, py: Python<'py>) -> PyResult<SplitStructureTuple<'py>> {
        let s = py.allow_threads(|| self.inner.structure());
        Ok((
            (s.n_points, s.dim, s.n_nodes, s.height),
            (
                PyArray1::from_vec(py, node_ids_to_i64(&s.left)),
                PyArray1::from_vec(py, node_ids_to_i64(&s.right)),
                PyArray1::from_vec(py, node_ids_to_i64(&s.parent)),
                PyArray1::from_vec(py, widen_u32_slice(&s.depth)),
                PyArray1::from_vec(py, widen_u32_slice(&s.counts)),
                PyArray1::from_vec(py, node_ids_to_i64(&s.split_dim)),
                PyArray1::from_vec(py, s.split_val),
                PyArray1::from_vec(py, s.max_side),
                PyArray1::from_vec(py, s.radii),
                to_pyarray2(py, s.n_nodes, s.dim, s.aabb_mins)?,
                to_pyarray2(py, s.n_nodes, s.dim, s.aabb_maxs)?,
                to_pyarray2(py, s.n_points, s.dim, s.points)?,
            ),
        ))
    }
}
