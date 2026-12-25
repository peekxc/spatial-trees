//! PyO3 bindings for [`spatial_trees_core::SplitTree`].

use std::sync::Arc;

use numpy::{PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use spatial_trees_core::{LpMetric, Metric, MetricTree, SplitTree, TreeLayout};

use crate::convert::{
    BoundsPair, detached, impl_py_tree, node_ids_to_i64, to_py_err, to_pyarray2, widen_u32_slice,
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

impl_py_tree!(
    PySplitTree,
    num_nodes,
    @knn(query_knn_approx),
    @radius,
    @box_query,
    @verify
);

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
        let tree = detached(py, || SplitTree::build(view, lp))?;
        Ok(Self {
            inner: Arc::new(tree),
        })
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
