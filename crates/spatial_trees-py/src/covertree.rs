//! PyO3 bindings for [`spatial_trees_core::CoverTree`].

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spatial_trees_core::{CoverMetric, CoverTree, MetricTree, PointId, Precomputed};

use crate::convert::{
    CsrArrays, KnnArrays, csr_to_py, extract_square_matrix, knn_to_py, node_ids_to_i64, to_py_err,
    to_pyarray2, widen_u32, widen_u32_slice, widen_usize,
};

type CoverMetaTuple = (usize, usize, usize, f64);
type CoverArrayTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<f64>>,
);
type CoverStructureTuple<'py> = (CoverMetaTuple, CoverArrayTuple<'py>);

/// Compiled Rust Simplified Nearest-Ancestor Cover Tree exposed as `spatial_trees._core._CoverTree`.
#[pyclass(name = "_CoverTree", module = "spatial_trees._core")]
pub struct PyCoverTree {
    pub(crate) inner: CoverTree,
}

#[pymethods]
impl PyCoverTree {
    #[new]
    #[pyo3(signature = (points, metric="euclidean", p=None, base=1.3))]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        metric: &str,
        p: Option<f64>,
        base: f64,
    ) -> PyResult<Self> {
        let cm = CoverMetric::from_spec(metric, p).map_err(to_py_err)?;
        let view = points.as_array();
        let inner = py
            .allow_threads(|| CoverTree::build(view, cm, base))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (matrix, base=1.3))]
    fn from_square(py: Python<'_>, matrix: PyReadonlyArray2<'_, f64>, base: f64) -> PyResult<Self> {
        let (n, flat) = extract_square_matrix(matrix)?;
        let inner = py
            .allow_threads(|| {
                let pre = Precomputed::from_square(n, &flat)?;
                CoverTree::from_precomputed(pre, base)
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (n_points, condensed, base=1.3))]
    fn from_condensed(
        py: Python<'_>,
        n_points: usize,
        condensed: PyReadonlyArray1<'_, f64>,
        base: f64,
    ) -> PyResult<Self> {
        let vals: Vec<f64> = condensed.as_slice()?.to_vec();
        let inner = py
            .allow_threads(|| {
                let pre = Precomputed::from_condensed(n_points, vals)?;
                CoverTree::from_precomputed(pre, base)
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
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
        self.inner.num_logical_nodes()
    }

    #[getter]
    fn n_arena_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[getter]
    fn base(&self) -> f64 {
        self.inner.base()
    }

    #[getter]
    fn metric(&self) -> String {
        self.inner.metric().name()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height()
    }

    #[getter]
    fn root_radius(&self) -> f64 {
        self.inner.root_radius()
    }

    #[getter]
    fn level_range(&self) -> Option<(i32, i32)> {
        self.inner.level_range()
    }

    fn level_counts(&self) -> Vec<(i32, usize)> {
        self.inner.level_counts()
    }

    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let rows = if self.inner.dim() == 0 {
            0
        } else {
            self.inner.num_points()
        };
        to_pyarray2(py, rows, self.inner.dim(), self.inner.coords().to_vec())
    }

    fn net_at_level<'py>(&self, py: Python<'py>, level: i32) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_vec(py, widen_u32(self.inner.net_at_level(level)))
    }

    fn net_at_radius<'py>(
        &self,
        py: Python<'py>,
        radius: f64,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let ids = py
            .allow_threads(|| self.inner.net_at_radius(radius))
            .map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, widen_u32(ids)))
    }

    fn insert<'py>(
        &mut self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let view = points.as_array();
        let ids = py
            .allow_threads(|| self.inner.insert(view))
            .map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, widen_u32(ids)))
    }

    fn remove(&mut self, py: Python<'_>, indices: PyReadonlyArray1<'_, i64>) -> PyResult<()> {
        let slice = indices.as_slice()?;
        let mut ids = Vec::with_capacity(slice.len());
        for &idx in slice {
            if idx < 0 || idx as usize >= self.inner.num_points() {
                return Err(PyValueError::new_err(format!(
                    "point index {idx} out of range for n_points={}",
                    self.inner.num_points()
                )));
            }
            ids.push(idx as PointId);
        }
        py.allow_threads(|| self.inner.remove(&ids))
            .map_err(to_py_err)
    }

    fn compact(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.compact());
    }

    fn verify_invariants(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.verify_invariants())
            .map_err(to_py_err)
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

    fn structure<'py>(&self, py: Python<'py>) -> PyResult<CoverStructureTuple<'py>> {
        let s = py.allow_threads(|| self.inner.structure());
        let pts_rows = if s.dim == 0 { 0 } else { s.n_points };
        Ok((
            (s.n_points, s.dim, s.n_nodes, s.base),
            (
                PyArray1::from_vec(py, widen_u32_slice(&s.point_ids)),
                PyArray1::from_vec(py, node_ids_to_i64(&s.parent)),
                PyArray1::from_vec(py, s.level.iter().map(|&l| i64::from(l)).collect()),
                PyArray1::from_vec(py, s.max_dist),
                PyArray1::from_vec(py, widen_u32_slice(&s.counts)),
                to_pyarray2(py, pts_rows, s.dim, s.points)?,
            ),
        ))
    }
}
