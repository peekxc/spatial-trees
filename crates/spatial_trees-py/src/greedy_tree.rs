//! PyO3 bindings for [`spatial_trees_core::GreedyTree`] and greedy permutations.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use spatial_trees_core::{
    GreedyBuildOptions, GreedyMethod, GreedyMetric, GreedyTree, MetricTree, Precomputed,
    TreeLayout, compute_greedy_permutation_with_options,
};

use crate::convert::{
    CsrArrays, KnnArrays, csr_to_py, extract_square_matrix, knn_to_py, node_ids_to_i64, to_py_err,
    to_pyarray2, widen_u32, widen_u32_slice, widen_usize,
};

type PermArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);
type GreedyMetaTuple = (usize, usize, usize, u32);
type GreedyArrayTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
);
type GreedyStructureTuple<'py> = (GreedyMetaTuple, GreedyArrayTuple<'py>);

fn parse_greedy_opts(
    layout: &str,
    method: &str,
    approx: f64,
) -> PyResult<(TreeLayout, GreedyBuildOptions)> {
    let lay = TreeLayout::from_name(layout).map_err(to_py_err)?;
    let opts = GreedyBuildOptions {
        method: GreedyMethod::from_name(method).map_err(to_py_err)?,
        approx,
        max_points: None,
        min_radius: None,
    };
    opts.validate().map_err(to_py_err)?;
    Ok((lay, opts))
}

fn finish_greedy(py: Python<'_>, mut inner: GreedyTree, lay: TreeLayout) -> PyGreedyTree {
    if lay != TreeLayout::Dfs {
        py.allow_threads(|| inner.compact(lay));
    }
    PyGreedyTree { inner }
}

/// Compiled Rust binary greedy tree exposed as `spatial_trees._core._GreedyTree`.
#[pyclass(name = "_GreedyTree", module = "spatial_trees._core")]
pub struct PyGreedyTree {
    pub(crate) inner: GreedyTree,
}

#[pymethods]
impl PyGreedyTree {
    #[new]
    #[pyo3(signature = (points, metric="euclidean", p=None, start=0, layout="dfs", method="auto", approx=1.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        metric: &str,
        p: Option<f64>,
        start: usize,
        layout: &str,
        method: &str,
        approx: f64,
    ) -> PyResult<Self> {
        let gm = GreedyMetric::from_spec(metric, p).map_err(to_py_err)?;
        let (lay, opts) = parse_greedy_opts(layout, method, approx)?;
        let view = points.as_array();
        let inner = py
            .allow_threads(|| GreedyTree::build_with_options(view, gm, start, opts))
            .map_err(to_py_err)?;
        Ok(finish_greedy(py, inner, lay))
    }

    #[staticmethod]
    #[pyo3(signature = (matrix, start=0, layout="dfs", method="auto", approx=1.0))]
    fn from_square(
        py: Python<'_>,
        matrix: PyReadonlyArray2<'_, f64>,
        start: usize,
        layout: &str,
        method: &str,
        approx: f64,
    ) -> PyResult<Self> {
        let (lay, opts) = parse_greedy_opts(layout, method, approx)?;
        let (n, flat) = extract_square_matrix(matrix)?;
        let inner = py
            .allow_threads(|| {
                let pre = Precomputed::from_square(n, &flat)?;
                GreedyTree::from_precomputed_with_options(pre, start, opts)
            })
            .map_err(to_py_err)?;
        Ok(finish_greedy(py, inner, lay))
    }

    #[staticmethod]
    #[pyo3(signature = (n_points, condensed, start=0, layout="dfs", method="auto", approx=1.0))]
    fn from_condensed(
        py: Python<'_>,
        n_points: usize,
        condensed: PyReadonlyArray1<'_, f64>,
        start: usize,
        layout: &str,
        method: &str,
        approx: f64,
    ) -> PyResult<Self> {
        let (lay, opts) = parse_greedy_opts(layout, method, approx)?;
        let vals = condensed.as_slice()?.to_vec();
        let inner = py
            .allow_threads(|| {
                let pre = Precomputed::from_condensed(n_points, vals)?;
                GreedyTree::from_precomputed_with_options(pre, start, opts)
            })
            .map_err(to_py_err)?;
        Ok(finish_greedy(py, inner, lay))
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
        self.inner.metric_name()
    }

    #[getter]
    fn layout(&self) -> &'static str {
        self.inner.layout().as_str()
    }

    #[getter]
    fn approx(&self) -> f64 {
        self.inner.approx()
    }

    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let rows = if self.inner.dim() == 0 {
            0
        } else {
            self.inner.num_points()
        };
        to_pyarray2(py, rows, self.inner.dim(), self.inner.coords().to_vec())
    }

    #[pyo3(signature = (layout="veb"))]
    fn compact(&mut self, py: Python<'_>, layout: &str) -> PyResult<()> {
        let lay = TreeLayout::from_name(layout).map_err(to_py_err)?;
        py.allow_threads(|| self.inner.compact(lay));
        Ok(())
    }

    fn permutation<'py>(&self, py: Python<'py>) -> PermArrays<'py> {
        let p = self.inner.permutation();
        (
            PyArray1::from_vec(py, widen_u32_slice(&p.order)),
            PyArray1::from_vec(py, node_ids_to_i64(&p.predecessors)),
            PyArray1::from_vec(py, p.radii.clone()),
        )
    }

    fn prefix_net<'py>(&self, py: Python<'py>, k: usize) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_vec(py, widen_u32_slice(self.inner.prefix_net(k)))
    }

    fn net_at_radius<'py>(&self, py: Python<'py>, radius: f64) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_vec(py, widen_u32_slice(self.inner.net_at_radius(radius)))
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
            .allow_threads(|| self.inner.query_knn(view, k, eps))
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

    fn verify_invariants(&self) -> PyResult<()> {
        self.inner.verify_invariants().map_err(to_py_err)
    }

    fn structure<'py>(&self, py: Python<'py>) -> PyResult<GreedyStructureTuple<'py>> {
        let s = py.allow_threads(|| self.inner.structure());
        let pts_rows = if s.dim == 0 { 0 } else { s.n_points };
        Ok((
            (s.n_points, s.dim, s.n_nodes, s.height),
            (
                PyArray1::from_vec(py, node_ids_to_i64(&s.left)),
                PyArray1::from_vec(py, node_ids_to_i64(&s.right)),
                PyArray1::from_vec(py, node_ids_to_i64(&s.parent)),
                PyArray1::from_vec(py, widen_u32(s.depth)),
                PyArray1::from_vec(py, widen_u32(s.centers)),
                PyArray1::from_vec(py, s.radii),
                PyArray1::from_vec(py, widen_u32(s.permutation)),
                PyArray1::from_vec(py, node_ids_to_i64(&s.predecessors)),
                PyArray1::from_vec(py, s.insertion_radii),
                to_pyarray2(py, pts_rows, s.dim, s.points)?,
            ),
        ))
    }
}

/// Computes an exact or approximate greedy permutation directly without allocating a tree arena.
#[pyfunction]
#[pyo3(signature = (points, metric="euclidean", p=None, start=0, method="auto", approx=1.0, max_points=None, min_radius=None))]
#[allow(clippy::too_many_arguments)]
pub fn py_greedy_permutation<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'_, f64>,
    metric: &str,
    p: Option<f64>,
    start: usize,
    method: &str,
    approx: f64,
    max_points: Option<usize>,
    min_radius: Option<f64>,
) -> PyResult<PermArrays<'py>> {
    let gm = GreedyMetric::from_spec(metric, p).map_err(to_py_err)?;
    let opts = GreedyBuildOptions {
        method: GreedyMethod::from_name(method).map_err(to_py_err)?,
        approx,
        max_points,
        min_radius,
    };
    opts.validate().map_err(to_py_err)?;
    let view = points.as_array();
    let perm = py
        .allow_threads(|| compute_greedy_permutation_with_options(view, gm, start, opts))
        .map_err(to_py_err)?;
    Ok((
        PyArray1::from_vec(py, widen_u32(perm.order)),
        PyArray1::from_vec(py, node_ids_to_i64(&perm.predecessors)),
        PyArray1::from_vec(py, perm.radii),
    ))
}
