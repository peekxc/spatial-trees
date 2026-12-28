//! PyO3 bindings for [`spatial_trees_core::NNDescent`].

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use spatial_trees_core::{GeneralMetric, NNDescent, NNDescentConfig};

use crate::convert::{
    CsrArrays, KnnArrays, csr_to_py, detached, knn_to_py, to_py_err, to_pyarray2, widen_u32,
    widen_usize, with_condensed_precomputed, with_square_precomputed,
};

type StatsTuple = (u32, u64, u64, usize, usize);
type NNDescentConfigTuple = (
    usize,
    Option<usize>,
    Option<usize>,
    Option<usize>,
    Option<usize>,
    f64,
    f64,
    f64,
    u64,
);
type StructureTuple<'py> = (
    usize,
    usize,
    usize,
    String,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<i64>>,
    StatsTuple,
    Option<Bound<'py, PyArray2<f64>>>,
);

#[pyclass(name = "NNDescent", module = "spatial_trees._core")]
pub struct PyNNDescent {
    pub(crate) inner: NNDescent,
}

fn unpack_config(cfg: NNDescentConfigTuple) -> NNDescentConfig {
    let (
        n_neighbors,
        n_trees,
        leaf_size,
        max_candidates,
        max_iters,
        delta,
        pruning_degree_multiplier,
        diversify_prob,
        seed,
    ) = cfg;
    NNDescentConfig {
        n_neighbors,
        n_trees,
        leaf_size,
        max_candidates,
        max_iters,
        delta,
        pruning_degree_multiplier,
        diversify_prob,
        seed,
    }
}

#[pymethods]
impl PyNNDescent {
    #[new]
    #[pyo3(signature = (points, config, metric="euclidean", p=None))]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        config: NNDescentConfigTuple,
        metric: &str,
        p: Option<f64>,
    ) -> PyResult<Self> {
        let gm = GeneralMetric::from_spec(metric, p).map_err(to_py_err)?;
        let cfg = unpack_config(config);
        let view = points.as_array();
        let inner = detached(py, || NNDescent::build(view, gm, cfg))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_precomputed_square(
        py: Python<'_>,
        matrix: PyReadonlyArray2<'_, f64>,
        config: NNDescentConfigTuple,
    ) -> PyResult<Self> {
        let cfg = unpack_config(config);
        let inner =
            with_square_precomputed(py, matrix, |pre| NNDescent::from_precomputed(pre, cfg))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_precomputed_condensed(
        py: Python<'_>,
        n_points: usize,
        condensed: PyReadonlyArray1<'_, f64>,
        config: NNDescentConfigTuple,
    ) -> PyResult<Self> {
        let cfg = unpack_config(config);
        let inner = with_condensed_precomputed(py, n_points, condensed, |pre| {
            NNDescent::from_precomputed(pre, cfg)
        })?;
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
    fn n_neighbors(&self) -> usize {
        self.inner.n_neighbors()
    }

    #[getter]
    fn metric(&self) -> String {
        self.inner.metric_name()
    }

    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let rows = if self.inner.dim() == 0 {
            0
        } else {
            self.inner.num_points()
        };
        to_pyarray2(py, rows, self.inner.dim(), self.inner.coords().to_vec())
    }

    fn condensed_distances<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .condensed_distances()
            .map(|s| PyArray1::from_slice(py, s))
    }

    #[getter]
    fn stats(&self) -> StatsTuple {
        let s = self.inner.stats();
        (
            s.iterations,
            s.distance_evals,
            s.graph_updates,
            s.n_trees,
            s.search_graph_edges,
        )
    }

    fn neighbor_graph<'py>(&self, py: Python<'py>) -> PyResult<KnnArrays<'py>> {
        knn_to_py(py, self.inner.neighbor_graph())
    }

    fn search_graph<'py>(&self, py: Python<'py>) -> CsrArrays<'py> {
        csr_to_py(py, self.inner.search_graph())
    }

    #[pyo3(signature = (queries, k=10, epsilon=0.1))]
    fn query_knn<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f64>,
        k: usize,
        epsilon: f64,
    ) -> PyResult<KnnArrays<'py>> {
        let view = queries.as_array();
        let res = py
            .allow_threads(|| self.inner.query_knn(view, k, epsilon))
            .map_err(to_py_err)?;
        knn_to_py(py, res)
    }

    fn structure<'py>(&self, py: Python<'py>) -> PyResult<StructureTuple<'py>> {
        let s = py.allow_threads(|| self.inner.structure());
        let idx_arr = to_pyarray2(py, s.n_points, s.k, widen_u32(s.neighbor_indices))?;
        let dist_arr = to_pyarray2(py, s.n_points, s.k, s.neighbor_distances)?;
        let deg_arr = PyArray1::from_vec(py, widen_usize(s.search_degrees));
        let pts_2d = match s.points_2d {
            Some(buf) => Some(to_pyarray2(py, s.n_points, 2, buf)?),
            None => None,
        };
        let stats = (
            s.stats.iterations,
            s.stats.distance_evals,
            s.stats.graph_updates,
            s.stats.n_trees,
            s.stats.search_graph_edges,
        );
        Ok((
            s.n_points, s.dim, s.k, s.metric, idx_arr, dist_arr, deg_arr, stats, pts_2d,
        ))
    }
}
