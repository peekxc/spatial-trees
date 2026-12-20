//! PyO3 bindings for [`spatial_trees_core::NNDescent`].

use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spatial_trees_core::{GeneralMetric, NNDescent, NNDescentConfig, Precomputed};

use crate::kdtree::to_py_err;

type KnnPair<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>);
type CsrTriple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);
type StatsTuple = (u32, u64, u64, usize, usize);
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

#[allow(clippy::too_many_arguments)]
fn make_config(
    n_neighbors: usize,
    n_trees: Option<usize>,
    leaf_size: Option<usize>,
    max_candidates: Option<usize>,
    max_iters: Option<usize>,
    delta: f64,
    pruning_degree_multiplier: f64,
    diversify_prob: f64,
    seed: u64,
) -> NNDescentConfig {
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

fn knn_to_py<'py>(py: Python<'py>, res: spatial_trees_core::KnnResult) -> PyResult<KnnPair<'py>> {
    let idx_i64: Vec<i64> = res.indices.into_iter().map(i64::from).collect();
    let idx_arr = Array2::from_shape_vec((res.num_queries, res.k), idx_i64)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dist_arr = Array2::from_shape_vec((res.num_queries, res.k), res.distances)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((idx_arr.into_pyarray(py), dist_arr.into_pyarray(py)))
}

#[pymethods]
impl PyNNDescent {
    #[new]
    #[pyo3(signature = (
        points,
        n_neighbors=15,
        metric="euclidean",
        p=None,
        n_trees=None,
        leaf_size=None,
        max_candidates=None,
        max_iters=None,
        delta=0.001,
        pruning_degree_multiplier=1.5,
        diversify_prob=1.0,
        seed=42,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        n_neighbors: usize,
        metric: &str,
        p: Option<f64>,
        n_trees: Option<usize>,
        leaf_size: Option<usize>,
        max_candidates: Option<usize>,
        max_iters: Option<usize>,
        delta: f64,
        pruning_degree_multiplier: f64,
        diversify_prob: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let gm = GeneralMetric::from_spec(metric, p).map_err(to_py_err)?;
        let cfg = make_config(
            n_neighbors,
            n_trees,
            leaf_size,
            max_candidates,
            max_iters,
            delta,
            pruning_degree_multiplier,
            diversify_prob,
            seed,
        );
        let view = points.as_array();
        let inner = py
            .allow_threads(|| NNDescent::build(view, gm, cfg))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (
        matrix,
        n_neighbors=15,
        max_candidates=None,
        max_iters=None,
        delta=0.001,
        pruning_degree_multiplier=1.5,
        diversify_prob=1.0,
        seed=42,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_precomputed_square(
        py: Python<'_>,
        matrix: PyReadonlyArray2<'_, f64>,
        n_neighbors: usize,
        max_candidates: Option<usize>,
        max_iters: Option<usize>,
        delta: f64,
        pruning_degree_multiplier: f64,
        diversify_prob: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let view = matrix.as_array();
        let (n, m) = view.dim();
        if n != m {
            return Err(PyValueError::new_err(format!(
                "precomputed distance matrix must be square, got ({n}, {m})"
            )));
        }
        let flat: Vec<f64> = view.iter().copied().collect();
        let cfg = make_config(
            n_neighbors,
            Some(0),
            None,
            max_candidates,
            max_iters,
            delta,
            pruning_degree_multiplier,
            diversify_prob,
            seed,
        );
        let inner = py
            .allow_threads(|| {
                let pre = Precomputed::from_square(n, &flat)?;
                NNDescent::from_precomputed(pre, cfg)
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (
        n_points,
        condensed,
        n_neighbors=15,
        max_candidates=None,
        max_iters=None,
        delta=0.001,
        pruning_degree_multiplier=1.5,
        diversify_prob=1.0,
        seed=42,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_precomputed_condensed(
        py: Python<'_>,
        n_points: usize,
        condensed: PyReadonlyArray1<'_, f64>,
        n_neighbors: usize,
        max_candidates: Option<usize>,
        max_iters: Option<usize>,
        delta: f64,
        pruning_degree_multiplier: f64,
        diversify_prob: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let vals = condensed.as_slice()?.to_vec();
        let cfg = make_config(
            n_neighbors,
            Some(0),
            None,
            max_candidates,
            max_iters,
            delta,
            pruning_degree_multiplier,
            diversify_prob,
            seed,
        );
        let inner = py
            .allow_threads(|| {
                let pre = Precomputed::from_condensed(n_points, vals)?;
                NNDescent::from_precomputed(pre, cfg)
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
    fn n_neighbors(&self) -> usize {
        self.inner.n_neighbors()
    }

    #[getter]
    fn metric(&self) -> String {
        self.inner.metric_name()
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

    fn neighbor_graph<'py>(&self, py: Python<'py>) -> PyResult<KnnPair<'py>> {
        let res = self.inner.neighbor_graph();
        knn_to_py(py, res)
    }

    fn search_graph<'py>(&self, py: Python<'py>) -> CsrTriple<'py> {
        let csr = self.inner.search_graph();
        let indptr: Vec<i64> = csr.indptr.into_iter().map(|v| v as i64).collect();
        let indices: Vec<i64> = csr.indices.into_iter().map(i64::from).collect();
        (
            PyArray1::from_vec(py, indptr),
            PyArray1::from_vec(py, indices),
            PyArray1::from_vec(py, csr.data),
        )
    }

    #[pyo3(signature = (queries, k=10, epsilon=0.1))]
    fn query_knn<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f64>,
        k: usize,
        epsilon: f64,
    ) -> PyResult<KnnPair<'py>> {
        let view = queries.as_array();
        let res = py
            .allow_threads(|| self.inner.query_knn(view, k, epsilon))
            .map_err(to_py_err)?;
        knn_to_py(py, res)
    }

    fn structure<'py>(&self, py: Python<'py>) -> PyResult<StructureTuple<'py>> {
        let s = py.allow_threads(|| self.inner.structure());
        let idx_i64: Vec<i64> = s.neighbor_indices.into_iter().map(i64::from).collect();
        let idx_arr = Array2::from_shape_vec((s.n_points, s.k), idx_i64)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let dist_arr = Array2::from_shape_vec((s.n_points, s.k), s.neighbor_distances)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let deg_i64: Vec<i64> = s.search_degrees.into_iter().map(|v| v as i64).collect();
        let pts_2d = match s.points_2d {
            Some(buf) => {
                let arr = Array2::from_shape_vec((s.n_points, 2), buf)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                Some(arr.into_pyarray(py))
            }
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
            s.n_points,
            s.dim,
            s.k,
            s.metric,
            idx_arr.into_pyarray(py),
            dist_arr.into_pyarray(py),
            PyArray1::from_vec(py, deg_i64),
            stats,
            pts_2d,
        ))
    }
}
