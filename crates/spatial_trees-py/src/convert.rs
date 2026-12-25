//! Shared NumPy / PyO3 conversion helpers and return type aliases.

use std::borrow::Cow;

use ndarray::Array2;
use numpy::{Element, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spatial_trees_core::{
    CsrGraph, KnnResult, MstResult, NULL_NODE, PointId, Precomputed, TraversalConfig,
    TraversalOrder, TraversalStats, TreeError,
};

pub(crate) type KnnArrays<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>);
pub(crate) type BoundsPair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);
pub(crate) type CsrArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);
pub(crate) type EdgesAndWeights<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray1<f64>>);
pub(crate) type StatsTuple = (u64, u64, u64, u32);
pub(crate) type ConfigTuple = (String, bool, f64, bool);
pub(crate) type DualKnnReturn<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f64>>,
    StatsTuple,
);
pub(crate) type DualRadiusReturn<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    StatsTuple,
);
pub(crate) type MstReturn<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<f64>>,
    StatsTuple,
);

#[inline]
pub(crate) fn to_py_err(err: TreeError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

#[inline]
pub(crate) fn detached<T, F>(py: Python<'_>, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> Result<T, TreeError> + Send,
{
    py.allow_threads(f).map_err(to_py_err)
}

#[inline]
pub(crate) fn to_u32_id(val: i64, label: &str) -> PyResult<PointId> {
    PointId::try_from(val).map_err(|_| {
        PyValueError::new_err(format!(
            "{label} must be in 0..={}, got {val}",
            PointId::MAX
        ))
    })
}

#[inline]
pub(crate) fn widen_u32(ids: Vec<u32>) -> Vec<i64> {
    ids.into_iter().map(i64::from).collect()
}

#[inline]
pub(crate) fn widen_u32_slice(ids: &[u32]) -> Vec<i64> {
    ids.iter().map(|&id| i64::from(id)).collect()
}

#[inline]
pub(crate) fn widen_usize(vals: Vec<usize>) -> Vec<i64> {
    vals.into_iter().map(|v| v as i64).collect()
}

#[inline]
pub(crate) fn node_ids_to_i64(ids: &[u32]) -> Vec<i64> {
    ids.iter()
        .map(|&id| if id == NULL_NODE { -1 } else { i64::from(id) })
        .collect()
}

#[inline]
pub(crate) fn stats_to_tuple(s: TraversalStats) -> StatsTuple {
    (s.base_cases, s.node_scores, s.prunes, s.rounds)
}

pub(crate) fn build_config(config: ConfigTuple) -> PyResult<TraversalConfig> {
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

pub(crate) fn to_pyarray2<'py, T: Element>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    data: Vec<T>,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let arr = Array2::from_shape_vec((rows, cols), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

pub(crate) fn knn_to_py<'py>(py: Python<'py>, res: KnnResult) -> PyResult<KnnArrays<'py>> {
    let idx = to_pyarray2(py, res.num_queries, res.k, widen_u32(res.indices))?;
    let dist = to_pyarray2(py, res.num_queries, res.k, res.distances)?;
    Ok((idx, dist))
}

pub(crate) fn csr_to_py<'py>(py: Python<'py>, csr: CsrGraph) -> CsrArrays<'py> {
    (
        PyArray1::from_vec(py, widen_usize(csr.indptr)),
        PyArray1::from_vec(py, widen_u32(csr.indices)),
        PyArray1::from_vec(py, csr.data),
    )
}

pub(crate) fn pairs_u32_to_py<'py>(
    py: Python<'py>,
    pairs: &[[u32; 2]],
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let mut flat = Vec::with_capacity(pairs.len() * 2);
    for &[u, v] in pairs {
        flat.push(i64::from(u));
        flat.push(i64::from(v));
    }
    to_pyarray2(py, pairs.len(), 2, flat)
}

pub(crate) fn vec2_to_pyarray<'py>(
    py: Python<'py>,
    vecs: Vec<[f64; 2]>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let m = vecs.len();
    to_pyarray2(py, m, 2, vecs.into_flattened())
}

pub(crate) fn mst_to_py<'py>(py: Python<'py>, res: MstResult) -> PyResult<MstReturn<'py>> {
    let edges_arr = pairs_u32_to_py(py, &res.edges)?;
    Ok((
        edges_arr,
        PyArray1::from_vec(py, res.weights),
        stats_to_tuple(res.stats),
    ))
}

pub(crate) fn read_fixed_rows<const K: usize>(
    arr: PyReadonlyArray2<'_, f64>,
    name: &str,
) -> PyResult<Vec<[f64; K]>> {
    let view = arr.as_array();
    if view.ncols() != K {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (m, {K}), got {:?}",
            view.dim()
        )));
    }
    Ok(view
        .rows()
        .into_iter()
        .map(|r| std::array::from_fn(|j| r[j]))
        .collect())
}

pub(crate) fn with_square_precomputed<T, F>(
    py: Python<'_>,
    matrix: PyReadonlyArray2<'_, f64>,
    f: F,
) -> PyResult<T>
where
    T: Send,
    F: FnOnce(Precomputed) -> Result<T, TreeError> + Send,
{
    let view = matrix.as_array();
    let (n, m) = view.dim();
    if n != m {
        return Err(PyValueError::new_err(format!(
            "precomputed distance matrix must be square, got ({n}, {m})"
        )));
    }
    let flat: Cow<'_, [f64]> = match view.as_slice() {
        Some(slice) => Cow::Borrowed(slice),
        None => Cow::Owned(view.iter().copied().collect()),
    };
    detached(py, || {
        let pre = Precomputed::from_square(n, &flat)?;
        f(pre)
    })
}

pub(crate) fn with_condensed_precomputed<T, F>(
    py: Python<'_>,
    n_points: usize,
    condensed: PyReadonlyArray1<'_, f64>,
    f: F,
) -> PyResult<T>
where
    T: Send,
    F: FnOnce(Precomputed) -> Result<T, TreeError> + Send,
{
    let vals = condensed.as_slice()?.to_vec();
    detached(py, || {
        let pre = Precomputed::from_condensed(n_points, vals)?;
        f(pre)
    })
}

/// Emits shared PyO3 getters and query methods on spatial tree wrapper classes using
/// `pyo3/multiple-pymethods`, keeping tree-specific `#[pymethods]` formatted by `rustfmt`.
macro_rules! impl_py_tree {
    ($ty:ident, $nodes_fn:ident $(, @$feat:ident $(($arg:ident))? )* $(,)?) => {
        #[pymethods]
        impl $ty {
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
                self.inner.$nodes_fn()
            }

            #[getter]
            fn height(&self) -> u32 {
                self.inner.height()
            }
        }
        $(crate::convert::impl_py_tree!(@emit $ty, $feat $(($arg))?);)*
    };
    (@emit $ty:ident, knn($knn_fn:ident)) => {
        #[pymethods]
        impl $ty {
            #[pyo3(signature = (queries, k=1, eps=0.0))]
            fn query_knn<'py>(
                &self,
                py: Python<'py>,
                queries: numpy::PyReadonlyArray2<'py, f64>,
                k: usize,
                eps: f64,
            ) -> PyResult<crate::convert::KnnArrays<'py>> {
                let view = queries.as_array();
                let res = crate::convert::detached(py, || self.inner.$knn_fn(view, k, eps))?;
                crate::convert::knn_to_py(py, res)
            }
        }
    };
    (@emit $ty:ident, radius) => {
        #[pymethods]
        impl $ty {
            fn query_radius<'py>(
                &self,
                py: Python<'py>,
                queries: numpy::PyReadonlyArray2<'py, f64>,
                radius: f64,
            ) -> PyResult<crate::convert::CsrArrays<'py>> {
                let view = queries.as_array();
                let csr = crate::convert::detached(py, || self.inner.query_radius(view, radius))?;
                Ok(crate::convert::csr_to_py(py, csr))
            }

            fn count_radius<'py>(
                &self,
                py: Python<'py>,
                queries: numpy::PyReadonlyArray2<'py, f64>,
                radius: f64,
            ) -> PyResult<Bound<'py, numpy::PyArray1<i64>>> {
                let view = queries.as_array();
                let out = crate::convert::detached(py, || {
                    self.inner
                        .count_radius(view, radius)
                        .map(crate::convert::widen_usize)
                })?;
                Ok(numpy::PyArray1::from_vec(py, out))
            }
        }
    };
    (@emit $ty:ident, box_query) => {
        #[pymethods]
        impl $ty {
            fn query_box<'py>(
                &self,
                py: Python<'py>,
                low: numpy::PyReadonlyArray1<'py, f64>,
                high: numpy::PyReadonlyArray1<'py, f64>,
            ) -> PyResult<Bound<'py, numpy::PyArray1<i64>>> {
                let lo = low.as_slice()?;
                let hi = high.as_slice()?;
                let out = crate::convert::detached(py, || {
                    self.inner
                        .query_box(lo, hi)
                        .map(crate::convert::widen_u32)
                })?;
                Ok(numpy::PyArray1::from_vec(py, out))
            }
        }
    };
    (@emit $ty:ident, verify) => {
        #[pymethods]
        impl $ty {
            fn verify_invariants(&self, py: Python<'_>) -> PyResult<()> {
                crate::convert::detached(py, || self.inner.verify_invariants())
            }
        }
    };
}

/// Dispatches a built-in 2D vector kernel name (`inverse_square`, `inverse_distance`, `cauchy`)
/// to a monomorphized evaluation expression with zero runtime overhead per interaction.
macro_rules! with_vector_kernel {
    ($name:expr, $param:expr, |$k:ident| $body:expr, $err:expr) => {
        match $name {
            "inverse_square" => {
                let $k = spatial_trees_core::InverseSquareKernel::new($param);
                $body
            }
            "inverse_distance" => {
                let $k = spatial_trees_core::InverseDistanceKernel::new($param);
                $body
            }
            "cauchy" => {
                let $k = spatial_trees_core::CauchyKernel::new($param);
                $body
            }
            _ => Err(spatial_trees_core::TreeError::InvalidParameter($err)),
        }
    };
}

/// Dispatches a built-in 2D scalar kernel name (`gaussian`, `logarithmic`, `laplace`,
/// `scalar_cauchy`, `matern32`) to a monomorphized evaluation expression.
macro_rules! with_scalar_kernel {
    ($name:expr, $param:expr, |$k:ident| $body:expr, $err:expr) => {
        match $name {
            "gaussian" => {
                let $k = spatial_trees_core::GaussianKernel::new($param);
                $body
            }
            "logarithmic" => {
                let $k = spatial_trees_core::LogarithmicKernel::new($param);
                $body
            }
            "laplace" => {
                let $k = spatial_trees_core::LaplaceKernel::new($param);
                $body
            }
            "scalar_cauchy" => {
                let $k = spatial_trees_core::ScalarCauchyKernel::new($param);
                $body
            }
            "matern32" => {
                let $k = spatial_trees_core::Matern32Kernel::new($param);
                $body
            }
            _ => Err(spatial_trees_core::TreeError::InvalidParameter($err)),
        }
    };
}

pub(crate) use {impl_py_tree, with_scalar_kernel, with_vector_kernel};
