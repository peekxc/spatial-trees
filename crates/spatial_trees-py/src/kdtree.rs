//! PyO3 bindings for [`spatial_trees_core::KdTree`].

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spatial_trees_core::{KdTree, LpMetric, Metric, MetricTree, SplitRule};

use crate::convert::{
    BoundsPair, CsrArrays, KnnArrays, csr_to_py, node_ids_to_i64, to_py_err, to_pyarray2,
    widen_u32, widen_u32_slice, widen_usize,
};

struct SendPtr(*const f64);
// SAFETY: Used only to transfer a read-only NumPy data pointer into `py.allow_threads`
// while the backing `PyArray2<f64>` is pinned alive by `PyKdTree::_borrowed_points`.
unsafe impl Send for SendPtr {}

struct SendMutSlice<T>(*mut T, usize);
// SAFETY: Used only inside `py.allow_threads` on freshly allocated, uniquely owned
// NumPy arrays before returning them to Python.
unsafe impl<T: Send> Send for SendMutSlice<T> {}

impl<T> SendMutSlice<T> {
    #[inline]
    unsafe fn as_slice_mut(&mut self) -> &mut [T] {
        if self.1 == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.0, self.1) }
        }
    }
}

type MetaTuple = (usize, usize, usize, u32);
type ArrayTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
);
type StructureTuple<'py> = (MetaTuple, ArrayTuple<'py>);

/// Compiled Rust $k$-d tree exposed to Python as `spatial_trees._core._KdTree`.
#[pyclass(name = "_KdTree", module = "spatial_trees._core")]
pub struct PyKdTree {
    pub(crate) inner: KdTree<LpMetric>,
    /// Keeps the caller's NumPy array alive when `copy_data=False`.
    /// Declared after `inner` so `inner` drops before this Python reference is released.
    _borrowed_points: Option<Py<PyArray2<f64>>>,
}

#[pymethods]
impl PyKdTree {
    #[new]
    #[pyo3(signature = (points, metric="euclidean", p=None, leaf_size=16, split_rule="sliding_midpoint", copy_data=true))]
    fn new(
        py: Python<'_>,
        points: Bound<'_, PyArray2<f64>>,
        metric: &str,
        p: Option<f64>,
        leaf_size: usize,
        split_rule: &str,
        copy_data: bool,
    ) -> PyResult<Self> {
        let lp = LpMetric::from_spec(metric, p).map_err(to_py_err)?;
        let rule = SplitRule::from_name(split_rule).map_err(to_py_err)?;
        let ro = points.readonly();
        let view = ro.as_array();
        if copy_data {
            let inner = py
                .allow_threads(|| KdTree::build(view, lp, leaf_size, rule))
                .map_err(to_py_err)?;
            Ok(Self {
                inner,
                _borrowed_points: None,
            })
        } else {
            let (n_points, dim) = view.dim();
            let Some(slice) = view.as_slice() else {
                return Err(PyValueError::new_err(
                    "copy_data=False requires a C-contiguous float64 array",
                ));
            };
            let ptr = SendPtr(slice.as_ptr());
            let inner = py
                .allow_threads(move || {
                    let raw = ptr;
                    // SAFETY: `points` is pinned alive in `_borrowed_points` for the entire
                    // lifetime of `Self`, and `inner` drops before `_borrowed_points`.
                    unsafe { KdTree::build_borrowed(raw.0, n_points, dim, lp, leaf_size, rule) }
                })
                .map_err(to_py_err)?;
            drop(ro);
            Ok(Self {
                inner,
                _borrowed_points: Some(points.unbind()),
            })
        }
    }

    #[getter]
    fn copy_data(&self) -> bool {
        !self.inner.is_borrowed()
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
    fn leaf_size(&self) -> usize {
        self.inner.leaf_size()
    }

    #[getter]
    fn metric(&self) -> String {
        self.inner.metric().name()
    }

    #[getter]
    fn split_rule(&self) -> &'static str {
        self.inner.split_rule().as_str()
    }

    #[getter]
    fn layout(&self) -> &'static str {
        self.inner.layout().as_str()
    }

    fn bounds<'py>(&self, py: Python<'py>) -> Option<BoundsPair<'py>> {
        self.inner.bounds().map(|(lo, hi)| {
            (
                PyArray1::from_vec(py, lo.to_vec()),
                PyArray1::from_vec(py, hi.to_vec()),
            )
        })
    }

    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let pts = py.allow_threads(|| self.inner.points_in_caller_order());
        to_pyarray2(py, self.inner.num_points(), self.inner.dim(), pts)
    }

    /// Computes exact or $(1 + \varepsilon)$-approximate $k$ nearest neighbors, writing
    /// directly into pre-allocated NumPy output buffers with the GIL released.
    #[pyo3(signature = (queries, k=1, eps=0.0))]
    fn query_knn<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f64>,
        k: usize,
        eps: f64,
    ) -> PyResult<KnnArrays<'py>> {
        let view = queries.as_array();
        let num_queries = view.nrows();
        let k_eff = k.min(self.inner.num_points());
        let len = num_queries * k_eff;

        // SAFETY: Every element is overwritten by `query_knn_approx_into_i64` before return.
        let idx_arr = unsafe { PyArray2::<i64>::new(py, [num_queries, k_eff], false) };
        let dist_arr = unsafe { PyArray2::<f64>::new(py, [num_queries, k_eff], false) };
        let mut idx_buf = SendMutSlice(idx_arr.data(), len);
        let mut dist_buf = SendMutSlice(dist_arr.data(), len);

        py.allow_threads(move || {
            // SAFETY: Both arrays are uniquely owned and live for the entire closure.
            let out_idx = unsafe { idx_buf.as_slice_mut() };
            let out_dist = unsafe { dist_buf.as_slice_mut() };
            self.inner
                .query_knn_approx_into_i64(view, k, eps, out_idx, out_dist)
        })
        .map_err(to_py_err)?;
        Ok((idx_arr, dist_arr))
    }

    /// Counts neighbors within closed radius `radius` using whole-box acceptance.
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

    /// Returns sorted point indices inside the closed $d$-dimensional box `[low, high]`.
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

    /// Computes all neighbors within closed radius `radius`, returning canonical CSR arrays.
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

    /// Reorders the node arena into `dfs`, `bfs`, or `veb` cache-oblivious layout.
    #[pyo3(signature = (layout="veb"))]
    fn compact(&mut self, py: Python<'_>, layout: &str) -> PyResult<()> {
        let lay = spatial_trees_core::TreeLayout::from_name(layout).map_err(to_py_err)?;
        py.allow_threads(|| self.inner.compact(lay));
        Ok(())
    }

    /// Exports a flat structural snapshot tuple for visualization and inspection.
    fn structure<'py>(&self, py: Python<'py>) -> PyResult<StructureTuple<'py>> {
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
                to_pyarray2(py, s.n_nodes, s.dim, s.aabb_mins)?,
                to_pyarray2(py, s.n_nodes, s.dim, s.aabb_maxs)?,
                to_pyarray2(py, s.n_points, s.dim, s.points)?,
            ),
        ))
    }
}
