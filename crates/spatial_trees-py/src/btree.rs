//! PyO3 bindings for [`spatial_trees_core::BTree`], [`spatial_trees_core::SpatialBTree`],
//! and Morton/Hilbert space-filling curve keys.

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spatial_trees_core::{
    BTree, OrderedF64, OrderedIndex, SpatialBTree, hilbert_decode_2d, hilbert_encode_2d,
    morton_decode_2d, morton_decode_3d, morton_encode_2d, morton_encode_3d,
};

use crate::convert::{
    node_ids_to_i64, read_fixed_rows, to_py_err, vec2_to_pyarray, widen_u32, widen_usize,
};

type BTreeMetaTuple = (usize, usize, usize, u32);
type ActivePointsTuple<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray2<f64>>);
type CsrBoxBatch<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);
type BTreeArrayTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);
type BTreeStructureTuple<'py> = (BTreeMetaTuple, BTreeArrayTuple<'py>);
type RangeScanTuple<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
);
type KeyValArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>);
type U32Pair<'py> = (Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<u32>>);
type U32Triple<'py> = (
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
);

fn check_finite(val: f64, name: &str) -> PyResult<f64> {
    if !val.is_finite() {
        return Err(PyValueError::new_err(format!("{name} must be finite")));
    }
    Ok(val)
}

fn to_u32_id(val: i64, name: &str) -> PyResult<u32> {
    u32::try_from(val)
        .map_err(|_| PyValueError::new_err(format!("{name} must fit in uint32, got {val}")))
}

fn read_kv_pairs<V>(
    keys: PyReadonlyArray1<'_, f64>,
    values: Option<PyReadonlyArray1<'_, i64>>,
    map_val: impl Fn(u32) -> V,
    default_val: impl Fn(usize) -> V,
) -> PyResult<Vec<(OrderedF64, V)>> {
    let k_slice = keys.as_slice()?;
    let mut out = Vec::with_capacity(k_slice.len());
    match values {
        Some(v_arr) => {
            let v_slice = v_arr.as_slice()?;
            if v_slice.len() != k_slice.len() {
                return Err(PyValueError::new_err(format!(
                    "values length {} != keys length {}",
                    v_slice.len(),
                    k_slice.len()
                )));
            }
            for (&k, &v) in k_slice.iter().zip(v_slice.iter()) {
                out.push((
                    OrderedF64(check_finite(k, "keys")?),
                    map_val(to_u32_id(v, "values")?),
                ));
            }
        }
        None => {
            for (i, &k) in k_slice.iter().enumerate() {
                out.push((OrderedF64(check_finite(k, "keys")?), default_val(i)));
            }
        }
    }
    Ok(out)
}

fn items_to_py<'py>(py: Python<'py>, items: Vec<(OrderedF64, u32)>) -> KeyValArrays<'py> {
    let ks: Vec<f64> = items.iter().map(|&(k, _)| k.0).collect();
    let vs: Vec<i64> = items.iter().map(|&(_, v)| i64::from(v)).collect();
    (PyArray1::from_vec(py, ks), PyArray1::from_vec(py, vs))
}

fn encode_2d<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'py, u32>,
    ys: PyReadonlyArray1<'py, u32>,
    encode: impl Fn(u32, u32) -> PyResult<u64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let (x_s, y_s) = (xs.as_slice()?, ys.as_slice()?);
    if x_s.len() != y_s.len() {
        return Err(PyValueError::new_err(
            "xs and ys must have identical length",
        ));
    }
    let mut out = Vec::with_capacity(x_s.len());
    for (&x, &y) in x_s.iter().zip(y_s.iter()) {
        out.push(encode(x, y)?);
    }
    Ok(PyArray1::from_vec(py, out))
}

fn decode_2d<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, u64>,
    decode: impl Fn(u64) -> PyResult<(u32, u32)>,
) -> PyResult<U32Pair<'py>> {
    let c_s = codes.as_slice()?;
    let mut xs = Vec::with_capacity(c_s.len());
    let mut ys = Vec::with_capacity(c_s.len());
    for &c in c_s {
        let (x, y) = decode(c)?;
        xs.push(x);
        ys.push(y);
    }
    Ok((PyArray1::from_vec(py, xs), PyArray1::from_vec(py, ys)))
}

/// Compiled Rust arena order-statistic B-tree exposed as `spatial_trees._core._BTree`.
#[pyclass(name = "_BTree", module = "spatial_trees._core")]
pub struct PyBTree {
    inner: BTree<OrderedF64>,
}

#[pymethods]
impl PyBTree {
    #[new]
    #[pyo3(signature = (keys=None, values=None, order=16))]
    fn new(
        py: Python<'_>,
        keys: Option<PyReadonlyArray1<'_, f64>>,
        values: Option<PyReadonlyArray1<'_, i64>>,
        order: usize,
    ) -> PyResult<Self> {
        let Some(k_arr) = keys else {
            return Ok(Self {
                inner: BTree::new(order).map_err(to_py_err)?,
            });
        };
        let entries = read_kv_pairs(k_arr, values, |v| v, |i| i as u32)?;
        let inner = py
            .allow_threads(|| BTree::bulk_load(&entries, order))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_entries(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn order(&self) -> usize {
        self.inner.order()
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
    fn bounds(&self) -> Option<(f64, f64)> {
        self.inner.bounds().map(|(lo, hi)| (lo.0, hi.0))
    }

    #[pyo3(signature = (keys, values=None))]
    fn insert(
        &mut self,
        py: Python<'_>,
        keys: PyReadonlyArray1<'_, f64>,
        values: Option<PyReadonlyArray1<'_, i64>>,
    ) -> PyResult<()> {
        let entries = read_kv_pairs(keys, values, |v| v, |_| 0)?;
        py.allow_threads(|| self.inner.insert(&entries));
        Ok(())
    }

    #[pyo3(signature = (keys, values=None))]
    fn remove<'py>(
        &mut self,
        py: Python<'py>,
        keys: PyReadonlyArray1<'py, f64>,
        values: Option<PyReadonlyArray1<'py, i64>>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let targets = read_kv_pairs(keys, values, Some, |_| None)?;
        let mask = py.allow_threads(|| self.inner.remove(&targets));
        Ok(PyArray1::from_vec(py, mask))
    }

    fn count_range(&self, low: f64, high: f64) -> PyResult<usize> {
        let lo = OrderedF64(check_finite(low, "low")?);
        let hi = OrderedF64(check_finite(high, "high")?);
        self.inner.count_range(lo, hi).map_err(to_py_err)
    }

    fn slice<'py>(&self, py: Python<'py>, start: usize, end: usize) -> KeyValArrays<'py> {
        items_to_py(py, py.allow_threads(|| self.inner.slice(start, end)))
    }

    fn contains(&self, key: f64) -> PyResult<bool> {
        Ok(self.inner.contains(OrderedF64(check_finite(key, "key")?)))
    }

    fn rank(&self, key: f64) -> PyResult<usize> {
        Ok(self.inner.rank(OrderedF64(check_finite(key, "key")?)))
    }

    fn select(&self, index: usize) -> PyResult<(f64, i64)> {
        let (k, v) = self.inner.select(index).map_err(to_py_err)?;
        Ok((k.0, i64::from(v)))
    }

    fn predecessor(&self, key: f64) -> PyResult<Option<(f64, i64)>> {
        let k = OrderedF64(check_finite(key, "key")?);
        Ok(self
            .inner
            .predecessor(k)
            .map(|(pk, pv)| (pk.0, i64::from(pv))))
    }

    fn successor(&self, key: f64) -> PyResult<Option<(f64, i64)>> {
        let k = OrderedF64(check_finite(key, "key")?);
        Ok(self
            .inner
            .successor(k)
            .map(|(sk, sv)| (sk.0, i64::from(sv))))
    }

    fn range_scan<'py>(
        &self,
        py: Python<'py>,
        lows: PyReadonlyArray1<'py, f64>,
        highs: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<RangeScanTuple<'py>> {
        let (lo_slice, hi_slice) = (lows.as_slice()?, highs.as_slice()?);
        if lo_slice.len() != hi_slice.len() {
            return Err(PyValueError::new_err(format!(
                "lows length {} != highs length {}",
                lo_slice.len(),
                hi_slice.len()
            )));
        }
        let mut pairs = Vec::with_capacity(lo_slice.len());
        for (&l, &h) in lo_slice.iter().zip(hi_slice.iter()) {
            pairs.push((
                OrderedF64(check_finite(l, "lows")?),
                OrderedF64(check_finite(h, "highs")?),
            ));
        }
        let (indptr, ks, vs) = py
            .allow_threads(|| {
                let mut indptr = Vec::with_capacity(pairs.len() + 1);
                indptr.push(0i64);
                let mut ks = Vec::new();
                let mut vs = Vec::new();
                for (l, h) in pairs {
                    for (k, v) in self.inner.range_scan(l, h)? {
                        ks.push(k.0);
                        vs.push(i64::from(v));
                    }
                    indptr.push(ks.len() as i64);
                }
                Ok::<_, spatial_trees_core::TreeError>((indptr, ks, vs))
            })
            .map_err(to_py_err)?;
        Ok((
            PyArray1::from_vec(py, indptr),
            PyArray1::from_vec(py, ks),
            PyArray1::from_vec(py, vs),
        ))
    }

    fn entries<'py>(&self, py: Python<'py>) -> KeyValArrays<'py> {
        items_to_py(py, py.allow_threads(|| self.inner.entries()))
    }

    fn verify_invariants(&self) -> PyResult<()> {
        self.inner.verify_invariants().map_err(to_py_err)
    }

    fn structure<'py>(&self, py: Python<'py>) -> BTreeStructureTuple<'py> {
        let s = py.allow_threads(|| self.inner.structure());
        (
            (s.n_entries, s.n_nodes, s.order, s.height),
            (
                PyArray1::from_vec(py, node_ids_to_i64(&s.parent)),
                PyArray1::from_vec(py, widen_u32(s.depth)),
                PyArray1::from_vec(py, widen_u32(s.key_counts)),
                PyArray1::from_vec(py, widen_u32(s.subtree_sizes)),
                PyArray1::from_vec(py, s.min_keys),
                PyArray1::from_vec(py, s.max_keys),
            ),
        )
    }
}

/// Dynamic 2D Morton-keyed spatial B-tree exposed as `spatial_trees._core._SpatialBTree`.
#[pyclass(name = "_SpatialBTree", module = "spatial_trees._core")]
pub struct PySpatialBTree {
    inner: SpatialBTree,
}

#[pymethods]
impl PySpatialBTree {
    #[new]
    #[pyo3(signature = (points, bounds=None, order=16))]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        bounds: Option<(f64, f64, f64, f64)>,
        order: usize,
    ) -> PyResult<Self> {
        let pts = read_fixed_rows::<2>(points, "points")?;
        let b = bounds.map(|(x0, y0, x1, y1)| ([x0, y0], [x1, y1]));
        let inner = py
            .allow_threads(|| SpatialBTree::build(&pts, b, order))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_points(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn order(&self) -> usize {
        self.inner.order()
    }

    #[getter]
    fn bounds(&self) -> (f64, f64, f64, f64) {
        let (lo, hi) = self.inner.bounds();
        (lo[0], lo[1], hi[0], hi[1])
    }

    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.num_nodes()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height()
    }

    fn active_points<'py>(&self, py: Python<'py>) -> PyResult<ActivePointsTuple<'py>> {
        let (ids, pts) = py.allow_threads(|| self.inner.active_points());
        Ok((
            PyArray1::from_vec(py, widen_u32(ids)),
            vec2_to_pyarray(py, pts)?,
        ))
    }

    fn insert<'py>(
        &mut self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let pts = read_fixed_rows::<2>(points, "points")?;
        let ids = py
            .allow_threads(|| self.inner.insert(&pts))
            .map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, widen_u32(ids)))
    }

    fn remove<'py>(
        &mut self,
        py: Python<'py>,
        point_ids: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let slice = point_ids.as_slice()?;
        let mut ids = Vec::with_capacity(slice.len());
        for &pid in slice {
            ids.push(to_u32_id(pid, "point_ids")?);
        }
        Ok(PyArray1::from_vec(
            py,
            py.allow_threads(|| self.inner.remove(&ids)),
        ))
    }

    fn query_box<'py>(
        &self,
        py: Python<'py>,
        lows: PyReadonlyArray2<'py, f64>,
        highs: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<CsrBoxBatch<'py>> {
        let lo_pts = read_fixed_rows::<2>(lows, "lows")?;
        let hi_pts = read_fixed_rows::<2>(highs, "highs")?;
        let (indptr, indices) = py
            .allow_threads(|| self.inner.query_box(&lo_pts, &hi_pts))
            .map_err(to_py_err)?;
        Ok((
            PyArray1::from_vec(py, widen_usize(indptr)),
            PyArray1::from_vec(py, widen_u32(indices)),
        ))
    }
}

#[pyfunction]
pub fn py_morton_encode_2d<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'py, u32>,
    ys: PyReadonlyArray1<'py, u32>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    encode_2d(py, xs, ys, |x, y| Ok(morton_encode_2d(x, y)))
}

#[pyfunction]
pub fn py_morton_decode_2d<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, u64>,
) -> PyResult<U32Pair<'py>> {
    decode_2d(py, codes, |c| Ok(morton_decode_2d(c)))
}

#[pyfunction]
pub fn py_morton_encode_3d<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'py, u32>,
    ys: PyReadonlyArray1<'py, u32>,
    zs: PyReadonlyArray1<'py, u32>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let (x_s, y_s, z_s) = (xs.as_slice()?, ys.as_slice()?, zs.as_slice()?);
    if x_s.len() != y_s.len() || x_s.len() != z_s.len() {
        return Err(PyValueError::new_err(
            "xs, ys, and zs must have identical length",
        ));
    }
    let out: Vec<u64> = x_s
        .iter()
        .zip(y_s.iter())
        .zip(z_s.iter())
        .map(|((&x, &y), &z)| morton_encode_3d(x, y, z))
        .collect();
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
pub fn py_morton_decode_3d<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, u64>,
) -> PyResult<U32Triple<'py>> {
    let c_s = codes.as_slice()?;
    let (mut xs, mut ys, mut zs) = (
        Vec::with_capacity(c_s.len()),
        Vec::with_capacity(c_s.len()),
        Vec::with_capacity(c_s.len()),
    );
    for &c in c_s {
        let (x, y, z) = morton_decode_3d(c);
        xs.push(x);
        ys.push(y);
        zs.push(z);
    }
    Ok((
        PyArray1::from_vec(py, xs),
        PyArray1::from_vec(py, ys),
        PyArray1::from_vec(py, zs),
    ))
}

#[pyfunction]
pub fn py_hilbert_encode_2d<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'py, u32>,
    ys: PyReadonlyArray1<'py, u32>,
    bits: u32,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    encode_2d(py, xs, ys, |x, y| {
        hilbert_encode_2d(x, y, bits).map_err(to_py_err)
    })
}

#[pyfunction]
pub fn py_hilbert_decode_2d<'py>(
    py: Python<'py>,
    codes: PyReadonlyArray1<'py, u64>,
    bits: u32,
) -> PyResult<U32Pair<'py>> {
    decode_2d(py, codes, |c| hilbert_decode_2d(c, bits).map_err(to_py_err))
}
