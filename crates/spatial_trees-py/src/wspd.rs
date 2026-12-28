//! PyO3 bindings for [`spatial_trees_core::Wspd`] over `SplitTree`, `GreedyTree`, and `CoverTree`.

use std::sync::Arc;

use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use spatial_trees_core::{
    CoverTree, GreedyTree, LpMetric, MetricTree, MstMethod, SpannerMethod, SpannerResult,
    SplitTree, Wspd,
};

use crate::convert::{
    EdgesAndWeights, KnnArrays, MstReturn, knn_to_py, mst_to_py, pairs_u32_to_py, to_py_err,
    widen_u32_slice,
};
use crate::covertree::PyCoverTree;
use crate::greedy_tree::PyGreedyTree;
use crate::split_tree::PySplitTree;

type SpannerReturn<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray1<f64>>, f64);
type DiameterTuple = (i64, i64, f64, f64, f64);
type PairPointsReturn<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);

enum WspdOwner {
    Split(Arc<SplitTree<LpMetric>>),
    Greedy(Arc<GreedyTree>),
    Cover(Arc<CoverTree>),
}

macro_rules! dispatch_owner {
    ($owner:expr, |$t:ident| $body:expr) => {
        match $owner {
            WspdOwner::Split($t) => {
                let $t = $t.as_ref();
                $body
            }
            WspdOwner::Greedy($t) => {
                let $t = $t.as_ref();
                $body
            }
            WspdOwner::Cover($t) => {
                let $t = $t.as_ref();
                $body
            }
        }
    };
}

fn extract_owner(tree: &Bound<'_, PyAny>) -> PyResult<WspdOwner> {
    if let Ok(st) = tree.extract::<PyRef<'_, PySplitTree>>() {
        Ok(WspdOwner::Split(Arc::clone(&st.inner)))
    } else if let Ok(gt) = tree.extract::<PyRef<'_, PyGreedyTree>>() {
        Ok(WspdOwner::Greedy(Arc::clone(&gt.inner)))
    } else if let Ok(ct) = tree.extract::<PyRef<'_, PyCoverTree>>() {
        Ok(WspdOwner::Cover(Arc::clone(&ct.inner)))
    } else {
        Err(PyTypeError::new_err(
            "_Wspd requires a _SplitTree, _GreedyTree, or _CoverTree",
        ))
    }
}

fn spanner_to_py<'py>(py: Python<'py>, sp: SpannerResult) -> PyResult<SpannerReturn<'py>> {
    Ok((
        pairs_u32_to_py(py, &sp.edges)?,
        PyArray1::from_vec(py, sp.weights),
        sp.stretch,
    ))
}

/// Compiled Rust Well-Separated Pair Decomposition exposed as `spatial_trees._core._Wspd`.
#[pyclass(name = "_Wspd", module = "spatial_trees._core")]
pub struct PyWspd {
    wspd: Wspd,
    owner: WspdOwner,
}

#[pymethods]
impl PyWspd {
    #[new]
    fn new(py: Python<'_>, tree: &Bound<'_, PyAny>, s: f64) -> PyResult<Self> {
        let owner = extract_owner(tree)?;
        let wspd = py
            .allow_threads(|| dispatch_owner!(&owner, |t| Wspd::build(t, s)))
            .map_err(to_py_err)?;
        Ok(Self { wspd, owner })
    }

    #[getter]
    fn s(&self) -> f64 {
        self.wspd.separation()
    }

    #[getter]
    fn n_points(&self) -> usize {
        self.wspd.num_points()
    }

    #[getter]
    fn n_pairs(&self) -> usize {
        self.wspd.num_pairs()
    }

    fn pairs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        pairs_u32_to_py(py, self.wspd.pairs())
    }

    fn representative_edges<'py>(&self, py: Python<'py>) -> PyResult<EdgesAndWeights<'py>> {
        let (edges, weights) = py
            .allow_threads(|| dispatch_owner!(&self.owner, |t| self.wspd.representative_edges(t)));
        Ok((
            pairs_u32_to_py(py, &edges)?,
            PyArray1::from_vec(py, weights),
        ))
    }

    fn pair_points<'py>(&self, py: Python<'py>, index: i64) -> PyResult<PairPointsReturn<'py>> {
        let m = self.wspd.num_pairs();
        let idx = if index < 0 {
            let shifted = m as i64 + index;
            if shifted < 0 {
                return Err(PyIndexError::new_err(format!(
                    "pair index {index} out of range for {m} pairs"
                )));
            }
            shifted as usize
        } else {
            index as usize
        };
        if idx >= m {
            return Err(PyIndexError::new_err(format!(
                "pair index {index} out of range for {m} pairs"
            )));
        }
        let [u, v] = self.wspd.pairs()[idx];
        let (a_ids, b_ids) = dispatch_owner!(&self.owner, |t| (
            widen_u32_slice(t.point_slice(u)),
            widen_u32_slice(t.point_slice(v)),
        ));
        Ok((PyArray1::from_vec(py, a_ids), PyArray1::from_vec(py, b_ids)))
    }

    fn verify_invariants(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| dispatch_owner!(&self.owner, |t| self.wspd.verify_invariants(t)))
            .map_err(to_py_err)
    }

    fn closest_pair(&self, py: Python<'_>) -> PyResult<Option<(i64, i64, f64)>> {
        let res = py
            .allow_threads(|| dispatch_owner!(&self.owner, |t| self.wspd.closest_pair(t)))
            .map_err(to_py_err)?;
        Ok(res.map(|([u, v], d)| (i64::from(u), i64::from(v), d)))
    }

    fn k_closest_pairs<'py>(&self, py: Python<'py>, k: usize) -> PyResult<EdgesAndWeights<'py>> {
        let items =
            py.allow_threads(|| dispatch_owner!(&self.owner, |t| self.wspd.k_closest_pairs(t, k)));
        let (pairs, dists): (Vec<[u32; 2]>, Vec<f64>) = items.into_iter().unzip();
        Ok((pairs_u32_to_py(py, &pairs)?, PyArray1::from_vec(py, dists)))
    }

    #[pyo3(signature = (method="wspd", t=None))]
    fn spanner<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        t: Option<f64>,
    ) -> PyResult<SpannerReturn<'py>> {
        let meth = SpannerMethod::from_name(method).map_err(to_py_err)?;
        let sp = match (meth, t) {
            (SpannerMethod::Wspd, None) => {
                py.allow_threads(|| dispatch_owner!(&self.owner, |tr| self.wspd.spanner(tr)))
            }
            (_, Some(tv)) => py
                .allow_threads(|| {
                    dispatch_owner!(&self.owner, |tr| self
                        .wspd
                        .spanner_with_method(tr, tv, meth))
                })
                .map_err(to_py_err)?,
            (_, None) => {
                return Err(PyValueError::new_err(format!(
                    "stretch t must be provided when method='{method}'"
                )));
            }
        };
        spanner_to_py(py, sp)
    }

    fn diameter(&self, py: Python<'_>) -> DiameterTuple {
        let res = py.allow_threads(|| dispatch_owner!(&self.owner, |t| self.wspd.diameter(t)));
        (
            i64::from(res.pair[0]),
            i64::from(res.pair[1]),
            res.distance,
            res.upper_bound,
            res.approx_ratio,
        )
    }

    #[pyo3(signature = (approx=false))]
    fn all_nearest_neighbors<'py>(
        &self,
        py: Python<'py>,
        approx: bool,
    ) -> PyResult<KnnArrays<'py>> {
        let res = py
            .allow_threads(|| {
                dispatch_owner!(&self.owner, |t| self.wspd.all_nearest_neighbors(t, approx))
            })
            .map_err(to_py_err)?;
        knn_to_py(py, res)
    }

    #[pyo3(signature = (method="approx"))]
    fn mst<'py>(&self, py: Python<'py>, method: &str) -> PyResult<MstReturn<'py>> {
        let meth = MstMethod::from_name(method).map_err(to_py_err)?;
        let res = py
            .allow_threads(|| dispatch_owner!(&self.owner, |t| self.wspd.mst(t, meth)))
            .map_err(to_py_err)?;
        mst_to_py(py, res)
    }
}

/// Builds a geometric $t$-spanner directly from a split, greedy, or cover tree.
#[pyfunction]
#[pyo3(name = "wspd_build_spanner", signature = (tree, t=2.0, method="greedy"))]
pub fn py_wspd_build_spanner<'py>(
    py: Python<'py>,
    tree: &Bound<'_, PyAny>,
    t: f64,
    method: &str,
) -> PyResult<SpannerReturn<'py>> {
    let owner = extract_owner(tree)?;
    let meth = SpannerMethod::from_name(method).map_err(to_py_err)?;
    let sp = py
        .allow_threads(|| dispatch_owner!(&owner, |tr| Wspd::build_spanner(tr, t, meth)))
        .map_err(to_py_err)?;
    spanner_to_py(py, sp)
}
