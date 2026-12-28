//! WebAssembly bindings for [`spatial_trees_core::SegmentTree`], [`spatial_trees_core::IntervalTree`],
//! and 2D Klee sweep-line union measure / perimeter.

use spatial_trees_core::{
    IntervalBoundary, IntervalIndex, IntervalTree as CoreIntervalTree, RangeAggregate, SegmentOp,
    SegmentTree as CoreSegmentTree, union_area_2d as core_union_area_2d,
    union_perimeter_2d as core_union_perimeter_2d,
};
use wasm_bindgen::prelude::*;

use crate::common::{flat_chunks, to_js_err};

fn parse_segment_op(op: Option<String>) -> Result<SegmentOp, JsError> {
    SegmentOp::from_name(op.as_deref().unwrap_or("sum")).map_err(to_js_err)
}

fn parse_boundary(closed: Option<String>) -> Result<IntervalBoundary, JsError> {
    IntervalBoundary::from_name(closed.as_deref().unwrap_or("both")).map_err(to_js_err)
}

fn parse_opt_range(low: Option<f64>, high: Option<f64>) -> Result<Option<(f64, f64)>, JsError> {
    match (low, high) {
        (None, None) => Ok(None),
        (Some(lo), Some(hi)) => Ok(Some((lo, hi))),
        _ => Err(JsError::new(
            "both low and high must be supplied together, or neither",
        )),
    }
}

/// Unified elementary-interval and iterative flat-array lazy segment tree.
#[wasm_bindgen]
pub struct SegmentTree {
    inner: CoreSegmentTree,
}

#[wasm_bindgen]
impl SegmentTree {
    #[wasm_bindgen(constructor)]
    pub fn new(values: &[f64], op: Option<String>) -> Result<Self, JsError> {
        let inner = CoreSegmentTree::build(values, parse_segment_op(op)?).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    /// Builds a Lee $2m - 1$ elementary-interval segment tree over sorted unique endpoints.
    pub fn from_endpoints(endpoints: &[f64], op: Option<String>) -> Result<Self, JsError> {
        let inner =
            CoreSegmentTree::from_endpoints(endpoints, parse_segment_op(op)?).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    /// Builds an elementary-interval segment tree from flat `(m * 2)` intervals `[lo0, hi0, ...]`.
    pub fn from_intervals(
        intervals: &[f64],
        closed: Option<String>,
        weights: Option<Vec<f64>>,
        op: Option<String>,
    ) -> Result<Self, JsError> {
        let pairs = flat_chunks::<2>(intervals, "intervals flat array must have even length")?;
        let inner = CoreSegmentTree::from_intervals(
            pairs,
            parse_boundary(closed)?,
            weights.as_deref(),
            parse_segment_op(op)?,
        )
        .map_err(to_js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    #[wasm_bindgen(getter)]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[wasm_bindgen(getter)]
    pub fn n_intervals(&self) -> usize {
        self.inner.num_intervals()
    }

    pub fn endpoints(&self) -> Vec<f64> {
        self.inner.endpoints().to_vec()
    }

    pub fn query(&mut self, start: usize, end: usize) -> Result<f64, JsError> {
        Ok(self.inner.query(start, end).map_err(to_js_err)?.value)
    }

    /// Returns the winning index for `"argmin"` / `"argmax"` queries over `[start, end)` (or `undefined` for non-arg ops).
    pub fn query_index(&mut self, start: usize, end: usize) -> Result<Option<u32>, JsError> {
        Ok(self.inner.query(start, end).map_err(to_js_err)?.index)
    }

    pub fn query_interval(
        &mut self,
        low: f64,
        high: f64,
        closed: Option<String>,
    ) -> Result<f64, JsError> {
        Ok(self
            .inner
            .query_coord(low, high, parse_boundary(closed)?)
            .map_err(to_js_err)?
            .value)
    }

    pub fn update_point(&mut self, index: usize, value: f64) -> Result<(), JsError> {
        self.inner.update_point(index, value).map_err(to_js_err)
    }

    pub fn range_add(&mut self, start: usize, end: usize, delta: f64) -> Result<(), JsError> {
        self.inner.range_add(start, end, delta).map_err(to_js_err)
    }

    pub fn range_assign(&mut self, start: usize, end: usize, value: f64) -> Result<(), JsError> {
        self.inner
            .range_assign(start, end, value)
            .map_err(to_js_err)
    }

    pub fn range_add_interval(
        &mut self,
        low: f64,
        high: f64,
        delta: f64,
        closed: Option<String>,
    ) -> Result<(), JsError> {
        self.inner
            .range_add_coord(low, high, delta, parse_boundary(closed)?)
            .map_err(to_js_err)
    }

    pub fn range_assign_interval(
        &mut self,
        low: f64,
        high: f64,
        value: f64,
        closed: Option<String>,
    ) -> Result<(), JsError> {
        self.inner
            .range_assign_coord(low, high, value, parse_boundary(closed)?)
            .map_err(to_js_err)
    }

    pub fn insert_interval(
        &mut self,
        low: f64,
        high: f64,
        closed: Option<String>,
        weight: Option<f64>,
    ) -> Result<u32, JsError> {
        self.inner
            .insert_interval(low, high, parse_boundary(closed)?, weight.unwrap_or(1.0))
            .map_err(to_js_err)
    }

    pub fn delete_interval(&mut self, interval_id: u32) -> Result<bool, JsError> {
        self.inner.delete_interval(interval_id).map_err(to_js_err)
    }

    pub fn stab(&self, x: f64) -> Result<Vec<u32>, JsError> {
        self.inner.stab(x).map_err(to_js_err)
    }

    pub fn stab_count(&mut self, x: f64) -> Result<f64, JsError> {
        self.inner.stab_count(x).map_err(to_js_err)
    }

    pub fn value_at(&mut self, x: f64) -> Result<f64, JsError> {
        self.inner.value_at(x).map_err(to_js_err)
    }

    pub fn measure(&mut self, low: Option<f64>, high: Option<f64>) -> Result<f64, JsError> {
        self.inner
            .measure(parse_opt_range(low, high)?)
            .map_err(to_js_err)
    }

    pub fn n_components(&self) -> usize {
        self.inner.n_components()
    }

    pub fn max_depth(&mut self, low: Option<f64>, high: Option<f64>) -> Result<Vec<f64>, JsError> {
        let (val, coord) = self
            .inner
            .max_depth(parse_opt_range(low, high)?)
            .map_err(to_js_err)?;
        Ok(match coord {
            Some(c) => vec![val, c],
            None => Vec::new(),
        })
    }

    pub fn find_first_ge(
        &mut self,
        start: usize,
        end: usize,
        threshold: f64,
    ) -> Result<Option<u32>, JsError> {
        Ok(self
            .inner
            .find_first_ge(start, end, threshold)
            .map_err(to_js_err)?
            .map(|i| i as u32))
    }

    pub fn prefix_lower_bound(&mut self, target: f64) -> Result<Option<u32>, JsError> {
        Ok(self
            .inner
            .prefix_lower_bound(target)
            .map_err(to_js_err)?
            .map(|i| i as u32))
    }

    pub fn to_array(&mut self) -> Vec<f64> {
        self.inner.to_vec()
    }
}

/// Centered elementary-interval stabbing and overlap index.
#[wasm_bindgen]
pub struct IntervalTree {
    inner: CoreIntervalTree,
}

#[wasm_bindgen]
impl IntervalTree {
    /// Builds an `IntervalTree` from flat `(m * 2)` closed intervals `[lo0, hi0, ...]`.
    #[wasm_bindgen(constructor)]
    pub fn new(intervals: &[f64], points: Option<Vec<f64>>) -> Result<Self, JsError> {
        let pairs = flat_chunks::<2>(intervals, "intervals flat array must have even length")?;
        let inner = CoreIntervalTree::build(pairs, points.as_deref()).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn n_intervals(&self) -> usize {
        self.inner.num_intervals()
    }

    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.inner.num_points()
    }

    pub fn stab(&self, x: f64) -> Result<Vec<u32>, JsError> {
        if !x.is_finite() {
            return Err(JsError::new("probe x must be finite"));
        }
        Ok(self.inner.stab(x))
    }

    pub fn query_overlap(&self, low: f64, high: f64) -> Result<Vec<u32>, JsError> {
        self.inner.query_overlap(low, high).map_err(to_js_err)
    }

    pub fn query_points(&self, low: f64, high: f64) -> Result<Vec<u32>, JsError> {
        self.inner.query_points(low, high).map_err(to_js_err)
    }
}

/// Computes exact 2D union area of flat `(n * 4)` rectangles `[x0, y0, x1, y1, ...]` via 1D SegmentTree sweep.
#[wasm_bindgen]
pub fn union_area_2d(rectangles: &[f64]) -> Result<f64, JsError> {
    let rects = flat_chunks::<4>(
        rectangles,
        "rectangles flat array length must be a multiple of 4",
    )?;
    core_union_area_2d(rects).map_err(to_js_err)
}

/// Computes exact 2D union perimeter of flat `(n * 4)` rectangles `[x0, y0, x1, y1, ...]` via 1D SegmentTree sweep.
#[wasm_bindgen]
pub fn union_perimeter_2d(rectangles: &[f64]) -> Result<f64, JsError> {
    let rects = flat_chunks::<4>(
        rectangles,
        "rectangles flat array length must be a multiple of 4",
    )?;
    core_union_perimeter_2d(rects).map_err(to_js_err)
}
