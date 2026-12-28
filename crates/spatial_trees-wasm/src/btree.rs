//! WebAssembly bindings for [`spatial_trees_core::BTree`], [`spatial_trees_core::SpatialBTree`],
//! and 2D Morton/Hilbert space-filling curves.

use spatial_trees_core::{
    BTree as CoreBTree, OrderedF64, OrderedIndex, SpatialBTree as CoreSpatialBTree,
    hilbert_encode_2d as core_hilbert_encode_2d, morton_encode_2d as core_morton_encode_2d,
};
use wasm_bindgen::prelude::*;

use crate::common::{flat_chunks, to_js_err};

fn ordered_key(v: f64) -> Result<OrderedF64, JsError> {
    if !v.is_finite() {
        return Err(JsError::new("key must be finite"));
    }
    Ok(OrderedF64(v))
}

/// Order-statistic arena B-tree over `f64` keys.
#[wasm_bindgen]
pub struct BTree {
    inner: CoreBTree<OrderedF64>,
}

#[wasm_bindgen]
impl BTree {
    #[wasm_bindgen(constructor)]
    pub fn new(keys: &[f64], order: Option<usize>) -> Result<Self, JsError> {
        let mut entries = Vec::with_capacity(keys.len());
        for (i, &k) in keys.iter().enumerate() {
            entries.push((ordered_key(k)?, i as u32));
        }
        let inner = CoreBTree::bulk_load(&entries, order.unwrap_or(16)).map_err(to_js_err)?;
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
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    pub fn insert(&mut self, key: f64, value: u32) -> Result<(), JsError> {
        self.inner.insert(&[(ordered_key(key)?, value)]);
        Ok(())
    }

    pub fn remove(&mut self, key: f64) -> Result<bool, JsError> {
        let mask = self.inner.remove(&[(ordered_key(key)?, None)]);
        Ok(mask.first().copied().unwrap_or(false))
    }

    pub fn contains(&self, key: f64) -> Result<bool, JsError> {
        Ok(self.inner.contains(ordered_key(key)?))
    }

    pub fn rank(&self, key: f64) -> Result<usize, JsError> {
        Ok(self.inner.rank(ordered_key(key)?))
    }

    pub fn select(&self, index: usize) -> Result<f64, JsError> {
        let (k, _) = self.inner.select(index).map_err(to_js_err)?;
        Ok(k.0)
    }

    pub fn count_range(&self, low: f64, high: f64) -> Result<usize, JsError> {
        self.inner
            .count_range(ordered_key(low)?, ordered_key(high)?)
            .map_err(to_js_err)
    }

    pub fn range_scan(&self, low: f64, high: f64) -> Result<Vec<f64>, JsError> {
        let entries = self
            .inner
            .range_scan(ordered_key(low)?, ordered_key(high)?)
            .map_err(to_js_err)?;
        Ok(entries.into_iter().map(|(k, _)| k.0).collect())
    }
}

/// Dynamic 2D Morton-keyed spatial B-tree supporting streaming insert, remove, and box queries.
#[wasm_bindgen]
pub struct SpatialBTree {
    inner: CoreSpatialBTree,
}

#[wasm_bindgen]
impl SpatialBTree {
    #[wasm_bindgen(constructor)]
    pub fn new(points: &[f64], order: Option<usize>) -> Result<Self, JsError> {
        let pts = flat_chunks::<2>(points, "points flat array must have even length")?;
        let inner = CoreSpatialBTree::build(pts, None, order.unwrap_or(16)).map_err(to_js_err)?;
        Ok(Self { inner })
    }

    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.inner.len()
    }

    pub fn insert(&mut self, x: f64, y: f64) -> Result<u32, JsError> {
        let ids = self.inner.insert(&[[x, y]]).map_err(to_js_err)?;
        Ok(ids[0])
    }

    pub fn remove(&mut self, point_id: u32) -> bool {
        self.inner
            .remove(&[point_id])
            .first()
            .copied()
            .unwrap_or(false)
    }

    pub fn query_box(
        &self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> Result<Vec<u32>, JsError> {
        let (_, ids) = self
            .inner
            .query_box(&[[min_x, min_y]], &[[max_x, max_y]])
            .map_err(to_js_err)?;
        Ok(ids)
    }
}

fn encode_2d(
    xs: &[u32],
    ys: &[u32],
    f: impl Fn(u32, u32) -> Result<u64, JsError>,
) -> Result<Vec<u64>, JsError> {
    if xs.len() != ys.len() {
        return Err(JsError::new("xs and ys must have equal length"));
    }
    xs.iter().zip(ys.iter()).map(|(&x, &y)| f(x, y)).collect()
}

/// Encodes 2D integer grid coordinates `(x, y)` into 64-bit Morton (Z-order) keys.
#[wasm_bindgen]
pub fn morton_encode_2d(xs: &[u32], ys: &[u32]) -> Result<Vec<u64>, JsError> {
    encode_2d(xs, ys, |x, y| Ok(core_morton_encode_2d(x, y)))
}

/// Encodes 2D integer grid coordinates `(x, y)` into 64-bit Hilbert curve keys at resolution `bits`.
#[wasm_bindgen]
pub fn hilbert_encode_2d(xs: &[u32], ys: &[u32], bits: u32) -> Result<Vec<u64>, JsError> {
    encode_2d(xs, ys, |x, y| {
        core_hilbert_encode_2d(x, y, bits).map_err(to_js_err)
    })
}
