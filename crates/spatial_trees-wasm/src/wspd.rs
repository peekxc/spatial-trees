//! WebAssembly bindings for [`spatial_trees_core::SplitTree`] and [`spatial_trees_core::Wspd`].

use std::sync::Arc;

use spatial_trees_core::{
    LpMetric, MetricTree, MstMethod, SpannerMethod, SpannerResult as CoreSpannerResult,
    SplitTree as CoreSplitTree, TreeLayout, Wspd as CoreWspd,
};
use wasm_bindgen::prelude::*;

#[cfg(feature = "inspect")]
use crate::common::ids_to_i32;
use crate::common::{
    WasmKnnResult, WasmMstResult, flat_2d, impl_tree_meta, impl_tree_mst, impl_tree_queries,
    parse_lp_metric, to_js_err, wasm_vec_getters, wrap_knn, wrap_mst,
};

/// Geometric $t$-spanner graph extracted from a WSPD.
#[wasm_bindgen]
pub struct WasmSpannerResult {
    edges: Vec<u32>,
    weights: Vec<f64>,
    /// Certified worst-case stretch bound ($\le t$).
    #[wasm_bindgen(readonly)]
    pub stretch: f64,
}

fn wrap_spanner(sp: CoreSpannerResult) -> WasmSpannerResult {
    WasmSpannerResult {
        edges: sp.edges.into_flattened(),
        weights: sp.weights,
        stretch: sp.stretch,
    }
}

#[wasm_bindgen]
impl WasmSpannerResult {
    /// Number of spanner edges.
    #[wasm_bindgen(getter)]
    pub fn n_edges(&self) -> usize {
        self.weights.len()
    }
}

wasm_vec_getters!(WasmSpannerResult {
    /// Flat `(n_edges * 2)` vertex index pairs.
    edges: u32,
    /// Edge weights matching `edges`.
    weights: f64,
});

/// Approximate diameter and certified upper bound extracted from a WSPD.
#[wasm_bindgen]
pub struct WasmDiameterResult {
    /// First endpoint of the representative farthest pair.
    #[wasm_bindgen(readonly)]
    pub u: u32,
    /// Second endpoint of the representative farthest pair.
    #[wasm_bindgen(readonly)]
    pub v: u32,
    /// Exact distance $d(u, v)$ (lower bound on true diameter $D$).
    #[wasm_bindgen(readonly)]
    pub distance: f64,
    /// Certified upper bound $\ge D$.
    #[wasm_bindgen(readonly)]
    pub upper_bound: f64,
    /// Certified approximation ratio $1 - 4/s$ when $s > 4$.
    #[wasm_bindgen(readonly)]
    pub approx_ratio: f64,
}

/// Exact $k$-closest point pairs sorted by non-decreasing distance.
#[wasm_bindgen]
pub struct WasmClosestPairsResult {
    pairs: Vec<u32>,
    distances: Vec<f64>,
}

#[wasm_bindgen]
impl WasmClosestPairsResult {
    /// Number of returned pairs.
    #[wasm_bindgen(getter)]
    pub fn n_pairs(&self) -> usize {
        self.distances.len()
    }
}

wasm_vec_getters!(WasmClosestPairsResult {
    /// Flat `(n_pairs * 2)` vertex index pairs `[u0, v0, ...]`.
    pairs: u32,
    /// Pairwise distances matching `pairs`.
    distances: f64,
});

/// Flat structural snapshot of a Callahan–Kosaraju `SplitTree`.
#[cfg(feature = "inspect")]
#[wasm_bindgen]
pub struct WasmSplitStructure {
    #[wasm_bindgen(readonly)]
    pub n_nodes: usize,
    #[wasm_bindgen(readonly)]
    pub dim: usize,
    split_dim: Vec<i32>,
    split_val: Vec<f64>,
    radii: Vec<f64>,
    depths: Vec<u32>,
    aabb_mins: Vec<f64>,
    aabb_maxs: Vec<f64>,
}

#[cfg(feature = "inspect")]
wasm_vec_getters!(WasmSplitStructure {
    split_dim: i32,
    split_val: f64,
    radii: f64,
    depths: u32,
    aabb_mins: f64,
    aabb_maxs: f64,
});

/// Enclosing-ball geometry and point memberships of one WSPD pair `(u, v)`.
#[cfg(feature = "inspect")]
#[wasm_bindgen]
pub struct WasmPairGeometry {
    a_ids: Vec<u32>,
    b_ids: Vec<u32>,
    center_a: Vec<f64>,
    #[wasm_bindgen(readonly)]
    pub radius_a: f64,
    center_b: Vec<f64>,
    #[wasm_bindgen(readonly)]
    pub radius_b: f64,
    #[wasm_bindgen(readonly)]
    pub center_dist: f64,
}

#[cfg(feature = "inspect")]
wasm_vec_getters!(WasmPairGeometry {
    a_ids: u32,
    b_ids: u32,
    center_a: f64,
    center_b: f64,
});

/// Callahan–Kosaraju fair split tree built in worst-case $O(d n \log n)$ time.
#[wasm_bindgen]
pub struct SplitTree {
    inner: Arc<CoreSplitTree<LpMetric>>,
}

impl_tree_meta!(SplitTree, num_nodes);
impl_tree_queries!(SplitTree, query_knn_approx_flat);
impl_tree_mst!(SplitTree, deref);

#[wasm_bindgen]
impl SplitTree {
    #[wasm_bindgen(constructor)]
    pub fn new(
        points: &[f64],
        dim: usize,
        metric: Option<String>,
        p: Option<f64>,
    ) -> Result<Self, JsError> {
        let mat = flat_2d(points, dim)?;
        let lp = parse_lp_metric(metric.as_deref().unwrap_or("euclidean"), p)?;
        let tree = CoreSplitTree::build_flat(mat, lp).map_err(to_js_err)?;
        Ok(Self {
            inner: Arc::new(tree),
        })
    }

    #[wasm_bindgen(getter)]
    pub fn root_radius(&self) -> f64 {
        self.inner.root_radius()
    }

    /// Returns the enclosing ball radius $\rho_u$ of arena node `node`.
    pub fn enclosing_radius(&self, node: u32) -> Result<f64, JsError> {
        if (node as usize) >= self.inner.num_nodes() {
            return Err(JsError::new("node index out of range"));
        }
        Ok(self.inner.enclosing_radius(node))
    }

    pub fn compact(&mut self, layout: &str) -> Result<(), JsError> {
        let lay = TreeLayout::from_name(layout).map_err(to_js_err)?;
        Arc::make_mut(&mut self.inner).compact(lay);
        Ok(())
    }

    pub fn query_box(&self, low: &[f64], high: &[f64]) -> Result<Vec<u32>, JsError> {
        self.inner.query_box(low, high).map_err(to_js_err)
    }

    /// Computes a certified geometric $t$-spanner (`"greedy"` default, `"pruned"`, or `"wspd"`).
    pub fn spanner(
        &self,
        t: Option<f64>,
        method: Option<String>,
    ) -> Result<WasmSpannerResult, JsError> {
        let meth =
            SpannerMethod::from_name(method.as_deref().unwrap_or("greedy")).map_err(to_js_err)?;
        let sp = CoreWspd::build_spanner(self.inner.as_ref(), t.unwrap_or(2.0), meth)
            .map_err(to_js_err)?;
        Ok(wrap_spanner(sp))
    }

    /// Returns a flat structural snapshot of split hyperplanes, boxes, and enclosing radii.
    #[cfg(feature = "inspect")]
    pub fn structure_flat(&self) -> WasmSplitStructure {
        let s = self.inner.structure();
        WasmSplitStructure {
            n_nodes: s.n_nodes,
            dim: s.dim,
            split_dim: ids_to_i32(&s.split_dim),
            split_val: s.split_val,
            radii: s.radii,
            depths: s.depth,
            aabb_mins: s.aabb_mins,
            aabb_maxs: s.aabb_maxs,
        }
    }
}

/// Well-Separated Pair Decomposition (WSPD) over a `SplitTree`.
#[wasm_bindgen]
pub struct Wspd {
    wspd: CoreWspd,
    tree: Arc<CoreSplitTree<LpMetric>>,
}

#[wasm_bindgen]
impl Wspd {
    /// Builds a `SplitTree` and its $s$-WSPD from flat row-major coordinates (default `s = 2.5`).
    #[wasm_bindgen(constructor)]
    pub fn new(points: &[f64], dim: usize, s: Option<f64>) -> Result<Self, JsError> {
        let mat = flat_2d(points, dim)?;
        let tree =
            Arc::new(CoreSplitTree::build_flat(mat, LpMetric::Euclidean).map_err(to_js_err)?);
        let wspd = CoreWspd::build(tree.as_ref(), s.unwrap_or(2.5)).map_err(to_js_err)?;
        Ok(Self { wspd, tree })
    }

    /// Builds an $s$-WSPD sharing an existing `SplitTree` without copying.
    pub fn from_split_tree(tree: &SplitTree, s: f64) -> Result<Self, JsError> {
        let shared = Arc::clone(&tree.inner);
        let wspd = CoreWspd::build(shared.as_ref(), s).map_err(to_js_err)?;
        Ok(Self { wspd, tree: shared })
    }

    #[wasm_bindgen(getter)]
    pub fn s(&self) -> f64 {
        self.wspd.separation()
    }

    #[wasm_bindgen(getter)]
    pub fn n_points(&self) -> usize {
        self.wspd.num_points()
    }

    #[wasm_bindgen(getter)]
    pub fn n_pairs(&self) -> usize {
        self.wspd.num_pairs()
    }

    /// Flat `(n_pairs * 2)` node-pair IDs.
    pub fn pairs(&self) -> Vec<u32> {
        self.wspd.pairs().as_flattened().to_vec()
    }

    /// Exact closest pair `[u, v, dist]` encoded as a 3-element `Float64Array` (empty if $n < 2$).
    pub fn closest_pair(&self) -> Result<Vec<f64>, JsError> {
        match self
            .wspd
            .closest_pair(self.tree.as_ref())
            .map_err(to_js_err)?
        {
            Some(([u, v], d)) => Ok(vec![f64::from(u), f64::from(v), d]),
            None => Ok(Vec::new()),
        }
    }

    /// Exact $k$ closest pairs sorted by ascending distance.
    pub fn k_closest_pairs(&self, k: usize) -> WasmClosestPairsResult {
        let items = self.wspd.k_closest_pairs(self.tree.as_ref(), k);
        let (pairs, distances): (Vec<[u32; 2]>, Vec<f64>) = items.into_iter().unzip();
        WasmClosestPairsResult {
            pairs: pairs.into_flattened(),
            distances,
        }
    }

    /// Geometric $t$-spanner graph (`"wspd"` default, `"pruned"`, or `"greedy"`).
    pub fn spanner(
        &self,
        method: Option<String>,
        t: Option<f64>,
    ) -> Result<WasmSpannerResult, JsError> {
        let meth =
            SpannerMethod::from_name(method.as_deref().unwrap_or("wspd")).map_err(to_js_err)?;
        let sp = match (meth, t) {
            (SpannerMethod::Wspd, None) => self.wspd.spanner(self.tree.as_ref()),
            (_, Some(tv)) => self
                .wspd
                .spanner_with_method(self.tree.as_ref(), tv, meth)
                .map_err(to_js_err)?,
            (_, None) => {
                return Err(JsError::new(
                    "stretch t must be provided when method is not 'wspd'",
                ));
            }
        };
        Ok(wrap_spanner(sp))
    }

    /// $(1 - 4/s)$-approximate diameter and certified upper bound.
    pub fn diameter(&self) -> WasmDiameterResult {
        let d = self.wspd.diameter(self.tree.as_ref());
        WasmDiameterResult {
            u: d.pair[0],
            v: d.pair[1],
            distance: d.distance,
            upper_bound: d.upper_bound,
            approx_ratio: d.approx_ratio,
        }
    }

    /// Exact (`approx=false`, default) or $(1 + 2/s)$-approximate (`approx=true`) all-1-NN.
    pub fn all_nearest_neighbors(&self, approx: Option<bool>) -> Result<WasmKnnResult, JsError> {
        let res = self
            .wspd
            .all_nearest_neighbors(self.tree.as_ref(), approx.unwrap_or(false))
            .map_err(to_js_err)?;
        Ok(wrap_knn(res))
    }

    /// Approximate (`"approx"`) or exact (`"bcp"`) minimum spanning tree from this WSPD.
    pub fn mst(&self, method: Option<String>) -> Result<WasmMstResult, JsError> {
        let m = MstMethod::from_name(method.as_deref().unwrap_or("approx")).map_err(to_js_err)?;
        let res = self.wspd.mst(self.tree.as_ref(), m).map_err(to_js_err)?;
        Ok(wrap_mst(res))
    }

    /// Returns the enclosing-ball geometry and point subsets of WSPD pair `index`.
    #[cfg(feature = "inspect")]
    pub fn pair_geometry(&self, index: usize) -> Result<WasmPairGeometry, JsError> {
        let &[u, v] = self
            .wspd
            .pairs()
            .get(index)
            .ok_or_else(|| JsError::new("pair index out of range"))?;
        let d = self.tree.dim();
        let (box_u, box_v) = (self.tree.node_aabb(u), self.tree.node_aabb(v));
        let midpoint = |b: &spatial_trees_core::AabbView<'_>| -> Vec<f64> {
            (0..d).map(|j| 0.5 * (b.min[j] + b.max[j])).collect()
        };
        Ok(WasmPairGeometry {
            a_ids: self.tree.point_slice(u).to_vec(),
            b_ids: self.tree.point_slice(v).to_vec(),
            center_a: midpoint(&box_u),
            radius_a: self.tree.enclosing_radius(u),
            center_b: midpoint(&box_v),
            radius_b: self.tree.enclosing_radius(v),
            center_dist: self.tree.center_distance(u, v),
        })
    }
}
