//! Standalone WebAssembly bindings for Dual-Tree Borůvka MST, Mutual-Reachability MST, and Prim.

use spatial_trees_core::{
    CoverMetric, CoverTree as CoreCoverTree, KdTree as CoreKdTree, KnnResult, LpMetric, MstResult,
    SplitRule, SplitTree as CoreSplitTree, dual_tree_mst_dfs,
    dual_tree_mutual_reachability_mst_dfs, prim_mst_flat,
};
use wasm_bindgen::prelude::*;

use crate::common::{
    WasmMstResult, flat_2d, parse_general_metric, to_js_err, wasm_vec_getters, wrap_mst,
};

/// Mutual-reachability MST result holding edges, weights, and per-point core distances.
#[wasm_bindgen]
pub struct WasmMrMstResult {
    edges: Vec<u32>,
    weights: Vec<f64>,
    core_distances: Vec<f64>,
}

#[wasm_bindgen]
impl WasmMrMstResult {
    #[wasm_bindgen(getter)]
    pub fn n_edges(&self) -> usize {
        self.weights.len()
    }

    #[wasm_bindgen(getter)]
    pub fn total_weight(&self) -> f64 {
        self.weights.iter().sum()
    }
}

wasm_vec_getters!(WasmMrMstResult {
    edges: u32,
    weights: f64,
    core_distances: f64,
});

fn core_distances_from_knn(knn: &KnnResult, n: usize, k_eff: usize) -> Vec<f64> {
    (0..n)
        .map(|i| knn.distances[i * k_eff + (k_eff - 1)])
        .collect()
}

fn pack_mr_mst(res: MstResult, core_distances: Vec<f64>) -> WasmMrMstResult {
    WasmMrMstResult {
        edges: res.edges.into_flattened(),
        weights: res.weights,
        core_distances,
    }
}

/// Computes an exact minimum spanning tree via Dual-Tree Borůvka
/// (`"auto"` selects `KdTree` for $L_p$ and `CoverTree` otherwise; `"splittree"` uses `SplitTree`).
#[wasm_bindgen]
pub fn mst(
    points: &[f64],
    dim: usize,
    metric: Option<String>,
    p: Option<f64>,
    tree: Option<String>,
) -> Result<WasmMstResult, JsError> {
    let mat = flat_2d(points, dim)?;
    let name = metric.as_deref().unwrap_or("euclidean");
    let lp_res = LpMetric::from_spec(name, p);
    let res = match (tree.as_deref().unwrap_or("auto"), lp_res) {
        ("splittree", lp) => {
            let st = CoreSplitTree::build_flat(mat, lp.map_err(to_js_err)?).map_err(to_js_err)?;
            dual_tree_mst_dfs(&st).map_err(to_js_err)?
        }
        ("kdtree", lp) | ("auto", lp @ Ok(_)) => {
            let kd =
                CoreKdTree::build_flat(mat, lp.map_err(to_js_err)?, 16, SplitRule::SlidingMidpoint)
                    .map_err(to_js_err)?;
            dual_tree_mst_dfs(&kd).map_err(to_js_err)?
        }
        ("covertree" | "auto", _) => {
            let gm = parse_general_metric(name, p)?;
            let ct =
                CoreCoverTree::build_flat(mat, CoverMetric::from(gm), 1.3).map_err(to_js_err)?;
            dual_tree_mst_dfs(&ct).map_err(to_js_err)?
        }
        _ => {
            return Err(JsError::new(
                "tree must be 'auto', 'kdtree', 'splittree', or 'covertree'",
            ));
        }
    };
    Ok(wrap_mst(res))
}

/// Computes an exact mutual-reachability minimum spanning tree and per-point core distances.
#[wasm_bindgen]
pub fn mst_mutual_reachability(
    points: &[f64],
    dim: usize,
    k: usize,
    metric: Option<String>,
    p: Option<f64>,
) -> Result<WasmMrMstResult, JsError> {
    if k == 0 {
        return Err(JsError::new("k must be at least 1"));
    }
    let mat = flat_2d(points, dim)?;
    let n = mat.nrows();
    if n == 0 {
        return Ok(WasmMrMstResult {
            edges: Vec::new(),
            weights: Vec::new(),
            core_distances: Vec::new(),
        });
    }
    let k_eff = k.min(n);
    let name = metric.as_deref().unwrap_or("euclidean");
    if let Ok(lp) = LpMetric::from_spec(name, p) {
        let tree =
            CoreKdTree::build_flat(mat, lp, 16, SplitRule::SlidingMidpoint).map_err(to_js_err)?;
        let knn = tree
            .query_knn_approx_flat(mat, k_eff, 0.0)
            .map_err(to_js_err)?;
        let cores = core_distances_from_knn(&knn, n, k_eff);
        let res = dual_tree_mutual_reachability_mst_dfs(&tree, &cores).map_err(to_js_err)?;
        Ok(pack_mr_mst(res, cores))
    } else {
        let gm = parse_general_metric(name, p)?;
        let tree = CoreCoverTree::build_flat(mat, CoverMetric::from(gm), 1.3).map_err(to_js_err)?;
        let knn = tree
            .query_knn_approx_flat(mat, k_eff, 0.0)
            .map_err(to_js_err)?;
        let cores = core_distances_from_knn(&knn, n, k_eff);
        let res = dual_tree_mutual_reachability_mst_dfs(&tree, &cores).map_err(to_js_err)?;
        Ok(pack_mr_mst(res, cores))
    }
}

/// Computes an exact minimum spanning tree via matrix-free $O(n)$-memory on-demand Prim.
#[wasm_bindgen]
pub fn prim_mst(
    points: &[f64],
    dim: usize,
    metric: Option<String>,
    p: Option<f64>,
) -> Result<WasmMstResult, JsError> {
    let mat = flat_2d(points, dim)?;
    let gm = parse_general_metric(metric.as_deref().unwrap_or("euclidean"), p)?;
    let res = prim_mst_flat(mat, &gm).map_err(to_js_err)?;
    Ok(wrap_mst(res))
}
