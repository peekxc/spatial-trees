//! Approximate nearest-neighbor graphs and search via NN-Descent and RP-tree forests.
//!
//! Implements the Dong, Charikar, & Li (WWW 2011) **NN-Descent** local-join algorithm paired
//! with PyNNDescent-style random-projection (RP) tree forest initialization, relative-neighborhood
//! (RNG) search-graph diversification, and greedy beam search for out-of-sample $k$-NN queries.
//!
//! Operates over any [`GeneralMetric`] (including $L_p$, spherical, angular, statistical, and
//! [`Precomputed`] finite metric spaces) with zero external dependencies and full
//! `wasm32-unknown-unknown` compatibility. When the `parallel` Cargo feature is enabled,
//! local-join evaluations and batch out-of-sample queries execute in parallel via Rayon.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use ndarray::ArrayView2;

use crate::metrics::{GeneralMetric, Metric, Precomputed};
use crate::parallel::{fill_knn_with_scratch, map_with_scratch};
use crate::types::{
    CsrGraph, Distance, KnnResult, NULL_NODE, NodeId, PointId, TreeError, ensure_all_finite,
    ensure_u32_capacity,
};

/// Configuration parameters for [`NNDescent`] graph construction and diversification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NNDescentConfig {
    /// Target number of approximate neighbors per indexed point ($k \ge 1$).
    pub n_neighbors: usize,
    /// Optional number of random-projection initialization trees (`None` = automatic).
    pub n_trees: Option<usize>,
    /// Optional RP-tree leaf size (`None` = automatic, based on `n_neighbors`).
    pub leaf_size: Option<usize>,
    /// Maximum candidate pool size per vertex per iteration (`None` = `min(60, max(20, 2 * k))`).
    pub max_candidates: Option<usize>,
    /// Maximum NN-Descent local-join iterations (`None` = automatic `max(5, ceil(log2(n)))`).
    pub max_iters: Option<usize>,
    /// Early-stopping update-rate threshold $\delta \in [0, 1]$ (default `0.001`).
    pub delta: f64,
    /// RNG edge-pruning aggressiveness multiplier for search-graph diversification (`default = 1.5`).
    pub pruning_degree_multiplier: f64,
    /// Probability in `[0, 1]` of applying RNG occlusion pruning to a redundant edge (default `1.0`).
    pub diversify_prob: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for NNDescentConfig {
    fn default() -> Self {
        Self {
            n_neighbors: 15,
            n_trees: None,
            leaf_size: None,
            max_candidates: None,
            max_iters: None,
            delta: 0.001,
            pruning_degree_multiplier: 1.5,
            diversify_prob: 1.0,
            seed: 42,
        }
    }
}

impl NNDescentConfig {
    /// Validates every hyperparameter before running NN-Descent.
    pub fn validate(&self) -> Result<(), TreeError> {
        if self.n_neighbors == 0 {
            return Err(TreeError::InvalidParameter(
                "n_neighbors must be at least 1".to_string(),
            ));
        }
        if let Some(0) = self.leaf_size {
            return Err(TreeError::InvalidParameter(
                "leaf_size must be at least 1".to_string(),
            ));
        }
        if let Some(0) = self.max_candidates {
            return Err(TreeError::InvalidParameter(
                "max_candidates must be at least 1".to_string(),
            ));
        }
        if !self.delta.is_finite() || !(0.0..=1.0).contains(&self.delta) {
            return Err(TreeError::InvalidParameter(format!(
                "delta must be finite in [0, 1], got {}",
                self.delta
            )));
        }
        if !self.pruning_degree_multiplier.is_finite() || self.pruning_degree_multiplier <= 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "pruning_degree_multiplier must be finite > 0, got {}",
                self.pruning_degree_multiplier
            )));
        }
        if !self.diversify_prob.is_finite() || !(0.0..=1.0).contains(&self.diversify_prob) {
            return Err(TreeError::InvalidParameter(format!(
                "diversify_prob must be finite in [0, 1], got {}",
                self.diversify_prob
            )));
        }
        Ok(())
    }
}

/// Diagnostic statistics collected during [`NNDescent`] construction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NNDescentStats {
    /// Number of NN-Descent local-join iterations executed.
    pub iterations: u32,
    /// Total pairwise distance evaluations performed (RP leaves + local joins).
    pub distance_evals: u64,
    /// Total heap insertions/replacements accepted across all local-join iterations.
    pub graph_updates: u64,
    /// Number of random-projection initialization trees built.
    pub n_trees: usize,
    /// Total directed edges retained in the diversified out-of-sample search graph.
    pub search_graph_edges: usize,
}

/// Read-only structural snapshot of an [`NNDescent`] index for inspection and SVG display.
#[derive(Debug, Clone, PartialEq)]
pub struct NNDescentStructure {
    /// Number of indexed points.
    pub n_points: usize,
    /// Ambient coordinate dimension (`0` for precomputed metric spaces).
    pub dim: usize,
    /// Built neighbor-graph degree $k_{\text{eff}} = \min(k, \max(n - 1, 0))$.
    pub k: usize,
    /// Canonical metric name.
    pub metric: String,
    /// Flat `(n_points, k)` approximate neighbor IDs.
    pub neighbor_indices: Vec<PointId>,
    /// Flat `(n_points, k)` approximate neighbor distances.
    pub neighbor_distances: Vec<Distance>,
    /// Out-degree of every vertex in the diversified search graph.
    pub search_degrees: Vec<usize>,
    /// Build diagnostics.
    pub stats: NNDescentStats,
    /// Optional flat `(n_points, 2)` coordinates when `dim == 2`.
    pub points_2d: Option<Vec<f64>>,
}

/// Deterministic `SplitMix64` PRNG (zero dependencies, `wasm32`-clean).
#[derive(Debug, Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Entry stored inside a per-vertex fixed-size max-heap during NN-Descent.
#[derive(Debug, Clone, Copy)]
struct HeapSlot {
    dist: Distance,
    id: PointId,
    is_new: bool,
}

impl HeapSlot {
    const EMPTY: Self = Self {
        dist: f64::INFINITY,
        id: NULL_NODE,
        is_new: false,
    };
}

/// Fixed-capacity max-heap array storing `n` independent size-`k` neighbor heaps contiguously.
struct NeighborHeaps {
    n: usize,
    k: usize,
    slots: Vec<HeapSlot>,
}

impl NeighborHeaps {
    fn new(n: usize, k: usize) -> Self {
        Self {
            n,
            k,
            slots: vec![HeapSlot::EMPTY; n * k],
        }
    }

    #[inline]
    fn worst_dist(&self, row: usize) -> Distance {
        if self.k == 0 {
            return f64::NEG_INFINITY;
        }
        self.slots[row * self.k].dist
    }

    /// Inserts `(id, dist)` with `is_new` into `row`'s max-heap if it improves on the current
    /// worst neighbor and is not already present. Returns `true` when the heap changed.
    #[inline]
    fn push(&mut self, row: usize, id: PointId, dist: Distance, is_new: bool) -> bool {
        if self.k == 0 || id == row as PointId {
            return false;
        }
        let base = row * self.k;
        let slice = &mut self.slots[base..base + self.k];
        // Quick rejection against heap root (largest distance in this row).
        let root = slice[0];
        if dist > root.dist || (dist == root.dist && id >= root.id && root.id != NULL_NODE) {
            return false;
        }
        // Reject duplicate neighbor IDs already present in this row.
        for s in slice.iter() {
            if s.id == id {
                return false;
            }
        }
        // Replace root and sift down (max-heap ordered by `(dist, id)`).
        slice[0] = HeapSlot { dist, id, is_new };
        let mut i = 0usize;
        let k = self.k;
        loop {
            let left = 2 * i + 1;
            if left >= k {
                break;
            }
            let right = left + 1;
            let mut largest = i;
            if slot_gt(slice[left], slice[largest]) {
                largest = left;
            }
            if right < k && slot_gt(slice[right], slice[largest]) {
                largest = right;
            }
            if largest == i {
                break;
            }
            slice.swap(i, largest);
            i = largest;
        }
        true
    }

    /// Extracts sorted `(id, dist)` rows into a contiguous [`KnnResult`].
    fn into_knn_result(self) -> KnnResult {
        let mut indices = Vec::with_capacity(self.n * self.k);
        let mut distances = Vec::with_capacity(self.n * self.k);
        let mut row_buf = Vec::with_capacity(self.k);
        for r in 0..self.n {
            row_buf.clear();
            let base = r * self.k;
            for &s in &self.slots[base..base + self.k] {
                if s.id != NULL_NODE {
                    row_buf.push((s.dist, s.id));
                }
            }
            row_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for &(d, id) in &row_buf {
                indices.push(id);
                distances.push(d);
            }
            for _ in row_buf.len()..self.k {
                indices.push(NULL_NODE);
                distances.push(f64::INFINITY);
            }
        }
        KnnResult {
            num_queries: self.n,
            k: self.k,
            indices,
            distances,
        }
    }
}

#[inline]
fn slot_gt(a: HeapSlot, b: HeapSlot) -> bool {
    match a.dist.total_cmp(&b.dist) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => a.id > b.id,
    }
}

/// Compact arena node for a single random-projection (RP) initialization tree.
#[derive(Debug, Clone)]
struct RpNode {
    /// Hyperplane normal vector (empty for leaves).
    hyperplane: Vec<f64>,
    /// Hyperplane offset threshold (`dot(h, x) + offset <= 0` goes left).
    offset: f64,
    /// Left child node ID, or [`NULL_NODE`] for leaves.
    left: NodeId,
    /// Right child node ID, or [`NULL_NODE`] for leaves.
    right: NodeId,
    /// Slice `[leaf_begin..leaf_end)` inside `RpTree::leaves` when this node is a leaf.
    leaf_begin: u32,
    leaf_end: u32,
}

/// Single flat-arena random-projection tree used for initialization and query entry seeding.
#[derive(Debug, Clone)]
struct RpTree {
    nodes: Vec<RpNode>,
    leaves: Vec<PointId>,
    leaf_ranges: Vec<(u32, u32)>,
}

impl RpTree {
    fn build(
        coords: &[f64],
        n: usize,
        dim: usize,
        leaf_size: usize,
        angular: bool,
        rng: &mut SplitMix64,
    ) -> Self {
        let mut order: Vec<PointId> = (0..n as PointId).collect();
        let mut nodes = Vec::with_capacity((n / leaf_size.max(1)) * 2 + 4);
        let mut leaf_ranges = Vec::new();
        let max_depth = 32u32;

        #[allow(clippy::too_many_arguments)]
        fn build_rec(
            coords: &[f64],
            dim: usize,
            order: &mut [PointId],
            base_offset: usize,
            leaf_size: usize,
            angular: bool,
            depth: u32,
            max_depth: u32,
            rng: &mut SplitMix64,
            nodes: &mut Vec<RpNode>,
            leaf_ranges: &mut Vec<(u32, u32)>,
        ) -> NodeId {
            let count = order.len();
            let nid = nodes.len() as NodeId;
            if count <= leaf_size || depth >= max_depth {
                let b = base_offset as u32;
                let e = (base_offset + count) as u32;
                leaf_ranges.push((b, e));
                nodes.push(RpNode {
                    hyperplane: Vec::new(),
                    offset: 0.0,
                    left: NULL_NODE,
                    right: NULL_NODE,
                    leaf_begin: b,
                    leaf_end: e,
                });
                return nid;
            }

            // Pick two distinct random points in the subset to define a separating hyperplane.
            let i0 = rng.next_usize(count);
            let mut i1 = rng.next_usize(count - 1);
            if i1 >= i0 {
                i1 += 1;
            }
            let p0 = &coords[order[i0] as usize * dim..(order[i0] as usize + 1) * dim];
            let p1 = &coords[order[i1] as usize * dim..(order[i1] as usize + 1) * dim];

            let mut h = vec![0.0_f64; dim];
            let offset = if angular {
                let n0 = p0.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-12);
                let n1 = p1.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-12);
                for d in 0..dim {
                    h[d] = p0[d] / n0 - p1[d] / n1;
                }
                0.0
            } else {
                let mut off = 0.0_f64;
                for d in 0..dim {
                    let diff = p0[d] - p1[d];
                    h[d] = diff;
                    off -= diff * 0.5 * (p0[d] + p1[d]);
                }
                off
            };

            let h_norm_sq: f64 = h.iter().map(|&v| v * v).sum();
            let split = if h_norm_sq > 1e-24 {
                // Partition in-place by hyperplane margin `dot(h, x) + offset <= 0`.
                let mut left = 0usize;
                let mut right = count;
                while left < right {
                    let pid = order[left] as usize;
                    let pt = &coords[pid * dim..(pid + 1) * dim];
                    let mut margin = offset;
                    for d in 0..dim {
                        margin += h[d] * pt[d];
                    }
                    let go_left = if margin.abs() <= 1e-15 {
                        (rng.next_u64() & 1) == 0
                    } else {
                        margin <= 0.0
                    };
                    if go_left {
                        left += 1;
                    } else {
                        right -= 1;
                        order.swap(left, right);
                    }
                }
                left
            } else {
                0
            };

            // Guard against degenerate splits where all points fall to one side.
            if split == 0 || split == count {
                let b = base_offset as u32;
                let e = (base_offset + count) as u32;
                leaf_ranges.push((b, e));
                nodes.push(RpNode {
                    hyperplane: Vec::new(),
                    offset: 0.0,
                    left: NULL_NODE,
                    right: NULL_NODE,
                    leaf_begin: b,
                    leaf_end: e,
                });
                return nid;
            }

            nodes.push(RpNode {
                hyperplane: h,
                offset,
                left: NULL_NODE,
                right: NULL_NODE,
                leaf_begin: 0,
                leaf_end: 0,
            });
            let (left_slice, right_slice) = order.split_at_mut(split);
            let left_id = build_rec(
                coords,
                dim,
                left_slice,
                base_offset,
                leaf_size,
                angular,
                depth + 1,
                max_depth,
                rng,
                nodes,
                leaf_ranges,
            );
            let right_id = build_rec(
                coords,
                dim,
                right_slice,
                base_offset + split,
                leaf_size,
                angular,
                depth + 1,
                max_depth,
                rng,
                nodes,
                leaf_ranges,
            );
            nodes[nid as usize].left = left_id;
            nodes[nid as usize].right = right_id;
            nid
        }

        if n > 0 {
            build_rec(
                coords,
                dim,
                &mut order,
                0,
                leaf_size,
                angular,
                0,
                max_depth,
                rng,
                &mut nodes,
                &mut leaf_ranges,
            );
        }
        Self {
            nodes,
            leaves: order,
            leaf_ranges,
        }
    }

    /// Routes query `q` from root to leaf and returns the slice of candidate point IDs.
    #[inline]
    fn route_leaf(&self, q: &[f64]) -> &[PointId] {
        if self.nodes.is_empty() {
            return &[];
        }
        let mut cur = 0usize;
        loop {
            let node = &self.nodes[cur];
            if node.left == NULL_NODE {
                return &self.leaves[node.leaf_begin as usize..node.leaf_end as usize];
            }
            let mut margin = node.offset;
            for (h_d, &q_d) in node.hyperplane.iter().zip(q.iter()) {
                margin += h_d * q_d;
            }
            cur = if margin <= 0.0 {
                node.left as usize
            } else {
                node.right as usize
            };
        }
    }
}

/// Candidate ordered for a max-heap (largest distance popped first) during beam search.
#[derive(Debug, Clone, Copy)]
struct MaxResult {
    dist: Distance,
    id: PointId,
}

impl PartialEq for MaxResult {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.dist.to_bits() == other.dist.to_bits()
    }
}
impl Eq for MaxResult {}
impl PartialOrd for MaxResult {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MaxResult {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Candidate ordered for a min-heap (smallest distance popped first) during beam search.
#[derive(Debug, Clone, Copy)]
struct MinCandidate {
    dist: Distance,
    id: PointId,
}

impl PartialEq for MinCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.dist.to_bits() == other.dist.to_bits()
    }
}
impl Eq for MinCandidate {}
impl PartialOrd for MinCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.id.cmp(&self.id))
    }
}

/// Approximate nearest-neighbor graph and query index built via NN-Descent and RP-tree forests.
#[derive(Debug, Clone)]
pub struct NNDescent {
    n_points: usize,
    dim: usize,
    k_eff: usize,
    metric: GeneralMetric,
    coords: Vec<f64>,
    neighbor_graph: KnnResult,
    search_indptr: Vec<usize>,
    search_indices: Vec<PointId>,
    rp_trees: Vec<RpTree>,
    stats: NNDescentStats,
    seed: u64,
}

impl NNDescent {
    /// Builds an NN-Descent index over coordinate matrix `points` of shape `(n, d)` under `metric`.
    pub fn build(
        points: ArrayView2<'_, f64>,
        metric: GeneralMetric,
        config: NNDescentConfig,
    ) -> Result<Self, TreeError> {
        if matches!(metric, GeneralMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "use NNDescent::from_precomputed for Precomputed metrics".to_string(),
            ));
        }
        config.validate()?;
        let (n, dim) = points.dim();
        if dim == 0 {
            return Err(TreeError::InvalidParameter(
                "points must have at least 1 dimension".to_string(),
            ));
        }
        ensure_u32_capacity(n)?;
        let coords = collect_rows(points)?;
        metric.validate_points(&coords, dim)?;

        Self::build_internal(n, dim, coords, metric, config)
    }

    /// Builds an NN-Descent approximate $k$-NN graph over a [`Precomputed`] finite metric space.
    pub fn from_precomputed(pre: Precomputed, config: NNDescentConfig) -> Result<Self, TreeError> {
        config.validate()?;
        let n = pre.len();
        ensure_u32_capacity(n)?;
        Self::build_internal(n, 0, Vec::new(), GeneralMetric::Precomputed(pre), config)
    }

    fn build_internal(
        n: usize,
        dim: usize,
        coords: Vec<f64>,
        metric: GeneralMetric,
        config: NNDescentConfig,
    ) -> Result<Self, TreeError> {
        let k_eff = if n <= 1 {
            0
        } else {
            config.n_neighbors.min(n - 1)
        };
        if n <= 1 || k_eff == 0 {
            let search_indptr = vec![0; n + 1];
            return Ok(Self {
                n_points: n,
                dim,
                k_eff: 0,
                metric,
                coords,
                neighbor_graph: KnnResult::empty(n, 0),
                search_indptr,
                search_indices: Vec::new(),
                rp_trees: Vec::new(),
                stats: NNDescentStats::default(),
                seed: config.seed,
            });
        }

        let mut rng = SplitMix64::new(config.seed);
        let mut heaps = NeighborHeaps::new(n, k_eff);
        let mut distance_evals = 0u64;

        // 1. Optional RP-tree forest initialization for coordinate metrics.
        let is_precomputed = matches!(metric, GeneralMetric::Precomputed(_));
        let n_trees = if is_precomputed {
            0
        } else {
            config
                .n_trees
                .unwrap_or_else(|| ((n as f64).powf(0.25).round() as usize).clamp(4, 16))
        };
        let leaf_size = config
            .leaf_size
            .unwrap_or_else(|| (2 * k_eff).clamp(10, 60));
        let angular = matches!(metric, GeneralMetric::Cosine);

        let mut rp_trees = Vec::with_capacity(n_trees);
        if n_trees > 0 && n > k_eff + 1 {
            let tree_seeds: Vec<u64> = (0..n_trees).map(|_| rng.next_u64()).collect();
            rp_trees = map_with_scratch(
                n_trees,
                || (),
                |_, ti| {
                    let mut trng = SplitMix64::new(tree_seeds[ti]);
                    RpTree::build(&coords, n, dim, leaf_size, angular, &mut trng)
                },
            );
            // Seed neighbor heaps with all intra-leaf pairs from the RP-tree forest.
            for tree in &rp_trees {
                for &(b, e) in &tree.leaf_ranges {
                    let leaf = &tree.leaves[b as usize..e as usize];
                    for i in 0..leaf.len() {
                        let u = leaf[i] as usize;
                        for &vj in &leaf[i + 1..] {
                            let v = vj as usize;
                            let d = eval_pair(&metric, &coords, dim, u, v);
                            distance_evals += 1;
                            heaps.push(u, vj, d, true);
                            heaps.push(v, leaf[i], d, true);
                        }
                    }
                }
            }
        }

        // Exact small-n fast path when every other vertex belongs to the k-NN graph.
        if n <= k_eff + 1 {
            for u in 0..n {
                for v in (u + 1)..n {
                    let d = eval_pair(&metric, &coords, dim, u, v);
                    distance_evals += 1;
                    heaps.push(u, v as PointId, d, true);
                    heaps.push(v, u as PointId, d, true);
                }
            }
            let neighbor_graph = heaps.into_knn_result();
            let (search_indptr, search_indices) = build_diversified_search_graph(
                n,
                &neighbor_graph,
                &metric,
                &coords,
                dim,
                config.pruning_degree_multiplier,
                config.diversify_prob,
                &mut rng,
            );
            let stats = NNDescentStats {
                iterations: 0,
                distance_evals,
                graph_updates: 0,
                n_trees: rp_trees.len(),
                search_graph_edges: search_indices.len(),
            };
            return Ok(Self {
                n_points: n,
                dim,
                k_eff,
                metric,
                coords,
                neighbor_graph,
                search_indptr,
                search_indices,
                rp_trees,
                stats,
                seed: config.seed,
            });
        }

        // 2. Fill any remaining unfilled heap slots with random distinct neighbors.
        for u in 0..n {
            let mut tries = 0usize;
            while heaps.worst_dist(u).is_infinite() && tries < k_eff * 8 {
                tries += 1;
                let v = rng.next_usize(n);
                if v == u {
                    continue;
                }
                let d = eval_pair(&metric, &coords, dim, u, v);
                distance_evals += 1;
                heaps.push(u, v as PointId, d, true);
            }
        }

        // 3. Iterative NN-Descent local joins.
        let max_candidates = config
            .max_candidates
            .unwrap_or_else(|| (2 * k_eff).clamp(20, 60));
        let max_iters = config
            .max_iters
            .unwrap_or_else(|| ((n as f64).log2().ceil() as usize).max(5));
        let update_threshold = (config.delta * (n * k_eff) as f64).floor() as u64;

        let mut new_cands: Vec<Vec<(u64, PointId)>> = vec![Vec::new(); n];
        let mut old_cands: Vec<Vec<(u64, PointId)>> = vec![Vec::new(); n];
        let mut iterations = 0u32;
        let mut total_updates = 0u64;

        for _ in 0..max_iters {
            iterations += 1;
            for v in &mut new_cands {
                v.clear();
            }
            for v in &mut old_cands {
                v.clear();
            }

            // Build bounded forward + reverse candidate lists with random priority keys.
            for u in 0..n {
                let base = u * k_eff;
                for slot_idx in 0..k_eff {
                    let s = heaps.slots[base + slot_idx];
                    if s.id == NULL_NODE {
                        continue;
                    }
                    let v = s.id as usize;
                    let prio = rng.next_u64();
                    if s.is_new {
                        push_bounded(&mut new_cands[u], (prio, s.id), max_candidates);
                        push_bounded(&mut new_cands[v], (prio, u as PointId), max_candidates);
                    } else {
                        push_bounded(&mut old_cands[u], (prio, s.id), max_candidates);
                        push_bounded(&mut old_cands[v], (prio, u as PointId), max_candidates);
                    }
                }
            }

            // Mark every sampled `new` neighbor as `old` so it is not re-joined next round.
            for (u, cands) in new_cands.iter().enumerate() {
                let base = u * k_eff;
                for slot in &mut heaps.slots[base..base + k_eff] {
                    if slot.is_new && cands.iter().any(|&(_, cid)| cid == slot.id) {
                        slot.is_new = false;
                    }
                }
            }

            // Snapshot current worst-neighbor distance per vertex for lock-free parallel filtering.
            let worst_snapshot: Vec<Distance> = (0..n).map(|u| heaps.worst_dist(u)).collect();

            // Parallel local joins: evaluate new×new and new×old pairs per vertex.
            let batch_results = map_with_scratch(
                n,
                || (),
                |_, u| {
                    let nc = &new_cands[u];
                    let oc = &old_cands[u];
                    let mut updates: Vec<(PointId, PointId, Distance)> = Vec::new();
                    let mut evals = 0u64;

                    for i in 0..nc.len() {
                        let p = nc[i].1;
                        let pu = p as usize;
                        let wp = worst_snapshot[pu];

                        // new × new
                        for &(_, q) in &nc[i + 1..] {
                            if p == q {
                                continue;
                            }
                            let qu = q as usize;
                            let d = eval_pair(&metric, &coords, dim, pu, qu);
                            evals += 1;
                            if d <= wp || d <= worst_snapshot[qu] {
                                updates.push((p, q, d));
                            }
                        }

                        // new × old
                        for &(_, q) in oc {
                            if p == q {
                                continue;
                            }
                            let qu = q as usize;
                            let d = eval_pair(&metric, &coords, dim, pu, qu);
                            evals += 1;
                            if d <= wp || d <= worst_snapshot[qu] {
                                updates.push((p, q, d));
                            }
                        }
                    }
                    (updates, evals)
                },
            );

            let mut iter_updates = 0u64;
            for (updates, evals) in batch_results {
                distance_evals += evals;
                for (p, q, d) in updates {
                    if heaps.push(p as usize, q, d, true) {
                        iter_updates += 1;
                    }
                    if heaps.push(q as usize, p, d, true) {
                        iter_updates += 1;
                    }
                }
            }
            total_updates += iter_updates;
            if iter_updates <= update_threshold {
                break;
            }
        }

        let neighbor_graph = heaps.into_knn_result();
        let (search_indptr, search_indices) = build_diversified_search_graph(
            n,
            &neighbor_graph,
            &metric,
            &coords,
            dim,
            config.pruning_degree_multiplier,
            config.diversify_prob,
            &mut rng,
        );
        let stats = NNDescentStats {
            iterations,
            distance_evals,
            graph_updates: total_updates,
            n_trees: rp_trees.len(),
            search_graph_edges: search_indices.len(),
        };

        Ok(Self {
            n_points: n,
            dim,
            k_eff,
            metric,
            coords,
            neighbor_graph,
            search_indptr,
            search_indices,
            rp_trees,
            stats,
            seed: config.seed,
        })
    }

    /// Returns the number of indexed points.
    #[inline]
    #[must_use]
    pub fn num_points(&self) -> usize {
        self.n_points
    }

    /// Returns the coordinate dimensionality (`0` for precomputed metric spaces).
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the effective built neighbor-graph degree $\min(k, \max(n - 1, 0))$.
    #[inline]
    #[must_use]
    pub fn n_neighbors(&self) -> usize {
        self.k_eff
    }

    /// Returns the canonical metric name.
    #[must_use]
    pub fn metric_name(&self) -> String {
        self.metric.name()
    }

    /// Returns construction diagnostics.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> NNDescentStats {
        self.stats
    }

    /// Returns the approximate non-self $k$-NN graph computed during index construction.
    #[must_use]
    pub fn neighbor_graph(&self) -> KnnResult {
        self.neighbor_graph.clone()
    }

    /// Returns the diversified out-of-sample search graph as a [`CsrGraph`] (unit edge weights).
    #[must_use]
    pub fn search_graph(&self) -> CsrGraph {
        CsrGraph {
            indptr: self.search_indptr.clone(),
            indices: self.search_indices.clone(),
            data: vec![1.0; self.search_indices.len()],
        }
    }

    /// Exports a read-only structural snapshot for visualization and inspection.
    #[must_use]
    pub fn structure(&self) -> NNDescentStructure {
        let search_degrees: Vec<usize> = (0..self.n_points)
            .map(|u| self.search_indptr[u + 1] - self.search_indptr[u])
            .collect();
        let points_2d = if self.dim == 2 && !self.coords.is_empty() {
            Some(self.coords.clone())
        } else {
            None
        };
        NNDescentStructure {
            n_points: self.n_points,
            dim: self.dim,
            k: self.k_eff,
            metric: self.metric.name(),
            neighbor_indices: self.neighbor_graph.indices.clone(),
            neighbor_distances: self.neighbor_graph.distances.clone(),
            search_degrees,
            stats: self.stats,
            points_2d,
        }
    }

    /// Answers approximate $k$-nearest-neighbor queries via greedy beam search over the
    /// diversified search graph seeded by the RP-tree forest.
    ///
    /// Larger `epsilon >= 0` widens the search beam (`cutoff = best_k * (1 + epsilon)`),
    /// trading extra distance evaluations for higher recall.
    pub fn query_knn(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
        epsilon: f64,
    ) -> Result<KnnResult, TreeError> {
        if matches!(self.metric, GeneralMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "coordinate query_knn is not available for Precomputed NNDescent indexes"
                    .to_string(),
            ));
        }
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(TreeError::InvalidParameter(format!(
                "epsilon must be finite and non-negative, got {epsilon}"
            )));
        }
        let (num_queries, q_dim) = queries.dim();
        if q_dim != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: q_dim,
            });
        }
        let q_coords = collect_rows(queries)?;
        self.metric.validate_points(&q_coords, q_dim)?;
        let k_eff = k.min(self.n_points);
        if num_queries == 0 || k_eff == 0 {
            return Ok(KnnResult::empty(num_queries, k_eff));
        }

        // Exact singleton / tiny-index fast path.
        if self.n_points <= k_eff {
            let (indices, distances) = fill_knn_with_scratch(
                num_queries,
                k_eff,
                || Vec::<(Distance, PointId)>::with_capacity(self.n_points),
                |buf, qi, idx_row, dist_row| {
                    let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
                    buf.clear();
                    for u in 0..self.n_points {
                        let pt = &self.coords[u * self.dim..(u + 1) * self.dim];
                        buf.push((self.metric.distance(q, pt), u as PointId));
                    }
                    buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    for (slot, &(d, id)) in buf.iter().take(k_eff).enumerate() {
                        idx_row[slot] = id;
                        dist_row[slot] = d;
                    }
                },
            );
            return Ok(KnnResult {
                num_queries,
                k: k_eff,
                indices,
                distances,
            });
        }

        let n = self.n_points;
        let scale = 1.0 + epsilon;
        let min_seeds = (k_eff * 2).clamp(16, n);
        let (indices, distances) = fill_knn_with_scratch(
            num_queries,
            k_eff,
            || {
                (
                    vec![0u32; n],
                    0u32,
                    BinaryHeap::<MaxResult>::with_capacity(k_eff + 1),
                    BinaryHeap::<MinCandidate>::with_capacity(64),
                    Vec::<MaxResult>::with_capacity(k_eff),
                )
            },
            |(visited, stamp, best, frontier, sorted), qi, idx_row, dist_row| {
                // Bump generation stamp to mark all vertices unvisited in O(1).
                *stamp = stamp.wrapping_add(1);
                if *stamp == 0 {
                    visited.fill(0);
                    *stamp = 1;
                }
                let cur_stamp = *stamp;
                best.clear();
                frontier.clear();

                let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
                let mut seeded = 0usize;

                // Seed from RP-tree forest leaves.
                for tree in &self.rp_trees {
                    for &pid in tree.route_leaf(q) {
                        let u = pid as usize;
                        if visited[u] == cur_stamp {
                            continue;
                        }
                        visited[u] = cur_stamp;
                        seeded += 1;
                        let pt = &self.coords[u * self.dim..(u + 1) * self.dim];
                        let d = self.metric.distance(q, pt);
                        push_beam(best, frontier, k_eff, d, pid);
                    }
                }

                // Supplement with deterministic random entry points if RP leaves were sparse.
                if seeded < min_seeds {
                    let mut qrng =
                        SplitMix64::new(self.seed ^ (qi as u64).wrapping_mul(0x9E37_79B9));
                    let mut attempts = 0usize;
                    while seeded < min_seeds && attempts < min_seeds * 4 {
                        attempts += 1;
                        let u = qrng.next_usize(n);
                        if visited[u] == cur_stamp {
                            continue;
                        }
                        visited[u] = cur_stamp;
                        seeded += 1;
                        let pt = &self.coords[u * self.dim..(u + 1) * self.dim];
                        let d = self.metric.distance(q, pt);
                        push_beam(best, frontier, k_eff, d, u as PointId);
                    }
                }

                // Greedy best-first beam search over the diversified search graph.
                while let Some(cand) = frontier.pop() {
                    if best.len() == k_eff {
                        let worst = best.peek().map_or(f64::INFINITY, |r| r.dist);
                        if cand.dist > worst * scale {
                            break;
                        }
                    }
                    let u = cand.id as usize;
                    let start = self.search_indptr[u];
                    let end = self.search_indptr[u + 1];
                    for &nb in &self.search_indices[start..end] {
                        let nu = nb as usize;
                        if visited[nu] == cur_stamp {
                            continue;
                        }
                        visited[nu] = cur_stamp;
                        let pt = &self.coords[nu * self.dim..(nu + 1) * self.dim];
                        let d = self.metric.distance(q, pt);
                        let cutoff = if best.len() == k_eff {
                            best.peek().map_or(f64::INFINITY, |r| r.dist) * scale
                        } else {
                            f64::INFINITY
                        };
                        if d <= cutoff {
                            push_beam(best, frontier, k_eff, d, nb);
                        }
                    }
                }

                sorted.clear();
                sorted.extend(best.drain());
                sorted.sort_unstable();
                for (slot, item) in sorted.iter().enumerate() {
                    idx_row[slot] = item.id;
                    dist_row[slot] = item.dist;
                }
            },
        );

        Ok(KnnResult {
            num_queries,
            k: k_eff,
            indices,
            distances,
        })
    }
}

#[inline]
fn push_beam(
    best: &mut BinaryHeap<MaxResult>,
    frontier: &mut BinaryHeap<MinCandidate>,
    k_eff: usize,
    dist: Distance,
    id: PointId,
) {
    frontier.push(MinCandidate { dist, id });
    let cand = MaxResult { dist, id };
    if best.len() < k_eff {
        best.push(cand);
    } else if let Some(&top) = best.peek()
        && cand < top
    {
        best.pop();
        best.push(cand);
    }
}

/// Keeps up to `cap` items with smallest random priority keys without duplicate IDs.
#[inline]
fn push_bounded(list: &mut Vec<(u64, PointId)>, item: (u64, PointId), cap: usize) {
    if list.iter().any(|&(_, id)| id == item.1) {
        return;
    }
    if list.len() < cap {
        list.push(item);
        return;
    }
    // Replace the largest priority entry if the new item has a smaller priority key.
    let mut max_pos = 0usize;
    let mut max_prio = list[0].0;
    for (i, &(p, _)) in list.iter().enumerate().skip(1) {
        if p > max_prio {
            max_prio = p;
            max_pos = i;
        }
    }
    if item.0 < max_prio {
        list[max_pos] = item;
    }
}

#[inline]
fn eval_pair(metric: &GeneralMetric, coords: &[f64], dim: usize, u: usize, v: usize) -> Distance {
    match metric {
        GeneralMetric::Precomputed(pre) => pre.distance_ids(u as PointId, v as PointId),
        _ => {
            let a = &coords[u * dim..(u + 1) * dim];
            let b = &coords[v * dim..(v + 1) * dim];
            metric.distance(a, b)
        }
    }
}

fn collect_rows(mat: ArrayView2<'_, f64>) -> Result<Vec<f64>, TreeError> {
    if let Some(slice) = mat.as_slice() {
        ensure_all_finite(slice, "points")?;
        return Ok(slice.to_vec());
    }
    let (n, d) = mat.dim();
    let mut out = Vec::with_capacity(n * d);
    for row in mat.rows() {
        for &v in row {
            if !v.is_finite() {
                return Err(TreeError::NonFiniteValue(
                    "points contains NaN or infinite values".to_string(),
                ));
            }
            out.push(v);
        }
    }
    Ok(out)
}

/// Applies RNG occlusion diversification + reverse-edge augmentation + degree capping to produce
/// a sparse, navigable CSR search graph for out-of-sample greedy beam search.
#[allow(clippy::too_many_arguments)]
fn build_diversified_search_graph(
    n: usize,
    knn: &KnnResult,
    metric: &GeneralMetric,
    coords: &[f64],
    dim: usize,
    degree_mult: f64,
    diversify_prob: f64,
    rng: &mut SplitMix64,
) -> (Vec<usize>, Vec<PointId>) {
    let k = knn.k;
    let max_degree = ((k as f64) * degree_mult).ceil().max(1.0) as usize;
    let mut adj: Vec<Vec<(Distance, PointId)>> = vec![Vec::with_capacity(max_degree); n];

    // 1. Forward RNG diversification per vertex.
    for (u, adj_u) in adj.iter_mut().enumerate() {
        let row_start = u * k;
        let mut retained: Vec<(Distance, PointId)> = Vec::with_capacity(k);
        for j in 0..k {
            let v = knn.indices[row_start + j];
            if v == NULL_NODE || v == u as PointId {
                continue;
            }
            let d_uv = knn.distances[row_start + j];
            let mut occluded = false;
            if diversify_prob > 0.0 && !retained.is_empty() {
                for &(d_uw, w) in &retained {
                    if d_uw < d_uv {
                        let d_wv = eval_pair(metric, coords, dim, w as usize, v as usize);
                        if d_wv < d_uv && (diversify_prob >= 1.0 || rng.next_f64() < diversify_prob)
                        {
                            occluded = true;
                            break;
                        }
                    }
                }
            }
            if !occluded {
                retained.push((d_uv, v));
            }
        }
        *adj_u = retained;
    }

    // 2. Symmetrize with reverse edges so hub/isolated regions remain reachable.
    let mut rev_edges: Vec<Vec<(Distance, PointId)>> = vec![Vec::new(); n];
    for (u, edges) in adj.iter().enumerate() {
        for &(d, v) in edges {
            rev_edges[v as usize].push((d, u as PointId));
        }
    }

    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(n * max_degree);
    indptr.push(0);

    for (u, adj_u) in adj.iter_mut().enumerate() {
        let mut merged = std::mem::take(adj_u);
        merged.extend(rev_edges[u].iter().copied());
        merged.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        // Deduplicate preserving shortest distance and cap degree at `max_degree`.
        let mut written = 0usize;
        for &(d, v) in &merged {
            if written >= max_degree {
                break;
            }
            let start = indptr[u];
            if !indices[start..].contains(&v) {
                let _ = d;
                indices.push(v);
                written += 1;
            }
        }
        indptr.push(indices.len());
    }

    (indptr, indices)
}
