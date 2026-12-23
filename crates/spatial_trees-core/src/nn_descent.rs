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

#[cfg(feature = "ndarray")]
use ndarray::ArrayView2;

use crate::metrics::{
    GeneralMetric, Metric, Precomputed, PreparedCoords, PreparedQuery, euclid_dist_sq_unrolled,
};
use crate::parallel::{fill_knn_with_scratch, map_with_scratch};
use crate::types::{
    CsrGraph, Distance, FlatMatrix, KnnResult, NULL_NODE, NodeId, PointId, TreeError,
    ensure_all_finite, ensure_u32_capacity, err_msg,
};

/// High bit stored inside [`NeighborHeaps::ids`] indicating a newly discovered neighbor.
const IS_NEW_BIT: u32 = 1u32 << 31;
/// Mask extracting the 31-bit [`PointId`] from a packed [`NeighborHeaps::ids`] entry.
const ID_MASK: u32 = !IS_NEW_BIT;
/// Sentinel packed into [`NeighborHeaps::ids`] for unfilled slots (`i32::MAX as u32`).
const EMPTY_ID: u32 = ID_MASK;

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
            return Err(TreeError::InvalidParameter(err_msg!(
                "delta must be finite in [0, 1]",
                "delta must be finite in [0, 1], got {}",
                self.delta
            )));
        }
        if !self.pruning_degree_multiplier.is_finite() || self.pruning_degree_multiplier <= 0.0 {
            return Err(TreeError::InvalidParameter(err_msg!(
                "pruning_degree_multiplier must be finite > 0",
                "pruning_degree_multiplier must be finite > 0, got {}",
                self.pruning_degree_multiplier
            )));
        }
        if !self.diversify_prob.is_finite() || !(0.0..=1.0).contains(&self.diversify_prob) {
            return Err(TreeError::InvalidParameter(err_msg!(
                "diversify_prob must be finite in [0, 1]",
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

/// Structure-of-Arrays fixed-capacity max-heap storing `n` size-`k` neighbor heaps contiguously.
///
/// Packs the `is_new` flag into bit 31 of each `ids` entry (12 B/slot vs 16 B/slot AoS) and
/// sorts rows in place during [`Self::into_knn_result`] so the final [`KnnResult`] is produced
/// with zero extra heap allocation.
struct NeighborHeaps {
    n: usize,
    k: usize,
    dists: Vec<Distance>,
    ids: Vec<u32>,
}

impl NeighborHeaps {
    fn new(n: usize, k: usize) -> Self {
        Self {
            n,
            k,
            dists: vec![f64::INFINITY; n * k],
            ids: vec![EMPTY_ID; n * k],
        }
    }

    #[inline]
    fn worst_dist(&self, row: usize) -> Distance {
        if self.k == 0 {
            return f64::NEG_INFINITY;
        }
        self.dists[row * self.k]
    }

    /// Inserts `(id, dist)` with `is_new` into `row`'s max-heap if it improves on the current
    /// worst neighbor and is not already present. Returns `true` when the heap changed.
    #[inline]
    fn push(&mut self, row: usize, id: PointId, dist: Distance, is_new: bool) -> bool {
        if self.k == 0 || id == row as PointId {
            return false;
        }
        let k = self.k;
        let base = row * k;
        let d_slice = &mut self.dists[base..base + k];
        let id_slice = &mut self.ids[base..base + k];
        // Quick rejection against heap root (largest distance in this row).
        // Check `d_slice[0]` BEFORE touching `id_slice[0]` so rejected candidates (95%+) never
        // incur a second cache-line miss into the separate `ids` array.
        let root_d = d_slice[0];
        if dist > root_d {
            return false;
        }
        let root_id = id_slice[0] & ID_MASK;
        if dist == root_d && id >= root_id && root_id != EMPTY_ID {
            return false;
        }
        // Contiguous 32-bit duplicate-ID scan (4x denser in L1 cache than AoS slots).
        for &packed in id_slice.iter() {
            if (packed & ID_MASK) == id {
                return false;
            }
        }
        // Replace root and sift down (max-heap ordered by `(dist, id)`).
        d_slice[0] = dist;
        id_slice[0] = id | if is_new { IS_NEW_BIT } else { 0 };
        sift_down(d_slice, id_slice, k);
        true
    }

    /// Sorts every row ascending in place, clears `IS_NEW_BIT`, optionally finalizes squared
    /// Euclidean distances via `sqrt`, and moves `ids` + `dists` into a [`KnnResult`] with zero
    /// extra allocation.
    fn into_knn_result(mut self, take_sqrt: bool) -> KnnResult {
        let k = self.k;
        for r in 0..self.n {
            let base = r * k;
            let d_row = &mut self.dists[base..base + k];
            let id_row = &mut self.ids[base..base + k];
            // Strip `IS_NEW_BIT` and map unfilled sentinels to `NULL_NODE`.
            for slot in id_row.iter_mut() {
                let raw = *slot & ID_MASK;
                *slot = if raw == EMPTY_ID { NULL_NODE } else { raw };
            }
            // In-place heapsort (ascending by `(dist, id)`) directly on the valid max-heap!
            for end in (1..k).rev() {
                d_row.swap(0, end);
                id_row.swap(0, end);
                sift_down(d_row, id_row, end);
            }
            if take_sqrt {
                for d in d_row.iter_mut() {
                    if d.is_finite() {
                        *d = d.max(0.0).sqrt();
                    }
                }
            }
        }
        KnnResult {
            num_queries: self.n,
            k: self.k,
            indices: self.ids,
            distances: self.dists,
        }
    }
}

#[inline]
fn sift_down(d_row: &mut [Distance], id_row: &mut [u32], len: usize) {
    let mut i = 0usize;
    loop {
        let left = 2 * i + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let mut largest = i;
        if heap_gt(
            d_row[left],
            id_row[left] & ID_MASK,
            d_row[largest],
            id_row[largest] & ID_MASK,
        ) {
            largest = left;
        }
        if right < len
            && heap_gt(
                d_row[right],
                id_row[right] & ID_MASK,
                d_row[largest],
                id_row[largest] & ID_MASK,
            )
        {
            largest = right;
        }
        if largest == i {
            break;
        }
        d_row.swap(i, largest);
        id_row.swap(i, largest);
        i = largest;
    }
}

#[inline(always)]
fn heap_gt(da: Distance, ida: PointId, db: Distance, idb: PointId) -> bool {
    match da.total_cmp(&db) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => ida > idb,
    }
}

/// Compact 24-byte arena node for a single random-projection (RP) initialization tree.
///
/// Internal nodes reference a contiguous `dim`-element slice inside `RpTree::hyperplanes`
/// starting at `hp_or_begin`; leaves reference `RpTree::leaves[hp_or_begin..end_or_unused]`.
#[derive(Debug, Clone, Copy)]
struct RpNode {
    /// Hyperplane offset threshold (`dot(h, x) + offset <= 0` goes left).
    offset: f64,
    /// Left child node ID, or [`NULL_NODE`] for leaves.
    left: NodeId,
    /// Right child node ID, or [`NULL_NODE`] for leaves.
    right: NodeId,
    /// Start index into `RpTree::hyperplanes` (internal) or `RpTree::leaves` (leaf).
    hp_or_begin: u32,
    /// Exclusive end index into `RpTree::leaves` (leaf only; `0` for internal nodes).
    end_or_unused: u32,
}

/// Single flat-arena random-projection tree used for initialization and query entry seeding.
#[derive(Debug, Clone)]
struct RpTree {
    dim: usize,
    nodes: Vec<RpNode>,
    hyperplanes: Vec<f64>,
    leaves: Vec<PointId>,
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
        let est_leaves = (n / leaf_size.max(1)) + 2;
        let mut nodes = Vec::with_capacity(est_leaves * 2 + 4);
        let mut hyperplanes = Vec::with_capacity(est_leaves * dim);
        let mut h_scratch = vec![0.0_f64; dim];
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
            h_scratch: &mut [f64],
            nodes: &mut Vec<RpNode>,
            hyperplanes: &mut Vec<f64>,
        ) -> NodeId {
            let count = order.len();
            let nid = nodes.len() as NodeId;
            if count <= leaf_size || depth >= max_depth {
                let b = base_offset as u32;
                let e = (base_offset + count) as u32;
                nodes.push(RpNode {
                    offset: 0.0,
                    left: NULL_NODE,
                    right: NULL_NODE,
                    hp_or_begin: b,
                    end_or_unused: e,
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

            let offset = if angular {
                let n0 = p0.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-12);
                let n1 = p1.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-12);
                for d in 0..dim {
                    h_scratch[d] = p0[d] / n0 - p1[d] / n1;
                }
                0.0
            } else {
                let mut off = 0.0_f64;
                for d in 0..dim {
                    let diff = p0[d] - p1[d];
                    h_scratch[d] = diff;
                    off -= diff * 0.5 * (p0[d] + p1[d]);
                }
                off
            };

            let h_norm_sq: f64 = h_scratch.iter().map(|&v| v * v).sum();
            let split = if h_norm_sq > 1e-24 {
                // Partition in-place by hyperplane margin `dot(h, x) + offset <= 0`.
                let mut left = 0usize;
                let mut right = count;
                while left < right {
                    let pid = order[left] as usize;
                    let pt = &coords[pid * dim..(pid + 1) * dim];
                    let mut margin = offset;
                    for d in 0..dim {
                        margin += h_scratch[d] * pt[d];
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
                nodes.push(RpNode {
                    offset: 0.0,
                    left: NULL_NODE,
                    right: NULL_NODE,
                    hp_or_begin: b,
                    end_or_unused: e,
                });
                return nid;
            }

            let hp_offset = hyperplanes.len() as u32;
            hyperplanes.extend_from_slice(h_scratch);
            nodes.push(RpNode {
                offset,
                left: NULL_NODE,
                right: NULL_NODE,
                hp_or_begin: hp_offset,
                end_or_unused: 0,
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
                h_scratch,
                nodes,
                hyperplanes,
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
                h_scratch,
                nodes,
                hyperplanes,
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
                &mut h_scratch,
                &mut nodes,
                &mut hyperplanes,
            );
        }
        nodes.shrink_to_fit();
        hyperplanes.shrink_to_fit();
        Self {
            dim,
            nodes,
            hyperplanes,
            leaves: order,
        }
    }

    /// Routes query `q` from root to leaf and returns the slice of candidate point IDs.
    #[inline]
    fn route_leaf(&self, q: &[f64]) -> &[PointId] {
        if self.nodes.is_empty() {
            return &[];
        }
        let mut cur = 0usize;
        let dim = self.dim;
        loop {
            let node = self.nodes[cur];
            if node.left == NULL_NODE {
                return &self.leaves[node.hp_or_begin as usize..node.end_or_unused as usize];
            }
            let h = &self.hyperplanes[node.hp_or_begin as usize..node.hp_or_begin as usize + dim];
            let mut margin = node.offset;
            for (&h_d, &q_d) in h.iter().zip(q.iter()) {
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

/// Exact-sized 2-pass CSR candidate pools storing BOTH `new` and `old` local-join candidates
/// inside one shared `ids` buffer (`<= 2 * n * k` entries total, vs `2 * n * cap` dense stride)
/// and allocating priority reservoirs only for rows whose degree exceeds `cap`.
struct CsrCandPools {
    n: usize,
    cap: usize,
    /// Shared flat candidate IDs: `new` rows occupy `[0..new_total)`, `old` occupy `[new_total..]`.
    ids: Vec<PointId>,
    /// Shared priority reservoirs (`cap` entries per overflowing row across both `new` and `old`).
    prios: Vec<u32>,
    new_off: Vec<u32>,
    new_len: Vec<u16>,
    new_ov: Vec<u32>,
    old_off: Vec<u32>,
    old_len: Vec<u16>,
    old_ov: Vec<u32>,
    /// Reusable degree counters populated in Pass 1.
    new_deg: Vec<u16>,
    old_deg: Vec<u16>,
}

impl CsrCandPools {
    fn new(n: usize, cap: usize) -> Self {
        Self {
            n,
            cap,
            ids: Vec::new(),
            prios: Vec::new(),
            new_off: vec![0u32; n],
            new_len: vec![0u16; n],
            new_ov: vec![NULL_NODE; n],
            old_off: vec![0u32; n],
            old_len: vec![0u16; n],
            old_ov: vec![NULL_NODE; n],
            new_deg: vec![0u16; n],
            old_deg: vec![0u16; n],
        }
    }

    /// Rebuilds bounded forward + reverse `new` and `old` candidate lists in two linear passes
    /// over `heaps` and marks every sampled `new` neighbor as `old`.
    fn populate_and_mark_old(&mut self, heaps: &mut NeighborHeaps, rng: &mut SplitMix64) {
        let n = self.n;
        let k = heaps.k;
        let cap = self.cap;

        // Pass 1: count exact forward + reverse degrees into `new_deg` and `old_deg`.
        self.new_deg.fill(0);
        self.old_deg.fill(0);
        for u in 0..n {
            let base = u * k;
            for j in 0..k {
                let packed = heaps.ids[base + j];
                let v = packed & ID_MASK;
                if v == EMPTY_ID {
                    continue;
                }
                if (packed & IS_NEW_BIT) != 0 {
                    self.new_deg[u] = self.new_deg[u].saturating_add(1);
                    self.new_deg[v as usize] = self.new_deg[v as usize].saturating_add(1);
                } else {
                    self.old_deg[u] = self.old_deg[u].saturating_add(1);
                    self.old_deg[v as usize] = self.old_deg[v as usize].saturating_add(1);
                }
            }
        }

        // Prefix-sum capped row capacities into ONE shared `ids` buffer and overflow-only `prios`.
        let mut cursor = 0usize;
        let mut ov_count = 0u32;
        for (deg_arr, off_arr, ov_arr) in [
            (&self.new_deg, &mut self.new_off, &mut self.new_ov),
            (&self.old_deg, &mut self.old_off, &mut self.old_ov),
        ] {
            for u in 0..n {
                off_arr[u] = cursor as u32;
                let deg = deg_arr[u] as usize;
                if deg > cap {
                    ov_arr[u] = ov_count;
                    ov_count += 1;
                    cursor += cap;
                } else {
                    ov_arr[u] = NULL_NODE;
                    cursor += deg;
                }
            }
        }

        self.ids.resize(cursor, NULL_NODE);
        self.prios.resize(ov_count as usize * cap, u32::MAX);
        self.new_len.fill(0);
        self.old_len.fill(0);

        // Pass 2: scatter deduplicated forward + reverse candidates with priority reservoir sampling
        // only on rows whose degree exceeds `cap`.
        for u in 0..n {
            let base = u * k;
            for j in 0..k {
                let packed = heaps.ids[base + j];
                let v_id = packed & ID_MASK;
                if v_id == EMPTY_ID {
                    continue;
                }
                let v = v_id as usize;
                let prio = (rng.next_u64() >> 32) as u32;
                let (off, len, ov) = if (packed & IS_NEW_BIT) != 0 {
                    (&self.new_off, &mut self.new_len, &self.new_ov)
                } else {
                    (&self.old_off, &mut self.old_len, &self.old_ov)
                };
                push_csr_cand(
                    &mut self.ids,
                    &mut self.prios,
                    cap,
                    off[u] as usize,
                    &mut len[u],
                    ov[u],
                    prio,
                    v_id,
                );
                push_csr_cand(
                    &mut self.ids,
                    &mut self.prios,
                    cap,
                    off[v] as usize,
                    &mut len[v],
                    ov[v],
                    prio,
                    u as PointId,
                );
            }
        }

        // Mark every sampled `new` neighbor as `old` so it is not re-joined next round.
        for u in 0..n {
            let nc = self.new_row(u);
            if nc.is_empty() {
                continue;
            }
            let base = u * k;
            for packed in &mut heaps.ids[base..base + k] {
                if (*packed & IS_NEW_BIT) != 0 && nc.contains(&(*packed & ID_MASK)) {
                    *packed &= ID_MASK;
                }
            }
        }
    }

    #[inline]
    fn new_row(&self, u: usize) -> &[PointId] {
        let base = self.new_off[u] as usize;
        &self.ids[base..base + self.new_len[u] as usize]
    }

    #[inline]
    fn old_row(&self, u: usize) -> &[PointId] {
        let base = self.old_off[u] as usize;
        &self.ids[base..base + self.old_len[u] as usize]
    }
}

#[allow(clippy::too_many_arguments)]
fn push_csr_cand(
    ids: &mut [PointId],
    prios: &mut [u32],
    cap: usize,
    base: usize,
    row_len: &mut u16,
    ov_slot: u32,
    prio: u32,
    id: PointId,
) {
    let len = *row_len as usize;
    if ids[base..base + len].contains(&id) {
        return;
    }
    if len < cap {
        ids[base + len] = id;
        if ov_slot != NULL_NODE {
            prios[ov_slot as usize * cap + len] = prio;
        }
        *row_len = (len + 1) as u16;
        return;
    }
    debug_assert_ne!(ov_slot, NULL_NODE);
    let p_base = ov_slot as usize * cap;
    let pr_slice = &mut prios[p_base..p_base + cap];
    let mut max_pos = 0usize;
    let mut max_prio = pr_slice[0];
    for (i, &p) in pr_slice.iter().enumerate().skip(1) {
        if p > max_prio {
            max_prio = p;
            max_pos = i;
        }
    }
    if prio < max_prio {
        ids[base + max_pos] = id;
        pr_slice[max_pos] = prio;
    }
}

/// Flat L1-resident sorted top-k sink for beam search (SoA `dists` + `ids`, zero per-query alloc).
struct BeamKnnSink {
    k: usize,
    len: usize,
    dists: Vec<Distance>,
    ids: Vec<PointId>,
}

impl BeamKnnSink {
    fn new(k: usize) -> Self {
        Self {
            k,
            len: 0,
            dists: vec![f64::INFINITY; k],
            ids: vec![NULL_NODE; k],
        }
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.len = 0;
        self.dists.fill(f64::INFINITY);
        self.ids.fill(NULL_NODE);
    }

    #[inline(always)]
    fn bound(&self) -> Distance {
        self.dists[self.k - 1]
    }

    #[inline(always)]
    fn push(&mut self, dist: Distance, id: PointId) {
        let last = self.k - 1;
        let wd = self.dists[last];
        if dist > wd || (dist == wd && id >= self.ids[last]) {
            return;
        }
        let mut pos = if self.len < self.k {
            let p = self.len;
            self.len += 1;
            p
        } else {
            last
        };
        while pos > 0 {
            let pd = self.dists[pos - 1];
            let pid = self.ids[pos - 1];
            if pd > dist || (pd == dist && pid > id) {
                self.dists[pos] = pd;
                self.ids[pos] = pid;
                pos -= 1;
            } else {
                break;
            }
        }
        self.dists[pos] = dist;
        self.ids[pos] = id;
    }

    #[inline]
    fn write_sorted(&self, take_sqrt: bool, idx_row: &mut [PointId], dist_row: &mut [Distance]) {
        let k = self.k;
        idx_row[..k].copy_from_slice(&self.ids[..k]);
        if take_sqrt {
            for slot in 0..k {
                dist_row[slot] = self.dists[slot].max(0.0).sqrt();
            }
        } else {
            dist_row[..k].copy_from_slice(&self.dists[..k]);
        }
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
    /// Pre-transformed coordinates for fast exact non-$L_p$ distance evaluation.
    prepared: PreparedCoords,
    neighbor_graph: KnnResult,
    search_indptr: Vec<u32>,
    search_indices: Vec<PointId>,
    rp_trees: Vec<RpTree>,
    stats: NNDescentStats,
    seed: u64,
}

impl NNDescent {
    /// Builds an NN-Descent index over coordinate matrix `points` of shape `(n, d)` under `metric`.
    #[cfg(feature = "ndarray")]
    pub fn build(
        points: ArrayView2<'_, f64>,
        metric: GeneralMetric,
        config: NNDescentConfig,
    ) -> Result<Self, TreeError> {
        let (n, dim) = points.dim();
        let coords = collect_rows(points)?;
        Self::build_validated(coords, n, dim, metric, config)
    }

    /// Builds an NN-Descent index over a flat row-major [`FlatMatrix`] without `ndarray`.
    pub fn build_flat(
        points: FlatMatrix<'_>,
        metric: GeneralMetric,
        config: NNDescentConfig,
    ) -> Result<Self, TreeError> {
        let (n, dim) = points.dim();
        ensure_all_finite(points.as_slice(), "points")?;
        Self::build_validated(points.as_slice().to_vec(), n, dim, metric, config)
    }

    fn build_validated(
        coords: Vec<f64>,
        n: usize,
        dim: usize,
        metric: GeneralMetric,
        config: NNDescentConfig,
    ) -> Result<Self, TreeError> {
        if matches!(metric, GeneralMetric::Precomputed(_)) {
            return Err(TreeError::UnsupportedMetric(
                "use NNDescent::from_precomputed for Precomputed metrics".to_string(),
            ));
        }
        config.validate()?;
        if dim == 0 {
            return Err(TreeError::InvalidParameter(
                "points must have at least 1 dimension".to_string(),
            ));
        }
        ensure_u32_capacity(n)?;
        if n > i32::MAX as usize {
            return Err(TreeError::InvalidParameter(
                "NNDescent supports at most 2^31 - 1 points".to_string(),
            ));
        }
        metric.validate_points(&coords, dim)?;

        Self::build_internal(n, dim, coords, metric, config)
    }

    /// Builds an NN-Descent approximate $k$-NN graph over a [`Precomputed`] finite metric space.
    pub fn from_precomputed(pre: Precomputed, config: NNDescentConfig) -> Result<Self, TreeError> {
        config.validate()?;
        let n = pre.len();
        ensure_u32_capacity(n)?;
        if n > i32::MAX as usize {
            return Err(TreeError::InvalidParameter(
                "NNDescent supports at most 2^31 - 1 points".to_string(),
            ));
        }
        Self::build_internal(n, 0, Vec::new(), GeneralMetric::Precomputed(pre), config)
    }

    fn build_internal(
        n: usize,
        dim: usize,
        mut coords: Vec<f64>,
        metric: GeneralMetric,
        config: NNDescentConfig,
    ) -> Result<Self, TreeError> {
        let prepared = if dim > 0 {
            PreparedCoords::build(&metric, &coords, n, dim)
        } else {
            PreparedCoords::None
        };
        let is_euclid = matches!(metric, GeneralMetric::Euclidean);
        let k_eff = if n <= 1 {
            0
        } else {
            config.n_neighbors.min(n - 1)
        };
        if n <= 1 || k_eff == 0 {
            let search_indptr = vec![0u32; n + 1];
            return Ok(Self {
                n_points: n,
                dim,
                k_eff: 0,
                metric,
                coords,
                prepared,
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
        let mut n_trees_built = 0usize;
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
            n_trees_built = rp_trees.len();
            // Seed neighbor heaps with all intra-leaf pairs from the RP-tree forest.
            for tree in &rp_trees {
                for node in &tree.nodes {
                    if node.left != NULL_NODE {
                        continue;
                    }
                    let leaf = &tree.leaves[node.hp_or_begin as usize..node.end_or_unused as usize];
                    for i in 0..leaf.len() {
                        let u = leaf[i] as usize;
                        for &vj in &leaf[i + 1..] {
                            let v = vj as usize;
                            let d = eval_pair_raw(&metric, &prepared, &coords, dim, u, v);
                            distance_evals += 1;
                            heaps.push(u, vj, d, true);
                            heaps.push(v, leaf[i], d, true);
                        }
                    }
                }
            }
            // Retain only 2 pruned RP-trees for query seeding (PyNNDescent style) and release the
            // remaining forest BEFORE allocating local-join buffers.
            rp_trees.truncate(2);
            rp_trees.shrink_to_fit();
        }

        // When `PreparedCoords` handles all pairwise and query distances (e.g. Cosine, Hellinger,
        // Haversine, JensenShannon), raw `coords` is only needed by `RpTree::build` and 2D
        // `structure()`. Release it BEFORE allocating local-join candidate pools to avoid doubling
        // coordinate memory.
        if prepared.is_active() && dim != 2 {
            coords = Vec::new();
        }

        // Exact small-n fast path when every other vertex belongs to the k-NN graph.
        if n <= k_eff + 1 {
            for u in 0..n {
                for v in (u + 1)..n {
                    let d = eval_pair_raw(&metric, &prepared, &coords, dim, u, v);
                    distance_evals += 1;
                    heaps.push(u, v as PointId, d, true);
                    heaps.push(v, u as PointId, d, true);
                }
            }
            let neighbor_graph = heaps.into_knn_result(is_euclid);
            let (search_indptr, search_indices) = build_diversified_search_graph(
                n,
                &neighbor_graph,
                &metric,
                &prepared,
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
                prepared,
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
                let d = eval_pair_raw(&metric, &prepared, &coords, dim, u, v);
                distance_evals += 1;
                heaps.push(u, v as PointId, d, true);
            }
        }

        // 3. Iterative NN-Descent local joins using exact-sized CSR candidate pools.
        let max_candidates = config
            .max_candidates
            .unwrap_or_else(|| (2 * k_eff).clamp(20, 60));
        let max_iters = config
            .max_iters
            .unwrap_or_else(|| ((n as f64).log2().ceil() as usize).max(5));
        let update_threshold = (config.delta * (n * k_eff) as f64).floor() as u64;

        let mut pools = CsrCandPools::new(n, max_candidates);
        let mut iterations = 0u32;
        let mut total_updates = 0u64;

        #[cfg(feature = "parallel")]
        let mut worst_snapshot: Vec<Distance> = vec![f64::INFINITY; n];

        for _ in 0..max_iters {
            iterations += 1;
            pools.populate_and_mark_old(&mut heaps, &mut rng);

            let mut iter_updates = 0u64;

            #[cfg(feature = "parallel")]
            let use_par = n >= crate::parallel::PAR_THRESHOLD && rayon::current_num_threads() > 1;
            #[cfg(not(feature = "parallel"))]
            let use_par = false;

            if use_par {
                #[cfg(feature = "parallel")]
                {
                    use rayon::prelude::*;

                    for (u, w) in worst_snapshot.iter_mut().enumerate() {
                        *w = heaps.worst_dist(u);
                    }
                    // Process vertices in bounded macro-batches so temporary update buffers stay
                    // small (< 2 MB) and `worst_snapshot` tightens mid-iteration.
                    const MACRO_BATCH: usize = 4096;
                    const SUB_CHUNKS: usize = 32;
                    type JoinChunk = (Vec<(PointId, PointId, Distance)>, u64);
                    let mut b_start = 0usize;
                    while b_start < n {
                        let b_end = (b_start + MACRO_BATCH).min(n);
                        let b_len = b_end - b_start;
                        let step = b_len.div_ceil(SUB_CHUNKS).max(1);
                        let n_chunks = b_len.div_ceil(step);
                        let chunk_out: Vec<JoinChunk> = (0..n_chunks)
                            .into_par_iter()
                            .map(|ci| {
                                let lo = b_start + ci * step;
                                let hi = (lo + step).min(b_end);
                                let mut updates: Vec<(PointId, PointId, Distance)> = Vec::new();
                                let mut evals = 0u64;
                                for u in lo..hi {
                                    let nc = pools.new_row(u);
                                    let oc = pools.old_row(u);
                                    for i in 0..nc.len() {
                                        let p = nc[i];
                                        let pu = p as usize;
                                        let wp = worst_snapshot[pu];
                                        for &q in &nc[i + 1..] {
                                            if p == q {
                                                continue;
                                            }
                                            let qu = q as usize;
                                            let d = eval_pair_raw(
                                                &metric, &prepared, &coords, dim, pu, qu,
                                            );
                                            evals += 1;
                                            if d <= wp || d <= worst_snapshot[qu] {
                                                updates.push((p, q, d));
                                            }
                                        }
                                        for &q in oc {
                                            if p == q {
                                                continue;
                                            }
                                            let qu = q as usize;
                                            let d = eval_pair_raw(
                                                &metric, &prepared, &coords, dim, pu, qu,
                                            );
                                            evals += 1;
                                            if d <= wp || d <= worst_snapshot[qu] {
                                                updates.push((p, q, d));
                                            }
                                        }
                                    }
                                }
                                (updates, evals)
                            })
                            .collect();

                        for (updates, evals) in chunk_out {
                            distance_evals += evals;
                            for (p, q, d) in updates {
                                let pu = p as usize;
                                let qu = q as usize;
                                if heaps.push(pu, q, d, true) {
                                    iter_updates += 1;
                                    worst_snapshot[pu] = heaps.worst_dist(pu);
                                }
                                if heaps.push(qu, p, d, true) {
                                    iter_updates += 1;
                                    worst_snapshot[qu] = heaps.worst_dist(qu);
                                }
                            }
                        }
                        b_start = b_end;
                    }
                }
            } else {
                // Zero-allocation sequential local-join path pushing directly into `heaps`,
                // hoisting `p`'s heap bound `wp` and coordinate slice outside both inner loops.
                for u in 0..n {
                    let nc = pools.new_row(u);
                    let oc = pools.old_row(u);
                    for i in 0..nc.len() {
                        let p = nc[i];
                        let pu = p as usize;
                        let a = if is_euclid {
                            &coords[pu * dim..(pu + 1) * dim]
                        } else {
                            &[]
                        };
                        let mut wp = heaps.worst_dist(pu);
                        for peers in [&nc[i + 1..], oc] {
                            for &q in peers {
                                if p == q {
                                    continue;
                                }
                                let qu = q as usize;
                                let d = if is_euclid {
                                    let b = &coords[qu * dim..(qu + 1) * dim];
                                    euclid_dist_sq_unrolled(a, b)
                                } else {
                                    eval_pair_raw(&metric, &prepared, &coords, dim, pu, qu)
                                };
                                distance_evals += 1;
                                if d <= wp && heaps.push(pu, q, d, true) {
                                    iter_updates += 1;
                                    wp = heaps.worst_dist(pu);
                                }
                                if d <= heaps.worst_dist(qu) && heaps.push(qu, p, d, true) {
                                    iter_updates += 1;
                                }
                            }
                        }
                    }
                }
            }

            total_updates += iter_updates;
            if iter_updates <= update_threshold {
                break;
            }
        }

        drop(pools);
        #[cfg(feature = "parallel")]
        drop(worst_snapshot);

        let neighbor_graph = heaps.into_knn_result(is_euclid);
        let (search_indptr, search_indices) = build_diversified_search_graph(
            n,
            &neighbor_graph,
            &metric,
            &prepared,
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
            n_trees: n_trees_built,
            search_graph_edges: search_indices.len(),
        };

        Ok(Self {
            n_points: n,
            dim,
            k_eff,
            metric,
            coords,
            prepared,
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
            indptr: self.search_indptr.iter().map(|&x| x as usize).collect(),
            indices: self.search_indices.clone(),
            data: vec![1.0; self.search_indices.len()],
        }
    }

    /// Exports a read-only structural snapshot for visualization and inspection.
    #[must_use]
    pub fn structure(&self) -> NNDescentStructure {
        let search_degrees: Vec<usize> = (0..self.n_points)
            .map(|u| (self.search_indptr[u + 1] - self.search_indptr[u]) as usize)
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
    #[cfg(feature = "ndarray")]
    pub fn query_knn(
        &self,
        queries: ArrayView2<'_, f64>,
        k: usize,
        epsilon: f64,
    ) -> Result<KnnResult, TreeError> {
        let (num_queries, q_dim) = queries.dim();
        let q_coords = crate::types::borrow_array_view(queries)?;
        self.query_knn_slice(&q_coords, num_queries, q_dim, k, epsilon)
    }

    /// Answers approximate $k$-NN queries over a [`FlatMatrix`] without `ndarray`.
    pub fn query_knn_flat(
        &self,
        queries: FlatMatrix<'_>,
        k: usize,
        epsilon: f64,
    ) -> Result<KnnResult, TreeError> {
        let (num_queries, q_dim) = queries.dim();
        ensure_all_finite(queries.as_slice(), "points")?;
        self.query_knn_slice(queries.as_slice(), num_queries, q_dim, k, epsilon)
    }

    fn query_knn_slice(
        &self,
        q_coords: &[f64],
        num_queries: usize,
        q_dim: usize,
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
            return Err(TreeError::InvalidParameter(err_msg!(
                "epsilon must be finite and non-negative",
                "epsilon must be finite and non-negative, got {epsilon}"
            )));
        }
        if q_dim != self.dim {
            return Err(TreeError::DimensionMismatch {
                expected: self.dim,
                actual: q_dim,
            });
        }
        self.metric.validate_points(q_coords, q_dim)?;
        let k_eff = k.min(self.n_points);
        if num_queries == 0 || k_eff == 0 {
            return Ok(KnnResult::empty(num_queries, k_eff));
        }

        // Exact singleton / tiny-index fast path.
        if self.n_points <= k_eff {
            let use_prepared = self.prepared.is_active();
            let (indices, distances) = fill_knn_with_scratch(
                num_queries,
                k_eff,
                || {
                    (
                        Vec::<(Distance, PointId)>::with_capacity(self.n_points),
                        PreparedQuery::default(),
                    )
                },
                |(buf, p_query), qi, idx_row, dist_row| {
                    let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
                    if use_prepared {
                        self.prepared.prepare_query(q, p_query);
                    }
                    buf.clear();
                    for u in 0..self.n_points {
                        let d = if use_prepared {
                            self.prepared.dist_prepared_query(u as PointId, p_query)
                        } else {
                            let pt = &self.coords[u * self.dim..(u + 1) * self.dim];
                            self.metric.distance(q, pt)
                        };
                        buf.push((d, u as PointId));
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
        let is_euclid = matches!(self.metric, GeneralMetric::Euclidean);
        let use_prepared = self.prepared.is_active();
        let scale = 1.0 + epsilon;
        let raw_scale = if is_euclid { scale * scale } else { scale };
        let min_seeds = (k_eff * 2).max(16).min(n);
        let n_words = n.div_ceil(64);
        let sparse_reset = n_words > 2048;
        let (indices, distances) = fill_knn_with_scratch(
            num_queries,
            k_eff,
            || {
                (
                    vec![0u64; n_words],
                    Vec::<u32>::with_capacity(if sparse_reset { 64 } else { 0 }),
                    BeamKnnSink::new(k_eff),
                    BinaryHeap::<MinCandidate>::with_capacity(64),
                    PreparedQuery::default(),
                )
            },
            |(visited_bits, touched_words, best, frontier, p_query), qi, idx_row, dist_row| {
                if sparse_reset {
                    for w in touched_words.drain(..) {
                        visited_bits[w as usize] = 0;
                    }
                } else {
                    visited_bits.fill(0);
                }
                best.reset();
                frontier.clear();

                let q = &q_coords[qi * self.dim..(qi + 1) * self.dim];
                if use_prepared {
                    self.prepared.prepare_query(q, p_query);
                }
                let mut seeded = 0usize;

                let eval_q = |u: usize, p_query: &PreparedQuery| -> Distance {
                    if use_prepared {
                        self.prepared.dist_prepared_query(u as PointId, p_query)
                    } else if is_euclid {
                        let pt = &self.coords[u * self.dim..(u + 1) * self.dim];
                        euclid_dist_sq_unrolled(q, pt)
                    } else {
                        let pt = &self.coords[u * self.dim..(u + 1) * self.dim];
                        self.metric.distance(q, pt)
                    }
                };

                // Seed from RP-tree forest leaves.
                for tree in &self.rp_trees {
                    for &pid in tree.route_leaf(q) {
                        let u = pid as usize;
                        if !mark_visited(visited_bits, touched_words, sparse_reset, u) {
                            continue;
                        }
                        seeded += 1;
                        let d = eval_q(u, p_query);
                        frontier.push(MinCandidate { dist: d, id: pid });
                        best.push(d, pid);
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
                        if !mark_visited(visited_bits, touched_words, sparse_reset, u) {
                            continue;
                        }
                        seeded += 1;
                        let d = eval_q(u, p_query);
                        let pid = u as PointId;
                        frontier.push(MinCandidate { dist: d, id: pid });
                        best.push(d, pid);
                    }
                }

                // Greedy best-first beam search over the diversified search graph.
                let mut best_bound = best.bound();
                let mut cutoff = best_bound * raw_scale;
                while let Some(cand) = frontier.pop() {
                    if cand.dist > cutoff {
                        break;
                    }
                    let u = cand.id as usize;
                    let start = self.search_indptr[u] as usize;
                    let end = self.search_indptr[u + 1] as usize;
                    for &nb in &self.search_indices[start..end] {
                        let nu = nb as usize;
                        if !mark_visited(visited_bits, touched_words, sparse_reset, nu) {
                            continue;
                        }
                        let d = eval_q(nu, p_query);
                        if d <= cutoff {
                            frontier.push(MinCandidate { dist: d, id: nb });
                            if d <= best_bound {
                                best.push(d, nb);
                                best_bound = best.bound();
                                cutoff = best_bound * raw_scale;
                            }
                        }
                    }
                }

                best.write_sorted(is_euclid, idx_row, dist_row);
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

/// Marks vertex `u` in the L1-resident visited bitset, returning `true` if newly visited.
#[inline(always)]
fn mark_visited(bits: &mut [u64], touched: &mut Vec<u32>, sparse_reset: bool, u: usize) -> bool {
    let word = u >> 6;
    let mask = 1u64 << (u & 63);
    let prev = bits[word];
    if (prev & mask) != 0 {
        return false;
    }
    if sparse_reset && prev == 0 {
        touched.push(word as u32);
    }
    bits[word] = prev | mask;
    true
}

#[inline]
fn eval_pair_raw(
    metric: &GeneralMetric,
    prepared: &PreparedCoords,
    coords: &[f64],
    dim: usize,
    u: usize,
    v: usize,
) -> Distance {
    if prepared.is_active() {
        return prepared.dist_pair(u as PointId, prepared, v as PointId);
    }
    match metric {
        GeneralMetric::Precomputed(pre) => pre.distance_ids(u as PointId, v as PointId),
        GeneralMetric::Euclidean => {
            let a = &coords[u * dim..(u + 1) * dim];
            let b = &coords[v * dim..(v + 1) * dim];
            euclid_dist_sq_unrolled(a, b)
        }
        _ => {
            let a = &coords[u * dim..(u + 1) * dim];
            let b = &coords[v * dim..(v + 1) * dim];
            metric.distance(a, b)
        }
    }
}

#[cfg(feature = "ndarray")]
fn collect_rows(mat: ArrayView2<'_, f64>) -> Result<Vec<f64>, TreeError> {
    Ok(crate::types::borrow_array_view(mat)?.into_owned())
}

/// Applies RNG occlusion diversification + flat CSR reverse-edge augmentation + degree capping
/// to produce a sparse, navigable CSR search graph with zero per-vertex `Vec` allocations.
#[allow(clippy::too_many_arguments)]
fn build_diversified_search_graph(
    n: usize,
    knn: &KnnResult,
    metric: &GeneralMetric,
    prepared: &PreparedCoords,
    coords: &[f64],
    dim: usize,
    degree_mult: f64,
    diversify_prob: f64,
    rng: &mut SplitMix64,
) -> (Vec<u32>, Vec<PointId>) {
    let k = knn.k;
    let is_euclid = matches!(metric, GeneralMetric::Euclidean);
    let max_degree = ((k as f64) * degree_mult).ceil().max(1.0) as usize;

    // 1. Forward RNG diversification stored in flat CSR buffers (pre-sized to ~50% retention).
    let est_fwd = (n * k) / 2 + n;
    let mut fwd_indptr = Vec::with_capacity(n + 1);
    fwd_indptr.push(0u32);
    let mut fwd_ids: Vec<PointId> = Vec::with_capacity(est_fwd);
    let mut fwd_dists: Vec<Distance> = Vec::with_capacity(est_fwd);
    let mut rev_counts = vec![0u32; n];
    let mut retained: Vec<(Distance, PointId)> = Vec::with_capacity(k);

    for u in 0..n {
        retained.clear();
        let row_start = u * k;
        for j in 0..k {
            let v = knn.indices[row_start + j];
            if v == NULL_NODE || v == u as PointId {
                continue;
            }
            let d_uv = knn.distances[row_start + j];
            let d_uv_raw = if is_euclid { d_uv * d_uv } else { d_uv };
            let mut occluded = false;
            if diversify_prob > 0.0 && !retained.is_empty() {
                for &(d_uw, w) in &retained {
                    if d_uw < d_uv {
                        let d_wv_raw =
                            eval_pair_raw(metric, prepared, coords, dim, w as usize, v as usize);
                        if d_wv_raw < d_uv_raw
                            && (diversify_prob >= 1.0 || rng.next_f64() < diversify_prob)
                        {
                            occluded = true;
                            break;
                        }
                    }
                }
            }
            if !occluded {
                retained.push((d_uv, v));
                rev_counts[v as usize] += 1;
            }
        }
        for &(d_uv, v) in &retained {
            fwd_ids.push(v);
            fwd_dists.push(d_uv);
        }
        fwd_indptr.push(fwd_ids.len() as u32);
    }

    // 2. Flat CSR scatter for reverse edges (zero per-vertex Vec allocations).
    let total_fwd = fwd_ids.len();
    let mut rev_indptr = Vec::with_capacity(n + 1);
    let mut running = 0u32;
    for &c in &rev_counts {
        rev_indptr.push(running);
        running += c;
    }
    rev_indptr.push(running);
    let mut rev_cursor = rev_indptr[..n].to_vec();
    let mut rev_ids = vec![0 as PointId; total_fwd];
    let mut rev_dists = vec![0.0_f64; total_fwd];
    for u in 0..n {
        for pos in fwd_indptr[u] as usize..fwd_indptr[u + 1] as usize {
            let v = fwd_ids[pos] as usize;
            let dst = rev_cursor[v] as usize;
            rev_cursor[v] = (dst + 1) as u32;
            rev_ids[dst] = u as PointId;
            rev_dists[dst] = fwd_dists[pos];
        }
    }
    drop(rev_counts);
    drop(rev_cursor);

    // 3. Merge forward + reverse edges per vertex reusing a single scratch buffer.
    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(total_fwd.min(n * max_degree));
    indptr.push(0u32);
    let mut merged: Vec<(Distance, PointId)> = Vec::with_capacity(max_degree * 2);

    for u in 0..n {
        merged.clear();
        for pos in fwd_indptr[u] as usize..fwd_indptr[u + 1] as usize {
            merged.push((fwd_dists[pos], fwd_ids[pos]));
        }
        for pos in rev_indptr[u] as usize..rev_indptr[u + 1] as usize {
            merged.push((rev_dists[pos], rev_ids[pos]));
        }
        merged.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let start = indptr[u] as usize;
        let mut written = 0usize;
        for &(_, v) in &merged {
            if written >= max_degree {
                break;
            }
            if !indices[start..].contains(&v) {
                indices.push(v);
                written += 1;
            }
        }
        indptr.push(indices.len() as u32);
    }

    (indptr, indices)
}
