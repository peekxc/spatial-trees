//! Exact and $\epsilon$-approximate monochromatic and bichromatic dual-tree $k$-NN.

use std::collections::BinaryHeap;

use crate::dual_tree::{DualTreeRule, TraversalConfig, TraversalStats, traverse_dual};
use crate::knn_sink::{MaxNeighbor, SMALL_K_MAX};
use crate::tree::MetricTree;
use crate::types::{Distance, KnnResult, NULL_NODE, NodeId, PointId, TreeError};

/// Scale-invariant floating-point safety margin on the $B_2(N_q)$ triangle-inequality bound.
const B2_TOL: f64 = 1.0 + 1e-12;

/// Computes monochromatic or bichromatic $k$-nearest neighbors via dual-tree traversal.
///
/// Works uniformly across any [`MetricTree`] implementation. When `config.exclude_self` is
/// `true`, pairs with identical point IDs `(i, i)` are skipped and the returned neighbor
/// width is clamped to `min(k, r_tree.num_points().saturating_sub(1))`.
pub fn dual_tree_knn<T: MetricTree>(
    q_tree: &T,
    r_tree: &T,
    k: usize,
    config: TraversalConfig,
) -> Result<(KnnResult, TraversalStats), TreeError> {
    config.validate()?;
    if q_tree.dim() != r_tree.dim() {
        return Err(TreeError::DimensionMismatch {
            expected: r_tree.dim(),
            actual: q_tree.dim(),
        });
    }
    let m = q_tree.num_points();
    let n = r_tree.num_points();
    let max_avail = if config.exclude_self {
        n.saturating_sub(1)
    } else {
        n
    };
    let k_eff = k.min(max_avail);
    if m == 0 || k_eff == 0 {
        return Ok((
            KnnResult::empty(m, k_eff),
            TraversalStats {
                rounds: 1,
                ..TraversalStats::default()
            },
        ));
    }

    #[cfg(feature = "parallel")]
    if m >= crate::parallel::PAR_THRESHOLD
        && let Some(res) = dual_tree_knn_parallel(q_tree, r_tree, k_eff, config)
    {
        return Ok(res);
    }

    let mut rule = AllKnnRule::new_full(q_tree, r_tree, k_eff, config);
    let stats = traverse_dual(q_tree, r_tree, &mut rule, config);
    Ok((rule.finish(), stats))
}

#[cfg(feature = "parallel")]
fn dual_tree_knn_parallel<T: MetricTree>(
    q_tree: &T,
    r_tree: &T,
    k_eff: usize,
    config: TraversalConfig,
) -> Option<(KnnResult, TraversalStats)> {
    use rayon::prelude::*;

    use crate::dual_tree::traverser::{collect_query_frontier, traverse_dual_from};

    let n_threads = rayon::current_num_threads();
    if n_threads <= 1 {
        return None;
    }

    // Warm any lazy auxiliary caches (such as KdTree::dual_aux) once before spawning threads.
    let _ = q_tree.furthest_descendant_dist(q_tree.root());
    let _ = r_tree.furthest_descendant_dist(r_tree.root());

    let target_chunks = (n_threads * 4).max(8);
    let frontier = collect_query_frontier(q_tree, target_chunks);
    if frontier.len() <= 1 {
        return None;
    }

    let m = q_tree.num_points();
    let mut pt_to_local = vec![0u32; m];
    let mut node_to_local = vec![0u32; q_tree.num_nodes()];
    let mut chunk_specs: Vec<(NodeId, usize, usize)> = Vec::with_capacity(frontier.len());
    let mut stack: Vec<NodeId> = Vec::with_capacity(64);
    let mut children: Vec<NodeId> = Vec::with_capacity(8);

    for &q_sub in &frontier {
        let sub_pts = q_tree.point_slice(q_sub);
        for (local_i, &pid) in sub_pts.iter().enumerate() {
            pt_to_local[pid as usize] = local_i as u32;
        }
        let mut local_n = 0u32;
        stack.clear();
        stack.push(q_sub);
        while let Some(u) = stack.pop() {
            node_to_local[u as usize] = local_n;
            local_n += 1;
            if !q_tree.is_leaf(u) {
                children.clear();
                q_tree.children(u, &mut children);
                stack.extend_from_slice(&children);
            }
        }
        chunk_specs.push((q_sub, sub_pts.len(), local_n as usize));
    }

    let use_b2 = !config.exclude_self || std::ptr::eq(q_tree, r_tree);
    let r_root = r_tree.root();
    let chunk_results: Vec<(NodeId, KnnBuffers, TraversalStats)> = chunk_specs
        .into_par_iter()
        .map(|(q_sub, sub_m, sub_nodes)| {
            let mut rule = AllKnnRule::new_subtree(
                q_tree,
                r_tree,
                k_eff,
                config,
                use_b2,
                q_sub,
                sub_m,
                sub_nodes,
                &pt_to_local,
                &node_to_local,
            );
            let stats = traverse_dual_from(q_tree, r_tree, q_sub, r_root, &mut rule, config);
            (q_sub, rule.buffers, stats)
        })
        .collect();

    let mut indices = vec![0 as PointId; m * k_eff];
    let mut distances = vec![0.0_f64; m * k_eff];
    let mut total_stats = TraversalStats {
        rounds: 1,
        ..TraversalStats::default()
    };
    for (q_sub, buffers, stats) in chunk_results {
        buffers.scatter_into(q_tree.point_slice(q_sub), &mut indices, &mut distances);
        total_stats.base_cases += stats.base_cases;
        total_stats.node_scores += stats.node_scores;
        total_stats.prunes += stats.prunes;
    }

    Some((
        KnnResult {
            num_queries: m,
            k: k_eff,
            indices,
            distances,
        },
        total_stats,
    ))
}

/// Row-indexed candidate storage choosing a flat sorted buffer for `k <= 32` (zero per-query
/// heap allocations and zero-copy output) and `BinaryHeap` fallback for `k > 32`.
enum KnnBuffers {
    Flat {
        k: usize,
        dists: Vec<Distance>,
        ids: Vec<PointId>,
    },
    Heaps {
        k: usize,
        heaps: Vec<BinaryHeap<MaxNeighbor>>,
    },
}

impl KnnBuffers {
    fn new(num_rows: usize, k: usize) -> Self {
        if k <= SMALL_K_MAX {
            Self::Flat {
                k,
                dists: vec![f64::INFINITY; num_rows * k],
                ids: vec![NULL_NODE; num_rows * k],
            }
        } else {
            Self::Heaps {
                k,
                heaps: (0..num_rows)
                    .map(|_| BinaryHeap::with_capacity(k + 1))
                    .collect(),
            }
        }
    }

    /// Inserts `(dist, id)` into `row`, returning `Some(new_kth_dist)` if the $k$-th distance
    /// bound may have tightened (or `None` if rejected or still below $k$ items).
    #[inline]
    fn push(&mut self, row: usize, dist: Distance, id: PointId) -> Option<Distance> {
        match self {
            Self::Flat { k, dists, ids } => {
                let k = *k;
                let base = row * k;
                let last = base + k - 1;
                let worst_d = dists[last];
                if dist > worst_d || (dist == worst_d && id >= ids[last]) {
                    return None;
                }
                let mut pos = last;
                while pos > base {
                    let prev_d = dists[pos - 1];
                    if dist < prev_d || (dist == prev_d && id < ids[pos - 1]) {
                        dists[pos] = prev_d;
                        ids[pos] = ids[pos - 1];
                        pos -= 1;
                    } else {
                        break;
                    }
                }
                dists[pos] = dist;
                ids[pos] = id;
                Some(dists[last])
            }
            Self::Heaps { k, heaps } => {
                let k = *k;
                let candidate = MaxNeighbor { dist, id };
                let heap = &mut heaps[row];
                if heap.len() < k {
                    heap.push(candidate);
                    if heap.len() == k {
                        return Some(heap.peek().map_or(f64::INFINITY, |h| h.dist));
                    }
                    None
                } else if let Some(&top) = heap.peek()
                    && candidate < top
                {
                    heap.pop();
                    heap.push(candidate);
                    Some(heap.peek().map_or(f64::INFINITY, |h| h.dist))
                } else {
                    None
                }
            }
        }
    }

    fn into_result(self, num_queries: usize) -> KnnResult {
        match self {
            Self::Flat { k, dists, ids } => KnnResult {
                num_queries,
                k,
                indices: ids,
                distances: dists,
            },
            Self::Heaps { k, heaps } => {
                let mut indices = Vec::with_capacity(num_queries * k);
                let mut distances = Vec::with_capacity(num_queries * k);
                let mut row = Vec::with_capacity(k);
                for mut heap in heaps {
                    row.clear();
                    while let Some(item) = heap.pop() {
                        row.push(item);
                    }
                    for item in row.iter().rev() {
                        indices.push(item.id);
                        distances.push(item.dist);
                    }
                }
                KnnResult {
                    num_queries,
                    k,
                    indices,
                    distances,
                }
            }
        }
    }

    #[cfg(feature = "parallel")]
    fn scatter_into(
        self,
        global_pts: &[PointId],
        out_indices: &mut [PointId],
        out_distances: &mut [Distance],
    ) {
        match self {
            Self::Flat { k, dists, ids } => {
                for (local_i, &pid) in global_pts.iter().enumerate() {
                    let src = local_i * k;
                    let dst = pid as usize * k;
                    out_indices[dst..dst + k].copy_from_slice(&ids[src..src + k]);
                    out_distances[dst..dst + k].copy_from_slice(&dists[src..src + k]);
                }
            }
            Self::Heaps { k, heaps } => {
                let mut row = Vec::with_capacity(k);
                for (mut heap, &pid) in heaps.into_iter().zip(global_pts.iter()) {
                    row.clear();
                    while let Some(item) = heap.pop() {
                        row.push(item);
                    }
                    let dst = pid as usize * k;
                    for (j, item) in row.iter().rev().enumerate() {
                        out_indices[dst + j] = item.id;
                        out_distances[dst + j] = item.dist;
                    }
                }
            }
        }
    }
}

struct AllKnnRule<'a, T: MetricTree> {
    q_tree: &'a T,
    r_tree: &'a T,
    eps_factor: Distance,
    exclude_self: bool,
    use_b2: bool,
    stop_root: NodeId,
    pt_map: Option<&'a [u32]>,
    node_map: Option<&'a [u32]>,
    buffers: KnnBuffers,
    point_bounds: Vec<Distance>,
    node_bounds: Vec<Distance>,
    node_min_bounds: Vec<Distance>,
    children_buf: Vec<NodeId>,
}

impl<'a, T: MetricTree> AllKnnRule<'a, T> {
    fn new_full(q_tree: &'a T, r_tree: &'a T, k: usize, config: TraversalConfig) -> Self {
        let m = q_tree.num_points();
        let n_nodes = q_tree.num_nodes();
        let use_b2 = !config.exclude_self || std::ptr::eq(q_tree, r_tree);
        Self {
            q_tree,
            r_tree,
            eps_factor: 1.0 + config.eps,
            exclude_self: config.exclude_self,
            use_b2,
            stop_root: q_tree.root(),
            pt_map: None,
            node_map: None,
            buffers: KnnBuffers::new(m, k),
            point_bounds: vec![f64::INFINITY; m],
            node_bounds: vec![f64::INFINITY; n_nodes],
            node_min_bounds: if use_b2 {
                vec![f64::INFINITY; n_nodes]
            } else {
                Vec::new()
            },
            children_buf: Vec::with_capacity(8),
        }
    }

    #[cfg(feature = "parallel")]
    #[allow(clippy::too_many_arguments)]
    fn new_subtree(
        q_tree: &'a T,
        r_tree: &'a T,
        k: usize,
        config: TraversalConfig,
        use_b2: bool,
        stop_root: NodeId,
        sub_m: usize,
        sub_nodes: usize,
        pt_map: &'a [u32],
        node_map: &'a [u32],
    ) -> Self {
        Self {
            q_tree,
            r_tree,
            eps_factor: 1.0 + config.eps,
            exclude_self: config.exclude_self,
            use_b2,
            stop_root,
            pt_map: Some(pt_map),
            node_map: Some(node_map),
            buffers: KnnBuffers::new(sub_m, k),
            point_bounds: vec![f64::INFINITY; sub_m],
            node_bounds: vec![f64::INFINITY; sub_nodes],
            node_min_bounds: if use_b2 {
                vec![f64::INFINITY; sub_nodes]
            } else {
                Vec::new()
            },
            children_buf: Vec::with_capacity(8),
        }
    }

    #[inline]
    fn pt_slot(&self, pid: PointId) -> usize {
        match self.pt_map {
            Some(map) => map[pid as usize] as usize,
            None => pid as usize,
        }
    }

    #[inline]
    fn node_slot(&self, nid: NodeId) -> usize {
        match self.node_map {
            Some(map) => map[nid as usize] as usize,
            None => nid as usize,
        }
    }

    #[inline]
    fn b2_bound(&self, node: NodeId, min_b: Distance) -> Distance {
        if !self.use_b2 || !min_b.is_finite() {
            return f64::INFINITY;
        }
        // Scaled by `eps_factor` so `d_min * eps_factor > b2_scaled` reduces to `d_min > b2`,
        // guaranteeing every point still visits all candidates needed to fill its k slots.
        (min_b + 2.0 * self.q_tree.furthest_descendant_dist(node)) * B2_TOL * self.eps_factor
    }

    #[inline]
    fn effective_bound(&mut self, q_node: NodeId) -> Distance {
        let slot = self.node_slot(q_node);
        let mut bound = self.node_bounds[slot];
        if self.use_b2 && q_node != self.stop_root {
            let parent = self.q_tree.parent(q_node);
            if parent != NULL_NODE {
                let pb = self.node_bounds[self.node_slot(parent)];
                if pb < bound {
                    bound = pb;
                    self.node_bounds[slot] = pb;
                }
            }
        }
        bound
    }

    fn update_query_bounds(&mut self, q_leaf: NodeId) {
        let leaf_slot = self.node_slot(q_leaf);
        let mut leaf_max = 0.0_f64;
        let mut leaf_min = f64::INFINITY;
        for &qp in self.q_tree.point_slice(q_leaf) {
            let pb = self.point_bounds[self.pt_slot(qp)];
            leaf_max = leaf_max.max(pb);
            leaf_min = leaf_min.min(pb);
        }

        let new_leaf_bound = leaf_max
            .min(self.b2_bound(q_leaf, leaf_min))
            .min(self.node_bounds[leaf_slot]);
        let mut improved = new_leaf_bound < self.node_bounds[leaf_slot];
        if improved {
            self.node_bounds[leaf_slot] = new_leaf_bound;
        }
        if self.use_b2 && leaf_min < self.node_min_bounds[leaf_slot] {
            self.node_min_bounds[leaf_slot] = leaf_min;
            improved = true;
        }
        if !improved || q_leaf == self.stop_root {
            return;
        }

        let mut curr = self.q_tree.parent(q_leaf);
        while curr != NULL_NODE {
            let curr_slot = self.node_slot(curr);
            self.children_buf.clear();
            self.q_tree.children(curr, &mut self.children_buf);
            let mut parent_max = 0.0_f64;
            let mut parent_min = f64::INFINITY;
            for &c in &self.children_buf {
                let c_slot = self.node_slot(c);
                parent_max = parent_max.max(self.node_bounds[c_slot]);
                if self.use_b2 {
                    parent_min = parent_min.min(self.node_min_bounds[c_slot]);
                }
            }

            let new_bound = parent_max
                .min(self.b2_bound(curr, parent_min))
                .min(self.node_bounds[curr_slot]);
            let mut changed = false;
            if new_bound < self.node_bounds[curr_slot] {
                self.node_bounds[curr_slot] = new_bound;
                // Push tightened ancestor bound to direct children so unvisited siblings prune early.
                if self.use_b2 {
                    for &c in &self.children_buf {
                        let c_slot = self.node_slot(c);
                        if new_bound < self.node_bounds[c_slot] {
                            self.node_bounds[c_slot] = new_bound;
                        }
                    }
                }
                changed = true;
            }
            if self.use_b2 && parent_min < self.node_min_bounds[curr_slot] {
                self.node_min_bounds[curr_slot] = parent_min;
                changed = true;
            }
            if !changed || curr == self.stop_root {
                break;
            }
            curr = self.q_tree.parent(curr);
        }
    }

    fn finish(self) -> KnnResult {
        self.buffers.into_result(self.point_bounds.len())
    }
}

impl<T: MetricTree> DualTreeRule for AllKnnRule<'_, T> {
    #[inline]
    fn base_case(&mut self, q_pt: PointId, r_pt: PointId) -> Distance {
        if self.exclude_self && q_pt == r_pt {
            return f64::INFINITY;
        }
        let d = self.q_tree.point_distance(q_pt, self.r_tree, r_pt);
        let row = self.pt_slot(q_pt);
        if let Some(new_bound) = self.buffers.push(row, d, r_pt) {
            self.point_bounds[row] = new_bound;
        }
        d
    }

    fn eval_leaf_pair(&mut self, q_node: NodeId, r_node: NodeId) -> u64 {
        let q_pts = self.q_tree.point_slice(q_node);
        let r_pts = self.r_tree.point_slice(r_node);
        let mut count = 0u64;
        for &qp in q_pts {
            let row = self.pt_slot(qp);
            for &rp in r_pts {
                if self.exclude_self && qp == rp {
                    continue;
                }
                let d = self.q_tree.point_distance(qp, self.r_tree, rp);
                if let Some(new_bound) = self.buffers.push(row, d, rp) {
                    self.point_bounds[row] = new_bound;
                }
                count += 1;
            }
        }
        self.update_query_bounds(q_node);
        count
    }

    #[inline]
    fn score(&mut self, q_node: NodeId, r_node: NodeId) -> Distance {
        let d_min = self.q_tree.min_distance(q_node, self.r_tree, r_node);
        let bound = self.effective_bound(q_node);
        if d_min * self.eps_factor > bound {
            f64::INFINITY
        } else {
            d_min
        }
    }

    #[inline]
    fn rescore(&mut self, q_node: NodeId, _r_node: NodeId, old_score: Distance) -> Distance {
        let bound = self.effective_bound(q_node);
        if old_score * self.eps_factor > bound {
            f64::INFINITY
        } else {
            old_score
        }
    }
}
