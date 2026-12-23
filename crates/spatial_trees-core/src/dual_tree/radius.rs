//! Exact monochromatic and bichromatic dual-tree fixed-radius neighbor graph search.

use crate::dual_tree::{DualTreeRule, TraversalConfig, TraversalStats, traverse_dual};
use crate::tree::MetricTree;
use crate::types::{CsrGraph, Distance, NodeId, PointId, TreeError, err_msg};

/// Fixed block size for chunked edge accumulation (prevents 2x `Vec` doubling overshoot while
/// keeping allocation count $O(\text{nnz} / 4096)$).
const EDGE_CHUNK_CAP: usize = 4096;

/// Computes the closed-ball neighbor graph ($d(q, r) \le \text{radius}$) via dual-tree traversal.
///
/// Returns a canonical CSR graph with rows sorted by ascending `(distance, point_id)`
/// alongside traversal diagnostics.
pub fn dual_tree_radius<T: MetricTree>(
    q_tree: &T,
    r_tree: &T,
    radius: Distance,
    config: TraversalConfig,
) -> Result<(CsrGraph, TraversalStats), TreeError> {
    config.validate()?;
    if q_tree.dim() != r_tree.dim() {
        return Err(TreeError::DimensionMismatch {
            expected: r_tree.dim(),
            actual: q_tree.dim(),
        });
    }
    if radius.is_nan() || radius < 0.0 {
        return Err(TreeError::InvalidParameter(err_msg!(
            "radius must be non-negative and non-NaN",
            "radius must be non-negative and non-NaN, got {radius}"
        )));
    }
    let m = q_tree.num_points();
    if m == 0 || r_tree.num_points() == 0 {
        return Ok((
            CsrGraph::empty(m),
            TraversalStats {
                rounds: 1,
                ..TraversalStats::default()
            },
        ));
    }

    #[cfg(feature = "parallel")]
    if m >= crate::parallel::PAR_THRESHOLD
        && let Some(res) = dual_tree_radius_parallel(q_tree, r_tree, radius, config)
    {
        return Ok(res);
    }

    let raw_radius = q_tree.raw_from_distance(radius);
    let mut rule = RadiusGraphRule {
        q_tree,
        r_tree,
        radius,
        raw_radius,
        exclude_self: config.exclude_self,
        pt_map: None,
        row_counts: vec![0u32; m],
        edge_chunks: Vec::new(),
        total_edges: 0,
    };
    let stats = traverse_dual(q_tree, r_tree, &mut rule, config);
    Ok((rule.finish(), stats))
}

#[cfg(feature = "parallel")]
fn dual_tree_radius_parallel<T: MetricTree>(
    q_tree: &T,
    r_tree: &T,
    radius: Distance,
    config: TraversalConfig,
) -> Option<(CsrGraph, TraversalStats)> {
    use rayon::prelude::*;

    use crate::dual_tree::traverser::{collect_query_frontier, traverse_dual_from};

    let n_threads = rayon::current_num_threads();
    if n_threads <= 1 {
        return None;
    }

    let _ = q_tree.furthest_descendant_dist(q_tree.root());
    let _ = r_tree.furthest_descendant_dist(r_tree.root());

    let target_chunks = (n_threads * 4).max(8);
    let frontier = collect_query_frontier(q_tree, target_chunks);
    if frontier.len() <= 1 {
        return None;
    }

    let m = q_tree.num_points();
    let raw_radius = q_tree.raw_from_distance(radius);
    let mut pt_to_local = vec![0u32; m];
    for &q_sub in &frontier {
        for (local_i, &pid) in q_tree.point_slice(q_sub).iter().enumerate() {
            pt_to_local[pid as usize] = local_i as u32;
        }
    }

    let r_root = r_tree.root();
    type ChunkOut = (
        NodeId,
        Vec<u32>,
        Vec<Vec<(u32, PointId, Distance)>>,
        TraversalStats,
    );
    let chunk_results: Vec<ChunkOut> = frontier
        .into_par_iter()
        .map(|q_sub| {
            let sub_m = q_tree.point_slice(q_sub).len();
            let mut rule = RadiusGraphRule {
                q_tree,
                r_tree,
                radius,
                raw_radius,
                exclude_self: config.exclude_self,
                pt_map: Some(&pt_to_local),
                row_counts: vec![0u32; sub_m],
                edge_chunks: Vec::new(),
                total_edges: 0,
            };
            let stats = traverse_dual_from(q_tree, r_tree, q_sub, r_root, &mut rule, config);
            (q_sub, rule.row_counts, rule.edge_chunks, stats)
        })
        .collect();

    let mut global_counts = vec![0u32; m];
    let mut total_nnz = 0usize;
    let mut total_stats = TraversalStats {
        rounds: 1,
        ..TraversalStats::default()
    };
    for (q_sub, counts, _, stats) in &chunk_results {
        for (&pid, &c) in q_tree.point_slice(*q_sub).iter().zip(counts.iter()) {
            global_counts[pid as usize] = c;
            total_nnz += c as usize;
        }
        total_stats.base_cases += stats.base_cases;
        total_stats.node_scores += stats.node_scores;
        total_stats.prunes += stats.prunes;
    }

    let mut indptr = Vec::with_capacity(m + 1);
    let mut running = 0usize;
    for &c in &global_counts {
        indptr.push(running);
        running += c as usize;
    }
    indptr.push(running);
    drop(global_counts);

    let mut cursor = indptr[..m].to_vec();
    let mut indices = vec![0 as PointId; total_nnz];
    let mut data = vec![0.0_f64; total_nnz];
    for (q_sub, _, edge_chunks, _) in chunk_results {
        let q_pts = q_tree.point_slice(q_sub);
        for chunk in edge_chunks {
            for (local_slot, r_pt, dist) in chunk {
                let pid = q_pts[local_slot as usize] as usize;
                let pos = cursor[pid];
                cursor[pid] = pos + 1;
                indices[pos] = r_pt;
                data[pos] = dist;
            }
        }
    }
    drop(cursor);

    let mut row_buf: Vec<(Distance, PointId)> = Vec::new();
    for r in 0..m {
        let lo = indptr[r];
        let hi = indptr[r + 1];
        if hi - lo <= 1 {
            continue;
        }
        row_buf.clear();
        for pos in lo..hi {
            row_buf.push((data[pos], indices[pos]));
        }
        row_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (offset, &(dist, id)) in row_buf.iter().enumerate() {
            data[lo + offset] = dist;
            indices[lo + offset] = id;
        }
    }
    Some((
        CsrGraph {
            indptr,
            indices,
            data,
        },
        total_stats,
    ))
}

struct RadiusGraphRule<'a, T: MetricTree> {
    q_tree: &'a T,
    r_tree: &'a T,
    radius: Distance,
    raw_radius: Distance,
    exclude_self: bool,
    pt_map: Option<&'a [u32]>,
    row_counts: Vec<u32>,
    edge_chunks: Vec<Vec<(u32, PointId, Distance)>>,
    total_edges: usize,
}

impl<T: MetricTree> RadiusGraphRule<'_, T> {
    #[inline]
    fn pt_slot(&self, pid: PointId) -> u32 {
        match self.pt_map {
            Some(map) => map[pid as usize],
            None => pid,
        }
    }

    #[inline]
    fn push_hit(&mut self, slot: u32, r_pt: PointId, dist: Distance) {
        self.row_counts[slot as usize] += 1;
        self.total_edges += 1;
        let need_new = self
            .edge_chunks
            .last()
            .is_none_or(|c| c.len() == EDGE_CHUNK_CAP);
        if need_new {
            self.edge_chunks.push(Vec::with_capacity(EDGE_CHUNK_CAP));
        }
        if let Some(chunk) = self.edge_chunks.last_mut() {
            chunk.push((slot, r_pt, dist));
        }
    }

    fn finish(self) -> CsrGraph {
        finish_radius_chunks(self.row_counts, self.edge_chunks, self.total_edges)
    }
}

/// Non-generic CSR scatter + per-row sort shared across every [`MetricTree`] monomorphization.
fn finish_radius_chunks(
    row_counts: Vec<u32>,
    edge_chunks: Vec<Vec<(u32, PointId, Distance)>>,
    total_nnz: usize,
) -> CsrGraph {
    let m = row_counts.len();
    let mut indptr = Vec::with_capacity(m + 1);
    let mut running = 0usize;
    for &c in &row_counts {
        indptr.push(running);
        running += c as usize;
    }
    indptr.push(running);
    drop(row_counts);

    let mut cursor = indptr[..m].to_vec();
    let mut indices = vec![0 as PointId; total_nnz];
    let mut data = vec![0.0_f64; total_nnz];
    for chunk in edge_chunks {
        for (slot, r_pt, dist) in chunk {
            let s = slot as usize;
            let pos = cursor[s];
            cursor[s] = pos + 1;
            indices[pos] = r_pt;
            data[pos] = dist;
        }
    }
    drop(cursor);

    let mut row_buf: Vec<(Distance, PointId)> = Vec::new();
    for r in 0..m {
        let lo = indptr[r];
        let hi = indptr[r + 1];
        if hi - lo <= 1 {
            continue;
        }
        row_buf.clear();
        for pos in lo..hi {
            row_buf.push((data[pos], indices[pos]));
        }
        row_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (offset, &(dist, id)) in row_buf.iter().enumerate() {
            data[lo + offset] = dist;
            indices[lo + offset] = id;
        }
    }
    CsrGraph {
        indptr,
        indices,
        data,
    }
}

impl<T: MetricTree> DualTreeRule for RadiusGraphRule<'_, T> {
    #[inline]
    fn base_case(&mut self, q_pt: PointId, r_pt: PointId) -> Distance {
        if self.exclude_self && q_pt == r_pt {
            return f64::INFINITY;
        }
        let raw_d = self.q_tree.raw_point_distance(q_pt, self.r_tree, r_pt);
        if raw_d <= self.raw_radius {
            let slot = self.pt_slot(q_pt);
            let d = self.q_tree.finalize_distance(raw_d);
            self.push_hit(slot, r_pt, d);
        }
        raw_d
    }

    fn eval_leaf_pair(&mut self, q_node: NodeId, r_node: NodeId) -> u64 {
        let q_pts = self.q_tree.point_slice(q_node);
        let r_pts = self.r_tree.point_slice(r_node);
        let raw_r = self.raw_radius;
        let mut count = 0u64;
        for (qi, &qp) in q_pts.iter().enumerate() {
            let slot = self.pt_slot(qp);
            for (ri, &rp) in r_pts.iter().enumerate() {
                if self.exclude_self && qp == rp {
                    continue;
                }
                let raw_d = self.q_tree.raw_point_distance_at_leaf_pos(
                    q_node,
                    qi,
                    qp,
                    self.r_tree,
                    r_node,
                    ri,
                    rp,
                );
                if raw_d <= raw_r {
                    let d = self.q_tree.finalize_distance(raw_d);
                    self.push_hit(slot, rp, d);
                }
                count += 1;
            }
        }
        count
    }

    #[inline]
    fn score(&mut self, q_node: NodeId, r_node: NodeId) -> Distance {
        let d_min = self.q_tree.raw_min_distance(q_node, self.r_tree, r_node);
        if d_min > self.raw_radius {
            f64::INFINITY
        } else {
            d_min
        }
    }

    fn try_accept(&mut self, q_node: NodeId, r_node: NodeId) -> Option<u64> {
        if self.q_tree.is_leaf(q_node) && self.r_tree.is_leaf(r_node) {
            return None;
        }
        let d_max = self.q_tree.max_distance(q_node, self.r_tree, r_node);
        if d_max > self.radius {
            return None;
        }
        // Every pair across the two subtrees is guaranteed within the closed radius ball.
        let q_pts = self.q_tree.point_slice(q_node);
        let r_pts = self.r_tree.point_slice(r_node);
        let mut count = 0u64;
        for &qp in q_pts {
            let slot = self.pt_slot(qp);
            for &rp in r_pts {
                if self.exclude_self && qp == rp {
                    continue;
                }
                let d = self.q_tree.point_distance(qp, self.r_tree, rp);
                self.push_hit(slot, rp, d);
                count += 1;
            }
        }
        Some(count)
    }
}
